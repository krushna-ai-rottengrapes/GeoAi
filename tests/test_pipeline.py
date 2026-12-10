import io
import json

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

from worker import config, main, pipeline

# A fake model: "bright red" pixels are the target.
predict = lambda tile: tile[:, :, 0] > 127


def make_tiff(path, width, height, res, crs="EPSG:32643", dtype="uint8", nodata=None, bands=3):
    """A black image with one red square in the middle."""
    data = np.zeros((bands, height, width), dtype=dtype)
    peak = 255 if dtype == "uint8" else 4000
    data[0, height // 4 : 3 * height // 4, width // 4 : 3 * width // 4] = peak
    if nodata is not None:
        data[:, :, : width // 10] = nodata
    origin = (74.3, 31.6) if crs == "EPSG:4326" else (500_000, 3_500_000)
    with rasterio.open(
        path, "w", driver="GTiff", width=width, height=height, count=bands, dtype=dtype,
        crs=crs, transform=from_origin(*origin, res, res), nodata=nodata,
    ) as dst:
        dst.write(data)
    return path


def iou(mask, width, height):
    expected = np.zeros((height, width), dtype=bool)
    expected[height // 4 : 3 * height // 4, width // 4 : 3 * width // 4] = True
    found = mask == 1
    return (found & expected).sum() / (found | expected).sum()


@pytest.mark.parametrize(
    "width,height,res,crs",
    [
        (4000, 3000, 0.05, "EPSG:32643"),  # centimetre imagery, downsampled
        (2500, 1900, 0.2, "EPSG:32643"),  # at target resolution, several tiles
        (900, 700, 1.0, "EPSG:32643"),  # coarse imagery, upscaled to the limit
        (1500, 1200, 0.000002, "EPSG:4326"),  # degrees
        (300, 200, 0.2, "EPSG:32643"),  # smaller than one tile
    ],
)
def test_mask_lines_up_with_source(tmp_path, width, height, res, crs):
    source = make_tiff(tmp_path / "in.tif", width, height, res, crs)
    result = pipeline.run(source, tmp_path / "out", "building", 0.5, predict)
    with rasterio.open(source) as src, rasterio.open(tmp_path / "out" / "mask.tif") as dst:
        assert (dst.width, dst.height, dst.crs, dst.transform) == (
            src.width, src.height, src.crs, src.transform)
        assert dst.dtypes[0] == "uint8" and dst.nodata == config.MASK_NODATA
        mask = dst.read(1)
    assert iou(mask, width, height) > 0.98
    assert result["positive_pixels"] == int((mask == 1).sum())
    assert (tmp_path / "out" / "overlay.png").exists()
    assert not (tmp_path / "out" / "mask_temp.tif").exists()
    vectors = json.loads((tmp_path / "out" / "vectors.geojson").read_text())["features"]
    assert len(vectors) == result["buildings"] == 1


def test_uint16_and_nodata(tmp_path):
    source = make_tiff(tmp_path / "in.tif", 1600, 1200, 0.2, dtype="uint16", nodata=65535)
    pipeline.run(source, tmp_path / "out", "building", 0.5, predict)
    with rasterio.open(tmp_path / "out" / "mask.tif") as dst:
        mask = dst.read(1)
    assert (mask[:, :160] == config.MASK_NODATA).all()
    assert iou(mask, 1600, 1200) > 0.98


def test_worker_protocol_survives_a_bad_job(tmp_path):
    source = make_tiff(tmp_path / "in.tif", 400, 300, 0.2)
    good = {"input": str(source), "out_dir": str(tmp_path / "out"),
            "class": "building", "confidence": 0.5}
    bad = {**good, "input": str(tmp_path / "missing.tif")}
    requests = io.StringIO("".join(json.dumps(m) + "\n" for m in ({}, bad, good)))
    sent = []

    class Fake:
        def segment(self, tile, class_key, confidence):
            return predict(tile)

    main.serve(requests, sent.append, Fake)
    events = [m["event"] for m in sent]
    assert events[0] == "ready" and "error" in events and events[-1] == "done"


def test_worker_reports_model_load_failure():
    sent = []

    def broken():
        raise RuntimeError("no access")

    main.serve(io.StringIO("{}\n"), sent.append, broken)
    assert sent[0]["event"] == "fatal" and "no access" in sent[0]["message"]
