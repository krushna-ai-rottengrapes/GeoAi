"""Full-raster inference: resample, tile, predict, stitch, write outputs.

The model is passed in as `predict`, so this module does not depend on SAM 3.
"""

import json
import time
from pathlib import Path
from typing import Callable

import numpy as np
import rasterio
import rasterio.shutil
from PIL import Image
from rasterio.enums import Resampling

from worker import config, postprocess, raster, tiling
from worker.errors import step

Predict = Callable[[np.ndarray], np.ndarray]  # (S, S, 3) uint8 -> (S, S) bool
Progress = Callable[[int, int], None]


def run(
    input_path: Path,
    out_dir: Path,
    class_key: str,
    confidence: float,
    predict: Predict,
    progress: Progress = lambda done, total: None,
) -> dict:
    cls = config.CLASS_CONFIG[class_key]
    started = time.monotonic()
    out_dir.mkdir(parents=True, exist_ok=True)
    temp_path, mask_path = out_dir / "mask_temp.tif", out_dir / "mask.tif"
    overlay_path = out_dir / "overlay.png"
    vectors_path = out_dir / "vectors.geojson"

    with step("Opening the GeoTIFF"):
        source = rasterio.open(input_path)
    with source as src:
        with step("Checking the GeoTIFF"):
            info = raster.validate(src)
        profile = {
            "driver": "GTiff", "width": src.width, "height": src.height, "count": 1,
            "dtype": "uint8", "crs": src.crs, "transform": src.transform,
            "nodata": config.MASK_NODATA, "tiled": True, "BIGTIFF": "IF_SAFER",
            "blockxsize": config.MASK_BLOCK_SIZE, "blockysize": config.MASK_BLOCK_SIZE,
        }
        try:
            with step("Writing the temporary mask"):
                with rasterio.open(temp_path, "w", **profile) as dst:
                    tiles, scale = _infer(src, dst, cls.target_gsd, predict, progress)
            with step("Marking nodata in the mask"):
                with rasterio.open(temp_path, "r+") as dst:
                    positive = _apply_nodata(src, dst)
            with step("Compressing the mask"):
                rasterio.shutil.copy(
                    temp_path, mask_path, driver="GTiff", compress="deflate", tiled=True,
                    blockxsize=config.MASK_BLOCK_SIZE, blockysize=config.MASK_BLOCK_SIZE,
                    BIGTIFF="IF_SAFER",
                )
        finally:
            temp_path.unlink(missing_ok=True)
        with step("Creating the overlay image"):
            _write_overlay(src, mask_path, overlay_path, cls.color)
        vector_summary = {}
        if class_key in config.VECTOR_CLASSES:
            with step("Creating vectors"):
                vector_summary = _write_vectors(mask_path, class_key, vectors_path)

    result = {
        "class": class_key,
        "prompts": list(cls.prompts),
        "confidence": confidence,
        "source_gsd": [info["gsd_x"], info["gsd_y"]],
        "model_gsd": [info["gsd_x"] * scale[0], info["gsd_y"] * scale[1]],
        "tiles": tiles,
        "positive_pixels": positive,
        "positive_area_m2": positive * info["gsd_x"] * info["gsd_y"],
        **vector_summary,
        "seconds": round(time.monotonic() - started, 2),
    }
    (out_dir / "result.json").write_text(json.dumps(result, indent=2))
    return result


def _infer(src, dst, target_gsd: float, predict: Predict, progress: Progress):
    def write(window, mask):
        if mask is None:
            mask = np.zeros((window.height, window.width), dtype=bool)
        dst.write(mask.astype(np.uint8), 1, window=window)

    return tiling.run(src, config.TILE_SIZE, target_gsd, predict, write, progress,
                      overlap=config.TILE_OVERLAP, model_name="SAM 3")


def _apply_nodata(src, dst) -> int:
    """Mark source nodata in the mask and count positive pixels, block by block."""
    positive = 0
    for _, window in dst.block_windows(1):
        block = dst.read(1, window=window)
        block[src.read_masks(1, window=window) == 0] = config.MASK_NODATA
        dst.write(block, 1, window=window)
        positive += int(np.count_nonzero(block == 1))
    return positive


def _write_overlay(src, mask_path: Path, overlay_path: Path, color) -> None:
    scale = min(1.0, config.OVERLAY_MAX_SIZE / max(src.width, src.height))
    height, width = max(1, round(src.height * scale)), max(1, round(src.width * scale))
    rgb = src.read([1, 2, 3], out_shape=(3, height, width), resampling=Resampling.bilinear)
    image = raster.to_uint8(rgb, raster.stretch_limits(src)).astype(np.float32)
    with rasterio.open(mask_path) as mask_src:
        mask = mask_src.read(1, out_shape=(height, width), resampling=Resampling.nearest)
    hit = mask == 1
    image[hit] = image[hit] * (1 - config.OVERLAY_ALPHA) + np.array(color) * config.OVERLAY_ALPHA
    Image.fromarray(image.astype(np.uint8)).save(overlay_path)


def _write_vectors(mask_path: Path, class_key: str, vectors_path: Path) -> dict:
    with rasterio.open(mask_path) as src:
        mask = src.read(1) == 1
        geo = {"transform": src.transform, "crs": src.crs, "gsd": raster.source_gsd(src)}
    features = postprocess.vectorize(class_key, postprocess.clean(class_key, mask, geo["gsd"]), geo)
    postprocess.write_geojson(features, vectors_path)
    return postprocess.summarize(class_key, features)
