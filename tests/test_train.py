"""Our DINOv3 model and its training, on a tiny random backbone (no download, CPU only)."""

import json

import numpy as np
import pytest
import rasterio
from affine import Affine
from rasterio.warp import transform_geom
from shapely.geometry import LineString, box, mapping

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from worker import config, dinov3_net, models, train  # noqa: E402

CRS = "EPSG:32643"
ORIGIN = (400000.0, 1700000.0)
GSD = 0.3


def tiny_backbone():
    cfg = transformers.DINOv3ViTConfig(hidden_size=32, num_hidden_layers=4, num_attention_heads=2,
                                       intermediate_size=64, patch_size=16, num_register_tokens=4)
    torch.manual_seed(0)
    return transformers.DINOv3ViTModel(cfg)


def write_geojson(path, geoms):
    features = [{"type": "Feature", "properties": {},
                 "geometry": transform_geom(CRS, "EPSG:4326", mapping(g))} for g in geoms]
    path.write_text(json.dumps({"type": "FeatureCollection", "features": features}))


def to_crs(col, row):
    return ORIGIN[0] + col * GSD, ORIGIN[1] - row * GSD


def make_dataset(folder, size=320):
    """A 96 x 96 m image: grey ground, red roofs, one dark road. Labels match the picture."""
    folder.mkdir()
    rgb = np.full((3, size, size), 110, np.uint8)
    roofs = [(40, 40, 80, 80), (80, 40, 120, 80), (200, 200, 260, 250), (40, 220, 90, 270)]
    for c0, r0, c1, r1 in roofs:
        rgb[:, r0:r1, c0:c1] = np.array([200, 60, 50], np.uint8)[:, None, None]
    rgb[:, 150:166, :] = 40  # road across the image
    transform = Affine(GSD, 0, ORIGIN[0], 0, -GSD, ORIGIN[1])
    with rasterio.open(folder / "scene.tif", "w", driver="GTiff", width=size, height=size, count=3,
                       dtype="uint8", crs=CRS, transform=transform) as dst:
        dst.write(rgb)
    write_geojson(folder / "scene.building.geojson",
                  [box(*to_crs(c0, r1), *to_crs(c1, r0)) for c0, r0, c1, r1 in roofs])
    write_geojson(folder / "scene.roads.geojson", [LineString([to_crs(0, 158), to_crs(size, 158)])])
    halves = [box(*to_crs(0, size), *to_crs(size / 2, 0)), box(*to_crs(size / 2, size), *to_crs(size, 0))]
    write_geojson(folder / "scene.area.geojson", halves * 3)  # 6 areas: the 5th is held out
    return folder


@pytest.fixture
def small(monkeypatch):
    monkeypatch.setattr(config, "TRAIN_TILE_PX", 64)
    monkeypatch.setattr(config, "DEVICE", "cpu")


def test_network_output_shapes_and_frozen_backbone():
    net = dinov3_net.Dinov3SegNet(tiny_backbone(), (1, 2, 3, 4), channels=16)
    out = net(torch.zeros(2, 3, 64, 96))
    assert out["building"].shape == (2, 3, 64, 96) and out["roads"].shape == (2, 1, 64, 96)
    assert not any(p.requires_grad for p in net.backbone.parameters())
    assert not any(k.startswith("backbone.") for k in net.trainable_state())
    with pytest.raises(ValueError, match="multiple of the patch size"):
        net(torch.zeros(1, 3, 60, 64))


def test_loss_ignores_unlabelled_pixels_and_missing_classes():
    out = {"building": torch.randn(1, 3, 32, 32, requires_grad=True),
           "roads": torch.randn(1, 1, 32, 32, requires_grad=True)}
    ones, zeros = torch.ones(1, 1, 32, 32), torch.zeros(1, 1, 32, 32)
    batch = {"building": ones, "edge": zeros, "distance": zeros, "roads": ones,
             "valid_building": ones, "valid_roads": zeros}
    total, parts = dinov3_net.loss(out, batch)
    total.backward()
    assert parts["roads"] == 0 and parts["road_connectivity"] == 0 and parts["building"] > 0
    assert out["roads"].grad.abs().sum() == 0  # no labels, no learning


def test_cldice_prefers_an_unbroken_road():
    target = torch.zeros(1, 1, 32, 64)
    target[..., 14:18, :] = 1
    broken = target.clone()
    broken[..., 28:36] = 0
    logit = lambda m: (m * 2 - 1) * 10  # noqa: E731
    w = torch.ones_like(target)
    assert dinov3_net.cldice_loss(logit(target), target, w) < dinov3_net.cldice_loss(logit(broken), target, w)


def test_targets_match_the_labels(tmp_path, small):
    (area, *_) = train.find_areas(make_dataset(tmp_path / "data"))
    reader = train.TileReader(area.image)
    x, y = to_crs(80, 60)  # between the two touching roofs
    rgb, transform = reader.read(x, y, 64)
    t = train.make_targets(area, transform, 64)
    assert rgb.shape == (64, 64, 3) and rgb[20, 10, 0] == 200  # a roof pixel, as drawn
    assert t["building"][:, 10:54].all(axis=1).sum() > 30  # both roofs, side by side
    assert t["edge"][20:40, 30:34].all()  # an edge where the two roofs meet
    assert t["distance"][30, 32] < t["distance"][30, 16]  # a valley between the two roofs
    road_rows = train.make_targets(area, reader.read(*to_crs(100, 158), 64)[1], 64)["roads"].any(1)
    assert 14 <= road_rows.sum() <= 20  # 5 m wide at 0.3 m
    assert t["valid_building"][:, :32].all()


def test_train_saves_a_model_that_runs_in_compare(tmp_path, small, monkeypatch):
    data = make_dataset(tmp_path / "data")
    out = tmp_path / "trained" / "dinov3_vistaflow"
    args = train.parse_args(["--data", str(data), "--out", str(out), "--epochs", "2", "--steps", "3",
                             "--batch", "2", "--check-tiles", "2", "--channels", "16",
                             "--workers", "0", "--device", "cpu"])
    backbone = tiny_backbone()
    result = train.train(args, backbone=backbone)
    assert len(result["history"]) == 2 and (out / "model.pt").exists()
    assert json.loads((out / "train_log.json").read_text())["meta"]["check_areas"] == 1

    monkeypatch.setattr(config, "TRAINED_DIR", tmp_path / "trained")
    monkeypatch.setattr(dinov3_net, "load_backbone", lambda name, revision=None: backbone)
    model = models.load("dinov3_vistaflow")
    probs = model.predict(np.full((64, 64, 3), 120, np.uint8), ["building", "roads"])
    assert set(probs) == {"building", "roads"}
    for p in probs.values():
        assert p.shape == (64, 64) and 0 <= p.min() and p.max() <= 1


def test_untrained_model_says_how_to_train(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "TRAINED_DIR", tmp_path)
    with pytest.raises(FileNotFoundError, match="python -m worker.train"):
        models.fetch("dinov3_vistaflow")
