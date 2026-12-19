"""Combined roads: base model + road other models agree on, minus water (worker/fuse.py)."""

import numpy as np
import pytest
import rasterio
from rasterio.enums import ColorInterp
from rasterio.transform import from_origin

from worker import config, fuse, models, predict

RES, SIZE = 0.3, 1200
ORIGIN = (500_000, 3_500_000)
CRS = "EPSG:32643"
A = (slice(595, 615), slice(None))        # main road, every model sees it
B = (slice(0, 900), slice(300, 320))      # missed by the base, three other models see it
C = (slice(0, 900), slice(900, 920))      # one other model only (plus the excluded one)
D = (slice(1000, 1020), slice(None))      # base model "road" on water
WATER_ROWS = slice(950, 1100)


def write(path, data, colorinterp=None):
    profile = {"driver": "GTiff", "width": SIZE, "height": SIZE, "count": data.shape[0],
               "dtype": data.dtype.name, "crs": CRS, "transform": from_origin(*ORIGIN, RES, RES)}
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(data)
        if colorinterp:
            dst.colorinterp = colorinterp
    return path


def make_image(path, bands=4):
    data = np.zeros((bands, SIZE, SIZE), np.uint16)
    data[:3] = 1000
    data[1] = 1000  # green
    if bands >= 4:
        data[3] = 1500  # land reflects more near-infrared than green
        data[1, WATER_ROWS] = 1500
        data[3, WATER_ROWS] = 800  # water absorbs near-infrared
    interp = [ColorInterp.red, ColorInterp.green, ColorInterp.blue] + [ColorInterp.undefined] * (bands - 3)
    return write(path, data, interp)


def make_prob(path, *roads):
    data = np.zeros((1, SIZE, SIZE), np.uint8)
    for rows, cols in roads:
        data[0, rows, cols] = 100
    return write(path, data)


@pytest.fixture
def inputs(tmp_path):
    roads = {"spacenet5_resnet34": (A, D), "o1": (A, B, C), "o2": (A, B), "o3": (A, B),
             "sam3_unpaved": (C,)}
    return {m: (make_prob(tmp_path / f"{m}.tif", *r), 0.5) for m, r in roads.items()}


def test_combined_adds_agreed_road_and_drops_water_and_lone_road(tmp_path, inputs):
    image = make_image(tmp_path / "image.tif")
    result = fuse.combine(image, inputs, ranking=[])
    s = result["stats"]
    assert s["base"] == "spacenet5_resnet34" and s["excluded"] == ["sam3_unpaved"]
    assert s["min_agree"] == 3 and s["water_checked"] and s["water_pct"] > 5
    width_m, b_m = SIZE * RES, 900 * RES
    assert s["base_km"] == pytest.approx(width_m / 1000, rel=0.1)  # road A only: D was on water
    assert s["added_km"] == pytest.approx(b_m / 1000, rel=0.15)  # road B; C had one model
    props = [f["properties"] for f in result["features"]]
    assert {p["from"] for p in props} == {"spacenet5_resnet34", "added"}
    assert max(p["models_agree"] for p in props) == 4
    assert all(p["models_agree"] == 3 for p in props if p["from"] == "added")
    assert "water removed" in fuse.describe_rule(s)


def test_rgb_image_keeps_everything_of_the_base(tmp_path, inputs):
    image = make_image(tmp_path / "rgb.tif", bands=3)
    s = fuse.combine(image, inputs, ranking=[])["stats"]
    assert not s["water_checked"] and s["water_pct"] is None
    assert s["base_km"] == pytest.approx(2 * SIZE * RES / 1000, rel=0.1)  # A and D
    assert "water not checked" in fuse.describe_rule(s)


def test_alpha_band_is_not_taken_for_near_infrared(tmp_path):
    data = np.full((4, 50, 50), 200, np.uint8)
    path = tmp_path / "rgba.tif"
    with rasterio.open(path, "w", driver="GTiff", width=50, height=50, count=4, dtype="uint8",
                       crs=CRS, transform=from_origin(*ORIGIN, RES, RES)) as dst:
        dst.write(data)
        dst.colorinterp = [ColorInterp.red, ColorInterp.green, ColorInterp.blue, ColorInterp.alpha]
    assert fuse.water_mask(path, (30, 30), 0.5) is None


def test_one_models_own_roads_are_removed_on_water(tmp_path):
    from worker import compare

    image = make_image(tmp_path / "image.tif")
    prob = make_prob(tmp_path / "prob.tif", A, D)
    grid_shape, _, _, gsd = fuse._grid(image)
    water = fuse.water_mask(image, grid_shape, gsd)
    rgb = np.zeros((100, 100, 3), np.uint8)
    km = {}
    for label, mask in (("raw", None), ("masked", water)):
        stats = compare.render_class(prob, "roads", 0.5, rgb, tmp_path / label, water=mask)["stats"]
        km[label] = stats["road_length_km"]
    assert km["raw"] == pytest.approx(2 * SIZE * RES / 1000, rel=0.1)  # A and D
    assert km["masked"] == pytest.approx(SIZE * RES / 1000, rel=0.1)  # A only


def test_scored_ranking_picks_the_base(tmp_path, inputs):
    image = make_image(tmp_path / "image.tif")
    assert fuse.pick_base(list(inputs), ["o2", "o1"]) == "o2"
    assert fuse.pick_base(list(inputs), ["sam3_unpaved"]) == "spacenet5_resnet34"
    s = fuse.combine(image, inputs, ranking=["o1"])["stats"]
    assert s["base"] == "o1" and s["min_agree"] == 3


def test_too_few_models_adds_nothing(tmp_path, inputs):
    image = make_image(tmp_path / "image.tif")
    two = {m: inputs[m] for m in ("spacenet5_resnet34", "o1")}
    s = fuse.combine(image, two, ranking=[])["stats"]
    assert s["min_agree"] is None and s["added_km"] == 0
    assert config.FUSE_MIN_AGREE == 3


# --- Combined buildings -------------------------------------------------------------------
import json  # noqa: E402
import time  # noqa: E402

from rasterio.warp import transform_geom  # noqa: E402
from shapely.geometry import box, mapping  # noqa: E402

THREE = ("mask2former_swinl_building", "changestar_vitb_030", "sam3")


def footprint(x0, y0, w=10, h=8, props=None):
    """A rectangle in the test CRS, as the WGS84 feature that render_class produces."""
    geometry = transform_geom(CRS, "EPSG:4326", mapping(box(ORIGIN[0] + x0, ORIGIN[1] - y0 - h,
                                                            ORIGIN[0] + x0 + w, ORIGIN[1] - y0)))
    return {"type": "Feature", "geometry": geometry,
            "properties": {"class": "building", "area_m2": float(w * h), **(props or {})}}


def model_result(features):
    geo = {"transform": from_origin(*ORIGIN, RES, RES), "crs": rasterio.crs.CRS.from_string(CRS),
           "gsd": (RES, RES)}
    return {"features": features, "geo": geo, "shape": (SIZE, SIZE)}


def building_inputs(**per_model):
    return {m: model_result(per_model.get(m, [])) for m in THREE}


def test_buildings_kept_when_two_models_agree_and_shape_comes_from_the_best(tmp_path):
    inputs = building_inputs(
        mask2former_swinl_building=[footprint(0, 0), footprint(100, 0, 12, 9), footprint(200, 0)],
        changestar_vitb_030=[footprint(1, 0), footprint(101, 0, 12, 9), footprint(300, 0)],
        sam3=[footprint(0, 1), footprint(400, 0), footprint(101, 1, 12, 9)])
    result = fuse.combine_buildings(inputs, ranking=[])
    kept = {f["properties"]["found_by"]: f for f in result["features"]}
    assert len(result["features"]) == 2  # 200, 300 and 400 were drawn by one model each
    everyone = [f for f in result["features"] if f["properties"]["models_agree"] == 3]
    assert len(everyone) == 2
    assert all(f["properties"]["shape_from"] == THREE[0] for f in everyone)
    assert result["stats"]["clusters_by_agreement"] == {1: 3, 2: 0, 3: 2} and result["stats"]["dropped"] == 3
    assert result["stats"]["buildings"] == 2 and "mask2former" in result["stats"]["rule"]
    assert kept  # found_by lists the models in rank order
    assert all(f["properties"]["found_by"] == ",".join(THREE) for f in everyone)


def test_two_of_three_is_enough_and_the_ranking_chooses_the_shape():
    inputs = building_inputs(
        changestar_vitb_030=[footprint(0, 0, 10, 8)], sam3=[footprint(1, 0, 10, 8)])
    result = fuse.combine_buildings(inputs, ranking=["sam3", "changestar_vitb_030"])
    (feature,) = result["features"]
    assert feature["properties"]["models_agree"] == 2
    assert feature["properties"]["found_by"] == "sam3,changestar_vitb_030"
    assert feature["properties"]["shape_from"] == "sam3"  # best by score, not by the default order


def test_footprints_that_barely_touch_are_not_the_same_building():
    inputs = building_inputs(mask2former_swinl_building=[footprint(0, 0, 10, 8)],
                             sam3=[footprint(8, 0, 10, 8)])  # 2 m of overlap: IoU 0.11
    result = fuse.combine_buildings(inputs, ranking=[])
    assert result["features"] == [] and result["stats"]["clusters_by_agreement"][1] == 2


def test_one_model_footprint_cannot_confirm_two_buildings():
    # One large shape from sam3 covers two separate buildings of the other model: it may confirm
    # at most one of them (and only if the overlap is large enough).
    inputs = building_inputs(
        mask2former_swinl_building=[footprint(0, 0, 10, 8), footprint(12, 0, 10, 8)],
        sam3=[footprint(0, 0, 22, 8)])
    result = fuse.combine_buildings(inputs, ranking=[])
    assert all(f["properties"]["models_agree"] <= 2 for f in result["features"])
    assert result["stats"]["clusters_by_agreement"][2] <= 1


def test_all_three_models_are_needed():
    inputs = {m: model_result([footprint(0, 0)]) for m in THREE[:2]}
    with pytest.raises(ValueError, match="missing: sam3"):
        fuse.combine_buildings(inputs, ranking=[])


def test_other_models_are_ignored():
    inputs = building_inputs(**{m: [footprint(0, 0)] for m in THREE})
    inputs["whu_unetpp"] = model_result([footprint(500, 0), footprint(600, 0)])
    result = fuse.combine_buildings(inputs, ranking=["whu_unetpp"])
    assert result["stats"]["models"] == list(THREE) and result["stats"]["buildings"] == 1


def test_thousands_of_buildings_combine_quickly():
    # The first version compared every footprint with every cluster, which does not finish on
    # a real image (tens of thousands of buildings). A spatial index makes it linear.
    rows = [footprint(30 * (i % 80), 20 * (i // 80), 10, 8) for i in range(4800)]
    shifted = [footprint(30 * (i % 80) + 1, 20 * (i // 80), 10, 8) for i in range(4800)]
    inputs = building_inputs(mask2former_swinl_building=rows, changestar_vitb_030=shifted, sam3=rows)
    started = time.monotonic()
    result = fuse.combine_buildings(inputs, ranking=[])
    assert time.monotonic() - started < 20
    assert result["stats"]["buildings"] == 4800 and result["stats"]["dropped"] == 0


def test_building_geopackage_is_readable_and_styled_by_agreement(tmp_path):
    import sqlite3

    from worker import gpkg

    inputs = building_inputs(**{m: [footprint(0, 0), footprint(50, 0)] for m in THREE[:2]})
    inputs["sam3"] = model_result([footprint(0, 1)])
    features = fuse.combine_buildings(inputs, ranking=[])["features"]
    path = tmp_path / "building.gpkg"
    legend = [("3", "Drawn by 3 models", "#ffd600"), ("2", "Drawn by 2 models", "#00dcff")]
    gpkg.write(path, {"type": "FeatureCollection", "features": features}, "building_combined",
               gpkg.categorized_qml("models_agree", legend, "fill"))
    with sqlite3.connect(path) as db:
        rows = db.execute("SELECT models_agree, found_by, area_m2 FROM building_combined "
                          "ORDER BY models_agree DESC").fetchall()
        qml = db.execute("SELECT styleQML FROM layer_styles").fetchone()[0]
        kind = db.execute("SELECT geometry_type_name FROM gpkg_geometry_columns").fetchone()[0]
    assert [r[0] for r in rows] == [3, 2] and rows[0][1] == ",".join(THREE)
    assert kind == "POLYGON" and 'attr="models_agree"' in qml and 'class="SimpleFill"' in qml
    assert "255,214,0,255" in qml


def test_comparison_writes_combined_buildings(tmp_path, monkeypatch, capsys):
    from worker import compare, config as cfg

    from tests.test_compare import FakeModel, make_scene  # same scene and stand-in model

    source, _ = make_scene(tmp_path / "scene.tif", background=90)
    names = ("fa", "fb", "fc")
    monkeypatch.setattr(cfg, "BUILDING_FUSE_MODELS", names)
    for name in names:
        monkeypatch.setitem(cfg.MODELS, name, cfg.ModelSpec(name, {"building": 0.3}, 256, "none", "none"))
        monkeypatch.setitem(models.LOADERS, name, FakeModel)
    monkeypatch.setattr(cfg, "MODEL_DIR", tmp_path / "models")
    monkeypatch.setattr(compare, "run_model", lambda n, image, out_dir, classes, force:
                        predict.run(n, image, out_dir, classes))
    out = tmp_path / "bench"
    monkeypatch.setattr("sys.argv", ["compare", "--images", str(source), "--out", str(out),
                                     "--models", ",".join(names), "--classes", "building"])
    compare.main()

    result = json.loads((out / "summary.json").read_text())
    assert result["combined_buildings_error"] is None and result["combined_buildings_note"] is None
    (combined,) = result["combined_buildings"]
    assert combined["buildings"] == 3 and combined["clusters_by_agreement"]["3"] == 3
    for name in ("building.geojson", "building.gpkg", "building_overlay.png"):
        assert (out / "scene" / "combined" / name).exists(), name
    assert "## Combined buildings" in (out / "report.md").read_text()
    drawn = json.loads((out / "scene/combined/building.geojson").read_text())["features"]
    assert {f["properties"]["models_agree"] for f in drawn} == {3}


def test_comparison_with_only_some_of_the_three_says_so(tmp_path, monkeypatch):
    from worker import compare, config as cfg

    from tests.test_compare import FakeModel, make_scene

    source, _ = make_scene(tmp_path / "scene.tif", background=90)
    monkeypatch.setattr(cfg, "BUILDING_FUSE_MODELS", ("fa", "fb", "fc"))
    for name in ("fa", "fb"):
        monkeypatch.setitem(cfg.MODELS, name, cfg.ModelSpec(name, {"building": 0.3}, 256, "none", "none"))
        monkeypatch.setitem(models.LOADERS, name, FakeModel)
    monkeypatch.setattr(cfg, "MODEL_DIR", tmp_path / "models")
    monkeypatch.setattr(compare, "run_model", lambda n, image, out_dir, classes, force:
                        predict.run(n, image, out_dir, classes))
    out = tmp_path / "bench"
    monkeypatch.setattr("sys.argv", ["compare", "--images", str(source), "--out", str(out),
                                     "--models", "fa,fb", "--classes", "building"])
    compare.main()
    result = json.loads((out / "summary.json").read_text())
    assert result["combined_buildings"] == [] and "missing: fc" in result["combined_buildings_note"]
    assert not (out / "scene" / "combined" / "building.geojson").exists()
