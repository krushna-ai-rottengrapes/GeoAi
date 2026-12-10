"""Model comparison path: predict -> clean -> vectorize -> evaluate. No GPU needed."""

import json

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin
from rasterio.warp import transform_geom
from shapely.geometry import LineString, box, mapping, shape

from worker import config, evaluate, models, postprocess, predict
from worker.surface import SurfaceClassifier as REAL_CLASSIFIER

RES = 0.3
ORIGIN = (500_000, 3_500_000)
CRS = "EPSG:32643"


def make_scene(path, size=1200, background=0):
    """Red squares are buildings; a grey band across the middle is a road."""
    data = np.full((3, size, size), background, np.uint8)
    buildings = [(100, 100, 160, 180), (400, 700, 470, 760), (900, 200, 990, 260)]
    for r0, c0, r1, c1 in buildings:
        data[0, r0:r1, c0:c1] = 255
    data[1, 595:615, :] = 200  # road: 20 px = 6 m wide, horizontal
    with rasterio.open(path, "w", driver="GTiff", width=size, height=size, count=3,
                       dtype="uint8", crs=CRS, transform=from_origin(*ORIGIN, RES, RES)) as dst:
        dst.write(data)
    return path, buildings


class FakeModel:
    def predict(self, tile, classes):
        return {"building": (tile[:, :, 0] > 127).astype(np.float32),
                "roads": (tile[:, :, 1] > 100).astype(np.float32)}


def to_world(row, col):
    return ORIGIN[0] + col * RES, ORIGIN[1] - row * RES


def write_reference(path, geoms):
    features = [{"type": "Feature", "properties": {},
                 "geometry": transform_geom(CRS, "EPSG:4326", mapping(g))} for g in geoms]
    path.write_text(json.dumps({"type": "FeatureCollection", "features": features}))
    return path


@pytest.fixture
def predicted(tmp_path, monkeypatch):
    source, buildings = make_scene(tmp_path / "scene.tif")
    monkeypatch.setitem(config.MODELS, "fake", config.ModelSpec(
        "fake", {"building": 0.3, "roads": 0.6}, 256, "none", "none"))
    monkeypatch.setitem(models.LOADERS, "fake", FakeModel)
    result = predict.run("fake", source, tmp_path / "out")
    return tmp_path, source, buildings, result


def test_predict_writes_aligned_probabilities(predicted):
    tmp_path, source, _, result = predicted
    assert result["classes"] == ["building", "roads"]
    for class_key in ("building", "roads"):
        with rasterio.open(source) as src, \
                rasterio.open(predict.prob_path(tmp_path / "out", class_key)) as prob:
            assert (prob.width, prob.height, prob.transform, prob.crs) == (
                src.width, src.height, src.transform, src.crs)
            values = prob.read(1)
        assert values.max() == 100 and set(np.unique(values)) <= {0, 100}


def test_buildings_vectorize_and_score_perfectly(predicted):
    tmp_path, _, buildings, _ = predicted
    prob, valid, geo = postprocess.read_probability(predict.prob_path(tmp_path / "out", "building"))
    mask = postprocess.clean("building", (prob >= 50) & valid, geo["gsd"])
    features = postprocess.building_features(mask, geo)
    assert len(features) == 3
    areas = sorted(f["properties"]["area_m2"] for f in features)
    expected = sorted((r1 - r0) * (c1 - c0) * RES * RES for r0, c0, r1, c1 in buildings)
    assert areas == pytest.approx(expected, rel=0.05)

    reference = [box(*to_world(r1, c0), *to_world(r0, c1)) for r0, c0, r1, c1 in buildings]
    ref_file = write_reference(tmp_path / "scene.building.geojson", reference)
    scores = evaluate.building_metrics(mask, valid, evaluate.load_reference(ref_file, geo["crs"]), geo)
    assert scores["instance_f1"] == 1.0 and scores["pixel_iou"] > 0.95


def test_missed_and_extra_buildings_lower_the_score(predicted):
    tmp_path, _, buildings, _ = predicted
    prob, valid, geo = postprocess.read_probability(predict.prob_path(tmp_path / "out", "building"))
    mask = postprocess.clean("building", (prob >= 50) & valid, geo["gsd"])
    # Reference: the first two real buildings plus one the model cannot see.
    reference = [box(*to_world(r1, c0), *to_world(r0, c1)) for r0, c0, r1, c1 in buildings[:2]]
    reference.append(box(*to_world(1100, 1000), *to_world(1050, 1080)))
    scores = evaluate.building_metrics(mask, valid, reference, geo)
    assert scores["matched_buildings"] == 2
    assert scores["instance_precision"] == pytest.approx(2 / 3)
    assert scores["instance_recall"] == pytest.approx(2 / 3)


def test_road_becomes_one_centreline(predicted):
    tmp_path, _, _, _ = predicted
    prob, valid, geo = postprocess.read_probability(predict.prob_path(tmp_path / "out", "roads"))
    mask = postprocess.clean("roads", (prob >= 50) & valid, geo["gsd"])
    features = postprocess.road_features(mask, geo)
    length = sum(f["properties"]["length_m"] for f in features)
    assert 1200 * RES * 0.9 < length < 1200 * RES * 1.05

    centre = LineString([to_world(605, 0), to_world(605, 1199)])
    scores = evaluate.road_metrics(mask, valid, [centre], geo)
    assert scores["relaxed_completeness"] > 0.95 and scores["relaxed_correctness"] > 0.95

    far = LineString([to_world(200, 0), to_world(200, 1199)])  # a road the model missed
    scores = evaluate.road_metrics(mask, valid, [far], geo)
    assert scores["relaxed_f1"] == 0.0


def test_skeleton_tracing_splits_at_junctions():
    skeleton = np.zeros((41, 41), bool)
    skeleton[20, 0:41] = True  # horizontal
    skeleton[0:20, 20] = True  # vertical arm meeting it: a T junction
    paths, junction = postprocess.trace_skeleton(skeleton)
    assert len(paths) == 3
    assert {q for path in paths for q in path} <= set(zip(*np.nonzero(skeleton)))
    covered = {q for path in paths for q in path} | set(junction)
    assert covered == set(zip(*np.nonzero(skeleton)))
    meeting = {junction[p] for path in paths for p in (path[0], path[-1]) if p[0] in (19, 20)
               and 19 <= p[1] <= 21}
    assert len(meeting) == 1  # all three arms end at the same junction


def test_skeleton_loop_without_junction():
    skeleton = np.zeros((20, 20), bool)
    skeleton[5, 5:15] = skeleton[14, 5:15] = skeleton[5:15, 5] = skeleton[5:15, 14] = True
    paths, _ = postprocess.trace_skeleton(skeleton)
    assert sum(len(p) - 1 for p in paths) >= skeleton.sum() - 4  # traced all the way round


def test_every_configured_model_has_a_loader():
    assert set(models.LOADERS) == set(config.MODELS)
    for name, spec in config.MODELS.items():
        assert set(spec.classes) <= {"building", "roads"}, name
        assert name.startswith("sam3") or any(name in known for known in (
            config.SAM_ROAD_FILES, config.URL_FILES, models.HF_REPOS, config.TRAINED_FILES))


def test_compare_end_to_end(tmp_path, monkeypatch):
    from worker import compare

    source, buildings = make_scene(tmp_path / "scene.tif")
    refs = tmp_path / "refs"
    refs.mkdir()
    write_reference(refs / "scene.building.geojson",
                    [box(*to_world(r1, c0), *to_world(r0, c1)) for r0, c0, r1, c1 in buildings])
    write_reference(refs / "scene.roads.geojson", [LineString([to_world(605, 0), to_world(605, 1199)])])

    class Blurry(FakeModel):  # weaker model: finds only the road
        def predict(self, tile, classes):
            probs = super().predict(tile, classes)
            return {"building": probs["building"] * 0.2, "roads": probs["roads"]}

    for name, loader in (("fake", FakeModel), ("blurry", Blurry)):
        monkeypatch.setitem(config.MODELS, name, config.ModelSpec(
            name, {"building": 0.3, "roads": 0.6}, 256, "none", "none"))
        monkeypatch.setitem(models.LOADERS, name, loader)
    monkeypatch.setattr(config, "MODEL_DIR", tmp_path / "models")
    monkeypatch.setattr(config, "MIN_REFERENCE_FEATURES", {"building": 1, "roads": 1})
    monkeypatch.setattr(compare, "run_model",
                        lambda name, image, out_dir, classes, force: predict.run(name, image, out_dir, classes))
    out = tmp_path / "bench"
    monkeypatch.setattr("sys.argv", ["compare", "--images", str(source), "--out", str(out),
                                     "--models", "fake,blurry", "--reference", str(refs), "--promote"])
    compare.main()

    summary = json.loads((out / "summary.json").read_text())["summary"]
    assert summary["building"]["ranking"][0]["model"] == "fake"
    assert summary["building"]["ranking"][0]["instance_f1"] == 1.0
    assert summary["building"]["ranking"][1]["instance_f1"] == 0.0
    assert summary["roads"]["ranking"][0]["relaxed_f1"] > 0.95
    assert json.loads((tmp_path / "models" / "selected.json").read_text())["building"]["model"] == "fake"
    for name in ("report.md", "scores.csv", "scene/compare_building.png", "scene/compare_roads.png",
                 "scene/fake/building.geojson", "scene/fake/roads_overlay.png"):
        assert (out / name).exists(), name
    assert "| fake |" in (out / "report.md").read_text()


def test_sparse_reference_is_not_ranked(tmp_path, monkeypatch):
    from worker import compare

    source, buildings = make_scene(tmp_path / "scene.tif")
    refs = tmp_path / "refs"
    refs.mkdir()
    r0, c0, r1, c1 = buildings[0]
    write_reference(refs / "scene.building.geojson", [box(*to_world(r1, c0), *to_world(r0, c1))])
    monkeypatch.setitem(config.MODELS, "fake", config.ModelSpec(
        "fake", {"building": 0.3}, 256, "none", "none"))
    monkeypatch.setitem(models.LOADERS, "fake", FakeModel)
    monkeypatch.setattr(compare, "run_model",
                        lambda name, image, out_dir, classes, force: predict.run(name, image, out_dir, classes))
    out = tmp_path / "bench"
    monkeypatch.setattr("sys.argv", ["compare", "--images", str(source), "--out", str(out),
                                     "--models", "fake", "--classes", "building", "--reference", str(refs)])
    compare.main()
    result = json.loads((out / "summary.json").read_text())
    assert result["scored"] is False and result["summary"]["building"]["ranking"] == []
    assert "only 1 building" in result["notes"][0]["text"]
    assert "Not scored" in (out / "report.md").read_text()


def test_oversized_image_is_detected_but_not_scored(tmp_path, monkeypatch):
    from worker import compare

    source, buildings = make_scene(tmp_path / "scene.tif")
    refs = tmp_path / "refs"
    refs.mkdir()
    write_reference(refs / "scene.building.geojson",
                    [box(*to_world(r1, c0), *to_world(r0, c1)) for r0, c0, r1, c1 in buildings])
    monkeypatch.setitem(config.MODELS, "fake", config.ModelSpec(
        "fake", {"building": 0.3}, 256, "none", "none"))
    monkeypatch.setitem(models.LOADERS, "fake", FakeModel)
    monkeypatch.setattr(config, "MIN_REFERENCE_FEATURES", {"building": 1, "roads": 1})
    monkeypatch.setattr(config, "EVAL_MAX_PIXELS", 1000)
    monkeypatch.setattr(compare, "run_model",
                        lambda name, image, out_dir, classes, force: predict.run(name, image, out_dir, classes))
    out = tmp_path / "bench"
    monkeypatch.setattr("sys.argv", ["compare", "--images", str(source), "--out", str(out),
                                     "--models", "fake", "--classes", "building", "--reference", str(refs)])
    compare.main()
    result = json.loads((out / "summary.json").read_text())
    assert result["scored"] is False and "pixels" in result["notes"][0]["text"]
    assert (out / "scene" / "fake" / "building.geojson").exists()
    assert (out / "scene" / "compare_building.png").exists()


def test_very_fine_imagery_is_averaged_before_vectors(tmp_path):
    path = tmp_path / "prob.tif"
    values = np.zeros((600, 1000), np.uint8)
    values[:, 500:] = 100  # right half is certain
    values[:60, :60] = config.PROB_NODATA  # one nodata corner (two 10x10 blocks wide)
    transform = from_origin(500000, 2000000, 0.03, 0.03)
    with rasterio.open(path, "w", driver="GTiff", width=1000, height=600, count=1, dtype="uint8",
                       crs="EPSG:32643", transform=transform, nodata=config.PROB_NODATA) as dst:
        dst.write(values, 1)
    prob, valid, geo = postprocess.read_probability(path)
    assert prob.shape == (60, 100)  # 3 cm -> 0.3 m
    assert geo["gsd"] == pytest.approx((0.3, 0.3)) and geo["transform"].a == pytest.approx(0.3)
    assert geo["transform"].c == transform.c and geo["transform"].f == transform.f
    assert prob[30, 10] == 0 and prob[30, 90] == 100
    assert not valid[:6, :6].any() and valid[6:, 6:].all()


def test_osm_reference_is_one_request_and_cached(tmp_path, monkeypatch):
    from worker import reference

    source, _ = make_scene(tmp_path / "scene.tif")
    calls = []
    elements = [
        {"type": "way", "id": 1, "tags": {"building": "yes"},
         "geometry": [{"lon": 0, "lat": 0}, {"lon": 1, "lat": 0}, {"lon": 1, "lat": 1}, {"lon": 0, "lat": 0}]},
        {"type": "way", "id": 2, "tags": {"highway": "residential"},
         "geometry": [{"lon": 0, "lat": 0}, {"lon": 1, "lat": 1}]},
        {"type": "way", "id": 3, "tags": {"highway": "footway"},  # not a road type
         "geometry": [{"lon": 0, "lat": 0}, {"lon": 1, "lat": 1}]},
    ]
    monkeypatch.setattr(reference, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(reference, "_query", lambda body, deadline: calls.append(body) or elements)
    first = reference.fetch(source, tmp_path / "a", stem="scene")
    assert len(calls) == 1 and "building" in calls[0] and "highway" in calls[0]
    assert [f["properties"]["osm_id"] for f in json.loads(first["building"].read_text())["features"]] == [1]
    assert [f["properties"]["osm_id"] for f in json.loads(first["roads"].read_text())["features"]] == [2]
    second = reference.fetch(source, tmp_path / "b", stem="scene")  # another comparison folder
    assert len(calls) == 1 and second["roads"].read_text() == first["roads"].read_text()


def test_osm_download_gives_up_at_the_deadline(monkeypatch):
    import time as time_module
    import urllib.error

    from worker import reference

    def busy(request, timeout):
        raise urllib.error.HTTPError(request.full_url, 502, "Bad Gateway", None, None)

    monkeypatch.setattr(reference.urllib.request, "urlopen", busy)
    monkeypatch.setattr(reference.time, "sleep", lambda s: None)
    with pytest.raises(RuntimeError, match="failed on every server"):
        reference._query("x", time_module.monotonic() + 60)
    with pytest.raises(RuntimeError, match="gave up"):
        reference._query("x", time_module.monotonic() + 1)


class FakeSession:
    """Stands in for the SUSformer ONNX file: reports every road as unpaved, and records inputs."""

    def __init__(self):
        self.shapes = []

    def run(self, outputs, feeds):
        batch = feeds["image"]
        self.shapes.append(batch.shape)
        return [np.array([[2.0, -2.0]], np.float32)]  # class order: unpaved, paved


def make_classifier():
    classifier = object.__new__(REAL_CLASSIFIER)
    classifier.session, classifier.input_name = FakeSession(), "image"
    return classifier


def test_surface_cuts_patches_along_a_road_and_labels_it(tmp_path, monkeypatch):
    source, _ = make_scene(tmp_path / "scene.tif", background=90)
    monkeypatch.setitem(config.MODELS, "fake", config.ModelSpec(
        "fake", {"building": 0.3, "roads": 0.6}, 256, "none", "none"))
    monkeypatch.setitem(models.LOADERS, "fake", FakeModel)
    predict.run("fake", source, tmp_path / "out")
    prob, valid, geo = postprocess.read_probability(predict.prob_path(tmp_path / "out", "roads"))
    mask = postprocess.clean("roads", prob >= 50, geo["gsd"])
    features = postprocess.vectorize("roads", mask, geo)
    classifier = make_classifier()
    labels = classifier.classify(source, features)
    assert [l["surface"] for l in labels] == ["unpaved"] * len(features)
    assert all(l["p_unpaved"] > 0.9 and 2 <= l["patches"] <= 4 for l in labels)
    assert all(shape[1:] == (3, 256, 256) and shape[0] <= 4 for shape in classifier.session.shapes)

    from worker import surface

    out = surface.collection(features, labels)
    first = out["features"][0]["properties"]
    assert first["surface"] == "unpaved" and first["stroke"] == config.SURFACE_COLORS["unpaved"]
    assert out["properties"]["legend"] == config.SURFACE_COLORS
    totals = surface.summarize(features, labels)
    assert totals["unpaved_km"] > 0 and totals["paved_km"] == 0
    rgb = np.zeros((300, 300, 3), np.uint8)
    picture = surface.draw(rgb, features, labels, geo, prob.shape)
    assert picture.size == (300, 300) and np.asarray(picture)[..., 0].max() > 200  # orange-brown pixels

    # GeoPackage with its QGIS style inside, so QGIS colours the lines by surface on opening.
    import sqlite3

    import shapely
    labels[-1] = {"surface": "paved", "p_unpaved": 0.1, "patches": 3}
    gpkg = tmp_path / "roads_surface.gpkg"
    surface.write_geopackage(gpkg, surface.collection(features, labels))
    with sqlite3.connect(gpkg) as db:
        assert db.execute("PRAGMA application_id").fetchone()[0] == 0x47504B47
        rows = db.execute("SELECT geom, surface, p_unpaved FROM roads_surface ORDER BY fid").fetchall()
        qml, default = db.execute("SELECT styleQML, useAsDefault FROM layer_styles").fetchone()
        srs = db.execute("SELECT srs_id FROM gpkg_geometry_columns").fetchone()[0]
    assert len(rows) == len(features) and rows[-1][1:] == ("paved", 0.1) and srs == 4326
    blob = rows[0][0]
    assert blob[:2] == b"GP" and shapely.from_wkb(blob[8:]).equals(shape(features[0]["geometry"]))
    assert default == 1 and 'attr="surface"' in qml and "217,119,6,255" in qml


def test_a_road_over_blank_imagery_stays_unknown(tmp_path):
    from worker import surface

    path = tmp_path / "blank.tif"
    with rasterio.open(path, "w", driver="GTiff", width=600, height=600, count=3, dtype="uint8",
                       crs=CRS, transform=from_origin(*ORIGIN, RES, RES)) as dst:
        dst.write(np.zeros((3, 600, 600), np.uint8))
    line = {"type": "Feature", "properties": {"length_m": 100.0},
            "geometry": transform_geom(CRS, "EPSG:4326", mapping(LineString(
                [to_world(300, 20), to_world(300, 580)])))}
    labels = make_classifier().classify(path, [line])
    assert labels == [{"surface": "unknown", "p_unpaved": None, "patches": 0}]


def test_compare_streams_each_model_and_labels_surface(tmp_path, monkeypatch, capsys):
    from worker import compare, surface

    source, _ = make_scene(tmp_path / "scene.tif", background=90)
    for name in ("fake", "fake2"):
        monkeypatch.setitem(config.MODELS, name, config.ModelSpec(
            name, {"building": 0.3, "roads": 0.6}, 256, "none", "none"))
        monkeypatch.setitem(models.LOADERS, name, FakeModel)
    monkeypatch.setattr(config, "MODEL_DIR", tmp_path / "models")
    monkeypatch.setattr(compare, "run_model",
                        lambda name, image, out_dir, classes, force: predict.run(name, image, out_dir, classes))
    monkeypatch.setattr(surface, "SurfaceClassifier", make_classifier)
    out = tmp_path / "bench"
    monkeypatch.setattr("sys.argv", ["compare", "--images", str(source), "--out", str(out),
                                     "--models", "fake,fake2", "--surface"])
    compare.main()

    lines = capsys.readouterr().out.splitlines()
    done = [json.loads(l[len("MODEL_DONE "):]) for l in lines if l.startswith("MODEL_DONE ")]
    assert [d["model"] for d in done] == ["fake", "fake2"]
    assert done[0]["classes"]["building"]["buildings"] == 3 and done[0]["surface"]["unpaved_km"] > 0
    first_done = next(i for i, l in enumerate(lines) if l.startswith("MODEL_DONE "))
    assert not any("scoring" in l and l.startswith("PROGRESS") for l in lines[:first_done])
    for name in ("scene/fake/roads_surface.geojson", "scene/fake2/roads_surface_overlay.png",
                 "scene/compare_surface.png", "scene/image.png", "scene/fake/building_overlay.png"):
        assert (out / name).exists(), name
    colored = json.loads((out / "scene/fake/roads_surface.geojson").read_text())
    assert {f["properties"]["surface"] for f in colored["features"]} == {"unpaved"}
    result = json.loads((out / "summary.json").read_text())
    assert [s["model"] for s in result["surface"]] == ["fake", "fake2"] and result["surface_error"] is None
    # Two road models -> one combined network, labelled paved / unpaved too.
    assert result["combined_error"] is None and len(result["combined"]) == 1
    combined = result["combined"][0]
    assert combined["base"] == "fake" and combined["road_lines"] >= 1 and combined["surface"]["gpkg"]
    for name in ("scene/combined/roads.geojson", "scene/combined/roads_overlay.png",
                 "scene/combined/roads_surface.gpkg"):
        assert (out / name).exists(), name
    assert "Combined roads" in (out / "report.md").read_text()


def test_surface_failure_is_reported_not_fatal(tmp_path, monkeypatch, capsys):
    from worker import compare, surface

    source, _ = make_scene(tmp_path / "scene.tif", background=90)
    monkeypatch.setitem(config.MODELS, "fake", config.ModelSpec(
        "fake", {"roads": 0.6}, 256, "none", "none"))
    monkeypatch.setitem(models.LOADERS, "fake", FakeModel)
    monkeypatch.setattr(config, "MODEL_DIR", tmp_path / "models")
    monkeypatch.setattr(compare, "run_model",
                        lambda name, image, out_dir, classes, force: predict.run(name, image, out_dir, classes))

    def broken():
        raise RuntimeError("no weights")

    monkeypatch.setattr(surface, "SurfaceClassifier", broken)
    out = tmp_path / "bench"
    monkeypatch.setattr("sys.argv", ["compare", "--images", str(source), "--out", str(out),
                                     "--models", "fake", "--classes", "roads", "--surface"])
    compare.main()
    result = json.loads((out / "summary.json").read_text())
    assert "no weights" in result["surface_error"] and result["surface"] == []
    assert (out / "scene/fake/roads_overlay.png").exists()
    done = [l for l in capsys.readouterr().out.splitlines() if l.startswith("MODEL_DONE ")]
    assert "no weights" in json.loads(done[0][len("MODEL_DONE "):])["surface_error"]


def test_download_takes_one_member_of_a_zip_and_checks_it(tmp_path, monkeypatch):
    import hashlib
    import io
    import urllib.request
    import zipfile

    payload = b"weights" * 1000
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("other.txt", b"x")
        archive.writestr("model.th", payload)
    monkeypatch.setattr(urllib.request, "urlopen", lambda url, timeout: io.BytesIO(buffer.getvalue()))
    target = tmp_path / "w" / "model.th"
    models._download("http://x/zip", target, hashlib.sha256(payload).hexdigest(), "model.th")
    assert target.read_bytes() == payload
    assert [p.name for p in target.parent.iterdir()] == ["model.th"]  # no temp files left
    bad = tmp_path / "w" / "bad.th"
    with pytest.raises(OSError, match="Checksum"):
        models._download("http://x/zip", bad, "0" * 64, "model.th")
    assert not bad.exists() and [p.name for p in target.parent.iterdir()] == ["model.th"]


def test_tile_messages_become_progress_text():
    from worker import compare

    stage = compare.tile_stage("sam3", "  SAM 3 text prompts (zero-shot) @ 0.3 m: tile 100/400\n", 300.0)
    assert stage == "running sam3: tile 100 of 400, about 15 min left"
    assert compare.tile_stage("sam3", "  x: tile 2/400", 5.0) == "running sam3: tile 2 of 400"
    assert compare.tile_stage("sam3", "  x: tile 400/400", 900.0) == "running sam3: tile 400 of 400"
    assert compare.tile_stage("sam3", "  x: tile 390/400", 900.0).endswith("under 1 min left")
    assert compare.tile_stage("sam3", "Loading weights: 100%", 3.0) is None


def test_run_model_passes_messages_on_and_reports_tiles(tmp_path, monkeypatch, capsys):
    from worker import compare

    script = tmp_path / "fake_predict.py"
    script.write_text(
        "import json, sys\n"
        "out = sys.argv[sys.argv.index('--out') + 1]\n"
        "import pathlib; pathlib.Path(out).mkdir(parents=True, exist_ok=True)\n"
        "print('  fake: tile 1/10', flush=True); print('  fake: tile 6/10', flush=True)\n"
        "pathlib.Path(out, 'predict.json').write_text(json.dumps({'classes': ['roads']}))\n")
    monkeypatch.setitem(config.MODELS, "fake", config.ModelSpec(
        "fake", {"roads": 0.3}, 256, "none", "none"))
    real_popen = compare.subprocess.Popen
    monkeypatch.setattr(compare.subprocess, "Popen", lambda command, **kw: real_popen(
        [command[0], str(script), *command[3:]], **kw))  # run the stand-in instead of worker.predict
    compare.report_progress(2, 9, "x")
    capsys.readouterr()
    result = compare.run_model("fake", tmp_path / "a.tif", tmp_path / "out", ["roads"], True)
    out = capsys.readouterr().out
    assert result == {"classes": ["roads"]} and "fake: tile 6/10" in out and "fake: done in" in out
    progress = [json.loads(l[len("PROGRESS "):]) for l in out.splitlines() if l.startswith("PROGRESS ")]
    assert progress[-1]["done"] == 2 and progress[-1]["total"] == 9  # same step counts as before
    assert progress[-1]["stage"].startswith("running fake: tile 6 of 10, about")


def test_output_survives_characters_the_windows_console_lacks(monkeypatch):
    import io
    import sys

    from worker import compare

    raw = io.BytesIO()
    console = io.TextIOWrapper(raw, encoding="cp1252")  # what python.exe gets over SSH
    monkeypatch.setattr(sys, "stdout", console)
    compare.safe_output()
    print("Fetching 4 files:  50%|\u2588\u2588\u2588     | 2/4", flush=True)
    assert "\u2588".encode() in raw.getvalue()
