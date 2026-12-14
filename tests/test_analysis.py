"""Analysis host tools: workspace safety, GeoNeMo's change script, vision protocol, sandbox,
and one answer at a time per conversation."""

import base64
import hashlib
import json
import shutil
import subprocess
import uuid
from contextlib import nullcontext
from types import SimpleNamespace

import numpy as np
import pytest
import rasterio
from geonemo.client.artifacts import KnowledgeArtifact
from rasterio.io import MemoryFile
from rasterio.transform import from_origin
from rasterio.windows import Window
from rasterio.windows import bounds as window_bounds

from app import (
    analysis_tools,
    change_results,
    config,
    orchestrator,
    sandbox,
    skill_scripts,
    vision,
)
from app import workspace as workspace_module
from app.workspace import Workspace, WorkspaceError


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "WORKSPACES_DIR", tmp_path)
    return Workspace(uuid.uuid4().hex)


def stage_synthetic(workspace, name, record_id, changed=False):
    """A 64x64 RGB GeoTIFF in UTM 43N, recorded in the manifest as if staged from GeoNeMo."""
    workspace.staged.mkdir(parents=True, exist_ok=True)
    data = np.full((3, 64, 64), 90, dtype=np.uint8)
    data += np.arange(64, dtype=np.uint8)[None, None, :]  # Texture, so normalization is defined.
    if changed:
        data[:, 24:40, 24:40] = 250
    profile = {"driver": "GTiff", "width": 64, "height": 64, "count": 3, "dtype": "uint8",
               "crs": "EPSG:32643", "transform": from_origin(500000, 2970000, 0.5, 0.5)}
    with rasterio.open(workspace.staged / name, "w", **profile) as dst:
        dst.write(data)
    manifest = workspace.manifest()
    manifest[name] = {"collection": "test", "record_id": record_id, "asset_id": "source",
                      "media_contract_version": "2.0", "media_type": "image/tiff",
                      "media_role": "source", "georeferencing_method": "affine_crs",
                      "sha256": hashlib.sha256((workspace.staged / name).read_bytes()).hexdigest(),
                      "window": {"x": 0, "y": 0, "width": 64, "height": 64,
                                 "output_width": 64, "output_height": 64}}
    (workspace.staged / "manifest.json").write_text(json.dumps(manifest))


def test_workspace_rejects_bad_ids_and_escapes(workspace):
    with pytest.raises(WorkspaceError):
        Workspace("../etc")
    for path in ("../secret", "/etc/passwd", "outputs/../../x"):
        with pytest.raises(WorkspaceError):
            workspace.resolve(path)


@pytest.mark.skipif(shutil.which(config.UV_BIN) is None, reason="uv is not installed")
def test_change_analysis_detects_planted_change(workspace):
    stage_synthetic(workspace, "before.tif", "scene-a")
    stage_synthetic(workspace, "after.tif", "scene-b", changed=True)
    result = skill_scripts.analyze_change(workspace, "staged/before.tif", "staged/after.tif")
    assert result["ok"], result.get("error")
    assert result["status"] == "detected"
    assert result["data"]["before"]["record_id"] == "scene-a"
    assert {item["path"].rsplit("/", 1)[-1] for item in result["artifacts"]} == {
        "difference.png", "change-mask.png", "result.json"}


@pytest.mark.skipif(shutil.which(config.UV_BIN) is None, reason="uv is not installed")
def test_report_renders_the_saved_change_result(workspace):
    stage_synthetic(workspace, "before.tif", "scene-a")
    stage_synthetic(workspace, "after.tif", "scene-b", changed=True)
    change = skill_scripts.analyze_change(workspace, "staged/before.tif", "staged/after.tif")
    paths = {item["path"].rsplit("/", 1)[-1]: item["path"] for item in change["artifacts"]}
    report = skill_scripts.render_report(workspace, paths["result.json"], "Test change",
                                         [{"file": paths["change-mask.png"], "label": "Mask"}])
    assert report["ok"], report.get("error")
    assert {"report.md", "report.html"} <= {item["path"].rsplit("/", 1)[-1]
                                            for item in report["artifacts"]}


class FakeLayers:
    """The part of GeoNeMo's layers client that change_results uses, recording what it is sent."""

    def __init__(self):
        self.records, self.uploads, self.derived = [], {}, []

    def get(self, collection, layer):
        return SimpleNamespace(version_id=f"{layer}-v1")

    def ingest(self, collection, layer, batch):
        self.records += batch.items
        return SimpleNamespace(revisions={item.id: f"rev-{item.id}" for item in batch.items})

    def upload_asset(self, collection, layer, record_id, asset_id, upload):
        self.uploads[asset_id] = base64.b64decode(upload.content_base64)

    def read(self, collection, layer, record_id):
        return SimpleNamespace(id=record_id, layer_version=f"{layer}-v1",
                               revision_id=f"rev-{record_id}")

    def register_derived(self, registration):
        self.derived.append(registration)
        return SimpleNamespace(id="derived-1")


@pytest.fixture
def geonemo_layers(monkeypatch):
    layers = FakeLayers()
    acquired = {"scene-a": "2022-10-12T05:54:22Z", "scene-b": "2025-03-05T05:39:56Z"}
    monkeypatch.setattr(change_results.geonemo, "sdk", lambda: nullcontext(
        SimpleNamespace(layers=layers)))
    monkeypatch.setattr(change_results.geonemo, "request", lambda method, route: {
        "metadata": {"acquired_start": acquired[route.rsplit("/", 1)[-1]]}})
    return layers


def change_result(workspace):
    stage_synthetic(workspace, "before.tif", "scene-a")
    stage_synthetic(workspace, "after.tif", "scene-b", changed=True)
    change = skill_scripts.analyze_change(workspace, "staged/before.tif", "staged/after.tif")
    return next(item["path"] for item in change["artifacts"] if item["path"].endswith(".json"))


@pytest.mark.skipif(shutil.which(config.UV_BIN) is None, reason="uv is not installed")
def test_a_change_result_is_stored_with_its_files_and_lineage(workspace, geonemo_layers):
    result = change_result(workspace)
    stored = change_results.store(workspace, result)
    (record,) = geonemo_layers.records
    assert record.properties["status"] == "detected"
    assert record.properties["before_acquired_at"] == "2022-10-12T05:54:22Z"
    assert {asset.id for asset in record.assets} == {"result", "difference", "change-mask"}
    for asset in record.assets:  # Every declared file was uploaded with the declared bytes.
        content = geonemo_layers.uploads[asset.id]
        assert hashlib.sha256(content).hexdigest() == asset.content_digest
    (lineage,) = geonemo_layers.derived
    assert [pin.record_id for pin in lineage.manifest.inputs] == ["scene-a", "scene-b"]
    assert lineage.manifest.output_digest == stored["assets"]["result"]["sha256"]


@pytest.mark.skipif(shutil.which(config.UV_BIN) is None, reason="uv is not installed")
def test_published_change_finding_takes_its_facts_from_the_result(workspace, geonemo_layers,
                                                                   monkeypatch):
    result = change_result(workspace)
    committed = {}
    monkeypatch.setattr(orchestrator.bridge, "call_tool",
                        lambda name, arguments: committed.update(arguments) or {"ok": True})

    published = orchestrator._gkb_publish({
        "kind": "observation", "title": "Change in the test window", "summary": "Changed.",
        "finding": "A block changed.", "confidence": 0.6, "from_result": result,
        "user_requested_publication": True}, workspace)
    assert published["ok"]
    metadata = KnowledgeArtifact.parse(committed["markdown"]).metadata
    assert metadata["measures"]["changed_area"]["unit"] == "km2"
    assert "analyze_change.py" in metadata["measures"]["changed_area"]["method"]
    assert metadata["valid_time"] == {"from": "2022-10-12T05:54:22Z",
                                      "to": "2025-03-05T05:39:56Z"}
    assert metadata["geometry"]["type"] == "Polygon"
    assert metadata["run"]["lineage"] == "derived-1"
    uris = {item["uri"].rsplit("/", 1)[-1]: item for item in metadata["evidence"]}
    assert {"scene-a", "scene-b", "before.tif", "after.tif", "result", "difference",
            "change-mask"} <= set(uris)
    assert uris["result"]["uri"].startswith("layer://vistaflow-aoi/change-results/")
    assert uris["before.tif"]["sha256"] == workspace.manifest()["before.tif"]["sha256"]
    assert "pixel window" in uris["after.tif"]["role"]


@pytest.mark.skipif(shutil.which(config.UV_BIN) is None, reason="uv is not installed")
def test_raster_overlap_of_identical_extents_is_complete(workspace):
    stage_synthetic(workspace, "a.tif", "scene-a")
    stage_synthetic(workspace, "b.tif", "scene-b")
    result = skill_scripts.raster_overlap(workspace, ["staged/a.tif", "staged/b.tif"])
    assert result["ok"], result.get("error")
    assert result["status"] == "complete"


@pytest.mark.skipif(shutil.which(config.UV_BIN) is None, reason="uv is not installed")
def test_offline_discovery_and_assessment_scripts(workspace):
    square = {"type": "Polygon", "coordinates": [[[0, 0], [1, 0], [1, 1], [0, 1], [0, 0]]]}
    selected = skill_scripts.run("region_footprints", "select", {"region": square, "records": [
        {"collection": "c", "record_id": "inside", "geometry": square},
        {"collection": "c", "record_id": "broken", "geometry": None}]}, workspace)
    assert [item["record_id"] for item in selected["data"]["selected"]] == ["inside"]
    assert [item["record_id"] for item in selected["data"]["unverified"]] == ["broken"]

    history = [{"artifact_id": f"gkb_{index}", "measures": {"area": {"value": value, "unit": "km2"}}}
               for index, value in enumerate((1.0, 1.1, 0.9, 1.05))]
    assessed = skill_scripts.run("assess_measurements", "assess", {
        "current": {"area": {"value": 5.0, "unit": "km2"}}, "history": history,
        "history_complete": True, "minimum_samples": 3}, workspace)
    assert assessed["data"]["assessments"]["area"]["status"] == "deviates"


def test_change_analysis_refuses_the_same_record(workspace):
    stage_synthetic(workspace, "a.tif", "scene-a")
    with pytest.raises(WorkspaceError):
        skill_scripts.analyze_change(workspace, "staged/a.tif", "staged/a.tif")


def test_staging_reports_the_change_script_bounds(workspace, monkeypatch):
    def staged(width, height, bands):
        return lambda *args: {"raster": {"width": width, "height": height,
                                         "bands": [{}] * bands}}

    arguments = {"collection": "imagery", "record_id": "scene"}
    monkeypatch.setattr(workspace, "stage_raster", staged(4532, 4508, 3))
    too_big = analysis_tools._stage(workspace, arguments)  # 61 M values: the Mar 2025 scene.
    assert not too_big["fits_change_analysis"] and "61,290,768" in too_big["change_analysis_note"]
    monkeypatch.setattr(workspace, "stage_raster", staged(2000, 2000, 3))
    assert analysis_tools._stage(workspace, arguments)["fits_change_analysis"]


def test_one_answer_at_a_time_per_conversation():
    with orchestrator._exclusive("a" * 32):
        with pytest.raises(orchestrator.OrchestratorError) as busy, \
                orchestrator._exclusive("a" * 32):
            pass
        assert busy.value.status_code == 409
        with orchestrator._exclusive("b" * 32):  # Other conversations are not blocked.
            pass
    with orchestrator._exclusive("a" * 32):  # Released after the first answer.
        pass


def test_a_bbox_cuts_scenes_of_different_grids_to_the_same_ground():
    bbox = [75.7330, 26.8460, 75.7380, 26.8500]
    windows, grounds = [], []
    for origin, pixel in (((572300.0, 2970700.0), 0.366), ((572452.56, 2970531.31), 0.309)):
        profile = {"driver": "GTiff", "width": 4600, "height": 4600, "count": 1, "dtype": "uint8",
                   "crs": "EPSG:32643", "transform": from_origin(*origin, pixel, pixel)}
        with MemoryFile() as memory, memory.open(**profile) as src:
            window = workspace_module.window_covering(src, bbox)
            windows.append(window)
            grounds.append(window_bounds(Window(window["x"], window["y"], window["width"],
                                                window["height"]), src.transform))
        assert window["output_width"] * window["output_height"] <= \
            config.STAGE_WINDOW_MAX_OUTPUT_PIXELS
    assert (windows[0]["x"], windows[0]["y"]) != (windows[1]["x"], windows[1]["y"])
    for a, b in zip(*grounds, strict=True):  # Different pixels, the same ground (within a pixel).
        assert abs(a - b) <= 0.366


def test_a_bbox_outside_the_raster_is_refused():
    profile = {"driver": "GTiff", "width": 64, "height": 64, "count": 1, "dtype": "uint8",
               "crs": "EPSG:32643", "transform": from_origin(500000, 2970000, 0.5, 0.5)}
    with MemoryFile() as memory, memory.open(**profile) as src, \
            pytest.raises(WorkspaceError, match="does not overlap"):
        workspace_module.window_covering(src, [10.0, 10.0, 10.1, 10.1])


def test_supersedes_must_name_a_finding_of_this_project(workspace, monkeypatch):
    projects = {"gkb_OURS": "vistaflow", "gkb_THEIRS": "other"}
    monkeypatch.setattr(config, "GEONEMO_PROJECT_ID", "vistaflow")
    monkeypatch.setattr(orchestrator.geonemo, "request", lambda method, route: {
        "metadata": {"project_id": projects[route.rsplit("/", 1)[-1]]}})
    committed = {}
    monkeypatch.setattr(orchestrator.bridge, "call_tool",
                        lambda name, arguments: committed.update(arguments) or {"ok": True})
    draft = {"kind": "observation", "title": "Corrected change", "summary": "Corrected.",
             "finding": "The earlier area was wrong.", "confidence": 0.6,
             "evidence": ["catalog://imagery/scene-a"], "user_requested_publication": True}

    refused = orchestrator._gkb_publish({**draft, "supersedes": ["gkb_THEIRS"]}, workspace)
    assert not refused["ok"] and not committed
    assert orchestrator._gkb_publish({**draft, "supersedes": ["gkb_OURS"]}, workspace)["ok"]
    assert KnowledgeArtifact.parse(committed["markdown"]).metadata["supersedes"] == ["gkb_OURS"]


def test_vision_protocol_is_loaded_from_the_skill_and_enforced():
    prompt, schema = vision._protocol()
    assert "geonemo-change-vision/v1" in prompt
    assert set(schema["required"]) == {"protocol_revision", "answer", *vision.LIST_KEYS}
    valid = {"protocol_revision": vision.PROTOCOL, "answer": "no",
             **{key: [] for key in vision.LIST_KEYS}}
    assert vision._validated(json.dumps(valid))["answer"] == "no"
    for bad in ("not json", json.dumps({**valid, "confidence": 1.0}),
                "```json\n" + json.dumps(valid) + "\n```"):
        with pytest.raises(vision.VisionError):
            vision._validated(bad)


def _sandbox_image_present() -> bool:
    docker = shutil.which("docker")
    return bool(docker) and subprocess.run(
        [docker, "image", "inspect", config.SANDBOX_IMAGE], capture_output=True, check=False
    ).returncode == 0


@pytest.mark.skipif(not _sandbox_image_present(), reason="sandbox image is not built")
def test_sandbox_reads_staged_data_without_network(workspace):
    stage_synthetic(workspace, "scene.tif", "scene-a")
    run = sandbox.run_python(workspace, """
import json, urllib.request, rasterio
with rasterio.open("/work/staged/scene.tif") as src:
    json.dump({"bands": src.count}, open("/work/out/info.json", "w"))
try:
    urllib.request.urlopen("http://example.com", timeout=3)
    print("network open")
except OSError:
    print("network blocked")
""")
    assert run["ok"], run["stderr"]
    assert run["stdout"].strip() == "network blocked"
    info = workspace.resolve(run["artifacts"][0]["path"])
    assert json.loads(info.read_text()) == {"bands": 3}
