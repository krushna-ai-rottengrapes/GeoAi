import shutil
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app import config
from app.main import create_app
from app.remote_store import InvalidImage
from app.storage import Storage
from tests.test_pipeline import make_tiff, predict
from worker import cli, pipeline


class LocalStore:
    """A folder on this PC standing in for the GPU server."""

    def __init__(self, root: Path, free: int = 10**12):
        self.root, self.free = root, free

    def open(self):
        return self

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        pass

    def close(self):
        pass

    def image(self, project_id, image_id):
        return self.root / "projects" / project_id / "inputs" / f"{image_id}.tif"

    def run_dir(self, project_id, run_id):
        return self.root / "projects" / project_id / "runs" / run_id

    def free_space(self):
        return self.free

    def create_upload(self, project_id, image_id):
        path = self.image(project_id, image_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        return open(f"{path}.part", "wb")

    def finish_upload(self, project_id, image_id, size):
        path = self.image(project_id, image_id)
        Path(f"{path}.part").replace(path)

    def _tool(self, command, project_id, image_id):
        reply = cli.execute(command, self.image(project_id, image_id))
        if reply["ok"]:
            return reply["data"]
        raise InvalidImage(reply["error"])

    def inspect(self, project_id, image_id):
        return self._tool("inspect", project_id, image_id)

    def metadata(self, project_id, image_id):
        if not self.image(project_id, image_id).exists():
            return None
        return self._tool("metadata", project_id, image_id)

    def output_size(self, project_id, run_id, name):
        path = self.run_dir(project_id, run_id) / name
        return path.stat().st_size if path.exists() else None

    def open_output(self, project_id, run_id, name, size):
        return open(self.run_dir(project_id, run_id) / name, "rb")

    def remove_image(self, project_id, image_id):
        for suffix in ("", ".part"):
            Path(f"{self.image(project_id, image_id)}{suffix}").unlink(missing_ok=True)
        return True

    def remove_run(self, project_id, run_id):
        shutil.rmtree(self.run_dir(project_id, run_id), ignore_errors=True)
        return True

    def remove_project(self, project_id):
        shutil.rmtree(self.root / "projects" / project_id, ignore_errors=True)
        return True

    def comparison_dir(self, project_id, comparison_id):
        return self.root / "projects" / project_id / "comparisons" / comparison_id

    def comparison_file_size(self, project_id, comparison_id, name):
        path = self.comparison_dir(project_id, comparison_id) / name
        return path.stat().st_size if path.exists() else None

    def open_comparison_file(self, project_id, comparison_id, name, size):
        return open(self.comparison_dir(project_id, comparison_id) / name, "rb")

    def remove_comparison(self, project_id, comparison_id):
        shutil.rmtree(self.comparison_dir(project_id, comparison_id), ignore_errors=True)
        return True

    def list_server_images(self, folders):
        return [{"path": str(p), "size": p.stat().st_size}
                for folder in folders for p in sorted(Path(folder).glob("*.tif"))]

    def import_image(self, project_id, image_id, source):
        if not Path(source).exists():
            raise InvalidImage(f"{source} does not exist on the GPU server")
        target = self.image(project_id, image_id)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(source, target)
        return target.stat().st_size


class FakeWorker:
    """Runs the real pipeline locally with a fake model, in place of SSH."""

    def __init__(self, store):
        self.store = store

    def run(self, project_id, image_id, run_id, target_class, confidence, progress):
        return pipeline.run(
            self.store.image(project_id, image_id), self.store.run_dir(project_id, run_id),
            target_class, confidence, predict, progress,
        )

    def close(self):
        pass


class BrokenWorker(FakeWorker):
    def run(self, *args, **kwargs):
        raise RuntimeError("GPU unreachable")


def make_client(tmp_path, worker=FakeWorker, comparer=None, **store_args):
    store = LocalStore(tmp_path / "server", **store_args)
    app = create_app(tmp_path / "data", lambda: worker(store), store,
                     comparer and comparer(store))
    return TestClient(app), store


def wait(client, run_id):
    for _ in range(200):
        run = client.get(f"/api/runs/{run_id}").json()
        if run["status"] in ("completed", "failed"):
            return run
        time.sleep(0.05)
    raise AssertionError("run did not finish")


def new_project(client, name="p"):
    return client.post("/api/projects", json={"name": name}).json()["id"]


def upload(client, project_id, path, name="area.tif"):
    return client.post(f"/api/projects/{project_id}/images",
                       params={"filename": name}, content=Path(path).read_bytes())


def start(client, project_id, image_id, target_class="building"):
    return client.post(f"/api/projects/{project_id}/runs",
                       json={"image_id": image_id, "target_class": target_class})


def stored_files(root):
    return sorted(p.name for p in root.rglob("*") if p.is_file())


@pytest.fixture
def tiff(tmp_path):
    return make_tiff(tmp_path / "source.tif", 600, 400, 0.2)


def test_full_flow_and_deletion(tmp_path, tiff):
    client, store = make_client(tmp_path)
    with client:
        pid = new_project(client)
        image = upload(client, pid, tiff).json()
        assert image["info"]["crs"] == "EPSG:32643"
        response = start(client, pid, image["id"])
        assert response.status_code == 202
        run = wait(client, response.json()["id"])
        assert run["status"] == "completed", run["error"]
        mask = client.get(run["files"]["mask"])
        assert mask.status_code == 200 and mask.content
        assert "area_building_mask.tif" in mask.headers["content-disposition"]
        assert client.get(run["files"]["overlay"]).headers["content-type"] == "image/png"
        # Images and results are not stored on this PC.
        assert not list((tmp_path / "data").rglob("*.tif"))

        assert client.delete(f"/api/runs/{run['id']}").json()["gpu_cleaned"]
        assert stored_files(store.root) == [f"{image['id']}.tif"]
        assert client.delete(f"/api/images/{image['id']}").status_code == 200
        assert stored_files(store.root) == []
        assert client.delete(f"/api/projects/{pid}").status_code == 200
        assert client.get(f"/api/projects/{pid}").status_code == 404


def test_rejects_bad_input(tmp_path, tiff, monkeypatch):
    client, store = make_client(tmp_path)
    with client:
        assert client.post("/api/projects", json={"name": "  "}).status_code == 422
        pid = new_project(client)

        junk = tmp_path / "junk.tif"
        junk.write_bytes(b"not a tiff")
        response = upload(client, pid, junk)
        assert response.status_code == 422 and "GeoTIFF" in response.json()["detail"]
        assert upload(client, pid, tiff, "area.png").status_code == 415
        assert upload(client, "nope", tiff).status_code == 404
        one_band = make_tiff(tmp_path / "one.tif", 50, 50, 0.2, bands=1)
        assert upload(client, pid, one_band).status_code == 422
        assert stored_files(store.root) == []  # failed uploads leave nothing

        hostile = upload(client, pid, tiff, "..\\..\\evil.tif")
        assert hostile.status_code == 201 and hostile.json()["filename"] == "evil.tif"
        image_id = hostile.json()["id"]
        assert start(client, pid, image_id, "cars").status_code == 422
        assert start(client, pid, "x").status_code == 404

        monkeypatch.setattr(config, "MAX_UPLOAD_BYTES", 100)
        assert upload(client, pid, tiff).status_code == 413


def test_full_disk_is_reported(tmp_path, tiff):
    client, _ = make_client(tmp_path, free=0)
    with client:
        response = upload(client, new_project(client), tiff)
        assert response.status_code == 507 and "disk space" in response.json()["detail"]


def test_failed_run_is_recorded(tmp_path, tiff):
    client, _ = make_client(tmp_path, BrokenWorker)
    with client:
        pid = new_project(client)
        image_id = upload(client, pid, tiff).json()["id"]
        run = wait(client, start(client, pid, image_id, "water").json()["id"])
        assert run["status"] == "failed" and "GPU unreachable" in run["error"]
        assert client.get(f"/api/runs/{run['id']}/files/mask").status_code == 409


def test_restart_recovers_runs(tmp_path):
    storage = Storage(tmp_path)
    pid = storage.create_project("p")["id"]
    storage.add_image("img", pid, "a.tif", 1, {})
    interrupted = storage.create_run(pid, "img", "building", 0.5)["id"]
    waiting = storage.create_run(pid, "img", "building", 0.5)["id"]
    storage.update_run(interrupted, status="running")
    assert storage.recover_runs() == [waiting]
    assert storage.run(interrupted)["status"] == "failed"


def test_ui_and_metadata(tmp_path):
    source = make_tiff(tmp_path / "m.tif", 600, 400, 0.2, nodata=float("nan"), dtype="float32")
    client, _ = make_client(tmp_path)
    with client:
        assert "VistaFlow" in client.get("/").text
        for asset in ("app.js", "styles.css"):
            assert client.get(f"/static/{asset}").status_code == 200
        pid = new_project(client)
        image = upload(client, pid, source).json()
        data = client.get(f"/api/images/{image['id']}/metadata").json()
        assert data["raster"] == {"width": 600, "height": 400, "band_count": 3, "nodata": "nan"}
        assert data["georeference"]["ground_resolution_m"] == [0.2, 0.2]
        assert client.get("/api/images/nope/metadata").status_code == 404


def fake_comparer(store, hold=None):
    """Runs the real worker.compare in-process with stand-in models, in place of SSH.

    Like the real connection, it reads the worker's MODEL_DONE lines and hands them to
    `on_model` as they appear. `hold`, if given, is an Event the run waits on before it
    finishes, so a test can look at a comparison that is still running.
    """
    import contextlib
    import io
    import json as _json
    import sys

    from worker import compare

    def run(project_id, image_id, comparison_id, classes, models: list, reference, progress,
            on_model=None):
        out = store.comparison_dir(project_id, comparison_id)
        detect = [c for c in classes if c != "surface"]
        argv = ["compare", "--images", str(store.image(project_id, image_id)), "--out", str(out),
                "--models", ",".join(models), "--classes", ",".join(detect)]
        if "surface" in classes:
            argv.append("--surface")
        old_argv, sys.argv = sys.argv, argv
        captured = io.StringIO()
        try:
            with contextlib.redirect_stdout(captured):
                compare.main()
        finally:
            sys.argv = old_argv
        for line in captured.getvalue().splitlines():
            if line.startswith(("MODEL_DONE ", "MODEL_FAILED ")) and on_model:
                kind, _, body = line.partition(" ")
                on_model(kind, _json.loads(body))
        if hold is not None:
            hold.wait(10)
        progress(1, 1, "done")
        return _json.loads((out / "summary.json").read_text())

    return run


def test_compare_models_through_the_api(tmp_path, tiff, monkeypatch):
    from tests.test_compare import FakeModel
    from worker import compare, models, predict
    from worker import config as wconfig

    for name in ("fake_a", "fake_b"):
        monkeypatch.setitem(wconfig.MODELS, name, wconfig.ModelSpec(
            name, {"building": 0.2, "roads": 0.2}, 256, "none", "none"))
        monkeypatch.setitem(models.LOADERS, name, FakeModel)
    monkeypatch.setattr(compare, "run_model",
                        lambda name, image, out_dir, classes, force: predict.run(name, image, out_dir, classes))
    server_folder = tmp_path / "server_images"
    server_folder.mkdir()
    shutil.copy(tiff, server_folder / "goa.tif")
    monkeypatch.setattr(config, "SERVER_IMAGE_FOLDERS", (str(server_folder),))

    client, store = make_client(tmp_path, comparer=fake_comparer)
    with client:
        pid = new_project(client)
        listed = client.get("/api/server-images").json()
        assert [i["path"] for i in listed] == [str(server_folder / "goa.tif")]
        image = client.post(f"/api/projects/{pid}/images/import", json={"path": listed[0]["path"]})
        assert image.status_code == 201 and image.json()["filename"] == "goa.tif"
        image_id = image.json()["id"]
        bad = client.post(f"/api/projects/{pid}/images/import", json={"path": "C:/nope/x.tif"})
        assert bad.status_code == 422
        assert client.post(f"/api/projects/{pid}/images/import",
                           json={"path": 'C:/a" & del x.tif'}).status_code == 422

        keys = [m["key"] for m in client.get("/api/models").json()]
        assert {"sam3", "whu_unetpp", "sam_road_spacenet", "fake_a"} <= set(keys)
        assert client.post(f"/api/projects/{pid}/comparisons", json={
            "image_id": image_id, "classes": ["water"], "models": ["fake_a"]}).status_code == 422
        response = client.post(f"/api/projects/{pid}/comparisons", json={
            "image_id": image_id, "classes": ["building", "roads"],
            "models": ["fake_a", "fake_b"], "reference": "none"})
        assert response.status_code == 202
        cid = response.json()["id"]
        for _ in range(200):
            job = client.get(f"/api/comparisons/{cid}").json()
            if job["status"] in ("completed", "failed"):
                break
            time.sleep(0.05)
        assert job["status"] == "completed", job["error"]
        assert job["result"]["scored"] is False
        files = job["files"]
        assert client.get(files["image"]).headers["content-type"] == "image/png"
        assert client.get(files["fake_a/building/overlay"]).status_code == 200
        geojson = client.get(files["fake_b/building/geojson"])
        assert geojson.status_code == 200 and geojson.json()["features"]
        assert client.get(f"/api/comparisons/{cid}/files/../../secret").status_code == 404
        project = client.get(f"/api/projects/{pid}").json()
        assert [c["id"] for c in project["comparisons"]] == [cid]

        assert client.delete(f"/api/images/{image_id}").status_code == 200
        assert not store.comparison_dir(pid, cid).exists()
        assert client.get(f"/api/comparisons/{cid}").status_code == 404


def test_results_of_finished_models_are_visible_while_others_run(tmp_path, tiff, monkeypatch):
    import threading

    from tests.test_compare import FakeModel
    from worker import compare, models, predict, surface
    from worker import config as wconfig

    for name in ("fake_a", "fake_b"):
        monkeypatch.setitem(wconfig.MODELS, name, wconfig.ModelSpec(
            name, {"building": 0.2, "roads": 0.2}, 256, "none", "none"))
        monkeypatch.setitem(models.LOADERS, name, FakeModel)
    monkeypatch.setattr(compare, "run_model",
                        lambda name, image, out_dir, classes, force: predict.run(name, image, out_dir, classes))
    monkeypatch.setattr(surface, "SurfaceClassifier", lambda: (_ for _ in ()).throw(
        RuntimeError("no weights")))
    release = threading.Event()
    client, store = make_client(tmp_path, comparer=lambda s: fake_comparer(s, hold=release))
    with client:
        pid = new_project(client)
        image_id = upload(client, pid, tiff).json()["id"]
        assert client.post(f"/api/projects/{pid}/comparisons", json={
            "image_id": image_id, "classes": ["surface"], "models": ["fake_a", "fake_b"],
            "reference": "none"}).status_code == 202
        job = client.get(f"/api/projects/{pid}").json()["comparisons"][0]
        assert job["classes"] == ["roads", "surface"]  # surface labels need the road lines
        cid = job["id"]
        for _ in range(200):
            job = client.get(f"/api/comparisons/{cid}").json()
            if job["status"] == "running" and (job.get("result") or {}).get("partial"):
                break
            time.sleep(0.05)
        assert job["status"] == "running" and set(job["result"]["partial"]) == {"fake_a", "fake_b"}
        assert "road_lines" in job["result"]["partial"]["fake_a"]["classes"]["roads"]
        files = job["files"]
        assert "report" not in files and "sheet_roads" not in files  # only after it completes
        assert client.get(files["fake_a/roads/overlay"]).headers["content-type"] == "image/png"
        assert client.get(files["image"]).status_code == 200
        assert client.get(files["fake_b/roads/geojson"]).json()["type"] == "FeatureCollection"
        assert not any("surface" in key for key in files)  # labelling failed in this test
        assert client.get(f"/api/comparisons/{cid}/files/report.md").status_code == 404
        release.set()
        for _ in range(200):
            job = client.get(f"/api/comparisons/{cid}").json()
            if job["status"] == "completed":
                break
            time.sleep(0.05)
        assert job["status"] == "completed" and "partial" not in job["result"]
        assert "no weights" in job["result"]["surface_error"]
        assert "report" in job["files"] and client.get(job["files"]["report"]).status_code == 200


def test_deleting_while_the_gpu_server_is_off_is_a_clear_503(tmp_path, tiff, monkeypatch):
    import paramiko

    from worker.errors import StepError

    store = LocalStore(tmp_path / "server")
    client = TestClient(create_app(tmp_path / "data", lambda: FakeWorker(store), store),
                        raise_server_exceptions=False)  # answer like a real browser request
    with client:
        pid = new_project(client)
        image_id = upload(client, pid, tiff).json()["id"]

        def offline():
            try:
                raise paramiko.ssh_exception.NoValidConnectionsError({("192.168.1.117", 22): OSError("No route to host")})
            except OSError as exc:
                raise StepError("Connecting to the GPU server 192.168.1.117 failed: no route") from exc

        monkeypatch.setattr(store, "open", offline)
        response = client.delete(f"/api/images/{image_id}")
        assert response.status_code == 503
        assert "not reachable" in response.json()["detail"] and "nothing was changed" in response.json()["detail"]
        assert "Traceback" not in response.text
        monkeypatch.undo()
        assert [i["id"] for i in client.get(f"/api/projects/{pid}").json()["images"]] == [image_id]  # still there
        # other failures stay real errors
        monkeypatch.setattr(store, "open", lambda: (_ for _ in ()).throw(RuntimeError("bug")))
        assert client.delete(f"/api/images/{image_id}").status_code == 500
