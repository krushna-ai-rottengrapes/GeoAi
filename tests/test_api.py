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


def make_client(tmp_path, worker=FakeWorker, **store_args):
    store = LocalStore(tmp_path / "server", **store_args)
    app = create_app(tmp_path / "data", lambda: worker(store), store)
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
