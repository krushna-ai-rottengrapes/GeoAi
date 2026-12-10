"""HTTP routes. Images and results are streamed to and from the GPU server.

Sync handlers run in a thread pool, so their blocking I/O does not stall the app.
"""

import logging
from pathlib import PurePosixPath
from urllib.parse import quote

import paramiko
from fastapi import APIRouter, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import StreamingResponse
from typing import Literal

from pydantic import BaseModel, Field
from starlette.background import BackgroundTask
from starlette.requests import ClientDisconnect

from app import config
from app.remote_store import UNSAFE_PATH_CHARS, InvalidImage
from app.storage import BusyError, new_id
from worker import config as model_config
from worker.errors import describe, step

log = logging.getLogger(__name__)

router = APIRouter(prefix="/api")

OUTPUTS = {
    "mask": ("mask.tif", "image/tiff"),
    "overlay": ("overlay.png", "image/png"),
    "vectors": ("vectors.geojson", "application/geo+json"),
}


class ProjectIn(BaseModel):
    name: str = Field(min_length=1, max_length=config.MAX_NAME_LENGTH)


class RunIn(BaseModel):
    image_id: str
    target_class: str
    confidence: float | None = Field(
        default=None, ge=model_config.MIN_CONFIDENCE, le=model_config.MAX_CONFIDENCE
    )


class ComparisonIn(BaseModel):
    image_id: str
    classes: list[str] = Field(min_length=1)
    models: list[str] = Field(min_length=1)
    reference: Literal["osm", "none"] = "osm"


class ImportIn(BaseModel):
    path: str = Field(min_length=5, max_length=500)


# "surface" adds paved / unpaved labels to the road lines, so it needs the roads class too.
COMPARE_CLASSES = ("building", "roads", "surface")


def _require(value, what: str):
    if value is None:
        raise HTTPException(404, f"{what} not found")
    return value


def _present(run: dict) -> dict:
    if run["status"] == "completed":
        has_vectors = run["target_class"] in model_config.VECTOR_CLASSES
        kinds = [k for k in OUTPUTS if k != "vectors" or has_vectors]
        run["files"] = {kind: f"/api/runs/{run['id']}/files/{kind}" for kind in kinds}
    return run


@router.get("/health")
def health():
    return {"status": "ok"}


@router.get("/classes")
def classes():
    return [
        {"key": key, "label": c.label, "default_confidence": c.confidence,
         "color": list(c.color), "target_gsd": c.target_gsd}
        for key, c in model_config.CLASS_CONFIG.items()
    ]


@router.get("/config")
def ui_config():
    return {
        "min_confidence": model_config.MIN_CONFIDENCE,
        "max_confidence": model_config.MAX_CONFIDENCE,
        "allowed_extensions": list(config.ALLOWED_EXTENSIONS),
        "max_upload_bytes": config.MAX_UPLOAD_BYTES,
        "max_name_length": config.MAX_NAME_LENGTH,
        "poll_interval_ms": config.UI_POLL_INTERVAL_MS,
    }


# --- Projects ---
@router.post("/projects", status_code=201)
def create_project(body: ProjectIn, request: Request):
    name = body.name.strip()
    if not name:
        raise HTTPException(422, "Project name is empty")
    return request.app.state.storage.create_project(name)


@router.get("/projects")
def list_projects(request: Request):
    return request.app.state.storage.projects()


@router.get("/projects/{project_id}")
def get_project(project_id: str, request: Request):
    storage = request.app.state.storage
    project = _require(storage.project(project_id), "Project")
    project["images"] = storage.images(project_id)
    project["runs"] = [_present(run) for run in storage.runs(project_id)]
    project["comparisons"] = [_present_comparison(c) for c in storage.comparisons(project_id)]
    return project


# --- Upload ---
def _gib(size: int) -> str:
    return f"{size / 1024**3:.2f} GiB"


def _reject(status: int, message: str) -> HTTPException:
    log.warning("Upload rejected (%s): %s", status, message)
    return HTTPException(status, message)


def _check_file(storage, project_id: str, filename: str, size: int) -> str:
    """Checks that need no server connection. Returns the safe name."""
    _require(storage.project(project_id), "Project")
    # The client file name is only a label; it is never used as a path.
    name = PurePosixPath(filename.replace("\\", "/")).name[-config.MAX_NAME_LENGTH:]
    if not name.lower().endswith(config.ALLOWED_EXTENSIONS):
        raise _reject(415, "Only .tif and .tiff files are accepted")
    if size > config.MAX_UPLOAD_BYTES:
        raise _reject(413, f"File is {_gib(size)}; the limit is {_gib(config.MAX_UPLOAD_BYTES)}")
    return name


def _check_space(session, size: int) -> None:
    with step("Checking free disk space on the GPU server"):
        free = session.free_space()
    needed = size + config.MIN_FREE_DISK_BYTES
    if free < needed:
        raise _reject(507, f"Not enough disk space in {config.REMOTE_DATA_DIR} on the GPU "
                           f"server: {_gib(free)} free, {_gib(needed)} needed")


async def _receive(request: Request, out, expected: int) -> int:
    """Pass the request body on to the server file as it arrives."""
    received = 0
    stream = request.stream()
    try:
        buffer = bytearray()
        async for chunk in stream:
            received += len(chunk)
            if received > config.MAX_UPLOAD_BYTES:
                raise _reject(413, "File is larger than the upload limit")
            buffer += chunk
            if len(buffer) >= config.UPLOAD_CHUNK_BYTES:
                await run_in_threadpool(out.write, bytes(buffer))
                buffer.clear()
        await run_in_threadpool(out.write, bytes(buffer))
    except ClientDisconnect as exc:
        raise _reject(400, f"Receiving the file failed: the browser connection closed after "
                           f"{_gib(received)} of {_gib(expected)}") from exc
    except (OSError, EOFError, paramiko.SSHException) as exc:
        log.exception("Writing to the GPU server failed after %s bytes", received)
        try:  # Read the rest, so the browser can receive this message.
            async for _ in stream:
                pass
        except Exception:
            log.warning("Could not read the rest of the failed upload")
        raise HTTPException(
            502, f"Writing the file to the GPU server failed after {_gib(received)}: "
                 f"{describe(exc)}"
        ) from exc
    if expected and received != expected:
        raise _reject(400, f"Receiving the file failed: got {received} of {expected} bytes")
    return received


@router.get("/projects/{project_id}/upload-check")
def upload_check(project_id: str, filename: str, size: int, request: Request):
    _check_file(request.app.state.storage, project_id, filename, size)
    with request.app.state.store.open() as session:
        _check_space(session, size)
    return {"ok": True}


@router.post("/projects/{project_id}/images", status_code=201)
async def upload_image(project_id: str, filename: str, request: Request):
    """The request body is the file itself. Nothing is saved on this PC."""
    storage = request.app.state.storage
    length = request.headers.get("content-length", "")
    expected = int(length) if length.isdigit() else 0
    name = _check_file(storage, project_id, filename, expected)

    image_id = new_id()
    session = await run_in_threadpool(request.app.state.store.open)
    saved = False
    try:
        await run_in_threadpool(_check_space, session, expected)
        log.info("Sending %s (%s bytes) to the GPU server", name, expected)
        with step("Creating the file on the GPU server"):
            out = await run_in_threadpool(session.create_upload, project_id, image_id)
        try:
            size = await _receive(request, out, expected)  # reports its own errors
        finally:
            await run_in_threadpool(out.close)
        with step("Finishing the file on the GPU server"):
            await run_in_threadpool(session.finish_upload, project_id, image_id, size)
        try:
            info = await run_in_threadpool(session.inspect, project_id, image_id)
        except InvalidImage as exc:
            raise _reject(422, f"Reading the file as a GeoTIFF failed: {exc}") from exc
        except Exception as exc:
            log.exception("Checking the GeoTIFF on the GPU server failed")
            raise HTTPException(
                502, f"Checking the GeoTIFF on the GPU server failed: {describe(exc)}"
            ) from exc
        with step("Saving the image record"):
            image = storage.add_image(image_id, project_id, name, size, info)
        saved = True
    finally:
        if not saved:
            try:
                await run_in_threadpool(session.remove_image, project_id, image_id)
            except Exception:
                log.exception("Could not remove the failed upload %s", image_id)
        session.close()
    log.info("Stored %s as %s", name, image_id)
    return image


@router.get("/images/{image_id}/metadata")
def image_metadata(image_id: str, request: Request):
    image = _require(request.app.state.storage.image(image_id), "Image")
    with request.app.state.store.open() as session:
        try:
            details = session.metadata(image["project_id"], image_id)
        except InvalidImage as exc:
            raise HTTPException(422, f"Could not read metadata: {exc}") from exc
        except Exception as exc:
            log.exception("Reading metadata on the GPU server failed")
            raise HTTPException(
                502, f"Reading metadata on the GPU server failed: {describe(exc)}"
            ) from exc
    if details is None:
        raise HTTPException(404, "The file is not on the GPU server. Upload it again.")
    return {"filename": image["filename"], "uploaded_at": image["created_at"], **details}


# --- Runs ---
@router.post("/projects/{project_id}/runs", status_code=202)
def create_run(project_id: str, body: RunIn, request: Request):
    storage = request.app.state.storage
    _require(storage.project(project_id), "Project")
    image = storage.image(body.image_id)
    if image is None or image["project_id"] != project_id:
        raise HTTPException(404, "Image not found")
    cls = model_config.CLASS_CONFIG.get(body.target_class)
    if cls is None:
        raise HTTPException(422, f"Unknown class. Use one of: {list(model_config.CLASS_CONFIG)}")
    confidence = cls.confidence if body.confidence is None else body.confidence
    run = storage.create_run(project_id, body.image_id, body.target_class, confidence)
    request.app.state.runner.submit(run["id"])
    return run


@router.get("/runs/{run_id}")
def get_run(run_id: str, request: Request):
    return _present(_require(request.app.state.storage.run(run_id), "Run"))


@router.get("/runs/{run_id}/files/{kind}")
def get_file(run_id: str, kind: str, request: Request):
    storage = request.app.state.storage
    run = _require(storage.run(run_id), "Run")
    if kind not in OUTPUTS:
        raise HTTPException(404, "File not found")
    if run["status"] != "completed":
        raise HTTPException(409, f"Run is {run['status']}")
    name, media_type = OUTPUTS[kind]
    stem = PurePosixPath(storage.image(run["image_id"])["filename"]).stem
    download = f"{stem}_{run['target_class']}_{kind}{PurePosixPath(name).suffix}"
    return _stream(
        request,
        lambda session: session.output_size(run["project_id"], run_id, name),
        lambda session, size: session.open_output(run["project_id"], run_id, name, size),
        download, media_type,
    )


def _stream(request: Request, size_of, open_file, download: str, media_type: str,
            inline: bool = False):
    """Stream one file from the GPU server to the browser."""
    session = request.app.state.store.open()
    try:
        with step("Opening the result on the GPU server"):
            size = size_of(session)
            handle = None
            if size is not None:
                handle = open_file(session, size)
        if handle is None:
            raise HTTPException(404, "The result is not on the GPU server")
    except Exception:
        session.close()
        raise

    def body():
        try:
            while chunk := handle.read(config.DOWNLOAD_CHUNK_BYTES):
                yield chunk
        except Exception:
            log.exception("Downloading %s from the GPU server failed", download)
            raise
        finally:
            handle.close()
            session.close()

    disposition = "inline" if inline else "attachment"
    headers = {
        "Content-Length": str(size),
        "Content-Disposition": f"{disposition}; filename*=utf-8''{quote(download)}",
        "Cache-Control": "private, max-age=3600",  # Results never change.
    }
    return StreamingResponse(
        body(), media_type=media_type, headers=headers, background=BackgroundTask(session.close)
    )


# --- Model comparisons ---
@router.get("/models")
def list_models():
    return [
        {"key": key, "label": m.label, "classes": list(m.classes), "license": m.license,
         "weights": m.weights, "notes": m.notes,
         "resolution_m": m.classes,
         "needs_training": key in model_config.TRAINED_FILES}
        for key, m in model_config.MODELS.items()
    ]


def _present_comparison(job: dict) -> dict:
    """Add download links. A running (or failed) comparison links the models finished so far."""
    result = job.get("result") or {}
    partial = result.get("partial") or {}
    completed = job["status"] == "completed"
    ready = job["models"] if completed else [m for m in job["models"] if m in partial]
    if not ready:
        return job
    base = f"/api/comparisons/{job['id']}/files"
    files = {"image": f"{base}/image.png"}
    if completed:
        files["report"] = f"{base}/report.md"
        files.update({f"sheet_{c}": f"{base}/compare_{c}.png" for c in job["classes"]
                      if c != "surface"})
    for m in ready:
        for c in job["classes"]:
            if c in model_config.MODELS[m].classes:
                for kind, suffix in (("overlay", "_overlay.png"), ("geojson", ".geojson")):
                    files[f"{m}/{c}/{kind}"] = f"{base}/{m}/{c}{suffix}"
    stats = ({s["model"]: s for s in result.get("surface", [])} if completed
             else {m: partial[m]["surface"] for m in ready if "surface" in partial[m]})
    for m, s in stats.items():
        files[f"{m}/surface/overlay"] = f"{base}/{m}/roads_surface_overlay.png"
        files[f"{m}/surface/geojson"] = f"{base}/{m}/roads_surface.geojson"
        if s.get("gpkg"):  # older comparisons have only the GeoJSON
            files[f"{m}/surface/gpkg"] = f"{base}/{m}/roads_surface.gpkg"
    labelled = set(stats)
    built = (result.get("combined_buildings") or [None])[0] if completed else None
    if built:
        files["combined/building/overlay"] = f"{base}/combined/building_overlay.png"
        files["combined/building/geojson"] = f"{base}/combined/building.geojson"
        files["combined/building/gpkg"] = f"{base}/combined/building.gpkg"
    combined = (result.get("combined") or [None])[0] if completed else None
    if combined:
        files["combined/roads/overlay"] = f"{base}/combined/roads_overlay.png"
        files["combined/roads/geojson"] = f"{base}/combined/roads.geojson"
        if (combined.get("surface") or {}).get("gpkg"):
            files["combined/surface/overlay"] = f"{base}/combined/roads_surface_overlay.png"
            files["combined/surface/geojson"] = f"{base}/combined/roads_surface.geojson"
            files["combined/surface/gpkg"] = f"{base}/combined/roads_surface.gpkg"
    if completed and labelled:
        files["sheet_surface"] = f"{base}/compare_surface.png"
    job["files"] = files
    return job


@router.post("/projects/{project_id}/comparisons", status_code=202)
def create_comparison(project_id: str, body: ComparisonIn, request: Request):
    storage = request.app.state.storage
    _require(storage.project(project_id), "Project")
    image = storage.image(body.image_id)
    if image is None or image["project_id"] != project_id:
        raise HTTPException(404, "Image not found")
    classes = list(dict.fromkeys(body.classes))
    if bad := [c for c in classes if c not in COMPARE_CLASSES]:
        raise HTTPException(422, f"Unsupported classes {bad}. Use {list(COMPARE_CLASSES)}.")
    if "surface" in classes and "roads" not in classes:
        classes.insert(0, "roads")
    models = list(dict.fromkeys(body.models))
    if bad := [m for m in models if m not in model_config.MODELS]:
        raise HTTPException(422, f"Unknown models {bad}")
    models = [m for m in models if set(model_config.MODELS[m].classes) & (set(classes) - {"surface"})]
    if not models:
        raise HTTPException(422, "None of the chosen models detects the chosen classes")
    job = storage.create_comparison(project_id, body.image_id, classes, models, body.reference)
    request.app.state.runner.submit_comparison(job["id"])
    return job


@router.get("/comparisons/{comparison_id}")
def get_comparison(comparison_id: str, request: Request):
    return _present_comparison(
        _require(request.app.state.storage.comparison(comparison_id), "Comparison"))


@router.get("/comparisons/{comparison_id}/files/{name:path}")
def get_comparison_file(comparison_id: str, name: str, request: Request):
    storage = request.app.state.storage
    job = _require(storage.comparison(comparison_id), "Comparison")
    allowed = {url.split("/files/", 1)[1]
               for url in _present_comparison(dict(job)).get("files", {}).values()}
    if not allowed:
        raise HTTPException(409, f"Comparison is {job['status']} and has no results yet")
    if name not in allowed:  # only known names, so no path can escape the folder
        raise HTTPException(404, "File not found")
    remote = name if name == "report.md" else f"{job['image_id']}/{name}"
    media_type = {".png": "image/png", ".geojson": "application/geo+json",
                  ".gpkg": "application/geopackage+sqlite3",
                  ".md": "text/markdown"}[PurePosixPath(name).suffix]
    stem = PurePosixPath(storage.image(job["image_id"])["filename"]).stem
    download = f"{stem}_" + name.replace("/", "_")
    return _stream(
        request,
        lambda session: session.comparison_file_size(job["project_id"], comparison_id, remote),
        lambda session, size: session.open_comparison_file(
            job["project_id"], comparison_id, remote, size),
        download, media_type, inline=media_type == "image/png",
    )


# --- GeoTIFFs already on the GPU server ---
@router.get("/server-images")
def server_images(request: Request):
    with request.app.state.store.open() as session:
        with step("Listing GeoTIFFs on the GPU server"):
            return session.list_server_images(config.SERVER_IMAGE_FOLDERS)


@router.post("/projects/{project_id}/images/import", status_code=201)
def import_image(project_id: str, body: ImportIn, request: Request):
    """Add a GeoTIFF that is already on the GPU server, without uploading it."""
    storage = request.app.state.storage
    source = body.path.strip().replace("\\", "/")
    name = _check_file(storage, project_id, PurePosixPath(source).name, 0)
    if any(ch in source for ch in UNSAFE_PATH_CHARS):
        raise HTTPException(422, "The path contains a character that is not allowed")
    image_id = new_id()
    saved = False
    with request.app.state.store.open() as session:
        try:
            try:  # InvalidImage stays unwrapped: it is the caller's mistake, reported as 422
                size = session.import_image(project_id, image_id, source)
                info = session.inspect(project_id, image_id)
            except InvalidImage as exc:
                raise _reject(422, f"Reading the file as a GeoTIFF failed: {exc}") from exc
            image = storage.add_image(image_id, project_id, name, size, info)
            saved = True
        finally:
            if not saved:
                try:
                    session.remove_image(project_id, image_id)
                except Exception:
                    log.exception("Could not remove the failed import %s", image_id)
    log.info("Imported %s as %s", source, image_id)
    return image


@router.delete("/comparisons/{comparison_id}")
def delete_comparison(comparison_id: str, request: Request):
    storage = request.app.state.storage
    job = _require(storage.comparison(comparison_id), "Comparison")
    return _delete(
        request,
        lambda: storage.delete_comparison(comparison_id),
        lambda session, _: session.remove_comparison(job["project_id"], comparison_id),
    )


# --- Deletion ---
def _delete(request: Request, delete_records, delete_files):
    """Connect first, so nothing is deleted while the GPU server is unreachable."""
    with request.app.state.store.open() as session:
        try:
            records = delete_records()
        except BusyError as exc:
            raise HTTPException(409, str(exc)) from exc
        try:
            cleaned = delete_files(session, records)
        except Exception:
            log.exception("Removing files from the GPU server failed")
            cleaned = False
    return {"deleted": True, "gpu_cleaned": cleaned}


@router.delete("/runs/{run_id}")
def delete_run(run_id: str, request: Request):
    storage = request.app.state.storage
    run = _require(storage.run(run_id), "Run")
    return _delete(
        request,
        lambda: storage.delete_run(run_id),
        lambda session, _: session.remove_run(run["project_id"], run_id),
    )


@router.delete("/images/{image_id}")
def delete_image(image_id: str, request: Request):
    storage = request.app.state.storage
    image = _require(storage.image(image_id), "Image")

    def delete_files(session, deleted):
        pid = image["project_id"]
        results = [session.remove_run(pid, run_id) for run_id in deleted["runs"]]
        results += [session.remove_comparison(pid, cid) for cid in deleted["comparisons"]]
        results.append(session.remove_image(pid, image_id))
        return all(results)

    return _delete(request, lambda: storage.delete_image(image_id), delete_files)


@router.delete("/projects/{project_id}")
def delete_project(project_id: str, request: Request):
    storage = request.app.state.storage
    _require(storage.project(project_id), "Project")
    return _delete(
        request,
        lambda: storage.delete_project(project_id),
        lambda session, _: session.remove_project(project_id),
    )
