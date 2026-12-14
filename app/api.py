"""HTTP routes. Images and results are streamed to and from the GPU server.

Sync handlers run in a thread pool, so their blocking I/O does not stall the app.
"""

import logging
from pathlib import PurePosixPath
from urllib.parse import quote

import paramiko
from fastapi import APIRouter, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, Response, StreamingResponse
from pydantic import BaseModel, Field
from starlette.background import BackgroundTask
from starlette.requests import ClientDisconnect

from app import change_results, config, geonemo, models, orchestrator
from app.mcp_bridge import BridgeError, bridge
from app.remote_store import InvalidImage
from app.storage import BusyError, new_id
from app.workspace import Workspace, WorkspaceError
from worker import config as model_config
from worker.errors import describe, step

log = logging.getLogger(__name__)

router = APIRouter(prefix="/api")

class ProjectIn(BaseModel):
    name: str = Field(min_length=1, max_length=config.MAX_NAME_LENGTH)


class RunIn(BaseModel):
    image_id: str
    engine: str | None = None
    model_pack: str | None = None
    params: dict | None = None
    target_class: str | None = None
    confidence: float | None = Field(
        default=None, ge=model_config.MIN_CONFIDENCE, le=model_config.MAX_CONFIDENCE
    )


class ChatMessageIn(BaseModel):
    role: str
    content: str


class ChatIn(BaseModel):
    messages: list[ChatMessageIn]
    conversation_id: str  # 32 hex characters; names the conversation's analysis workspace


class ProxyIn(BaseModel):
    path: str
    body: dict | list | None = None


def _require(value, what: str):
    if value is None:
        raise HTTPException(404, f"{what} not found")
    return value


def _present(run: dict) -> dict:
    if run["status"] == "completed":
        kinds = models.outputs(run.get("engine"))
        run["files"] = {kind: f"/api/runs/{run['id']}/files/{kind}" for kind in kinds}
    return run


@router.get("/health")
def health():
    return {"status": "ok"}


# --- GeoNeMo integration ---
@router.get("/geonemo/status")
def geonemo_status():
    return geonemo.status_snapshot()


@router.get("/geonemo/health")
def geonemo_health():
    try:
        return geonemo.health()
    except geonemo.GeoNemoError as exc:
        raise HTTPException(exc.status_code, str(exc)) from exc


@router.get("/geonemo/discovery")
def geonemo_discovery():
    try:
        return geonemo.discovery()
    except geonemo.GeoNemoError as exc:
        raise HTTPException(exc.status_code, str(exc)) from exc


@router.get("/geonemo/tools")
def geonemo_tools():
    """The MCP tools in the chat's scope and the GeoNeMo skills."""
    try:
        return {**bridge.describe(), "status": bridge.status()}
    except BridgeError as exc:
        raise HTTPException(503, str(exc)) from exc


@router.get("/geonemo/proxy")
def geonemo_proxy_get(path: str, request: Request):
    params = {key: value for key, value in request.query_params.items() if key != "path"}
    try:
        return geonemo.proxy_get(path, params)
    except geonemo.GeoNemoError as exc:
        raise HTTPException(exc.status_code, str(exc)) from exc


@router.post("/geonemo/proxy")
def geonemo_proxy_post(body: ProxyIn):
    try:
        return geonemo.proxy_post(body.path, body.body)
    except geonemo.GeoNemoError as exc:
        raise HTTPException(exc.status_code, str(exc)) from exc


@router.put("/geonemo/proxy")
def geonemo_proxy_put(body: ProxyIn):
    try:
        return geonemo.proxy_put(body.path, body.body)
    except geonemo.GeoNemoError as exc:
        raise HTTPException(exc.status_code, str(exc)) from exc


@router.delete("/geonemo/proxy")
def geonemo_proxy_delete(path: str, request: Request):
    params = {key: value for key, value in request.query_params.items() if key != "path"}
    try:
        return geonemo.proxy_delete(path, params)
    except geonemo.GeoNemoError as exc:
        raise HTTPException(exc.status_code, str(exc)) from exc


@router.get("/geonemo/file")
def geonemo_file(path: str, request: Request):
    params = {key: value for key, value in request.query_params.items() if key != "path"}
    try:
        response, client = geonemo.open_stream(path, params)
    except geonemo.GeoNemoError as exc:
        raise HTTPException(exc.status_code, str(exc)) from exc

    def chunks():
        try:
            for chunk in response.iter_bytes():
                yield chunk
        finally:
            response.close()
            client.close()

    headers = {}
    for name in ("content-type", "content-length", "content-disposition", "cache-control"):
        value = response.headers.get(name)
        if value:
            headers[name] = value
    return StreamingResponse(
        chunks(), media_type=response.headers.get("content-type"),
        headers=headers, background=BackgroundTask(client.close),
    )


# --- OpenRouter chat ---
@router.get("/chat/status")
def chat_status():
    return orchestrator.status()


@router.post("/chat")
def chat(body: ChatIn):
    messages = [message.model_dump() for message in body.messages]
    try:
        return orchestrator.chat(messages, body.conversation_id)
    except WorkspaceError as exc:
        raise HTTPException(422, str(exc)) from exc
    except orchestrator.OrchestratorError as exc:
        raise HTTPException(exc.status_code, str(exc)) from exc
    except geonemo.GeoNemoError as exc:
        raise HTTPException(exc.status_code, str(exc)) from exc


@router.get("/workspaces/{conversation_id}/files/{path:path}")
def workspace_file(conversation_id: str, path: str):
    """An analysis output (image, JSON, GeoTIFF). Only files under outputs/ are served."""
    try:
        file = Workspace(conversation_id).resolve(path)
    except WorkspaceError as exc:
        raise HTTPException(404, str(exc)) from exc
    if not path.startswith("outputs/") or not file.is_file():
        raise HTTPException(404, "File not found")
    return FileResponse(file)


@router.get("/change-results/{record_id}/{asset_id}")
def change_result_file(record_id: str, asset_id: str):
    """A file of a change result stored in GeoNeMo, with its own media type so browsers show it."""
    try:
        content, media_type = change_results.asset(record_id, asset_id)
    except change_results.StoreError as exc:
        raise HTTPException(404, str(exc)) from exc
    return Response(content, media_type=media_type, headers={"X-Content-Type-Options": "nosniff"})


@router.get("/models")
def list_models():
    return {"default": models.default_engine(), "engines": models.public_models()}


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
    log.info("Creating project %r", name)
    if not name:
        raise HTTPException(422, "Project name is empty")
    try:
        project = request.app.state.storage.create_project(name)
    except Exception:
        log.exception("Could not create project %r", name)
        raise
    log.info("Created project %s (%r)", project.get("id"), name)
    return project


@router.get("/projects")
def list_projects(request: Request):
    return request.app.state.storage.projects()


@router.get("/projects/{project_id}")
def get_project(project_id: str, request: Request):
    storage = request.app.state.storage
    project = _require(storage.project(project_id), "Project")
    project["images"] = storage.images(project_id)
    project["runs"] = [_present(run) for run in storage.runs(project_id)]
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
    log.info("Uploading %s (%s bytes) to project %s", name, expected, project_id)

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
    log.info("Stored %s as image %s (%s bytes)", name, image_id, image.get("size"))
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
    engine_hint = body.engine
    if engine_hint is None and body.target_class and not body.params:
        engine_hint = "sam3"  # Backwards compatible with the old class-only request.
    log.info("Run requested: project=%s image=%s engine=%s model_pack=%s params=%s",
             project_id, body.image_id, engine_hint, body.model_pack, body.params)
    try:
        chosen = models.validate(engine_hint, body.model_pack, body.params)
    except ValueError as exc:
        log.warning("Run validation failed: %s", exc)
        raise HTTPException(422, str(exc)) from exc

    engine = chosen["engine"]
    if engine == "sam3":
        cls = model_config.CLASS_CONFIG.get(body.target_class or "")
        if cls is None:
            raise HTTPException(
                422, f"Unknown class. Use one of: {list(model_config.CLASS_CONFIG)}"
            )
        target_class = body.target_class
        confidence = cls.confidence if body.confidence is None else body.confidence
    else:
        target_class = ""
        confidence = 0.5
    run = storage.create_run(
        project_id, body.image_id, target_class, confidence,
        engine=engine, model_pack=chosen["model_pack"], params=chosen["params"],
    )
    log.info("Created run %s (engine=%s params=%s)", run["id"], engine, chosen["params"])
    try:
        request.app.state.runner.submit(run["id"])
    except Exception:
        log.exception("Could not queue run %s", run["id"])
        raise
    return run


@router.get("/runs/{run_id}")
def get_run(run_id: str, request: Request):
    return _present(_require(request.app.state.storage.run(run_id), "Run"))


@router.get("/runs/{run_id}/files/{kind}")
def get_file(run_id: str, kind: str, request: Request):
    storage = request.app.state.storage
    run = _require(storage.run(run_id), "Run")
    outputs = models.outputs(run.get("engine"))
    if kind not in outputs:
        raise HTTPException(404, "File not found")
    if run["status"] != "completed":
        raise HTTPException(409, f"Run is {run['status']}")
    name, media_type = outputs[kind]
    stem = PurePosixPath(storage.image(run["image_id"])["filename"]).stem
    label = run.get("target_class") or run.get("engine") or "result"
    download = f"{stem}_{label}_{kind}{PurePosixPath(name).suffix}"
    log.info("Download requested: run=%s kind=%s file=%s", run_id, kind, name)

    session = request.app.state.store.open()
    try:
        with step("Opening the result on the GPU server"):
            size = session.output_size(run["project_id"], run_id, name)
            handle = None
            if size is not None:
                handle = session.open_output(run["project_id"], run_id, name, size)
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

    headers = {
        "Content-Length": str(size),
        "Content-Disposition": f"attachment; filename*=utf-8''{quote(download)}",
        "Cache-Control": "private, max-age=3600",  # Results never change.
    }
    return StreamingResponse(
        body(), media_type=media_type, headers=headers, background=BackgroundTask(session.close)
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
    log.info("Deleting run %s", run_id)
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

    def delete_files(session, run_ids):
        results = [session.remove_run(image["project_id"], run_id) for run_id in run_ids]
        results.append(session.remove_image(image["project_id"], image_id))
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
