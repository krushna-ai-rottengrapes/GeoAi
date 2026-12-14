"""Start the API: python -m app.main"""

import logging
import time
from contextlib import asynccontextmanager
from pathlib import Path

import uvicorn
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from app import config
from app.api import router
from app.gpu import RemoteWorker
from app.mcp_bridge import bridge as mcp_bridge
from app.remote_store import RemoteStore
from app.runner import Runner
from app.storage import Storage
from worker.errors import StepError, describe

log = logging.getLogger("app")


def setup_logging() -> None:
    """Log to the console and to a file."""
    handlers = [logging.StreamHandler()]
    try:
        config.APP_LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(config.APP_LOG_FILE, encoding="utf-8"))
    except OSError as exc:
        print(f"Cannot write the log file {config.APP_LOG_FILE}: {exc}")
    logging.basicConfig(
        level=getattr(logging, config.LOG_LEVEL, logging.DEBUG), handlers=handlers,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s", force=True,
    )
    logging.getLogger("paramiko").setLevel(logging.WARNING)
    log.info("Logging at %s to console and %s", config.LOG_LEVEL, config.APP_LOG_FILE)


def create_app(
    data_dir: Path = config.DATA_DIR, worker_factory=RemoteWorker, store=None,
    start_mcp: bool = False,
) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        log.info("Starting VistaFlow: data=%s remote=%s@%s engine=%s",
                 data_dir, config.SSH_USER, config.SSH_HOST, config.DEFAULT_ENGINE)
        try:
            app.state.storage = Storage(data_dir)
            log.debug("Storage ready at %s", data_dir)
            app.state.store = store or RemoteStore()
            log.debug("Remote store ready for %s", config.REMOTE_DATA_DIR)
            app.state.runner = Runner(app.state.storage, worker_factory)
            app.state.runner.start()
            log.info("Background runner started")
            if start_mcp:
                mcp_bridge.start()  # In the background: the bridge takes ~10 s to start.
        except Exception:
            log.exception("VistaFlow startup failed")
            raise
        try:
            yield
        finally:
            log.info("Stopping VistaFlow")
            app.state.runner.stop()
            mcp_bridge.close()
            log.info("VistaFlow stopped")

    app = FastAPI(title="VistaFlow", lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["http://127.0.0.1:3000", "http://localhost:3000"],
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.include_router(router)

    @app.middleware("http")
    async def log_request(request: Request, call_next):
        started = time.monotonic()
        try:
            response = await call_next(request)
        except Exception:
            log.exception("Request failed: %s %s", request.method, request.url.path)
            raise
        elapsed_ms = (time.monotonic() - started) * 1000
        level = logging.WARNING if response.status_code >= 400 else logging.DEBUG
        log.log(level, "%s %s -> %s in %.1f ms",
                request.method, request.url.path, response.status_code, elapsed_ms)
        return response

    @app.exception_handler(Exception)
    async def report_error(request: Request, exc: Exception):
        message = str(exc) if isinstance(exc, StepError) else describe(exc)
        where = f"{request.method} {request.url.path}"
        log.error("%s: %s", where, message, exc_info=exc)
        return JSONResponse({"detail": f"{message} (during {where})"}, status_code=500)

    app.mount("/static", StaticFiles(directory=config.STATIC_DIR), name="static")

    @app.get("/", include_in_schema=False)
    def index():
        return FileResponse(config.STATIC_DIR / "index.html")

    return app


if __name__ == "__main__":
    setup_logging()
    uvicorn.run(create_app(start_mcp=True), host=config.APP_HOST, port=config.APP_PORT)
