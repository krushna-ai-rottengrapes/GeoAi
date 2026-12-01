"""Start the API: python -m app.main"""

import logging
from contextlib import asynccontextmanager
from pathlib import Path

import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from app import config
from app.api import router
from app.gpu import RemoteWorker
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
        level=logging.INFO, handlers=handlers,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    logging.getLogger("paramiko").setLevel(logging.WARNING)


def create_app(
    data_dir: Path = config.DATA_DIR, worker_factory=RemoteWorker, store=None
) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.storage = Storage(data_dir)
        app.state.store = store or RemoteStore()
        app.state.runner = Runner(app.state.storage, worker_factory)
        app.state.runner.start()
        yield
        app.state.runner.stop()

    app = FastAPI(title="VistaFlow", lifespan=lifespan)
    app.include_router(router)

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
    uvicorn.run(create_app(), host=config.APP_HOST, port=config.APP_PORT)
