"""Background queue: one job at a time on the GPU."""

import logging
import queue
import threading
import time

from app import config
from app.gpu import RemoteWorker, WorkerError
from app.storage import Storage
from worker.errors import StepError, describe

log = logging.getLogger(__name__)
_STOP = object()


class Runner:
    def __init__(self, storage: Storage, worker_factory=RemoteWorker):
        self.storage = storage
        self.worker_factory = worker_factory
        self.worker = None
        self.queue: queue.Queue = queue.Queue()
        self.thread = threading.Thread(target=self._loop, daemon=True)

    def start(self) -> None:
        recovered = self.storage.recover_runs()
        if recovered:
            log.info("Recovered %d unfinished run(s): %s", len(recovered), recovered)
        for run_id in recovered:
            self.queue.put(run_id)
        self.thread.start()
        log.debug("Runner thread started")

    def submit(self, run_id: str) -> None:
        log.info("Queued run %s", run_id)
        self.queue.put(run_id)

    def stop(self) -> None:
        self.queue.put(_STOP)
        self.thread.join(timeout=5)
        self._close_worker()

    def _loop(self) -> None:
        while True:
            try:
                item = self.queue.get(timeout=config.WORKER_IDLE_SHUTDOWN_S)
            except queue.Empty:
                self._close_worker()
                continue
            if item is _STOP:
                return
            try:
                self._process(item)
            except Exception:  # The queue must survive any single job.
                log.exception("Run %s could not be recorded", item)

    def _process(self, run_id: str) -> None:
        run = self.storage.run(run_id)
        if run is None:
            log.error("Run %s is no longer in storage; skipping", run_id)
            return
        engine = run.get("engine") or "sam3"
        started = time.monotonic()
        log.info("Starting run %s: project=%s image=%s engine=%s params=%s",
                 run_id, run["project_id"], run["image_id"], engine, run.get("params"))
        self.storage.update_run(run_id, status="running")
        try:
            if self.worker is None:
                log.debug("Creating GPU worker")
                self.worker = self.worker_factory()
                log.debug("GPU worker ready")

            def progress(done, total):
                log.debug("Run %s progress: %s/%s", run_id, done, total or "?")
                if total is None:
                    self.storage.update_run(run_id, tiles_done=done)
                else:
                    self.storage.update_run(run_id, tiles_done=done, tiles_total=total)

            if engine == "sam3":
                result = self.worker.run(
                    project_id=run["project_id"],
                    image_id=run["image_id"],
                    run_id=run_id,
                    target_class=run["target_class"],
                    confidence=run["confidence"],
                    progress=progress,
                )
            else:
                result = self.worker.run_lulc(
                    project_id=run["project_id"],
                    image_id=run["image_id"],
                    run_id=run_id,
                    params=run.get("params") or {},
                    progress=progress,
                )
            elapsed = time.monotonic() - started
            log.info("Run %s completed in %.1fs: %s", run_id, elapsed, _summary(result))
            self.storage.update_run(run_id, status="completed", result=result)
        except Exception as exc:
            elapsed = time.monotonic() - started
            log.exception("Run %s failed after %.1fs", run_id, elapsed)
            known = isinstance(exc, (StepError, WorkerError))
            message = str(exc) if known else describe(exc)
            try:
                self.storage.update_run(run_id, status="failed", error=message)
            except Exception:
                log.exception("Could not record failure for run %s", run_id)
            self._close_worker()  # Start clean for the next job.

    def _close_worker(self) -> None:
        if self.worker is not None:
            try:
                log.debug("Closing GPU worker")
                self.worker.close()
            finally:
                self.worker = None


def _summary(result) -> str:
    """A short, log-safe view of a finished run."""
    if not isinstance(result, dict):
        return type(result).__name__
    keys = ("engine", "backend", "class", "tiles", "seconds", "positive_pixels")
    return ", ".join(f"{key}={result[key]}" for key in keys if key in result) or "no summary"
