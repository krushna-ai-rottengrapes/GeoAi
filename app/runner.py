"""Background queue: one job at a time on the GPU."""

import logging
import queue
import threading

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
        for run_id in self.storage.recover_runs():
            self.queue.put(run_id)
        self.thread.start()

    def submit(self, run_id: str) -> None:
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
        self.storage.update_run(run_id, status="running")
        try:
            if self.worker is None:
                self.worker = self.worker_factory()
            result = self.worker.run(
                project_id=run["project_id"],
                image_id=run["image_id"],
                run_id=run_id,
                target_class=run["target_class"],
                confidence=run["confidence"],
                progress=lambda done, total: self.storage.update_run(
                    run_id, tiles_done=done, tiles_total=total
                ),
            )
            self.storage.update_run(run_id, status="completed", result=result)
        except Exception as exc:
            log.exception("Run %s failed", run_id)
            known = isinstance(exc, (StepError, WorkerError))
            message = str(exc) if known else describe(exc)
            self.storage.update_run(run_id, status="failed", error=message)
            self._close_worker()  # Start clean for the next job.

    def _close_worker(self) -> None:
        if self.worker is not None:
            try:
                self.worker.close()
            finally:
                self.worker = None
