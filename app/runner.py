"""Background queue: one job at a time on the GPU."""

import logging
import queue
import threading

from app import config
from app.gpu import RemoteWorker, WorkerError, run_comparison
from app.storage import Storage
from worker.errors import StepError, describe

log = logging.getLogger(__name__)
_STOP = object()


class Runner:
    def __init__(self, storage: Storage, worker_factory=RemoteWorker, comparer=run_comparison):
        self.storage = storage
        self.worker_factory = worker_factory
        self.comparer = comparer
        self.worker = None
        self.queue: queue.Queue = queue.Queue()
        self.thread = threading.Thread(target=self._loop, daemon=True)

    def start(self) -> None:
        for run_id in self.storage.recover_runs():
            self.queue.put(("run", run_id))
        for comparison_id in self.storage.recover_comparisons():
            self.queue.put(("comparison", comparison_id))
        self.thread.start()

    def submit(self, run_id: str) -> None:
        self.queue.put(("run", run_id))

    def submit_comparison(self, comparison_id: str) -> None:
        self.queue.put(("comparison", comparison_id))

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
            kind, job_id = item
            try:
                if kind == "run":
                    self._process(job_id)
                else:
                    self._compare(job_id)
            except Exception:  # The queue must survive any single job.
                log.exception("%s %s could not be recorded", kind, job_id)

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

    def _compare(self, comparison_id: str) -> None:
        job = self.storage.comparison(comparison_id)
        self._close_worker()  # The comparison loads its own models; free the GPU first.
        self.storage.update_comparison(comparison_id, status="running", stage="starting")
        partial, failed = {}, []

        def on_model(kind: str, details: dict) -> None:
            """A model finished: keep its summary so the page can show it at once."""
            if kind == "MODEL_DONE":
                partial[details["model"]] = details
            else:
                failed.append(details["model"])
            self.storage.update_comparison(
                comparison_id, result={"partial": partial, "failed": failed})

        try:
            result = self.comparer(
                project_id=job["project_id"], image_id=job["image_id"],
                comparison_id=comparison_id, classes=job["classes"], models=job["models"],
                reference=job["reference"],
                progress=lambda done, total, stage: self.storage.update_comparison(
                    comparison_id, steps_done=done, steps_total=total, stage=stage),
                on_model=on_model,
            )
            self.storage.update_comparison(comparison_id, status="completed", result=result,
                                           stage="done")
        except Exception as exc:
            log.exception("Comparison %s failed", comparison_id)
            known = isinstance(exc, (StepError, WorkerError))
            self.storage.update_comparison(
                comparison_id, status="failed", error=str(exc) if known else describe(exc))

    def _close_worker(self) -> None:
        if self.worker is not None:
            try:
                self.worker.close()
            finally:
                self.worker = None
