"""Long-running GPU worker. The host starts it over SSH and talks JSON lines.

stdin : {"hf_token": "...", "geonemo": {...}, "lazy_sam3": true}   once,
        then one job per line
        {"engine": "geonemo_lulc", "input": "...", "out_dir": "...", "params": {...}}
        {"engine": "sam3", "input": "...", "out_dir": "...", "class": "...", "confidence": 0.5}
stdout: {"event": "ready" | "progress" | "done" | "error" | "fatal", ...}
Logs go to stderr. The worker exits when stdin closes.
"""

import json
import logging
import os
import sys
import time
from pathlib import Path

from worker import pipeline
from worker.errors import StepError, describe

LULC_ENGINES = {"lulc", "geonemo_lulc"}
log = logging.getLogger("worker")


def serve(requests, send, load_segmenter, lazy_sam3=False) -> None:
    log.info("GPU worker starting (lazy_sam3=%s)", lazy_sam3)
    raw_init = requests.readline()
    try:
        init = json.loads(raw_init or "{}")
    except json.JSONDecodeError as exc:
        log.exception("Cannot read worker init: %r", raw_init[:500])
        send({"event": "fatal", "message": f"Invalid worker init: {exc}"})
        return
    if init.get("hf_token"):
        os.environ["HF_TOKEN"] = init["hf_token"]  # kept in memory, never written
    init_geonemo = init.get("geonemo") or {}
    if init_geonemo:
        log.info("GeoNeMo target: %s project=%s collection=%s",
                 init_geonemo.get("base_url"), init_geonemo.get("project_id"),
                 init_geonemo.get("collection"))

    segmenter = None

    def get_segmenter():
        nonlocal segmenter
        if segmenter is None:
            segmenter = load_segmenter()
        return segmenter

    if not lazy_sam3:
        try:
            log.info("Loading SAM3 model eagerly")
            get_segmenter()
            log.info("SAM3 model loaded")
        except Exception as exc:
            log.exception("SAM3 model failed to load")
            send({"event": "fatal",
                  "message": f"Model failed to load: {type(exc).__name__}: {exc}"})
            return
    send({"event": "ready"})
    log.info("GPU worker ready")

    for line in iter(requests.readline, ""):
        started = time.monotonic()
        try:
            try:
                job = json.loads(line)
            except json.JSONDecodeError as exc:
                log.exception("Cannot read job: %r", line[:500])
                send({"event": "error", "message": f"Invalid job JSON: {exc}"})
                continue
            engine = job.get("engine") or "sam3"
            log.info("Job received: engine=%s input=%s out=%s",
                     engine, job.get("input"), job.get("out_dir"))

            def progress(done, total, _started=started):
                log.debug("Progress %s/%s after %.1fs",
                          done, total or "?", time.monotonic() - _started)
                send({"event": "progress", "done": done, "total": total})

            if engine in LULC_ENGINES:
                from worker import lulc

                params = dict(job.get("params") or {})
                if init_geonemo:
                    params.setdefault("geonemo", init_geonemo)
                log.debug("LULC parameters: %s", params)
                result = lulc.run(
                    Path(job["input"]), Path(job["out_dir"]), params, progress=progress
                )
            else:
                seg = get_segmenter()
                result = pipeline.run(
                    Path(job["input"]),
                    Path(job["out_dir"]),
                    job["class"],
                    job["confidence"],
                    predict=lambda tile: seg.segment(tile, job["class"], job["confidence"]),
                    progress=progress,
                )
            log.info("Job finished in %.1fs: %s",
                     time.monotonic() - started, _result_summary(result))
            send({"event": "done", "result": result})
        except Exception as exc:
            log.exception("Job failed after %.1fs", time.monotonic() - started)
            message = str(exc) if isinstance(exc, StepError) else describe(exc)
            send({"event": "error", "message": message})


def _result_summary(result) -> str:
    if not isinstance(result, dict):
        return type(result).__name__
    keys = ("engine", "backend", "class", "tiles", "seconds", "positive_pixels")
    return ", ".join(f"{key}={result[key]}" for key in keys if key in result) or "no summary"


def main() -> None:
    # Keep the real stdout for the protocol; send all other output to stderr.
    protocol = os.fdopen(os.dup(1), "w", encoding="utf-8")
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    logging.basicConfig(
        level=getattr(logging, os.getenv("WORKER_LOG_LEVEL", "DEBUG").upper(), logging.DEBUG),
        stream=sys.stderr,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        force=True,
    )

    def send(message: dict) -> None:
        protocol.write(json.dumps(message) + "\n")
        protocol.flush()

    def load_segmenter():
        from worker.sam3_client import Sam3Segmenter

        return Sam3Segmenter()

    serve(sys.stdin, send, load_segmenter, lazy_sam3=True)


if __name__ == "__main__":
    main()
