"""Long-running GPU worker. The host starts it over SSH and talks JSON lines.

stdin : {"hf_token": "..."}   once, then one job per line
        {"input": "...", "out_dir": "...", "class": "...", "confidence": 0.5}
stdout: {"event": "ready" | "progress" | "done" | "error" | "fatal", ...}
Logs go to stderr. The worker exits when stdin closes.
"""

import json
import os
import sys
import traceback
from pathlib import Path

from worker import pipeline
from worker.errors import StepError, describe


def serve(requests, send, load_segmenter) -> None:
    init = json.loads(requests.readline() or "{}")
    if init.get("hf_token"):
        os.environ["HF_TOKEN"] = init["hf_token"]  # kept in memory, never written
    try:
        segmenter = load_segmenter()
    except Exception as exc:
        traceback.print_exc()
        send({"event": "fatal", "message": f"Model failed to load: {type(exc).__name__}: {exc}"})
        return
    send({"event": "ready"})

    for line in iter(requests.readline, ""):
        try:
            job = json.loads(line)
            result = pipeline.run(
                Path(job["input"]),
                Path(job["out_dir"]),
                job["class"],
                job["confidence"],
                predict=lambda tile: segmenter.segment(tile, job["class"], job["confidence"]),
                progress=lambda done, total: send(
                    {"event": "progress", "done": done, "total": total}
                ),
            )
            send({"event": "done", "result": result})
        except Exception as exc:
            traceback.print_exc()
            message = str(exc) if isinstance(exc, StepError) else describe(exc)
            send({"event": "error", "message": message})


def main() -> None:
    # Keep the real stdout for the protocol; send all other output to stderr.
    protocol = os.fdopen(os.dup(1), "w", encoding="utf-8")
    os.dup2(2, 1)
    sys.stdout = sys.stderr

    def send(message: dict) -> None:
        protocol.write(json.dumps(message) + "\n")
        protocol.flush()

    def load_segmenter():
        from worker.sam3_client import Sam3Segmenter

        return Sam3Segmenter()

    serve(sys.stdin, send, load_segmenter)


if __name__ == "__main__":
    main()
