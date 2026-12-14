"""One-off tasks the host runs on the GPU server, where the files are.

    python -m worker.cli free-space <folder>
    python -m worker.cli inspect <geotiff>
    python -m worker.cli metadata <geotiff>

Prints one JSON line. Does not load the model.
"""

import json
import logging
import os
import shutil
import sys
from pathlib import Path

import rasterio

from worker import metadata, raster
from worker.errors import describe

log = logging.getLogger(__name__)


def free_space(path: Path) -> int:
    return shutil.disk_usage(path).free


def inspect(path: Path) -> dict:
    with rasterio.open(path, driver="GTiff") as src:
        return raster.validate(src)


COMMANDS = {"free-space": free_space, "inspect": inspect, "metadata": metadata.read}


def execute(command: str, path: Path) -> dict:
    """`invalid` means the file itself is the problem, not the server."""
    log.info("Running tool command %s on %s", command, path)
    try:
        data = COMMANDS[command](path)
        log.debug("Tool command %s result: %s", command, data)
        return {"ok": True, "data": data}
    except raster.RasterError as exc:
        log.warning("Tool command %s rejected the file: %s", command, exc)
        return {"ok": False, "invalid": True, "error": str(exc)}
    except Exception as exc:
        log.exception("Tool command %s failed", command)
        reason = describe(exc).replace(str(path), "the file").replace(path.as_posix(), "the file")
        invalid = isinstance(exc, rasterio.errors.RasterioError)
        return {"ok": False, "invalid": invalid, "error": reason}


if __name__ == "__main__":
    logging.basicConfig(
        level=getattr(logging, os.getenv("WORKER_LOG_LEVEL", "INFO").upper(), logging.INFO),
        stream=sys.stderr,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        force=True,
    )
    print(json.dumps(execute(sys.argv[1], Path(sys.argv[2]))))
