"""One-off tasks the host runs on the GPU server, where the files are.

    python -m worker.cli free-space <folder>
    python -m worker.cli inspect <geotiff>
    python -m worker.cli metadata <geotiff>

Prints one JSON line. Does not load the model.
"""

import json
import shutil
import sys
import traceback
from pathlib import Path

import rasterio

from worker import metadata, raster
from worker.errors import describe


def free_space(path: Path) -> int:
    return shutil.disk_usage(path).free


def inspect(path: Path) -> dict:
    with rasterio.open(path, driver="GTiff") as src:
        return raster.validate(src)


COMMANDS = {"free-space": free_space, "inspect": inspect, "metadata": metadata.read}


def execute(command: str, path: Path) -> dict:
    """`invalid` means the file itself is the problem, not the server."""
    try:
        return {"ok": True, "data": COMMANDS[command](path)}
    except raster.RasterError as exc:
        return {"ok": False, "invalid": True, "error": str(exc)}
    except Exception as exc:
        traceback.print_exc()
        reason = describe(exc).replace(str(path), "the file").replace(path.as_posix(), "the file")
        invalid = isinstance(exc, rasterio.errors.RasterioError)
        return {"ok": False, "invalid": invalid, "error": reason}


if __name__ == "__main__":
    print(json.dumps(execute(sys.argv[1], Path(sys.argv[2]))))
