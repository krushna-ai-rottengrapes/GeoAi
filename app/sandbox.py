"""Run model-written Python in a disposable Docker container.

The code is untrusted. Each run gets its own container with no network, a read-only root
filesystem, no capabilities, a non-root user and CPU, memory, process and time limits.

    /work/staged   the conversation's staged rasters (read-only)
    /work/out      this run's output directory (the only writable path besides /tmp)
    /work/main.py  the code (read-only)
"""

from __future__ import annotations

import os
import shutil
import subprocess
import uuid

from app import config
from app.workspace import Workspace

MAX_LOG_CHARS = 4000
MAX_PREVIEW_BYTES = 8000  # Small text outputs are returned inline so the model can read them.
TEXT_TYPES = ("application/json", "text/plain", "text/csv")


class SandboxError(RuntimeError):
    """The sandbox could not run the code."""


def run_python(workspace: Workspace, code: str) -> dict:
    docker = shutil.which("docker")
    if docker is None:
        raise SandboxError("Docker is not available on the backend host")
    out, out_relative = workspace.new_output_dir("python")
    os.chmod(out, 0o777)  # Writable by the container's non-root user on Linux hosts.
    script = workspace.root / ".code" / f"{out.name}.py"
    script.parent.mkdir(exist_ok=True)
    script.write_text(code, encoding="utf-8")

    name = f"vistaflow-sandbox-{uuid.uuid4().hex[:12]}"
    command = [
        docker, "run", "--rm", "--pull", "never", "--name", name,
        "--network", "none", "--read-only", "--tmpfs", "/tmp:size=256m",
        "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
        "--cpus", config.SANDBOX_CPUS, "--memory", config.SANDBOX_MEMORY, "--pids-limit", "128",
        "-e", "HOME=/tmp", "-e", "MPLCONFIGDIR=/tmp",
        "-v", f"{workspace.staged}:/work/staged:ro",
        "-v", f"{out}:/work/out:rw",
        "-v", f"{script}:/work/main.py:ro",
        config.SANDBOX_IMAGE, "python", "-I", "/work/main.py",
    ]
    try:
        completed = subprocess.run(command, capture_output=True,
                                   timeout=config.SANDBOX_TIMEOUT_S, check=False)
    except subprocess.TimeoutExpired as exc:
        subprocess.run([docker, "kill", name], capture_output=True, check=False)
        raise SandboxError(f"code did not finish in {config.SANDBOX_TIMEOUT_S:.0f} s") from exc

    artifacts = workspace.artifacts(out_relative)
    if (len(artifacts) > config.SANDBOX_MAX_OUTPUT_FILES
            or sum(item["bytes"] for item in artifacts) > config.SANDBOX_MAX_OUTPUT_BYTES):
        shutil.rmtree(out)
        raise SandboxError(
            f"outputs exceed {config.SANDBOX_MAX_OUTPUT_FILES} files or "
            f"{config.SANDBOX_MAX_OUTPUT_BYTES // 1024**2} MiB and were discarded"
        )
    return {
        "ok": completed.returncode == 0,
        "exit_code": completed.returncode,
        "stdout": completed.stdout.decode(errors="replace")[-MAX_LOG_CHARS:],
        "stderr": completed.stderr.decode(errors="replace")[-MAX_LOG_CHARS:],
        "file_contents": {
            item["path"]: workspace.resolve(item["path"]).read_text(encoding="utf-8", errors="replace")
            for item in artifacts
            if item["media_type"] in TEXT_TYPES and item["bytes"] <= MAX_PREVIEW_BYTES
        },
        "artifacts": artifacts,
    }
