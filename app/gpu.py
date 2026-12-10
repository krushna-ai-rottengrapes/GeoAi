"""SSH access to the GPU server: upload worker code, manage files, drive the worker."""

import json
import logging
import posixpath
import re
import stat
import threading
from typing import Callable

import paramiko

from app import config
from worker.errors import step

WORKER_SOURCE = config.BASE_DIR / "worker"
WORKER_FILE_PATTERNS = ("*.py", "requirements.txt")  # Nothing else leaves this PC.
REMOTE_ERRORS = (OSError, EOFError, paramiko.SSHException)

log = logging.getLogger(__name__)
remote_log = logging.getLogger("gpu")  # lines printed by the worker on the GPU server

_TILE_LINE = re.compile(r"tile \d+/\d+\s*$")


def echo_remote_line(line: str) -> None:
    """Show one line from the GPU server in the app's console (the log files keep every line).

    Progress messages become "[3/16] running sam3: tile 120 of 900, about 4 min left"; a
    model's raw "tile 120/900" line is skipped because that progress message repeats it.
    """
    line = line.rsplit("\r", 1)[-1].strip()  # progress bars redraw with carriage returns
    if not line or _TILE_LINE.search(line):
        return
    if line.startswith("PROGRESS "):
        try:
            p = json.loads(line[len("PROGRESS "):])
            line = f"[{p['done']}/{p['total']}] {p['stage']}"
        except (json.JSONDecodeError, KeyError, TypeError):
            pass
    elif line.startswith(("MODEL_DONE ", "MODEL_FAILED ")):
        kind, _, body = line.partition(" ")
        try:
            details = json.loads(body)
        except json.JSONDecodeError:
            details = {}
        line = f"{kind} {details.get('model', '?')}"
        if isinstance(details.get("seconds"), (int, float)):
            line += f" ({details['seconds']:.0f} s)"
    if len(line) > config.CONSOLE_LINE_MAX:
        line = line[:config.CONSOLE_LINE_MAX] + " ..."
    remote_log.info("%s", line)
_sync_lock = threading.Lock()
_code_synced = False


class WorkerError(RuntimeError):
    pass


def connect() -> paramiko.SSHClient:
    """Unknown or changed host keys are rejected."""
    client = paramiko.SSHClient()
    client.load_system_host_keys()
    if config.KNOWN_HOSTS_FILE.exists():
        client.load_host_keys(str(config.KNOWN_HOSTS_FILE))
    client.connect(
        config.SSH_HOST, port=config.SSH_PORT, username=config.SSH_USER,
        password=config.ssh_password(), timeout=config.SSH_CONNECT_TIMEOUT_S,
        look_for_keys=False, allow_agent=False,
    )
    client.get_transport().set_keepalive(30)
    return client


# --- Worker code ---
def remote(*parts: str) -> str:
    """A path inside the worker code folder."""
    return posixpath.join(config.REMOTE_DIR, *parts)


def in_remote_dir(command: str) -> str:
    """Wrap a command so cmd.exe runs it inside the worker folder."""
    return f'cd /d "%USERPROFILE%\\{config.REMOTE_DIR}" && {command}'


def make_dirs(sftp, path: str) -> None:
    current = ""
    for part in path.split("/"):
        current = posixpath.join(current, part)
        ensure_dir(sftp, current)


def ensure_dir(sftp, path: str) -> None:
    try:
        sftp.stat(path)
    except FileNotFoundError:
        try:
            sftp.mkdir(path)
        except OSError:
            sftp.stat(path)  # Fine if another request created it just now.


def sync_code(sftp) -> list[str]:
    global _code_synced
    with _sync_lock:
        make_dirs(sftp, remote("worker"))
        sent = []
        for pattern in WORKER_FILE_PATTERNS:
            for path in sorted(WORKER_SOURCE.glob(pattern)):
                target = remote("worker", path.name)
                sftp.put(str(path), target + ".part")
                sftp.posix_rename(target + ".part", target)
                sent.append(path.name)
        _code_synced = True
        return sent


def ensure_code(sftp) -> None:
    """Upload the worker code once per app start."""
    if not _code_synced:
        sync_code(sftp)


def run_tool(client, *args: str) -> dict:
    """Run `worker.cli` on the server and return its JSON reply."""
    quoted = " ".join(f'"{arg}"' for arg in args)
    command = in_remote_dir(f"{config.REMOTE_PYTHON} -m worker.cli {quoted}")
    _, stdout, stderr = client.exec_command(command, timeout=config.REMOTE_COMMAND_TIMEOUT_S)
    output = stdout.read().decode(errors="replace").strip()
    if output:
        return json.loads(output.splitlines()[-1])
    detail = stderr.read().decode(errors="replace").strip()[-500:]
    raise WorkerError(f"The GPU server command gave no reply. {detail}")


# --- Stored data ---
def data_path(*parts: str) -> str:
    """A path inside the data folder on the GPU server."""
    return posixpath.join(config.REMOTE_DATA_DIR, *parts)


def make_data_dirs(sftp, *parts: str) -> str:
    """Create the data folder and `parts` below it. Its parent must already exist."""
    current = config.REMOTE_DATA_DIR
    ensure_dir(sftp, current)
    for part in parts:
        current = posixpath.join(current, part)
        ensure_dir(sftp, current)
    return current


def remove_file(sftp, path: str) -> bool:
    """True when the file is gone afterwards."""
    try:
        sftp.remove(path)
    except FileNotFoundError:
        return True
    except REMOTE_ERRORS:
        log.warning("Could not remove %s on the GPU server", path)
        return False
    return True


def remove_folder(sftp, path: str) -> bool:
    """Remove a folder and its contents. True when it is gone afterwards."""
    try:
        entries = sftp.listdir_attr(path)
    except FileNotFoundError:
        return True
    except REMOTE_ERRORS:
        log.warning("Could not list %s on the GPU server", path)
        return False
    for entry in entries:
        child = posixpath.join(path, entry.filename)
        remover = remove_folder if stat.S_ISDIR(entry.st_mode) else remove_file
        remover(sftp, child)
    try:
        sftp.rmdir(path)
    except REMOTE_ERRORS:
        log.warning("Could not remove %s on the GPU server", path)
        return False
    return True


# --- Inference worker ---
class RemoteWorker:
    """One SSH session with one worker process, so the model stays loaded."""

    def __init__(self):
        with step(f"Connecting to the GPU server {config.SSH_HOST}"):
            self.client = connect()
        try:
            with step("Uploading the worker code to the GPU server"):
                self.sftp = self.client.open_sftp()
                sync_code(self.sftp)
            with step("Starting the worker process on the GPU server"):
                self.channel = self.client.get_transport().open_session()
                command = f"{config.REMOTE_PYTHON} -u -m worker.main"
                self.channel.exec_command(in_remote_dir(command))
                self.stdin = self.channel.makefile_stdin("w")
                self.stdout = self.channel.makefile("r")
                threading.Thread(target=self._drain_logs, daemon=True).start()
                self._send({"hf_token": config.hf_token()})
            with step("Loading SAM 3 on the GPU server"):
                self._wait_for("ready", config.WORKER_START_TIMEOUT_S)
        except Exception:
            self.close()
            raise

    def _drain_logs(self) -> None:
        # stderr must be read, or a full buffer would stall the worker.
        pending = b""
        try:
            config.WORKER_LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
            with open(config.WORKER_LOG_FILE, "ab") as log_file:
                while True:
                    chunk = self.channel.recv_stderr(4096)
                    if chunk:
                        log_file.write(chunk)
                        log_file.flush()
                        *lines, pending = (pending + chunk).split(b"\n")
                        for line in lines:
                            echo_remote_line(line.decode(errors="replace"))
                    elif self.channel.exit_status_ready() or self.channel.closed:
                        return
        except (OSError, TimeoutError) as exc:
            log.warning("Stopped writing the worker log: %s", exc)

    def _send(self, message: dict) -> None:
        self.stdin.write(json.dumps(message) + "\n")
        self.stdin.flush()

    def _wait_for(self, event: str, timeout: float, progress=None) -> dict:
        self.channel.settimeout(timeout)
        while True:
            try:
                line = self.stdout.readline()
            except TimeoutError as exc:
                raise WorkerError(f"Worker sent nothing for {timeout} seconds") from exc
            if not line:
                raise WorkerError(f"Worker stopped. See {config.WORKER_LOG_FILE}")
            message = json.loads(line)
            if message["event"] == event:
                return message
            if message["event"] == "progress" and progress:
                progress(message["done"], message["total"])
            elif message["event"] in ("error", "fatal"):
                raise WorkerError(message["message"])

    def run(
        self, project_id: str, image_id: str, run_id: str,
        target_class: str, confidence: float, progress: Callable[[int, int], None],
    ) -> dict:
        """Read the image and write the results directly in the server's data folder."""
        image = data_path("projects", project_id, "inputs", f"{image_id}.tif")
        out_dir = data_path("projects", project_id, "runs", run_id)
        with step("Finding the image on the GPU server"):
            try:
                self.sftp.stat(image)
            except FileNotFoundError as exc:
                raise WorkerError(f"{image} does not exist. Upload the image again.") from exc

        completed = False
        try:
            with step("Running inference on the GPU server"):
                self._send({
                    "input": image, "out_dir": out_dir,
                    "class": target_class, "confidence": confidence,
                })
                timeout = config.WORKER_SILENCE_TIMEOUT_S
                result = self._wait_for("done", timeout, progress)["result"]
            completed = True
            return result
        finally:
            if not completed:  # Do not leave partial results behind.
                remove_folder(self.sftp, out_dir)

    def close(self) -> None:
        self.client.close()  # Closing stdin ends the worker process.


# --- Model comparison (a separate process per comparison, not the resident worker) ---
def comparison_dir(project_id: str, comparison_id: str) -> str:
    return data_path("projects", project_id, "comparisons", comparison_id)


def run_comparison(
    project_id: str, image_id: str, comparison_id: str, classes: list[str],
    models: list[str], reference: str, progress: Callable[[int, int, str], None],
    on_model: Callable[[str, dict], None] | None = None,
) -> dict:
    """Run worker.compare on the server and return its summary.json.

    `on_model("MODEL_DONE" | "MODEL_FAILED", details)` is called as each model finishes, so
    its results can be shown while the others still run. They stay on the server if the
    comparison later fails.
    """
    image = data_path("projects", project_id, "inputs", f"{image_id}.tif")
    out_dir = comparison_dir(project_id, comparison_id)
    with step(f"Connecting to the GPU server {config.SSH_HOST}"):
        client = connect()
    completed, any_done = False, False
    try:
        sftp = client.open_sftp()
        with step("Uploading the worker code to the GPU server"):
            sync_code(sftp)
        with step("Finding the image on the GPU server"):
            try:
                sftp.stat(image)
            except FileNotFoundError as exc:
                raise WorkerError(f"{image} does not exist. Upload the image again.") from exc

        detect = [c for c in classes if c != "surface"]  # "surface" is a switch, not a class
        args = ["--images", image, "--out", out_dir, "--models", ",".join(models),
                "--classes", ",".join(detect)]
        if "surface" in classes:
            args.append("--surface")
        if reference == "osm":
            args.append("--fetch-osm")
        quoted = " ".join(f'"{arg}"' for arg in args)
        command = in_remote_dir(f"{config.REMOTE_PYTHON} -u -m worker.compare {quoted}")
        channel = client.get_transport().open_session()
        channel.set_combine_stderr(True)
        channel.settimeout(config.WORKER_SILENCE_TIMEOUT_S)
        channel.exec_command(command)
        tail: list[str] = []
        config.COMPARE_LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
        with step("Comparing models on the GPU server"), \
                open(config.COMPARE_LOG_FILE, "a", encoding="utf-8") as log_file:
            log_file.write(f"\n=== comparison {comparison_id}\n")
            try:
                for raw in channel.makefile("rb"):
                    line = raw.decode(errors="replace").rstrip()
                    log_file.write(line + "\n")
                    log_file.flush()
                    echo_remote_line(line)
                    if line.startswith("PROGRESS "):
                        p = json.loads(line[len("PROGRESS "):])
                        progress(p["done"], p["total"], p["stage"])
                    elif line.startswith(("MODEL_DONE ", "MODEL_FAILED ")):
                        kind, _, body = line.partition(" ")
                        try:
                            details = json.loads(body)
                        except json.JSONDecodeError:
                            continue
                        any_done = any_done or kind == "MODEL_DONE"
                        if on_model:
                            on_model(kind, details)
                    elif line.strip():
                        tail = (tail + [line])[-8:]
            except TimeoutError as exc:
                raise WorkerError(f"The comparison sent nothing for "
                                  f"{config.WORKER_SILENCE_TIMEOUT_S} seconds") from exc
            status = channel.recv_exit_status()
        if status:
            detail = " | ".join(tail[-4:])
            raise WorkerError(f"The comparison stopped (exit code {status}): {detail}. "
                              f"See {config.COMPARE_LOG_FILE}")
        with step("Reading the comparison summary"):
            with sftp.open(posixpath.join(out_dir, "summary.json")) as f:
                summary = json.load(f)
        completed = True
        return summary
    finally:
        if not completed and not any_done:  # finished models' results are kept for viewing
            try:
                remove_folder(client.open_sftp(), out_dir)
            except REMOTE_ERRORS:
                log.warning("Could not remove the partial comparison %s", out_dir)
        client.close()
