"""SSH access to the GPU server: upload worker code, manage files, drive the worker."""

import json
import logging
import posixpath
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
_sync_lock = threading.Lock()
_code_synced = False


class WorkerError(RuntimeError):
    pass


def connect() -> paramiko.SSHClient:
    """Unknown or changed host keys are rejected."""
    log.info("Connecting to %s@%s:%s", config.SSH_USER, config.SSH_HOST, config.SSH_PORT)
    client = paramiko.SSHClient()
    client.load_system_host_keys()
    if config.KNOWN_HOSTS_FILE.exists():
        client.load_host_keys(str(config.KNOWN_HOSTS_FILE))
    client.connect(
        config.SSH_HOST, port=config.SSH_PORT, username=config.SSH_USER,
        password=config.ssh_password(), timeout=config.SSH_CONNECT_TIMEOUT_S,
        look_for_keys=False, allow_agent=False,
    )
    transport = client.get_transport()
    if transport is not None:
        transport.set_keepalive(30)
    log.info("SSH connection established")
    return client


# --- Worker code ---
def remote(*parts: str) -> str:
    """A path inside the worker code folder."""
    return posixpath.join(config.REMOTE_DIR, *parts)


def in_remote_dir(command: str) -> str:
    """Wrap a command so the remote shell runs it inside the worker folder."""
    if config.REMOTE_OS == "windows":
        return f'cd /d "%USERPROFILE%\\{config.REMOTE_DIR}" && {command}'
    return f'cd "$HOME/{config.REMOTE_DIR}" && {command}'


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
                log.debug("Uploading worker file %s", path.name)
                sftp.put(str(path), target + ".part")
                sftp.posix_rename(target + ".part", target)
                sent.append(path.name)
        _code_synced = True
        log.info("Uploaded %d worker file(s): %s", len(sent), ", ".join(sent))
        return sent


def ensure_code(sftp) -> None:
    """Upload the worker code once per app start."""
    if not _code_synced:
        sync_code(sftp)


def run_tool(client, *args: str) -> dict:
    """Run `worker.cli` on the server and return its JSON reply."""
    quoted = " ".join(f'"{arg}"' for arg in args)
    command = in_remote_dir(f"{config.REMOTE_PYTHON} -m worker.cli {quoted}")
    log.debug("Remote tool command: %s", command)
    _, stdout, stderr = client.exec_command(command, timeout=config.REMOTE_COMMAND_TIMEOUT_S)
    output = stdout.read().decode(errors="replace").strip()
    detail = stderr.read().decode(errors="replace").strip()
    if output:
        try:
            return json.loads(output.splitlines()[-1])
        except json.JSONDecodeError as exc:
            raise WorkerError(
                f"The GPU server returned unreadable JSON: {output[-500:] or detail[-500:]}"
            ) from exc
    log.warning("Remote tool gave no stdout; stderr: %s", detail[-500:])
    raise WorkerError(f"The GPU server command gave no reply. {detail[-500:]}")


# --- Stored data ---
def geonemo_settings() -> dict:
    """Everything the worker needs to reach GeoNeMo and map host paths into it."""
    return {
        "base_url": config.GEONEMO_BASE_URL,
        "token": config.geonemo_token(),
        "project_id": config.GEONEMO_PROJECT_ID,
        "collection": config.GEONEMO_COLLECTION,
        "profile_id": config.GEONEMO_PROFILE_ID,
        "space_id": config.GEONEMO_SPACE_ID,
        "poll_s": config.GEONEMO_POLL_S,
        "timeout_s": config.GEONEMO_TIMEOUT_S,
        "source_path_prefix": config.GEONEMO_SOURCE_PATH_PREFIX,
        "source_path_mount": config.GEONEMO_SOURCE_PATH_MOUNT,
    }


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
        log.info("Creating remote GPU worker")
        with step(f"Connecting to the GPU server {config.SSH_HOST}"):
            self.client = connect()
        try:
            with step("Uploading the worker code to the GPU server"):
                self.sftp = self.client.open_sftp()
                sync_code(self.sftp)
            with step("Starting the worker process on the GPU server"):
                self.channel = self.client.get_transport().open_session()
                command = f"{config.REMOTE_PYTHON} -u -m worker.main"
                log.debug("Starting remote command: %s", command)
                self.channel.exec_command(in_remote_dir(command))
                self.stdin = self.channel.makefile_stdin("w")
                self.stdout = self.channel.makefile("r")
                threading.Thread(target=self._drain_logs, daemon=True).start()
                settings = geonemo_settings()
                log.debug("Sending worker init (geonemo=%s lazy_sam3=True)",
                          settings.get("base_url"))
                self._send({
                    "hf_token": config.hf_token(),
                    "geonemo": settings,
                    "lazy_sam3": True,
                })
            with step("Waiting for the GPU worker"):
                self._wait_for("ready", config.WORKER_START_TIMEOUT_S)
            log.info("GPU worker is ready")
        except Exception:
            log.exception("GPU worker startup failed")
            self.close()
            raise

    def _drain_logs(self) -> None:
        # stderr must be read, or a full buffer would stall the worker.
        log.debug("Streaming GPU worker logs to %s", config.WORKER_LOG_FILE)
        try:
            config.WORKER_LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
            with open(config.WORKER_LOG_FILE, "ab") as log_file:
                while True:
                    chunk = self.channel.recv_stderr(4096)
                    if chunk:
                        log_file.write(chunk)
                        log_file.flush()
                    elif self.channel.exit_status_ready() or self.channel.closed:
                        log.debug("GPU worker log stream ended")
                        return
        except (OSError, TimeoutError, paramiko.SSHException) as exc:
            log.warning("Stopped writing the worker log: %s", exc)

    def _send(self, message: dict) -> None:
        log.debug("Sending worker message: %s",
                  {key: value for key, value in message.items()
                   if key not in ("hf_token", "params", "geonemo")})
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
            try:
                message = json.loads(line)
            except json.JSONDecodeError as exc:
                raise WorkerError(f"Worker sent unreadable JSON: {line[:500]}") from exc
            kind = message.get("event")
            log.debug("Worker event: %s", kind)
            if kind == event:
                return message
            if kind == "progress" and progress:
                progress(message.get("done"), message.get("total"))
            elif kind in ("error", "fatal"):
                raise WorkerError(message.get("message", "Worker failed without a message"))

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

        log.info("SAM3 job %s: %s -> %s (class=%s confidence=%s)",
                 run_id, image, out_dir, target_class, confidence)
        completed = False
        try:
            with step("Running inference on the GPU server"):
                self._send({
                    "engine": "sam3", "input": image, "out_dir": out_dir,
                    "class": target_class, "confidence": confidence,
                })
                timeout = config.WORKER_SILENCE_TIMEOUT_S
                result = self._wait_for("done", timeout, progress)["result"]
            completed = True
            log.info("SAM3 job %s returned: %s", run_id, result)
            return result
        except Exception:
            log.exception("SAM3 job %s failed", run_id)
            raise
        finally:
            if not completed:  # Do not leave partial results behind.
                log.warning("Cleaning partial SAM3 output %s", out_dir)
                remove_folder(self.sftp, out_dir)

    def run_lulc(
        self, project_id: str, image_id: str, run_id: str,
        params: dict, progress: Callable[[int, int], None],
    ) -> dict:
        """Cluster GeoNeMo embeddings into LULC classes on the GPU server."""
        image = data_path("projects", project_id, "inputs", f"{image_id}.tif")
        out_dir = data_path("projects", project_id, "runs", run_id)
        with step("Finding the image on the GPU server"):
            try:
                self.sftp.stat(image)
            except FileNotFoundError as exc:
                raise WorkerError(f"{image} does not exist. Upload the image again.") from exc

        log.info("LULC job %s: %s -> %s params=%s", run_id, image, out_dir, params)
        completed = False
        try:
            with step("Running LULC on the GPU server"):
                self._send({
                    "engine": "geonemo_lulc", "input": image,
                    "out_dir": out_dir, "params": params,
                })
                timeout = max(config.WORKER_SILENCE_TIMEOUT_S, config.GEONEMO_TIMEOUT_S)
                result = self._wait_for("done", timeout, progress)["result"]
            completed = True
            log.info("LULC job %s returned backend=%s tiles=%s seconds=%s",
                     run_id, result.get("backend"), result.get("tiles"), result.get("seconds"))
            return result
        except Exception:
            log.exception("LULC job %s failed", run_id)
            raise
        finally:
            if not completed:  # Do not leave partial results behind.
                log.warning("Cleaning partial LULC output %s", out_dir)
                remove_folder(self.sftp, out_dir)

    def close(self) -> None:
        self.client.close()  # Closing stdin ends the worker process.
