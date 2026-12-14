"""Images and results, which are stored only on the GPU server."""

import logging

from app import config, gpu
from worker.errors import step

log = logging.getLogger(__name__)


class InvalidImage(ValueError):
    """The file is not a usable GeoTIFF."""


class RemoteStore:
    def open(self) -> "RemoteSession":
        """A new connection per request, so requests do not share SSH state."""
        return RemoteSession()


class RemoteSession:
    def __init__(self):
        log.debug("Opening remote session")
        with step(f"Connecting to the GPU server {config.SSH_HOST}"):
            self.client = gpu.connect()
        try:
            with step("Opening file transfer to the GPU server"):
                self.sftp = self.client.open_sftp()
        except Exception:
            log.exception("Could not open file transfer")
            self.close()
            raise

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        self.close()

    def close(self) -> None:
        self.client.close()

    @staticmethod
    def _image(project_id: str, image_id: str) -> str:
        return gpu.data_path("projects", project_id, "inputs", f"{image_id}.tif")

    @staticmethod
    def _output(project_id: str, run_id: str, name: str) -> str:
        return gpu.data_path("projects", project_id, "runs", run_id, name)

    def _tool(self, command: str, path: str):
        gpu.ensure_code(self.sftp)
        reply = gpu.run_tool(self.client, command, path)
        if reply["ok"]:
            return reply["data"]
        if reply["invalid"]:
            raise InvalidImage(reply["error"])
        raise gpu.WorkerError(reply["error"])

    # --- Upload ---
    def free_space(self) -> int:
        folder = gpu.make_data_dirs(self.sftp)
        return self._tool("free-space", folder)

    def create_upload(self, project_id: str, image_id: str):
        """A writable file under a temporary name."""
        gpu.make_data_dirs(self.sftp, "projects", project_id, "inputs")
        path = self._image(project_id, image_id)
        log.debug("Creating remote upload file %s", path)
        handle = self.sftp.open(path + ".part", "wb")
        handle.set_pipelined(True)  # Do not wait for a reply after every block.
        return handle

    def finish_upload(self, project_id: str, image_id: str, size: int) -> None:
        path = self._image(project_id, image_id)
        stored = self.sftp.stat(path + ".part").st_size
        log.debug("Remote upload %s stored %s of %s bytes", path, stored, size)
        if stored != size:
            raise OSError(f"The server stored {stored} of {size} bytes. Is its disk full?")
        self.sftp.posix_rename(path + ".part", path)
        log.info("Remote upload complete: %s (%s bytes)", path, size)

    # --- Reading ---
    def inspect(self, project_id: str, image_id: str) -> dict:
        return self._tool("inspect", self._image(project_id, image_id))

    def metadata(self, project_id: str, image_id: str) -> dict | None:
        """None when the image is no longer on the server."""
        path = self._image(project_id, image_id)
        try:
            self.sftp.stat(path)
        except FileNotFoundError:
            return None
        return self._tool("metadata", path)

    def output_size(self, project_id: str, run_id: str, name: str) -> int | None:
        try:
            return self.sftp.stat(self._output(project_id, run_id, name)).st_size
        except FileNotFoundError:
            return None

    def open_output(self, project_id: str, run_id: str, name: str, size: int):
        path = self._output(project_id, run_id, name)
        log.debug("Opening remote output %s (%s bytes)", path, size)
        handle = self.sftp.open(path, "rb")
        handle.prefetch(size, max_concurrent_requests=64)
        return handle

    # --- Deletion: each returns True when nothing is left ---
    def remove_image(self, project_id: str, image_id: str) -> bool:
        path = self._image(project_id, image_id)
        return all([gpu.remove_file(self.sftp, path + suffix) for suffix in ("", ".part")])

    def remove_run(self, project_id: str, run_id: str) -> bool:
        return gpu.remove_folder(
            self.sftp, gpu.data_path("projects", project_id, "runs", run_id))

    def remove_project(self, project_id: str) -> bool:
        return gpu.remove_folder(self.sftp, gpu.data_path("projects", project_id))
