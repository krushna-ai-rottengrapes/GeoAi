"""Host settings. Secrets come from .env only."""

import os
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

# --- API ---
APP_HOST = "127.0.0.1"
APP_PORT = 8000

# --- UI ---
STATIC_DIR = BASE_DIR / "app" / "static"
UI_POLL_INTERVAL_MS = 1500

# --- Storage ---
DATA_DIR = BASE_DIR / "data"  # This PC keeps only the database and logs.
APP_LOG_FILE = DATA_DIR / "app.log"
MAX_UPLOAD_BYTES = 20 * 1024**3
UPLOAD_CHUNK_BYTES = 1024 * 1024
DOWNLOAD_CHUNK_BYTES = 1024 * 1024
ALLOWED_EXTENSIONS = (".tif", ".tiff")
MAX_NAME_LENGTH = 100

# --- GPU server (reached over SSH) ---
REMOTE_OS = "windows"  # "linux" or "windows"
SSH_HOST = "192.168.1.142"
SSH_PORT = 22
SSH_USER = "admin"
KNOWN_HOSTS_FILE = BASE_DIR / ".known_hosts"
SSH_CONNECT_TIMEOUT_S = 15
REMOTE_DIR = "vistaflow_worker"  # Relative to the SSH user's home folder.
REMOTE_PYTHON = (  # Relative to REMOTE_DIR.
    r".venv\Scripts\python.exe" if REMOTE_OS == "windows" else ".venv/bin/python"
)

# --- GPU server storage ---
# Images and results live here. The parent folder must exist. It holds another project,
# so keep this a dedicated subfolder.
REMOTE_DATA_DIR = "E:/Projects/ChangeFormer/vistaflow_data"
MIN_FREE_DISK_BYTES = 2 * 1024**3  # Must remain free on that drive after an upload.
REMOTE_COMMAND_TIMEOUT_S = 900  # Metadata of a large file can be slow.

# --- Worker lifecycle ---
WORKER_START_TIMEOUT_S = 1800  # Includes the first weight download.
WORKER_SILENCE_TIMEOUT_S = 900  # Longest gap between two worker messages.
WORKER_IDLE_SHUTDOWN_S = 600  # Frees GPU memory when idle.
WORKER_LOG_FILE = DATA_DIR / "worker.log"

# --- GPU server setup (deploy.py) ---
REMOTE_PYTHON_VERSION = "3.12"
TORCH_PACKAGES = "torch==2.10.0 torchvision"
TORCH_INDEX_URL = "https://download.pytorch.org/whl/cu128"
SAM3_GIT_URL = "https://github.com/facebookresearch/sam3.git"
# Not "sam3": a folder with that name would shadow the installed package.
SAM3_DIR = "vendor/sam3"
SAM3_COMMIT = "31cb7e624e4fe95301b1be1d4e809111593d2e45"
SAM3_EXTRA_PACKAGES = "einops pycocotools psutil"  # Needed by sam3 but not declared.


# --- Secrets ---
def ssh_password() -> str:
    value = os.getenv("SSH_PASSWORD", "")
    if not value:
        raise RuntimeError("SSH_PASSWORD is not set in .env")
    return value


def hf_token() -> str:
    return os.getenv("HF_TOKEN", "")
