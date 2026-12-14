"""Host settings. Secrets come from .env only."""

import os
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

# --- API ---
APP_HOST = "127.0.0.1"
APP_PORT = 8000
LOG_LEVEL = os.getenv("LOG_LEVEL", "DEBUG").upper()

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


# --- Engines ---
SAM3_ENABLED = False
DEFAULT_ENGINE = "geonemo_lulc"

# --- GeoNeMo (LULC embeddings + KMeans) ---
def _env_bool(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in ("1", "true", "yes", "on")


GEONEMO_ENABLED = _env_bool("GEONEMO_ENABLED", True)
GEONEMO_BASE_URL = os.getenv("GEONEMO_BASE_URL", "http://127.0.0.1:8101").rstrip("/")
GEONEMO_PROJECT_ID = os.getenv("GEONEMO_PROJECT_ID", "vistaflow")
GEONEMO_COLLECTION = os.getenv("GEONEMO_COLLECTION", "vistaflow")
GEONEMO_PROFILE_ID = os.getenv("GEONEMO_PROFILE_ID", "")  # Empty: first enabled profile.
GEONEMO_SPACE_ID = os.getenv("GEONEMO_SPACE_ID", "")  # Empty: first enabled space.
GEONEMO_EMBEDDING_MODEL = os.getenv("GEONEMO_EMBEDDING_MODEL", "nemotron")
GEONEMO_BACKEND = os.getenv("GEONEMO_BACKEND", "geonemo")  # "geonemo" or "local".
GEONEMO_POLL_S = int(os.getenv("GEONEMO_POLL_S", "5"))
GEONEMO_TIMEOUT_S = int(os.getenv("GEONEMO_TIMEOUT_S", "3600"))
GEONEMO_HTTP_TIMEOUT_S = float(os.getenv("GEONEMO_HTTP_TIMEOUT_S", "30"))
# The uploaded file lives on the GPU host under REMOTE_DATA_DIR; GeoNeMo must see it
# under one of its media_roots. Map the host path prefix to the container path.
GEONEMO_SOURCE_PATH_PREFIX = REMOTE_DATA_DIR
GEONEMO_SOURCE_PATH_MOUNT = "/data/vistaflow"

# --- GeoNeMo MCP (chat tools and skills) ---
# The chat talks to GeoNeMo through its stdio MCP bridge, `geonemo-mcp`. The scope file
# decides which tools the model may call. GeoNeMo runs in WSL on this PC, so the bridge is
# started through wsl.exe; set GEONEMO_MCP_VIA_WSL=0 where GeoNeMo is installed natively.
GEONEMO_MCP_SCOPE_FILE = Path(os.getenv(
    "GEONEMO_MCP_SCOPE_FILE", str(BASE_DIR / "deploy" / "host-native" / "geonemo-scope.json")
))
GEONEMO_MCP_BIN = os.getenv(
    "GEONEMO_MCP_BIN", "~/.local/share/uv/geonemo-venv/bin/geonemo-mcp"
)
GEONEMO_MCP_VIA_WSL = _env_bool("GEONEMO_MCP_VIA_WSL", os.name == "nt")
GEONEMO_MCP_START_TIMEOUT_S = float(os.getenv("GEONEMO_MCP_START_TIMEOUT_S", "90"))
GEONEMO_MCP_CALL_TIMEOUT_S = float(os.getenv("GEONEMO_MCP_CALL_TIMEOUT_S", "120"))
GEONEMO_MCP_LOG_FILE = DATA_DIR / "mcp.log"

# --- OpenRouter chat (optional) ---
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "")
OPENROUTER_MODEL = os.getenv("OPENROUTER_MODEL", "")
OPENROUTER_BASE_URL = os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1").rstrip("/")
OPENROUTER_APP_NAME = os.getenv("OPENROUTER_APP_NAME", "VistaFlow")
OPENROUTER_APP_URL = os.getenv("OPENROUTER_APP_URL", "http://127.0.0.1:3000")
OPENROUTER_MAX_STEPS = int(os.getenv("OPENROUTER_MAX_STEPS", "50"))
OPENROUTER_TIMEOUT_S = float(os.getenv("OPENROUTER_TIMEOUT_S", "90"))
OPENROUTER_TEMPERATURE = float(os.getenv("OPENROUTER_TEMPERATURE", "0.1"))
CHAT_MAX_MESSAGES = int(os.getenv("CHAT_MAX_MESSAGES", "40"))
CHAT_MAX_MESSAGE_CHARS = int(os.getenv("CHAT_MAX_MESSAGE_CHARS", "12000"))

# --- Analysis workspaces (one folder per chat conversation) ---
WORKSPACES_DIR = DATA_DIR / "workspaces"
# The change-analysis script refuses sources above 256 MiB; staging uses the same bound.
STAGE_MAX_BYTES = 256 * 1024**2
# GeoNeMo's georeferenced-window limits (knowledge/api/media.py): per side, source area, output area.
STAGE_WINDOW_MAX_PX = 4096
STAGE_WINDOW_MAX_SOURCE_PIXELS = 16_000_000
STAGE_WINDOW_MAX_OUTPUT_PIXELS = 4_000_000
# Input bounds of GeoNeMo's analyze_change.py (MAX_SOURCE_PIXELS, MAX_SOURCE_SAMPLES).
CHANGE_MAX_SOURCE_PIXELS = 50_000_000
CHANGE_MAX_SOURCE_SAMPLES = 50_000_000  # width x height x bands

# --- GeoNeMo skill scripts (run with uv against each script's pinned lock file) ---
GEONEMO_SKILLS_DIR = BASE_DIR / "geonemo" / "skills" / "skills"
UV_BIN = os.getenv("UV_BIN", "uv")
SKILL_SCRIPT_TIMEOUT_S = float(os.getenv("SKILL_SCRIPT_TIMEOUT_S", "300"))

# --- Sandbox for model-written Python (Docker) ---
SANDBOX_IMAGE = os.getenv("SANDBOX_IMAGE", "vistaflow-sandbox:1")
SANDBOX_TIMEOUT_S = float(os.getenv("SANDBOX_TIMEOUT_S", "120"))
SANDBOX_CPUS = os.getenv("SANDBOX_CPUS", "2")
SANDBOX_MEMORY = os.getenv("SANDBOX_MEMORY", "2g")
SANDBOX_MAX_OUTPUT_FILES = 20
SANDBOX_MAX_OUTPUT_BYTES = 64 * 1024**2

# --- Vision (image reading); same OpenAI-compatible provider as the chat ---
VISION_MODEL = os.getenv("VISION_MODEL", "qwen/qwen3.8-27b")
VISION_MAX_SIDE_PX = 1568  # Longest side sent to the model; detail beyond this needs a window.


# --- Secrets ---
def ssh_password() -> str:
    value = os.getenv("SSH_PASSWORD", "")
    if not value:
        raise RuntimeError("SSH_PASSWORD is not set in .env")
    return value


def hf_token() -> str:
    return os.getenv("HF_TOKEN", "")


def geonemo_token() -> str:
    return os.getenv("GEONEMO_TOKEN", "")
