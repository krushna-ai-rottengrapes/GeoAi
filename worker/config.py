"""Model, tiling and class settings. Used by the GPU worker, and read by the host API."""

from dataclasses import dataclass
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent

# --- Model ---
MODEL_DIR = ROOT_DIR / "models"
MODEL_REPO_ID = "facebook/sam3"
MODEL_CHECKPOINT_FILE = "sam3.pt"
MODEL_REVISION = "3c879f39826c281e95690f02c7821c4de09afae7"
DEVICE = "cuda"

# --- Tiling ---
TILE_SIZE = 1008  # SAM 3 resizes every input to a 1008 x 1008 square.
TILE_OVERLAP = 128  # Model pixels. Only the centre of each tile is kept.
MAX_UPSCALE = 2.0  # Coarse imagery is enlarged at most this much.
MAX_TILES = 20_000

# --- Input normalisation (non 8-bit imagery) ---
STRETCH_PERCENTILES = (2.0, 98.0)
STRETCH_SAMPLE_SIZE = 2048

# --- Metadata ---
METADATA_STATS_SAMPLE_SIZE = 1024  # Longest side read for band statistics.

# --- Confidence ---
MIN_CONFIDENCE = 0.05
MAX_CONFIDENCE = 0.95

# --- Outputs ---
MASK_NODATA = 255
MASK_BLOCK_SIZE = 512
OVERLAY_MAX_SIZE = 4096
OVERLAY_ALPHA = 0.45


# --- Classes and prompts ---
@dataclass(frozen=True)
class ClassConfig:
    label: str
    prompts: tuple[str, ...]  # One short noun phrase each; their masks are merged.
    confidence: float  # Default when a request does not send one.
    target_gsd: float  # Metres per pixel shown to the model.
    color: tuple[int, int, int]  # Overlay RGB.


# Prompts, thresholds and resolutions are untuned starting values.
CLASS_CONFIG: dict[str, ClassConfig] = {
    "building": ClassConfig("Building", ("building roof", "house roof", "warehouse roof", "rooftop"), 0.5, 0.2, (255, 87, 34)),
    "forest": ClassConfig("Forest / Trees", ("tree canopy", "dense forest", "trees"), 0.5, 0.3, (46, 160, 67)),
    "roads": ClassConfig("Roads", ("paved road", "asphalt road", "dirt road", "street"), 0.5, 0.3, (255, 214, 0)),
    "water": ClassConfig("Water Bodies", ("river", "lake", "pond", "canal", "reservoir"), 0.5, 0.5, (30, 136, 229)),
}
