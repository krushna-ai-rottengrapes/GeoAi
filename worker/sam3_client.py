"""SAM 3 text-prompt segmentation. Runs on the GPU server only."""

import importlib.util
import logging
import sys
import types

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from PIL import Image

from worker import config

log = logging.getLogger(__name__)


def _stub_triton_module() -> None:
    """sam3 imports a Triton kernel at load time, and Triton has no Windows build.

    Only the video tracker calls it, so a placeholder is enough for image prompts.
    """
    if importlib.util.find_spec("triton") is not None:
        return

    def edt_triton(*args, **kwargs):
        raise NotImplementedError("sam3 video tracking needs Triton, which is not installed")

    stub = types.ModuleType("sam3.model.edt")
    stub.edt_triton = edt_triton
    sys.modules[stub.__name__] = stub


_stub_triton_module()

from sam3.model.sam3_image_processor import Sam3Processor  # noqa: E402
from sam3.model_builder import build_sam3_image_model  # noqa: E402


def _checkpoint() -> str:
    local = config.MODEL_DIR / config.MODEL_CHECKPOINT_FILE
    if not local.exists():
        log.info("Downloading SAM3 checkpoint %s from %s",
                 config.MODEL_CHECKPOINT_FILE, config.MODEL_REPO_ID)
        try:
            # Reads HF_TOKEN from the environment. The repo is gated.
            hf_hub_download(
                repo_id=config.MODEL_REPO_ID,
                filename=config.MODEL_CHECKPOINT_FILE,
                revision=config.MODEL_REVISION,
                local_dir=config.MODEL_DIR,
            )
        except Exception:
            log.exception("SAM3 checkpoint download failed")
            raise
    log.info("SAM 3 weights: %s", local)
    return str(local)


class Sam3Segmenter:
    """Load once; loading the model is slow."""

    def __init__(self):
        log.info("Loading SAM3 model on %s", config.DEVICE)
        try:
            model = build_sam3_image_model(
                checkpoint_path=_checkpoint(), load_from_HF=False, device=config.DEVICE
            )
            self.processor = Sam3Processor(model, device=config.DEVICE)
        except Exception:
            log.exception("SAM3 model initialization failed")
            raise
        log.info("SAM3 model ready")

    def segment(self, tile: np.ndarray, class_key: str, confidence: float) -> np.ndarray:
        """tile: (H, W, 3) uint8 RGB. Returns an (H, W) bool mask."""
        cls = config.CLASS_CONFIG[class_key]
        self.processor.set_confidence_threshold(confidence)
        mask = np.zeros(tile.shape[:2], dtype=bool)
        try:
            with torch.autocast(config.DEVICE, dtype=torch.bfloat16):
                # Must be a PIL image: the processor misreads the size of HWC arrays.
                state = self.processor.set_image(Image.fromarray(tile))
                for prompt in cls.prompts:
                    log.debug("SAM3 prompt %r on %sx%s tile", prompt, *tile.shape[:2])
                    output = self.processor.set_text_prompt(prompt=prompt, state=state)
                    # masks: (N, 1, H, W) bool; the next prompt overwrites them.
                    mask |= output["masks"][:, 0].any(dim=0).cpu().numpy()
        except Exception:
            log.exception("SAM3 segmentation failed for class %s", class_key)
            raise
        return mask
