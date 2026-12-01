"""SAM 3 text-prompt segmentation. Runs on the GPU server only."""

import importlib.util
import sys
import types

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from PIL import Image

from worker import config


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
        # Reads HF_TOKEN from the environment. The repo is gated.
        hf_hub_download(
            repo_id=config.MODEL_REPO_ID,
            filename=config.MODEL_CHECKPOINT_FILE,
            revision=config.MODEL_REVISION,
            local_dir=config.MODEL_DIR,
        )
    print(f"SAM 3 weights: {local}")
    return str(local)


class Sam3Segmenter:
    """Load once; loading the model is slow."""

    def __init__(self):
        model = build_sam3_image_model(
            checkpoint_path=_checkpoint(), load_from_HF=False, device=config.DEVICE
        )
        self.processor = Sam3Processor(model, device=config.DEVICE)

    def segment(self, tile: np.ndarray, class_key: str, confidence: float) -> np.ndarray:
        """tile: (H, W, 3) uint8 RGB. Returns an (H, W) bool mask."""
        cls = config.CLASS_CONFIG[class_key]
        self.processor.set_confidence_threshold(confidence)
        mask = np.zeros(tile.shape[:2], dtype=bool)
        with torch.autocast(config.DEVICE, dtype=torch.bfloat16):
            # Must be a PIL image: the processor misreads the size of HWC arrays.
            state = self.processor.set_image(Image.fromarray(tile))
            for prompt in cls.prompts:
                output = self.processor.set_text_prompt(prompt=prompt, state=state)
                # masks: (N, 1, H, W) bool; the next prompt overwrites them.
                mask |= output["masks"][:, 0].any(dim=0).cpu().numpy()
        return mask
