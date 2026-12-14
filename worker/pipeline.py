"""Full-raster inference: resample, tile, predict, stitch, write outputs.

The model is passed in as `predict`, so this module does not depend on SAM 3.
"""

import json
import logging
import math
import time
from pathlib import Path
from typing import Callable

import numpy as np
import rasterio
import rasterio.shutil
from PIL import Image
from rasterio.enums import Resampling
from rasterio.windows import Window

from worker import config, raster
from worker.errors import step

Predict = Callable[[np.ndarray], np.ndarray]  # (S, S, 3) uint8 -> (S, S) bool
Progress = Callable[[int, int], None]
log = logging.getLogger(__name__)


def run(
    input_path: Path,
    out_dir: Path,
    class_key: str,
    confidence: float,
    predict: Predict,
    progress: Progress = lambda done, total: None,
) -> dict:
    cls = config.CLASS_CONFIG[class_key]
    started = time.monotonic()
    out_dir.mkdir(parents=True, exist_ok=True)
    temp_path, mask_path = out_dir / "mask_temp.tif", out_dir / "mask.tif"
    overlay_path = out_dir / "overlay.png"
    log.info("SAM3 pipeline start: input=%s class=%s confidence=%s out=%s",
             input_path, class_key, confidence, out_dir)

    with step("Opening the GeoTIFF"):
        source = rasterio.open(input_path)
    with source as src:
        with step("Checking the GeoTIFF"):
            info = raster.validate(src)
        log.info("Raster: %sx%s px, %s bands, %s, CRS=%s, GSD=%.3fx%.3f m",
                 info["width"], info["height"], info["bands"], info["dtype"],
                 info["crs"], info["gsd_x"], info["gsd_y"])
        profile = {
            "driver": "GTiff", "width": src.width, "height": src.height, "count": 1,
            "dtype": "uint8", "crs": src.crs, "transform": src.transform,
            "nodata": config.MASK_NODATA, "tiled": True, "BIGTIFF": "IF_SAFER",
            "blockxsize": config.MASK_BLOCK_SIZE, "blockysize": config.MASK_BLOCK_SIZE,
        }
        try:
            with step("Writing the temporary mask"):
                with rasterio.open(temp_path, "w", **profile) as dst:
                    tiles, scale = _infer(src, dst, cls.target_gsd, predict, progress)
            log.info("Inference done: %s tiles, model scale=%.3fx%.3f", tiles, *scale)
            with step("Marking nodata in the mask"):
                with rasterio.open(temp_path, "r+") as dst:
                    positive = _apply_nodata(src, dst)
            log.info("Positive pixels: %s", positive)
            with step("Compressing the mask"):
                rasterio.shutil.copy(
                    temp_path, mask_path, driver="GTiff", compress="deflate", tiled=True,
                    blockxsize=config.MASK_BLOCK_SIZE, blockysize=config.MASK_BLOCK_SIZE,
                    BIGTIFF="IF_SAFER",
                )
        finally:
            temp_path.unlink(missing_ok=True)
        with step("Creating the overlay image"):
            _write_overlay(src, mask_path, overlay_path, cls.color)
            log.info("Overlay written: %s", overlay_path)

    result = {
        "class": class_key,
        "prompts": list(cls.prompts),
        "confidence": confidence,
        "source_gsd": [info["gsd_x"], info["gsd_y"]],
        "model_gsd": [info["gsd_x"] * scale[0], info["gsd_y"] * scale[1]],
        "tiles": tiles,
        "positive_pixels": positive,
        "positive_area_m2": positive * info["gsd_x"] * info["gsd_y"],
        "seconds": round(time.monotonic() - started, 2),
    }
    (out_dir / "result.json").write_text(json.dumps(result, indent=2))
    log.info("SAM3 pipeline finished in %.1fs: %s", time.monotonic() - started,
             {key: result[key] for key in ("tiles", "positive_pixels", "seconds")})
    return result


def _infer(src, dst, target_gsd: float, predict: Predict, progress: Progress):
    size, margin = config.TILE_SIZE, config.TILE_OVERLAP // 2
    # scale = source pixels per model pixel; the floor limits upscaling
    sx, sy = (max(target_gsd / g, 1 / config.MAX_UPSCALE) for g in raster.source_gsd(src))
    win_w, win_h = round(size * sx), round(size * sy)
    mx, my = round(margin * sx), round(margin * sy)
    core_w, core_h = win_w - 2 * mx, win_h - 2 * my

    total = math.ceil(src.width / core_w) * math.ceil(src.height / core_h)
    if total > config.MAX_TILES:
        raise raster.RasterError(f"Image needs {total} tiles; the limit is {config.MAX_TILES}")
    log.info("Tiling: %s tiles, core=%sx%s, window=%sx%s, scale=(%.3f, %.3f)",
             total, core_w, core_h, win_w, win_h, sx, sy)
    with step("Computing the contrast stretch"):
        limits = raster.stretch_limits(src)
    resampling = Resampling.average if max(sx, sy) > 1 else Resampling.bilinear

    done = 0
    for top in range(0, src.height, core_h):
        for left in range(0, src.width, core_w):
            w, h = min(core_w, src.width - left), min(core_h, src.height - top)
            window = Window(left - mx, top - my, win_w, win_h)
            tile = f"tile {done + 1} of {total} (column {left}, row {top})"
            with step(f"Reading {tile}"):
                valid = src.read_masks(
                    1, window=window, out_shape=(size, size), boundless=True,
                    resampling=Resampling.nearest,
                )
                rgb = None
                if valid.any():  # skip tiles that are entirely nodata
                    rgb = src.read(
                        [1, 2, 3], window=window, out_shape=(3, size, size),
                        resampling=resampling, boundless=True, fill_value=0,
                    )
            if rgb is None:
                log.debug("Skipping nodata %s", tile)
                mask = np.zeros((size, size), dtype=bool)
            else:
                with step(f"Running SAM 3 on {tile}"):
                    mask = predict(raster.to_uint8(rgb, limits))
                log.debug("%s: %s positive model pixels", tile, int(mask.sum()))

            # Keep only the tile centre, mapped back to source pixels.
            cols = ((np.arange(mx, mx + w) + 0.5) * size / win_w).astype(int)
            rows = ((np.arange(my, my + h) + 0.5) * size / win_h).astype(int)
            dst.write(
                mask[np.ix_(rows, cols)].astype(np.uint8), 1, window=Window(left, top, w, h)
            )
            done += 1
            progress(done, total)
    return total, (sx, sy)


def _apply_nodata(src, dst) -> int:
    """Mark source nodata in the mask and count positive pixels, block by block."""
    positive = 0
    for _, window in dst.block_windows(1):
        block = dst.read(1, window=window)
        block[src.read_masks(1, window=window) == 0] = config.MASK_NODATA
        dst.write(block, 1, window=window)
        positive += int(np.count_nonzero(block == 1))
    return positive


def _write_overlay(src, mask_path: Path, overlay_path: Path, color) -> None:
    scale = min(1.0, config.OVERLAY_MAX_SIZE / max(src.width, src.height))
    height, width = max(1, round(src.height * scale)), max(1, round(src.width * scale))
    rgb = src.read([1, 2, 3], out_shape=(3, height, width), resampling=Resampling.bilinear)
    image = raster.to_uint8(rgb, raster.stretch_limits(src)).astype(np.float32)
    with rasterio.open(mask_path) as mask_src:
        mask = mask_src.read(1, out_shape=(height, width), resampling=Resampling.nearest)
    hit = mask == 1
    image[hit] = image[hit] * (1 - config.OVERLAY_ALPHA) + np.array(color) * config.OVERLAY_ALPHA
    Image.fromarray(image.astype(np.uint8)).save(overlay_path)
