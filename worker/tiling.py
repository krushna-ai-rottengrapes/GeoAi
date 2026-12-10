"""Tile a raster at a model's resolution, run the model per tile, map results back.

Neighbouring tiles overlap; only the centre of each prediction is kept, so every
source pixel comes from exactly one tile.
"""

import math
from typing import Callable

import numpy as np
from rasterio.enums import Resampling
from rasterio.windows import Window

from worker import config, raster
from worker.errors import step

# (S, S, 3) uint8 -> (S, S) or (C, S, S) array
Predict = Callable[[np.ndarray], np.ndarray]
# Called with the source window and the matching crop of the prediction, or None when
# the tile was entirely nodata and the model did not run.
Write = Callable[[Window, np.ndarray | None], None]
Progress = Callable[[int, int], None]


def default_overlap(tile_size: int) -> int:
    return min(config.TILE_OVERLAP, tile_size // 4)


def scale_for(src, target_gsd: float) -> tuple[float, float]:
    """Source pixels per model pixel; the floor limits upscaling."""
    return tuple(max(target_gsd / g, 1 / config.MAX_UPSCALE) for g in raster.source_gsd(src))


def run(
    src,
    tile_size: int,
    target_gsd: float,
    predict: Predict,
    write: Write,
    progress: Progress = lambda done, total: None,
    overlap: int | None = None,
    model_name: str = "the model",
) -> tuple[int, tuple[float, float]]:
    size = tile_size
    margin = (default_overlap(size) if overlap is None else overlap) // 2
    sx, sy = scale_for(src, target_gsd)
    win_w, win_h = round(size * sx), round(size * sy)
    mx, my = round(margin * sx), round(margin * sy)
    core_w, core_h = win_w - 2 * mx, win_h - 2 * my

    total = math.ceil(src.width / core_w) * math.ceil(src.height / core_h)
    if total > config.MAX_TILES:
        raise raster.RasterError(f"Image needs {total} tiles; the limit is {config.MAX_TILES}")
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
            target = Window(left, top, w, h)
            if rgb is None:
                write(target, None)
            else:
                with step(f"Running {model_name} on {tile}"):
                    out = np.asarray(predict(raster.to_uint8(rgb, limits)))
                # Keep only the tile centre, mapped back to source pixels.
                cols = ((np.arange(mx, mx + w) + 0.5) * size / win_w).astype(int)
                rows = ((np.arange(my, my + h) + 0.5) * size / win_h).astype(int)
                write(target, out.take(rows, axis=-2).take(cols, axis=-1))
            done += 1
            progress(done, total)
    return total, (sx, sy)
