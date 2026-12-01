"""GeoTIFF inspection and normalisation."""

import math

import numpy as np
from rasterio.enums import Resampling

from worker import config


class RasterError(ValueError):
    """The GeoTIFF cannot be processed."""


def source_gsd(src) -> tuple[float, float]:
    """Ground size of one pixel in metres (x, y)."""
    if src.crs is None:
        raise RasterError("GeoTIFF has no coordinate reference system (CRS)")
    t = src.transform
    x, y = math.hypot(t.a, t.d), math.hypot(t.b, t.e)
    if src.crs.is_geographic:  # degrees to metres, approximated at the image centre
        lat = math.radians((src.bounds.top + src.bounds.bottom) / 2)
        return x * 111_320 * math.cos(lat), y * 110_574
    factor = src.crs.linear_units_factor[1]  # handles feet
    return x * factor, y * factor


def validate(src) -> dict:
    """Reject unusable rasters and describe usable ones."""
    if src.driver != "GTiff":
        raise RasterError("File is not a GeoTIFF")
    if src.count < 3:
        raise RasterError(f"Need at least 3 bands (RGB), found {src.count}")
    gsd = source_gsd(src)
    if not all(math.isfinite(g) and g > 0 for g in gsd):
        raise RasterError("GeoTIFF has an invalid pixel size")
    return {
        "width": src.width,
        "height": src.height,
        "bands": src.count,
        "dtype": src.dtypes[0],
        "crs": src.crs.to_string(),
        "gsd_x": gsd[0],
        "gsd_y": gsd[1],
    }


def stretch_limits(src) -> np.ndarray | None:
    """Per-band (low, high) for non 8-bit data, computed once so tiles match."""
    if src.dtypes[0] == "uint8":
        return None
    scale = min(1.0, config.STRETCH_SAMPLE_SIZE / max(src.width, src.height))
    shape = (3, max(1, round(src.height * scale)), max(1, round(src.width * scale)))
    sample = src.read([1, 2, 3], out_shape=shape, resampling=Resampling.nearest, masked=True)
    limits = []
    for band in sample:
        values = band.compressed()
        values = values[np.isfinite(values)]
        if values.size == 0:
            limits.append((0.0, 1.0))
            continue
        low, high = np.percentile(values, config.STRETCH_PERCENTILES)
        limits.append((float(low), float(max(high, low + 1e-6))))
    return np.array(limits, dtype=np.float32)


def to_uint8(rgb: np.ndarray, limits: np.ndarray | None) -> np.ndarray:
    """(3, H, W) source values to (H, W, 3) uint8."""
    if limits is not None:
        low, high = limits[:, 0, None, None], limits[:, 1, None, None]
        rgb = np.clip((np.nan_to_num(rgb.astype(np.float32)) - low) / (high - low) * 255, 0, 255)
    return np.ascontiguousarray(rgb.astype(np.uint8).transpose(1, 2, 0))
