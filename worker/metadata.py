"""Detailed GeoTIFF metadata for display."""

import math
from pathlib import Path

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.warp import transform_bounds

from worker import config, raster


def _number(value):
    """JSON has no NaN or infinity."""
    if value is None:
        return None
    value = float(value)
    return value if math.isfinite(value) else str(value)


def _band_stats(src, index: int) -> dict:
    """Approximate statistics from a downsampled read, ignoring nodata."""
    scale = min(1.0, config.METADATA_STATS_SAMPLE_SIZE / max(src.width, src.height))
    shape = (max(1, round(src.height * scale)), max(1, round(src.width * scale)))
    values = src.read(index, out_shape=shape, resampling=Resampling.nearest, masked=True)
    values = values.compressed()
    values = values[np.isfinite(values)]
    if values.size == 0:
        return {"min": None, "max": None, "mean": None}
    return {"min": _number(values.min()), "max": _number(values.max()),
            "mean": _number(values.mean())}


def read(path: Path) -> dict:
    with rasterio.open(path, driver="GTiff") as src:
        gsd_x, gsd_y = raster.source_gsd(src)
        west, south, east, north = transform_bounds(src.crs, "EPSG:4326", *src.bounds)
        compression = src.compression
        return {
            "file": {
                "driver": src.driver,
                "size_bytes": path.stat().st_size,
                "compression": compression.value if compression else None,
                "interleave": src.profile.get("interleave"),
                "tiled": bool(src.profile.get("tiled", False)),
                "block_size": list(src.block_shapes[0]),
                "overviews": src.overviews(1),
            },
            "raster": {
                "width": src.width,
                "height": src.height,
                "band_count": src.count,
                "nodata": _number(src.nodata),
            },
            "georeference": {
                "crs": src.crs.to_string(),
                "crs_type": "Geographic" if src.crs.is_geographic else "Projected",
                "units": "degree" if src.crs.is_geographic else src.crs.linear_units,
                "pixel_size": [abs(src.transform.a), abs(src.transform.e)],
                "ground_resolution_m": [gsd_x, gsd_y],
                "area_km2": src.width * gsd_x * src.height * gsd_y / 1e6,
                "bounds": list(src.bounds),
                "bounds_wgs84": [west, south, east, north],
                "center_wgs84": [(west + east) / 2, (south + north) / 2],
                "transform": list(src.transform)[:6],
                "wkt": src.crs.to_wkt(),
            },
            "bands": [
                {"index": i, "dtype": src.dtypes[i - 1], "color": src.colorinterp[i - 1].name,
                 "description": src.descriptions[i - 1], **_band_stats(src, i)}
                for i in src.indexes
            ],
            "tags": src.tags(),
        }
