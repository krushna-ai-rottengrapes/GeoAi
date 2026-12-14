"""Polygonize a class mask into a WGS84 GeoJSON FeatureCollection.

Accepts either an in-memory mask or a mask path. With a path the raster is read
block by block so large masks never have to fit in memory.
"""

import json
import logging
import math
from pathlib import Path

import numpy as np
import rasterio
import rasterio.features
from rasterio.warp import transform_geom

from worker import config

WGS84 = "EPSG:4326"
log = logging.getLogger(__name__)


def _ring_area(ring) -> float:
    total = 0.0
    for (x1, y1), (x2, y2) in zip(ring, ring[1:]):
        total += x1 * y2 - x2 * y1
    return abs(total) / 2.0


def _geometry_area(coords) -> float:
    """Area of a Polygon/MultiPolygon in source-CRS units (holes subtracted)."""
    if not coords:
        return 0.0
    if isinstance(coords[0][0][0], (list, tuple)):  # MultiPolygon
        return sum(_geometry_area(polygon) for polygon in coords)
    return _ring_area(coords[0]) - sum(_ring_area(hole) for hole in coords[1:])


def _area_scale(transform, crs, center_y: float) -> float:
    det = abs(transform.a * transform.e - transform.b * transform.d)
    if det == 0:
        return 1.0
    if crs is not None and crs.is_geographic:
        gsd_x = math.hypot(transform.a, transform.d) * 111_320 * math.cos(math.radians(center_y))
        gsd_y = math.hypot(transform.b, transform.e) * 110_574
        return (gsd_x * gsd_y) / det
    factor = crs.linear_units_factor[1] if crs is not None else 1.0
    return factor * factor


def _features(block, transform, crs, class_order, nodata):
    scale = _area_scale(transform, crs, transform.f + transform.e * (block.shape[0] / 2))
    source_crs = crs.to_string() if crs is not None else None
    classes = config.LULC_CLASSES
    out = []
    for geometry, value in rasterio.features.shapes(
        block.astype("int32"), mask=block != nodata, transform=transform
    ):
        value = int(value)
        if value < 1 or value > len(class_order):
            continue
        key = class_order[value - 1]
        area = _geometry_area(geometry["coordinates"]) * scale
        props = {
            "class_id": value,
            "class_key": key,
            "class_label": classes[key].label,
            "area_m2": round(area, 2),
            "area_ha": round(area / 10_000, 4),
        }
        if source_crs and source_crs != WGS84:
            geometry = transform_geom(source_crs, WGS84, geometry)
        out.append({"type": "Feature", "geometry": geometry, "properties": props})
    return out


def write_geojson(
    mask,
    out_path: Path,
    transform=None,
    crs=None,
    class_order=config.LULC_CLASS_ORDER,
    nodata: int = config.MASK_NODATA,
) -> dict:
    """Write polygons for every class present. Returns per-class pixel counts."""
    histogram = np.zeros(len(class_order) + 1, dtype=np.int64)
    features = []

    if isinstance(mask, (str, Path)):
        log.info("Polygonizing mask %s", mask)
        with rasterio.open(mask) as src:
            transform, crs = src.transform, src.crs
            for _, window in src.block_windows(1):
                block = src.read(1, window=window)
                histogram += np.bincount(block[block != nodata], minlength=len(histogram))
                features.extend(_features(
                    block, src.window_transform(window), crs, class_order, nodata
                ))
                log.debug("Polygonized block %s: %d feature(s) so far",
                          window, len(features))
    else:
        array = np.asarray(mask)
        if transform is None or crs is None:
            raise ValueError("transform and crs are required for an in-memory mask")
        histogram += np.bincount(array[array != nodata], minlength=len(histogram))
        features.extend(_features(array, transform, crs, class_order, nodata))

    counts = {
        key: int(histogram[index + 1]) if index + 1 < len(histogram) else 0
        for index, key in enumerate(class_order)
    }
    try:
        out_path.write_text(json.dumps({"type": "FeatureCollection", "features": features}))
    except OSError:
        log.exception("Could not write GeoJSON to %s", out_path)
        raise
    log.info("Wrote %d feature(s) to %s", len(features), out_path)
    return counts
