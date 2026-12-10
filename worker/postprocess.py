"""Masks to vectors: building polygons and road centrelines, written as GeoJSON (WGS84)."""

import json
import math
from pathlib import Path

import numpy as np
import rasterio
from affine import Affine
from rasterio.features import shapes
from rasterio.warp import transform_geom
from scipy import ndimage
from shapely.geometry import LineString, mapping, shape
from skimage.morphology import disk, skeletonize

from worker import config, raster

_NEIGHBOURS = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


# --- Masks ---
def _block_mean(values: np.ndarray, fy: int, fx: int) -> np.ndarray:
    """Average fy x fx blocks of a percent raster; nodata blocks stay nodata (edges are cropped)."""
    rows, cols = values.shape[0] // fy, values.shape[1] // fx
    out = np.full((rows, cols), config.PROB_NODATA, np.uint8)
    step_rows = max(1, (1 << 24) // max(1, cols * fx * fy))  # bounded memory per chunk
    for r0 in range(0, rows, step_rows):
        r1 = min(rows, r0 + step_rows)
        block = values[r0 * fy:r1 * fy, :cols * fx].reshape(r1 - r0, fy, cols, fx)
        valid = block != config.PROB_NODATA
        count = valid.sum((1, 3))
        total = np.where(valid, block, 0).sum((1, 3), dtype=np.uint32)
        mean = np.rint(total / np.maximum(count, 1)).astype(np.uint8)
        out[r0:r1] = np.where(count > 0, mean, config.PROB_NODATA)
    return out


def read_probability(path: Path) -> tuple[np.ndarray, np.ndarray, dict]:
    """A worker.predict raster -> (percent, valid, georeference).

    Imagery finer than POSTPROCESS_GSD_M is averaged down to about that size, and the
    returned georeference matches the smaller grid.
    """
    with rasterio.open(path) as src:
        values = src.read(1)
        transform, gsd = src.transform, raster.source_gsd(src)
        crs = src.crs
    fx, fy = (max(1, int(config.POSTPROCESS_GSD_M / g)) for g in gsd)
    if fx > 1 or fy > 1:
        values = _block_mean(values, fy, fx)
        transform = transform * Affine.scale(fx, fy)
        gsd = (gsd[0] * fx, gsd[1] * fy)
    return values, values != config.PROB_NODATA, {"transform": transform, "crs": crs, "gsd": gsd}


def remove_small(mask: np.ndarray, min_pixels: float) -> np.ndarray:
    labels, count = ndimage.label(mask)
    if count == 0:
        return mask
    sizes = np.bincount(labels.ravel())
    keep = sizes >= min_pixels
    keep[0] = False
    return keep[labels]


def clean(class_key: str, mask: np.ndarray, gsd: tuple[float, float],
          split: bool = False) -> np.ndarray:
    """Thresholded mask -> the mask that the vectors and the metrics use.

    split: separate touching buildings (split_touching), for models that draw a row of
    houses as one block.
    """
    pixel_m2 = gsd[0] * gsd[1]
    if class_key == "roads":
        radius = round(config.ROAD_CLOSE_M / min(gsd))
        if radius >= 1:
            mask = ndimage.binary_closing(mask, structure=disk(radius))
        return remove_small(mask, config.ROAD_MIN_AREA_M2 / pixel_m2)
    if split:
        mask = split_touching(mask, gsd)
    return remove_small(mask, config.BUILDING_MIN_AREA_M2 / pixel_m2)


def split_touching(mask: np.ndarray, gsd: tuple[float, float]) -> np.ndarray:
    """Cut a block of touching buildings into one piece per building.

    Watershed on the distance to the block's edge: each building's centre is a peak, and
    the block is cut along a 1-pixel line where two buildings meet. Only peaks at least
    SPLIT_MIN_DEPTH_M higher than the neck between them start a building, so a single
    L-shaped or long building is not cut in pieces. Every other part of the code then
    sees separate buildings, because they no longer touch.
    """
    from skimage.morphology import h_maxima
    from skimage.segmentation import watershed

    if not mask.any():
        return mask
    pixel = min(gsd)
    distance = ndimage.distance_transform_edt(mask) * pixel  # metres to the nearest edge
    depth = max(config.SPLIT_MIN_DEPTH_M, pixel)
    peaks = h_maxima(distance, depth).astype(bool) & mask  # h_maxima returns 0/1 uint8
    markers, _ = ndimage.label(peaks)
    labels = watershed(-distance, markers, mask=mask, watershed_line=True)
    # A block with no peak (h_maxima finds none in very thin shapes) is kept unchanged.
    blocks, _ = ndimage.label(mask)
    orphan = mask & ~np.isin(blocks, np.unique(blocks[peaks]))
    return (labels > 0) | orphan


# --- Buildings ---
def building_features(mask: np.ndarray, geo: dict) -> list[dict]:
    transform, crs = geo["transform"], geo["crs"]
    pixel_crs_area = abs(transform.a * transform.e - transform.b * transform.d)
    pixel_m2 = geo["gsd"][0] * geo["gsd"][1]
    tolerance = config.BUILDING_SIMPLIFY_PX * math.hypot(transform.a, transform.d)
    features = []
    for geometry, value in shapes(mask.astype(np.uint8), mask=mask, transform=transform):
        polygon = shape(geometry).simplify(tolerance, preserve_topology=True)
        if polygon.is_empty:
            continue
        area_m2 = polygon.area / pixel_crs_area * pixel_m2
        if area_m2 < config.BUILDING_MIN_AREA_M2:
            continue
        features.append({
            "type": "Feature",
            "geometry": transform_geom(crs, "EPSG:4326", mapping(polygon)),
            "properties": {"class": "building", "area_m2": round(area_m2, 1)},
        })
    return features


# --- Roads ---
def trace_skeleton(skeleton: np.ndarray) -> tuple[list[list[tuple[int, int]]], dict]:
    """Split a one-pixel-wide skeleton into paths between junctions and ends.

    Returns the paths and, for each path end, the id of its junction or end. Touching
    junction pixels form one junction.
    """
    rows, cols = np.nonzero(skeleton)
    pixels = set(zip(rows.tolist(), cols.tolist()))

    def neighbours(p):
        return [(p[0] + dy, p[1] + dx) for dy, dx in _NEIGHBOURS if (p[0] + dy, p[1] + dx) in pixels]

    nodes = {p for p in pixels if len(neighbours(p)) != 2}
    used: set[frozenset] = set()
    for p in nodes:  # steps inside a junction are not paths
        for q in neighbours(p):
            if q in nodes:
                used.add(frozenset((p, q)))
    junction = {}
    for p in nodes:
        if p not in junction:
            junction[p], stack = len(junction), [p]
            while stack:
                for q in neighbours(stack.pop()):
                    if q in nodes and q not in junction:
                        junction[q] = junction[p]
                        stack.append(q)
    paths = []

    def walk(start, first):
        path, prev, cur = [start, first], start, first
        used.add(frozenset((start, first)))
        while cur not in nodes:
            nxt = [q for q in neighbours(cur) if q != prev and frozenset((cur, q)) not in used]
            if not nxt:
                break
            used.add(frozenset((cur, nxt[0])))
            prev, cur = cur, nxt[0]
            path.append(cur)
            if cur == start:  # closed loop
                break
        return path

    for node in nodes:
        for nb in neighbours(node):
            if frozenset((node, nb)) not in used:
                paths.append(walk(node, nb))
    for p in pixels:  # loops with no junction or end
        if p not in nodes:
            for nb in neighbours(p):
                if frozenset((p, nb)) not in used:
                    nodes.add(p)
                    junction[p] = ("loop", p)
                    paths.append(walk(p, nb))
    return paths, junction


def _length_m(path, gsd) -> float:
    steps = np.diff(np.asarray(path, dtype=float), axis=0)
    return float(np.hypot(steps[:, 0] * gsd[1], steps[:, 1] * gsd[0]).sum()) if len(path) > 1 else 0.0


def road_features(mask: np.ndarray, geo: dict, describe=None) -> list[dict]:
    """describe(path) -> extra properties for a line, from its (row, col) pixels."""
    gsd, transform, crs = geo["gsd"], geo["transform"], geo["crs"]
    paths, junction = trace_skeleton(skeletonize(mask))

    def end_id(p):  # walks that stop early end on a pixel that is not a junction
        return junction.get(p, p)

    ends = {}
    for path in paths:
        for p in (path[0], path[-1]):
            ends[end_id(p)] = ends.get(end_id(p), 0) + 1
    kept = []
    for path in paths:
        length = _length_m(path, gsd)
        dead_ends = sum(ends[end_id(p)] == 1 for p in (path[0], path[-1]))
        if dead_ends == 2 and length < config.ROAD_MIN_LENGTH_M:
            continue  # isolated short piece
        if dead_ends == 1 and length < config.ROAD_MIN_SPUR_M:
            continue  # short spur off a junction
        if len(path) > 1:
            kept.append((path, length))

    tolerance = config.ROAD_SIMPLIFY_PX * math.hypot(transform.a, transform.d)
    features = []
    for path, length in kept:
        rows, cols = np.asarray(path, dtype=float).T + 0.5  # pixel centres
        t = transform
        xs, ys = t.a * cols + t.b * rows + t.c, t.d * cols + t.e * rows + t.f
        line = LineString(list(zip(xs, ys))).simplify(tolerance)
        features.append({
            "type": "Feature",
            "geometry": transform_geom(crs, "EPSG:4326", mapping(line)),
            "properties": {"class": "roads", "length_m": round(length, 1),
                           **(describe(path) if describe else {})},
        })
    return features


# --- Output ---
def vectorize(class_key: str, mask: np.ndarray, geo: dict) -> list[dict]:
    if class_key == "building":
        return building_features(mask, geo)
    if class_key == "roads":
        return road_features(mask, geo)
    raise ValueError(f"No vector output for class {class_key!r}")


def write_geojson(features: list[dict], path: Path) -> None:
    path.write_text(json.dumps({"type": "FeatureCollection", "features": features}))


def summarize(class_key: str, features: list[dict]) -> dict:
    if class_key == "building":
        return {"buildings": len(features),
                "building_area_m2": round(sum(f["properties"]["area_m2"] for f in features), 1)}
    return {"road_lines": len(features),
            "road_length_km": round(sum(f["properties"]["length_m"] for f in features) / 1000, 3)}
