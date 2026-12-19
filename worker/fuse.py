"""Combined roads (one network from several road models) and combined buildings.

Rule (measured, see FUSE_* in worker/config.py):
1. Start from the base model's roads (the best-ranked model, else the first in FUSE_BASE_ORDER).
2. Add road the base model missed, but only where at least FUSE_MIN_AGREE of the other
   models agree (within FUSE_TOLERANCE_M). A road seen by one model alone is mostly wrong.
3. Remove anything on water. Water is found from the image's near-infrared band (NDWI),
   which, unlike the models, is not fooled by sun glint on the sea.

Every line records where it came from (`from`: base model or "added") and how many models
found it (`models_agree`).
"""

from pathlib import Path

import numpy as np
import rasterio
from affine import Affine
from rasterio.enums import ColorInterp, Resampling
from rasterio.warp import transform_geom
from scipy import ndimage
from skimage.morphology import disk
from shapely.geometry import mapping, shape
from shapely.strtree import STRtree

from worker import config, postprocess


def _grid(path: Path) -> tuple[tuple[int, int], Affine, object, float]:
    """The fusion grid: the raster resampled to about FUSE_GSD_M."""
    with rasterio.open(path) as src:
        f = max(1.0, config.FUSE_GSD_M / abs(src.transform.a))
        shape = (max(1, int(src.height / f)), max(1, int(src.width / f)))
        transform = src.transform * Affine.scale(src.width / shape[1], src.height / shape[0])
        return shape, transform, src.crs, abs(transform.a)


def _road_mask(path: Path, threshold: float, shape) -> np.ndarray:
    with rasterio.open(path) as src:
        prob = src.read(1, out_shape=shape, resampling=Resampling.average)
        nodata = src.read(1, out_shape=shape, resampling=Resampling.nearest) == config.PROB_NODATA
    return (prob >= round(threshold * 100)) & ~nodata


def water_mask(image: Path, shape, gsd: float) -> np.ndarray | None:
    """Open water from NDWI = (green - NIR) / (green + NIR); None when the image has no NIR band."""
    with rasterio.open(image) as src:
        if src.count < config.NIR_BAND or src.colorinterp[config.NIR_BAND - 1] in (
                ColorInterp.alpha, ColorInterp.red, ColorInterp.green, ColorInterp.blue):
            return None  # RGB only, or a transparency band rather than near-infrared
        green, nir = (src.read(b, out_shape=shape, resampling=Resampling.average).astype(np.float32)
                      for b in (2, config.NIR_BAND))
        valid = src.read_masks(1, out_shape=shape, resampling=Resampling.nearest) > 0
    ndwi = (green - nir) / np.maximum(green + nir, 1)
    water = (ndwi > config.WATER_NDWI_MIN) & valid
    del green, nir, ndwi
    water = ndimage.binary_opening(water, disk(max(1, round(config.WATER_MIN_WIDTH_M / 2 / gsd))))
    water = ndimage.binary_erosion(water, disk(max(1, round(config.WATER_SHORE_M / gsd))))
    labels, count = ndimage.label(water)
    if count == 0:
        return water
    keep = np.bincount(labels.ravel()) * gsd * gsd >= config.WATER_MIN_AREA_M2
    keep[0] = False
    return keep[labels]


def drop_water(prob: np.ndarray, water: np.ndarray | None) -> np.ndarray:
    """Set the probability to 0 on water. The mask may be on a coarser grid of the same area."""
    if water is None or not water.any():
        return prob
    rows = np.arange(prob.shape[0]) * water.shape[0] // prob.shape[0]
    cols = np.arange(prob.shape[1]) * water.shape[1] // prob.shape[1]
    prob = prob.copy()
    prob[water[np.ix_(rows, cols)]] = 0
    return prob


def pick_base(ran: list[str], ranking: list[str]) -> str:
    """Best-ranked model that ran; without scores, the first of FUSE_BASE_ORDER that ran."""
    for name in [*ranking, *config.FUSE_BASE_ORDER, *ran]:
        if name in ran and name not in config.FUSE_EXCLUDE:
            return name
    return ran[0]


def combine(image: Path, inputs: dict[str, tuple[Path, float]], ranking: list[str]) -> dict:
    """inputs: model -> (prob_roads.tif, threshold). Returns features, mask, geo and stats."""
    ran = list(inputs)
    base = pick_base(ran, ranking)
    others = [m for m in ran if m != base and m not in config.FUSE_EXCLUDE]
    shape, transform, crs, gsd = _grid(inputs[base][0])
    radius = disk(max(1, round(config.FUSE_TOLERANCE_M / gsd)))

    base_mask = _road_mask(*inputs[base], shape)
    near_base = ndimage.binary_dilation(base_mask, radius)
    votes = np.zeros(shape, np.uint8)  # how many other models have road within the tolerance
    union = np.zeros(shape, bool)
    for m in others:
        mask = _road_mask(*inputs[m], shape)
        votes += ndimage.binary_dilation(mask, radius)
        union |= mask
    need = min(config.FUSE_MIN_AGREE, len(others))
    added = union & (votes >= need) & ~near_base if need >= 2 else np.zeros(shape, bool)
    merged = base_mask | added

    water = water_mask(image, shape, gsd)
    if water is not None:
        merged &= ~water
    geo = {"transform": transform, "crs": crs, "gsd": (gsd, gsd)}
    merged = postprocess.clean("roads", merged, geo["gsd"])

    def describe(path):
        rows, cols = np.asarray(path).T
        on_base = near_base[rows, cols].mean() >= 0.5
        agree = int(np.median(votes[rows, cols])) + int(on_base)
        return {"from": base if on_base else "added", "models_agree": agree}

    features = postprocess.road_features(merged, geo, describe=describe)
    km = {"base": 0.0, "added": 0.0}
    for f in features:
        km["added" if f["properties"]["from"] == "added" else "base"] += f["properties"]["length_m"] / 1000
    stats = {
        **postprocess.summarize("roads", features),
        "base": base, "voters": others, "min_agree": need if need >= 2 else None,
        "base_km": round(km["base"], 3), "added_km": round(km["added"], 3),
        "water_checked": water is not None,
        "water_pct": round(float(water.mean()) * 100, 2) if water is not None else None,
        "excluded": [m for m in ran if m in config.FUSE_EXCLUDE and m != base],
    }
    return {"features": features, "mask": merged, "geo": geo, "shape": shape, "stats": stats}


def describe_rule(stats: dict) -> str:
    text = f"{stats['base']} as the base"
    if stats["min_agree"]:
        text += f", plus road where at least {stats['min_agree']} of {len(stats['voters'])} other models agree"
    else:
        text += " (too few other models to add road safely)"
    text += ", water removed (near-infrared)" if stats["water_checked"] else ", no NIR band so water not checked"
    return text


# --- Combined building footprints ---
def building_order(ran: list[str], ranking: list[str]) -> list[str]:
    """The BUILDING_FUSE_MODELS that ran, best first: the scored ranking, else configured order."""
    present = [m for m in config.BUILDING_FUSE_MODELS if m in ran]
    best = [m for m in ranking if m in present]
    return best + [m for m in present if m not in best]


def _projected(features: list[dict], crs) -> list[tuple]:
    out = []
    for feature in features:
        geometry = shape(transform_geom("EPSG:4326", crs, feature["geometry"]))
        if not geometry.is_valid:
            geometry = geometry.buffer(0)
        if not geometry.is_empty and geometry.area > 0:
            out.append((geometry, feature))
    return out


def cluster_buildings(features_by_model: dict[str, list[dict]], order: list[str], crs) -> list[dict]:
    """Group footprints that several models drew over the same building.

    Models are taken best first. A footprint joins the cluster whose first (best-ranked)
    footprint it overlaps most, if their IoU is at least BUILDING_FUSE_IOU; each cluster takes
    at most one footprint per model. Otherwise it starts a new cluster. Matching is against
    that first footprint, never a growing union, so clusters cannot chain across a block.
    Each cluster: {"rep": geometry, "members": {model: (geometry, feature)}}.
    """
    clusters: list[dict] = []
    for model in order:
        items = _projected(features_by_model[model], crs)
        matched: set[int] = set()
        if clusters:
            tree = STRtree([c["rep"] for c in clusters])
            pairs = []
            for i, (geometry, _) in enumerate(items):
                for j in tree.query(geometry):
                    rep = clusters[int(j)]["rep"]
                    inter = geometry.intersection(rep).area
                    if inter > 0:
                        iou = inter / (geometry.area + rep.area - inter)
                        if iou >= config.BUILDING_FUSE_IOU:
                            pairs.append((iou, i, int(j)))
            taken: set[int] = set()
            for iou, i, j in sorted(pairs, reverse=True):  # best overlaps first, one-to-one
                if i not in matched and j not in taken:
                    matched.add(i)
                    taken.add(j)
                    clusters[j]["members"][model] = items[i]
        for i, item in enumerate(items):
            if i not in matched:
                clusters.append({"rep": item[0], "members": {model: item}})
    return clusters


def combine_buildings(inputs: dict[str, dict], ranking: list[str]) -> dict:
    """Combined building footprints from the BUILDING_FUSE_MODELS that ran.

    inputs: model -> render_class result (needs "features", "geo"). A building is kept when at
    least BUILDING_FUSE_MIN_AGREE of those models drew it; it is drawn once, with the shape of
    the best-ranked model that found it. Needs every model in BUILDING_FUSE_MODELS; raises
    otherwise, so the caller can say which one is missing.
    """
    missing = [m for m in config.BUILDING_FUSE_MODELS if m not in inputs]
    if missing:
        raise ValueError("combined buildings needs " + ", ".join(config.BUILDING_FUSE_MODELS)
                         + "; missing: " + ", ".join(missing))
    order = building_order(list(inputs), ranking)
    geo = inputs[order[0]]["geo"]
    clusters = cluster_buildings({m: inputs[m]["features"] for m in order}, order, geo["crs"])

    kept, seen = [], {n: 0 for n in range(1, len(order) + 1)}
    for cluster in clusters:
        found_by = [m for m in order if m in cluster["members"]]
        seen[len(found_by)] += 1
        if len(found_by) < config.BUILDING_FUSE_MIN_AGREE:
            continue
        geometry, source = cluster["members"][found_by[0]]  # the best-ranked model's shape
        kept.append({
            "type": "Feature",
            "geometry": transform_geom(geo["crs"], "EPSG:4326", mapping(geometry)),
            "properties": {**(source.get("properties") or {}), "class": "building",
                           "models_agree": len(found_by), "found_by": ",".join(found_by),
                           "shape_from": found_by[0]},
        })
    stats = {**postprocess.summarize("building", kept), "models": order,
             "min_agree": config.BUILDING_FUSE_MIN_AGREE,
             "clusters_by_agreement": seen, "dropped": sum(
                 v for n, v in seen.items() if n < config.BUILDING_FUSE_MIN_AGREE),
             "per_model": {m: len(inputs[m]["features"]) for m in order}}
    stats["rule"] = (f"footprints that at least {config.BUILDING_FUSE_MIN_AGREE} of {len(order)} models "
                     f"({', '.join(order)}) drew over the same building (IoU {config.BUILDING_FUSE_IOU}); "
                     f"shape from the best-ranked model that found it")
    return {"features": kept, "geo": geo, "shape": inputs[order[0]]["shape"], "stats": stats}
