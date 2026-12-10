"""Accuracy of a cleaned mask against reference vectors.

Buildings: pixel IoU/precision/recall/F1, and instance precision/recall/F1 where a
predicted building matches a reference building at IoU >= EVAL_INSTANCE_IOU.
Roads: pixel IoU against centrelines widened by ROAD_REF_HALF_WIDTH_M, and relaxed
completeness/correctness/F1 between centrelines within ROAD_TOLERANCE_M (the common
road-extraction measure). APLS is not computed.

Only pixels with image data count. A reference that is incomplete (OpenStreetMap often
is) makes correct detections look like false positives, so precision is understated.
"""

import json
import math
from pathlib import Path

import numpy as np
from rasterio.features import rasterize
from rasterio.warp import transform_geom
from scipy import ndimage
from shapely.geometry import shape
from skimage.morphology import skeletonize

from worker import config

PRIMARY_METRIC = {"building": "instance_f1", "roads": "relaxed_f1"}


def load_reference(path: Path, crs) -> list:
    """GeoJSON (WGS84, as the spec requires) -> shapely geometries in the raster CRS."""
    data = json.loads(path.read_text(encoding="utf-8"))
    features = data["features"] if data.get("type") == "FeatureCollection" else [data]
    return [shape(transform_geom("EPSG:4326", crs, f["geometry"]))
            for f in features if f.get("geometry")]


def _ratios(tp: int, fp: int, fn: int) -> dict:
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    iou = tp / (tp + fp + fn) if tp + fp + fn else 0.0
    return {"precision": precision, "recall": recall, "f1": f1, "iou": iou}


def _check_size(mask: np.ndarray) -> None:
    if mask.size > config.EVAL_MAX_PIXELS:
        raise ValueError(f"Image has {mask.size:,} pixels; clip it below "
                         f"{config.EVAL_MAX_PIXELS:,} before evaluating")


def building_metrics(pred: np.ndarray, valid: np.ndarray, reference: list, geo: dict) -> dict:
    _check_size(pred)
    pred = pred & valid
    shape_, transform = pred.shape, geo["transform"]
    min_pixels = config.BUILDING_MIN_AREA_M2 / (geo["gsd"][0] * geo["gsd"][1])

    ref_ids = np.zeros(shape_, np.int32)
    if reference:
        ref_ids = rasterize(((g, i) for i, g in enumerate(reference, 1)), out_shape=shape_,
                            transform=transform, fill=0, dtype="int32")
    ref_ids[~valid] = 0
    pred_ids, n_pred = ndimage.label(pred)
    n_ref_ids = len(reference)

    ref_area = np.bincount(ref_ids.ravel(), minlength=n_ref_ids + 1)
    pred_area = np.bincount(pred_ids.ravel(), minlength=n_pred + 1)
    counted_ref = ref_area >= min_pixels
    counted_ref[0] = False

    both = (pred_ids > 0) & (ref_ids > 0)
    pairs = pred_ids[both].astype(np.int64) * (n_ref_ids + 1) + ref_ids[both]
    keys, inter = np.unique(pairs, return_counts=True)
    p_idx, r_idx = keys // (n_ref_ids + 1), keys % (n_ref_ids + 1)
    iou = inter / (pred_area[p_idx] + ref_area[r_idx] - inter)
    used_p, used_r, tp = set(), set(), 0
    for k in np.argsort(-iou):
        if iou[k] < config.EVAL_INSTANCE_IOU:
            break
        p, r = int(p_idx[k]), int(r_idx[k])
        if p in used_p or r in used_r or not counted_ref[r]:
            continue
        used_p.add(p)
        used_r.add(r)
        tp += 1
    n_ref = int(counted_ref.sum())

    ref = ref_ids > 0
    pixel = _ratios(int((pred & ref).sum()), int((pred & ~ref).sum()), int((~pred & ref).sum()))
    instance = _ratios(tp, n_pred - tp, n_ref - tp)
    return {
        "pixel_iou": pixel["iou"], "pixel_precision": pixel["precision"],
        "pixel_recall": pixel["recall"], "pixel_f1": pixel["f1"],
        "instance_precision": instance["precision"], "instance_recall": instance["recall"],
        "instance_f1": instance["f1"],
        "predicted_buildings": n_pred, "reference_buildings": n_ref, "matched_buildings": tp,
    }


def road_metrics(pred: np.ndarray, valid: np.ndarray, reference: list, geo: dict) -> dict:
    _check_size(pred)
    pred = pred & valid
    transform, (gsd_x, gsd_y) = geo["transform"], geo["gsd"]
    pixel_crs = math.hypot(transform.a, transform.d)  # one pixel in CRS units
    lines = [g for g in reference if not g.is_empty]

    centre = np.zeros(pred.shape, bool)
    widened = np.zeros(pred.shape, bool)
    if lines:
        centre = rasterize(lines, out_shape=pred.shape, transform=transform, fill=0,
                           all_touched=True, dtype="uint8").astype(bool)
        half_width = config.ROAD_REF_HALF_WIDTH_M / gsd_x * pixel_crs
        widened = rasterize([g.buffer(half_width) for g in lines], out_shape=pred.shape,
                            transform=transform, fill=0, dtype="uint8").astype(bool)
    centre &= valid
    widened &= valid

    skeleton = skeletonize(pred)
    sampling = (gsd_y, gsd_x)
    to_pred = ndimage.distance_transform_edt(~skeleton, sampling=sampling) if skeleton.any() \
        else np.full(pred.shape, np.inf)
    to_ref = ndimage.distance_transform_edt(~centre, sampling=sampling) if centre.any() \
        else np.full(pred.shape, np.inf)
    tol = config.ROAD_TOLERANCE_M
    ref_len, pred_len = int(centre.sum()), int(skeleton.sum())
    completeness = (centre & (to_pred <= tol)).sum() / ref_len if ref_len else 0.0
    correctness = (skeleton & (to_ref <= tol)).sum() / pred_len if pred_len else 0.0
    f1 = (2 * completeness * correctness / (completeness + correctness)
          if completeness + correctness else 0.0)
    quality = (completeness * correctness / (completeness - completeness * correctness + correctness)
               if completeness + correctness else 0.0)

    pixel = _ratios(int((pred & widened).sum()), int((pred & ~widened).sum()),
                    int((~pred & widened).sum()))
    metre = (gsd_x + gsd_y) / 2
    return {
        "relaxed_completeness": float(completeness), "relaxed_correctness": float(correctness),
        "relaxed_f1": float(f1), "relaxed_quality": float(quality),
        "pixel_iou": pixel["iou"], "pixel_precision": pixel["precision"],
        "pixel_recall": pixel["recall"],
        "predicted_km_approx": round(pred_len * metre / 1000, 3),
        "reference_km_approx": round(ref_len * metre / 1000, 3),
    }


def evaluate(class_key: str, pred, valid, reference, geo) -> dict:
    if class_key == "building":
        return building_metrics(pred, valid, reference, geo)
    if class_key == "roads":
        return road_metrics(pred, valid, reference, geo)
    raise ValueError(f"No metrics for class {class_key!r}")
