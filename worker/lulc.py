"""LULC: GeoNeMo embeddings (or local spectral features) clustered with KMeans.

Each tile in a grid produces one feature vector. KMeans groups the tiles, and the
clusters are named with per-tile spectral indices (NDVI / NDWI / NDBI). The class
of a tile is written to the full-resolution mask, then vectorised to GeoJSON.
"""

import json
import logging
import time
from pathlib import Path

import numpy as np
import rasterio
import rasterio.shutil
from PIL import Image
from rasterio.enums import Resampling
from rasterio.windows import Window

from worker import config, kmeans, raster, vectorize
from worker.errors import step
from worker.geonemo_client import GeoNeMoClient, GeoNeMoError

log = logging.getLogger(__name__)

ROLE_ORDER = ("red", "green", "blue", "nir", "swir")
NODATA = config.MASK_NODATA


def _grid(width: int, height: int, tile_size: int):
    for top in range(0, height, tile_size):
        for left in range(0, width, tile_size):
            yield left, top, min(tile_size, width - left), min(tile_size, height - top)


def _scales(src, bands: list[int]) -> dict[int, float]:
    if not bands:
        return {}
    scale = min(1.0, 1024 / max(src.width, src.height))
    shape = (len(bands), max(1, round(src.height * scale)), max(1, round(src.width * scale)))
    sample = src.read(bands, out_shape=shape, resampling=Resampling.nearest, masked=True)
    out = {}
    for band, data in zip(bands, sample):
        values = data.compressed()
        values = values[np.isfinite(values)]
        out[band] = float(np.percentile(values, 98)) if values.size else 1.0
        out[band] = out[band] if out[band] > 0 else 1.0
    return out


def _tile_feature_and_stats(src, window, roles: dict, scales: dict, band_dtype_max: float):
    left, top, width, height = window
    bands = {role: index for role, index in roles.items() if index <= src.count}
    band_list = sorted(set(bands.values()))
    means = {}
    stats = {"ndvi": 0.0, "ndwi": 0.0, "ndbi": 0.0, "brightness": 0.0}
    if band_list:
        data = src.read(band_list, window=Window(left, top, width, height), masked=True)
        valid = ~np.ma.getmaskarray(data).any(axis=0)
        if valid.any():
            for role, index in bands.items():
                values = data[band_list.index(index)][valid]
                means[role] = float(values.mean()) if values.size else 0.0

    def role(name):
        return means.get(name)

    ndvi = _index(role("nir"), role("red"))
    ndwi = _index(role("green"), role("nir"))
    ndbi = _index(role("swir"), role("nir"))

    rgb = [role(name) for name in ("red", "green", "blue")]
    rgb_scales = [scales.get(bands.get(name), band_dtype_max) for name in ("red", "green", "blue")]
    brightness = 0.0
    pairs = [(v, s) for v, s in zip(rgb, rgb_scales) if v is not None]
    if pairs:
        brightness = float(np.clip(np.mean([v / s for v, s in pairs]), 0.0, 1.0))

    feature = []
    for name in ROLE_ORDER:
        value = role(name)
        scale = scales.get(bands.get(name), band_dtype_max)
        feature.append((value or 0.0) / scale)
    feature.extend([ndvi, ndwi, ndbi, brightness])

    values = {"ndvi": ndvi, "ndwi": ndwi, "ndbi": ndbi, "brightness": brightness}
    stats.update({key: (float(v) if np.isfinite(v) else 0.0) for key, v in values.items()})
    return np.nan_to_num(np.asarray(feature, dtype=np.float64)), stats


def _index(a, b) -> float:
    if a is None or b is None:
        return 0.0
    value = (a - b) / (a + b + 1e-6)
    return float(value) if np.isfinite(value) else 0.0


def _geonemo_vectors(client, image_path, info, tiles, tile_size) -> list:
    _, source_key = client.ingest(image_path, info)
    artifacts = client.embed(
        source_key, {"embedding_model": info["embedding_model"]}, lambda done, total: None
    )
    sums: dict[int, np.ndarray] = {}
    counts: dict[int, int] = {}
    index_of = {(left, top): i for i, (left, top, _, _) in enumerate(tiles)}
    for item in artifacts:
        vector = np.asarray(item["vector"], dtype=np.float64)
        window = item.get("window")
        tile_index = None
        if window:
            x, y = int(window[0]), int(window[1])
            tile_index = index_of.get(((x // tile_size) * tile_size, (y // tile_size) * tile_size))
        if tile_index is None:
            continue
        sums[tile_index] = sums.get(tile_index, 0) + vector
        counts[tile_index] = counts.get(tile_index, 0) + 1
    if len(sums) < len(tiles):
        raise GeoNeMoError(
            f"GeoNeMo returned embeddings for {len(sums)} of {len(tiles)} tiles; "
            "falling back to local features"
        )
    return [
        sums[i] / counts[i] if i in sums else np.zeros_like(next(iter(sums.values())))
        for i in range(len(tiles))
    ]


def _cluster_class_scores(stats: list[dict], labels: np.ndarray, k: int) -> dict[int, str]:
    order = list(config.LULC_CLASS_ORDER)
    means = []
    for cluster in range(k):
        members = [stats[i] for i, label in enumerate(labels) if label == cluster]
        if not members:
            means.append({"ndvi": 0.0, "ndwi": 0.0, "ndbi": 0.0, "brightness": 0.0})
            continue
        means.append({key: float(np.mean([m[key] for m in members])) for key in members[0]})

    pairs = []
    for cluster, s in enumerate(means):
        for cls in order:
            pairs.append((_score(cls, s), cluster, cls))
    pairs.sort(key=lambda item: (-item[0], item[1], order.index(item[2])))

    mapping, used = {}, set()
    for _, cluster, cls in pairs:
        if cluster in mapping or cls in used:
            continue
        mapping[cluster] = cls
        used.add(cls)
    return mapping


def _score(cls: str, s: dict) -> float:
    n, w, b, v = s["ndvi"], s["ndwi"], s["ndbi"], s["brightness"]
    if cls == "water":
        return 2.0 * w - n - 0.5 * b + (0.5 - v)
    if cls == "forest":
        return 2.0 * n - 0.5 * w - b
    if cls == "cropland":
        return 1.2 - 2.0 * abs(n - 0.5) - 0.5 * abs(b)
    if cls == "built_up":
        return 1.5 * b + 0.6 * v - n
    return 0.8 - 2.0 * abs(n - 0.12) - 1.5 * abs(w) + 0.3 * v


def _apply_overrides(mapping: dict[int, str], override) -> dict[int, str]:
    if not override:
        return mapping
    items = override.items() if isinstance(override, dict) else enumerate(override)
    for key, value in items:
        try:
            cluster = int(key)
        except (TypeError, ValueError):
            continue
        if value in config.LULC_CLASSES:
            mapping[cluster] = value
    return mapping


def run(image_path: Path, out_dir: Path, params: dict, progress=lambda done, total: None) -> dict:
    started = time.monotonic()
    out_dir.mkdir(parents=True, exist_ok=True)
    params = params or {}
    backend = str(params.get("backend") or config.LULC_BACKEND)
    model = str(params.get("embedding_model") or config.LULC_EMBEDDING_MODEL)
    if model not in config.LULC_BAND_MAP:
        log.warning("Unknown embedding model %r; using %s", model, config.LULC_EMBEDDING_MODEL)
        model = config.LULC_EMBEDDING_MODEL
    requested_k = int(params.get("n_clusters") or config.LULC_DEFAULT_CLUSTERS)
    tile_size = int(params.get("tile_size") or config.LULC_TILE_SIZE)
    seed = int(params.get("seed") or config.LULC_SEED)
    roles = {role: index for role, index in config.LULC_BAND_MAP[model].items()}
    log.info("LULC start: input=%s out=%s backend=%s model=%s k=%s tile=%s seed=%s",
             image_path, out_dir, backend, model, requested_k, tile_size, seed)

    with step("Opening the GeoTIFF"):
        source = rasterio.open(image_path)
    with source as src:
        with step("Checking the GeoTIFF"):
            info = raster.validate(src)
            info["embedding_model"] = model
        log.info("Raster: %sx%s px, %s bands, %s, CRS=%s, GSD=%.3fx%.3f m",
                 info["width"], info["height"], info["bands"], info["dtype"],
                 info["crs"], info["gsd_x"], info["gsd_y"])
        roles = {role: index for role, index in roles.items() if index <= src.count}
        log.debug("Band roles: %s", roles)
        tiles = list(_grid(src.width, src.height, tile_size))
        total = len(tiles)
        if total > config.LULC_MAX_TILES:
            raise raster.RasterError(
                f"Image needs {total} tiles; the limit is {config.LULC_MAX_TILES}"
            )
        log.info("Tiling: %s tiles of %s px", total, tile_size)
        dtype_max = float(np.iinfo(np.dtype(info["dtype"])).max) \
            if info["dtype"] in ("uint8", "uint16", "int16") else 1.0

        with step("Computing per-band scales"):
            scales = _scales(src, sorted(set(roles.values())))
        log.debug("Band scales: %s (dtype max %s)", scales, dtype_max)

        local_features, stats = [], []
        with step("Extracting tile features"):
            for index, (left, top, width, height) in enumerate(tiles):
                feature, tile_stats = _tile_feature_and_stats(
                    src, (left, top, width, height), roles, scales, dtype_max
                )
                local_features.append(feature)
                stats.append(tile_stats)
                if index == 0 or (index + 1) % 25 == 0 or index + 1 == total:
                    log.debug("Feature stats %s/%s: %s", index + 1, total, tile_stats)
                progress(index + 1, total)

        local_matrix = np.asarray(local_features, dtype=np.float64)
        features, backend_used, note = local_matrix, "local", ""
        if backend == "geonemo":
            settings = _settings(params.get("geonemo") or {})
            log.info("Requesting GeoNeMo embeddings from %s", settings.get("base_url"))
            try:
                with GeoNeMoClient(settings) as client:
                    with step("Fetching GeoNeMo embeddings"):
                        vectors = _geonemo_vectors(client, image_path, info, tiles, tile_size)
                features = np.asarray(vectors, dtype=np.float64)
                backend_used = "geonemo"
                log.info("Using GeoNeMo embeddings: shape=%s", features.shape)
            except GeoNeMoError as exc:
                note = str(exc)
                log.warning("GeoNeMo unavailable, using local features: %s", exc)
            except Exception:
                log.exception("Unexpected GeoNeMo failure; using local features")
                note = "Unexpected GeoNeMo failure; using local features"

        features = np.nan_to_num(np.asarray(features, dtype=np.float64))
        k = max(1, min(requested_k, total, len(config.LULC_CLASS_ORDER)))
        log.info("Clustering %s feature vectors into %s clusters (backend=%s)",
                 len(features), k, backend_used)
        with step("Clustering the tile embeddings"):
            labels, _, inertia = kmeans.fit(features, k, seed=seed)
        log.info("KMeans inertia: %.6f", inertia)

        mapping = _apply_overrides(
            _cluster_class_scores(stats, labels, k), params.get("cluster_labels")
        )
        log.info("Cluster to class mapping: %s", mapping)
        class_ids = np.array(
            [config.LULC_CLASS_ORDER.index(mapping[label]) + 1 for label in labels],
            dtype=np.uint8,
        )

        temp_path, mask_path = out_dir / "mask_temp.tif", out_dir / "mask.tif"
        profile = {
            "driver": "GTiff", "width": src.width, "height": src.height, "count": 1,
            "dtype": "uint8", "crs": src.crs, "transform": src.transform,
            "nodata": NODATA, "tiled": True, "BIGTIFF": "IF_SAFER",
            "blockxsize": config.MASK_BLOCK_SIZE, "blockysize": config.MASK_BLOCK_SIZE,
        }
        try:
            with step("Writing the LULC mask"):
                log.info("Writing mask %s", temp_path)
                with rasterio.open(temp_path, "w", **profile) as dst:
                    for index, (left, top, width, height) in enumerate(tiles):
                        block = np.full((height, width), int(class_ids[index]), dtype=np.uint8)
                        invalid = src.read_masks(1, window=Window(left, top, width, height)) == 0
                        block[invalid] = NODATA
                        dst.write(block, 1, window=Window(left, top, width, height))
            with step("Compressing the mask"):
                rasterio.shutil.copy(
                    temp_path, mask_path, driver="GTiff", compress="deflate", tiled=True,
                    blockxsize=config.MASK_BLOCK_SIZE, blockysize=config.MASK_BLOCK_SIZE,
                    BIGTIFF="IF_SAFER",
                )
            log.info("Mask written: %s", mask_path)
        finally:
            temp_path.unlink(missing_ok=True)

        with step("Vectorising the classes"):
            counts = vectorize.write_geojson(mask_path, out_dir / "vectors.geojson")
            log.info("Vector output written; class pixel counts: %s", counts)
        with step("Creating the LULC overlay"):
            _write_overlay(src, mask_path, out_dir / "overlay.png")
            log.info("Overlay written: %s", out_dir / "overlay.png")

    gsd_area = info["gsd_x"] * info["gsd_y"]
    legend = [
        {
            "id": index + 1,
            "key": key,
            "label": config.LULC_CLASSES[key].label,
            "color": list(config.LULC_CLASSES[key].color),
        }
        for index, key in enumerate(config.LULC_CLASS_ORDER)
    ]
    result = {
        "engine": "geonemo_lulc",
        "backend": backend_used,
        "backend_note": note,
        "embedding_model": model,
        "n_clusters": k,
        "inertia": round(float(inertia), 6),
        "cluster_classes": {str(cluster): key for cluster, key in mapping.items()},
        "classes": legend,
        "class_pixels": counts,
        "class_area_m2": {key: round(counts[key] * gsd_area, 2) for key in counts},
        "tiles": total,
        "tile_size": tile_size,
        "source_gsd": [info["gsd_x"], info["gsd_y"]],
        "seconds": round(time.monotonic() - started, 2),
        "label_map": "\n".join(
            f"{item['id']} {item['label']} {'#%02x%02x%02x' % tuple(item['color'])}"
            for item in legend
        ),
    }
    try:
        (out_dir / "result.json").write_text(json.dumps(result, indent=2))
    except OSError:
        log.exception("Could not write result JSON to %s", out_dir)
        raise
    log.info("LULC finished in %.1fs: backend=%s tiles=%s seconds=%s",
             time.monotonic() - started, backend_used, total, result["seconds"])
    progress(total, total)
    return result


def _settings(overrides: dict) -> dict:
    return {
        "base_url": overrides.get("base_url", config.GEONEMO_BASE_URL),
        "token": overrides.get("token", ""),
        "project_id": overrides.get("project_id", config.GEONEMO_PROJECT_ID),
        "collection": overrides.get("collection", config.GEONEMO_COLLECTION),
        "profile_id": overrides.get("profile_id", config.GEONEMO_PROFILE_ID),
        "space_id": overrides.get("space_id", config.GEONEMO_SPACE_ID),
        "poll_s": overrides.get("poll_s", config.GEONEMO_POLL_S),
        "timeout_s": overrides.get("timeout_s", config.GEONEMO_TIMEOUT_S),
        "source_path_prefix": overrides.get("source_path_prefix", ""),
        "source_path_mount": overrides.get("source_path_mount", ""),
    }


def _write_overlay(src, mask_path: Path, overlay_path: Path) -> None:
    scale = min(1.0, config.OVERLAY_MAX_SIZE / max(src.width, src.height))
    height, width = max(1, round(src.height * scale)), max(1, round(src.width * scale))
    rgb = src.read([1, 2, 3], out_shape=(3, height, width), resampling=Resampling.bilinear)
    image = raster.to_uint8(rgb, raster.stretch_limits(src)).astype(np.float32)
    with rasterio.open(mask_path) as mask_src:
        mask = mask_src.read(1, out_shape=(height, width), resampling=Resampling.nearest)
    palette = np.zeros((len(config.LULC_CLASS_ORDER) + 2, 3), dtype=np.float32)
    for index, key in enumerate(config.LULC_CLASS_ORDER, start=1):
        palette[index] = config.LULC_CLASSES[key].color
    valid = (mask >= 1) & (mask <= len(config.LULC_CLASS_ORDER))
    image[valid] = (
        image[valid] * (1 - config.OVERLAY_ALPHA)
        + palette[mask[valid]] * config.OVERLAY_ALPHA
    )
    Image.fromarray(image.astype(np.uint8)).save(overlay_path)
