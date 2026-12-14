"""Engines, embedding models and their validated parameters."""

from app import config
from worker import config as model_config

MODEL_PACKS = {
    "nemotron": {
        "key": "nemotron",
        "label": "Nemotron (native TIFF windows)",
        "bands": dict(model_config.LULC_BAND_MAP["nemotron"]),
    },
    "clay": {
        "key": "clay",
        "label": "Clay (Sentinel-2 L2A, 10 bands)",
        "bands": dict(model_config.LULC_BAND_MAP["clay"]),
    },
}

ENGINES = {
    "geonemo_lulc": {
        "key": "geonemo_lulc",
        "label": "GeoNeMo LULC (embeddings + KMeans)",
        "enabled": config.GEONEMO_ENABLED,
        "model_packs": list(MODEL_PACKS),
        "default_model_pack": config.GEONEMO_EMBEDDING_MODEL,
        "outputs": ["mask", "overlay", "vectors", "result"],
    },
    "sam3": {
        "key": "sam3",
        "label": "SAM 3 (text-prompt segmentation)",
        "enabled": config.SAM3_ENABLED,  # Hidden from /models, still runnable if asked.
        "model_packs": [],
        "default_model_pack": None,
        "outputs": ["mask", "overlay"],
    },
}

OUTPUT_FILES = {
    "mask": ("mask.tif", "image/tiff"),
    "overlay": ("overlay.png", "image/png"),
    "vectors": ("vectors.geojson", "application/geo+json"),
    "result": ("result.json", "application/json"),
}


def outputs(engine: str | None) -> dict:
    if engine == "sam3":
        return {"mask": OUTPUT_FILES["mask"], "overlay": OUTPUT_FILES["overlay"]}
    entry = ENGINES.get(engine or "") or ENGINES[default_engine()]
    return {kind: OUTPUT_FILES[kind] for kind in entry["outputs"]}


def classes() -> list[dict]:
    entries = []
    for index, key in enumerate(model_config.LULC_CLASS_ORDER):
        cls = model_config.LULC_CLASSES[key]
        entries.append({
            "id": index + 1,
            "key": key,
            "label": cls.label,
            "color": list(cls.color),
        })
    return entries


def public_models() -> list[dict]:
    engines = []
    for entry in ENGINES.values():
        if not entry["enabled"]:
            continue
        packs = [MODEL_PACKS[key] for key in entry["model_packs"]]
        engines.append({**entry, "model_packs": packs, "classes": classes()})
    return engines


def default_engine() -> str:
    if config.DEFAULT_ENGINE in ENGINES and ENGINES[config.DEFAULT_ENGINE]["enabled"]:
        return config.DEFAULT_ENGINE
    return next(key for key, entry in ENGINES.items() if entry["enabled"])


def validate(engine: str | None, model_pack: str | None, params: dict | None) -> dict:
    engine = engine or default_engine()
    entry = ENGINES.get(engine)
    # SAM 3 is hidden from /models while disabled, but explicit SAM 3 runs still work.
    if entry is None or (not entry["enabled"] and engine != "sam3"):
        allowed = [key for key, value in ENGINES.items() if value["enabled"]]
        raise ValueError(f"Unknown engine. Use one of: {allowed}")

    params = dict(params or {})
    if engine == "sam3":
        return {"engine": engine, "model_pack": None, "params": params}

    pack = model_pack or params.get("embedding_model") or entry["default_model_pack"]
    if pack not in entry["model_packs"]:
        raise ValueError(f"Unknown embedding model. Use one of: {entry['model_packs']}")
    backend = params.get("backend") or config.GEONEMO_BACKEND
    if backend not in ("geonemo", "local"):
        raise ValueError("backend must be 'geonemo' or 'local'")
    try:
        clusters = int(params.get("n_clusters") or model_config.LULC_DEFAULT_CLUSTERS)
    except (TypeError, ValueError) as exc:
        raise ValueError("n_clusters must be an integer") from exc
    clusters = max(1, min(clusters, len(model_config.LULC_CLASS_ORDER)))
    try:
        seed = int(params.get("seed") or model_config.LULC_SEED)
        tile_size = int(params.get("tile_size") or model_config.LULC_TILE_SIZE)
    except (TypeError, ValueError) as exc:
        raise ValueError("seed and tile_size must be integers") from exc
    clean = {
        "embedding_model": pack,
        "backend": backend,
        "n_clusters": clusters,
        "seed": seed,
        "tile_size": max(64, min(tile_size, 4096)),
    }
    labels = params.get("cluster_labels")
    if labels:
        clean["cluster_labels"] = labels
    return {"engine": engine, "model_pack": pack, "params": clean}
