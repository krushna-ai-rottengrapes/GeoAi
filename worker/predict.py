"""Run one model on one GeoTIFF and write a probability raster per class.

    python -m worker.predict --model whu_unetpp --input in.tif --out folder

Writes `prob_<class>.tif` (uint8: 0..100 percent, 255 nodata; same grid as the input)
and `predict.json`. Run it with the interpreter in config.MODELS[model].python if one
is set; worker.compare does this for you.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import rasterio
import rasterio.shutil

from worker import config, models, raster, tiling
from worker.errors import step


def prob_path(out_dir: Path, class_key: str) -> Path:
    return out_dir / f"prob_{class_key}.tif"


def run(model_name: str, input_path: Path, out_dir: Path, classes=None) -> dict:
    spec = config.MODELS[model_name]
    classes = [c for c in spec.classes if classes is None or c in classes]
    if not classes:
        raise ValueError(f"{model_name} predicts none of the requested classes")
    out_dir.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    with step(f"Loading {spec.label}"):
        predictor = models.load(model_name)
    loaded = time.monotonic()

    by_gsd: dict[float, list[str]] = {}
    for class_key in classes:
        by_gsd.setdefault(spec.classes[class_key], []).append(class_key)

    tiles = 0
    with rasterio.open(input_path) as src:
        info = raster.validate(src)
        for gsd, group in by_gsd.items():
            tiles += _predict_group(src, spec, predictor, gsd, group, out_dir)

    result = {
        "model": model_name,
        "label": spec.label,
        "classes": classes,
        "model_gsd": {c: spec.classes[c] for c in classes},
        "source_gsd": [info["gsd_x"], info["gsd_y"]],
        "area_km2": info["width"] * info["gsd_x"] * info["height"] * info["gsd_y"] / 1e6,
        "tiles": tiles,
        "load_seconds": round(loaded - started, 2),
        "inference_seconds": round(time.monotonic() - loaded, 2),
        **_gpu_stats(),
    }
    (out_dir / "predict.json").write_text(json.dumps(result, indent=2))
    return result


def _predict_group(src, spec, predictor, gsd, classes, out_dir) -> int:
    profile = {
        "driver": "GTiff", "width": src.width, "height": src.height, "count": 1,
        "dtype": "uint8", "crs": src.crs, "transform": src.transform,
        "nodata": config.PROB_NODATA, "tiled": True, "BIGTIFF": "IF_SAFER",
        "blockxsize": config.MASK_BLOCK_SIZE, "blockysize": config.MASK_BLOCK_SIZE,
    }
    temps = {c: out_dir / f"prob_{c}_temp.tif" for c in classes}
    outputs = {c: rasterio.open(temps[c], "w", **profile) for c in classes}
    try:
        def predict(tile):
            probs = predictor.predict(tile, classes)
            return np.stack([probs[c] for c in classes])

        def write(window, stack):
            for i, c in enumerate(classes):
                if stack is None:
                    values = np.zeros((window.height, window.width), np.uint8)
                else:
                    values = np.rint(np.clip(stack[i], 0, 1) * 100).astype(np.uint8)
                outputs[c].write(values, 1, window=window)

        last = [0.0]

        def progress(done, total):
            if time.monotonic() - last[0] > 5 or done == total:
                last[0] = time.monotonic()
                print(f"  {spec.label} @ {gsd} m: tile {done}/{total}", flush=True)

        tiles, _ = tiling.run(src, spec.tile_size, gsd, predict, write, progress,
                              model_name=spec.label)
    finally:
        for dst in outputs.values():
            dst.close()

    for c in classes:
        with step("Marking nodata"):
            with rasterio.open(temps[c], "r+") as dst:
                for _, window in dst.block_windows(1):
                    block = dst.read(1, window=window)
                    block[src.read_masks(1, window=window) == 0] = config.PROB_NODATA
                    dst.write(block, 1, window=window)
        rasterio.shutil.copy(temps[c], prob_path(out_dir, c), driver="GTiff", compress="deflate",
                             tiled=True, blockxsize=config.MASK_BLOCK_SIZE,
                             blockysize=config.MASK_BLOCK_SIZE, BIGTIFF="IF_SAFER")
        temps[c].unlink()
    return tiles


def _gpu_stats() -> dict:
    try:
        import torch
    except ImportError:
        return {}
    if not torch.cuda.is_available():
        return {"device": "cpu"}
    return {"device": torch.cuda.get_device_name(0),
            "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1024**3, 2)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", required=True, choices=sorted(config.MODELS))
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--classes", help="comma-separated subset, e.g. building")
    args = parser.parse_args()
    classes = args.classes.split(",") if args.classes else None
    try:
        result = run(args.model, args.input, args.out, classes)
    except Exception as exc:
        print(f"FAILED: {exc}", file=sys.stderr, flush=True)
        raise
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
