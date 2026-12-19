"""Compare models for building footprints and roads on the same GeoTIFFs.

    python -m worker.compare --images FOLDER_OR_TIF [...] --out FOLDER
        [--models all|name,name] [--classes building,roads]
        [--reference FOLDER | --fetch-osm] [--thresholds 0.3,0.5,0.7] [--force] [--promote]
        [--surface]

For every image and model it runs worker.predict (in that model's own interpreter),
then for every class it thresholds, cleans and vectorises the result. With reference
vectors (`<image stem>.building.geojson` / `<image stem>.roads.geojson` in the
reference folder, WGS84) it also scores each model at each threshold.

Outputs in --out:
  report.md, summary.json      ranking per class, at each model's best threshold
  scores.csv                   every image x model x class x threshold
  <image>/<model>/             prob_*.tif, <class>.geojson, <class>_overlay.png
  <image>/compare_<class>.png  all models side by side
  --promote also writes models/selected.json naming the best model per class.
  --surface labels every road line paved or unpaved (SUSformer): <model>/roads_surface.geojson,
  <model>/roads_surface_overlay.png and <image>/compare_surface.png.

Each model's pictures and vectors are written as soon as that model finishes, and a
`MODEL_DONE {json}` line is printed, so a caller can show results while others still run.
The final pass rewrites them only when scoring picks a different threshold.

Each model's threshold is chosen on the same images it is scored on, which flatters
all models slightly. Use separate tuning and test images for a final decision.
"""

import argparse
import csv
import json
import os
import re
import statistics
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import rasterio
from PIL import Image, ImageDraw
from rasterio.enums import Resampling
from rasterio.features import rasterize
from rasterio.warp import transform, transform_geom
from shapely.geometry import shape

from worker import config, evaluate, fuse, gpkg, postprocess, predict, raster, reference, surface

CLASSES = ("building", "roads")


# --- Inputs ---
def find_images(paths: list[Path]) -> dict[str, Path]:
    """Unique short name -> GeoTIFF. Folders are searched one level deep."""
    found = []
    for path in paths:
        if path.is_dir():
            found += sorted(p for p in path.iterdir() if p.suffix.lower() in (".tif", ".tiff"))
        else:
            found.append(path)
    images = {}
    for path in found:
        try:
            with rasterio.open(path) as src:
                info = raster.validate(src)
        except Exception as exc:
            print(f"Skipping {path}: {exc}")
            continue
        name, n = path.stem, 2
        while name in images:
            name, n = f"{path.stem}_{n}", n + 1
        images[name] = path
        print(f"Image {name}: {info['width']}x{info['height']}, {info['gsd_x']:.3f} m/px, {path}")
    return images


def select_models(text: str, classes) -> list[str]:
    names = list(config.MODELS) if text == "all" else text.split(",")
    unknown = [n for n in names if n not in config.MODELS]
    if unknown:
        raise SystemExit(f"Unknown models: {', '.join(unknown)}. Known: {', '.join(config.MODELS)}")
    return [n for n in names if set(config.MODELS[n].classes) & set(classes)]


# --- Prediction (one subprocess per model and image) ---
def tile_stage(name: str, line: str, elapsed: float) -> str | None:
    """A model's "tile 217/385" message -> progress text with a rough time left, else None."""
    match = re.search(r"tile (\d+)/(\d+)\s*$", line)
    if not match:
        return None
    done, total = int(match[1]), int(match[2])
    text = f"running {name}: tile {done} of {total}"
    if done >= 5 and done < total:  # too early to estimate before a few tiles
        left = elapsed / done * (total - done)
        text += f", about {'under 1 min' if left < 60 else f'{round(left / 60)} min'} left"
    return text


def run_model(name: str, image: Path, out_dir: Path, classes, force: bool) -> dict | None:
    spec = config.MODELS[name]
    wanted = [c for c in spec.classes if c in classes]
    meta = out_dir / "predict.json"
    if not force and meta.exists() and all(predict.prob_path(out_dir, c).exists() for c in wanted):
        return json.loads(meta.read_text())
    image, out_dir = image.resolve(), out_dir.resolve()  # spec.cwd may be another folder
    meta = out_dir / "predict.json"
    python = spec.python or sys.executable
    if not Path(python).exists():
        print(f"  {name}: skipped, interpreter not found: {python}")
        return None
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(config.ROOT_DIR), env.get("PYTHONPATH")]))
    env["PYTHONIOENCODING"] = "utf-8"
    command = [python, "-m", "worker.predict", "--model", name, "--input", str(image),
               "--out", str(out_dir), "--classes", ",".join(wanted)]
    print(f"  {name}: running", flush=True)
    started = time.monotonic()
    # The model's own messages are passed on as they come; its tile counter also becomes a
    # progress line, so the page shows how far this model is and how long it has left.
    with subprocess.Popen(command, cwd=spec.cwd or config.ROOT_DIR, env=env, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace",
                          bufsize=1) as process:
        for line in process.stdout:
            print(line, end="", flush=True)
            if stage := tile_stage(name, line, time.monotonic() - started):
                report_progress(*_steps, stage)
        status = process.wait()
    if status != 0 or not meta.exists():
        print(f"  {name}: FAILED (exit code {status}); see the messages above", flush=True)
        return None
    print(f"  {name}: done in {time.monotonic() - started:.0f} s", flush=True)
    return json.loads(meta.read_text())


# --- Scoring ---
def score_thresholds(class_key, prob, valid, geo, ref_geoms, thresholds,
                     split: bool = False) -> list[dict]:
    rows = []
    for t in thresholds:
        mask = postprocess.clean(class_key, (prob >= round(t * 100)) & valid, geo["gsd"], split)
        rows.append({"threshold": t, **evaluate.evaluate(class_key, mask, valid, ref_geoms, geo)})
    return rows


def pick_thresholds(scores: list[dict], models, classes) -> dict:
    """(model, class) -> threshold with the best mean primary metric over images."""
    chosen = {}
    for name in models:
        for class_key in classes:
            primary = evaluate.PRIMARY_METRIC[class_key]
            means = {}
            for row in scores:
                if row["model"] == name and row["class"] == class_key:
                    means.setdefault(row["threshold"], []).append(row[primary])
            if means:
                chosen[(name, class_key)] = max(means, key=lambda t: statistics.mean(means[t]))
    return chosen


# --- Pictures ---
def preview_rgb(image: Path) -> np.ndarray:
    with rasterio.open(image) as src:
        scale = min(1.0, config.COMPARE_PREVIEW_SIZE / max(src.width, src.height))
        shape = (3, max(1, round(src.height * scale)), max(1, round(src.width * scale)))
        rgb = src.read([1, 2, 3], out_shape=shape, resampling=Resampling.bilinear)
        return raster.to_uint8(rgb, raster.stretch_limits(src))


def overlay(rgb: np.ndarray, mask: np.ndarray, color) -> Image.Image:
    small = np.array(Image.fromarray(mask.astype(np.uint8) * 255).resize(
        (rgb.shape[1], rgb.shape[0]), Image.NEAREST)) > 0
    out = rgb.astype(np.float32)
    out[small] = out[small] * 0.4 + np.array(color) * 0.6
    return Image.fromarray(out.astype(np.uint8))


def contact_sheet(panels: list[tuple[str, Image.Image]], path: Path) -> None:
    w, h = panels[0][1].size
    columns = min(4, len(panels))
    rows = (len(panels) + columns - 1) // columns
    sheet = Image.new("RGB", (columns * w, rows * (h + 22)), "white")
    draw = ImageDraw.Draw(sheet)
    for i, (caption, panel) in enumerate(panels):
        x, y = (i % columns) * w, (i // columns) * (h + 22)
        sheet.paste(panel, (x, y + 22))
        draw.text((x + 4, y + 4), caption, fill="black")
    sheet.save(path)


# --- Report ---
def summarize(scores, chosen, runs, models, classes) -> dict:
    summary = {}
    for class_key in classes:
        primary = evaluate.PRIMARY_METRIC[class_key]
        entries = []
        for name in models:
            if (name, class_key) not in chosen:
                continue
            t = chosen[(name, class_key)]
            rows = [r for r in scores if r["model"] == name and r["class"] == class_key
                    and r["threshold"] == t]
            keys = [k for k, v in rows[0].items() if isinstance(v, float) and k != "threshold"]
            model_runs = [r for r in runs if r["model"] == name]
            area = sum(r["area_km2"] for r in model_runs)
            seconds = sum(r["inference_seconds"] for r in model_runs)
            entries.append({
                "model": name, "label": config.MODELS[name].label, "threshold": t,
                "images": len(rows), **{k: statistics.mean(r[k] for r in rows) for k in keys},
                "seconds_per_km2": round(seconds / area, 1) if area else None,
                "peak_vram_gb": max((r.get("peak_vram_gb", 0) for r in model_runs), default=None),
                "license": config.MODELS[name].license,
            })
        entries.sort(key=lambda e: e[primary], reverse=True)
        summary[class_key] = {"primary_metric": primary, "ranking": entries}
    return summary


def write_report(out: Path, summary, stats, images, failures, has_reference, notes,
                 combined=(), combined_buildings=()) -> None:
    lines = [f"# Model comparison ({datetime.now():%Y-%m-%d %H:%M})", "",
             "Images: " + ", ".join(f"`{n}`" for n in images), ""]
    if not has_reference:
        lines += ["**No usable reference vectors, so nothing is scored.** Compare the "
                  "`compare_<class>.png` pictures and the counts below.", ""]
    lines += [f"- {n}" for n in notes] + ([""] if notes else [])
    for class_key, block in summary.items():
        if not block["ranking"]:
            continue
        p = block["primary_metric"]
        lines += [f"## {class_key}", "", f"Ranked by mean `{p}` over images with a reference.", ""]
        if class_key == "building":
            head = ["model", "thr", "instance F1", "inst. P", "inst. R", "pixel IoU", "s/km²", "VRAM GB"]
            keys = ["instance_f1", "instance_precision", "instance_recall", "pixel_iou"]
        else:
            head = ["model", "thr", "relaxed F1", "completeness", "correctness", "pixel IoU", "s/km²", "VRAM GB"]
            keys = ["relaxed_f1", "relaxed_completeness", "relaxed_correctness", "pixel_iou"]
        lines += ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
        for e in block["ranking"]:
            lines.append("| " + " | ".join([e["model"], f"{e['threshold']:.2f}",
                                            *(f"{e[k]:.3f}" for k in keys),
                                            str(e["seconds_per_km2"]), str(e["peak_vram_gb"])]) + " |")
        lines.append("")
    if combined:
        lines += ["## Combined roads (all road models in one network)", "",
                  "| image | rule | km | from base | added | relaxed F1 | completeness | correctness |",
                  "|---|---|---|---|---|---|---|---|"]
        for c in combined:
            sc = c.get("score") or {}
            cells = [f"{sc[k]:.3f}" if k in sc else "-" for k in
                     ("relaxed_f1", "relaxed_completeness", "relaxed_correctness")]
            lines.append(f"| {c['image']} | {c['rule']} | {c['road_length_km']} | {c['base_km']} | "
                         f"{c['added_km']} | " + " | ".join(cells) + " |")
        lines += ["", "The combined network is scored on a 0.5 m grid, the models on 0.3 m.", ""]
    if combined_buildings:
        lines += ["## Combined buildings", "",
                  "| image | footprints | area m² | by 3 / 2 / 1 models | left out | instance F1 | inst. P | inst. R |",
                  "|---|---|---|---|---|---|---|---|"]
        for c in combined_buildings:
            sc = c.get("score") or {}
            cells = [f"{sc[k]:.3f}" if k in sc else "-" for k in
                     ("instance_f1", "instance_precision", "instance_recall")]
            by = c["clusters_by_agreement"]
            lines.append(f"| {c['image']} | {c['buildings']} | {c['building_area_m2']} | "
                         f"{by.get(3, 0)} / {by.get(2, 0)} / {by.get(1, 0)} | {c['dropped']} | "
                         + " | ".join(cells) + " |")
        lines += ["", f"Rule: {combined_buildings[0]['rule']}.", ""]
    lines += ["## Detected features (at the threshold used for the vectors)", "",
              "| image | model | class | threshold | features |", "|---|---|---|---|---|"]
    for s in stats:
        detail = ", ".join(f"{k} {v}" for k, v in s.items()
                           if k not in ("image", "model", "class", "threshold"))
        lines.append(f"| {s['image']} | {s['model']} | {s['class']} | {s['threshold']:.2f} | {detail} |")
    lines += ["", "## Models", "", "| model | description | weights | license | notes |",
              "|---|---|---|---|---|"]
    for name, spec in config.MODELS.items():
        lines.append(f"| {name} | {spec.label} | {spec.weights} | {spec.license} | {spec.notes} |")
    if failures:
        lines += ["", "## Failed runs", ""] + [f"- {f}" for f in failures]
    lines += ["", "Thresholds were tuned on the same images they are scored on.",
              "Scores against OpenStreetMap understate precision where OSM is incomplete."]
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def promote(summary) -> Path:
    selected = {
        class_key: {k: block["ranking"][0][k] for k in ("model", "threshold", block["primary_metric"])}
        for class_key, block in summary.items() if block["ranking"]
    }
    selected["chosen_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    path = config.MODEL_DIR / "selected.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(selected, indent=2))
    return path


_steps = [0, 1]  # The last (done, total) reported, repeated by the tile progress lines.


def safe_output() -> None:
    """Print UTF-8 and never fail on a character: on Windows over SSH the default is cp1252,
    and models print progress bars with characters it cannot encode."""
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")


def report_progress(done: int, total: int, stage: str) -> None:
    """One machine-readable line; the host app reads these."""
    _steps[:] = [done, total]
    print("PROGRESS " + json.dumps({"done": done, "total": total, "stage": stage}), flush=True)


# --- Per-model outputs ---
def render_class(prob_file: Path, class_key: str, t: float, rgb: np.ndarray, folder: Path,
                 split: bool = False, water: np.ndarray | None = None) -> dict:
    """Threshold, clean and vectorise one model's result; write its vectors and overlay.
    Roads on water (`water`, from fuse.water_mask) are removed."""
    prob, valid, geo = postprocess.read_probability(prob_file)
    if class_key == "roads":
        prob = fuse.drop_water(prob, water)
    mask = postprocess.clean(class_key, (prob >= round(t * 100)) & valid, geo["gsd"], split)
    features = postprocess.vectorize(class_key, mask, geo)
    folder.mkdir(parents=True, exist_ok=True)
    postprocess.write_geojson(features, folder / f"{class_key}.geojson")
    picture = overlay(rgb, mask, config.CLASS_CONFIG[class_key].color)
    picture.save(folder / f"{class_key}_overlay.png")
    return {"t": t, "features": features, "picture": picture, "geo": geo, "shape": prob.shape,
            "stats": postprocess.summarize(class_key, features)}


class Surface:
    """Paved / unpaved labels, loaded on first use. A failure is reported, never fatal."""

    def __init__(self):
        self.classifier, self.error = None, None

    def render(self, image: Path, road: dict, rgb: np.ndarray, folder: Path) -> dict | None:
        if self.error:
            return None
        try:
            if self.classifier is None:
                self.classifier = surface.SurfaceClassifier()
            labels = self.classifier.classify(image, road["features"])
            coloured = surface.collection(road["features"], labels)
            (folder / "roads_surface.geojson").write_text(json.dumps(coloured))
            surface.write_geopackage(folder / "roads_surface.gpkg", coloured)
            picture = surface.draw(rgb, road["features"], labels, road["geo"], road["shape"])
            picture.save(folder / "roads_surface_overlay.png")
            return {"t": road["t"], "picture": picture,
                    "stats": {**surface.summarize(road["features"], labels), "gpkg": True}}
        except Exception as exc:
            self.error = f"{type(exc).__name__}: {exc}"
            print(f"  Paved/unpaved labelling failed: {self.error}", flush=True)
            return None


COMBINED_COLORS = {"base": (255, 214, 0), "added": (0, 200, 255)}


def combine_roads(image: Path, inputs: dict, ranking: list[str], rgb: np.ndarray, folder: Path,
                  ref_file: Path | None) -> dict:
    """All road models -> one network (worker/fuse.py), its GeoJSON, picture and score."""
    fused = fuse.combine(image, inputs, ranking)
    stats = fused["stats"]
    folder.mkdir(parents=True, exist_ok=True)
    postprocess.write_geojson(fused["features"], folder / "roads.geojson")
    colours = [COMBINED_COLORS["added" if f["properties"]["from"] == "added" else "base"]
               for f in fused["features"]]
    surface.draw_lines(rgb, fused["features"], colours, fused["geo"], fused["shape"]).save(
        folder / "roads_overlay.png")
    if ref_file and ref_file.exists():
        mask = fused["mask"]
        refs = evaluate.load_reference(ref_file, fused["geo"]["crs"])
        if mask.size > config.EVAL_MAX_PIXELS:
            stats["score_note"] = f"not scored: {mask.size:,} pixels on the fusion grid"
        elif len(refs) >= config.MIN_REFERENCE_FEATURES["roads"]:
            stats["score"] = evaluate.road_metrics(mask, np.ones_like(mask), refs, fused["geo"])
    stats["rule"] = fuse.describe_rule(stats)
    print(f"  Combined roads: {stats['rule']}; {stats['road_length_km']} km "
          f"({stats['base_km']} km from {stats['base']}, {stats['added_km']} km added)", flush=True)
    return fused


BUILDING_AGREE_COLORS = {3: (255, 214, 0), 2: (0, 220, 255)}  # by how many models drew it
BUILDING_AGREE_HEX = {"3": "#ffd600", "2": "#00dcff", "1": "#ff3c3c"}


def draw_polygons(rgb: np.ndarray, features: list[dict], colours: list, geo: dict,
                  grid_shape: tuple[int, int]) -> Image.Image:
    """The preview with each WGS84 polygon filled (translucent) and outlined in its colour."""
    layer = Image.new("RGBA", (rgb.shape[1], rgb.shape[0]), (0, 0, 0, 0))
    pen = ImageDraw.Draw(layer)
    scale_x, scale_y = rgb.shape[1] / grid_shape[1], rgb.shape[0] / grid_shape[0]
    inverse = ~geo["transform"]
    for feature, colour in zip(features, colours):
        geometry = shape(feature["geometry"])
        for polygon in (geometry.geoms if geometry.geom_type == "MultiPolygon" else [geometry]):
            coords = [c[:2] for c in polygon.exterior.coords]
            xs, ys = transform("EPSG:4326", geo["crs"], [c[0] for c in coords], [c[1] for c in coords])
            cols, rows = inverse * (np.asarray(xs), np.asarray(ys))
            points = list(zip((cols * scale_x).tolist(), (rows * scale_y).tolist()))
            pen.polygon(points, fill=(*colour, 110), outline=(*colour, 255))
    return Image.alpha_composite(Image.fromarray(rgb).convert("RGBA"), layer).convert("RGB")


def combine_buildings(inputs: dict, ranking: list[str], rgb: np.ndarray, folder: Path,
                      ref_file: Path | None) -> dict:
    """The BUILDING_FUSE_MODELS -> one footprint layer (worker/fuse.py): GeoJSON, GeoPackage
    that opens coloured by how many models agree, a picture and, with a reference, a score."""
    fused = fuse.combine_buildings(inputs, ranking)
    stats = fused["stats"]
    folder.mkdir(parents=True, exist_ok=True)
    features = fused["features"]
    postprocess.write_geojson(features, folder / "building.geojson")
    legend = [(str(n), f"Drawn by {n} models", BUILDING_AGREE_HEX[str(n)])
              for n in range(len(stats["models"]), config.BUILDING_FUSE_MIN_AGREE - 1, -1)]
    gpkg.write(folder / "building.gpkg", {"type": "FeatureCollection", "features": features},
               "building_combined", gpkg.categorized_qml("models_agree", legend, "fill"),
               "Combined buildings, coloured by how many models agree")
    colours = [BUILDING_AGREE_COLORS.get(f["properties"]["models_agree"], (255, 255, 255))
               for f in features]
    draw_polygons(rgb, features, colours, fused["geo"], fused["shape"]).save(folder / "building_overlay.png")
    if ref_file and ref_file.exists():
        crs, shape_ = fused["geo"]["crs"], fused["shape"]
        refs = evaluate.load_reference(ref_file, crs)
        if shape_[0] * shape_[1] > config.EVAL_MAX_PIXELS:
            stats["score_note"] = f"not scored: {shape_[0] * shape_[1]:,} pixels"
        elif len(refs) >= config.MIN_REFERENCE_FEATURES["building"]:
            mask = rasterize([(transform_geom("EPSG:4326", crs, f["geometry"]), 1) for f in features],
                             out_shape=shape_, transform=fused["geo"]["transform"], fill=0,
                             dtype="uint8").astype(bool) if features else np.zeros(shape_, bool)
            stats["score"] = evaluate.building_metrics(mask, np.ones_like(mask), refs, fused["geo"])
    print(f"  Combined buildings: {stats['buildings']} footprints from {', '.join(stats['models'])} "
          f"(drawn by 3/2/1 models: {stats['clusters_by_agreement'].get(3, 0)}/"
          f"{stats['clusters_by_agreement'].get(2, 0)}/{stats['clusters_by_agreement'].get(1, 0)}; "
          f"{stats['dropped']} drawn by one model only were left out)", flush=True)
    return fused


def announce(payload: dict) -> None:
    """A model's results are on disk: one machine-readable line for the host app."""
    print("MODEL_DONE " + json.dumps(payload), flush=True)


# --- Main ---
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--images", nargs="+", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--models", default="all")
    parser.add_argument("--classes", default=",".join(CLASSES))
    parser.add_argument("--reference", type=Path, help="folder of <stem>.<class>.geojson files")
    parser.add_argument("--fetch-osm", action="store_true", help="use OpenStreetMap as reference")
    parser.add_argument("--thresholds", default=",".join(map(str, config.EVAL_THRESHOLDS)))
    parser.add_argument("--force", action="store_true", help="re-run models that already ran")
    parser.add_argument("--promote", action="store_true", help="write models/selected.json")
    parser.add_argument("--surface", action="store_true",
                        help="label road lines paved or unpaved (SUSformer)")
    args = parser.parse_args()
    safe_output()

    classes = [c for c in args.classes.split(",") if c]
    if bad := [c for c in classes if c not in CLASSES]:
        raise SystemExit(f"Unsupported classes: {bad}. Use {CLASSES}.")
    thresholds = sorted(float(t) for t in args.thresholds.split(","))
    models = select_models(args.models, classes)
    images = find_images(args.images)
    if not images:
        raise SystemExit("No usable GeoTIFFs found")
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    ref_dir = args.reference
    total = len(images) * len(models) + 1
    done = 0
    reference_thread = None
    if args.fetch_osm:
        ref_dir = ref_dir or out / "reference"

        def download_references():
            for name, path in images.items():
                print(f"Fetching OpenStreetMap reference for {name}", flush=True)
                try:
                    reference.fetch(path, ref_dir, stem=name, classes=classes)
                except Exception as exc:
                    print(f"  No reference for {name}: {exc}", flush=True)

        # Runs while the models work; scoring waits for it, the pictures do not.
        reference_thread = threading.Thread(target=download_references, daemon=True)
        reference_thread.start()

    scores, runs, failures, probs, notes = [], [], [], {}, {}
    quick, quick_surface, rgbs, labeller = {}, {}, {}, Surface()
    waters = {}

    def water_of(name, path, class_key):
        """The image's water mask for roads, made once per image; None without a NIR band."""
        if class_key != "roads":
            return None
        if name not in waters:
            grid_shape, _, _, gsd = fuse._grid(path)
            waters[name] = fuse.water_mask(path, grid_shape, gsd)
            print("  Roads on water: " + ("no NIR band, not removed" if waters[name] is None
                  else f"removed, {waters[name].mean() * 100:.1f}% of the image is water"), flush=True)
        return waters[name]

    def preview(name, path):
        if name not in rgbs:
            rgbs[name] = preview_rgb(path)
            (out / name).mkdir(parents=True, exist_ok=True)
            Image.fromarray(rgbs[name]).save(out / name / "image.png")
        return rgbs[name]

    def show_now(name, path, model, run):
        """Write this model's vectors and pictures now, at its default threshold."""
        payload = {"image": name, "model": model, "seconds": run["inference_seconds"], "classes": {}}
        try:
            rgb, folder = preview(name, path), out / name / model
            for class_key in run["classes"]:
                if class_key not in classes:
                    continue
                report_progress(done, total, f"writing {class_key} vectors for {model}")
                result = render_class(probs[(name, model, class_key)], class_key,
                                      config.MODELS[model].threshold, rgb, folder,
                                      config.MODELS[model].split_buildings,
                                      water_of(name, path, class_key))
                quick[(name, model, class_key)] = result
                payload["classes"][class_key] = {"threshold": result["t"], **result["stats"]}
            if args.surface and (name, model, "roads") in quick:
                report_progress(done, total, f"labelling paved / unpaved for {model}")
                labelled = labeller.render(path, quick[(name, model, "roads")], rgb, folder)
                if labelled:
                    quick_surface[(name, model)] = labelled
                    payload["surface"] = labelled["stats"]
                else:
                    payload["surface_error"] = labeller.error
        except Exception as exc:  # the final pass will try again and report properly
            print(f"  Could not write {model}'s results early: {type(exc).__name__}: {exc}", flush=True)
        announce(payload)

    for name, path in images.items():
        print(f"\n=== {name}", flush=True)
        for model in models:
            report_progress(done, total, f"running {model}")
            run = run_model(model, path, out / name / model, classes, args.force)
            done += 1
            if run is None:
                failures.append(f"{model} on {name}")
                print("MODEL_FAILED " + json.dumps({"image": name, "model": model}), flush=True)
                continue
            runs.append({**run, "image": name})
            for class_key in run["classes"]:
                if class_key in classes:
                    probs[(name, model, class_key)] = predict.prob_path(out / name / model, class_key)
            show_now(name, path, model, run)
            if reference_thread is not None:
                report_progress(done, total, "waiting for the OpenStreetMap download")
                reference_thread.join()
                reference_thread = None
            for class_key in run["classes"]:
                if class_key not in classes:
                    continue
                ref_file = ref_dir and reference.reference_path(ref_dir, name, class_key)
                if not ref_file or not ref_file.exists():
                    continue
                report_progress(done, total, f"scoring {model} on {name}")
                prob, valid, geo = postprocess.read_probability(probs[(name, model, class_key)])
                if prob.size > config.EVAL_MAX_PIXELS:  # scoring needs several full-size masks
                    notes[(name, class_key)] = (
                        f"Not scored: {name} has {prob.size:,} pixels and scoring supports up to "
                        f"{config.EVAL_MAX_PIXELS:,}. Detections and pictures are still produced; "
                        f"clip the image to a smaller area to rank models.")
                    continue
                if class_key == "roads":
                    prob = fuse.drop_water(prob, water_of(name, path, class_key))
                ref_geoms = evaluate.load_reference(ref_file, geo["crs"])
                needed = config.MIN_REFERENCE_FEATURES[class_key]
                if len(ref_geoms) < needed:
                    notes[(name, class_key)] = (
                        f"Not scored: the reference has only {len(ref_geoms)} {class_key} "
                        f"features for {name}; at least {needed} are needed to rank models.")
                    continue
                for row in score_thresholds(class_key, prob, valid, geo, ref_geoms, thresholds,
                                            config.MODELS[model].split_buildings):
                    scores.append({"image": name, "model": model, "class": class_key, **row})

    chosen = pick_thresholds(scores, models, classes)
    stats = []
    report_progress(done, total, "scoring and writing vectors")
    print("\nWriting vectors and pictures", flush=True)
    surface_stats, combined_stats, combined_error = [], [], None
    building_stats, building_error, building_note = [], None, None
    for name, path in images.items():
        rgb = preview(name, path)
        for class_key in classes:
            panels = [("image", Image.fromarray(rgb))]
            for model in models:
                if (name, model, class_key) not in probs:
                    continue
                t = chosen.get((model, class_key), config.MODELS[model].threshold)
                result = quick.get((name, model, class_key))
                if result is None or result["t"] != t:  # scoring picked another threshold
                    report_progress(total - 1, total, f"writing {class_key} vectors for {model} on {name}")
                    result = quick[(name, model, class_key)] = render_class(
                        probs[(name, model, class_key)], class_key, t, rgb, out / name / model,
                        config.MODELS[model].split_buildings, water_of(name, path, class_key))
                caption = f"{model} @ {t:.2f}"
                row = next((r for r in scores if (r["image"], r["model"], r["class"], r["threshold"])
                            == (name, model, class_key, t)), None)
                if row:
                    caption += f"  {evaluate.PRIMARY_METRIC[class_key]}={row[evaluate.PRIMARY_METRIC[class_key]]:.3f}"
                panels.append((caption, result["picture"]))
                stats.append({"image": name, "model": model, "class": class_key, "threshold": t,
                              **result["stats"]})
            if len(panels) > 1:
                contact_sheet(panels, out / name / f"compare_{class_key}.png")
        built = {m: quick[(name, m, "building")] for m in config.BUILDING_FUSE_MODELS
                 if (name, m, "building") in quick}
        if "building" in classes and built:
            missing = [m for m in config.BUILDING_FUSE_MODELS if m not in built]
            if missing:  # a partial set would give a different, weaker result: say so, do not guess
                building_note = ("Combined buildings needs " + ", ".join(config.BUILDING_FUSE_MODELS)
                                 + "; missing: " + ", ".join(missing))
                print(f"  {building_note}", flush=True)
            else:
                report_progress(total - 1, total, f"combining {len(built)} building models on {name}")
                try:
                    ranking = [e["model"] for e in summarize(
                        scores, chosen, runs, models, ["building"])["building"]["ranking"]]
                    fused = combine_buildings(built, ranking, rgb, out / name / "combined",
                                              ref_dir and reference.reference_path(ref_dir, name, "building"))
                    building_stats.append({"image": name, **fused["stats"]})
                except Exception as exc:
                    building_error = f"{type(exc).__name__}: {exc}"
                    print(f"  Combining building models failed: {building_error}", flush=True)
        road_models = [m for m in models if (name, m, "roads") in probs]
        if "roads" in classes and len(road_models) >= 2:
            report_progress(total - 1, total, f"combining {len(road_models)} road models on {name}")
            try:
                ranking = [e["model"] for e in
                           summarize(scores, chosen, runs, models, ["roads"])["roads"]["ranking"]]
                inputs = {m: (probs[(name, m, "roads")], quick[(name, m, "roads")]["t"])
                          for m in road_models}
                fused = combine_roads(path, inputs, ranking, rgb, out / name / "combined",
                                      ref_dir and reference.reference_path(ref_dir, name, "roads"))
                if args.surface:
                    labelled = labeller.render(path, {**fused, "t": None}, rgb, out / name / "combined")
                    if labelled:
                        fused["stats"]["surface"] = labelled["stats"]
                combined_stats.append({"image": name, **fused["stats"]})
            except Exception as exc:
                combined_error = f"{type(exc).__name__}: {exc}"
                print(f"  Combining road models failed: {combined_error}", flush=True)
        if args.surface and "roads" in classes:
            panels = [("image", Image.fromarray(rgb))]
            for model in models:
                road = quick.get((name, model, "roads"))
                if road is None:
                    continue
                labelled = quick_surface.get((name, model))
                if labelled is None or labelled["t"] != road["t"]:
                    labelled = labeller.render(path, road, rgb, out / name / model)
                if labelled is None:
                    continue
                quick_surface[(name, model)] = labelled
                sstat = labelled["stats"]
                panels.append((f"{model}  unpaved {sstat['unpaved_km']} km, paved {sstat['paved_km']} km",
                               labelled["picture"]))
                surface_stats.append({"image": name, "model": model, **sstat})
            if len(panels) > 1:
                contact_sheet(panels, out / name / "compare_surface.png")

    if scores:
        with (out / "scores.csv").open("w", newline="") as f:
            fields = sorted({k for r in scores for k in r}, key=lambda k: (k not in
                            ("image", "model", "class", "threshold"), k))
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(scores)
    summary = summarize(scores, chosen, runs, models, classes)
    (out / "summary.json").write_text(json.dumps(
        {"summary": summary, "runs": runs, "feature_counts": stats, "failures": failures,
         "scored": bool(scores), "notes": [{"class": c, "text": t} for (_, c), t in notes.items()], "images": {n: str(p) for n, p in images.items()},
         "classes": classes, "models": models,
         "surface": surface_stats, "surface_error": labeller.error,
         "combined": combined_stats, "combined_error": combined_error,
         "combined_buildings": building_stats, "combined_buildings_error": building_error,
         "combined_buildings_note": building_note,
         "thresholds": {f"{m}/{c}": t for (m, c), t in chosen.items()}}, indent=2))
    write_report(out, summary, stats, images, failures, bool(scores), list(notes.values()),
                 combined_stats, building_stats)
    print(f"\nReport: {out / 'report.md'}")
    for class_key, block in summary.items():
        if block["ranking"]:
            best = block["ranking"][0]
            print(f"Best {class_key}: {best['model']} ({block['primary_metric']} "
                  f"{best[block['primary_metric']]:.3f} at threshold {best['threshold']:.2f})")
    report_progress(total, total, "done")
    if args.promote:
        if not scores:
            raise SystemExit("--promote needs reference vectors; nothing was scored")
        print(f"Selection written to {promote(summary)}")


if __name__ == "__main__":
    main()
