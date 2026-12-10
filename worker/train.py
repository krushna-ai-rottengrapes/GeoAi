"""Train our DINOv3 building + road model (dinov3_net.py) on hand-labelled images.

    python -m worker.train --data <folder> [--epochs 30] [--steps 200] [--batch 4]

The folder holds, per image:
    <stem>.tif               the image (any resolution; resampled to TRAIN_GSD_M)
    <stem>.area.geojson      polygons where labelling is COMPLETE: every building and road
                             inside them is drawn. Only these areas are trained on.
    <stem>.building.geojson  building footprints (optional per image)
    <stem>.roads.geojson     road centrelines (optional per image)
GeoJSON is WGS84, like the reference files that worker.compare scores against. Every
TRAIN_VAL_EVERY-th area is held back to check the model and is never trained on.

Writes TRAINED_DIR/dinov3_vistaflow/model.pt (best check score) and train_log.json; the model
then runs in worker.compare as `dinov3_vistaflow`.
"""

import argparse
import json
import math
import random
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import rasterio
from affine import Affine
from rasterio.enums import Resampling
from rasterio.features import rasterize
from rasterio.windows import Window
from scipy import ndimage
from shapely.geometry import Point
from shapely.ops import unary_union
from skimage.segmentation import find_boundaries

from worker import config, evaluate, raster


@dataclass
class Area:
    image: Path
    polygon: object  # shapely, image CRS
    buildings: list | None  # None: this image has no building labels
    roads: list | None
    held_out: bool = False
    stats: dict = field(default_factory=dict)


def find_areas(folder: Path) -> list[Area]:
    """Every labelled area in the folder, in a fixed order (so the held-out set is stable)."""
    areas = []
    for image in sorted(folder.glob("*.tif")):
        area_file = image.with_suffix(".area.geojson")
        if not area_file.exists():
            print(f"Skipping {image.name}: no {area_file.name}", flush=True)
            continue
        with rasterio.open(image) as src:
            crs = src.crs
        layers = {}
        for class_key in ("building", "roads"):
            path = image.with_suffix(f".{class_key}.geojson")
            layers[class_key] = evaluate.load_reference(path, crs) if path.exists() else None
        if layers["building"] is None and layers["roads"] is None:
            print(f"Skipping {image.name}: no building or roads labels", flush=True)
            continue
        for polygon in evaluate.load_reference(area_file, crs):
            areas.append(Area(image, polygon, layers["building"], layers["roads"]))
    for i, area in enumerate(areas):
        area.held_out = (i + 1) % config.TRAIN_VAL_EVERY == 0
    return areas


def make_targets(area: Area, transform: Affine, size: int) -> dict[str, np.ndarray]:
    """Label rasters for one tile. transform maps tile pixels to the image CRS."""
    shape_ = (size, size)
    valid = rasterize([(area.polygon, 1)], out_shape=shape_, transform=transform,
                      fill=0, dtype="uint8").astype(bool)
    out = {"valid_building": valid & (area.buildings is not None),
           "valid_roads": valid & (area.roads is not None)}

    ids = np.zeros(shape_, np.int32)
    if area.buildings:
        ids = rasterize(((g, i) for i, g in enumerate(area.buildings, 1)), out_shape=shape_,
                        transform=transform, fill=0, dtype="int32")
    building = ids > 0
    edge = find_boundaries(ids, mode="thick")
    if config.TRAIN_EDGE_PX > 1:
        edge = ndimage.binary_dilation(edge, iterations=config.TRAIN_EDGE_PX - 1)
    # Distance inside stops at each building's own outline, so touching roofs get a valley.
    inside = ndimage.distance_transform_edt(building & ~find_boundaries(ids, mode="inner"))
    outside = ndimage.distance_transform_edt(~building)
    clip = config.TRAIN_DISTANCE_CLIP_PX
    distance = np.clip(np.where(building, inside, -outside), -clip, clip) / clip

    roads = np.zeros(shape_, bool)
    if area.roads:
        pixel = abs(transform.a)  # tile pixel size in CRS units
        half = config.TRAIN_ROAD_WIDTH_M / config.TRAIN_GSD_M * pixel / 2
        lines = [g.buffer(half) for g in area.roads if not g.is_empty]
        if lines:
            roads = rasterize([(unary_union(lines), 1)], out_shape=shape_, transform=transform,
                              fill=0, dtype="uint8").astype(bool)
    out.update(building=building, edge=edge, distance=distance.astype(np.float32), roads=roads)
    return out


class TileReader:
    """Reads TRAIN_TILE_PX tiles at TRAIN_GSD_M from one image, centred on a point."""

    def __init__(self, path: Path):
        self.src = rasterio.open(path)
        self.limits = raster.stretch_limits(self.src)
        gx, gy = raster.source_gsd(self.src)
        self.scale = (config.TRAIN_GSD_M / gx, config.TRAIN_GSD_M / gy)  # source px per tile px

    def read(self, x: float, y: float, size: int) -> tuple[np.ndarray, Affine]:
        """(size, size, 3) uint8 RGB around CRS point (x, y), and the tile's transform."""
        col, row = ~self.src.transform * (x, y)
        w, h = size * self.scale[0], size * self.scale[1]
        window = Window(col - w / 2, row - h / 2, w, h)
        resampling = Resampling.average if min(self.scale) > 1 else Resampling.bilinear
        rgb = self.src.read([1, 2, 3], window=window, out_shape=(3, size, size),
                            resampling=resampling, boundless=True, fill_value=0)
        transform = self.src.window_transform(window) * Affine.scale(w / size, h / size)
        return raster.to_uint8(rgb, self.limits), transform


def random_point(polygon, rng: np.random.Generator) -> tuple[float, float]:
    x0, y0, x1, y1 = polygon.bounds
    for _ in range(1000):
        p = Point(rng.uniform(x0, x1), rng.uniform(y0, y1))
        if polygon.contains(p):
            return p.x, p.y
    c = polygon.representative_point()
    return c.x, c.y


class Tiles:
    """Random labelled tiles (train) or a fixed set of tiles (check), as model-ready arrays."""

    def __init__(self, areas: list[Area], count: int, mean, std, augment: bool, seed: int):
        self.areas, self.count, self.augment, self.seed = areas, count, augment, seed
        self.mean = np.asarray(mean, np.float32)
        self.std = np.asarray(std, np.float32)
        self.readers: dict[Path, TileReader] = {}
        weights = np.array([max(a.polygon.area, 1e-9) for a in areas])  # bigger areas more often
        self.weights = weights / weights.sum()
        self.epoch = 0

    def __len__(self) -> int:
        return self.count

    def __getitem__(self, i: int) -> dict:
        rng = np.random.default_rng((self.seed, self.epoch if self.augment else 0, i))
        size = config.TRAIN_TILE_PX
        for _ in range(20):  # prefer tiles that are mostly inside the labelled area
            area = self.areas[rng.choice(len(self.areas), p=self.weights)]
            reader = self.readers.get(area.image) or self.readers.setdefault(
                area.image, TileReader(area.image))
            rgb, transform = reader.read(*random_point(area.polygon, rng), size)
            targets = make_targets(area, transform, size)
            labelled = targets["valid_building"] | targets["valid_roads"]
            if labelled.mean() >= config.TRAIN_MIN_LABELLED:
                break
        image = ((rgb.astype(np.float32) / 255 - self.mean) / self.std).transpose(2, 0, 1)
        arrays = {"image": image, **{k: v[None].astype(np.float32) for k, v in targets.items()}}
        if self.augment:
            k, flip = int(rng.integers(4)), bool(rng.integers(2))
            for key, a in arrays.items():
                a = np.rot90(a, k, axes=(1, 2))
                arrays[key] = np.ascontiguousarray(a[:, :, ::-1] if flip else a)
        return arrays


def collate(items: list[dict]) -> dict:
    """Module-level so DataLoader workers can use it on Windows (no lambdas there)."""
    import torch

    return {k: torch.from_numpy(np.stack([d[k] for d in items])) for k in items[0]}


def batches(tiles: Tiles, batch_size: int, workers: int):
    from torch.utils.data import DataLoader

    return DataLoader(tiles, batch_size=batch_size, shuffle=False, num_workers=workers,
                      collate_fn=collate, persistent_workers=False)


def iou(logits, target, weight) -> tuple[float, float]:
    """(intersection, union) at probability 0.5, inside the labelled area."""
    pred = (logits > 0) & (weight > 0)
    target = (target > 0.5) & (weight > 0)
    return float((pred & target).sum()), float((pred | target).sum())


def check(net, tiles: Tiles, args, device) -> dict:
    """Mean loss and building / road IoU on the held-out tiles."""
    import torch

    from worker import dinov3_net

    net.eval()
    totals, n, sums = {}, 0, {"building": [0.0, 0.0], "roads": [0.0, 0.0]}
    with torch.inference_mode():
        for batch in batches(tiles, args.batch, args.workers):
            batch = {k: v.to(device) for k, v in batch.items()}
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                out = net(batch["image"])
            out = {k: v.float() for k, v in out.items()}
            total, parts = dinov3_net.loss(out, batch)
            for k, v in {"loss": float(total), **parts}.items():
                totals[k] = totals.get(k, 0.0) + v
            n += 1
            for key, logits in (("building", out["building"][:, :1]), ("roads", out["roads"])):
                inter, union = iou(logits, batch[key], batch[f"valid_{key}"])
                sums[key][0] += inter
                sums[key][1] += union
    result = {k: v / max(n, 1) for k, v in totals.items()}
    for key, (inter, union) in sums.items():
        result[f"{key}_iou"] = inter / union if union else None
    return result


def train(args, backbone=None) -> dict:
    """Train and save the best model. backbone: a loaded backbone (tests pass a tiny one)."""
    import torch

    from worker import dinov3_net

    areas = find_areas(Path(args.data))
    train_areas = [a for a in areas if not a.held_out]
    check_areas = [a for a in areas if a.held_out] or train_areas[-1:]
    if not train_areas:
        raise SystemExit(f"No labelled areas in {args.data}; see the folder layout in --help")
    if not any(a.held_out for a in areas):
        print(f"Only {len(areas)} labelled areas: fewer than {config.TRAIN_VAL_EVERY}, so the check "
              "uses a training area and its scores will look better than they are.", flush=True)
    print(f"{len(train_areas)} training areas, {len(check_areas)} held-out areas", flush=True)

    device = torch.device(args.device)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if backbone is None:
        backbone = dinov3_net.load_backbone(args.backbone)
        mean, std = dinov3_net.image_stats(args.backbone)
    else:
        mean, std = config.DINOV3_FALLBACK_MEAN, config.DINOV3_FALLBACK_STD
    layers = dinov3_net.default_layers(backbone.config.num_hidden_layers)
    net = dinov3_net.Dinov3SegNet(backbone, layers, args.channels, freeze_backbone=not args.unfreeze)
    net.to(device)

    heads = [p for n, p in net.named_parameters() if p.requires_grad and not n.startswith("backbone.")]
    groups = [{"params": heads, "lr": args.lr}]
    if args.unfreeze:
        groups.append({"params": list(net.backbone.parameters()), "lr": args.lr * 0.1})
    optimiser = torch.optim.AdamW(groups, weight_decay=1e-4)
    total_steps = args.epochs * args.steps
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimiser, lambda s: min(1.0, (s + 1) / max(1, total_steps // 20))  # warm-up, then cosine
        * 0.5 * (1 + math.cos(math.pi * min(s, total_steps) / total_steps)))

    train_tiles = Tiles(train_areas, args.steps * args.batch, mean, std, augment=True, seed=args.seed)
    check_tiles = Tiles(check_areas, args.check_tiles, mean, std, augment=False, seed=args.seed + 1)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = {"backbone": args.backbone, "layers": list(layers), "channels": args.channels,
            "frozen": not args.unfreeze, "mean": list(mean), "std": list(std),
            "gsd": config.TRAIN_GSD_M, "tile": config.TRAIN_TILE_PX, "data": str(args.data),
            "train_areas": len(train_areas), "check_areas": len(check_areas)}
    best, history = math.inf, []
    for epoch in range(1, args.epochs + 1):
        net.train()
        if not args.unfreeze:
            net.backbone.eval()
        train_tiles.epoch = epoch
        started, running = time.monotonic(), []
        for step, batch in enumerate(batches(train_tiles, args.batch, args.workers), 1):
            batch = {k: v.to(device) for k, v in batch.items()}
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                out = net(batch["image"])
            total, _ = dinov3_net.loss({k: v.float() for k, v in out.items()}, batch)
            optimiser.zero_grad(set_to_none=True)
            total.backward()
            torch.nn.utils.clip_grad_norm_([p for g in groups for p in g["params"]], 1.0)
            optimiser.step()
            schedule.step()
            running.append(float(total))
            if step % max(1, args.steps // 5) == 0:
                print(f"  epoch {epoch}/{args.epochs}: step {step}/{args.steps}, "
                      f"loss {np.mean(running[-20:]):.4f}", flush=True)
        scores = check(net, check_tiles, args, device)
        row = {"epoch": epoch, "train_loss": float(np.mean(running)), "seconds":
               round(time.monotonic() - started, 1), **{f"check_{k}": v for k, v in scores.items()}}
        history.append(row)
        fmt = lambda v: "n/a" if v is None else f"{v:.3f}"  # noqa: E731
        print(f"epoch {epoch}/{args.epochs}: train loss {row['train_loss']:.4f}, check loss "
              f"{scores['loss']:.4f}, building IoU {fmt(scores['building_iou'])}, "
              f"road IoU {fmt(scores['roads_iou'])} ({row['seconds']} s)", flush=True)
        if scores["loss"] < best:
            best = scores["loss"]
            part = out_dir / "model.pt.part"
            torch.save({"state": net.trainable_state(), "meta": {**meta, "epoch": epoch,
                                                                 "check": scores}}, part)
            part.replace(out_dir / "model.pt")
            print(f"  saved {out_dir / 'model.pt'}", flush=True)
        (out_dir / "train_log.json").write_text(json.dumps({"meta": meta, "history": history},
                                                           indent=1))
    return {"best_check_loss": best, "history": history}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", required=True, help="folder of labelled images (see above)")
    parser.add_argument("--out", default=str(config.TRAINED_DIR / "dinov3_vistaflow"))
    parser.add_argument("--backbone", default=config.DINOV3_BACKBONE)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--steps", type=int, default=200, help="batches per epoch")
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--check-tiles", type=int, default=64, help="held-out tiles per check")
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--channels", type=int, default=256, help="decoder width")
    parser.add_argument("--unfreeze", action="store_true",
                        help="also fine-tune the backbone (more labels and GPU memory needed)")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--device", default=config.DEVICE)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args(argv)


if __name__ == "__main__":
    try:
        train(parse_args())
    except KeyboardInterrupt:
        sys.exit("Stopped; the best model so far is kept.")
