"""Paved / unpaved labels for road lines, from the imagery along each line.

Uses SUSformer (GIScience/Road-surface-classification-for-FAIR): it does not find roads,
it looks at 15 m patches cut along a road line you give it and decides paved or unpaved.
Patch placement follows the authors' own code (patch_corners / read_patch). The weights
are covered by the DINOv3 License (worker/config.py, SURFACE_*).
"""

import math
from pathlib import Path

import numpy as np
import rasterio
from PIL import Image, ImageDraw
from rasterio.warp import transform, transform_geom
from rasterio.windows import Window
from shapely.geometry import shape

from worker import config, gpkg, raster

CLASS_NAMES = ("unpaved", "paved")  # Output order of the model.


def _utm(lon: float, lat: float) -> str:
    zone = int((lon + 180) // 6) % 60 + 1
    return f"EPSG:{(32600 if lat >= 0 else 32700) + zone}"


def _corners(x: float, y: float, bearing_deg: float, size_m: float) -> np.ndarray:
    """Square patch with the road running up it. Order: top left, bottom left, bottom right, top right."""
    theta = math.radians(bearing_deg)
    ahead = np.array([math.cos(theta), math.sin(theta)]) * size_m / 2
    right = np.array([math.sin(theta), -math.cos(theta)]) * size_m / 2
    centre = np.array([x, y])
    return np.array([centre + ahead - right, centre - ahead - right,
                     centre - ahead + right, centre + ahead + right])


def _bearing(line, distance: float) -> float:
    eps = min(1.0, line.length / 4)
    a, b = line.interpolate(max(distance - eps, 0.0)), line.interpolate(min(distance + eps, line.length))
    return math.degrees(math.atan2(b.y - a.y, b.x - a.x))


def _blank(image: Image.Image) -> float:
    """Share of near-black or near-white pixels: off-image fill rather than ground."""
    pixels = np.asarray(image)
    tol = 1
    return float(((pixels >= 255 - tol).all(-1) | (pixels <= tol).all(-1)).mean())


class SurfaceClassifier:
    def __init__(self):
        import onnxruntime as ort
        import torch  # noqa: F401  (loads the CUDA libraries ONNX Runtime needs)

        from worker.models import fetch

        if hasattr(ort, "preload_dlls"):
            ort.preload_dlls()
        path = fetch("susformer") / "dinov3s_road_surface.onnx"
        self.session = ort.InferenceSession(
            str(path), providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name

    def _patches(self, src, limits, line, crs: str) -> list[Image.Image]:
        length = line.length
        n = int(min(max(length // config.SURFACE_METERS_PER_PATCH, config.SURFACE_MIN_PATCHES),
                    config.SURFACE_MAX_PATCHES))
        margin = length * config.SURFACE_END_MARGIN
        patches = []
        for k in range(n):
            distance = margin + (length - 2 * margin) * (k + 0.5) / n
            point = line.interpolate(distance)
            corners = _corners(point.x, point.y, _bearing(line, distance), config.SURFACE_PATCH_M)
            xs, ys = transform(crs, src.crs, corners[:, 0].tolist(), corners[:, 1].tolist())
            cols, rows = ~src.transform * (np.asarray(xs), np.asarray(ys))
            pad = 2  # pixels either side, so resampling has real data at the edge
            col0, row0 = math.floor(cols.min()) - pad, math.floor(rows.min()) - pad
            width, height = math.ceil(cols.max()) + pad - col0, math.ceil(rows.max()) + pad - row0
            data = src.read([1, 2, 3], window=Window(col0, row0, width, height),
                            boundless=True, fill_value=0)
            quad = np.column_stack([cols - col0, rows - row0]).ravel().tolist()
            size = config.SURFACE_PATCH_PX
            patch = Image.fromarray(raster.to_uint8(data, limits)).transform(
                (size, size), Image.QUAD, quad, Image.BILINEAR)
            if _blank(patch) <= config.SURFACE_MAX_NODATA:
                patches.append(patch)
        return patches

    def classify(self, image: Path, features: list[dict]) -> list[dict]:
        """One result per line: surface, p_unpaved and how many patches were used."""
        results = []
        with rasterio.open(image) as src:
            limits = raster.stretch_limits(src)
            for feature in features:
                results.append(self._one(src, limits, feature["geometry"]))
        return results

    def _one(self, src, limits, geometry: dict) -> dict:
        unknown = {"surface": "unknown", "p_unpaved": None, "patches": 0}
        lon, lat = geometry["coordinates"][0][:2]
        crs = _utm(lon, lat)
        line = shape(transform_geom("EPSG:4326", crs, geometry))
        if line.length < 1:
            return unknown
        patches = self._patches(src, limits, line, crs)
        if not patches:
            return unknown
        batch = np.stack([np.asarray(p, np.float32) / 255 for p in patches]).transpose(0, 3, 1, 2)
        logits = self.session.run(None, {self.input_name: batch})[0].reshape(-1, len(CLASS_NAMES))[0]
        odds = np.exp(logits - logits.max())
        p_unpaved = float(odds[0] / odds.sum())
        return {"surface": CLASS_NAMES[0] if p_unpaved >= 0.5 else CLASS_NAMES[1],
                "p_unpaved": round(p_unpaved, 3), "patches": len(patches)}


# --- Output ---
def collection(features: list[dict], labels: list[dict]) -> dict:
    """Road lines with a `surface` property and a stroke colour, in one GeoJSON."""
    out = []
    for feature, label in zip(features, labels):
        properties = {**feature["properties"], **label,
                      "stroke": config.SURFACE_COLORS[label["surface"]],
                      "stroke-width": 3, "stroke-opacity": 1}
        out.append({**feature, "properties": properties})
    return {"type": "FeatureCollection", "features": out,
            "properties": {"legend": config.SURFACE_COLORS,
                           "model": "SUSformer (DINOv3 ViT-S/16), paved vs unpaved"}}


def write_geopackage(path: Path, collection: dict, layer: str = "roads_surface") -> None:
    """The coloured road lines as a GeoPackage; QGIS shows unpaved / paved / unknown in colour."""
    qml = gpkg.categorized_qml(
        "surface", [(v, v.capitalize(), c) for v, c in config.SURFACE_COLORS.items()], "line")
    gpkg.write(path, collection, layer, qml, "Paved / unpaved colours")


def summarize(features: list[dict], labels: list[dict]) -> dict:
    km = {"unpaved": 0.0, "paved": 0.0, "unknown": 0.0}
    for feature, label in zip(features, labels):
        km[label["surface"]] += feature["properties"]["length_m"] / 1000
    return {"surface_lines": len(features),
            **{f"{name}_km": round(value, 3) for name, value in km.items()}}


def draw(rgb: np.ndarray, features: list[dict], labels: list[dict], geo: dict,
         grid_shape: tuple[int, int]) -> Image.Image:
    """The preview image with each road line in its surface colour."""
    return draw_lines(rgb, features, [config.SURFACE_COLORS[l["surface"]] for l in labels],
                      geo, grid_shape)


def draw_lines(rgb: np.ndarray, features: list[dict], colours: list, geo: dict,
               grid_shape: tuple[int, int]) -> Image.Image:
    """Draw WGS84 lines on a preview of a raster whose grid is geo / grid_shape."""
    picture = Image.fromarray(rgb).convert("RGB")
    pen = ImageDraw.Draw(picture)
    scale_x, scale_y = rgb.shape[1] / grid_shape[1], rgb.shape[0] / grid_shape[0]
    inverse = ~geo["transform"]
    for feature, colour in zip(features, colours):
        coords = feature["geometry"]["coordinates"]
        xs, ys = transform("EPSG:4326", geo["crs"], [c[0] for c in coords], [c[1] for c in coords])
        cols, rows = inverse * (np.asarray(xs), np.asarray(ys))
        points = list(zip((cols * scale_x).tolist(), (rows * scale_y).tolist()))
        pen.line(points, fill=colour, width=3)
    return picture
