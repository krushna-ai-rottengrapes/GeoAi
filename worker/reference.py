"""Reference vectors from OpenStreetMap, for when hand-drawn labels do not exist yet.

    python -m worker.reference image.tif [more.tif ...] --out folder

Writes `<image stem>.building.geojson` and `<image stem>.roads.geojson` (WGS84) for each
image's extent, using the public Overpass API. OSM is often incomplete and its roads
are centrelines that may be offset from the imagery, so treat scores against it as a
rough guide; hand-labelled references are better. OSM data is ODbL-licensed.
"""

import argparse
import hashlib
import json
import shutil
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import rasterio
from rasterio.warp import transform_bounds

OVERPASS_URLS = (  # tried in turn; public servers are often busy or down
    "https://overpass-api.de/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
)
REQUEST_TIMEOUT_S = 60  # One request; a busy server is skipped instead of waited for.
DEADLINE_S = 240  # All tries for one image. After this the comparison runs unscored.
ROUNDS = 2  # Passes over the server list.
USER_AGENT = "geotiff-benchmark/1.0"
CACHE_DIR = Path(__file__).resolve().parent.parent / "osm_cache"  # Reused across comparisons.
ROAD_TYPES = (
    "motorway|trunk|primary|secondary|tertiary|unclassified|residential|living_street|"
    "service|track|road|motorway_link|trunk_link|primary_link|secondary_link|tertiary_link"
)


def reference_path(folder: Path, stem: str, class_key: str) -> Path:
    return folder / f"{stem}.{class_key}.geojson"


def image_bounds(path: Path) -> tuple[float, float, float, float]:
    """(south, west, north, east) in WGS84."""
    with rasterio.open(path) as src:
        west, south, east, north = transform_bounds(src.crs, "EPSG:4326", *src.bounds)
    return south, west, north, east


def _query(body: str, deadline: float) -> list[dict]:
    """POST one Overpass query, moving to the next server on any failure."""
    data = urllib.parse.urlencode({"data": body}).encode()
    error = None
    for round_ in range(ROUNDS):
        for url in OVERPASS_URLS:
            left = deadline - time.monotonic()
            if left < 5:
                raise RuntimeError(f"OpenStreetMap download gave up after {DEADLINE_S} s: {error}")
            request = urllib.request.Request(url, data=data, headers={"User-Agent": USER_AGENT})
            try:
                with urllib.request.urlopen(request, timeout=min(REQUEST_TIMEOUT_S, left)) as response:
                    return json.load(response)["elements"]
            except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError, KeyError) as exc:
                error = exc
                print(f"  Overpass {url} failed (round {round_ + 1}): {exc}", flush=True)
        time.sleep(min(10, max(0, deadline - time.monotonic() - 5)))
    raise RuntimeError(f"OpenStreetMap download failed on every server: {error}")


def _ring(way: dict) -> list[list[float]]:
    return [[p["lon"], p["lat"]] for p in way.get("geometry", [])]


def _query_body(bbox, classes) -> str:
    s, w, n, e = bbox
    box = f"({s},{w},{n},{e})"
    parts = []
    if "building" in classes:
        parts += [f'way["building"]{box};', f'relation["building"]["type"="multipolygon"]{box};']
    if "roads" in classes:
        parts.append(f'way["highway"~"^({ROAD_TYPES})$"]{box};')
    timeout = REQUEST_TIMEOUT_S - 10
    return f'[out:json][timeout:{timeout}];({"".join(parts)});out geom;'


def building_features(elements: list[dict]) -> list[dict]:
    features = []
    for el in elements:
        if "building" not in el.get("tags", {}):
            continue
        rings = [_ring(el)] if el["type"] == "way" else [
            _ring(m) for m in el.get("members", []) if m.get("role") == "outer"]
        for ring in rings:
            if len(ring) >= 4 and ring[0] == ring[-1]:  # closed outlines only
                features.append({"type": "Feature", "geometry": {"type": "Polygon", "coordinates": [ring]},
                                 "properties": {"osm_id": el["id"]}})
    return features


def road_features(elements: list[dict]) -> list[dict]:
    kinds = set(ROAD_TYPES.split("|"))
    return [{"type": "Feature", "geometry": {"type": "LineString", "coordinates": _ring(el)},
             "properties": {"osm_id": el["id"], "highway": el["tags"]["highway"]}}
            for el in elements
            if el["type"] == "way" and el.get("tags", {}).get("highway") in kinds
            and len(el.get("geometry", [])) >= 2]


def _cache_path(bbox, class_key: str) -> Path:
    key = hashlib.sha1(json.dumps([[round(v, 6) for v in bbox], class_key, ROAD_TYPES])
                       .encode()).hexdigest()[:16]
    return CACHE_DIR / f"{key}.{class_key}.geojson"


def fetch(image: Path, folder: Path, stem: str | None = None, classes=("building", "roads"),
          overwrite: bool = False) -> dict[str, Path]:
    """One Overpass request for all missing classes, cached per image extent."""
    folder.mkdir(parents=True, exist_ok=True)
    stem = stem or image.stem
    bbox = image_bounds(image)
    written, missing = {}, []
    for class_key in classes:
        path, cached = reference_path(folder, stem, class_key), _cache_path(bbox, class_key)
        if not overwrite and not path.exists() and cached.exists():
            shutil.copyfile(cached, path)
            print(f"  OSM {class_key}: reused the saved download", flush=True)
        if path.exists() and not overwrite:
            written[class_key] = path
        else:
            missing.append(class_key)
    if not missing:
        return written

    elements = _query(_query_body(bbox, missing), time.monotonic() + DEADLINE_S)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    for class_key in missing:
        features = building_features(elements) if class_key == "building" else road_features(elements)
        collection = {"type": "FeatureCollection", "features": features,
                      "properties": {"source": "OpenStreetMap (ODbL)", "bbox_swne": bbox}}
        path = reference_path(folder, stem, class_key)
        path.write_text(json.dumps(collection))
        shutil.copyfile(path, _cache_path(bbox, class_key))
        print(f"  OSM {class_key}: {len(features)} features -> {path}", flush=True)
        written[class_key] = path
    return written


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("images", nargs="+", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    for image in args.images:
        fetch(image, args.out, overwrite=args.overwrite)


if __name__ == "__main__":
    main()
