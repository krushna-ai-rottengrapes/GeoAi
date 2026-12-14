"""Per-conversation analysis workspaces.

A workspace holds rasters staged from GeoNeMo's media service and the outputs of analysis
steps. Every staged file is recorded with its exact GeoNeMo provenance, so tools that need
that provenance (the change-analysis script, findings) take it from here, never from the model.

    data/workspaces/<conversation_id>/
        staged/<name>.tif         rasters fetched from GeoNeMo
        staged/manifest.json      provenance per staged file
        outputs/<step>/...        files written by one analysis step
"""

from __future__ import annotations

import hashlib
import json
import mimetypes
import re
import uuid
from pathlib import Path, PurePosixPath
from urllib.parse import quote

import rasterio
from rasterio.enums import Resampling
from rasterio.errors import RasterioIOError, WindowError
from rasterio.warp import transform_bounds
from rasterio.windows import Window, from_bounds

from app import config, geonemo

CONVERSATION_ID = re.compile(r"^[0-9a-f]{32}$")
SAFE_NAME = re.compile(r"[^A-Za-z0-9._-]+")
DEFAULT_ASSET_ID = "source"  # GeoNeMo's id for a record's single source file (no manifest).
SUMMARY_SAMPLE_PX = 1024  # Longest side read for the raster summary's statistics.


class WorkspaceError(ValueError):
    """A request the workspace cannot satisfy; the message is safe to show the model."""


class Workspace:
    def __init__(self, conversation_id: str):
        if not CONVERSATION_ID.fullmatch(conversation_id or ""):
            raise WorkspaceError("conversation_id must be 32 lowercase hex characters")
        self.id = conversation_id
        self.root = config.WORKSPACES_DIR / conversation_id
        self.staged = self.root / "staged"
        self.outputs = self.root / "outputs"

    # --- provenance ---
    @property
    def _manifest_path(self) -> Path:
        return self.staged / "manifest.json"

    def manifest(self) -> dict[str, dict]:
        if not self._manifest_path.exists():
            return {}
        return json.loads(self._manifest_path.read_text(encoding="utf-8"))

    def staged_entry(self, name: str) -> dict:
        entry = self.manifest().get(name)
        if entry is None:
            raise WorkspaceError(f"{name} is not staged; call stage_raster first")
        return entry

    # --- staging ---
    def stage_raster(self, collection: str, record_id: str, window: dict | None = None,
                     bands: list[int] | None = None, bbox: list[float] | None = None) -> dict:
        """Fetch a record's raster into staged/: the whole file, a pixel window, or the window
        covering a WGS84 bbox (so scenes of different grids are cut to the same ground area)."""
        if window and bbox:
            raise WorkspaceError("give a pixel window or a bbox, not both")
        base = f"/v1/media/records/{quote(collection, safe='')}/{quote(record_id, safe='')}"
        inspection = geonemo.request("GET", f"{base}/inspect")
        georeferencing = inspection.get("georeferencing") or {}
        if georeferencing.get("status") != "supported":
            raise WorkspaceError(
                f"{record_id} has no supported georeferencing: {georeferencing.get('reason')}"
            )
        if bbox:
            window = _bbox_window(f"{base}/download", bbox)
        params: dict = {}
        if window:
            params = _window_params(window)
            route = f"{base}/georeferenced-window"
            suffix = "_w{x}_{y}_{width}x{height}_o{output_width}x{output_height}".format(**params)
        elif (inspection.get("byte_size") or 0) <= config.STAGE_MAX_BYTES:
            route, suffix = f"{base}/download", ""
        else:
            raise WorkspaceError(
                f"{record_id} is {inspection['byte_size']} bytes; stage a window instead "
                f"(at most {config.STAGE_WINDOW_MAX_PX} px a side)"
            )
        if bands:
            params["bands"] = ",".join(str(int(band)) for band in bands)

        self.staged.mkdir(parents=True, exist_ok=True)
        name = f"{SAFE_NAME.sub('_', record_id)[:64]}{suffix}.tif"
        target = self.staged / name
        digest = _download(route, params, target)
        entry = {
            "collection": collection,
            "record_id": record_id,
            "asset_id": inspection.get("selected_asset_id") or DEFAULT_ASSET_ID,
            "media_contract_version": inspection["contract_version"],
            "media_type": "image/tiff",
            "media_role": "source",
            "georeferencing_method": georeferencing["method"],
            "window": params or None,
            "sha256": digest,
            "bytes": target.stat().st_size,
        }
        manifest = self.manifest()
        manifest[name] = entry
        self._manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        return {"file": f"staged/{name}", **entry, "raster": describe_raster(target)}

    # --- outputs ---
    def new_output_dir(self, step: str) -> tuple[Path, str]:
        """An empty directory for one step's outputs, and its path relative to the root."""
        relative = f"outputs/{step}-{uuid.uuid4().hex[:8]}"
        path = self.root / relative
        path.mkdir(parents=True)  # Also creates the workspace on first use.
        return path, relative

    def save_json(self, step: str, data: dict) -> list[dict]:
        """Save a host-assembled result envelope as a step's result.json; returns its artifact."""
        directory, relative = self.new_output_dir(step)
        (directory / "result.json").write_text(json.dumps(data, indent=2), encoding="utf-8")
        return self.artifacts(relative)

    def artifacts(self, relative_dir: str) -> list[dict]:
        """The files a step wrote, as references the UI and the model can use."""
        directory = self.resolve(relative_dir)
        return [
            {
                "path": item.relative_to(self.root).as_posix(),
                "media_type": mimetypes.guess_type(item.name)[0] or "application/octet-stream",
                "bytes": item.stat().st_size,
                "url": f"/api/workspaces/{self.id}/files/{item.relative_to(self.root).as_posix()}",
            }
            for item in sorted(directory.rglob("*"))
            if item.is_file()
        ]

    def resolve(self, relative: str) -> Path:
        """A path inside this workspace; rejects anything that escapes it."""
        parts = PurePosixPath(relative).parts
        if not parts or PurePosixPath(relative).is_absolute() or ".." in parts:
            raise WorkspaceError(f"{relative} is not a workspace path")
        path = (self.root / Path(*parts)).resolve()
        if not path.is_relative_to(self.root.resolve()) or not path.exists():
            raise WorkspaceError(f"{relative} does not exist in this workspace")
        return path


def describe_raster(path: Path) -> dict:
    """Band layout and validity of a raster, from GDAL itself rather than from guesses.

    Validity uses GDAL's dataset mask, so alpha bands, nodata values and internal masks all count.
    Statistics are computed over valid pixels of a sample at most SUMMARY_SAMPLE_PX a side.
    """
    with rasterio.open(path) as src:
        scale = min(1.0, SUMMARY_SAMPLE_PX / max(src.width, src.height))
        shape = (max(1, round(src.height * scale)), max(1, round(src.width * scale)))
        valid = src.dataset_mask(out_shape=shape, resampling=Resampling.nearest) > 0
        bands = []
        for index, interpretation in zip(src.indexes, src.colorinterp, strict=True):
            values = src.read(index, out_shape=shape, resampling=Resampling.nearest)[valid]
            band = {"band": index, "color_interpretation": interpretation.name,
                    "dtype": src.dtypes[index - 1], "nodata": src.nodatavals[index - 1],
                    "mask_flags": [flag.name for flag in src.mask_flag_enums[index - 1]]}
            if values.size:
                band.update(min=float(values.min()), mean=round(float(values.mean()), 3),
                            max=float(values.max()))
            bands.append(band)
        crs = src.crs
        return {
            "crs": crs.to_string() if crs else None,
            "pixel_size": [abs(src.res[0]), abs(src.res[1])],
            "pixel_size_units": None if crs is None else "degree" if crs.is_geographic
            else crs.linear_units,
            "width": src.width, "height": src.height, "bounds": list(src.bounds),
            "valid_fraction": round(float(valid.mean()), 4), "sampled": scale < 1, "bands": bands,
        }


def _bbox_window(download_route: str, bbox: list[float]) -> dict:
    """The pixel window of a record covering a WGS84 bbox, from the source's own geotransform.

    GDAL reads only the GeoTIFF header, with HTTP range requests on GeoNeMo's download route.
    """
    url, headers = geonemo.http_source(download_route)
    gdal = {"GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR", "CPL_VSIL_CURL_USE_HEAD": "NO",
            "GDAL_HTTP_HEADERS": "\r\n".join(f"{key}: {value}" for key, value in headers.items())}
    try:
        with rasterio.Env(**gdal), rasterio.open(f"/vsicurl/{url}") as src:
            return window_covering(src, bbox)
    except RasterioIOError as exc:
        raise WorkspaceError(f"could not read the raster's georeferencing: {exc}") from exc


def window_covering(src: rasterio.DatasetReader, bbox: list[float]) -> dict:
    """The pixel window of `src` covering a WGS84 bbox, with an output size within GeoNeMo's
    output limit (same aspect ratio)."""
    try:
        west, south, east, north = (float(value) for value in bbox)
    except (TypeError, ValueError) as exc:
        raise WorkspaceError("bbox must be [west, south, east, north] in WGS84") from exc
    if not (-180 <= west < east <= 180 and -90 <= south < north <= 90):
        raise WorkspaceError("bbox must be [west, south, east, north] in WGS84 with west < east "
                             "and south < north")
    if src.crs is None:
        raise WorkspaceError("the raster has no CRS to place the bbox in")
    bounds = transform_bounds("EPSG:4326", src.crs, west, south, east, north, densify_pts=21)
    covered = from_bounds(*bounds, transform=src.transform).round_offsets(
        op="floor").round_lengths(op="ceil")
    try:
        window = covered.intersection(Window(0, 0, src.width, src.height))
    except WindowError as exc:
        raise WorkspaceError("the bbox does not overlap this raster") from exc
    width, height = int(window.width), int(window.height)
    if min(width, height) < 1:
        raise WorkspaceError("the bbox does not overlap this raster")
    if (max(width, height) > config.STAGE_WINDOW_MAX_PX
            or width * height > config.STAGE_WINDOW_MAX_SOURCE_PIXELS):
        raise WorkspaceError(
            f"the bbox covers {width} x {height} px of this raster; GeoNeMo serves at most "
            f"{config.STAGE_WINDOW_MAX_PX} px a side and "
            f"{config.STAGE_WINDOW_MAX_SOURCE_PIXELS:,} pixels per window: use a smaller bbox")
    scale = min(1.0, (config.STAGE_WINDOW_MAX_OUTPUT_PIXELS / (width * height)) ** 0.5)
    return {"x": int(window.col_off), "y": int(window.row_off), "width": width, "height": height,
            "output_width": max(1, int(width * scale)), "output_height": max(1, int(height * scale))}


def _window_params(window: dict) -> dict:
    limit = config.STAGE_WINDOW_MAX_PX
    try:
        params = {key: int(window[key]) for key in ("x", "y", "width", "height")}
    except (KeyError, TypeError, ValueError) as exc:
        raise WorkspaceError("window needs integer x, y, width and height (pixels)") from exc
    # Output size defaults to the window size; a smaller one resamples (an overview).
    params["output_width"] = int(window.get("output_width") or params["width"])
    params["output_height"] = int(window.get("output_height") or params["height"])
    sizes = (params["width"], params["height"], params["output_width"], params["output_height"])
    if min(params["x"], params["y"]) < 0 or not all(1 <= size <= limit for size in sizes):
        raise WorkspaceError(f"window must start at x, y >= 0 and be 1..{limit} px a side")
    if params["width"] * params["height"] > config.STAGE_WINDOW_MAX_SOURCE_PIXELS:
        raise WorkspaceError(f"window covers more than {config.STAGE_WINDOW_MAX_SOURCE_PIXELS:,} "
                             "source pixels (e.g. 4000 x 4000 is the largest square)")
    if params["output_width"] * params["output_height"] > config.STAGE_WINDOW_MAX_OUTPUT_PIXELS:
        raise WorkspaceError(f"output exceeds {config.STAGE_WINDOW_MAX_OUTPUT_PIXELS:,} pixels; "
                             "set output_width/output_height (e.g. 2000 x 2000) to resample")
    return params


def _download(route: str, params: dict, target: Path) -> str:
    """Stream a GeoNeMo media response to `target`; returns its SHA-256."""
    response, client = geonemo.open_stream(route, params)
    digest, size = hashlib.sha256(), 0
    partial = target.with_suffix(".part")
    try:
        with partial.open("wb") as out:
            for chunk in response.iter_bytes():
                size += len(chunk)
                if size > config.STAGE_MAX_BYTES:
                    raise WorkspaceError("staged raster exceeds the 256 MiB limit; use a window")
                digest.update(chunk)
                out.write(chunk)
        partial.replace(target)
    finally:
        partial.unlink(missing_ok=True)
        response.close()
        client.close()
    return digest.hexdigest()
