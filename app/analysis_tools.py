"""Analysis tools the host gives the chat model.

GeoNeMo's skills leave staging, script execution, media reads and image comparison to the host.
These tools are those host capabilities, plus a sandbox for custom code. Every tool works inside
the conversation's workspace, and every file it writes is returned as an artifact the UI shows.
"""

from __future__ import annotations

from urllib.parse import quote

from app import change_results, config, geonemo, sandbox, skill_scripts, vision
from app.workspace import Workspace, WorkspaceError

_STR = {"type": ["string", "null"]}
_INT = {"type": ["integer", "null"]}
_NUM = {"type": ["number", "null"]}
_SEARCH = {  # Catalog search constraints shared by the discovery tools.
    "when_from": {**_STR, "description": "ISO-8601 time with zone."},
    "when_to": {**_STR, "description": "ISO-8601 time with zone."},
    "filters": {"type": ["object", "null"],
                "description": "Exact metadata filters, e.g. {\"sensor\": \"...\"}."},
}
_IMAGE = {
    "type": "object",
    "description": "A catalog record {collection, record_id}, or a workspace file {file}.",
    "properties": {"collection": _STR, "record_id": _STR,
                   "file": {**_STR, "description": "staged/<name>.tif or outputs/.../x.png"}},
    "additionalProperties": False,
}
_MEASURES = {"type": "object", "description": "name -> {value, unit, method}, e.g. "
             "{\"built_up_area\": {\"value\": 0.41, \"unit\": \"km2\", \"method\": \"...\"}}"}


def _spec(name: str, description: str, properties: dict, required: list[str]) -> dict:
    return {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object", "properties": properties, "required": required,
                       "additionalProperties": False},
    }}


SPECS = [
    _spec(
        "stage_raster",
        "Copy a catalog record's raster from GeoNeMo into this conversation's workspace. Without "
        "a window the whole file is staged (at most 256 MiB); with a pixel window only that part, "
        "which GeoNeMo may reproject: read the CRS from the summary. GeoNeMo window limits: at "
        "most 4096 px a side, 16 million source pixels and 4 million output pixels. "
        "Returns the staged path (staged/<name>.tif), its GeoNeMo provenance, a GDAL summary "
        "(CRS, pixel size, band colour interpretation, valid fraction, statistics) and "
        "fits_change_analysis. Give either a pixel window or a WGS84 bbox: the bbox is turned "
        "into each record's own pixel window, so scenes with different grids are cut to the "
        "same ground area. For change analysis stage the same bbox of both scenes with bands "
        "[1, 2, 3] (colour, no alpha).",
        {"collection": {"type": "string"}, "record_id": {"type": "string"},
         "window": {"type": ["object", "null"],
                    "description": "Pixel window: x, y is its top-left corner. To centre a window "
                                   "of width w and height h, x = (image width - w) / 2 and "
                                   "y = (image height - h) / 2. output_width/output_height "
                                   "(default: window size) resample it, e.g. a 4000 x 4000 "
                                   "window to 2000 x 2000.",
                    "properties": {"x": {"type": "integer"}, "y": {"type": "integer"},
                                   "width": {"type": "integer"}, "height": {"type": "integer"},
                                   "output_width": _INT, "output_height": _INT},
                    "additionalProperties": False},
         "bbox": {"type": ["array", "null"], "items": {"type": "number"},
                  "description": "[west, south, east, north] in WGS84, instead of a window. "
                                 "The output is resampled to GeoNeMo's limit automatically."},
         "bands": {"type": ["array", "null"], "items": {"type": "integer"},
                   "description": "1-based band numbers; default all."}},
        ["collection", "record_id"],
    ),
    _spec(
        "read_media",
        "Read values from a record's raster through GeoNeMo without staging. histogram: native "
        "value distribution per band over valid pixels (respects masks), with min, mean, max. "
        "pixel: raw band values at image column x, row y; GeoNeMo reports nodata false even "
        "outside the image, so a 0 in an alpha band means the pixel is outside the scene.",
        {"collection": {"type": "string"}, "record_id": {"type": "string"},
         "operation": {"type": "string", "enum": ["histogram", "pixel"]},
         "bands": {**_STR, "description": "Comma-separated 1-based bands, e.g. \"1,2,3\"."},
         "bins": {**_INT, "description": "2..256, default 64"}, "x": _INT, "y": _INT},
        ["collection", "record_id", "operation"],
    ),
    _spec(
        "catalog_extent",
        "GeoNeMo imagery-discovery 'extent' procedure: the overall bounding box of a collection "
        "from its authoritative summary. It is an envelope, not continuous coverage.",
        {"collection": {"type": "string"}},
        ["collection"],
    ),
    _spec(
        "catalog_overlap",
        "GeoNeMo imagery-discovery overlap procedures over the exact records a catalog search "
        "returns (up to 200). hotspots: areas where many footprints overlap (options: "
        "minimum_count, limit). aligned-sets: groups of records that cover the same area "
        "(options: set_size 2..8, minimum_coverage, minimum_iou, minimum_area_km2, "
        "rank_by \"alignment\" or \"common_area\", limit). Uses footprint envelopes, not pixels.",
        {"collection": {"type": "string"},
         "mode": {"type": "string", "enum": ["hotspots", "aligned-sets"]},
         "bbox": {"type": ["array", "null"], "items": {"type": "number"},
                  "description": "[west, south, east, north] in WGS84."},
         **_SEARCH,
         "options": {"type": ["object", "null"]}},
        ["collection", "mode"],
    ),
    _spec(
        "catalog_region_search",
        "Find records whose actual footprint overlaps a GeoJSON Polygon or MultiPolygon region "
        "(holes and parts kept, boundary contact alone does not count). Records without a valid "
        "footprint are listed as unverified, never as excluded.",
        {"collection": {"type": "string"},
         "region": {"type": "object", "description": "GeoJSON Polygon or MultiPolygon, WGS84."},
         **_SEARCH},
        ["collection", "region"],
    ),
    _spec(
        "verify_raster_overlap",
        "GeoNeMo's valid-pixel overlap check for 2..12 staged rasters on an equal-area grid: "
        "intersection and union area, IoU, coverage per raster. Proves mask overlap, not "
        "registration or cloud-free content.",
        {"files": {"type": "array", "items": {"type": "string"},
                   "description": "staged/<name>.tif paths"}},
        ["files"],
    ),
    _spec(
        "analyze_change",
        "Run GeoNeMo's change-analysis script (skill geonemo-change-analysis) on two staged rasters "
        "of different catalog records that overlap: before first, after second. The script "
        "refuses a raster above 50 million pixels or 50 million width x height x bands values; "
        "stage_raster reports fits_change_analysis for each staged file. Returns status "
        "(detected, no_material_change or indeterminate), changed area, regions, quality and the "
        "difference and change-mask images. A successful result is also stored in GeoNeMo "
        "(layer vistaflow-aoi/change-results, reported under `stored`), so it outlives this "
        "conversation. Read the skill before interpreting the result.",
        {"before": {"type": "string", "description": "staged/<name>.tif"},
         "after": {"type": "string", "description": "staged/<name>.tif"},
         "threshold": {**_NUM, "description": "0..1, default 0.2"},
         "minimum_region_pixels": _INT,
         "max_pixels": {**_INT, "description": "Analysis grid size, 10000..10000000, default "
                        "2000000. If the script reports the component safety limit, rerun with "
                        "1000000: a coarser grid merges speckle."}},
        ["before", "after"],
    ),
    _spec(
        "show_change_result",
        "Show a change result stored in GeoNeMo (layer vistaflow-aoi/change-results), from any "
        "conversation: its measures, scenes and times, with its difference and change-mask "
        "images displayed to the user. List stored results with collection_layer_read.",
        {"record_id": {"type": "string", "description": "change-<id>, the record ID."}},
        ["record_id"],
    ),
    _spec(
        "assess_measurements",
        "GeoNeMo's baseline assessment: compare new measures with the measures of earlier GKB "
        "findings (read exactly by ID). Reports mean, standard deviation, z-score and deviates, "
        "within_baseline, insufficient_baseline or incomplete_baseline. Units and methods must "
        "match to count.",
        {"current": _MEASURES,
         "history_artifact_ids": {"type": "array", "items": {"type": "string"}},
         "subject": _STR,
         "history_complete": {"type": ["boolean", "null"],
                              "description": "True only if these IDs are all the history."},
         "minimum_samples": _INT},
        ["current", "history_artifact_ids"],
    ),
    _spec(
        "render_report",
        "GeoNeMo's report renderer: deterministic Markdown and HTML of an exact saved result "
        "(a step's result.json) with evidence images. Does not re-analyse.",
        {"result": {"type": "string", "description": "outputs/<step>/result.json"},
         "title": {"type": "string"},
         "evidence": {"type": ["array", "null"], "items": {
             "type": "object", "additionalProperties": False,
             "properties": {"file": {"type": "string"}, "label": _STR}}}},
        ["result", "title"],
    ),
    _spec(
        "run_python",
        "Run Python 3.12 in an isolated sandbox with numpy, rasterio, shapely and pillow. Staged "
        "rasters are read-only at /work/staged/<name>; write results to /work/out (JSON, PNG, "
        "GeoTIFF). No network, 120 s, 2 CPUs, 2 GB. Each run starts clean and cannot see earlier "
        "outputs. The result returns stdout, the contents of small JSON/CSV/TXT outputs and all "
        "written files as artifacts. Prefer the tools above for anything they cover.",
        {"code": {"type": "string"}},
        ["code"],
    ),
    _spec(
        "look_at_images",
        "Ask a vision model about one image, or compare two images (before, after) under "
        "GeoNeMo's change-vision protocol. Interpretation only: never use it for counts, areas or "
        "measurements. For detail, stage a window first and look at that file.",
        {"images": {"type": "array", "items": _IMAGE, "minItems": 1, "maxItems": 2},
         "question": {"type": "string"}},
        ["images", "question"],
    ),
]
NAMES = frozenset(spec["function"]["name"] for spec in SPECS)
_FAILURES = (WorkspaceError, skill_scripts.ScriptError, sandbox.SandboxError,
             vision.VisionError, geonemo.GeoNemoError, change_results.StoreError)


def _search_constraints(arguments: dict) -> dict:
    return {key: arguments.get(key) for key in ("bbox", "when_from", "when_to", "filters")}


def _read_media(arguments: dict) -> dict:
    route = (f"/v1/media/records/{quote(arguments['collection'], safe='')}/"
             f"{quote(arguments['record_id'], safe='')}/{arguments['operation']}")
    keys = ("bands", "bins") if arguments["operation"] == "histogram" else ("x", "y")
    return geonemo.request("GET", route, params={key: arguments.get(key) for key in keys})


def _stage(workspace: Workspace, arguments: dict) -> dict:
    """Stage a raster and say whether GeoNeMo's change-analysis script will accept it."""
    staged = workspace.stage_raster(arguments["collection"], arguments["record_id"],
                                    arguments.get("window"), arguments.get("bands"),
                                    arguments.get("bbox"))
    raster = staged["raster"]
    pixels = raster["width"] * raster["height"]
    samples = pixels * len(raster["bands"])
    staged["fits_change_analysis"] = (pixels <= config.CHANGE_MAX_SOURCE_PIXELS
                                      and samples <= config.CHANGE_MAX_SOURCE_SAMPLES)
    if not staged["fits_change_analysis"]:
        staged["change_analysis_note"] = (
            f"{raster['width']} x {raster['height']} x {len(raster['bands'])} bands = "
            f"{samples:,} values; analyze_change accepts at most "
            f"{config.CHANGE_MAX_SOURCE_SAMPLES:,}. Stage a smaller window or fewer bands.")
    return staged


def _store_change(workspace: Workspace, result: dict) -> dict:
    """A change result as a tool result, stored in GeoNeMo's change-results layer when it
    succeeded. A storage failure is reported, but does not undo the analysis."""
    envelope = _envelope(result)
    saved = next((item["path"] for item in result.get("artifacts") or []
                  if item["path"].endswith("/result.json")), None)
    if result.get("ok") and saved:
        try:
            envelope["stored"] = change_results.store(workspace, saved)
        except (change_results.StoreError, geonemo.GeoNemoError) as exc:
            envelope["warnings"] = [*(envelope.get("warnings") or []), f"Not stored: {exc}"]
    return envelope


def _envelope(result: dict) -> dict:
    """A script envelope as a tool result: ok, status, data, warnings, error, artifacts."""
    return {key: result.get(key) for key in
            ("ok", "status", "data", "warnings", "error", "host", "artifacts")
            if result.get(key) is not None}


def execute(name: str, arguments: dict, workspace: Workspace) -> dict:
    """Run one analysis tool. Returns {ok, data | error, artifacts?}."""
    try:
        match name:
            case "stage_raster":
                return {"ok": True, "data": _stage(workspace, arguments)}
            case "read_media":
                return {"ok": True, "data": _read_media(arguments)}
            case "catalog_extent":
                return _envelope(skill_scripts.catalog_extent(workspace, arguments["collection"]))
            case "catalog_overlap":
                return _envelope(skill_scripts.catalog_overlap(
                    workspace, arguments["collection"], arguments["mode"],
                    _search_constraints(arguments), arguments.get("options") or {}))
            case "catalog_region_search":
                constraints = _search_constraints(arguments)
                constraints.pop("bbox")
                return _envelope(skill_scripts.region_search(
                    workspace, arguments["collection"], arguments["region"], constraints))
            case "verify_raster_overlap":
                return _envelope(skill_scripts.raster_overlap(workspace, arguments["files"]))
            case "analyze_change":
                return _store_change(workspace, skill_scripts.analyze_change(
                    workspace, arguments["before"], arguments["after"],
                    arguments.get("threshold"), arguments.get("minimum_region_pixels"),
                    arguments.get("max_pixels")))
            case "show_change_result":
                stored = change_results.read(arguments["record_id"])
                return {"ok": True, "data": stored["properties"], "artifacts": stored["artifacts"]}
            case "assess_measurements":
                return _envelope(skill_scripts.assess_measurements(
                    workspace, arguments["current"], arguments["history_artifact_ids"],
                    arguments.get("subject"), bool(arguments.get("history_complete")),
                    arguments.get("minimum_samples")))
            case "render_report":
                return _envelope(skill_scripts.render_report(
                    workspace, arguments["result"], arguments["title"],
                    arguments.get("evidence") or []))
            case "run_python":
                run = sandbox.run_python(workspace, arguments["code"])
                return {"ok": run["ok"], "artifacts": run["artifacts"], "data": {
                    key: run[key] for key in ("exit_code", "stdout", "stderr", "file_contents")}}
            case "look_at_images":
                return {"ok": True, "data": vision.look(
                    workspace, arguments["images"], arguments["question"])}
    except _FAILURES as exc:
        return {"ok": False, "error": str(exc)}
    raise KeyError(name)
