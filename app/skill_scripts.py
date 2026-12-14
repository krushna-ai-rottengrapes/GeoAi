"""GeoNeMo's reviewed skill scripts, run as host capabilities.

GeoNeMo's skills ship deterministic, offline scripts and leave it to the host to build their
inputs from authoritative sources and to run them. Each function below is one such capability:
it gathers the input from GeoNeMo (catalog search, staging records, exact GKB reads, saved
results), never from values the model typed, and runs the pinned script with
`uv run --locked --script`, so dependencies are exactly those GeoNeMo locked.

Every run's result envelope is saved as `result.json` in its step directory, so a later step
(a report) can use the exact result instead of the conversation's memory of it.
"""

from __future__ import annotations

import json
import mimetypes
import shutil
import subprocess
from dataclasses import dataclass
from urllib.parse import quote

from app import config, geonemo
from app.workspace import Workspace, WorkspaceError

OVERLAP_MAX_RECORDS = 200  # analyze_bbox_overlap.py accepts 2..200 records.
REGION_PAGE = 50  # select_region_footprints.py accepts at most 50 records per call.
REGION_MAX_PAGES = 10
PROVENANCE_KEYS = ("collection", "record_id", "asset_id", "media_contract_version",
                   "media_type", "media_role", "georeferencing_method")


class ScriptError(RuntimeError):
    """The script could not run or returned no result envelope."""


@dataclass(frozen=True)
class Script:
    skill: str
    file: str
    commands: frozenset[str]
    staging: bool = False  # Takes --staging-dir (the workspace root).
    output: bool = False  # Takes --output-dir (an empty step directory).


SCRIPTS = {
    "analyze_change": Script("geonemo-change-analysis", "analyze_change.py",
                             frozenset({"analyze"}), staging=True, output=True),
    "bbox_overlap": Script("geonemo-imagery-discovery", "analyze_bbox_overlap.py",
                           frozenset({"extent", "hotspots", "aligned-sets"})),
    "region_footprints": Script("geonemo-imagery-discovery", "select_region_footprints.py",
                                frozenset({"bounds", "select"})),
    "raster_overlap": Script("geonemo-imagery-discovery", "verify_raster_overlap.py",
                             frozenset({"verify"}), staging=True),
    "assess_measurements": Script("geonemo-gkb-publish", "assess_measurements.py",
                                  frozenset({"assess"})),
    "render_report": Script("geonemo-report-generation", "render_report.py",
                            frozenset({"render"}), staging=True, output=True),
}


def run(name: str, command: str, payload: dict, workspace: Workspace,
        record: bool = True) -> dict:
    """Run one allowlisted script. With `record`, save its envelope and return its files."""
    script = SCRIPTS[name]
    if command not in script.commands:
        raise ScriptError(f"{script.file} has no command {command}")
    uv = shutil.which(config.UV_BIN)
    if uv is None:
        raise ScriptError(f"{config.UV_BIN} is not installed on the backend host")
    path = config.GEONEMO_SKILLS_DIR / script.skill / "scripts" / script.file
    arguments = [uv, "run", "--quiet", "--locked", "--script", str(path), command]
    if script.staging:
        arguments += ["--staging-dir", str(workspace.root)]
    output_dir = output = None
    if record or script.output:
        output_dir, output = workspace.new_output_dir(name.replace("_", "-"))
    if script.output:
        arguments += ["--output-dir", output]
    try:
        completed = subprocess.run(arguments, input=json.dumps(payload).encode(),
                                   capture_output=True, timeout=config.SKILL_SCRIPT_TIMEOUT_S,
                                   check=False)
    except subprocess.TimeoutExpired as exc:
        raise ScriptError(f"{script.file} did not finish in "
                          f"{config.SKILL_SCRIPT_TIMEOUT_S:.0f} s") from exc
    lines = completed.stdout.decode(errors="replace").strip().splitlines()
    try:
        envelope = json.loads(lines[-1])
    except (IndexError, json.JSONDecodeError) as exc:
        detail = completed.stderr.decode(errors="replace").strip()[-500:]
        raise ScriptError(f"{script.file} returned no result envelope: {detail}") from exc
    if output_dir is None:
        return envelope
    (output_dir / "result.json").write_text(json.dumps(envelope, indent=2), encoding="utf-8")
    return {**envelope, "artifacts": workspace.artifacts(output)}


# --- Change and raster overlap: inputs from the staging records ---
def _staged_source(workspace: Workspace, name: str) -> dict:
    file = name.removeprefix("staged/")
    entry = workspace.staged_entry(file)
    return {**{key: entry[key] for key in PROVENANCE_KEYS}, "file": f"staged/{file}"}


def analyze_change(workspace: Workspace, before: str, after: str, threshold: float | None = None,
                   minimum_region_pixels: int | None = None,
                   max_pixels: int | None = None) -> dict:
    payload: dict = {"before": _staged_source(workspace, before),
                     "after": _staged_source(workspace, after)}
    if all(payload["before"][key] == payload["after"][key] for key in ("collection", "record_id")):
        raise WorkspaceError("before and after must be different catalog records")
    options = {"threshold": threshold, "minimum_region_pixels": minimum_region_pixels,
               "max_pixels": max_pixels}
    payload.update({key: value for key, value in options.items() if value is not None})
    return run("analyze_change", "analyze", payload, workspace)


def raster_overlap(workspace: Workspace, files: list[str]) -> dict:
    """Valid-pixel overlap of 2..12 staged rasters on an equal-area grid."""
    return run("raster_overlap", "verify",
               {"rasters": [_staged_source(workspace, name) for name in files]}, workspace)


# --- Catalog discovery: inputs from authoritative catalog reads ---
def _search(collection: str, constraints: dict, limit: int, cursor: str | None = None) -> dict:
    body = {"collection": collection, "limit": limit,
            **{k: v for k, v in constraints.items() if v is not None}}
    if cursor is not None:
        body["cursor"] = cursor
    return geonemo.request("POST", "/v1/catalog/search", json_body=body) or {}


def catalog_extent(workspace: Workspace, collection: str) -> dict:
    stats = geonemo.request("GET", f"/v1/catalog/collections/{quote(collection, safe='')}/stats")
    if not stats.get("bounds"):
        raise WorkspaceError(f"{collection} has no records with footprints")
    return run("bbox_overlap", "extent", {"collection": collection,
                                          "record_count": stats["record_count"],
                                          "bounds": stats["bounds"]}, workspace)


def catalog_overlap(workspace: Workspace, collection: str, mode: str, constraints: dict,
                    options: dict) -> dict:
    """`hotspots` or `aligned-sets` over the exact records a catalog search returns."""
    page = _search(collection, constraints, OVERLAP_MAX_RECORDS)
    records, without_footprint = [], []
    for item in page.get("items", []):
        if not item.get("geometry"):
            without_footprint.append(item["id"])
            continue
        metadata = item.get("metadata") or {}
        records.append({"collection": collection, "record_id": item["id"],
                        "geometry": item["geometry"],
                        **{key: metadata[key] for key in ("modality", "product", "sensor")
                           if isinstance(metadata.get(key), str)}})
    if len(records) < 2:
        raise WorkspaceError(f"overlap needs at least two records with footprints; found "
                             f"{len(records)} (without footprint: {len(without_footprint)})")
    result = run("bbox_overlap", mode, {**options, "records": records}, workspace)
    result["host"] = {"records_analyzed": len(records), "without_footprint": without_footprint,
                      "candidates_truncated": bool(page.get("next_cursor"))}
    return result


def region_search(workspace: Workspace, collection: str, region: dict,
                  constraints: dict) -> dict:
    """Records whose actual footprint overlaps a polygon (holes and parts kept), page by page."""
    bounds = run("region_footprints", "bounds", {"region": region}, workspace, record=False)
    if not bounds.get("ok"):
        return bounds
    constraints = {**constraints, "bbox": bounds["data"]["bbox"]}
    totals = {"selected": [], "excluded": [], "unverified": []}
    cursor, pages = None, 0
    while pages < REGION_MAX_PAGES:
        page = _search(collection, constraints, REGION_PAGE, cursor)
        records = [{"collection": collection, "record_id": item["id"],
                    "geometry": item.get("geometry")} for item in page.get("items", [])]
        if records:
            selected = run("region_footprints", "select",
                           {"region": region, "records": records}, workspace, record=False)
            if not selected.get("ok"):
                return selected
            for key in totals:
                totals[key] += selected["data"][key]
        pages, cursor = pages + 1, page.get("next_cursor")
        if cursor is None:
            break
    envelope = {
        "ok": True, "status": "complete" if cursor is None else "partial",
        "data": {**bounds["data"], **totals, "matched_count": len(totals["selected"]),
                 # Stated by the script's contract (imagery-discovery tool-contracts.md).
                 "limitations": ["Source footprints do not establish observable pixels or "
                                 "cloud-free coverage."]},
        "warnings": [], "truncated": cursor is not None,
        "provenance": {"implementation": "vistaflow region_search", "pages": pages,
                       "procedure": bounds.get("provenance")},
    }
    return {**envelope, "artifacts": workspace.save_json("region-search", envelope)}


# --- Knowledge: history from exact GKB reads; reports from saved results ---
def assess_measurements(workspace: Workspace, current: dict, history_ids: list[str],
                        subject: str | None = None, history_complete: bool = False,
                        minimum_samples: int | None = None) -> dict:
    """Compare new measures with the measures of exact-read GKB artifacts."""
    history = []
    for artifact_id in history_ids:
        metadata = geonemo.request(
            "GET", f"/v1/gkb/artifacts/{quote(artifact_id, safe='')}")["metadata"]
        history.append({"artifact_id": artifact_id, "measures": metadata.get("measures") or {},
                        **({"subject": metadata["subject"]} if metadata.get("subject") else {})})
    payload = {"current": current, "history": history, "history_complete": history_complete}
    if subject:
        payload["subject"] = subject
    if minimum_samples is not None:
        payload["minimum_samples"] = minimum_samples
    return run("assess_measurements", "assess", payload, workspace)


def render_report(workspace: Workspace, result: str, title: str, evidence: list[dict]) -> dict:
    """Markdown + HTML report of a saved result (a step's result.json) and its evidence files."""
    envelope = json.loads(workspace.resolve(result).read_text(encoding="utf-8"))
    # The renderer reads status, provenance, warnings and truncation from the manifest itself.
    manifest = {**(envelope.get("data") or {}),
                **{key: envelope[key] for key in ("status", "warnings", "truncated", "provenance")
                   if key in envelope}}
    files = []
    for item in evidence:
        workspace.resolve(item["file"])  # Must exist inside the workspace.
        files.append({"file": item["file"], "label": item.get("label") or item["file"],
                      "media_type": mimetypes.guess_type(item["file"])[0]
                      or "application/octet-stream"})
    return run("render_report", "render",
               {"manifest": manifest, "title": title, "evidence": files},
               workspace)
