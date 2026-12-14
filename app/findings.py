"""GKB finding facts taken from a saved analysis result, not from the model.

GeoNeMo's geonemo-gkb-publish skill leaves records and provenance to the host. For a change
result the host supplies the measures (with units and method), the evidence (the scenes, the
staged windows that were analysed, and the result and its images as stored in GeoNeMo's
`change-results` layer, each with its SHA-256), the analysed area and the valid time between the
two acquisitions. The model writes only the prose.
"""

from __future__ import annotations

from pathlib import PurePosixPath

from geonemo.client import EvidenceRef, Measure

from app import change_results
from app.workspace import Workspace


def from_change_result(workspace: Workspace, path: str) -> dict:
    """Draft fields of a saved change result: measures, evidence, geometry, valid time, run."""
    envelope, data = change_results.load(workspace, path)
    stored = change_results.store(workspace, path)  # The evidence must outlive this workspace.
    measurement, quality = data["measurement"], data["quality"]
    implementation = envelope["provenance"]["implementation"]
    method = (f"GeoNeMo {implementation}: normalized per-pixel difference above "
              f"{measurement['threshold']} ({measurement['normalization']}), "
              f"{data['grid']['crs']} grid, {quality['alignment']}")
    west, south, east, north = data["analysis_bounds_wgs84"]
    times = sorted(time for time in stored["acquired"].values() if time)

    limitations = list(data.get("limitations") or [])
    limitations.append("Measured over the analysed window shown by the geometry, not over the "
                       "full scenes or a wider region.")
    if len(times) < 2:
        limitations.append("The catalog has no capture time for at least one scene.")
    roles = {change_results.RESULT_ASSET: f"change result ({change_results.CHANGE_SCHEMA})"}
    roles.update({PurePosixPath(item["file"]).stem: item["kind"]
                  for item in data.get("evidence") or []})
    return {
        "measures": {
            "changed_area": Measure(measurement["changed_area_km2"], "km2", method),
            "changed_fraction_of_observable": Measure(
                measurement["changed_fraction_of_observable"], "fraction", method),
            "observable_fraction": Measure(quality["observable_fraction"], "fraction", method),
        },
        "evidence": [
            *(ref for role in ("before", "after")
              for ref in _scene_evidence(workspace, data[role], role, stored["acquired"][role])),
            *(EvidenceRef(uri=asset["uri"], role=roles.get(asset_id, asset_id),
                          media_type=asset["media_type"], sha256=asset["sha256"])
              for asset_id, asset in stored["assets"].items()),
        ],
        "geometry": {"type": "Polygon", "coordinates": [[
            [west, south], [east, south], [east, north], [west, north], [west, south]]]},
        "valid_time": {"from": times[0], "to": times[-1]} if len(times) == 2 else None,
        "limitations": limitations,
        "run": {"implementation": implementation, "schema_version": change_results.CHANGE_SCHEMA,
                "status": data["status"], "lineage": stored["lineage"]},
    }


def _scene_evidence(workspace: Workspace, source: dict, role: str,
                    acquired: str | None) -> list[EvidenceRef]:
    """A scene's catalog reference and the staged window that was analysed."""
    evidence = [EvidenceRef(uri=f"catalog://{source['collection']}/{source['record_id']}",
                            role=f"{role} scene, acquired {acquired or 'at an unknown time'}")]
    # The result names the staged file only by its SHA-256; the staging records hold its name.
    staged = next(((name, entry) for name, entry in workspace.manifest().items()
                   if entry.get("sha256") == source["sha256"]), None)
    if staged is not None:
        name, entry = staged
        window = entry.get("window") or {}
        evidence.append(EvidenceRef(
            uri=f"vistaflow://workspaces/{workspace.id}/staged/{name}",
            role=f"{role} raster as analysed" + (f", {_window(window)}" if "x" in window else ""),
            media_type="image/tiff", sha256=source["sha256"]))
    return evidence


def _window(window: dict) -> str:
    text = "pixel window x {x}, y {y}, {width} x {height} px".format(**window)
    output = (window.get("output_width"), window.get("output_height"))
    if all(output) and output != (window["width"], window["height"]):
        text += f", resampled to {output[0]} x {output[1]}"
    return text
