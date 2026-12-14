"""Change-analysis results kept in GeoNeMo, so they outlive the chat that produced them.

Each successful GeoNeMo change analysis becomes one record of the `change-results` layer in
collection `vistaflow-aoi` (registered by deploy/host-native/seed_collection_layers.py):

- properties: the analysed area as geometry, status, measures, the two scenes and their times;
- assets: the result JSON and its images, whose bytes GeoNeMo keeps by SHA-256;
- lineage: a derived-output declaration from the two scenes' `scene-footprints` records.

Storing is idempotent: the record ID derives from the result's checksum, GeoNeMo skips unchanged
records, and identical asset and lineage writes are accepted again.
"""

from __future__ import annotations

import base64
import hashlib
import json
from pathlib import PurePosixPath
from urllib.parse import quote

from geonemo.client.errors import ServicesClientError, ServicesNotFoundError
from geonemo.client.layers import (
    DependencyManifest,
    DerivedOutputRegistration,
    LayerAsset,
    LayerAssetUpload,
    LayerRecord,
    LayerRecordBatch,
    SourcePin,
)

from app import geonemo
from app.workspace import Workspace, WorkspaceError

CHANGE_SCHEMA = "geo_change.v3"  # Output of GeoNeMo's analyze_change.py.
COLLECTION = "vistaflow-aoi"
LAYER = "change-results"
SCENES_LAYER = "scene-footprints"
RESULT_ASSET = "result"


class StoreError(RuntimeError):
    """GeoNeMo refused or could not take the result; the message is safe to show the model."""


def load(workspace: Workspace, path: str) -> tuple[dict, dict]:
    """A saved, successful change result: its envelope and data."""
    if not (path.startswith("outputs/") and path.endswith("/result.json")):
        raise WorkspaceError("a change result is an outputs/<step>/result.json path")
    envelope = json.loads(workspace.resolve(path).read_text(encoding="utf-8"))
    data = envelope.get("data") or {}
    if not envelope.get("ok") or data.get("schema_version") != CHANGE_SCHEMA:
        raise WorkspaceError(f"{path} is not a successful change-analysis result")
    return envelope, data


def asset_uri(record_id: str, asset_id: str) -> str:
    """How findings cite a stored asset (GeoNeMo defines no URI scheme for layer records)."""
    return f"layer://{COLLECTION}/{LAYER}/{record_id}/{asset_id}"


def store(workspace: Workspace, path: str) -> dict:
    """Write a change result to the layer, upload its files and declare its lineage."""
    envelope, data = load(workspace, path)
    files = [(RESULT_ASSET, path, "application/json")] + [
        (PurePosixPath(item["file"]).stem, item["file"], "image/png")
        for item in data.get("evidence") or []]
    contents = {asset_id: workspace.resolve(file).read_bytes() for asset_id, file, _ in files}
    digests = {asset_id: hashlib.sha256(content).hexdigest()
               for asset_id, content in contents.items()}
    record_id = f"change-{digests[RESULT_ASSET][:32]}"
    scenes = {role: _acquired(data[role]) for role in ("before", "after")}

    measurement, quality = data["measurement"], data["quality"]
    west, south, east, north = data["analysis_bounds_wgs84"]
    properties = {
        "geometry": {"type": "Polygon", "coordinates": [[
            [west, south], [east, south], [east, north], [west, north], [west, south]]]},
        "status": data["status"],
        "changed_area_km2": measurement["changed_area_km2"],
        "changed_fraction_of_observable": measurement["changed_fraction_of_observable"],
        "observable_fraction": quality["observable_fraction"],
        "threshold": measurement["threshold"],
        "before_record": f"catalog://{data['before']['collection']}/{data['before']['record_id']}",
        "after_record": f"catalog://{data['after']['collection']}/{data['after']['record_id']}",
        "implementation": envelope["provenance"]["implementation"],
        "conversation_id": workspace.id,
        "text": (f"Change {data['status']}: {measurement['changed_area_km2']:.4f} km2 between "
                 f"{scenes['before'] or 'unknown'} and {scenes['after'] or 'unknown'}"),
        **{f"{role}_acquired_at": time for role, time in scenes.items() if time},
    }
    try:
        with geonemo.sdk() as sdk:
            layer = sdk.layers.get(COLLECTION, LAYER)
            record = LayerRecord(
                collection_id=COLLECTION, layer_id=LAYER, id=record_id,
                layer_version=layer.version_id,
                source_id=f"vistaflow://workspaces/{workspace.id}/{path}",
                source_revision=digests[RESULT_ASSET], properties=properties,
                assets=[LayerAsset(id=asset_id, media_type=media_type,
                                   content_digest=digests[asset_id],
                                   byte_length=len(contents[asset_id]),
                                   role="data" if asset_id == RESULT_ASSET else "evidence")
                        for asset_id, _, media_type in files])
            receipt = sdk.layers.ingest(COLLECTION, LAYER, LayerRecordBatch(items=[record]))
            for asset_id, content in contents.items():
                sdk.layers.upload_asset(COLLECTION, LAYER, record_id, asset_id, LayerAssetUpload(
                    content_base64=base64.b64encode(content).decode()))
            output = SourcePin(collection_id=COLLECTION, layer_id=LAYER, record_id=record_id,
                               layer_version=layer.version_id,
                               record_revision=receipt.revisions[record_id], role="output")
            lineage, note = _declare_lineage(sdk, data, output, envelope, digests[RESULT_ASSET])
    except ServicesNotFoundError as exc:
        raise StoreError(f"{COLLECTION}/{LAYER} is not registered in GeoNeMo; run "
                         f"deploy/host-native/seed_collection_layers.py: {exc}") from exc
    except ServicesClientError as exc:
        raise StoreError(f"GeoNeMo did not store the change result: {exc}") from exc
    return {
        "collection": COLLECTION, "layer": LAYER, "record_id": record_id,
        "record_revision": receipt.revisions[record_id],
        "assets": {asset_id: {"uri": asset_uri(record_id, asset_id), "sha256": digests[asset_id],
                              "media_type": media_type}
                   for asset_id, _, media_type in files},
        "acquired": scenes, "lineage": lineage, "note": note,
    }


def read(record_id: str) -> dict:
    """A stored change result: its properties, and its files as links the chat UI can show."""
    record = _record(record_id)
    return {"record_id": record.id, "properties": record.properties, "artifacts": [
        {"path": f"{record.id}/{asset.id}", "media_type": asset.media_type,
         "bytes": asset.byte_length, "url": f"/api/change-results/{record.id}/{asset.id}"}
        for asset in record.assets]}


def asset(record_id: str, asset_id: str) -> tuple[bytes, str]:
    """A stored file's bytes, verified against its checksum by GeoNeMo's client."""
    record = _record(record_id)
    target = next((item for item in record.assets if item.id == asset_id), None)
    if target is None:
        raise StoreError(f"{record_id} has no file {asset_id}")
    pin = SourcePin(collection_id=COLLECTION, layer_id=LAYER, record_id=record.id,
                    layer_version=record.layer_version, record_revision=record.revision_id)
    try:
        with geonemo.sdk() as sdk:
            return sdk.layers.read_asset(pin, target), target.media_type
    except ServicesClientError as exc:
        raise StoreError(f"GeoNeMo did not return {record_id}/{asset_id}: {exc}") from exc


def _record(record_id: str) -> LayerRecord:
    try:
        with geonemo.sdk() as sdk:
            return sdk.layers.read(COLLECTION, LAYER, record_id)
    except ServicesNotFoundError as exc:
        raise StoreError(f"no stored change result {record_id}") from exc
    except ServicesClientError as exc:
        raise StoreError(f"GeoNeMo did not return {record_id}: {exc}") from exc


def _acquired(source: dict) -> str | None:
    record = geonemo.request("GET", f"/v1/catalog/collections/{quote(source['collection'], safe='')}"
                                    f"/records/{quote(source['record_id'], safe='')}")
    return (record.get("metadata") or {}).get("acquired_start")


def _declare_lineage(sdk, data: dict, output: SourcePin, envelope: dict,
                     digest: str) -> tuple[str | None, str | None]:
    """Declare the result derived from both scenes' footprint records, when both are there."""
    inputs = []
    for role in ("before", "after"):
        try:
            scene = sdk.layers.read(COLLECTION, SCENES_LAYER, data[role]["record_id"])
        except ServicesNotFoundError:
            return None, (f"Lineage not declared: {data[role]['record_id']} is not in "
                          f"{SCENES_LAYER}; run deploy/host-native/seed_collection_layers.py.")
        inputs.append(SourcePin(collection_id=COLLECTION, layer_id=SCENES_LAYER,
                                record_id=scene.id, layer_version=scene.layer_version,
                                record_revision=scene.revision_id, role=role))
    view = sdk.layers.register_derived(DerivedOutputRegistration(
        output=output, manifest=DependencyManifest(
            inputs=inputs, recipe_id=envelope["provenance"]["implementation"],
            output_digest=digest)))
    return view.id, None
