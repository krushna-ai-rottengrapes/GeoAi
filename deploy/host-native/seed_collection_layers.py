"""Create VistaFlow's collection layers in GeoNeMo and load the scene footprints.

Layers are GeoNeMo's place for revisioned vector records. VistaFlow uses one layer collection,
`vistaflow-aoi`, with five layers:

- `scene-footprints`: one record per catalogued scene, copied from the catalog (real data).
- `landcover`, `buildings`, `roads`: schemas for the model outputs. They stay empty until a model
  run writes polygons to them; nothing is invented here.
- `change-results`: one record per GeoNeMo change analysis, written by the VistaFlow backend.

Run on the GeoNeMo host, inside GeoNeMo's environment, from the geonemo folder (needs
GEONEMO_COLLECTION_LAYERS_ENABLED=true and `run.sh migrate-layers`):

    cd geonemo
    ~/.local/share/uv/geonemo-venv/bin/python ../deploy/host-native/seed_collection_layers.py --catalog imagery

Re-running is safe: existing collections and layers are kept, footprint records are upserted.
"""

from __future__ import annotations

import argparse
import sys

from geonemo.client import GeoNeMoClient
from geonemo.client.catalog import CatalogSearchRequest
from geonemo.client.errors import ServicesClientError, ServicesConflictError
from geonemo.client.layers import (
    CollectionCreate,
    CollectionLayer,
    LayerRecord,
    LayerRecordBatch,
    LayerRegistration,
)

from geonemo.core.config import Settings

COLLECTION = "vistaflow-aoi"
GEOMETRY = {"type": "object", "x-geonemo-crs": "EPSG:4326"}
QUERY_CAPABILITIES = [
    "enumerate", "exact_read", "attribute_query", "spatial_query", "temporal_query",
    "lexical_query",
]
ASSET_LAYERS = {"change-results"}  # Layers whose records carry files that clients download.
LAYERS = {
    "scene-footprints": (
        "Scene footprints",
        {
            "geometry": GEOMETRY,
            "catalog_record": {"type": "string"},
            "filename": {"type": "string"},
            "area_km2": {"type": "number"},
            "crs": {"type": "string"},
            "acquired_at": {"type": "string", "format": "date-time"},
            "text": {"type": "string"},
        },
    ),
    "landcover": (
        "Land cover (model output)",
        {
            "geometry": GEOMETRY,
            "class_key": {"type": "string",
                          "enum": ["water", "forest", "cropland", "built_up", "bare_soil"]},
            "area_m2": {"type": "number"},
            "run_id": {"type": "string"},
            "model": {"type": "string"},
            "source_record": {"type": "string"},
            "acquired_at": {"type": "string", "format": "date-time"},
            "text": {"type": "string"},
        },
    ),
    "buildings": (
        "Building footprints (model output)",
        {
            "geometry": GEOMETRY,
            "area_m2": {"type": "number"},
            "confidence": {"type": "number"},
            "run_id": {"type": "string"},
            "model": {"type": "string"},
            "source_record": {"type": "string"},
            "acquired_at": {"type": "string", "format": "date-time"},
            "text": {"type": "string"},
        },
    ),
    "roads": (
        "Road network (model output)",
        {
            "geometry": GEOMETRY,
            "length_m": {"type": "number"},
            "surface": {"type": "string"},
            "run_id": {"type": "string"},
            "model": {"type": "string"},
            "source_record": {"type": "string"},
            "acquired_at": {"type": "string", "format": "date-time"},
            "text": {"type": "string"},
        },
    ),
    # Written by the VistaFlow backend after each GeoNeMo change analysis (app/change_results.py):
    # the analysed area, the measures, and the result and images as assets.
    "change-results": (
        "Change analysis results",
        {
            "geometry": GEOMETRY,
            "status": {"type": "string",
                       "enum": ["detected", "no_material_change", "indeterminate"]},
            "changed_area_km2": {"type": "number"},
            "changed_fraction_of_observable": {"type": "number"},
            "observable_fraction": {"type": "number"},
            "threshold": {"type": "number"},
            "before_record": {"type": "string"},
            "after_record": {"type": "string"},
            "before_acquired_at": {"type": "string", "format": "date-time"},
            "after_acquired_at": {"type": "string", "format": "date-time"},
            "implementation": {"type": "string"},
            "conversation_id": {"type": "string"},
            "text": {"type": "string"},
        },
    ),
}


def ensure_collection(sdk) -> None:
    try:
        sdk.layers.create_collection(CollectionCreate(
            id=COLLECTION, name="VistaFlow areas of interest",
            description="Scene footprints and the outputs of VistaFlow's land-cover, building "
                        "and road extraction models.",
        ))
        print(f"created layer collection {COLLECTION}")
    except ServicesConflictError:
        print(f"layer collection {COLLECTION} exists")


def ensure_layers(sdk) -> dict[str, CollectionLayer]:
    """Register each layer; a changed definition becomes a new layer version (older records stay
    readable under the version they were written with)."""
    existing = {layer.id: layer for layer in sdk.layers.list(COLLECTION).items}
    layers = {}
    for layer_id, (name, properties) in LAYERS.items():
        descriptor = CollectionLayer(
            collection_id=COLLECTION, id=layer_id, name=name, data_kind="vector",
            schema_version="v1",
            data_schema={"type": "object", "properties": properties},
            authority="collection-import", policy_ref="collection",
            capabilities=QUERY_CAPABILITIES + (["asset_read"] if layer_id in ASSET_LAYERS else []),
        )
        current = existing.get(layer_id)
        if current is not None and current.version_id == descriptor.version_id:
            layers[layer_id] = current
            print(f"layer {layer_id} is up to date")
            continue
        layers[layer_id] = sdk.layers.register(LayerRegistration(descriptor=descriptor))
        print(f"{'updated' if current else 'registered'} layer {layer_id}")
    return layers


def footprint_records(sdk, catalog: str, layer: CollectionLayer) -> list[LayerRecord]:
    page = sdk.catalog.search(CatalogSearchRequest(collection=catalog, limit=64))
    rows = []
    for record in page.items:
        if not record.geometry:
            print(f"skip {record.id}: no footprint (run repair_footprints.py)")
            continue
        metadata = dict(record.metadata or {})
        properties = {
            "geometry": record.geometry,
            "catalog_record": f"catalog://{catalog}/{record.id}",
            "filename": metadata.get("filename", record.id),
            "area_km2": round(float(metadata.get("footprint_area_km2") or 0.0), 4),
            "crs": metadata.get("geo_crs", ""),
            "text": f"Scene {metadata.get('filename', record.id)}",
        }
        if metadata.get("acquired_start"):
            properties["acquired_at"] = metadata["acquired_start"]
        rows.append(LayerRecord(
            collection_id=COLLECTION, layer_id=layer.id, id=record.id,
            layer_version=layer.version_id, source_id=f"catalog://{catalog}/{record.id}",
            source_revision=str(metadata.get("updated_at") or "v1"), properties=properties,
        ))
    return rows


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--catalog", default="imagery", help="Catalog collection with the scenes")
    args = parser.parse_args()
    settings = Settings()
    with GeoNeMoClient(settings.services_api_endpoint, project_id="vistaflow",
                       token="local", timeout=60) as sdk:
        ensure_collection(sdk)
        layers = ensure_layers(sdk)
        rows = footprint_records(sdk, args.catalog, layers["scene-footprints"])
        if rows:
            try:
                receipt = sdk.layers.ingest(COLLECTION, "scene-footprints",
                                            LayerRecordBatch(items=rows))
                print(f"scene-footprints: wrote {len(rows)} record(s): {receipt}")
            except ServicesClientError as exc:
                print(f"scene-footprints ingest failed: {exc}")
                return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
