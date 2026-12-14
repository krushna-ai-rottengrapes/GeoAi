"""Publish one GKB finding describing a catalogued scene, built only from measured facts.

The finding records what GeoNeMo knows about one catalog record: its footprint, ground area,
projection, pixel size, band count and acquisition time. Every value is read at run time from the
catalog record and from the raster header; nothing is typed in by hand. It is an `observation`
with the record as evidence, so the knowledge base, its map and the chat have real content.

Run on the GeoNeMo host, inside GeoNeMo's environment, from the geonemo folder:

    cd geonemo
    ~/.local/share/uv/geonemo-venv/bin/python ../deploy/host-native/seed_gkb_scene_finding.py \
        --collection imagery --record media_1f4ee1070d521e36748f08fd9c5d4a9e

Re-running with the same record is safe: the idempotency key is derived from the record.
"""

from __future__ import annotations

import argparse
import sys
from datetime import UTC, datetime
from pathlib import Path

import rasterio

from geonemo.client import ArtifactDraft, EvidenceRef, GeoNeMoClient, Source
from geonemo.client.artifacts import Measure
from geonemo.core.config import Settings

SOURCE = Source(name="vistaflow-catalog-audit", version="1.0")


def media_path(settings: Settings, relative: str) -> Path:
    for root in settings.media_roots:
        candidate = (Path(root).expanduser() / relative).resolve()
        if candidate.is_file():
            return candidate
    raise SystemExit(f"{relative} is not under any media root")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--collection", required=True)
    parser.add_argument("--record", required=True)
    parser.add_argument("--project", default="vistaflow")
    args = parser.parse_args()

    settings = Settings()
    with GeoNeMoClient(settings.services_api_endpoint, project_id=args.project,
                       token="local", timeout=60) as client:
        record = client.catalog.get_record(args.collection, args.record)
        metadata = dict(record.metadata or {})
        geometry = record.geometry
        if not geometry:
            raise SystemExit("record has no footprint; run repair_footprints.py first")
        path = media_path(settings, metadata["relative_path"])
        with rasterio.open(path) as src:
            res_x, res_y = (abs(v) for v in src.res)
            units = src.crs.linear_units if src.crs and src.crs.is_projected else "degree"
            crs = src.crs.to_string() if src.crs else "unknown"
            bands, width, height = src.count, src.width, src.height

        area = float(metadata.get("footprint_area_km2") or 0.0)
        acquired = metadata.get("acquired_start")
        title = f"Scene footprint: {metadata.get('filename', args.record)}"
        finding = (
            f"Catalog record `{args.record}` in collection `{args.collection}` is a {bands}-band "
            f"raster of {width} x {height} pixels in {crs}, pixel size {res_x:.3f} x {res_y:.3f} "
            f"{units}. Its footprint covers {area:.2f} km²."
            + (f" Acquired {acquired}." if acquired else " Acquisition time is unknown.")
        )
        draft = ArtifactDraft(
            kind="observation",
            title=title,
            summary=f"{area:.2f} km² footprint, {res_x:.2f} {units} pixels, {bands} bands",
            source=SOURCE,
            confidence=1.0,
            finding=finding,
            evidence=[EvidenceRef(
                uri=f"catalog://{args.collection}/{args.record}",
                role="source-imagery",
                media_type=metadata.get("media_type"),
                sha256=metadata.get("source_checksum"),
            )],
            limitations=[
                "Describes coverage and raster properties only; no land-cover, building or road "
                "extraction has been run on this scene yet.",
                "Acquisition time comes from the Maxar filename convention"
                if metadata.get("acquired_at_source") else "Acquisition time not recorded",
            ],
            project_id=args.project,
            geometry=geometry,
            valid_time={"from": acquired, "to": acquired} if acquired else None,
            subject=f"catalog://{args.collection}/{args.record}",
            measures={
                "footprint_area": Measure(round(area, 4), "km2", "catalog footprint"),
                "pixel_size_x": Measure(round(res_x, 4), units, "raster header"),
                "pixel_size_y": Measure(round(res_y, 4), units, "raster header"),
                "band_count": Measure(bands, None, "raster header"),
            },
            created_at=datetime.now(UTC),
        )
        receipt = client.gkb.contribute(draft, idempotency_key=f"vf-scene-{args.record}")
        print(f"published {receipt.artifact_id} (duplicate={receipt.duplicate}) in project {args.project}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
