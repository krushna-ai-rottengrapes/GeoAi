"""Give catalog records created by ingest-directory a real footprint.

Why: GeoNeMo's `POST /v1/catalog/ingest-directory` stores each image with size, format and
checksum only, with no geometry and no acquisition time (stated in geonemo/docs/use/load-data.md),
so bbox and time searches cannot find those records. GeoNeMo already ships the code that reads a
GeoTIFF footprint, `geonemo.knowledge.catalog.geo_metadata`, but no ingest path calls it.

What: for each record without geometry, this script finds its file under the configured media
roots, computes the footprint with GeoNeMo's own `geo_metadata` (four raster corners reprojected
to WGS84), and upserts the record through `POST /v1/catalog/ingest` with the same id. The
acquisition time is set only when the filename follows Maxar's documented pattern
(`YYMMMDDhhmmss-...`, UTC); it is never guessed from file dates.

Run on the GeoNeMo host, inside GeoNeMo's environment, from the geonemo folder:

    cd geonemo
    ~/.local/share/uv/geonemo-venv/bin/python ../deploy/host-native/repair_footprints.py --collection imagery --dry-run
    ~/.local/share/uv/geonemo-venv/bin/python ../deploy/host-native/repair_footprints.py --collection imagery
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from datetime import UTC, datetime
from pathlib import Path

import httpx

from geonemo.core.config import Settings
from geonemo.knowledge.catalog import geo_metadata

# The fields ingest-directory writes (knowledge/directory_ingest.py: catalog_draft).
DIRECTORY_FIELDS = (
    "filename", "relative_path", "width", "height", "format", "source_checksum", "media_type",
)
MAXAR_NAME = re.compile(
    r"^(?P<yy>\d{2})(?P<mon>JAN|FEB|MAR|APR|MAY|JUN|JUL|AUG|SEP|OCT|NOV|DEC)"
    r"(?P<dd>\d{2})(?P<hh>\d{2})(?P<mi>\d{2})(?P<ss>\d{2})-"
)
MONTHS = "JAN FEB MAR APR MAY JUN JUL AUG SEP OCT NOV DEC".split()


def maxar_acquired_at(filename: str) -> str | None:
    match = MAXAR_NAME.match(filename)
    if not match:
        return None
    try:
        moment = datetime(
            2000 + int(match["yy"]), MONTHS.index(match["mon"]) + 1, int(match["dd"]),
            int(match["hh"]), int(match["mi"]), int(match["ss"]), tzinfo=UTC,
        )
    except ValueError:
        return None
    return moment.isoformat().replace("+00:00", "Z")


def find_file(relative_path: str, roots: list[Path]) -> Path | None:
    for root in roots:
        try:
            root = root.expanduser().resolve(strict=True)
            path = (root / relative_path).resolve(strict=True)
        except OSError:
            continue
        if path.is_file() and path.is_relative_to(root):
            return path
    return None


def records(client: httpx.Client, collection: str):
    cursor = None
    while True:
        body = {"collection": collection, "limit": 64, **({"cursor": cursor} if cursor else {})}
        page = client.post("/v1/catalog/search", json=body)
        page.raise_for_status()
        data = page.json()
        yield from data.get("items", [])
        cursor = data.get("next_cursor")
        if not cursor:
            return


def repaired(record: dict, roots: list[Path]) -> tuple[dict | None, str]:
    metadata = record.get("metadata") or {}
    relative = metadata.get("relative_path")
    if not relative:
        return None, "no relative_path (not created by ingest-directory)"
    path = find_file(relative, roots)
    if path is None:
        return None, f"file not found under media roots: {relative}"
    geo = geo_metadata(path)
    footprint = geo.get("geo_footprint")
    if not footprint:
        return None, "file has no georeferencing GeoNeMo can read"
    new_metadata = {key: metadata[key] for key in DIRECTORY_FIELDS if key in metadata}
    new_metadata.update({
        "geo_crs": geo.get("geo_crs"),
        "geo_bbox": geo.get("geo_bbox"),
        "geometry_basis": geo.get("geometry_basis"),
        "footprint_source": "geonemo.knowledge.catalog.geo_metadata",
    })
    draft = {
        "id": record["id"],
        "source_uri": str(path),
        "metadata": new_metadata,
        "geometry": footprint,
    }
    if record.get("text"):
        draft["text"] = record["text"]
    acquired = maxar_acquired_at(path.name)
    if acquired:
        draft["acquired_at"] = acquired
        new_metadata["acquired_at_source"] = "filename (Maxar convention, UTC)"
    return draft, f"footprint {geo.get('geometry_basis')}, bbox {geo.get('geo_bbox')}" + (
        f", acquired {acquired}" if acquired else ", acquisition time unknown"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--collection", default=None, help="Default: GeoNeMo's catalog_collection")
    parser.add_argument("--force", action="store_true", help="Also redo records that have geometry")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    settings = Settings()
    collection = args.collection or settings.catalog_collection
    roots = [Path(root) for root in settings.media_roots]
    endpoint = settings.services_api_endpoint.rstrip("/")
    print(f"GeoNeMo {endpoint} | collection {collection} | media roots {[str(r) for r in roots]}")

    fixed = skipped = failed = 0
    with httpx.Client(base_url=endpoint, timeout=60) as client:
        for record in list(records(client, collection)):
            if record.get("geometry") and not args.force:
                skipped += 1
                continue
            draft, note = repaired(record, roots)
            print(f"- {record['id']}: {note}")
            if draft is None:
                failed += 1
                continue
            if args.dry_run:
                fixed += 1
                continue
            body = {"collection": collection, "records": [draft]}
            digest = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()[:24]
            response = client.post(
                "/v1/catalog/ingest", json=body,
                headers={"Idempotency-Key": f"vf-footprint-{digest}"},
            )
            if response.status_code >= 400:
                print(f"  ingest failed: HTTP {response.status_code} {response.text[:300]}")
                failed += 1
                continue
            fixed += 1
    action = "would repair" if args.dry_run else "repaired"
    print(f"{action} {fixed}, already had geometry {skipped}, could not repair {failed}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
