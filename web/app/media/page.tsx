"use client";

import { useEffect, useState } from "react";
import { Badge, Card, Empty, ErrorBox, Field, JsonView, Loading, PageHeader } from "@/components/ui";
import { formatError, geonemoFile, geonemoGet, geonemoPost, record } from "@/lib/api";

type CatalogRecord = { id: string; metadata?: Record<string, unknown>; geometry?: unknown };
type Inspection = {
  format?: string;
  mode?: string;
  width?: number;
  height?: number;
  band_count?: number;
  band_names?: string[];
  crs?: string | null;
  geo_bbox?: number[] | null;
  byte_size?: number;
  georeferencing?: { status?: string; method?: string; reason?: string | null };
};

function bytes(value?: number): string {
  if (!value) return "—";
  const units = ["B", "KB", "MB", "GB"];
  let size = value;
  let unit = 0;
  while (size >= 1024 && unit < units.length - 1) {
    size /= 1024;
    unit += 1;
  }
  return `${size.toFixed(unit ? 1 : 0)} ${units[unit]}`;
}

export default function MediaPage() {
  const [collections, setCollections] = useState<string[]>([]);
  const [collection, setCollection] = useState("");
  const [records, setRecords] = useState<CatalogRecord[]>([]);
  const [recordId, setRecordId] = useState("");
  const [inspection, setInspection] = useState<Inspection | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    (async () => {
      try {
        const data = await geonemoGet("/v1/catalog/collections", { limit: 64 });
        const list = ((record(data)?.items ?? []) as { name: string; record_count?: number }[])
          .filter((item) => (item.record_count ?? 0) > 0)
          .map((item) => item.name);
        setCollections(list);
        setCollection(list.includes("imagery") ? "imagery" : list[0] ?? "");
      } catch (exc) {
        setError(formatError(exc));
      }
    })();
  }, []);

  useEffect(() => {
    if (!collection) return;
    (async () => {
      setRecords([]);
      setRecordId("");
      setInspection(null);
      setError(null);
      try {
        const data = await geonemoPost("/v1/catalog/search", { collection, limit: 64 });
        const list = (record(data)?.items ?? []) as CatalogRecord[];
        setRecords(list);
        const withFile = list.find((item) => item.metadata?.media_type);
        setRecordId((withFile ?? list[0])?.id ?? "");
      } catch (exc) {
        setError(formatError(exc));
      }
    })();
  }, [collection]);

  useEffect(() => {
    if (!collection || !recordId) return;
    const target = records.find((item) => item.id === recordId);
    setError(null); // An error belongs to the record it came from.
    if (!target?.metadata?.media_type) {
      setInspection(null); // Metadata-only entry: GeoNeMo has no raster to inspect.
      return;
    }
    (async () => {
      setBusy(true);
      setError(null);
      setInspection(null);
      try {
        const data = await geonemoGet(
          `/v1/media/records/${encodeURIComponent(collection)}/${encodeURIComponent(recordId)}/inspect`,
        );
        setInspection(data as Inspection);
      } catch (exc) {
        setError(formatError(exc));
      } finally {
        setBusy(false);
      }
    })();
  }, [collection, recordId, records]);

  const base = `/v1/media/records/${encodeURIComponent(collection)}/${encodeURIComponent(recordId)}`;
  const selected = records.find((item) => item.id === recordId);
  const hasFile = Boolean(selected?.metadata?.media_type);
  const geo = inspection?.georeferencing;

  return (
    <>
      <PageHeader
        title="Media"
        description="GeoNeMo reads the raster in place: band layout, projection and footprint, plus a bounded preview, without copying the file."
      />

      <ErrorBox message={error} />

      <Card>
        <div className="form-grid">
          <Field label="Collection">
            <select value={collection} onChange={(event) => setCollection(event.target.value)}>
              {collections.map((name) => (
                <option key={name} value={name}>
                  {name}
                </option>
              ))}
            </select>
          </Field>
          <Field label="Record">
            <select value={recordId} onChange={(event) => setRecordId(event.target.value)}>
              {records.map((item) => (
                <option key={item.id} value={item.id}>
                  {String(item.metadata?.filename ?? item.id)}
                  {item.metadata?.media_type ? "" : " (no file)"}
                </option>
              ))}
            </select>
          </Field>
        </div>
      </Card>

      <div className="result-split side-360" style={{ marginTop: 16 }}>
        <Card title="Preview" subtitle={hasFile ? "Bounded JPEG rendered by GeoNeMo" : "This record has no image file"}>
          {busy ? (
            <Loading label="Loading" />
          ) : recordId && hasFile && inspection ? (
            <div className="stack">
              <div className="figure">
                <img src={geonemoFile(`${base}/preview?max_width=1200&max_height=900`)} alt="Preview of the selected record" />
              </div>
              <div className="row">
                <a className="button" href={geonemoFile(`${base}/download`)} target="_blank" rel="noreferrer">
                  Download original ({bytes(inspection?.byte_size)})
                </a>
              </div>
            </div>
          ) : (
            <Empty>
              {!records.length
                ? "No records in this collection."
                : hasFile
                  ? "GeoNeMo could not read this file; see the message above."
                  : "No media to show: this is a metadata-only catalog entry, with no raster file."}
            </Empty>
          )}
        </Card>

        <Card
          title="Raster"
          actions={geo?.status ? <Badge tone={geo.status === "supported" ? "good" : "warn"}>{geo.status === "supported" ? "georeferenced" : geo.status}</Badge> : null}
        >
          {busy ? (
            <Loading label="Inspecting" />
          ) : inspection ? (
            <div className="stack">
              <div>
                <div className="kv">
                  <span>Format</span>
                  <span>
                    {inspection.format} · {inspection.mode}
                  </span>
                </div>
                <div className="kv">
                  <span>Size</span>
                  <span className="mono">
                    {inspection.width?.toLocaleString()} × {inspection.height?.toLocaleString()} px
                  </span>
                </div>
                <div className="kv">
                  <span>Bands</span>
                  <span>{inspection.band_count}</span>
                </div>
                <div className="kv">
                  <span>Projection</span>
                  <code>{inspection.crs ?? "none"}</code>
                </div>
                <div className="kv">
                  <span>Ground area</span>
                  <span className="mono">
                    {selected?.metadata?.footprint_area_km2
                      ? `${Number(selected.metadata.footprint_area_km2).toFixed(2)} km²`
                      : "not in catalog"}
                  </span>
                </div>
                <div className="kv">
                  <span>Acquired</span>
                  <span className="mono">{String(selected?.metadata?.acquired_start ?? "—")}</span>
                </div>
                <div className="kv">
                  <span>File size</span>
                  <span className="mono">{bytes(inspection.byte_size)}</span>
                </div>
              </div>
              {inspection.geo_bbox ? (
                <div>
                  <div className="small faint" style={{ marginBottom: 8 }}>
                    Footprint (WGS84)
                  </div>
                  <code className="small">
                    {inspection.geo_bbox.map((value) => value.toFixed(5)).join(", ")}
                  </code>
                </div>
              ) : null}
              <details>
                <summary>Full inspection</summary>
                <div style={{ marginTop: 8 }}>
                  <JsonView value={inspection} maxHeight={260} />
                </div>
              </details>
            </div>
          ) : (
            <Empty>{hasFile ? "Select a record." : "Nothing to inspect."}</Empty>
          )}
        </Card>
      </div>
    </>
  );
}
