"use client";

import { useEffect, useMemo, useState, type FormEvent } from "react";
import { Badge, Card, Empty, ErrorBox, Field, JsonView, Loading, PageHeader } from "@/components/ui";
import { array, formatError, geonemoGet, geonemoPost, record, short } from "@/lib/api";

type Collection = Record<string, unknown>;

function collectionId(item: Collection): string {
  return String(item.id ?? item.collection_id ?? item.name ?? item.slug ?? "");
}

function collectionTitle(item: Collection): string {
  return String(item.title ?? item.name ?? item.display_name ?? collectionId(item) ?? "Collection");
}

function rowsFrom(value: unknown): Collection[] {
  const object = record(value);
  if (!object) return [];
  const candidates = [object.collections, object.items, object.results, object.records, object.data];
  for (const candidate of candidates) {
    if (Array.isArray(candidate)) return candidate.filter((item) => record(item)) as Collection[];
  }
  return [];
}

export default function CatalogPage() {
  const [collections, setCollections] = useState<Collection[]>([]);
  const [loadingCollections, setLoadingCollections] = useState(true);
  const [collection, setCollection] = useState("");
  const [text, setText] = useState("");
  const [limit, setLimit] = useState(25);
  const [ingestPath, setIngestPath] = useState("/home/rishi/.local/share/geonemo/media");
  const [batchSize, setBatchSize] = useState(25);
  const [replaceExisting, setReplaceExisting] = useState(false);
  const [ingesting, setIngesting] = useState(false);
  const [ingestResult, setIngestResult] = useState<unknown>(null);
  const [result, setResult] = useState<unknown>(null);
  const [resultRows, setResultRows] = useState<Collection[]>([]);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  async function loadCollections() {
    setLoadingCollections(true);
    setError(null);
    try {
      const data = await geonemoGet("/v1/catalog/collections", { limit: 64 });
      const items = rowsFrom(data);
      setCollections(items);
      if (!collection && items.length) setCollection(collectionId(items[0]));
    } catch (exc) {
      setError(formatError(exc));
    } finally {
      setLoadingCollections(false);
    }
  }

  useEffect(() => {
    loadCollections();
  }, []);

  async function ingestDirectory(event: FormEvent) {
    event.preventDefault();
    if (!ingestPath.trim()) return;
    setIngesting(true);
    setError(null);
    setIngestResult(null);
    try {
      const data = await geonemoPost("/v1/catalog/ingest-directory", {
        path: ingestPath.trim(),
        batch_size: batchSize,
        replace_existing: replaceExisting,
      });
      setIngestResult(data);
      await loadCollections();
    } catch (exc) {
      setError(formatError(exc));
    } finally {
      setIngesting(false);
    }
  }

  async function search(event: FormEvent) {
    event.preventDefault();
    if (!collection.trim()) return;
    setBusy(true);
    setError(null);
    setResult(null);
    setResultRows([]);
    try {
      const body: Record<string, unknown> = { collection: collection.trim(), limit };
      if (text.trim()) body.text = text.trim();
      const data = await geonemoPost("/v1/catalog/search", body);
      setResult(data);
      setResultRows(rowsFrom(data));
    } catch (exc) {
      setError(formatError(exc));
    } finally {
      setBusy(false);
    }
  }

  const collectionChips = useMemo(
    () => collections.slice(0, 30),
    [collections],
  );

  return (
    <>
      <PageHeader
        title="Collections and records"
        description="Discover collections, search records with text or filters, and inspect the UUIDs other tools expect."
        actions={
          <button className="button" onClick={loadCollections} disabled={loadingCollections}>
            {loadingCollections ? "Loading" : "Reload collections"}
          </button>
        }
      />

      <ErrorBox message={error} />

      <div className="split">
        <Card title="Collections" subtitle={`${collections.length} visible`}>
          {loadingCollections ? (
            <Loading label="Loading collections" />
          ) : collections.length === 0 ? (
            <Empty>No collections returned. Start GeoNeMo and seed sample data.</Empty>
          ) : (
            <div className="list">
              {collections.map((item) => {
                const id = collectionId(item);
                return (
                  <button
                    key={id || JSON.stringify(item).slice(0, 40)}
                    className={id === collection ? "list-item active" : "list-item"}
                    onClick={() => setCollection(id)}
                    type="button"
                  >
                    <strong>{collectionTitle(item)}</strong>
                    <small>{id || "no id in payload"}</small>
                  </button>
                );
              })}
            </div>
          )}
        </Card>

        <div className="stack">
          <Card title="Ingest directory">
            <form onSubmit={ingestDirectory}>
              <div className="form-grid">
                <Field label="Directory path (on GeoNeMo server)" hint="Inside GEONEMO_MEDIA_ROOTS">
                  <input
                    value={ingestPath}
                    onChange={(event) => setIngestPath(event.target.value)}
                    placeholder="/home/rishi/.local/share/geonemo/media"
                    required
                  />
                </Field>
                <Field label="Batch size">
                  <input
                    type="number"
                    min={1}
                    max={500}
                    value={batchSize}
                    onChange={(event) => setBatchSize(Number(event.target.value))}
                  />
                </Field>
                <Field label="Options">
                  <label style={{ display: "flex", alignItems: "center", gap: 8, paddingTop: 8 }}>
                    <input
                      type="checkbox"
                      checked={replaceExisting}
                      onChange={(event) => setReplaceExisting(event.target.checked)}
                    />
                    <span className="small">Replace existing catalog records</span>
                  </label>
                </Field>
                <button className="button primary" disabled={ingesting || !ingestPath.trim()}>
                  {ingesting ? "Ingesting" : "Ingest"}
                </button>
              </div>
            </form>
            {ingestResult ? (
              <div style={{ marginTop: 14 }}>
                <JsonView value={ingestResult} maxHeight={220} />
              </div>
            ) : null}
          </Card>

          <Card title="Search records">
            <form onSubmit={search}>
              <div className="form-grid">
                <Field label="Collection" hint="Collection ID or slug">
                  <input
                    value={collection}
                    onChange={(event) => setCollection(event.target.value)}
                    placeholder="sentinel-2-l2a"
                    required
                  />
                </Field>
                <Field label="Text query">
                  <input
                    value={text}
                    onChange={(event) => setText(event.target.value)}
                    placeholder="water, flood, wildfire"
                  />
                </Field>
                <Field label="Limit">
                  <input
                    type="number"
                    min={1}
                    max={100}
                    value={limit}
                    onChange={(event) => setLimit(Number(event.target.value))}
                  />
                </Field>
                <button className="button primary" disabled={busy || !collection.trim()}>
                  {busy ? "Searching" : "Search catalog"}
                </button>
              </div>
            </form>
            {collectionChips.length ? (
              <div className="chip-list" style={{ marginTop: 14 }}>
                {collectionChips.map((item) => {
                  const id = collectionId(item);
                  return (
                    <button
                      type="button"
                      key={`chip-${id}`}
                      className={id === collection ? "chip active" : "chip"}
                      onClick={() => setCollection(id)}
                    >
                      {collectionTitle(item)}
                    </button>
                  );
                })}
              </div>
            ) : null}
          </Card>

          <Card
            title="Results"
            subtitle={result ? `${resultRows.length} rows parsed from the response` : "Run a search to see records."}
            actions={result ? <Badge tone="info">response</Badge> : null}
          >
            {busy ? (
              <Loading label="Searching" />
            ) : resultRows.length ? (
              <div className="table-wrap">
                <table>
                  <thead>
                    <tr>
                      <th>Record</th>
                      <th>Title</th>
                      <th>Datetime</th>
                      <th>Summary</th>
                    </tr>
                  </thead>
                  <tbody>
                    {resultRows.map((item, index) => (
                      <tr key={String(item.id ?? item.record_id ?? index)}>
                        <td>
                          <code>{short(item.id ?? item.record_id ?? item.uuid ?? "—", 60)}</code>
                        </td>
                        <td>{short(item.title ?? item.name ?? item.label ?? "—", 90)}</td>
                        <td>{short(item.datetime ?? item.acquired_at ?? item.created_at ?? "—", 40)}</td>
                        <td>{short(item.summary ?? item.description ?? item.snippet ?? "—", 140)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            ) : result ? (
              <JsonView value={result} />
            ) : (
              <Empty>No search executed yet.</Empty>
            )}
            {result && resultRows.length ? (
              <details style={{ marginTop: 14 }}>
                <summary className="muted small">Raw response</summary>
                <JsonView value={result} />
              </details>
            ) : null}
          </Card>
        </div>
      </div>
    </>
  );
}
