"use client";

import { useEffect, useState } from "react";
import { Badge, Card, Empty, ErrorBox, Field, JsonView, Loading, PageHeader } from "@/components/ui";
import { formatError, geonemoGet, isDisabled, record } from "@/lib/api";

type Layer = {
  id: string;
  name: string;
  data_kind: string;
  capabilities?: string[];
  data_schema?: { properties?: Record<string, unknown> };
};
type LayerRecord = { id: string; source_id: string; properties: Record<string, unknown> };

const PREFERRED = "vistaflow-aoi";

function items<T>(value: unknown): T[] {
  const list = record(value)?.items;
  return (Array.isArray(list) ? list : []) as T[];
}

function cell(value: unknown): string {
  if (value === null || value === undefined || value === "") return "—";
  if (typeof value === "number") return value.toLocaleString(undefined, { maximumFractionDigits: 4 });
  if (typeof value === "object") return (value as { type?: string }).type ?? "object";
  return String(value);
}

export default function LayersPage() {
  const [collections, setCollections] = useState<string[]>([]);
  const [collection, setCollection] = useState("");
  const [layers, setLayers] = useState<Layer[]>([]);
  const [layer, setLayer] = useState<Layer | null>(null);
  const [records, setRecords] = useState<LayerRecord[]>([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [disabled, setDisabled] = useState(false);

  async function loadCollections() {
    try {
      const data = await geonemoGet("/v1/catalog/collections", { limit: 64 });
      const names = items<{ name: string }>(data).map((item) => item.name);
      setCollections(names);
      if (!collection) setCollection(names.includes(PREFERRED) ? PREFERRED : names[0] ?? "");
    } catch (exc) {
      setError(formatError(exc));
    }
  }

  async function loadLayers(id: string) {
    if (!id) return;
    setLoading(true);
    setError(null);
    setDisabled(false);
    setLayers([]);
    setLayer(null);
    setRecords([]);
    try {
      const data = await geonemoGet(`/v1/catalog/collections/${encodeURIComponent(id)}/layers`);
      const list = items<Layer>(data);
      setLayers(list);
      const first = list.find((item) => item.id === "scene-footprints") ?? list[0];
      if (first) openLayer(first, id);
    } catch (exc) {
      if (isDisabled(exc)) setDisabled(true);
      else setError(formatError(exc));
    } finally {
      setLoading(false);
    }
  }

  async function openLayer(target: Layer, inCollection = collection) {
    setLayer(target);
    setRecords([]);
    try {
      const data = await geonemoGet(
        `/v1/catalog/collections/${encodeURIComponent(inCollection)}/layers/${encodeURIComponent(target.id)}/records`,
        { limit: 100 },
      );
      setRecords(items<LayerRecord>(data));
    } catch (exc) {
      setError(formatError(exc));
    }
  }

  useEffect(() => {
    loadCollections();
  }, []);

  useEffect(() => {
    loadLayers(collection);
  }, [collection]);

  const columns = layer
    ? Object.keys(layer.data_schema?.properties ?? {}).filter((key) => key !== "text").slice(0, 6)
    : [];

  return (
    <>
      <PageHeader
        title="Layers"
        description="Revisioned vector layers in GeoNeMo: scene footprints now, building, road and land-cover polygons once the models write to them."
        actions={
          <button className="button" onClick={() => loadLayers(collection)} disabled={loading || !collection}>
            {loading ? "Loading" : "Refresh"}
          </button>
        }
      />

      <ErrorBox message={error} />

      <div className="split">
        <Card title="Collection">
          <Field label="Collection">
            <select value={collection} onChange={(event) => setCollection(event.target.value)}>
              {collections.map((name) => (
                <option key={name} value={name}>
                  {name}
                </option>
              ))}
            </select>
          </Field>
          <div className="list" style={{ marginTop: 16 }}>
            {loading ? (
              <Loading />
            ) : disabled ? (
              <Empty>Collection layers are switched off in GeoNeMo.</Empty>
            ) : layers.length ? (
              layers.map((item) => (
                <button
                  type="button"
                  key={item.id}
                  className={layer?.id === item.id ? "list-item active" : "list-item"}
                  onClick={() => openLayer(item)}
                >
                  <strong>{item.name}</strong>
                  <small>
                    {item.id} · {item.data_kind}
                  </small>
                </button>
              ))
            ) : (
              <Empty>This collection has no layers.</Empty>
            )}
          </div>
        </Card>

        <Card
          title={layer ? layer.name : "Records"}
          subtitle={layer ? `${records.length} record${records.length === 1 ? "" : "s"}` : "Choose a layer"}
          actions={layer ? <Badge tone="info">{layer.data_kind}</Badge> : null}
        >
          {!layer ? (
            <Empty>Choose a layer to see its records.</Empty>
          ) : (
            <div className="stack">
              {layer.capabilities?.length ? (
                <div className="chip-list">
                  {layer.capabilities.map((capability) => (
                    <span className="chip" key={capability}>
                      {capability}
                    </span>
                  ))}
                </div>
              ) : null}
              {records.length ? (
                <div className="table-wrap">
                  <table>
                    <thead>
                      <tr>
                        <th>Record</th>
                        {columns.map((column) => (
                          <th key={column}>{column}</th>
                        ))}
                      </tr>
                    </thead>
                    <tbody>
                      {records.map((row) => (
                        <tr key={row.id}>
                          <td>
                            <code>{row.id.length > 24 ? `${row.id.slice(0, 24)}…` : row.id}</code>
                          </td>
                          {columns.map((column) => (
                            <td key={column} className="small">
                              {cell(row.properties[column])}
                            </td>
                          ))}
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              ) : (
                <Empty>No records yet. Model outputs are written here after a run.</Empty>
              )}
              <details>
                <summary>Layer schema</summary>
                <div style={{ marginTop: 8 }}>
                  <JsonView value={layer.data_schema ?? {}} maxHeight={260} />
                </div>
              </details>
            </div>
          )}
        </Card>
      </div>
    </>
  );
}
