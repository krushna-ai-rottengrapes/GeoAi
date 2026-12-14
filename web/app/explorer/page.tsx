"use client";

import { useState, type FormEvent } from "react";
import { Badge, Card, Empty, ErrorBox, Field, JsonView, Loading, PageHeader } from "@/components/ui";
import { api, formatError, jsonBody } from "@/lib/api";

const presets = [
  "/v1/health/ready",
  "/v1/discovery",
  "/v1/catalog/collections",
  "/v1/catalog/search",
  "/v1/catalog/collections/vistaflow-aoi/layers",
  "/v1/gkb/projects",
  "/v1/gkb/query",
  "/v1/events/catalog/imagery",
  "/v1/embedding-models",
  "/v1/status",
  "/v1/status/incidents",
];

export default function ExplorerPage() {
  const [method, setMethod] = useState("GET");
  const [path, setPath] = useState("/v1/status");
  const [params, setParams] = useState("{}");
  const [body, setBody] = useState("{}");
  const [result, setResult] = useState<unknown>(null);
  const [elapsed, setElapsed] = useState<number | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  async function send(event: FormEvent) {
    event.preventDefault();
    setBusy(true);
    setError(null);
    setResult(null);
    setElapsed(null);
    const started = performance.now();
    try {
      let data: unknown;
      if (method === "GET") {
        const parsed = JSON.parse(params || "{}");
        if (typeof parsed !== "object" || parsed === null || Array.isArray(parsed)) {
          throw new Error("Query parameters must be a JSON object");
        }
        const search = new URLSearchParams({ path });
        for (const [key, value] of Object.entries(parsed as Record<string, unknown>)) {
          if (value !== null && value !== undefined) search.set(key, String(value));
        }
        data = await api(`/api/geonemo/proxy?${search.toString()}`);
      } else {
        data = await api("/api/geonemo/proxy", jsonBody({ path, body: JSON.parse(body || "null") }));
      }
      setResult(data);
    } catch (exc) {
      setError(exc instanceof SyntaxError ? `Invalid JSON: ${exc.message}` : formatError(exc));
    } finally {
      setElapsed(Math.round(performance.now() - started));
      setBusy(false);
    }
  }

  return (
    <>
      <PageHeader
        title="GeoNeMo API explorer"
        description="Call any /v1 endpoint through the backend proxy. Paths are validated and restricted to the configured GeoNeMo base URL."
      />

      <ErrorBox message={error} />

      <div className="grid two">
        <Card title="Request">
          <form onSubmit={send}>
            <div className="form-grid">
              <Field label="Method">
                <select value={method} onChange={(event) => setMethod(event.target.value)}>
                  <option value="GET">GET</option>
                  <option value="POST">POST</option>
                </select>
              </Field>
              <Field label="Path" hint="Must start with /v1/">
                <input list="preset-paths" value={path} onChange={(event) => setPath(event.target.value)} required />
              </Field>
              <datalist id="preset-paths">
                {presets.map((preset) => (
                  <option key={preset} value={preset} />
                ))}
              </datalist>
              <button className="button primary" disabled={busy}>
                {busy ? "Sending" : "Send request"}
              </button>
            </div>

            {method === "GET" ? (
              <div style={{ marginTop: 12 }}>
                <Field label="Query parameters (JSON)">
                  <textarea className="textarea" rows={6} value={params} onChange={(event) => setParams(event.target.value)} spellCheck={false} />
                </Field>
              </div>
            ) : (
              <div style={{ marginTop: 12 }}>
                <Field label="Request body (JSON)">
                  <textarea className="textarea" rows={10} value={body} onChange={(event) => setBody(event.target.value)} spellCheck={false} />
                </Field>
              </div>
            )}
          </form>

          <div className="chip-list" style={{ marginTop: 14 }}>
            {presets.map((preset) => (
              <button
                key={preset}
                type="button"
                className={path === preset ? "chip active" : "chip"}
                onClick={() => setPath(preset)}
              >
                {preset.replace("/v1/", "")}
              </button>
            ))}
          </div>
        </Card>

        <Card
          title="Response"
          subtitle={elapsed === null ? "No request sent" : `${elapsed} ms through the proxy`}
          actions={result !== null ? <Badge tone="good">ok</Badge> : null}
        >
          {busy ? <Loading label="Waiting for GeoNeMo" /> : result !== null ? <JsonView value={result} maxHeight={620} /> : <Empty>Send a request to inspect the response.</Empty>}
        </Card>
      </div>
    </>
  );
}
