"use client";

import { useEffect, useState, type FormEvent } from "react";
import { Badge, Card, Empty, ErrorBox, Field, JsonView, Loading, PageHeader, Stat } from "@/components/ui";
import { array, formatError, geonemoDelete, geonemoGet, geonemoPost, geonemoPut, record } from "@/lib/api";

type EmbeddingModel = {
  id: string;
  name?: string;
  model_id?: string;
  dimension?: number;
  input_types?: string[];
  gateway_id?: string;
  requires_connection?: boolean;
  available?: boolean;
  unavailable_reason?: string | null;
};

type EmbeddingSetup = {
  id: string;
  name: string;
  is_default?: boolean;
  embedding?: Record<string, unknown>;
};

export default function EmbeddingsPage() {
  const [models, setModels] = useState<EmbeddingModel[]>([]);
  const [defaultData, setDefaultData] = useState<unknown>(null);
  const [setups, setSetups] = useState<EmbeddingSetup[]>([]);
  const [loading, setLoading] = useState(true);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const [setupName, setSetupName] = useState("");
  const [profileId, setProfileId] = useState("nemotron-vl");
  const [apiKey, setApiKey] = useState("");

  async function load() {
    setLoading(true);
    setError(null);
    const [modelsRes, defaultRes, setupsRes] = await Promise.allSettled([
      geonemoGet("/v1/embedding-models", { include_availability: "true" }),
      geonemoGet("/v1/embedding-default"),
      geonemoGet("/v1/embedding-setups"),
    ]);
    const errors: string[] = [];
    if (modelsRes.status === "fulfilled") {
      const items = array(record(modelsRes.value)?.items) as EmbeddingModel[];
      setModels(items);
      if (items.length && !items.some((m) => m.id === profileId)) {
        setProfileId(items[0].id);
      }
    } else {
      errors.push(`Models: ${formatError(modelsRes.reason)}`);
    }
    if (defaultRes.status === "fulfilled") setDefaultData(defaultRes.value);
    else errors.push(`Default: ${formatError(defaultRes.reason)}`);
    if (setupsRes.status === "fulfilled") {
      setSetups(array(record(setupsRes.value)?.items) as EmbeddingSetup[]);
    } else {
      errors.push(`Setups: ${formatError(setupsRes.reason)}`);
    }
    if (errors.length) setError(errors.join(" | "));
    setLoading(false);
  }

  useEffect(() => {
    load();
  }, []);

  async function setDefaultModel(id: string | null) {
    setBusy(true);
    setError(null);
    try {
      await geonemoPut("/v1/embedding-default", {
        embedding: id ? { profile_id: id } : null,
      });
      await load();
    } catch (exc) {
      setError(formatError(exc));
    } finally {
      setBusy(false);
    }
  }

  async function createSetup(event: FormEvent) {
    event.preventDefault();
    if (!setupName.trim() || !profileId) return;
    setBusy(true);
    setError(null);
    try {
      const embedding: Record<string, unknown> = { profile_id: profileId };
      if (apiKey.trim()) embedding.api_key = apiKey.trim();
      await geonemoPost("/v1/embedding-setups", { name: setupName.trim(), embedding });
      setSetupName("");
      setApiKey("");
      await load();
    } catch (exc) {
      setError(formatError(exc));
    } finally {
      setBusy(false);
    }
  }

  async function makeDefaultSetup(id: string) {
    setBusy(true);
    setError(null);
    try {
      await geonemoPost(`/v1/embedding-setups/${encodeURIComponent(id)}/default`, {});
      await load();
    } catch (exc) {
      setError(formatError(exc));
    } finally {
      setBusy(false);
    }
  }

  async function deleteSetup(id: string) {
    setBusy(true);
    setError(null);
    try {
      await geonemoDelete(`/v1/embedding-setups/${encodeURIComponent(id)}`);
      await load();
    } catch (exc) {
      setError(formatError(exc));
    } finally {
      setBusy(false);
    }
  }

  const availableCount = models.filter((m) => m.available).length;
  const activeDefault = record(record(defaultData)?.embedding);

  return (
    <>
      <PageHeader
        title="Embeddings & Connections"
        description="Inspect embedding models, manage saved provider setups, and set your default embedding model."
        actions={
          <button className="button primary" onClick={load} disabled={loading || busy}>
            {loading ? "Loading" : "Refresh"}
          </button>
        }
      />

      <ErrorBox message={error} />

      <div className="grid stats">
        <Stat label="Models" value={models.length} detail={`${availableCount} available`} tone="info" />
        <Stat
          label="Default profile"
          value={String(activeDefault?.profile_id ?? "None")}
          detail="From /v1/embedding-default"
          tone={activeDefault?.profile_id ? "good" : "warn"}
        />
        <Stat label="Saved setups" value={setups.length} detail="From /v1/embedding-setups" />
      </div>

      <div className="grid two" style={{ marginTop: 16 }}>
        <Card title="Embedding models">
          {loading ? (
            <Loading />
          ) : models.length === 0 ? (
            <Empty>No embedding models returned.</Empty>
          ) : (
            <div className="stack">
              {models.map((m) => (
                <div key={m.id} className="list-item" style={{ display: "grid", gap: 6 }}>
                  <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 8 }}>
                    <strong>{m.name || m.id}</strong>
                    <Badge tone={m.available ? "good" : "warn"}>
                      {m.available ? "available" : "unavailable"}
                    </Badge>
                  </div>
                  <small className="muted">
                    <code>{m.id}</code> · dim {m.dimension ?? "?"} · gateway: {m.gateway_id ?? "—"} · inputs:{" "}
                    {(m.input_types || []).join(", ") || "—"}
                  </small>
                  {m.unavailable_reason ? <small className="muted">{m.unavailable_reason}</small> : null}
                  <div>
                    <button
                      type="button"
                      className="button"
                      disabled={busy || !m.available}
                      onClick={() => setDefaultModel(m.id)}
                    >
                      Set as default
                    </button>
                  </div>
                </div>
              ))}
            </div>
          )}
        </Card>

        <div className="stack">
          <Card title="Create embedding setup">
            <form onSubmit={createSetup}>
              <div className="form-grid">
                <Field label="Setup name">
                  <input
                    value={setupName}
                    onChange={(event) => setSetupName(event.target.value)}
                    placeholder="my-nemotron-setup"
                    required
                  />
                </Field>
                <Field label="Model profile">
                  <select value={profileId} onChange={(event) => setProfileId(event.target.value)}>
                    {models.map((m) => (
                      <option key={m.id} value={m.id}>
                        {m.id} {m.available ? "" : "(unavailable)"}
                      </option>
                    ))}
                  </select>
                </Field>
                <Field label="Provider API key (optional)" hint="Required if requires_connection is true">
                  <input
                    type="password"
                    value={apiKey}
                    onChange={(event) => setApiKey(event.target.value)}
                    placeholder="nvapi-..."
                  />
                </Field>
                <button className="button primary" disabled={busy || !setupName.trim()}>
                  {busy ? "Saving" : "Save setup"}
                </button>
              </div>
            </form>
          </Card>

          <Card
            title="Saved setups"
            actions={
              activeDefault?.profile_id ? (
                <button type="button" className="button" disabled={busy} onClick={() => setDefaultModel(null)}>
                  Clear default
                </button>
              ) : null
            }
          >
            {loading ? (
              <Loading />
            ) : setups.length === 0 ? (
              <Empty>No saved embedding setups yet.</Empty>
            ) : (
              <div className="stack">
                {setups.map((s) => (
                  <div key={s.id} className="list-item" style={{ display: "grid", gap: 6 }}>
                    <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                      <strong>{s.name}</strong>
                      {s.is_default ? <Badge tone="good">default</Badge> : null}
                    </div>
                    <small className="muted">
                      <code>{s.id}</code> · profile: {String(s.embedding?.profile_id ?? "—")}
                    </small>
                    <div style={{ display: "flex", gap: 8 }}>
                      <button
                        type="button"
                        className="button"
                        disabled={busy || s.is_default}
                        onClick={() => makeDefaultSetup(s.id)}
                      >
                        Make default
                      </button>
                      <button type="button" className="button" disabled={busy} onClick={() => deleteSetup(s.id)}>
                        Delete
                      </button>
                    </div>
                  </div>
                ))}
              </div>
            )}
            {defaultData ? (
              <details style={{ marginTop: 14 }}>
                <summary className="muted small">Default selection JSON</summary>
                <JsonView value={defaultData} />
              </details>
            ) : null}
          </Card>
        </div>
      </div>
    </>
  );
}
