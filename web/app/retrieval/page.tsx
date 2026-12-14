"use client";

import { useEffect, useState, type FormEvent } from "react";
import { Badge, Card, Empty, ErrorBox, Field, JsonView, Loading, PageHeader } from "@/components/ui";
import { formatError, geonemoGet, geonemoPost, isDisabled } from "@/lib/api";

const defaultBody = {
  corpus_id: "",
  profile_id: "",
  queries: { q: { text: "flooded cropland" } },
  limit: 10,
};

export default function RetrievalPage() {
  const [state, setState] = useState<"loading" | "disabled" | "ready">("loading");
  const [reason, setReason] = useState("");
  const [contracts, setContracts] = useState<unknown>(null);
  const [corpora, setCorpora] = useState<unknown>(null);
  const [body, setBody] = useState(JSON.stringify(defaultBody, null, 2));
  const [result, setResult] = useState<unknown>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  async function load() {
    setState("loading");
    setError(null);
    try {
      const [contractData, corporaData] = await Promise.all([
        geonemoGet("/v1/retrieval/contracts"),
        geonemoGet("/v1/retrieval/corpora", { limit: 64 }),
      ]);
      setContracts(contractData);
      setCorpora(corporaData);
      setState("ready");
    } catch (exc) {
      if (isDisabled(exc)) {
        setReason(formatError(exc));
        setState("disabled");
      } else {
        setError(formatError(exc));
        setState("ready");
      }
    }
  }

  async function search(event: FormEvent) {
    event.preventDefault();
    setBusy(true);
    setError(null);
    setResult(null);
    try {
      setResult(await geonemoPost("/v1/retrieval/search", JSON.parse(body)));
    } catch (exc) {
      setError(exc instanceof SyntaxError ? `Invalid JSON: ${exc.message}` : formatError(exc));
    } finally {
      setBusy(false);
    }
  }

  useEffect(() => {
    load();
  }, []);

  return (
    <>
      <PageHeader
        title="Retrieval"
        description="Embedding-based similarity search over catalog and knowledge sources, such as finding scenes that look like a reference chip."
        actions={
          <button className="button" onClick={load} disabled={state === "loading"}>
            Refresh
          </button>
        }
      />

      <ErrorBox message={error} />

      {state === "loading" ? (
        <Loading />
      ) : state === "disabled" ? (
        <Card title="Not enabled in this deployment" actions={<Badge tone="neutral">disabled</Badge>}>
          <div className="stack">
            <p className="muted">
              GeoNeMo reports: <code>{reason.replace(/^GeoNeMo returned HTTP \d+: /, "")}</code>
            </p>
            <div>
              <div className="kv">
                <span>Vector index</span>
                <span>Milvus (runs in Docker; even the small CPU index lives in Milvus)</span>
              </div>
              <div className="kv">
                <span>Embedding model</span>
                <span>Clay on a GPU Triton server, or Nemotron-VL (NVIDIA Build or self-hosted)</span>
              </div>
              <div className="kv">
                <span>Reading GeoTIFFs</span>
                <span>NVIDIA cuGeo library, which needs access to its repository</span>
              </div>
              <div className="kv">
                <span>Configuration</span>
                <code>GEONEMO_RETRIEVAL_CONFIG_FILE</code>
              </div>
            </div>
            <p className="muted small">
              Catalog search, media, layers and the knowledge base work without retrieval.
            </p>
          </div>
        </Card>
      ) : (
        <>
          <div className="grid two">
            <Card title="Contracts">{contracts ? <JsonView value={contracts} maxHeight={260} /> : <Empty>None</Empty>}</Card>
            <Card title="Corpora">{corpora ? <JsonView value={corpora} maxHeight={260} /> : <Empty>None</Empty>}</Card>
          </div>
          <div className="grid two" style={{ marginTop: 16 }}>
            <Card title="Search request">
              <form onSubmit={search}>
                <Field label="Request body">
                  <textarea className="textarea" rows={12} value={body} onChange={(event) => setBody(event.target.value)} spellCheck={false} />
                </Field>
                <div className="toolbar">
                  <button className="button primary" disabled={busy}>
                    {busy ? "Searching" : "Search"}
                  </button>
                </div>
              </form>
            </Card>
            <Card title="Results">{result ? <JsonView value={result} maxHeight={520} /> : <Empty>Run a search to see matches.</Empty>}</Card>
          </div>
        </>
      )}
    </>
  );
}
