"use client";

import { useEffect, useState, type FormEvent } from "react";
import { Badge, Card, Empty, ErrorBox, Field, Loading, PageHeader } from "@/components/ui";
import { Markdown } from "@/components/markdown";
import { formatError, geonemoGet, geonemoPost, record } from "@/lib/api";

type Measure = { value: unknown; unit?: string; method?: string };
type Finding = {
  artifact_id: string;
  kind?: string;
  title?: string;
  summary?: string;
  confidence?: number;
  created_at?: string;
  valid_time?: { from?: string | null; to?: string | null };
  subject?: string;
  measures?: Record<string, Measure>;
  evidence?: { uri: string; role?: string }[];
  source?: { name?: string; version?: string };
  markdown?: string;
};
type Project = { project_id: string; artifact_count: number };

function body(markdown?: string): string {
  // Canonical GKB Markdown starts with YAML front matter; show only the document body.
  if (!markdown) return "";
  const match = markdown.match(/^---\n[\s\S]*?\n---\n?/);
  return match ? markdown.slice(match[0].length).trim() : markdown;
}

function day(value?: string | null): string {
  return value ? value.replace("T", " ").replace(/\.\d+/, "").replace(/(\+00:00|Z)$/, " UTC") : "—";
}

export default function GkbPage() {
  const [projects, setProjects] = useState<Project[]>([]);
  const [projectId, setProjectId] = useState("");
  const [text, setText] = useState("");
  const [findings, setFindings] = useState<Finding[]>([]);
  const [selected, setSelected] = useState<Finding | null>(null);
  const [searched, setSearched] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  async function loadProjects() {
    try {
      const data = await geonemoGet("/v1/gkb/projects", { limit: 64 });
      const list = (record(data)?.items ?? []) as Project[];
      setProjects(list);
      if (!projectId && list.length) {
        setProjectId(list[0].project_id);
        search(undefined, list[0].project_id);
      }
    } catch (exc) {
      setError(formatError(exc));
    }
  }

  async function search(event?: FormEvent, project = projectId) {
    event?.preventDefault();
    setBusy(true);
    setError(null);
    try {
      const query: Record<string, unknown> = { limit: 50 };
      if (text.trim()) query.text = text.trim();
      if (project) query.project_id = project;
      const data = await geonemoPost("/v1/gkb/query", query);
      const hits = (record(data)?.hits ?? []) as { metadata?: Finding; markdown?: string }[];
      const list = hits.map((hit) => ({ ...(hit.metadata as Finding), markdown: hit.markdown }));
      setFindings(list);
      setSelected(list[0] ?? null);
      setSearched(true);
    } catch (exc) {
      setError(formatError(exc));
    } finally {
      setBusy(false);
    }
  }

  useEffect(() => {
    loadProjects();
  }, []);

  return (
    <>
      <PageHeader
        title="Knowledge"
        description="Findings published to GeoNeMo's Geospatial Knowledge Base, each with its evidence, measures and limitations."
        actions={
          <button className="button" onClick={() => search()} disabled={busy}>
            {busy ? "Loading" : "Refresh"}
          </button>
        }
      />

      <ErrorBox message={error} />

      <Card>
        <form onSubmit={search}>
          <div className="form-grid">
            <Field label="Project">
              <select value={projectId} onChange={(event) => setProjectId(event.target.value)}>
                <option value="">All projects</option>
                {projects.map((project) => (
                  <option key={project.project_id} value={project.project_id}>
                    {project.project_id} ({project.artifact_count})
                  </option>
                ))}
              </select>
            </Field>
            <Field label="Text">
              <input value={text} onChange={(event) => setText(event.target.value)} placeholder="Leave empty to list all" />
            </Field>
            <button className="button primary" disabled={busy}>
              {busy ? "Searching" : "Search"}
            </button>
          </div>
        </form>
      </Card>

      <div className="split list-detail" style={{ marginTop: 16 }}>
        <Card title="Findings" subtitle={searched ? `${findings.length} found` : "Searching"}>
          {busy && !findings.length ? (
            <Loading />
          ) : findings.length ? (
            <div className="list">
              {findings.map((finding) => (
                <button
                  type="button"
                  key={finding.artifact_id}
                  className={selected?.artifact_id === finding.artifact_id ? "list-item active" : "list-item"}
                  onClick={() => setSelected(finding)}
                >
                  <strong>{finding.title ?? finding.artifact_id}</strong>
                  <small>
                    {finding.kind ?? "finding"} · {day(finding.created_at)}
                  </small>
                </button>
              ))}
            </div>
          ) : (
            <Empty>No findings match.</Empty>
          )}
        </Card>

        <Card
          title={selected?.title ?? "Finding"}
          subtitle={selected ? selected.artifact_id : "Choose a finding"}
          actions={selected?.kind ? <Badge tone="info">{selected.kind}</Badge> : null}
        >
          {!selected ? (
            <Empty>Choose a finding to read it.</Empty>
          ) : (
            <div className="stack">
              {selected.summary ? <p>{selected.summary}</p> : null}
              <div>
                <div className="kv">
                  <span>Confidence</span>
                  <span>{selected.confidence ?? "—"}</span>
                </div>
                <div className="kv">
                  <span>Valid time</span>
                  <span className="mono">{day(selected.valid_time?.from)}</span>
                </div>
                <div className="kv">
                  <span>Published by</span>
                  <span className="mono">
                    {selected.source?.name ?? "—"}
                    {selected.source?.version ? ` ${selected.source.version}` : ""}
                  </span>
                </div>
                {selected.subject ? (
                  <div className="kv">
                    <span>Subject</span>
                    <code>{selected.subject}</code>
                  </div>
                ) : null}
              </div>
              {selected.measures && Object.keys(selected.measures).length ? (
                <div className="table-wrap">
                  <table>
                    <thead>
                      <tr>
                        <th>Measure</th>
                        <th>Value</th>
                        <th>Method</th>
                      </tr>
                    </thead>
                    <tbody>
                      {Object.entries(selected.measures).map(([name, measure]) => (
                        <tr key={name}>
                          <td>{name.replaceAll("_", " ")}</td>
                          <td className="mono">
                            {String(measure.value)} {measure.unit ?? ""}
                          </td>
                          <td className="muted small">{measure.method ?? "—"}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              ) : null}
              {selected.markdown ? <Markdown>{body(selected.markdown)}</Markdown> : null}
            </div>
          )}
        </Card>
      </div>
    </>
  );
}
