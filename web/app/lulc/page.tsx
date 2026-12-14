"use client";

import { useEffect, useMemo, useRef, useState, type FormEvent } from "react";
import { Badge, Card, Empty, ErrorBox, Field, JsonView, Loading, PageHeader, Stat } from "@/components/ui";
import { ApiError, api, formatError, jsonBody } from "@/lib/api";

type Project = { id: string; name: string; created_at: string };
type Image = { id: string; filename: string; size: number; info?: Record<string, unknown>; created_at: string };
type Run = {
  id: string;
  status: string;
  error?: string | null;
  tiles_done: number;
  tiles_total: number;
  engine: string;
  model_pack?: string | null;
  params?: Record<string, unknown>;
  result?: LulcResult | null;
  files?: Record<string, string>;
  created_at: string;
  updated_at: string;
};
type LulcResult = {
  backend?: string;
  embedding_model?: string;
  n_clusters?: number;
  classes?: { key: string; label: string; color: number[] }[];
  class_pixels?: Record<string, number>;
  class_area_m2?: Record<string, number>;
  seconds?: number;
  tiles?: number;
};
type ProjectDetail = Project & { images: Image[]; runs: Run[] };
type ModelPack = { key: string; label: string };
type Engine = {
  key: string;
  label: string;
  enabled: boolean;
  model_packs: ModelPack[];
  default_model_pack?: string | null;
};
type ModelsResponse = { default: string; engines: Engine[] };
type UiConfig = { max_upload_bytes: number; allowed_extensions: string[]; poll_interval_ms: number };

function color(rgb: number[] | undefined): string {
  if (!rgb || rgb.length < 3) return "#64748b";
  return `rgb(${rgb[0]}, ${rgb[1]}, ${rgb[2]})`;
}

function bytes(value: number): string {
  if (value > 1024 ** 3) return `${(value / 1024 ** 3).toFixed(2)} GiB`;
  if (value > 1024 ** 2) return `${(value / 1024 ** 2).toFixed(1)} MiB`;
  return `${Math.round(value / 1024)} KiB`;
}

export default function LulcPage() {
  const [projects, setProjects] = useState<Project[]>([]);
  const [projectId, setProjectId] = useState("");
  const [detail, setDetail] = useState<ProjectDetail | null>(null);
  const [models, setModels] = useState<ModelsResponse | null>(null);
  const [config, setConfig] = useState<UiConfig | null>(null);
  const [newProject, setNewProject] = useState("");
  const [imageId, setImageId] = useState("");
  const [engineKey, setEngineKey] = useState("geonemo_lulc");
  const [pack, setPack] = useState("nemotron");
  const [clusters, setClusters] = useState(5);
  const [seed, setSeed] = useState(42);
  const [tileSize, setTileSize] = useState(512);
  const [selectedRun, setSelectedRun] = useState("");
  const [uploading, setUploading] = useState(false);
  const [progress, setProgress] = useState(0);
  const [busy, setBusy] = useState(false);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const fileRef = useRef<HTMLInputElement>(null);

  const engine = useMemo(
    () => models?.engines.find((item) => item.key === engineKey) ?? models?.engines[0],
    [models, engineKey],
  );

  async function loadMeta() {
    try {
      const [modelsData, configData, projectsData] = await Promise.all([
        api<ModelsResponse>("/api/models"),
        api<UiConfig>("/api/config"),
        api<Project[]>("/api/projects"),
      ]);
      setModels(modelsData);
      setConfig(configData);
      setProjects(projectsData);
      const firstEngine = modelsData.engines[0];
      if (firstEngine) {
        setEngineKey(firstEngine.key);
        const firstPack = firstEngine.model_packs[0]?.key;
        if (firstPack) setPack(firstPack);
      }
      if (!projectId && projectsData.length) setProjectId(projectsData[0].id);
    } catch (exc) {
      setError(formatError(exc));
    } finally {
      setLoading(false);
    }
  }

  async function loadDetail(id: string) {
    if (!id) {
      setDetail(null);
      return;
    }
    try {
      const data = await api<ProjectDetail>(`/api/projects/${id}`);
      setDetail(data);
      if (!imageId && data.images.length) setImageId(data.images[0].id);
      if (!selectedRun && data.runs.length) setSelectedRun(data.runs[0].id);
    } catch (exc) {
      setError(formatError(exc));
    }
  }

  useEffect(() => {
    loadMeta();
  }, []);

  useEffect(() => {
    loadDetail(projectId);
  }, [projectId]);

  const activeRuns = detail?.runs.filter((run) => run.status === "queued" || run.status === "running") || [];

  useEffect(() => {
    if (!projectId || activeRuns.length === 0) return;
    const timer = setInterval(() => loadDetail(projectId), config?.poll_interval_ms || 2000);
    return () => clearInterval(timer);
  }, [projectId, activeRuns.length, config?.poll_interval_ms]);

  async function createProject(event: FormEvent) {
    event.preventDefault();
    if (!newProject.trim()) return;
    setBusy(true);
    setError(null);
    try {
      const project = await api<Project>("/api/projects", jsonBody({ name: newProject.trim() }));
      setProjects((current) => [project, ...current]);
      setNewProject("");
      setProjectId(project.id);
    } catch (exc) {
      setError(formatError(exc));
    } finally {
      setBusy(false);
    }
  }

  function upload() {
    const file = fileRef.current?.files?.[0];
    if (!file || !projectId) return;
    setUploading(true);
    setProgress(0);
    setError(null);
    const query = new URLSearchParams({ filename: file.name });
    const request = new XMLHttpRequest();
    request.open("POST", `/api/projects/${projectId}/images?${query.toString()}`);
    request.setRequestHeader("Content-Type", "application/octet-stream");
    request.upload.onprogress = (event) => {
      if (event.lengthComputable) setProgress(Math.round((event.loaded / event.total) * 100));
    };
    request.onload = () => {
      setUploading(false);
      if (request.status >= 200 && request.status < 300) {
        const image = JSON.parse(request.responseText) as Image;
        setImageId(image.id);
        if (fileRef.current) fileRef.current.value = "";
        setProgress(100);
        loadDetail(projectId);
      } else {
        try {
          const body = JSON.parse(request.responseText);
          setError(body.detail || `Upload failed (${request.status})`);
        } catch {
          setError(`Upload failed (${request.status})`);
        }
      }
    };
    request.onerror = () => {
      setUploading(false);
      setError("Upload failed. Is the GPU server reachable over SSH?");
    };
    request.send(file);
  }

  async function createRun(event: FormEvent) {
    event.preventDefault();
    if (!projectId || !imageId || !engine) return;
    setBusy(true);
    setError(null);
    try {
      const run = await api<Run>(`/api/projects/${projectId}/runs`, jsonBody({
        image_id: imageId,
        engine: engine.key,
        model_pack: pack || undefined,
        params: { n_clusters: clusters, seed, tile_size: tileSize },
      }));
      setSelectedRun(run.id);
      await loadDetail(projectId);
    } catch (exc) {
      setError(exc instanceof ApiError && exc.status === 502 ? `${exc.message}\n\nThe GPU worker is unreachable.` : formatError(exc));
    } finally {
      setBusy(false);
    }
  }

  async function deleteProject() {
    if (!projectId || !detail) return;
    if (!confirm(`Delete project “${detail.name}” and all runs?`)) return;
    setBusy(true);
    setError(null);
    try {
      await api(`/api/projects/${projectId}`, { method: "DELETE" });
      const remaining = projects.filter((item) => item.id !== projectId);
      setProjects(remaining);
      setProjectId(remaining[0]?.id || "");
      setDetail(null);
      setImageId("");
      setSelectedRun("");
    } catch (exc) {
      setError(formatError(exc));
    } finally {
      setBusy(false);
    }
  }

  const run = detail?.runs.find((item) => item.id === selectedRun) || detail?.runs[0] || null;
  const result = run?.result || null;
  const totalArea = result?.class_area_m2
    ? Object.values(result.class_area_m2).reduce((sum, value) => sum + value, 0)
    : 0;

  return (
    <>
      <PageHeader
        title="Land cover"
        description="Upload a GeoTIFF, classify it into five land-cover classes and download the mask, overlay and vectors."
        actions={
          <button className="button" onClick={() => projectId && loadDetail(projectId)} disabled={!projectId}>
            Refresh
          </button>
        }
      />

      <ErrorBox message={error} />

      {loading ? (
        <Loading label="Loading workspace" />
      ) : (
        <div className="stack">
          <Card title="Project" subtitle="Records stay on this host; images are streamed to the GPU server.">
            <div className="form-grid">
              <Field label="Existing project">
                <select
                  value={projectId}
                  onChange={(event) => {
                    setProjectId(event.target.value);
                    setImageId("");
                    setSelectedRun("");
                  }}
                >
                  <option value="">Select a project</option>
                  {projects.map((project) => (
                    <option key={project.id} value={project.id}>
                      {project.name}
                    </option>
                  ))}
                </select>
              </Field>
              <Field label="New project">
                <input value={newProject} onChange={(event) => setNewProject(event.target.value)} placeholder="Project name" />
              </Field>
              <button className="button" onClick={createProject} disabled={busy || !newProject.trim()}>
                Create project
              </button>
              <button className="button danger" onClick={deleteProject} disabled={busy || !projectId}>
                Delete project
              </button>
            </div>
          </Card>

          {!projectId ? (
            <Empty>Create or select a project to upload imagery.</Empty>
          ) : (
            <>
              <div className="grid two">
                <Card title="Upload image" subtitle={`Allowed: ${(config?.allowed_extensions || []).join(", ")} · max ${config ? bytes(config.max_upload_bytes) : "—"}`}>
                  <div className="stack">
                    <Field label="GeoTIFF">
                      <input ref={fileRef} type="file" accept=".tif,.tiff" />
                    </Field>
                    <div className="row">
                      <button className="button primary" onClick={upload} disabled={uploading}>
                        {uploading ? `Uploading ${progress}%` : "Upload to GPU server"}
                      </button>
                      <span className="muted small">{detail?.images.length || 0} image(s) in this project</span>
                    </div>
                    {uploading ? (
                      <div className="progress">
                        <div style={{ width: `${progress}%` }} />
                      </div>
                    ) : null}
                  </div>
                </Card>

                <Card title="Run configuration" subtitle="Tiles are embedded, clustered and mapped to five classes.">
                  <form onSubmit={createRun}>
                    <div className="form-grid">
                      <Field label="Image">
                        <select value={imageId} onChange={(event) => setImageId(event.target.value)}>
                          <option value="">Select image</option>
                          {(detail?.images || []).map((image) => (
                            <option key={image.id} value={image.id}>
                              {image.filename} ({bytes(image.size)})
                            </option>
                          ))}
                        </select>
                      </Field>
                      <Field label="Engine">
                        <select value={engineKey} onChange={(event) => setEngineKey(event.target.value)}>
                          {(models?.engines || []).filter((item) => item.enabled).map((item) => (
                            <option key={item.key} value={item.key}>{item.label}</option>
                          ))}
                        </select>
                      </Field>
                      <Field label="Embedding pack">
                        <select value={pack} onChange={(event) => setPack(event.target.value)}>
                          {(engine?.model_packs || []).map((item) => (
                            <option key={item.key} value={item.key}>{item.label}</option>
                          ))}
                        </select>
                      </Field>
                      <Field label="Clusters" hint="Maximum 5">
                        <input type="number" min={1} max={5} value={clusters} onChange={(event) => setClusters(Number(event.target.value))} />
                      </Field>
                      <Field label="Seed">
                        <input type="number" value={seed} onChange={(event) => setSeed(Number(event.target.value))} />
                      </Field>
                      <Field label="Tile size">
                        <input type="number" min={64} max={4096} step={64} value={tileSize} onChange={(event) => setTileSize(Number(event.target.value))} />
                      </Field>
                      <button className="button primary" disabled={busy || !imageId}>
                        {busy ? "Starting" : "Start run"}
                      </button>
                    </div>
                  </form>
                </Card>
              </div>

              <Card
                title="Runs"
                subtitle={activeRuns.length ? `${activeRuns.length} active` : `${detail?.runs.length || 0} total`}
                actions={<Badge tone={activeRuns.length ? "warn" : "neutral"}>{activeRuns.length ? "Running" : "Idle"}</Badge>}
              >
                {detail?.runs.length ? (
                  <div className="table-wrap">
                    <table>
                      <thead>
                        <tr>
                          <th>Run</th>
                          <th>Status</th>
                          <th>Progress</th>
                          <th>Engine</th>
                          <th>Created</th>
                        </tr>
                      </thead>
                      <tbody>
                        {detail.runs.map((item) => (
                          <tr key={item.id} onClick={() => setSelectedRun(item.id)} style={{ cursor: "pointer" }}>
                            <td><code>{item.id.slice(0, 8)}</code></td>
                            <td>
                              <Badge tone={item.status === "completed" ? "good" : item.status === "failed" ? "bad" : "warn"}>
                                {item.status}
                              </Badge>
                            </td>
                            <td>{item.tiles_total ? `${item.tiles_done}/${item.tiles_total}` : "—"}</td>
                            <td className="muted">{item.engine}{item.model_pack ? ` · ${item.model_pack}` : ""}</td>
                            <td className="muted small mono">{item.created_at.replace("T", " ").replace(/\+00:00$/, " UTC")}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                ) : (
                  <Empty>No runs yet. Upload an image and start a run.</Empty>
                )}
              </Card>

              {run ? (
                <Card
                  title="Result"
                  subtitle={`Run ${run.id.slice(0, 8)}`}
                  actions={<Badge tone={run.status === "completed" ? "good" : run.status === "failed" ? "bad" : "warn"}>{run.status}</Badge>}
                >
                  {run.status === "failed" ? <ErrorBox message={run.error || "Run failed"} /> : null}
                  {run.status !== "completed" && run.status !== "failed" ? (
                    <div className="stack">
                      <div className="progress">
                        <div style={{ width: `${run.tiles_total ? (run.tiles_done / run.tiles_total) * 100 : 0}%` }} />
                      </div>
                      <p className="muted small">
                        {run.tiles_total ? `${run.tiles_done} of ${run.tiles_total} tiles` : "Waiting for the GPU worker"}
                      </p>
                    </div>
                  ) : null}

                  {run.files ? (
                    <div className="result-split">
                      <div className="figure">
                        <img src={run.files.overlay || `/api/runs/${run.id}/files/overlay`} alt="Land-cover overlay" />
                      </div>
                      <div className="stack">
                        {result ? (
                          <div>
                            <div className="small faint" style={{ marginBottom: 8 }}>Classes</div>
                            <div className="legend-col">
                              {(result.classes || []).map((item) => {
                                const area = result.class_area_m2?.[item.key];
                                return (
                                  <span className="legend-item" key={item.key}>
                                    <span className="legend-name">
                                      <span className="swatch" style={{ background: color(item.color) }} />
                                      {item.label}
                                    </span>
                                    <span className="mono muted">
                                      {area !== undefined ? `${(area / 1_000_000).toFixed(2)} km²` : "—"}
                                    </span>
                                  </span>
                                );
                              })}
                            </div>
                          </div>
                        ) : null}
                        <div>
                          <div className="small faint" style={{ marginBottom: 8 }}>Downloads</div>
                          <div className="row">
                            {Object.entries(run.files).map(([kind, href]) => (
                              <a className="button" key={kind} href={href} target="_blank" rel="noreferrer">
                                {kind}
                              </a>
                            ))}
                          </div>
                        </div>
                      </div>
                    </div>
                  ) : null}

                  {result ? (
                    <>
                      <div className="grid stats" style={{ marginTop: 20 }}>
                        <Stat label="Mapped area" value={`${(totalArea / 1_000_000).toFixed(2)} km²`} tone="info" />
                        <Stat label="Tiles" value={result.tiles ?? "—"} detail={`${result.n_clusters ?? "—"} clusters`} />
                        <Stat label="Backend" value={result.backend || "—"} detail={result.embedding_model || ""} />
                        <Stat label="Runtime" value={result.seconds ? `${result.seconds} s` : "—"} />
                      </div>
                      <details style={{ marginTop: 16 }}>
                        <summary>Result metrics</summary>
                        <div style={{ marginTop: 8 }}>
                          <JsonView value={result} maxHeight={360} />
                        </div>
                      </details>
                    </>
                  ) : null}

                  {run.params ? (
                    <details style={{ marginTop: 12 }}>
                      <summary>Run parameters</summary>
                      <div style={{ marginTop: 8 }}>
                        <JsonView value={run.params} maxHeight={260} />
                      </div>
                    </details>
                  ) : null}
                </Card>
              ) : null}
            </>
          )}
        </div>
      )}
    </>
  );
}
