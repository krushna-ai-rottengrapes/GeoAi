"use client";

import { useEffect, useState } from "react";
import { Badge, Card, Empty, ErrorBox, Loading, PageHeader, Stat } from "@/components/ui";
import { formatError, geonemoGet, isDisabled, record } from "@/lib/api";

type Check = { name: string; state: string; detail?: string | null; latency_ms?: number | null };
type Incident = {
  incident_id: string;
  service_id: string;
  opened_at?: string;
  recovered_at?: string | null;
  worst_state?: string;
  current_state?: string;
  status?: string;
};

// Why a check is not "ready" in this deployment, in plain words.
const EXPLAIN: Record<string, string> = {
  "embedding-retrieval": "Retrieval is switched off (needs Milvus, an embedding model and cuGeo)",
  "retrieval-worker": "Retrieval is switched off",
  "vessel-tools-postgres": "Vessel detection needs NVIDIA's private registry and NeMo Platform",
  "vessel-platform": "Vessel detection needs NVIDIA's private registry and NeMo Platform",
  "vessel-platform-jobs": "Vessel detection needs NVIDIA's private registry and NeMo Platform",
  "vessel-controller": "Vessel detection needs NVIDIA's private registry and NeMo Platform",
  phoenix: "Optional tracing UI (Arize Phoenix); not installed here",
};

function tone(state: string): "good" | "warn" | "bad" | "neutral" {
  if (state === "ready") return "good";
  if (state === "disabled") return "neutral";
  if (state === "failed") return "bad";
  return "warn";
}

function when(value?: string | null): string {
  return value ? value.replace("T", " ").replace(/\.\d+/, "").replace(/(\+00:00|Z)$/, " UTC") : "—";
}

export default function StatusPage() {
  const [checks, setChecks] = useState<Check[]>([]);
  const [overall, setOverall] = useState<string>("");
  const [incidents, setIncidents] = useState<Incident[]>([]);
  const [gpuNote, setGpuNote] = useState<string>("");
  const [loading, setLoading] = useState(true);
  const [auto, setAuto] = useState(true);
  const [error, setError] = useState<string | null>(null);

  async function load() {
    setLoading(true);
    setError(null);
    const [readyRes, incidentsRes, gpuRes] = await Promise.allSettled([
      geonemoGet("/v1/health/ready"),
      geonemoGet("/v1/status/incidents", { limit: 20 }),
      geonemoGet("/v1/status/gpus"),
    ]);
    const errors: string[] = [];
    if (readyRes.status === "fulfilled") {
      const body = record(readyRes.value);
      setOverall(String(body?.status ?? ""));
      setChecks((Array.isArray(body?.checks) ? body?.checks : []) as Check[]);
    } else {
      errors.push(`Readiness: ${formatError(readyRes.reason)}`);
    }
    if (incidentsRes.status === "fulfilled") {
      const items = record(incidentsRes.value)?.items;
      setIncidents((Array.isArray(items) ? items : []) as Incident[]);
    } else {
      errors.push(`Incidents: ${formatError(incidentsRes.reason)}`);
    }
    if (gpuRes.status === "fulfilled") {
      setGpuNote("GPU admission is configured");
    } else if (isDisabled(gpuRes.reason)) {
      setGpuNote(
        "GPU admission is part of NeMo Platform, which this deployment does not run. VistaFlow runs its models on its own GPU worker instead.",
      );
    } else {
      errors.push(`GPUs: ${formatError(gpuRes.reason)}`);
    }
    setError(errors.length ? errors.join(" | ") : null);
    setLoading(false);
  }

  useEffect(() => {
    load();
  }, []);

  useEffect(() => {
    if (!auto) return;
    const timer = setInterval(load, 30000);
    return () => clearInterval(timer);
  }, [auto]);

  const ready = checks.filter((check) => check.state === "ready").length;
  const disabled = checks.filter((check) => check.state === "disabled").length;
  const problems = checks.filter((check) => check.state !== "ready" && check.state !== "disabled");
  const open = incidents.filter((incident) => incident.status !== "closed").length;

  return (
    <>
      <PageHeader
        title="Status"
        description="GeoNeMo's own readiness checks, its incident history and what is switched off in this deployment."
        actions={
          <>
            <button className="button" onClick={() => setAuto(!auto)}>
              Auto refresh {auto ? "on" : "off"}
            </button>
            <button className="button primary" onClick={load} disabled={loading}>
              {loading ? "Refreshing" : "Refresh"}
            </button>
          </>
        }
      />

      <ErrorBox message={error} />

      <div className="grid stats">
        <Stat
          label="Overall"
          value={overall ? overall[0].toUpperCase() + overall.slice(1) : "—"}
          detail="From /v1/health/ready"
          tone={overall === "ready" ? "good" : overall === "degraded" ? "warn" : "bad"}
        />
        <Stat label="Ready" value={ready} detail={`of ${checks.length} checks`} tone="good" />
        <Stat label="Switched off" value={disabled} detail="Not part of this deployment" />
        <Stat label="Open incidents" value={open} detail={`${incidents.length} recorded`} tone={open ? "bad" : undefined} />
      </div>

      <div className="grid two" style={{ marginTop: 16 }}>
        <Card title="Readiness checks" subtitle={problems.length ? `${problems.length} not ready` : "All required checks ready"}>
          {loading && !checks.length ? (
            <Loading />
          ) : checks.length ? (
            <div className="table-wrap">
              <table>
                <thead>
                  <tr>
                    <th>Service</th>
                    <th>State</th>
                    <th>Note</th>
                  </tr>
                </thead>
                <tbody>
                  {checks.map((check) => (
                    <tr key={check.name}>
                      <td>
                        <code>{check.name}</code>
                      </td>
                      <td>
                        <Badge tone={tone(check.state)}>{check.state}</Badge>
                      </td>
                      <td className="muted small">
                        {EXPLAIN[check.name] ?? (check.detail && check.detail !== "diagnostic detail omitted" ? check.detail : "")}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          ) : (
            <Empty>No readiness data.</Empty>
          )}
        </Card>

        <div className="stack">
          <Card title="Incidents" subtitle="Recorded by GeoNeMo's health monitor">
            {incidents.length ? (
              <div className="table-wrap">
                <table>
                  <thead>
                    <tr>
                      <th>Service</th>
                      <th>Worst</th>
                      <th>Opened</th>
                      <th>Recovered</th>
                    </tr>
                  </thead>
                  <tbody>
                    {incidents.map((incident) => (
                      <tr key={incident.incident_id}>
                        <td>
                          <code>{incident.service_id}</code>
                        </td>
                        <td>
                          <Badge tone={tone(incident.worst_state ?? "")}>{incident.worst_state ?? "—"}</Badge>
                        </td>
                        <td className="mono muted">{when(incident.opened_at)}</td>
                        <td className="mono muted">{incident.recovered_at ? when(incident.recovered_at) : "open"}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            ) : (
              <Empty>No incidents recorded.</Empty>
            )}
          </Card>

          <Card title="GPU admission">
            <p className="muted small">{gpuNote || "Checking"}</p>
          </Card>
        </div>
      </div>
    </>
  );
}
