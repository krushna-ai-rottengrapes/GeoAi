"use client";

import Link from "next/link";
import { useEffect, useState } from "react";
import { Badge, Card, ErrorBox, JsonView, Loading, PageHeader } from "@/components/ui";
import { api, formatError } from "@/lib/api";

type Health = { status: string };

type GeoStatus = {
  enabled: boolean;
  base_url: string;
  project_id: string;
  reachable: boolean;
  error?: string;
  health?: unknown;
  discovery?: unknown;
  discovery_error?: string;
};

type McpStatus = {
  transport: string;
  ready: boolean;
  starting: boolean;
  error: string;
  tools: string[];
  skills: string[];
};

type ChatStatus = {
  configured: boolean;
  model: string;
  base_url: string;
  max_steps: number;
  tools: string[];
  mcp?: McpStatus; // Absent when the backend predates the MCP bridge.
  geonemo: GeoStatus;
};

type Tone = "good" | "warn" | "bad";

const jumps = [
  { href: "/lulc", title: "Land cover", body: "Upload a GeoTIFF, run classification and review the result" },
  { href: "/chat", title: "Chat", body: "Ask about imagery, layers and findings in plain language" },
  { href: "/catalog", title: "Catalog", body: "Search scenes by area, date and metadata" },
  { href: "/media", title: "Media", body: "Preview rasters and inspect bands and projection" },
  { href: "/gkb", title: "Knowledge", body: "Browse findings published to the knowledge base" },
  { href: "/explorer", title: "API explorer", body: "Call any GeoNeMo endpoint through the safe proxy" },
];

export default function OverviewPage() {
  const [health, setHealth] = useState<Health | null>(null);
  const [chat, setChat] = useState<ChatStatus | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);

  async function load() {
    setLoading(true);
    setError(null);
    try {
      const [healthData, chatData] = await Promise.all([
        api<Health>("/api/health"),
        api<ChatStatus>("/api/chat/status"),
      ]);
      setHealth(healthData);
      setChat(chatData);
    } catch (exc) {
      setError(formatError(exc));
    } finally {
      setLoading(false);
    }
  }

  useEffect(() => {
    load();
  }, []);

  const geonemo = chat?.geonemo;
  const mcp = chat?.mcp;

  const services: { name: string; state: string; tone: Tone; detail: string }[] = [
    {
      name: "Backend",
      state: health?.status === "ok" ? "Online" : health ? "Degraded" : "Unknown",
      tone: health?.status === "ok" ? "good" : "warn",
      detail: "127.0.0.1:8000",
    },
    {
      name: "GeoNeMo",
      state: geonemo?.reachable ? "Reachable" : geonemo?.enabled ? "Offline" : "Disabled",
      tone: geonemo?.reachable ? "good" : geonemo?.enabled ? "warn" : "bad",
      detail: geonemo?.base_url || "127.0.0.1:8101",
    },
    {
      name: "MCP bridge",
      state: mcp?.ready ? `${chat?.tools.length ?? 0} tools` : mcp?.starting ? "Starting" : "Down",
      tone: mcp?.ready ? "good" : mcp?.starting ? "warn" : "bad",
      detail: mcp ? `${mcp.skills.length} skills` : "Restart the backend",
    },
    {
      name: "Chat model",
      state: chat?.configured ? "Configured" : "Not configured",
      tone: chat?.configured ? "good" : "warn",
      detail: chat?.model || "Set OPENROUTER_MODEL",
    },
  ];

  return (
    <>
      <PageHeader
        title="Overview"
        description="Service health, and the shortest routes to the work."
        actions={
          <button className="button" onClick={load} disabled={loading}>
            {loading ? "Refreshing" : "Refresh"}
          </button>
        }
      />

      <ErrorBox message={error} />

      <div className="service-strip">
        {services.map((service) => (
          <div className="service" key={service.name}>
            <div className="service-name">
              <span className={`service-dot ${loading ? "" : service.tone}`} />
              {service.name}
            </div>
            <span className="small muted">{loading ? "Checking" : service.state}</span>
            <span className="mono">{service.detail}</span>
          </div>
        ))}
      </div>

      <div className="grid two" style={{ marginTop: 24 }}>
        <Card
          title="GeoNeMo connection"
          actions={
            <Badge tone={geonemo?.reachable ? "good" : geonemo?.enabled ? "warn" : "bad"}>
              {geonemo?.reachable ? "Reachable" : geonemo?.enabled ? "Offline" : "Disabled"}
            </Badge>
          }
        >
          {loading ? (
            <Loading label="Checking GeoNeMo" />
          ) : (
            <div>
              <div className="kv">
                <span>Toolkit API</span>
                <code>{geonemo?.base_url || "—"}</code>
              </div>
              <div className="kv">
                <span>Project</span>
                <code>{geonemo?.project_id || "—"}</code>
              </div>
              <div className="kv">
                <span>MCP transport</span>
                <code>{mcp?.transport || "—"}</code>
              </div>
              {geonemo?.error ? <ErrorBox message={geonemo.error} /> : null}
              {mcp?.error ? <ErrorBox message={`MCP: ${mcp.error}`} /> : null}
              {!geonemo?.reachable && !geonemo?.error ? (
                <p className="small muted" style={{ marginTop: 12 }}>
                  Start the GeoNeMo API on the CPU host, then refresh.
                </p>
              ) : null}
              {geonemo?.discovery ? (
                <details style={{ marginTop: 12 }}>
                  <summary>Capabilities report</summary>
                  <div style={{ marginTop: 8 }}>
                    <JsonView value={geonemo.discovery} maxHeight={240} />
                  </div>
                </details>
              ) : null}
            </div>
          )}
        </Card>

        <Card
          title="Assistant"
          actions={<Badge tone={chat?.configured ? "good" : "warn"}>{chat?.configured ? "Ready" : "Setup needed"}</Badge>}
        >
          {loading ? (
            <Loading label="Checking assistant" />
          ) : (
            <div>
              <div className="kv">
                <span>Model</span>
                <code>{chat?.model || "not set"}</code>
              </div>
              <div className="kv">
                <span>Provider</span>
                <code>{chat?.base_url || "—"}</code>
              </div>
              <div className="kv">
                <span>Tool budget</span>
                <span>{chat?.max_steps ?? "—"} steps per question</span>
              </div>
              {!chat?.configured ? (
                <ErrorBox message="Add OPENROUTER_API_KEY and OPENROUTER_MODEL to .env, then restart the backend." />
              ) : null}
              {mcp?.ready ? (
                <div className="chip-list" style={{ marginTop: 12 }}>
                  {(chat?.tools ?? []).map((tool) => (
                    <span className="chip" key={tool}>
                      {tool}
                    </span>
                  ))}
                </div>
              ) : null}
            </div>
          )}
        </Card>
      </div>

      <div className="jump" style={{ marginTop: 24 }}>
        {jumps.map((link) => (
          <Link href={link.href} key={link.href}>
            <strong>{link.title}</strong>
            <span>{link.body}</span>
          </Link>
        ))}
      </div>
    </>
  );
}
