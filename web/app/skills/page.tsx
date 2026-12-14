"use client";

import { useEffect, useState } from "react";
import { Badge, Card, Empty, ErrorBox, Loading, PageHeader, Stat } from "@/components/ui";
import { api, array, formatError, geonemoGet, record } from "@/lib/api";

type Capability = {
  name: string;
  version?: string;
  available?: boolean;
  description?: string | null;
  routes?: string[];
};

type ChatTool = {
  name: string;
  description?: string;
};

type Skill = {
  name: string;
  description?: string;
};

export default function SkillsPage() {
  const [capabilities, setCapabilities] = useState<Capability[]>([]);
  const [tools, setTools] = useState<ChatTool[]>([]);
  const [skills, setSkills] = useState<Skill[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  async function load() {
    setLoading(true);
    setError(null);
    const [discRes, toolsRes] = await Promise.allSettled([
      geonemoGet("/v1/discovery"),
      api<{ tools?: ChatTool[]; skills?: Skill[] }>("/api/geonemo/tools"),
    ]);
    const errors: string[] = [];
    if (discRes.status === "fulfilled") {
      setCapabilities(array(record(discRes.value)?.capabilities) as Capability[]);
    } else {
      errors.push(`Discovery: ${formatError(discRes.reason)}`);
    }
    if (toolsRes.status === "fulfilled") {
      setTools(array(toolsRes.value?.tools) as ChatTool[]);
      setSkills(array(toolsRes.value?.skills) as Skill[]);
    } else {
      errors.push(`MCP: ${formatError(toolsRes.reason)}`);
    }
    if (errors.length) setError(errors.join(" | "));
    setLoading(false);
  }

  useEffect(() => {
    load();
  }, []);

  const activeCaps = capabilities.filter((c) => c.available).length;

  return (
    <>
      <PageHeader
        title="Skills and tools"
        description="GeoNeMo capabilities, plus the MCP tools and skills VistaFlow Chat gets from the geonemo-mcp bridge."
        actions={
          <button className="button primary" onClick={load} disabled={loading}>
            {loading ? "Loading" : "Refresh"}
          </button>
        }
      />

      <ErrorBox message={error} />

      <div className="grid stats">
        <Stat label="Capabilities" value={capabilities.length} detail={`${activeCaps} available`} tone="info" />
        <Stat label="Skills" value={skills.length} detail="MCP resources (skill://)" />
        <Stat label="Chat tools" value={tools.length} detail="MCP tools in the scope file" tone="good" />
      </div>

      <div className="grid two" style={{ marginTop: 16 }}>
        <Card title="GeoNeMo capabilities">
          {loading ? (
            <Loading />
          ) : capabilities.length === 0 ? (
            <Empty>No capabilities returned.</Empty>
          ) : (
            <div className="stack">
              {capabilities.map((cap) => (
                <div key={cap.name} className="list-item" style={{ display: "grid", gap: 4 }}>
                  <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                    <strong>{cap.name}</strong>
                    <Badge tone={cap.available ? "good" : "warn"}>
                      {cap.available ? "available" : "disabled"}
                    </Badge>
                  </div>
                  {cap.description ? <small className="muted">{cap.description}</small> : null}
                  {cap.routes?.length ? (
                    <small className="muted">
                      <code>{cap.routes.join(", ")}</code>
                    </small>
                  ) : null}
                </div>
              ))}
            </div>
          )}
        </Card>

        <div className="stack">
          <Card title="GeoNeMo skills" subtitle="Reviewed procedures; the chat reads them with read_geonemo_skill">
            {loading ? (
              <Loading />
            ) : skills.length === 0 ? (
              <Empty>No skills returned.</Empty>
            ) : (
              <div className="stack">
                {skills.map((skill) => (
                  <div key={skill.name} className="list-item" style={{ display: "grid", gap: 4 }}>
                    <code>{skill.name}</code>
                    {skill.description ? <small className="muted">{skill.description}</small> : null}
                  </div>
                ))}
              </div>
            )}
          </Card>

          <Card title="MCP tools in chat scope" subtitle="deploy/host-native/geonemo-scope.json">
            {loading ? (
              <Loading />
            ) : tools.length === 0 ? (
              <Empty>No chat tools returned.</Empty>
            ) : (
              <div className="stack">
                {tools.map((tool) => (
                  <div key={tool.name} className="list-item" style={{ display: "grid", gap: 4 }}>
                    <code>{tool.name}</code>
                    {tool.description ? <small className="muted">{tool.description}</small> : null}
                  </div>
                ))}
              </div>
            )}
          </Card>
        </div>
      </div>
    </>
  );
}
