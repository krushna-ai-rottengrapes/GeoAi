"use client";

import { useEffect, useRef, useState, type FormEvent, type KeyboardEvent } from "react";
import { Badge, Card, Empty, ErrorBox, Loading, PageHeader } from "@/components/ui";
import { Markdown } from "@/components/markdown";
import { api, formatError, jsonBody } from "@/lib/api";

type ChatStatus = {
  configured: boolean;
  model: string;
  base_url: string;
  max_steps: number;
  tools: string[];
  mcp?: { ready: boolean; starting: boolean; error: string };
  geonemo: { reachable: boolean; base_url: string; error?: string };
};

type Trace = { name: string; arguments: string; ok?: boolean; error?: string };

type Artifact = { path: string; media_type: string; bytes: number; url: string };

type ChatResponse = {
  message: string;
  model: string;
  steps: number;
  tool_calls: Trace[];
  artifacts: Artifact[];
  usage: Record<string, number>;
  seconds: number;
};

type Message = {
  role: "user" | "assistant";
  content: string;
  model?: string;
  steps?: number;
  seconds?: number;
  trace?: Trace[];
  artifacts?: Artifact[];
};

const suggestions = [
  "How many satellite images do we have, and in which collections?",
  "What is the ground area and acquisition date of our image-backed scene?",
  "Which scenes intersect the box 75.70,26.80 to 75.80,26.90?",
  "Which layers hold building, road and land-cover outputs, and what is in them?",
  "What findings does the knowledge base hold over that scene?",
];

// The conversation survives page reloads; its id also names the backend analysis workspace.
const STORAGE_KEY = "vistaflow.chat";

type SavedChat = { conversationId: string; messages: Message[] };

function loadChat(): SavedChat | null {
  try {
    const saved = JSON.parse(localStorage.getItem(STORAGE_KEY) ?? "null") as SavedChat | null;
    return saved && typeof saved.conversationId === "string" && Array.isArray(saved.messages) ? saved : null;
  } catch {
    return null;
  }
}

/** Tool arguments as one readable line: `key: value, ...`, or "no arguments". */
function formatArguments(raw: string): string {
  try {
    const parsed = JSON.parse(raw || "{}") as Record<string, unknown>;
    const parts = Object.entries(parsed)
      .filter(([, value]) => value !== null && value !== undefined && value !== "")
      .map(([key, value]) => `${key}: ${typeof value === "string" ? value : JSON.stringify(value)}`);
    return parts.length ? parts.join(", ") : "no arguments";
  } catch {
    return raw;
  }
}

export default function ChatPage() {
  const [status, setStatus] = useState<ChatStatus | null>(null);
  const [messages, setMessages] = useState<Message[]>([]);
  // Names this conversation's analysis workspace on the backend; a new chat gets a new one.
  const [conversationId, setConversationId] = useState(newConversationId);
  const [input, setInput] = useState("");
  const [busy, setBusy] = useState(false);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  // Saving waits for the restore so the empty first render does not overwrite the stored chat.
  const [restored, setRestored] = useState(false);
  const endRef = useRef<HTMLDivElement>(null);

  async function loadStatus() {
    setLoading(true);
    setError(null);
    try {
      setStatus(await api<ChatStatus>("/api/chat/status"));
    } catch (exc) {
      setError(formatError(exc));
    } finally {
      setLoading(false);
    }
  }

  useEffect(() => {
    loadStatus();
    // localStorage exists only in the browser, so the restore runs after hydration.
    const saved = loadChat();
    if (saved) {
      setConversationId(saved.conversationId);
      setMessages(saved.messages);
    }
    setRestored(true);
  }, []);

  useEffect(() => {
    if (!restored) return;
    try {
      localStorage.setItem(STORAGE_KEY, JSON.stringify({ conversationId, messages } satisfies SavedChat));
    } catch {
      // Storage full or disabled: the chat still works, it just will not survive a reload.
    }
  }, [restored, conversationId, messages]);

  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, busy]);

  async function send(event?: FormEvent) {
    event?.preventDefault();
    const text = input.trim();
    if (!text || busy) return;
    const next: Message[] = [...messages, { role: "user", content: text }];
    setMessages(next);
    setInput("");
    setBusy(true);
    setError(null);
    try {
      const response = await api<ChatResponse>(
        "/api/chat",
        jsonBody({
          conversation_id: conversationId,
          messages: next.map((message) => ({ role: message.role, content: message.content })),
        }),
      );
      setMessages([
        ...next,
        {
          role: "assistant",
          content: response.message || "(no text response)",
          model: response.model,
          steps: response.steps,
          seconds: response.seconds,
          trace: response.tool_calls,
          artifacts: response.artifacts,
        },
      ]);
    } catch (exc) {
      setError(formatError(exc));
      setMessages(next);
    } finally {
      setBusy(false);
    }
  }

  function onKeyDown(event: KeyboardEvent<HTMLTextAreaElement>) {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      send();
    }
  }

  return (
    <>
      <PageHeader
        title="Chat"
        description="Ask about imagery, layers and findings. Every tool the assistant calls is listed under its answer."
        actions={
          <>
            <button className="button" onClick={() => {
                setMessages([]);
                setConversationId(newConversationId());
              }} disabled={busy || messages.length === 0}>
              Clear
            </button>
            <button className="button" onClick={loadStatus} disabled={loading}>
              Refresh
            </button>
          </>
        }
      />

      <ErrorBox message={error} />

      <div className="grid two">
        <Card
          title="Assistant"
          actions={<Badge tone={status?.configured ? "good" : "warn"}>{status?.configured ? "Configured" : "Setup needed"}</Badge>}
        >
          {loading ? (
            <Loading />
          ) : (
            <div>
              <div className="kv">
                <span>Model</span>
                <code>{status?.model || "not set"}</code>
              </div>
              <div className="kv">
                <span>GeoNeMo</span>
                <Badge tone={status?.geonemo.reachable ? "good" : "warn"}>
                  {status?.geonemo.reachable ? "Reachable" : "Offline"}
                </Badge>
              </div>
              <div className="kv">
                <span>MCP tools</span>
                <Badge tone={status?.mcp?.ready ? "good" : "warn"}>
                  {status?.mcp?.ready ? `${status.tools.length} available` : status?.mcp?.starting ? "Starting" : "Down"}
                </Badge>
              </div>
              <div className="kv">
                <span>Tool budget</span>
                <span>{status?.max_steps ?? "—"} steps</span>
              </div>
              {!status?.configured ? (
                <ErrorBox message="Add OPENROUTER_API_KEY and OPENROUTER_MODEL to .env, then restart the backend." />
              ) : null}
              {status?.mcp?.error ? <ErrorBox message={`MCP: ${status.mcp?.error}`} /> : null}
              {status?.geonemo.error ? <ErrorBox message={status.geonemo.error} /> : null}
            </div>
          )}
        </Card>

        <Card title="Suggestions">
          <div className="list">
            {suggestions.map((suggestion) => (
              <button key={suggestion} type="button" className="list-item" onClick={() => setInput(suggestion)}>
                <strong>{suggestion}</strong>
                
              </button>
            ))}
          </div>
        </Card>
      </div>

      <Card title="Conversation" subtitle="Saved in this browser across reloads; Clear starts a new conversation">
        <div className="message-list" style={{ marginBottom: 14 }}>
          {messages.length === 0 && !busy ? (
            <Empty>Ask about imagery, layers or findings. Answers cite the GeoNeMo records they come from.</Empty>
          ) : null}
          {messages.map((message, index) => (
            <div className={`message ${message.role}`} key={`${message.role}-${index}`}>
              <div className="message-role">
                {message.role === "user" ? "You" : "Assistant"}
                {message.seconds ? <span className="faint"> · {message.seconds} s</span> : null}
              </div>
              {message.role === "assistant" ? (
                <Markdown>{message.content}</Markdown>
              ) : (
                <div className="message-body">{message.content}</div>
              )}
              {message.artifacts?.length ? <Artifacts items={message.artifacts} /> : null}
              {message.trace?.length ? (
                <details className="trace">
                  <summary>
                    {message.trace.length} tool call{message.trace.length === 1 ? "" : "s"}
                    {message.trace.some((call) => call.ok === false) ? " · some failed" : ""}
                    {message.model ? ` · ${message.model}` : ""}
                  </summary>
                  <ol className="trace-list">
                    {message.trace.map((call, callIndex) => (
                      <li key={`${call.name}-${callIndex}`} className={call.ok === false ? "failed" : ""}>
                        <span className={`service-dot ${call.ok === false ? "bad" : "good"}`} />
                        <code>{call.name}</code>
                        <span className="trace-args">{formatArguments(call.arguments)}</span>
                        {call.error ? <span className="trace-error">{call.error}</span> : null}
                      </li>
                    ))}
                  </ol>
                </details>
              ) : null}
            </div>
          ))}
          {busy ? <Loading label="Working" /> : null}
          <div ref={endRef} />
        </div>

        <form onSubmit={send}>
          <textarea
            className="textarea"
            rows={4}
            value={input}
            onChange={(event) => setInput(event.target.value)}
            onKeyDown={onKeyDown}
            placeholder="Ask a question. Enter sends, Shift+Enter adds a line."
            disabled={busy || !status?.configured}
          />
          <div className="toolbar">
            <button className="button primary" disabled={busy || !status?.configured || !input.trim()}>
              {busy ? "Working" : "Send"}
            </button>
            <span className="muted small">
              {status?.configured ? "The full conversation is sent with each question" : "Configure the chat model to enable chat"}
            </span>
          </div>
        </form>
      </Card>
    </>
  );
}

function newConversationId(): string {
  if (typeof crypto !== "undefined") {
    if (typeof crypto.randomUUID === "function") {
      return crypto.randomUUID().replaceAll("-", "");
    }
    if (typeof crypto.getRandomValues === "function") {
      const bytes = new Uint8Array(16);
      crypto.getRandomValues(bytes);
      return Array.from(bytes, (b) => b.toString(16).padStart(2, "0")).join("");
    }
  }
  return `${Date.now().toString(16)}${Math.random().toString(16).slice(2, 18)}`;
}

function Artifacts({ items }: { items: Artifact[] }) {
  const images = items.filter((item) => item.media_type.startsWith("image/") && item.media_type !== "image/tiff");
  const files = items.filter((item) => !images.includes(item));
  return (
    <div className="artifacts">
      {images.map((item) => (
        <figure key={item.path} className="figure">
          <a href={item.url} target="_blank" rel="noreferrer" title="Open full size">
            <img src={item.url} alt={item.path} />
          </a>
          <figcaption className="small faint mono">{item.path.split("/").pop()}</figcaption>
        </figure>
      ))}
      {files.length ? (
        <div className="row">
          {files.map((item) => (
            <a key={item.path} className="chip" href={item.url} target="_blank" rel="noreferrer">
              {item.path.split("/").pop()}
            </a>
          ))}
        </div>
      ) : null}
    </div>
  );
}
