export type Json = null | boolean | number | string | Json[] | { [key: string]: Json };

export class ApiError extends Error {
  status: number;

  constructor(message: string, status: number) {
    super(message);
    this.status = status;
  }
}

function detailOf(body: unknown, status: number): string {
  if (body && typeof body === "object" && "detail" in body) {
    const detail = (body as { detail: unknown }).detail;
    if (typeof detail === "string") return detail;
    if (Array.isArray(detail)) {
      return detail
        .map((item) => (item && typeof item === "object" && "msg" in item ? String(item.msg) : String(item)))
        .join("; ");
    }
    // GeoNeMo capability errors: {"code": "DISABLED_CAPABILITY", "message": "..."}
    if (detail && typeof detail === "object" && "message" in detail) {
      return String((detail as { message: unknown }).message);
    }
  }
  return `Request failed (${status})`;
}

/** True when GeoNeMo reports a capability that this deployment has switched off. */
export function isDisabled(error: unknown): boolean {
  return error instanceof ApiError && error.status === 503;
}

export async function api<T = unknown>(path: string, init: RequestInit = {}): Promise<T> {
  const headers = new Headers(init.headers);
  if (init.body && !headers.has("Content-Type")) {
    headers.set("Content-Type", "application/json");
  }
  let response: Response;
  try {
    response = await fetch(path, { ...init, headers, cache: "no-store" });
  } catch {
    throw new ApiError("Cannot reach the VistaFlow API. Is the backend running?", 0);
  }
  const text = await response.text();
  let body: unknown = null;
  try {
    body = text ? JSON.parse(text) : null;
  } catch {
    body = text;
  }
  if (!response.ok) {
    throw new ApiError(detailOf(body, response.status), response.status);
  }
  return body as T;
}

export function jsonBody(value: unknown): RequestInit {
  return {
    method: "POST",
    body: JSON.stringify(value),
  };
}

export function geonemoQuery(path: string, params?: Record<string, string | number | undefined>): string {
  const search = new URLSearchParams({ path });
  for (const [key, value] of Object.entries(params || {})) {
    if (value !== undefined && value !== "") search.set(key, String(value));
  }
  return `/api/geonemo/proxy?${search.toString()}`;
}

export function geonemoGet<T = unknown>(
  path: string,
  params?: Record<string, string | number | undefined>,
): Promise<T> {
  return api<T>(geonemoQuery(path, params));
}

export function geonemoPost<T = unknown>(path: string, body: unknown): Promise<T> {
  return api<T>("/api/geonemo/proxy", jsonBody({ path, body }));
}

export function geonemoPut<T = unknown>(path: string, body: unknown): Promise<T> {
  return api<T>("/api/geonemo/proxy", { method: "PUT", body: JSON.stringify({ path, body }) });
}

export function geonemoDelete<T = unknown>(
  path: string,
  params?: Record<string, string | number | undefined>,
): Promise<T> {
  return api<T>(geonemoQuery(path, params), { method: "DELETE" });
}

export function geonemoFile(path: string): string {
  return `/api/geonemo/file?${new URLSearchParams({ path }).toString()}`;
}

export function formatError(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}

export function formatNumber(value: unknown): string {
  if (typeof value === "number") return value.toLocaleString();
  if (value === null || value === undefined || value === "") return "—";
  return String(value);
}

export function short(value: unknown, limit = 160): string {
  const text = typeof value === "string" ? value : JSON.stringify(value);
  if (!text) return "—";
  return text.length > limit ? `${text.slice(0, limit)}…` : text;
}

export function record(value: unknown): Record<string, unknown> | null {
  if (value && typeof value === "object" && !Array.isArray(value)) {
    return value as Record<string, unknown>;
  }
  return null;
}

export function array(value: unknown): unknown[] {
  return Array.isArray(value) ? value : [];
}
