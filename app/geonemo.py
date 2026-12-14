"""GeoNeMo REST client and safe /v1 proxy for the UI. Chat tools come from MCP."""

from __future__ import annotations

import json
import logging
from typing import Any

import httpx
from geonemo.client import GeoNeMoClient

from app import config

log = logging.getLogger(__name__)


class GeoNemoError(RuntimeError):
    def __init__(self, message: str, status_code: int = 502):
        super().__init__(message)
        self.status_code = status_code


def _base_url() -> str:
    return config.GEONEMO_BASE_URL.rstrip("/")


def _headers() -> dict[str, str]:
    headers = {"Accept": "application/json"}
    token = config.geonemo_token()
    if token:
        headers["Authorization"] = f"Bearer {token}"
    if config.GEONEMO_PROJECT_ID:
        headers["X-GeoNemo-Project-ID"] = config.GEONEMO_PROJECT_ID
    return headers


def validate_path(path: str) -> str:
    if not path or not path.startswith("/v1/"):
        raise GeoNemoError("GeoNeMo paths must start with /v1/", 400)
    if "://" in path or ".." in path or "//" in path or "\x00" in path:
        raise GeoNemoError("Invalid GeoNeMo path", 400)
    return path


def sdk() -> GeoNeMoClient:
    """GeoNeMo's typed client, for areas where it models the contract (layers, assets, lineage).
    Use it as a context manager."""
    return GeoNeMoClient(_base_url(), project_id=config.GEONEMO_PROJECT_ID or None,
                         token=config.geonemo_token() or None,
                         timeout=config.GEONEMO_HTTP_TIMEOUT_S)


def http_source(path: str) -> tuple[str, dict[str, str]]:
    """URL and auth headers of a GeoNeMo route, for HTTP clients other than httpx (GDAL)."""
    headers = {key: value for key, value in _headers().items() if key != "Accept"}
    return f"{_base_url()}{validate_path(path)}", headers


def _parse_sse(text: str) -> dict[str, Any]:
    """Parse Server-Sent Events into a JSON-serializable summary + event list."""
    events: list[Any] = []
    for line in text.splitlines():
        if not line.startswith("data:"):
            continue
        payload = line[5:].strip()
        if not payload:
            continue
        try:
            events.append(json.loads(payload))
        except ValueError:
            events.append(payload)
    return {"events": events, "result": events[-1] if events else None}


def _error_detail(response: httpx.Response) -> str:
    """GeoNeMo's error as plain text: `detail`, or `detail.message` for capability errors."""
    try:
        detail = response.json().get("detail")
    except (ValueError, AttributeError):
        return response.text[:2000]
    if isinstance(detail, dict) and detail.get("message"):
        return str(detail["message"])
    if isinstance(detail, str):
        return detail
    return json.dumps(detail)[:2000] if detail is not None else response.text[:2000]


def request(
    method: str,
    path: str,
    *,
    params: dict[str, Any] | None = None,
    json_body: Any = None,
    timeout: float | None = None,
) -> Any:
    if not config.GEONEMO_ENABLED:
        raise GeoNemoError("GeoNeMo is disabled in this deployment", 503)
    path = validate_path(path)
    url = f"{_base_url()}{path}"
    clean_params = {key: value for key, value in (params or {}).items() if value is not None}
    try:
        with httpx.Client(timeout=timeout or config.GEONEMO_HTTP_TIMEOUT_S) as client:
            response = client.request(
                method.upper(), url, params=clean_params, json=json_body, headers=_headers()
            )
    except httpx.HTTPError as exc:
        log.warning("GeoNeMo request failed: %s %s: %s", method, path, exc)
        raise GeoNemoError(f"GeoNeMo is unreachable at {_base_url()}: {exc}") from exc

    if response.status_code >= 400:
        detail = _error_detail(response)
        log.warning("GeoNeMo returned %s for %s %s: %s",
                    response.status_code, method, path, detail)
        raise GeoNemoError(
            f"GeoNeMo returned HTTP {response.status_code}: {detail}",
            response.status_code,
        )
    if not response.content:
        return None
    content_type = response.headers.get("content-type", "")
    if "json" in content_type:
        return response.json()
    if "text/event-stream" in content_type:
        return _parse_sse(response.text)
    return response.text


def open_stream(path: str, params: dict[str, Any] | None = None):
    if not config.GEONEMO_ENABLED:
        raise GeoNemoError("GeoNeMo is disabled in this deployment", 503)
    path = validate_path(path)
    url = f"{_base_url()}{path}"
    client = httpx.Client(timeout=config.GEONEMO_HTTP_TIMEOUT_S)
    clean_params = {key: value for key, value in (params or {}).items() if value is not None}
    try:
        request = client.build_request("GET", url, params=clean_params, headers=_headers())
        response = client.send(request, stream=True)
    except httpx.HTTPError as exc:
        client.close()
        raise GeoNemoError(f"GeoNeMo is unreachable at {_base_url()}: {exc}") from exc
    if response.status_code >= 400:
        detail = response.read()[:2000].decode(errors="replace")
        response.close()
        client.close()
        raise GeoNemoError(
            f"GeoNeMo returned HTTP {response.status_code}: {detail}",
            response.status_code,
        )
    return response, client


def health() -> dict:
    try:
        ready = request("GET", "/v1/health/ready")
    except GeoNemoError as exc:
        live = request("GET", "/v1/health/live")
        return {"ready": None, "live": live, "error": str(exc)}
    return {"ready": ready, "live": request("GET", "/v1/health/live")}


def discovery() -> Any:
    return request("GET", "/v1/discovery")


def status_snapshot() -> dict:
    snapshot: dict[str, Any] = {
        "enabled": config.GEONEMO_ENABLED,
        "base_url": _base_url(),
        "project_id": config.GEONEMO_PROJECT_ID,
        "reachable": False,
    }
    try:
        snapshot["health"] = health()
        snapshot["reachable"] = True
    except GeoNemoError as exc:
        snapshot["error"] = str(exc)
    try:
        snapshot["discovery"] = discovery()
    except GeoNemoError as exc:
        snapshot["discovery_error"] = str(exc)
    return snapshot


def proxy_get(path: str, params: dict[str, Any] | None = None) -> Any:
    return request("GET", path, params=params)


def proxy_post(path: str, body: Any = None) -> Any:
    return request("POST", path, json_body=body)


def proxy_put(path: str, body: Any = None) -> Any:
    return request("PUT", path, json_body=body)


def proxy_delete(path: str, params: dict[str, Any] | None = None) -> Any:
    return request("DELETE", path, params=params)
