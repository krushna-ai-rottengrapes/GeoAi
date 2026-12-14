"""Thin GeoNeMo REST client used by the GPU worker. No MCP, no typed client."""

import hashlib
import logging
import time
from datetime import datetime, timezone
from pathlib import PurePosixPath

import httpx

from worker.errors import StepError, step

log = logging.getLogger(__name__)

TERMINAL_OK = {"succeeded", "success", "completed", "done"}
TERMINAL_BAD = {"failed", "cancelled", "canceled", "error"}


class GeoNeMoError(StepError):
    """GeoNeMo refused a request or returned an unusable result."""


def _pick(mapping, *names):
    if not isinstance(mapping, dict):
        return None
    for name in names:
        if name in mapping and mapping[name] is not None:
            return mapping[name]
    return None


def _as_vector(value) -> list[float] | None:
    if isinstance(value, list) and value and all(isinstance(v, (int, float)) for v in value):
        return [float(v) for v in value]
    return None


def _as_window(value):
    if isinstance(value, dict):
        x = _pick(value, "x", "left", "x0", "col")
        y = _pick(value, "y", "top", "y0", "row")
        if x is not None and y is not None:
            width = _pick(value, "width", "w", "x1")
            height = _pick(value, "height", "h", "y1")
            if _pick(value, "x1") is not None or _pick(value, "y1") is not None:
                if width is not None and height is not None and "w" not in value:
                    # x1/y1 form: convert to width/height.
                    width, height = width - x, height - y
            if width is not None and height is not None:
                return int(x), int(y), int(width), int(height)
    if isinstance(value, (list, tuple)) and len(value) == 4:
        return tuple(int(v) for v in value)
    return None


class GeoNeMoClient:
    def __init__(self, settings: dict):
        settings = settings or {}
        self.base_url = str(settings.get("base_url") or "").rstrip("/")
        self.token = str(settings.get("token") or "")
        self.project_id = str(settings.get("project_id") or "default")
        self.collection = str(settings.get("collection") or "vistaflow")
        self.profile_id = str(settings.get("profile_id") or "")
        self.space_id = str(settings.get("space_id") or "")
        self.poll_s = float(settings.get("poll_s") or 5)
        self.timeout_s = float(settings.get("timeout_s") or 3600)
        self.path_prefix = str(settings.get("source_path_prefix") or "").replace("\\", "/").rstrip("/")
        self.path_mount = str(settings.get("source_path_mount") or "").rstrip("/")
        if not self.base_url:
            raise GeoNeMoError("GeoNeMo base URL is not configured")
        self._http = httpx.Client(timeout=httpx.Timeout(60.0, connect=15.0))

    def close(self) -> None:
        self._http.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        self.close()

    # --- transport ---
    def _headers(self, idempotency_key: str | None = None) -> dict:
        headers = {
            "Authorization": f"Bearer {self.token}",
            "X-GeoNemo-Project-ID": self.project_id,
            "Accept": "application/json",
        }
        if idempotency_key:
            headers["Idempotency-Key"] = idempotency_key
        return headers

    def _request(self, method: str, path: str, *, json=None, params=None, idempotency_key=None,
                 allow=(200, 201, 202), timeout=None):
        url = f"{self.base_url}{path}"
        kwargs = {
            "json": json, "params": params,
            "headers": self._headers(idempotency_key),
        }
        if timeout is not None:
            kwargs["timeout"] = timeout
        started = time.monotonic()
        log.debug("GeoNeMo request: %s %s params=%s", method, path, params)
        try:
            response = self._http.request(method, url, **kwargs)
        except httpx.HTTPError as exc:
            log.exception("GeoNeMo request failed: %s %s", method, url)
            raise GeoNeMoError(f"GeoNeMo is unreachable at {self.base_url}: {exc}") from exc
        elapsed = time.monotonic() - started
        log.debug("GeoNeMo response: %s %s -> %s in %.2fs",
                  method, path, response.status_code, elapsed)
        if response.status_code not in allow:
            detail = response.text[:800].strip()
            log.error("GeoNeMo rejected %s %s (%s): %s",
                      method, path, response.status_code, detail[:300])
            raise GeoNeMoError(f"GeoNeMo {method} {path} returned {response.status_code}: {detail}")
        if not response.content:
            return {}
        try:
            return response.json()
        except ValueError as exc:
            log.error("GeoNeMo returned non-JSON for %s %s: %r",
                      method, path, response.text[:300])
            raise GeoNeMoError(f"GeoNeMo {method} {path} did not return JSON") from exc

    # --- main flow ---
    def map_source_uri(self, path) -> str:
        source = str(path).replace("\\", "/")
        if self.path_prefix and source.lower().startswith(self.path_prefix.lower()):
            suffix = source[len(self.path_prefix):]
            return f"{self.path_mount}{suffix}" if self.path_mount else suffix
        return source

    def ingest(self, image_path, info: dict) -> tuple[str, str]:
        source_uri = self.map_source_uri(image_path)
        log.info("GeoNeMo ingest: %s -> %s", image_path, source_uri)
        record_id = "vf-" + hashlib.sha1(source_uri.encode("utf-8")).hexdigest()[:16]
        record = {
            "id": record_id,
            "source_uri": source_uri,
            "text": PurePosixPath(source_uri).name,
            "metadata": {
                "origin": "vistaflow",
                "bands": info.get("bands"),
                "gsd_m": info.get("gsd_x"),
                "crs": info.get("crs"),
            },
            "acquired_at": datetime.now(timezone.utc).isoformat(),
        }
        with step("Registering the image in the GeoNeMo catalog"):
            self._request(
                "POST", "/v1/catalog/ingest",
                json={"collection": self.collection, "records": [record]},
                idempotency_key=f"ingest-{record_id}",
            )
        with step("Resolving the GeoNeMo catalog source"):
            resolved = self._request(
                "POST", "/v1/retrieval/sources/resolve",
                json={"authority": "catalog", "source_id": record_id,
                      "collection": self.collection},
            )
        source_key = _pick(resolved, "source_key", "key", "id")
        if not source_key:
            raise GeoNeMoError("GeoNeMo source resolution returned no source_key")
        log.info("GeoNeMo record %s resolved to source %s", record_id, source_key)
        return record_id, str(source_key)

    def _contracts(self) -> tuple[str, str]:
        data = self._request("GET", "/v1/retrieval/contracts")
        spaces = _pick(data, "spaces") or []
        profiles = _pick(data, "profiles") or []
        space_id = self.space_id or _first_id(spaces)
        profile_id = self.profile_id or _first_id(profiles)
        if not space_id:
            raise GeoNeMoError("GeoNeMo exposes no embedding space; enable Clay or Nemotron")
        return str(space_id), str(profile_id or "deployment")

    def _ensure_corpus(self, corpus_id: str) -> None:
        try:
            self._request("GET", f"/v1/retrieval/corpora/{corpus_id}")
            return
        except GeoNeMoError:
            pass
        try:
            self._request(
                "POST", "/v1/retrieval/corpora",
                json={"id": corpus_id, "maintained": True},
                allow=(200, 201, 409),
                idempotency_key=f"corpus-{corpus_id}",
            )
        except GeoNeMoError as exc:
            if "409" not in str(exc):
                raise

    def embed(self, source_key: str, params: dict, progress) -> list[dict]:
        model = str(params.get("embedding_model") or "")
        space_id, profile_id = self._contracts()
        corpus_id = str(params.get("corpus_id") or f"vistaflow-{model or 'lulc'}")
        log.info("GeoNeMo embedding: model=%s space=%s profile=%s corpus=%s",
                 model, space_id, profile_id, corpus_id)
        self._ensure_corpus(corpus_id)
        job_key = "job-" + hashlib.sha1(
            f"{source_key}:{space_id}:{profile_id}".encode("utf-8")
        ).hexdigest()[:16]
        with step("Submitting the GeoNeMo embedding job"):
            job = self._request(
                "POST", f"/v1/retrieval/corpora/{corpus_id}/jobs",
                json={
                    "source_key": source_key,
                    "space_id": space_id,
                    "execution_setup_id": profile_id,
                    "idempotency_key": job_key,
                },
            )
        job_id = _pick(job, "id", "job_id")
        if not job_id:
            raise GeoNeMoError("GeoNeMo returned no job id")

        state = self._poll_job(corpus_id, job_id, progress)
        log.info("GeoNeMo job %s ended as %s", job_id, state)
        if state in TERMINAL_BAD:
            raise GeoNeMoError(f"GeoNeMo embedding job {job_id} ended as {state}")

        with step("Reading the GeoNeMo embeddings"):
            artifacts = self._artifacts(corpus_id, source_key, space_id, progress)
        if not artifacts:
            raise GeoNeMoError(
                "GeoNeMo returned no embeddings. Check that the record is inside a media "
                "root and that the configured space/profile indexes it."
            )
        log.info("GeoNeMo returned %d embedding artifact(s)", len(artifacts))
        return artifacts

    def _poll_job(self, corpus_id: str, job_id: str, progress) -> str:
        deadline = time.monotonic() + self.timeout_s
        waited = 0
        while time.monotonic() < deadline:
            data = self._request("GET", f"/v1/retrieval/corpora/{corpus_id}/jobs/{job_id}")
            state = str(_pick(data, "state", "status", "phase") or "").lower()
            log.debug("GeoNeMo job %s state: %s (poll %s)", job_id, state or "unknown", waited)
            progress(waited, None)
            if state in TERMINAL_OK or state in TERMINAL_BAD:
                return state
            if state in ("succeeded",):
                return state
            time.sleep(self.poll_s)
            waited += 1
        raise GeoNeMoError(f"GeoNeMo embedding job {job_id} did not finish within {self.timeout_s}s")

    def _artifacts(self, corpus_id: str, source_key: str, space_id: str, progress) -> list[dict]:
        items: list[dict] = []
        after = None
        while True:
            page = self._request(
                "GET", f"/v1/retrieval/corpora/{corpus_id}/artifacts",
                params={"source_key": source_key, "space_id": space_id,
                        "limit": 100, **({"after": after} if after else {})},
            )
            batch = _pick(page, "items", "artifacts", "data") or []
            items.extend(batch)
            after = _pick(page, "next_after", "next_cursor", "after")
            progress(len(items), None)
            if not after or not batch:
                break

        results = []
        for item in items:
            detail = item
            vector = _extract_vector(item)
            if vector is None:
                artifact_id = _pick(item, "id", "artifact_id")
                if artifact_id is not None:
                    detail = self._request(
                        "GET",
                        f"/v1/retrieval/corpora/{corpus_id}/artifacts/{artifact_id}",
                        params={"require_current": True},
                    )
                    vector = _extract_vector(detail)
            if vector is None:
                continue
            window = _extract_window(detail) or _extract_window(item)
            geometry = _pick(detail, "geometry", "footprint", "geometry_wgs84") \
                or _pick(item, "geometry", "footprint", "geometry_wgs84")
            results.append({
                "vector": vector,
                "window": window,
                "geometry": geometry,
                "artifact_id": _pick(detail, "id", "artifact_id"),
            })
        return results


def _first_id(entries) -> str:
    for entry in entries:
        if isinstance(entry, dict):
            value = _pick(entry, "id", "key", "space_id", "profile_id")
            if value:
                return str(value)
    return ""


def _extract_vector(record) -> list[float] | None:
    if not isinstance(record, dict):
        return None
    for key in ("vector", "values", "embedding", "original_vector", "data"):
        vector = _as_vector(record.get(key))
        if vector is not None:
            return vector
    for nested_key in ("artifact", "provenance", "result"):
        nested = record.get(nested_key)
        if isinstance(nested, dict):
            vector = _extract_vector(nested)
            if vector is not None:
                return vector
    return None


def _extract_window(record):
    if not isinstance(record, dict):
        return None
    for key in ("window", "pixel_window", "window_xywh", "bbox_pixel", "chip", "chip_window"):
        window = _as_window(record.get(key))
        if window is not None:
            return window
    for nested_key in ("provenance", "locator", "preparation", "source", "artifact"):
        nested = record.get(nested_key)
        if isinstance(nested, dict):
            window = _extract_window(nested)
            if window is not None:
                return window
    return None
