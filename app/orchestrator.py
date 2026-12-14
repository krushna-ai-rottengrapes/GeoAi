"""OpenAI-compatible tool-calling orchestrator over GeoNeMo's MCP tools, skills and the host's
analysis tools (app/analysis_tools.py)."""

from __future__ import annotations

import hashlib
import json
import logging
import threading
import time
from contextlib import contextmanager
from typing import Any
from urllib.parse import quote

import httpx

from app import analysis_tools, change_results, config, findings, geonemo
from app.mcp_bridge import BridgeError, bridge
from app.workspace import Workspace, WorkspaceError

log = logging.getLogger(__name__)

MAX_TOOL_RESULT_CHARS = 16000
_running: set[str] = set()  # Conversation IDs with an answer in progress.
_running_lock = threading.Lock()
SKILL_TOOL = "read_geonemo_skill"
# GeoNeMo's geonemo-gkb-research skill expects the *host* to provide `gkb_search` (its MCP server
# has only gkb_get_artifact and gkb_publish). Contract: references/tool-contracts.md in that skill.
GKB_SEARCH_TOOL = "gkb_search"
GKB_SEARCH_SPEC = {
    "type": "function",
    "function": {
        "name": GKB_SEARCH_TOOL,
        "description": (
            "Lexical discovery of GKB findings in this deployment's project. Filter by text, "
            "bounding box and valid time. Returns stable artifact IDs and summaries; read an "
            "artifact with gkb_get_artifact before relying on it. Without filters it lists the "
            "project's findings."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "text": {"type": ["string", "null"], "description": "Words to match; omit to list all."},
                "bbox": {
                    "type": ["array", "null"], "items": {"type": "number"},
                    "description": "[min_lon, min_lat, max_lon, max_lat] in WGS84.",
                },
                "when_from": {"type": ["string", "null"], "description": "ISO-8601 time with zone."},
                "when_to": {"type": ["string", "null"], "description": "ISO-8601 time with zone."},
                "limit": {"type": ["integer", "null"], "description": "1 to 50; larger values are capped."},
            },
            "additionalProperties": False,
        },
    },
}
GKB_HIT_FIELDS = (
    "artifact_id", "document_type", "kind", "title", "summary", "confidence", "valid_time",
    "subject", "created_at",
)
# Host-side publishing, per the geonemo-gkb-publish skill's contract: the agent passes a *typed*
# draft; the host renders and validates the canonical Markdown with GeoNeMo's client, fixes the
# project and source from trusted context, and commits through the MCP server's gkb_publish.
GKB_PUBLISH_TOOL = "gkb_publish"
GKB_PUBLISH_SPEC = {
    "type": "function",
    "function": {
        "name": GKB_PUBLISH_TOOL,
        "description": (
            "Publish one immutable finding to the GKB. Only when the user explicitly asked to "
            "save or publish it. The host assigns the artifact ID, time, project and source. "
            "For an analysis result pass from_result: the host then adds the measures, evidence "
            "with checksums, analysed area and valid time from that saved result."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "kind": {"type": "string", "enum": ["observation", "inference", "assertion"]},
                "title": {"type": "string", "maxLength": 200},
                "summary": {"type": "string", "maxLength": 500},
                "finding": {"type": "string", "description": "The finding, in full sentences."},
                "confidence": {"type": "number", "minimum": 0, "maximum": 1},
                "from_result": {
                    "type": ["string", "null"],
                    "description": "A saved change-analysis result, outputs/<step>/result.json.",
                },
                "evidence": {
                    "type": ["array", "null"], "items": {"type": "string"},
                    "description": "URIs the finding rests on, e.g. catalog://imagery/<record_id> "
                                   "or gkb://artifact/<id>. Required without from_result.",
                },
                "limitations": {"type": ["array", "null"], "items": {"type": "string"}},
                "supersedes": {
                    "type": ["array", "null"], "items": {"type": "string"},
                    "description": "Artifact IDs (gkb_...) of earlier findings this one corrects "
                                   "or replaces. Findings are immutable; this is how they are "
                                   "corrected.",
                },
                "subject": {"type": ["string", "null"], "description": "Main subject URI, if one."},
                "valid_from": {"type": ["string", "null"], "description": "ISO-8601 time with zone."},
                "valid_to": {"type": ["string", "null"], "description": "ISO-8601 time with zone."},
                "user_requested_publication": {
                    "type": "boolean",
                    "description": "True only if the user explicitly asked to publish this.",
                },
            },
            "required": ["kind", "title", "summary", "finding", "confidence",
                         "user_requested_publication"],
            "additionalProperties": False,
        },
    },
}
_rendered_drafts: dict[str, str] = {}  # idempotency key -> canonical Markdown, for exact retries

SYSTEM_PROMPT = """You are VistaFlow, a geospatial analyst assistant for satellite and aerial imagery.
Your tools come from the GeoNeMo MCP server: the imagery catalog, collection layers, the
ontology, the Geospatial Knowledge Base (GKB) and retrieval listings.

Grounding
- Every fact you state comes from a tool result in this conversation. Never invent records,
  coordinates, dates, counts or areas. Quote record IDs, collection names and units.
- If a tool fails, say which call failed and what the user can check.
- Resolve references such as "our scene" or "that image" yourself with the catalog tools. Ask
  the user only when several records remain plausible after looking.

Finding and counting imagery
- To list or count records, call catalog_search with the collection and no text filter (or
  catalog_scan). Free-text search is a filter, not an inventory.
- Never conclude that something does not exist from a text search with no hits. Say what you
  searched for and then list the collection without the filter before answering.
- For "how many images/scenes" questions, scan every catalog collection that
  catalog_list_collections reports with records, and report per collection how many records are
  backed by an image file and how many are metadata-only entries.
- Do not guess what a collection holds from its name; look at its records.
- A record backed by an image file has `filename`, `media_type` and `relative_path` in its
  metadata. A record without them is a metadata-only catalog entry; say so.
- A record's ground area is `metadata.footprint_area_km2` when it has a geometry. If it has no
  geometry, say the catalog has no footprint for it (the image itself may still be georeferenced).

Deployment facts
- Catalog collections hold scenes; layer collection `vistaflow-aoi` holds vector layers:
  `scene-footprints` (one record per scene) and `landcover`, `buildings`, `roads`, which hold the
  outputs of VistaFlow's extraction models and are empty until a model run writes to them.
- Every successful change analysis is a record of layer `change-results` in `vistaflow-aoi`:
  analysed area, status, measures, both scenes and times, and its result and images as assets.
  For earlier change analyses, list that layer with collection_layer_read, then
  show_change_result displays one with its images; files of earlier conversations are not in
  this conversation's workspace.
- Retrieval (embedding similarity search) is not enabled in this deployment.
- GKB findings are in project `vistaflow`. Find them with gkb_search (text, bbox or time), then
  read the ones you rely on with gkb_get_artifact. Never say there are no findings without a
  gkb_search call.
- If no tool can answer a question, say so plainly instead of answering from memory.

Publishing
- Publish to the GKB only when the user explicitly asks you to save or publish something. Read
  the geonemo-gkb-publish skill first, exact-read the sources, then call gkb_publish with a typed
  draft: kind, title, summary, finding, confidence, evidence URIs (catalog://<collection>/<id> or
  gkb://artifact/<id>) and limitations. The host assigns the ID, time, project and source.
- To publish a change result, pass from_result (its outputs/<step>/result.json); the host adds
  measures, evidence, the analysed area and the valid time. Title and summary describe the
  analysed window and dates, never a wider region. Set confidence from the result's quality and
  limitations, never 1.0 for metadata-aligned scenes, and state its basis in the finding.
- Findings cannot be edited. To correct or replace one, publish a new finding with supersedes
  set to the earlier artifact ID; read the earlier finding first and say what changed.
- After publishing, report the artifact ID and whether it was a duplicate. Never claim a
  finding was saved unless gkb_publish succeeded.

Analysis (host tools, files live in this conversation's workspace)
- Prefer GeoNeMo's reviewed procedures over your own code:
  coverage of a collection: catalog_extent; where scenes overlap or which scenes cover the same
  area: catalog_overlap; scenes inside a polygon: catalog_region_search; values and
  distributions: read_media; real pixel overlap of staged scenes: verify_raster_overlap;
  change: analyze_change; is a new measure unusual against earlier findings:
  assess_measurements; a report of a saved result: render_report.
- To analyse pixels, first stage_raster the record (whole file, or a window for detail or large
  files), then use the tools above, run_python or look_at_images on the staged file.
- Change between two dates: find two overlapping records of different dates, read the
  geonemo-change-analysis skill, stage both with the same bbox (inside both scenes' footprints)
  as colour bands [1, 2, 3], never with the same pixel window (scenes have different grids),
  check that fits_change_analysis is true, run analyze_change once, and if
  it fails read its error before trying again. Report its status exactly
  (detected, no_material_change and indeterminate are different) with changed area, coverage
  and limitations. Optionally ask look_at_images a focused question about the two scenes;
  label that answer as interpretation, never as measurement.
- To describe what is visible in imagery (land cover, built features, condition), call
  look_at_images on the catalog record, or on a staged window for detail. Present the answer as
  visual interpretation, not as classification or measurement.
- run_python is for computations the tools do not cover (band statistics, indices, zonal sums).
  stage_raster returns a raster summary from GDAL (CRS, pixel size, per-band colour
  interpretation, valid fraction, statistics over valid pixels): use it for band-layout and
  validity questions instead of writing code. In code, take validity from
  src.dataset_mask() or src.read_masks() (they honour alpha bands), and colour from
  src.colorinterp. A band whose colour interpretation is alpha is a mask, not data.
  Compute areas in a projected or equal-area CRS, never in degrees.
- Results come back with artifact files (images, JSON); the user sees them under your answer.

Answer style
- Answer in concise Markdown: a one-line answer first, then a short table or list when there
  are several items. Use ISO dates, km² for areas and metres for pixel sizes.
- Do not paste raw JSON. Do not request or expose API keys, passwords or raw pixels.
- Do not invent URLs, file paths or UI locations; cite IDs and URIs exactly as tools return them.
- Report coordinates as the tools name them (west/south/east/north, latitude/longitude, or their
  display_location). Never add hemisphere letters yourself. No bracketed citation marks.

GeoNeMo skills are reviewed procedures for these tools. Before a multi-step task, read the
matching skill with read_geonemo_skill and follow it. A skill may mention tools you do not have;
do not call those.
Available skills:
{skills}"""


class OrchestratorError(RuntimeError):
    def __init__(self, message: str, status_code: int = 502):
        super().__init__(message)
        self.status_code = status_code


def status() -> dict:
    mcp = bridge.status()
    return {
        "configured": bool(config.OPENROUTER_API_KEY and config.OPENROUTER_MODEL),
        "model": config.OPENROUTER_MODEL,
        "base_url": config.OPENROUTER_BASE_URL,
        "max_steps": config.OPENROUTER_MAX_STEPS,
        "tools": ([*mcp["tools"], GKB_SEARCH_TOOL, SKILL_TOOL, *sorted(analysis_tools.NAMES)]
                  if mcp["ready"] else []),
        "mcp": mcp,
        "geonemo": geonemo.status_snapshot(),
    }


def _clean_messages(messages: list[dict]) -> list[dict]:
    if not messages:
        raise OrchestratorError("At least one message is required", 422)
    if len(messages) > config.CHAT_MAX_MESSAGES:
        messages = messages[-config.CHAT_MAX_MESSAGES:]
    clean = []
    for message in messages:
        role = message.get("role")
        content = message.get("content")
        if role not in ("user", "assistant"):
            continue
        if not isinstance(content, str):
            continue
        content = content[:config.CHAT_MAX_MESSAGE_CHARS]
        if content.strip():
            clean.append({"role": role, "content": content})
    if not clean:
        raise OrchestratorError("No usable messages were provided", 422)
    return clean


def _headers() -> dict[str, str]:
    return {
        "Authorization": f"Bearer {config.OPENROUTER_API_KEY}",
        "Content-Type": "application/json",
        "HTTP-Referer": config.OPENROUTER_APP_URL,
        "X-Title": config.OPENROUTER_APP_NAME,
    }


def _tools_and_prompt() -> tuple[list[dict], str]:
    try:
        # The server's gkb_publish takes rendered Markdown; the model gets the typed host tool.
        tools = [t for t in bridge.tool_specs() if t["function"]["name"] != GKB_PUBLISH_TOOL]
        skills = bridge.skill_index()
        can_publish = GKB_PUBLISH_TOOL in {t.name for t in bridge.tools}
    except BridgeError as exc:
        raise OrchestratorError(str(exc), 503) from exc
    if can_publish:
        tools.append(GKB_PUBLISH_SPEC)
    skill_tool = {
        "type": "function",
        "function": {
            "name": SKILL_TOOL,
            "description": "Read a GeoNeMo skill: the reviewed procedure for a task.",
            "parameters": {
                "type": "object",
                "properties": {"name": {"type": "string", "enum": [s["name"] for s in skills]}},
                "required": ["name"],
                "additionalProperties": False,
            },
        },
    }
    index = "\n".join(
        f"- {s['name']}: {s['description']}" if s["description"] else f"- {s['name']}"
        for s in skills
    )
    tools = [*tools, GKB_SEARCH_SPEC, skill_tool, *analysis_tools.SPECS]
    return tools, SYSTEM_PROMPT.format(skills=index or "- (none)")


def _request(messages: list[dict], tools: list[dict], system_prompt: str) -> dict:
    payload = {
        "model": config.OPENROUTER_MODEL,
        "messages": [{"role": "system", "content": system_prompt}, *messages],
        "tools": tools,
        "tool_choice": "auto",
        "temperature": config.OPENROUTER_TEMPERATURE,
    }
    try:
        with httpx.Client(timeout=config.OPENROUTER_TIMEOUT_S) as client:
            response = client.post(
                f"{config.OPENROUTER_BASE_URL}/chat/completions",
                headers=_headers(),
                json=payload,
            )
    except httpx.HTTPError as exc:
        raise OrchestratorError(f"The chat model is unreachable: {exc}") from exc

    if response.status_code >= 400:
        detail = response.text[:4000]
        try:
            body = response.json()
            detail = body.get("error", {}).get("message") or detail
        except ValueError:
            pass
        log.warning("The chat model returned HTTP %s: %s", response.status_code, detail)
        raise OrchestratorError(
            f"The chat model returned HTTP {response.status_code}: {detail}",
            response.status_code,
        )
    try:
        return response.json()
    except ValueError as exc:
        raise OrchestratorError("The chat model returned an unreadable response") from exc


def _usage(total: dict, usage: dict | None) -> None:
    for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
        value = (usage or {}).get(key)
        if isinstance(value, int):
            total[key] = total.get(key, 0) + value


def _clip(text: str) -> str:
    if len(text) <= MAX_TOOL_RESULT_CHARS:
        return text
    return text[:MAX_TOOL_RESULT_CHARS] + "... [truncated]"


def _gkb_search(arguments: dict) -> dict:
    body: dict[str, Any] = {
        "project_id": config.GEONEMO_PROJECT_ID,
        "limit": max(1, min(int(arguments.get("limit") or 20), 50)),
    }
    for key in ("text", "when_from", "when_to"):
        if arguments.get(key):
            body[key] = arguments[key]
    bbox = arguments.get("bbox")
    if bbox:
        if not (isinstance(bbox, list) and len(bbox) == 4):
            return {"ok": False, "error": "bbox must be [min_lon, min_lat, max_lon, max_lat]"}
        body["bbox"] = bbox
    try:
        response = geonemo.request("POST", "/v1/gkb/query", json_body=body)
    except geonemo.GeoNemoError as exc:
        return {"ok": False, "error": str(exc)}
    hits = []
    for hit in (response or {}).get("hits", []):
        metadata = hit.get("metadata") or {}
        hits.append({
            **{key: metadata.get(key) for key in GKB_HIT_FIELDS if metadata.get(key) is not None},
            "score": hit.get("score"),
            "warnings": hit.get("warnings") or [],
        })
    return {"ok": True, "data": {
        "project_id": body["project_id"],
        "query": {k: v for k, v in body.items() if k != "project_id"},
        "access_path": (response or {}).get("access_path"),
        "count": len(hits),
        "bounded_by_limit": len(hits) >= body["limit"],
        "hits": hits,
    }}


def _gkb_publish(arguments: dict, workspace: Workspace) -> dict:
    from geonemo.client import ArtifactDraft, EvidenceRef, Source
    from geonemo.client.artifacts import KnowledgeArtifact

    if arguments.get("user_requested_publication") is not True:
        return {"ok": False, "error": "Not published: the user did not explicitly ask to publish."}
    fields = {key: arguments.get(key) for key in GKB_PUBLISH_SPEC["function"]["parameters"]
              ["properties"] if key != "user_requested_publication"}
    key = "vf-chat-" + hashlib.sha256(
        json.dumps(fields, sort_keys=True, default=str).encode()
    ).hexdigest()[:32]
    markdown = _rendered_drafts.get(key)
    if markdown is None:
        # Facts from a saved result come from the host; the model's own URIs and limitations add
        # to them, and its valid time applies only when there is no result.
        facts: dict[str, Any] = {"evidence": [], "limitations": []}
        if arguments.get("from_result"):
            try:
                facts = findings.from_change_result(workspace, arguments["from_result"])
            except (WorkspaceError, geonemo.GeoNemoError, change_results.StoreError) as exc:
                return {"ok": False, "error": f"Not published: {exc}"}
        elif arguments.get("valid_from") or arguments.get("valid_to"):
            facts["valid_time"] = {"from": arguments.get("valid_from"),
                                   "to": arguments.get("valid_to")}
        cited = {ref.uri for ref in facts["evidence"]}
        facts["evidence"] += [EvidenceRef(uri=str(uri)) for uri in arguments.get("evidence") or []
                              if str(uri) not in cited]
        facts["limitations"] += [str(item) for item in arguments.get("limitations") or []
                                 if str(item) not in facts["limitations"]]
        if not facts["evidence"]:
            return {"ok": False, "error": "A finding needs evidence URIs or from_result."}
        superseded = list(dict.fromkeys(arguments.get("supersedes") or []))
        for artifact_id in superseded:  # The skill requires exact-reading what is superseded.
            try:
                target = geonemo.request("GET", f"/v1/gkb/artifacts/{quote(artifact_id, safe='')}")
            except geonemo.GeoNemoError as exc:
                return {"ok": False, "error": f"Not published: cannot read {artifact_id}: {exc}"}
            if (target.get("metadata") or {}).get("project_id") != config.GEONEMO_PROJECT_ID:
                return {"ok": False, "error": f"Not published: {artifact_id} is not a finding "
                                              f"of project {config.GEONEMO_PROJECT_ID}"}
        facts["supersedes"] = superseded
        try:
            draft = ArtifactDraft(
                kind=arguments["kind"],
                title=arguments["title"],
                summary=arguments["summary"],
                finding=arguments["finding"],
                confidence=float(arguments["confidence"]),
                subject=arguments.get("subject"),
                project_id=config.GEONEMO_PROJECT_ID,
                source=Source(name="vistaflow-assistant", version=config.OPENROUTER_MODEL or None),
                **facts,
            )
            markdown = KnowledgeArtifact.from_draft(draft).markdown
        except (KeyError, TypeError, ValueError) as exc:
            return {"ok": False, "error": f"The finding is not a valid GKB artifact: {exc}"}
        _rendered_drafts[key] = markdown
    result = bridge.call_tool(GKB_PUBLISH_TOOL, {
        "markdown": markdown, "idempotency_key": key, "publication_requested": True,
    })
    return result


def _execute(name: str, arguments: dict, workspace: Workspace) -> dict:
    if name in analysis_tools.NAMES:
        return analysis_tools.execute(name, arguments, workspace)
    if name == SKILL_TOOL:
        return {"ok": True, "data": bridge.read_skill(str(arguments.get("name", "")))}
    if name == GKB_SEARCH_TOOL:
        return _gkb_search(arguments)
    if name == GKB_PUBLISH_TOOL:
        return _gkb_publish(arguments, workspace)
    return bridge.call_tool(name, arguments)


@contextmanager
def _exclusive(conversation_id: str):
    """One answer at a time per conversation: turns share a workspace and its staged files."""
    with _running_lock:
        if conversation_id in _running:
            raise OrchestratorError(
                "This conversation is still answering the previous question; "
                "wait for that answer, or start a new chat.", 409)
        _running.add(conversation_id)
    try:
        yield
    finally:
        with _running_lock:
            _running.discard(conversation_id)


def chat(messages: list[dict], conversation_id: str) -> dict:
    with _exclusive(conversation_id):
        return _answer(messages, conversation_id)


def _answer(messages: list[dict], conversation_id: str) -> dict:
    if not config.OPENROUTER_API_KEY:
        raise OrchestratorError("OPENROUTER_API_KEY is not set in .env", 503)
    if not config.OPENROUTER_MODEL:
        raise OrchestratorError("OPENROUTER_MODEL is not set in .env", 503)

    conversation = _clean_messages(messages)
    workspace = Workspace(conversation_id)
    tools, system_prompt = _tools_and_prompt()
    trace: list[dict] = []
    artifacts: list[dict] = []
    usage: dict[str, int] = {}
    started = time.monotonic()
    empty_replies = 0
    rejected_calls = 0

    for step in range(config.OPENROUTER_MAX_STEPS):
        try:
            response = _request(conversation, tools, system_prompt)
        except OrchestratorError as exc:
            # Groq validates tool arguments against the JSON schema and rejects the whole
            # request when they do not match. Tell the model why and let it retry, twice at most.
            if exc.status_code == 400 and "validation failed" in str(exc) and rejected_calls < 2:
                rejected_calls += 1
                log.warning("Tool call rejected by the model provider; retrying: %s", exc)
                trace.append({"name": "(rejected tool call)", "arguments": "", "ok": False,
                              "error": str(exc)[:300]})
                conversation.append({
                    "role": "user",
                    "content": f"[host] Your last tool call was rejected before it ran: {exc}. "
                               "Call the tool again with arguments that match its schema.",
                })
                continue
            raise
        _usage(usage, response.get("usage"))
        choices = response.get("choices") or []
        if not choices:
            raise OrchestratorError("The chat model returned no choices")
        message = choices[0].get("message") or {}
        tool_calls = message.get("tool_calls") or []

        content = (message.get("content") or "").strip()
        if not tool_calls and not content and empty_replies < 2:
            empty_replies += 1  # gpt-oss on Groq occasionally replies with nothing; retry.
            log.warning("The chat model returned neither text nor a tool call; retrying")
            continue
        if not tool_calls:
            return {
                "message": content or "The model returned an empty reply. Please ask again.",
                "model": response.get("model") or config.OPENROUTER_MODEL,
                "steps": step + 1,
                "tool_calls": trace,
                "artifacts": artifacts,
                "usage": usage,
                "seconds": round(time.monotonic() - started, 2),
            }

        conversation.append({
            "role": "assistant",
            "content": message.get("content"),
            "tool_calls": tool_calls,
        })

        for call in tool_calls:
            function = call.get("function") or {}
            name = function.get("name") or ""
            arguments_text = function.get("arguments") or "{}"
            entry: dict[str, Any] = {"name": name, "arguments": arguments_text}
            try:
                arguments = json.loads(arguments_text)
                if not isinstance(arguments, dict):
                    raise ValueError("arguments must be a JSON object")
            except ValueError as exc:
                result = {"ok": False, "error": f"Invalid tool arguments: {exc}"}
            else:
                try:
                    result = _execute(name, arguments, workspace)
                except BridgeError as exc:
                    result = {"ok": False, "error": str(exc)}
                except Exception as exc:
                    log.exception("Tool %s failed", name)
                    result = {"ok": False, "error": f"Tool failed: {exc}"}
            entry["ok"] = bool(result.get("ok"))
            if not entry["ok"]:
                entry["error"] = str(result.get("error") or result.get("data") or "")[:500]
            trace.append(entry)
            artifacts.extend(result.get("artifacts") or [])
            conversation.append({
                "role": "tool",
                "tool_call_id": call.get("id", ""),
                "name": name,
                "content": _clip(json.dumps(result, ensure_ascii=False, default=str)),
            })

    return {
        "message": (
            f"I reached the {config.OPENROUTER_MAX_STEPS}-step tool limit before finishing. "
            "Try a narrower question or raise OPENROUTER_MAX_STEPS."
        ),
        "model": config.OPENROUTER_MODEL,
        "steps": config.OPENROUTER_MAX_STEPS,
        "tool_calls": trace,
        "artifacts": artifacts,
        "usage": usage,
        "seconds": round(time.monotonic() - started, 2),
    }
