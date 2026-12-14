"""GeoNeMo MCP client: one long-lived `geonemo-mcp` stdio session for the chat.

Starting the bridge takes about 10 s (WSL + GeoNeMo imports), so one session is kept open
in a background event loop and reused. A single task owns the session; other threads hand
it work through a queue and wait on a future. If the session dies it is restarted on the
next call.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import json
import logging
import os
import shlex
import threading
from pathlib import Path
from typing import Any, Awaitable, Callable

from mcp import ClientSession, MCPError, StdioServerParameters
from mcp.client.stdio import stdio_client

from app import config

log = logging.getLogger(__name__)

SKILL_PREFIX = "skill://"


class BridgeError(RuntimeError):
    """The MCP bridge could not be started or did not answer."""


def _wsl_path(path: Path) -> str:
    """C:\\a\\b -> /mnt/c/a/b"""
    resolved = path.resolve()
    drive = resolved.drive.rstrip(":").lower()
    rest = resolved.as_posix()[len(resolved.drive):]
    return f"/mnt/{drive}{rest}"


def _server_params() -> StdioServerParameters:
    token = config.geonemo_token() or "local"  # Any value works while GeoNeMo auth is off.
    env = {**os.environ, "GEONEMO_SERVICES_TOKEN": token}
    if config.GEONEMO_MCP_VIA_WSL:
        scope = _wsl_path(config.GEONEMO_MCP_SCOPE_FILE)
        command = f"{config.GEONEMO_MCP_BIN} --scope-file {shlex.quote(scope)}"
        env["WSLENV"] = "GEONEMO_SERVICES_TOKEN"  # Pass the token without a command line.
        return StdioServerParameters(
            command="wsl.exe", args=["-e", "bash", "-lc", command], env=env
        )
    return StdioServerParameters(
        command=os.path.expanduser(config.GEONEMO_MCP_BIN),
        args=["--scope-file", str(config.GEONEMO_MCP_SCOPE_FILE)],
        env=env,
    )


def _allowed_tools() -> set[str] | None:
    """Tool names from the scope file. `tools/list` shows every installed tool."""
    try:
        scope = json.loads(config.GEONEMO_MCP_SCOPE_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise BridgeError(
            f"Cannot read the MCP scope file {config.GEONEMO_MCP_SCOPE_FILE}: {exc}"
        ) from exc
    names = scope.get("allowed_tools")
    return None if not names or "*" in names else set(names)


def _front_matter_description(text: str) -> str:
    """The `description:` line of a SKILL.md YAML front matter block."""
    lines = text.splitlines()
    if not lines or lines[0].strip() != "---":
        return ""
    for line in lines[1:]:
        if line.strip() == "---":
            break
        if line.startswith("description:"):
            return line[len("description:"):].strip().strip("\"'")
    return ""


def _result(result) -> dict:
    """An MCP tool result as {"ok": bool, "data": ...}."""
    if result.structured_content is not None:
        data: Any = result.structured_content
    else:
        texts = [item.text for item in result.content if getattr(item, "type", "") == "text"]
        data = "\n".join(texts)
    return {"ok": not result.is_error, "data": data}


class GeoNemoMcp:
    def __init__(self):
        self._lock = threading.Lock()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._jobs: asyncio.Queue | None = None
        self._ready: concurrent.futures.Future | None = None
        self._alive = False
        self.tools: list = []
        self.skills: list[dict] = []
        self.error = ""

    # --- lifecycle ---
    def start(self) -> concurrent.futures.Future:
        """Start the session in the background unless it is running or starting."""
        with self._lock:
            if self._ready is not None and (self._alive or not self._ready.done()):
                return self._ready
            if self._loop is None:
                self._loop = asyncio.new_event_loop()
                threading.Thread(
                    target=self._loop.run_forever, name="geonemo-mcp", daemon=True
                ).start()
            log.info("Starting the GeoNeMo MCP bridge")
            self._ready = concurrent.futures.Future()
            asyncio.run_coroutine_threadsafe(self._serve(self._ready), self._loop)
            return self._ready

    def close(self) -> None:
        if self._loop is not None and self._alive and self._jobs is not None:
            self._loop.call_soon_threadsafe(self._jobs.put_nowait, None)

    def _ensure(self) -> None:
        ready = self.start()
        try:
            ready.result(timeout=config.GEONEMO_MCP_START_TIMEOUT_S)
        except concurrent.futures.TimeoutError as exc:
            raise BridgeError("The GeoNeMo MCP bridge is still starting; try again") from exc
        except BridgeError:
            raise
        except Exception as exc:
            raise BridgeError(f"The GeoNeMo MCP bridge failed to start: {exc}") from exc

    async def _serve(self, ready: concurrent.futures.Future) -> None:
        jobs: asyncio.Queue = asyncio.Queue()
        self._jobs = jobs
        try:
            allowed = _allowed_tools()
            config.GEONEMO_MCP_LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
            with open(config.GEONEMO_MCP_LOG_FILE, "a", encoding="utf-8") as errlog:
                async with stdio_client(_server_params(), errlog=errlog) as (read, write):
                    async with ClientSession(read, write) as session:
                        await asyncio.wait_for(
                            session.initialize(), config.GEONEMO_MCP_START_TIMEOUT_S
                        )
                        tools = (await session.list_tools()).tools
                        resources = (await session.list_resources()).resources
                        self.tools = [t for t in tools if allowed is None or t.name in allowed]
                        self.skills = [
                            {
                                "name": str(r.uri)[len(SKILL_PREFIX):].split("/")[0],
                                "uri": str(r.uri),
                                "description": r.description or r.title or "",
                            }
                            for r in resources
                            if str(r.uri).startswith(SKILL_PREFIX)
                            and str(r.uri).endswith("/SKILL.md")
                        ]
                        for skill in self.skills:  # The resource text is generic; use the skill's own.
                            text = await self._read(session, skill["uri"])
                            skill["description"] = _front_matter_description(text) or skill["description"]
                        self._alive, self.error = True, ""
                        log.info("GeoNeMo MCP bridge ready: %d tool(s) in scope, %d skill(s)",
                                 len(self.tools), len(self.skills))
                        ready.set_result(True)
                        await self._work(session, jobs)
        except BaseException as exc:  # noqa: BLE001 - also ExceptionGroup from anyio
            self.error = f"{type(exc).__name__}: {exc}"
            log.warning("GeoNeMo MCP bridge stopped: %s (log: %s)",
                        self.error, config.GEONEMO_MCP_LOG_FILE)
            if not ready.done():
                ready.set_exception(BridgeError(self.error))
        finally:
            self._alive = False
            while not jobs.empty():
                job = jobs.get_nowait()
                if job is not None and not job[1].done():
                    job[1].set_exception(BridgeError("The GeoNeMo MCP bridge stopped"))

    async def _work(self, session: ClientSession, jobs: asyncio.Queue) -> None:
        while True:
            job = await jobs.get()
            if job is None:
                return
            work, future = job
            try:
                value = await asyncio.wait_for(work(session), config.GEONEMO_MCP_CALL_TIMEOUT_S)
            except MCPError as exc:  # The server answered with an error; the session is fine.
                future.set_exception(BridgeError(str(exc)))
            except Exception as exc:  # Timeout or broken pipe: restart on the next call.
                future.set_exception(BridgeError(f"{type(exc).__name__}: {exc}"))
                raise
            else:
                future.set_result(value)

    def _run(self, work: Callable[[ClientSession], Awaitable[Any]]) -> Any:
        self._ensure()
        future: concurrent.futures.Future = concurrent.futures.Future()

        def put() -> None:
            if self._alive and self._jobs is not None:
                self._jobs.put_nowait((work, future))
            else:
                future.set_exception(BridgeError("The GeoNeMo MCP bridge is restarting"))

        self._loop.call_soon_threadsafe(put)
        return future.result(timeout=config.GEONEMO_MCP_CALL_TIMEOUT_S + 10)

    # --- API ---
    def status(self) -> dict:
        """Non-blocking; also starts the bridge if it is not running."""
        ready = self.start()
        return {
            "transport": "stdio (wsl.exe geonemo-mcp)" if config.GEONEMO_MCP_VIA_WSL
            else "stdio (geonemo-mcp)",
            "scope_file": str(config.GEONEMO_MCP_SCOPE_FILE),
            "ready": self._alive,
            "starting": not ready.done(),
            "error": self.error,
            "tools": [tool.name for tool in self.tools],
            "skills": [skill["name"] for skill in self.skills],
        }

    def describe(self) -> dict:
        self._ensure()
        return {
            "tools": [{"name": t.name, "description": t.description or ""} for t in self.tools],
            "skills": self.skills,
        }

    def tool_specs(self) -> list[dict]:
        """The in-scope MCP tools in OpenAI function-calling format."""
        self._ensure()
        return [
            {
                "type": "function",
                "function": {
                    "name": tool.name,
                    "description": tool.description or "",
                    "parameters": tool.input_schema or {"type": "object", "properties": {}},
                },
            }
            for tool in self.tools
        ]

    def skill_index(self) -> list[dict]:
        self._ensure()
        return self.skills

    def call_tool(self, name: str, arguments: dict) -> dict:
        self._ensure()
        if name not in {tool.name for tool in self.tools}:
            raise BridgeError(f"Tool {name} is not in the MCP scope")
        return self._run(lambda session: self._call(session, name, arguments))

    @staticmethod
    async def _call(session: ClientSession, name: str, arguments: dict) -> dict:
        return _result(await session.call_tool(name, arguments))

    def read_skill(self, name: str) -> str:
        self._ensure()
        skill = next((s for s in self.skills if s["name"] == name), None)
        if skill is None:
            raise BridgeError(f"Unknown skill {name}. Use one of: {[s['name'] for s in self.skills]}")
        return self._run(lambda session: self._read(session, skill["uri"]))

    @staticmethod
    async def _read(session: ClientSession, uri: str) -> str:
        result = await session.read_resource(uri)
        return "\n".join(getattr(item, "text", "") or "" for item in result.contents)


bridge = GeoNemoMcp()
