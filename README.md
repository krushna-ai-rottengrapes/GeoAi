# VistaFlow

Geospatial workspace for GeoNeMo core services, LULC runs and an OpenRouter
tool-calling instructor, with a Next.js UI and a FastAPI backend.

This repository currently implements Phases 0–3:

- GeoNeMo core services on the CPU host (catalog, layers, media, GKB, retrieval,
  status, telemetry).
- A safe backend proxy for the UI pages, and a tool-calling chat over GeoNeMo's MCP tools and skills.
- A Next.js workspace UI for dashboard, catalog, layers, media, GKB, retrieval,
  status, LULC and chat.
- The existing LULC pipeline: upload a GeoTIFF, embed or extract tile features,
  cluster into five land-cover classes, and download mask, overlay, GeoJSON and
  metrics.

Reference agents, private NVIDIA registry access and cloud GPU hardening are
later phases.

## Layout

| Path | Runs on | Purpose |
|---|---|---|
| `app/` | CPU host | FastAPI, SQLite records, SSH client, GeoNeMo proxy, orchestrator |
| `worker/` | GPU host | Tiling, GeoNeMo embeddings or local features, KMeans, vectorisation |
| `web/` | CPU host | Next.js 16 workspace UI |
| `deploy.py` | CPU host | GPU server setup and worker code upload |
| `models/` | GPU host | Local model weights (ignored by git) |

Settings are in `app/config.py` and `worker/config.py`. Secrets are only in
`.env`, which is ignored by git.

## Prerequisites

- Python 3.12 and `uv` on the CPU host.
- Node.js 20.9+ and npm for the Next.js UI.
- GeoNeMo host-native: Linux or WSL2 with PostgreSQL 16 and PostGIS.
  Native Windows Python is not supported because GeoNeMo uses POSIX `fcntl`.
- Docker with the Compose v2 plugin is optional; it is no longer required for
  GeoNeMo core services.
- A reachable GPU host over SSH for LULC jobs.
- An OpenRouter API key and a tool-calling model ID for chat.

GeoNeMo reference agents and NeMo Platform GPU jobs need NVIDIA private-registry
access. Phases 0–3 do not: the own orchestrator only needs the GeoNeMo REST API.

## Setup

```powershell
uv venv --python 3.12 .venv
uv pip install --python .venv -r requirements.txt
copy .env.example .env
```

Fill `.env`:

```ini
GEONEMO_BASE_URL=http://127.0.0.1:8101
GEONEMO_PROJECT_ID=vistaflow
GEONEMO_EMBEDDING_MODEL=nemotron
GEONEMO_BACKEND=geonemo
OPENROUTER_API_KEY=sk-or-...
OPENROUTER_MODEL=<provider>/<tool-calling-model>
SSH_PASSWORD=...
HF_TOKEN=...
```

`OPENROUTER_MODEL` must be a model that supports tool calls. OpenRouter is used
only for chat/tool selection. It does **not** provide embedding models; use
GeoNeMo embeddings through NVIDIA Build or set `GEONEMO_BACKEND=local`.

GPU server setup:

```powershell
.venv\Scripts\python deploy.py setup
```

The server SSH host key must be in `.known_hosts` or the system known-hosts
file.

## Run

CPU host backend:

```powershell
.venv\Scripts\python -m app.main
```

Next.js UI:

```powershell
cd web
npm install
npm run dev
```

- UI: http://127.0.0.1:3000
- Backend API: http://127.0.0.1:8000
- API docs: http://127.0.0.1:8000/docs

The Next.js rewrite sends `/api/*` to `http://127.0.0.1:8000`. Override with
`API_ORIGIN` when the backend runs on another host:

```powershell
$env:API_ORIGIN="http://192.168.1.50:8000"; npm run dev
```

For production:

```powershell
cd web
npm run build
npm run start
```

## GeoNeMo core stack

GeoNeMo runs natively on Linux or WSL2 against PostgreSQL 16 with PostGIS.
Native Windows Python is not supported: the GKB and idempotency layers import
POSIX `fcntl`.

### Host-native setup (WSL/Linux/VPS)

One-time setup:

```bash
bash deploy/host-native/setup.sh
bash deploy/host-native/setup-db.sh
```

`setup.sh` creates `geonemo/.env`, the WSL/Linux data directories, and an
isolated `uv` environment. It does not need Docker. `setup-db.sh` needs
sudo/root; it creates the database role, the five GeoNeMo databases, and
PostGIS. By default it uses the current OS user with peer authentication.

Start the core services:

```bash
bash deploy/host-native/run.sh migrate
bash deploy/host-native/run.sh api
bash deploy/host-native/run.sh worker
bash deploy/host-native/run.sh maintenance
```

The UI pages call the GeoNeMo REST API through the backend proxy. The chat gets
its tools and skills from GeoNeMo's **stdio MCP bridge** (`geonemo-mcp`), which
the backend starts itself through `wsl.exe` and keeps running (first start takes
about 10 s; its log is `data/mcp.log`). No separate MCP service is needed.

- Which tools the model may call is set by
  `deploy/host-native/geonemo-scope.json` (`allowed_tools`, `allowed_collections`).
- The bridge also lists GeoNeMo's skills; the model reads one with
  `read_geonemo_skill` before a multi-step task.
- Settings: `GEONEMO_MCP_SCOPE_FILE`, `GEONEMO_MCP_BIN`, `GEONEMO_MCP_VIA_WSL`
  (set to `0` where GeoNeMo is installed natively).

`run.sh mcp` starts GeoNeMo's *HTTP* MCP server (port 8200 here) for external
clients. It requires GeoNeMo auth (MCP delegation tokens), which is off in this
setup, so it rejects requests. To use GeoNeMo from Claude Code, use the stdio
bridge instead:

```powershell
claude mcp add geonemo -- wsl.exe -e bash -lc "GEONEMO_SERVICES_TOKEN=local ~/.local/share/uv/geonemo-venv/bin/geonemo-mcp --scope-file /mnt/c/Users/scs/Desktop/vistaflow/GeoAi/deploy/host-native/geonemo-scope.json"
```

The health monitor is optional (`run.sh health-monitor`). Without it,
`/v1/health/ready` returns `503` and the status endpoint falls back to
`/v1/health/live`.

### VPS handoff

The same scripts work on a Linux VPS. Install Python 3.12, `uv`, and PostgreSQL
16 with PostGIS first. Then provide a dedicated database role and password:

```bash
GEONEMO_DB_USER=geonemo GEONEMO_DB_HOST=127.0.0.1 GEONEMO_DB_PASSWORD='replace-me' bash deploy/host-native/setup.sh --force

GEONEMO_DB_USER=geonemo GEONEMO_DB_HOST=127.0.0.1 GEONEMO_DB_PASSWORD='replace-me' bash deploy/host-native/setup-db.sh
```

Copy `~/.local/share/geonemo` and the GeoNeMo PostgreSQL databases when moving
an existing installation. The generated `geonemo/.env` is ignored by git and
should be regenerated or copied separately.

### Docker alternative

Docker remains optional. When using it, generate the compose file list with
`deploy/compose_files.py` and always pass
`--env-file deploy/development/development.env` plus the generated `-f` files;
otherwise Docker tries to pull the local `geonemo-services:local` image.

Then open:

- Toolkit API: http://127.0.0.1:8101/docs
- MCP: http://127.0.0.1:8201/mcp
- Optional console: http://127.0.0.1:3101

Embeddings: configure NVIDIA Build or a local embedding gateway in
`deploy/configs/inference-gateways.yaml`, or use `GEONEMO_BACKEND=local` to keep
LULC fully local. OpenRouter cannot register as an embedding provider.

## Workflow

1. Start the CPU-host backend and Next.js UI.
2. Start the GeoNeMo core services and seed catalog/GKB data.
3. Use **Overview** and **Status** to confirm connectivity.
4. Use **Catalog**, **Layers**, **Media**, **Knowledge**, **Retrieval** and
   **API explorer** against GeoNeMo.
5. Use **LULC runs** to create a project, upload a GeoTIFF, start a five-class
   KMeans run, watch progress, and download outputs.
6. Use **Chat** after setting `OPENROUTER_API_KEY` and `OPENROUTER_MODEL`.

GeoNeMo being offline is shown as a normal error state; the LULC page still
works when the GPU host is reachable.

## Chat analysis tools

Besides GeoNeMo's MCP tools, the chat model gets eleven host tools
(`app/analysis_tools.py`). They work in a per-conversation workspace,
`data/workspaces/<conversation_id>/`, and every file they write is shown under
the answer.

| Tool | What it does | Needs |
|---|---|---|
| `stage_raster` | Copies a record's raster (or a window up to 4096 px) from GeoNeMo's media service, records its provenance, and returns a GDAL summary: CRS, pixel size, band colour interpretation, valid fraction, statistics | GeoNeMo API |
| `read_media` | GeoNeMo histogram (valid pixels) and pixel values, without staging | GeoNeMo API |
| `catalog_extent`, `catalog_overlap`, `catalog_region_search`, `verify_raster_overlap` | GeoNeMo imagery-discovery scripts: collection extent, footprint hotspots and aligned sets, polygon selection, valid-pixel overlap | `uv` on the backend host |
| `analyze_change` | GeoNeMo `geonemo-change-analysis` on two staged records | `uv` |
| `assess_measurements` | GeoNeMo baseline assessment against exact-read GKB findings | `uv` |
| `render_report` | GeoNeMo report renderer (Markdown + HTML) for a saved `result.json` | `uv` |
| `run_python` | Model-written Python in a Docker sandbox: no network, read-only root, non-root, 2 CPUs / 2 GB / 120 s | `docker build -t vistaflow-sandbox:1 deploy/sandbox` |
| `look_at_images` | Asks `VISION_MODEL` about one image, or compares two under GeoNeMo's `geonemo-change-vision/v1` protocol | A vision model on the chat provider |

Workspaces are not cleaned up automatically yet.

## Deployment split

| Component | CPU host | GPU host |
|---|---|---|
| Next.js UI | yes | no |
| FastAPI backend / BFF | yes | no |
| OpenRouter calls | yes | no |
| GeoNeMo core, Postgres, GKB workers | yes | no |
| LULC worker and GPU operation tools | no | yes |

Uploads and downloads stream over SSH/SFTP. Use SSHFS for paths that GeoNeMo
must read directly. The current CPU host is the WSL machine; move it to a VPS
when the deployment is ready.

## API

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/health`, `/api/config`, `/api/classes`, `/api/models` | Backend and engine metadata |
| GET | `/api/geonemo/status`, `/health`, `/discovery`, `/tools` | GeoNeMo connection and tool list |
| GET | `/api/geonemo/proxy?path=/v1/...&...` | Safe GET proxy |
| POST | `/api/geonemo/proxy` | Safe POST proxy with `{ "path": "/v1/...", "body": ... }` |
| GET | `/api/geonemo/file?path=/v1/...` | Stream a GeoNeMo media file |
| GET | `/api/chat/status` | OpenRouter and tool readiness |
| POST | `/api/chat` | `{ "messages": [{ "role": "user", "content": "..." }] }` |
| GET | `/api/projects`, `/api/projects/{id}` | Projects, images and runs |
| POST | `/api/projects` | `{ "name": "..." }` |
| POST | `/api/projects/{id}/images?filename=area.tif` | Raw GeoTIFF bytes |
| POST | `/api/projects/{id}/runs` | `{ "image_id": "...", "engine": "geonemo_lulc", "model_pack": "nemotron", "params": { "n_clusters": 5 } }` |
| GET | `/api/runs/{run_id}` | Run status and result |
| GET | `/api/runs/{run_id}/files/{mask,overlay,vectors,result}` | Result downloads |
| DELETE | `/api/runs/{id}`, `/api/images/{id}`, `/api/projects/{id}` | Delete records and files |

## Storage and deletion

- Images and run results live only on the GPU host under `REMOTE_DATA_DIR`.
- The CPU host keeps SQLite records (`data/vistaflow.db`) and logs.
- Uploads stream through the backend without being saved on the CPU host.
- Deleting needs the GPU host reachable and is refused while a related run is
  queued or running.
- Layout: `projects/<project>/inputs/<image>.tif` and
  `projects/<project>/runs/<run>/`.

## Debug logs

`LOG_LEVEL=DEBUG` in `.env` enables verbose host logs. The worker defaults to
`WORKER_LOG_LEVEL=DEBUG`. Logs show requests, tool calls, queue transitions,
raster details, tiling, GeoNeMo requests, KMeans iterations, output paths and
full tracebacks. Use `INFO` to quiet per-tile messages.

Host logs: `data/app.log`. GPU logs: `data/worker.log`.

## Known limits

- No authentication; the API and UI listen on local addresses only.
- Chat tool calls are not streamed; the final response returns after the loop.
- OpenRouter has no embeddings; GeoNeMo or local features must provide them.
- Reference agents and NeMo Platform jobs need NVIDIA private access.
- LULC currently maps tiles to five classes: water, forest, cropland, built-up
  and bare soil.
