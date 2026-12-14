# GeoAi (VistaFlow + GeoNeMo) — Senior AI Engineer Onboarding & Architecture Review

> **Audience:** Engineers onboarding onto `GeoAi` who need to know **what is built**, **why each piece exists**, **what is bypassed or incomplete**, and **what the end goal is** before shipping new features.

---

## 1. End Goal & Product Vision

**GeoAi (VistaFlow)** is a full-stack geospatial AI platform designed to turn raw satellite/aerial imagery (GeoTIFFs) into searchable spatial catalogs, analytical knowledge, and GPU-computed map layers—controlled via both a web console and a tool-calling AI assistant.

Concretely, the system combines four capabilities into one workspace:
1. **Geospatial Data & Knowledge Backend (`geonemo/`):** Spatial/temporal GeoTIFF catalog (PostGIS + H3), bounded raster tile/preview/pixel serving, Geospatial Knowledge Base (GKB), and optional vector similarity retrieval (Milvus + Clay/Nemotron).
2. **Remote GPU Inference Pipeline (`worker/` + `app/gpu.py`):** Offloads heavy raster math and deep-learning inference (5-class LULC clustering, SAM 3 text-prompt segmentation, and custom segmentation models) to a dedicated GPU host over SSH/SFTP without exposing public GPU ports.
3. **Agentic Chat Assistant (`app/orchestrator.py`):** Connects an OpenAI-compatible tool-calling LLM (currently Groq `openai/gpt-oss-120b`) to GeoNeMo's REST tools so analysts can query collections, inspect media metadata, search GKB findings, and check service health in natural language.
4. **Unified Operator UI (`web/` + `app/`):** A Next.js 16 frontend and FastAPI Backend-for-Frontend (BFF) that sits cleanly over both GeoNeMo and the remote GPU worker.

---

## 2. System Topology & Why It Is Split Across Three Runtimes

The project intentionally runs across **three execution boundaries** rather than one monolith:

```text
┌───────────────────────────────────────────────────────────────────────────┐
│ CPU Host — Windows (VistaFlow Control Plane & UI)                         │
│                                                                           │
│  [Next.js UI :3000] ──(/api/*)──▶ [FastAPI BFF :8000]                     │
│   web/app/*                        ├── SQLite (data/vistaflow.db)         │
│                                    ├── Groq Orchestrator (orchestrator.py)│
│                                    └── GeoNeMo Proxy (geonemo.py)         │
└─────────────────────────┬──────────────────────────────┬──────────────────┘
                          │ HTTP (127.0.0.1:8101)        │ SSH / SFTP + JSON-lines
                          ▼                              ▼
┌─────────────────────────────────────────┐ ┌───────────────────────────────┐
│ CPU Host — WSL2 / Linux (GeoNeMo Core)  │ │ GPU Host (192.168.1.142)      │
│                                         │ │                               │
│  [geonemo-services api --role toolkit]  │ │  [worker/main.py]             │
│  [geonemo-services gkb worker]          │ │   ├── lulc.py + kmeans.py     │
│  [geonemo-services gkb maintenance]     │ │   ├── sam3_client.py          │
│  [PostgreSQL 16 + PostGIS 3.4 (5 DBs)]  │ │   ├── pipeline.py + vectorize │
│  [~/.local/share/geonemo/{gkb,media}]   │ │   └── REMOTE_DATA_DIR (E:\)   │
└─────────────────────────────────────────┘ └───────────────────────────────┘
```

### Why this architecture was chosen
1. **Why GeoNeMo runs in WSL2/Linux instead of Windows:** `geonemo` relies on POSIX `fcntl` file locking and PostgreSQL + PostGIS peer/local socket authentication; native Windows Python cannot run it.
2. **Why raw TIFFs for LULC/SAM3 live only on the GPU host (`REMOTE_DATA_DIR`):** Multi-GB GeoTIFFs stream straight from the browser through `app/api.py` over SFTP to the GPU server (`app/remote_store.py`), avoiding duplicate storage on the CPU host.
3. **Why the GPU worker uses SSH stdin/stdout JSON-lines (`app/gpu.py`):** No open network ports or public auth surfaces are needed on the GPU machine, and the worker process keeps models warm in VRAM until `WORKER_IDLE_SHUTDOWN_S` (600 s).

---

## 3. What Is Implemented (Component-by-Component Inventory)

### A. FastAPI Backend & Orchestrator (`app/`)

| File | Responsibility | Key Details & Invariants |
|---|---|---|
| `app/config.py` | Central configuration | Loads `.env`. Defines SSH target (`REMOTE_OS="windows"`, `SSH_HOST="192.168.1.142"`), `GEONEMO_*` endpoints, `DEFAULT_ENGINE="geonemo_lulc"`, `SAM3_ENABLED=False`, and `OPENROUTER_*` (pointed at Groq). |
| `app/main.py` | FastAPI lifespan & CORS | Initializes `Storage` (`data/vistaflow.db`), `RemoteStore`, and the background `Runner`; enables CORS for `:3000`. |
| `app/api.py` | REST API & GeoNeMo proxy | Exposes `/api/projects`, `/api/projects/{id}/images`, `/api/projects/{id}/runs`, `/api/runs/{id}/files/{kind}`, `/api/chat`, `/api/geonemo/proxy` (`GET`/`POST`/`PUT`/`DELETE`), and binary streaming `/api/geonemo/file`. |
| `app/storage.py` | SQLite state store | Tracks `projects`, `images`, and `runs` (`status`, `tiles_done`, `tiles_total`, `engine`, `model_pack`, `params`, `result`). Recovers interrupted `queued`/`running` jobs on restart. |
| `app/runner.py` | Serial GPU job queue | Single worker thread pulls queued `run_id`s, drives `RemoteWorker`, persists progress, and shuts down the idle worker after 600 s. |
| `app/gpu.py` | SSH/SFTP worker driver | Connects via `paramiko` (verifying `.known_hosts`), auto-syncs `worker/*.py` once per process, spawns `worker/main.py`, sends JSON-line init + jobs, and parses progress/done/error events. |
| `app/remote_store.py` | SFTP file store | Streams uploaded GeoTIFFs to `REMOTE_DATA_DIR/projects/<project>/inputs/` and streams result artifacts (`mask.tif`, `overlay.png`, `vectors.geojson`, `result.json`) back to HTTP clients. |
| `app/models.py` | Engine & parameter registry | Validates `geonemo_lulc` (`nemotron` / `clay` packs, `geonemo` / `local` backend, `n_clusters` 1–5, `tile_size` 64–4096) and `sam3` (hidden from `/api/models` while `SAM3_ENABLED=False`, though still explicitly runnable). |
| `app/geonemo.py` | GeoNeMo REST client & tool definitions | Enforces `validate_path` (`/v1/*` allowlist), clamps tool `limit` parameters to `<= 64`, parses `text/event-stream` SSE responses (`_parse_sse` for `/v1/catalog/ingest-directory`), and defines the **15 LLM tool schemas** (`TOOLS`). |
| `app/orchestrator.py` | Agentic tool-calling loop | Runs up to `OPENROUTER_MAX_STEPS` (6) turns against `OPENROUTER_BASE_URL/chat/completions` (`https://api.groq.com/openai/v1`, `openai/gpt-oss-120b`), executing `geonemo.execute_tool()` calls and returning `message`, `steps`, `tool_calls`, and token `usage`. |
| `deploy.py` | GPU host bootstrapper | `deploy.py setup` installs `uv` venv + PyTorch (`cu128`) + SAM3 deps on the GPU host; `deploy.py code` uploads `worker/*.py` only. |

---

### B. GPU Worker (`worker/`)

| File | Responsibility | Key Details & Invariants |
|---|---|---|
| `worker/main.py` | Long-running SSH worker loop | Reads one JSON init line (`hf_token`, `geonemo`, `lazy_sam3`), then loops over job lines dispatching `lulc` / `geonemo_lulc` or `sam3`. |
| `worker/lulc.py` | Land-Use / Land-Cover pipeline | Tiles GeoTIFFs (`_grid`), computes per-tile 9-D spectral features (`red`, `green`, `blue`, `nir`, `swir`, `ndvi`, `ndwi`, `ndbi`, `brightness`), optionally requests GeoNeMo embeddings (`backend=="geonemo"`) with **automatic fallback to `"local"`** on `GeoNeMoError`, runs KMeans, maps clusters to 5 classes (`water`, `forest`, `cropland`, `built_up`, `bare_soil`), and writes `mask.tif`, `overlay.png`, `vectors.geojson`, and `result.json`. |
| `worker/kmeans.py` | Pure-NumPy KMeans++ | Avoids `scikit-learn` dependency on GPU worker. Recently fixed: `fit()` now passes `tol` (`1e-4`) to `_lloyd()`, and `_sq_distance()` clamps with `np.maximum(..., 0.0)` to prevent negative floating-point probabilities in `rng.choice()`. |
| `worker/geonemo_client.py` | Worker-side GeoNeMo REST client | Calls `/v1/retrieval/contracts`, `/v1/retrieval/corpora`, embedding jobs, and `/v1/retrieval/corpora/{id}/artifacts` when `backend=="geonemo"`. |
| `worker/pipeline.py` & `worker/sam3_client.py` | SAM 3 segmentation pipeline | Tiles imagery, resizes to target ground resolution, runs `facebook/sam3` (`sam3.pt`) text-prompt segmentation (`building`, `forest`, `roads`, `water`), and stitches full-res masks + overlays. Currently disabled in UI (`SAM3_ENABLED=False`). |
| `worker/vectorize.py`, `worker/raster.py`, `worker/metadata.py` | Geospatial utilities | CRS validation, rasterization, and polygonization to GeoJSON. |

---

### C. Next.js 16 Frontend (`web/`)

| Route | Source File | Purpose & Current State |
|---|---|---|
| `/` | `web/app/page.tsx` | Workspace overview, GeoNeMo & Groq readiness stats, quick links. |
| `/catalog` | `web/app/catalog/page.tsx` | Lists collections, includes **Ingest directory** (`POST /v1/catalog/ingest-directory`), and searches records (`POST /v1/catalog/search`, `limit <= 64`). |
| `/layers` | `web/app/layers/page.tsx` | Inspects `/v1/catalog/collections/{id}/layers` *(returns `503 DISABLED_CAPABILITY` until Retrieval + Collection Layers are enabled)*. |
| `/media` | `web/app/media/page.tsx` | Inspects `/v1/media/records/{col}/{id}/inspect`, renders binary `/preview` via `/api/geonemo/file`, and downloads raw files via `/download`. |
| `/gkb` | `web/app/gkb/page.tsx` | Lists GKB projects and searches GKB findings (`POST /v1/gkb/search`). |
| `/retrieval` | `web/app/retrieval/page.tsx` | Inspects `/v1/retrieval/contracts` and `/v1/retrieval/corpora`, runs vector search *(disabled until Milvus is configured)*. |
| `/embeddings` | `web/app/embeddings/page.tsx` | Added for console parity: views `/v1/embedding-models?include_availability=true`, manages `/v1/embedding-setups`, and sets `/v1/embedding-default`. |
| `/skills` | `web/app/skills/page.tsx` | Added for console parity: shows live `/v1/discovery` capabilities, GeoNeMo's 7 built-in skills, and VistaFlow's 15 Chat tools. |
| `/status` | `web/app/status/page.tsx` | Uses `Promise.allSettled` across `/api/geonemo/status`, `/v1/status`, `/v1/status/gpus`, and `/v1/status/incidents`. |
| `/lulc` | `web/app/lulc/page.tsx` | Project management, GeoTIFF upload, `geonemo_lulc` job execution, live tile progress polling, and result downloads. |
| `/chat` | `web/app/chat/page.tsx` | Chat UI over `POST /api/chat`, displaying LLM answers, step count, latency, and executed `tool_calls`. |
| `/explorer` | `web/app/explorer/page.tsx` | Raw HTTP `GET`/`POST` tester against any GeoNeMo `/v1/*` endpoint via `/api/geonemo/proxy`. |

---

### D. GeoNeMo Core & Host-Native Setup (`geonemo/` & `deploy/host-native/`)

- **Portable host-native scripts (`deploy/host-native/`):** `lib.sh`, `setup.sh`, `setup-db.sh`, `run.sh` install `geonemo-services` (`uv` venv at `~/.local/share/uv/geonemo-venv`), create 5 PostgreSQL 16 + PostGIS 3.4 databases (`geonemo_gkb`, `geonemo_catalog`, `geonemo_telemetry`, `geonemo_agents`, `geonemo_tools`), run migrations, and launch `api`, `worker`, `maintenance`, `health-monitor`, and `mcp`.
- **Workspace local adjustments already applied:**
  - Copied `geonemo/contracts/schemas/gkb/gkb.review-v1.schema.json` into `geonemo/knowledge/gkb/extensions/gkb.review-v1.schema.json` (required by `ExtensionSchemaRegistry`, which rejects symlinks escaping the registry root).
  - Updated `geonemo/.env` with `GEONEMO_MEDIA_GATEWAY_ENABLED=true` and `1073741824` (1 GiB) limits for `GEONEMO_MAX_INGEST_MEDIA_BYTES`, `GEONEMO_MAX_MEDIA_RESPONSE_BYTES`, and `GEONEMO_MAX_MANIFEST_MEDIA_DOWNLOAD_BYTES`.

---

## 4. What Is Bypassed, Disabled, or Incomplete

### A. GeoNeMo Subsystems Bypassed by Design in VistaFlow

| GeoNeMo Feature | Why It Is Bypassed | VistaFlow Replacement / Status |
|---|---|---|
| **NeMo Platform GPU Jobs (`/apis/jobs/v2`) & GPU Admission (`/geonemo/gpus`)** | Requires Kubernetes + NVIDIA NeMo Platform + private container registry. | Replaced by direct SSH worker (`app/gpu.py` -> `worker/main.py`). `/v1/status/gpus` returns `503` by design. |
| **NeMo Agent Runtime (`reference/orchestration/nemo/`)** | Requires NeMo Platform agent runtime. | Replaced by `app/orchestrator.py` + Groq (`openai/gpt-oss-120b`). |
| **Milvus + Shared Retrieval + Collection Layers** | Requires running Milvus (`:19530`) + embedding gateway + `GEONEMO_RETRIEVAL_CONFIG_FILE`. | `/layers` & `/retrieval` return `503 DISABLED_CAPABILITY`; `worker/lulc.py` falls back to `local` spectral KMeans. |
| **Sentinel `cuGeo` L1B Ortho & Maritime Vessel Detection** | Requires CUDA 13 Docker `cuGeo` build (`packs/sentinel/scripts/fetch-cugeo.sh`) and detector containers. | Disabled (`available: false`); VistaFlow operates on already-orthorectified GeoTIFFs. |
| **Observability Sidecars (`Arize Phoenix` `:6006`, `OTLP` `:4317`, `health-monitor`)** | `OTEL_SDK_DISABLED=true` in `geonemo/.env`; `health-monitor` not auto-started. | `/v1/status` shows `services: []` unless `run.sh health-monitor` is started. |
| **OAuth / Scoped Auth & MCP Transport** | `GEONEMO_AUTH_ENABLED=0`, `GEONEMO_TRUSTED_NETWORK=1`; VistaFlow talks REST directly. | No login required locally; `geonemo-services-mcp` is optional for external IDEs. |

### B. Known Gaps & Technical Debt to Address Next

1. **Unwired Local Road Model (`models/upernet-swin-openearthmap-road-segmentation/`):** Model weights (`config.json`, `model.safetensors`) exist in `models/`, but there is no adapter in `worker/` or entry in `app/models.py` yet.
2. **SAM 3 Disabled (`app/config.py`):** Building footprint and road prompt segmentation exist in `worker/pipeline.py` & `worker/sam3_client.py`, but `SAM3_ENABLED = False` hides it from `/api/models` and the UI.
3. **Chat Cannot Trigger or Inspect LULC/SAM3 Runs:** `app/orchestrator.py` only exposes the 15 GeoNeMo REST tools (`app/geonemo.py`). Adding `lulc_list_projects`, `lulc_start_run`, and `lulc_get_run` tools would let Groq orchestrate GPU runs too.
4. **Chat Media Tool Gaps (`app/geonemo.py`):**
   - `media_inspect`'s `asset` parameter has no description, so LLMs occasionally guess `"visual"` or `"B04"` and hit `404` on single-file directory-ingested TIFFs.
   - GeoNeMo's `/v1/media/records/.../pixel` and `/histogram` endpoints are not yet exposed as Chat tools.
5. **Minor Code Hygiene Items:**
   - `web/app/explorer/page.tsx` still has `/v1/telemetry/events` in its `presets` array (which returns `404` in `--role toolkit`; `/v1/status/incidents` is the mounted endpoint).
   - `worker/geonemo_client.py` passes `"limit": 100` in `_artifacts()` (line 257); if Retrieval is enabled later, verify whether GeoNeMo caps that endpoint at `64`.
   - Neither VistaFlow (`:8000`/`:3000`) nor GeoNeMo (`GEONEMO_AUTH_ENABLED=0`) has authentication—keep bound to `127.0.0.1` / trusted VPN until production auth is added.

---

## 5. Engineering Rules & Guardrails

Before modifying code in either part of the repo:
1. **GeoNeMo Rules (`geonemo/AGENTS.md`):**
   - Do **not** add new third-party dependencies inside `geonemo/` without checking `geonemo/ci/dependencies.toml` and getting explicit approval.
   - Keep canonical GKB Markdown authoritative; PostgreSQL projections are rebuildable from Markdown.
   - Never expose destructive DB reset, restore, or deletion commands as remote HTTP tool APIs.
   - Keep `geonemo/knowledge/gkb/extensions/` schemas as real files inside the directory (no out-of-tree symlinks).
2. **VistaFlow Rules (`app/` & `worker/`):**
   - Keep `.env`, `geonemo/.env`, and `.known_hosts` out of git.
   - Remember that editing anything in `worker/` requires running `.venv\Scripts\python.exe deploy.py code` to push changes to the GPU host (`192.168.1.142`).
   - Do not assume `GEONEMO_BACKEND=geonemo` has live embeddings unless Milvus + an embedding gateway are configured; use `GEONEMO_BACKEND=local` for standalone GPU LULC runs.

---

## 6. Day-1 Runbook (Start & Verify Everything)

### A. WSL2 — GeoNeMo Core (`:8101`)
```bash
cd /mnt/c/Users/scs/Desktop/vistaflow/GeoAi
mkdir -p ~/.local/share/geonemo/logs

nohup bash deploy/host-native/run.sh api > ~/.local/share/geonemo/logs/api.log 2>&1 & echo $! > ~/.local/share/geonemo/logs/api.pid
nohup bash deploy/host-native/run.sh worker > ~/.local/share/geonemo/logs/worker.log 2>&1 & echo $! > ~/.local/share/geonemo/logs/worker.pid
nohup bash deploy/host-native/run.sh maintenance > ~/.local/share/geonemo/logs/maintenance.log 2>&1 & echo $! > ~/.local/share/geonemo/logs/maintenance.pid
# Optional: populate /v1/status service rows
nohup bash deploy/host-native/run.sh health-monitor > ~/.local/share/geonemo/logs/health-monitor.log 2>&1 & echo $! > ~/.local/share/geonemo/logs/health-monitor.pid

sleep 5 && curl -sS http://127.0.0.1:8101/v1/health/live
```

### B. Windows PowerShell — VistaFlow Backend (`:8000`) & Frontend (`:3000`)
```powershell
# Terminal 1: Backend
cd C:\Users\scs\Desktop\vistaflow\GeoAi
.venv\Scripts\python.exe -m app.main

# Terminal 2: Frontend
cd C:\Users\scs\Desktop\vistaflow\GeoAi\web
npm run dev
```

### C. Sync Worker & Run Checks
```powershell
cd C:\Users\scs\Desktop\vistaflow\GeoAi
.venv\Scripts\python.exe deploy.py code          # Push worker/*.py to GPU host
.venv\Scripts\python.exe -m pytest tests -q      # Backend & worker unit tests
cd web; npx tsc --noEmit                         # Frontend TypeScript check
```
