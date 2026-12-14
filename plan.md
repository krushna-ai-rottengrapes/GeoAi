# GeoAi + NVIDIA GeoNeMo Full-Stack Integration Plan

> **Environment Note:**
> - **Host PC (local):** Runs the FastAPI app, Swagger UI (`/docs`), static frontend, SQLite job database, and optional OpenRouter LLM client. **No local GPU.**
> - **GPU Server (remote):** Runs all GPU workloads (existing **SAM 3**, **NVIDIA GeoNeMo**, and **your custom model**). Connection details are already configured in `app/config.py` and `.env` (`SSH_HOST`, `SSH_USER`, `SSH_PASSWORD`, `REMOTE_OS`, `REMOTE_DATA_DIR`).
> - **Next Step:** Provisioning/connecting to the remote GPU server using those stored credentials comes *next*—nothing in this plan assumes local GPU execution.

---

## 1. Target Architecture

```text
[Browser UI / Swagger (/docs)]
        │
        ▼
[Host PC: FastAPI (app/api.py) + Runner (app/runner.py)]
   ├── Mode A (Fixed Buttons — No LLM): Direct job dispatch
   └── Mode B (Optional Agent — OpenRouter): LLM plans tool calls from TIFF metadata
        │
        │  SSH / SFTP (app/gpu.py — no public GPU ports needed)
        ▼
[Remote GPU Server]
   ├── Engine 1: Existing SAM 3 Worker (worker/sam3_client.py)
   ├── Engine 2: NVIDIA GeoNeMo (geonemo-server + geonemo-client + packs)
   └── Engine 3: Your Custom Model (standardized worker adapter)
        │
        ▼
[Shared Outputs on GPU Server -> Streamed to Host]
   mask.tif | overlay.png | result.json | (optional) vectors.geojson
```

### Design Principles
1. **Zero LLM required for fixed buttons:** Mode A calls `sam3`, `geonemo-client`, or `custom` directly from FastAPI, giving instant deterministic execution and full Swagger UI (`/docs`) support.
2. **One unified job & output contract:** Every engine (SAM 3, GeoNeMo, custom model) reads from `REMOTE_DATA_DIR/inputs/<image>.tif` and writes to `REMOTE_DATA_DIR/runs/<run>/` (`mask.tif`, `overlay.png`, `result.json`), so the UI, database, and file streaming work identically across all models.
3. **Isolated GPU environments:** Keep GeoNeMo in its own Python environment (or WSL2/Docker if required) so it never breaks your working SAM 3 `cu128` environment.

---

## 2. Pre-Flight Check (Crucial for Your GPU Server)

In `app/config.py`, `REMOTE_OS` is currently `"windows"`. Before installing GeoNeMo on the GPU server:
- Verify CUDA driver version (`nvidia-smi`) and available disk space on `E:`.
- Check whether the GeoNeMo packs you want (`cuGeo`, `cuRF`, `nvTIFF`, `geonemo-pack-clay`, `geonemo-pack-sentinel`, `geonemo-pack-maritime`) have native Windows wheels or require **WSL2 / Linux Docker** on that Windows GPU host.
- **If Linux/WSL2 is needed for GeoNeMo:** `geonemo-server` can run inside WSL2/Docker on the same GPU machine while SAM 3 stays in its existing Windows `.venv`, and `app/gpu.py` can still invoke both over SSH.

---

## 3. Implementation Phases

### Phase 1 — Remote GPU Server Setup & Smoke Test *(Next Step)*
**Goal:** Get `geonemo-server` + `geonemo-client` running on the GPU server and prove a single GeoTIFF runs without an LLM.

1. Connect to the GPU server over SSH using existing `app/config.py` + `.env` credentials.
2. Inspect GPU, CUDA, Python, and WSL2/Docker availability.
3. Clone `NVIDIA/GeoNeMo` into a separate folder (e.g., alongside `vistaflow_worker`, not inside it) and install:
   - `geonemo-server`
   - `geonemo-client`
   - Selected packs (start with 1–2, e.g. `geonemo-pack-clay` or `geonemo-pack-sentinel`).
   - *(Skip `geonemo-mcp` for now since Mode A uses no LLM.)*


**Deliverable:** Verified command/script on the GPU server that runs GeoNeMo on a GeoTIFF and returns a valid result.

---

### Phase 2 — Backend API, Job Runner & Swagger UI (`Host PC`)
**Goal:** Expose GeoNeMo, SAM 3, and future custom models through FastAPI + Swagger UI (`/docs`).

1. **Extend `app/config.py`:**
   - Add GeoNeMo settings (e.g., `GEONEMO_DIR`, `GEONEMO_PYTHON`, `GEONEMO_PORT`, enabled packs, and optional `OPENROUTER_API_KEY` / `OPENROUTER_MODEL` in `.env` for Phase 5).
2. **Extend `app/gpu.py`:**
   - Add a `run_geonemo(...)` bridge that either:
     - Runs a lightweight CLI/Python wrapper on the GPU server via SSH (matching `run_tool`), **or**
     - Opens an SSH port-forward tunnel from Host PC → `geonemo-server` on the GPU server.
3. **Update `app/runner.py` & `app/api.py`:**
   - Add `engine` (`"sam3" | "geonemo" | "custom"`) and `model_pack` / `params` to the job request schema and SQLite job table.
   - Add clean REST endpoints with Pydantic models so **Swagger UI (`/docs`)** documents every fixed button:
     - `GET /models` — lists available engines, GeoNeMo packs, SAM 3 classes, and custom models.
     - `POST /jobs` — unified job creation (supports `sam3`, `geonemo`, `custom`).
     - `GET /jobs/{job_id}` & `GET /jobs/{job_id}/overlay` / `GET /jobs/{job_id}/mask` — unchanged streaming UX.
4. **Normalize GeoNeMo outputs:**
   - Convert GeoNeMo outputs into the same `mask.tif`, `overlay.png`, and `result.json` structure used by SAM 3.

**Deliverable:** Working Swagger UI at `http://127.0.0.1:8000/docs` where you can trigger both SAM 3 and GeoNeMo jobs on uploaded GeoTIFFs.

---

### Phase 3 — Integrating Your Custom Model
**Goal:** Plug your own trained/fine-tuned model into the exact same pipeline.

1. **Define a standard model adapter interface on the GPU server:**
   - Input: `image_path`, `output_dir`, `params` (confidence, target resolution, bands).
   - Reuse existing `worker/metadata.py` (CRS, ground resolution, band validation) and `worker/pipeline.py` (tiling, overlap, stitching, `mask.tif` + `overlay.png` + `result.json` generation).
2. **Register your model in `GET /models`:**
   - Add your model's weights path, required input bands (RGB vs. multispectral), tile size, and default parameters to config.
3. **Optional Post-Processing Upgrade:**
   - Add raster-to-vector polygonization (`GeoJSON`) so masks from SAM 3, GeoNeMo, and your custom model can all be exported to QGIS/ArcGIS.

**Deliverable:** Fixed UI button + Swagger endpoint for your custom model alongside SAM 3 and GeoNeMo.

---

### Phase 4 — Frontend UI (`app/static`)
**Goal:** Clean, intuitive controls for fixed-button workflows without overwhelming the user.

1. **Engine / Model Selector:** Radio/tab selector for `SAM 3`, `GeoNeMo`, and `Custom Model` (populated from `GET /models`).
2. **Fixed Preset Buttons:** Keep one-click class/task buttons (e.g., Buildings, Forest, Roads, Water, Sentinel/Clay Analysis, Custom Model).
3. **Band & Metadata Preview:** Show CRS, resolution (`m/px`), and band count right after upload so users know if a GeoTIFF is RGB-only or multispectral.
4. **Side-by-Side Comparison:** Allow viewing/toggling overlays from different runs (e.g., SAM 3 vs. Your Model vs. GeoNeMo) on the same uploaded GeoTIFF.

**Deliverable:** Updated web UI supporting all three engines with zero LLM dependency.



## 4. Immediate Next Action

When you are ready for the next step, we will:
1. Run a read-only check on the remote GPU server (via `app/config.py` SSH creds) to inspect GPU/CUDA/OS/WSL2.
2. Install  `geonemo-server` + `geonemo-client` (Phase 1) without touching your working SAM 3 setup.
