# Stage 1 Prototype Architecture — GeoTIFF Segmentation Platform

A clean, minimal **Stage 1 Prototype** that implements the core end-to-end workflow (**Create Project → Add GeoTIFF → Run Remote GPU Inference → View Overlay & Download GeoTIFF**), structured so it can later scale into the full Mapflow.ai-parity platform without throwing away code.

---

## 1. Stage 1 Scope (What We Build Now vs. Later)

| Capability | Stage 1 Prototype (Now) | Future Stages (Roadmap) |
| :--- | :--- | :--- |
| **Projects** | Create & list projects (local JSON/SQLite store) | PostgreSQL + PostGIS + multi-user auth |
| **Imagery Input** | Upload GeoTIFF (`.tif` / `.tiff`) to a project | S3/MinIO + COG + TiTiler + STAC + AOI drawing |
| **Target Classes** | 3 options: **Building**, **Forest / Trees**, **Roads** | + Water Bodies + Multi-class + 3D Heights |
| **Inference Engine** | `segment-anything` / `samgeo` sliding-window on **Remote GPU Server** | Automated benchmark winners + Triton TensorRT |
| **Outputs** | Georeferenced **GeoTIFF (`.tif`)** + **Overlay (`.png`)** | + PostGIS MVT tiles + GeoJSON/GPKG/SHP exports |
| **Execution** | Async FastAPI + `asyncssh` (or remote GPU FastAPI worker) | Celery / Temporal + Redis queue |
| **UI** | Nominal single-page HTML/JS UI at `http://localhost:8000` | Next.js + MapLibre GL + deck.gl + QGIS plugin |

---

## 2. Clean Modular File Structure

```text
samgeo_prototype/
├── config.py          # All constants: ports, paths, SSH/GPU server, tiling, class prompts
├── main.py            # FastAPI entrypoint (mounts static/data, starts Uvicorn on localhost)
├── api.py             # Async FastAPI routes (Projects, TIFF upload, Inference run, Results)
├── storage.py         # Tiny project & job metadata helper (projects.json / SQLite)
├── inference.py       # Standalone GPU inference script (runs on remote GPU server)
├── static/
│   └── index.html     # Nominal UI: Project -> Upload TIFF -> Class + Confidence -> Results
└── data/
    └── projects/
        └── <project_id>/
            ├── inputs/     # Uploaded .tif files
            └── results/    # Output _mask.tif and _overlay.png files
```

---

## 3. End-to-End Stage 1 User Flow

1. **Create / Select Project**
   - User enters a project name (e.g., `"Lahore_Buildings_Test"`) and clicks **Create Project**.
   - Backend creates `data/projects/<project_id>/` and saves project metadata.
2. **Add GeoTIFF to Project**
   - User selects a `.tif` / `.tiff` file and uploads it to the active project.
   - File is saved under `data/projects/<project_id>/inputs/`.
3. **Configure & Run Inference**
   - User selects **Target Class**: `building` | `forest` | `roads`
   - User sets **Confidence Threshold** (e.g., `0.25`, range `0.05–0.95`)
   - User clicks **Run Inference**.
4. **Remote GPU Execution (Async)**
   - Backend ensures remote working directories exist recursively, uploads the project's TIFF + `inference.py` to the remote GPU server (`192.168.1.117`), and runs CUDA tiled inference.
   - `inference.py` auto-downloads model weights if missing (and prints the cached path), runs sliding-window segmentation at native resolution, and writes:
     - **Output GeoTIFF** (`<name>_<class>_mask.tif`) preserving original CRS & geotransform.
     - **Overlay PNG** (`<name>_<class>_overlay.png`) blending the semi-transparent colored mask over the RGB imagery.
5. **View & Download Results**
   - Results are fetched back into `data/projects/<project_id>/results/`.
   - Nominal UI displays the **Overlay PNG** inline and provides download links for both the **Output GeoTIFF** and **Overlay PNG**.

---

## 4. Async FastAPI Contract (`api.py`)

All endpoints are `async def` and grouped cleanly by resource:

- `GET /` — Serve nominal UI (`static/index.html`).
- `POST /api/projects` — Create a new project (`{ "name": "..." }`) → returns `project_id`.
- `GET /api/projects` — List all projects with their uploaded TIFFs and past inference runs.
- `POST /api/projects/{project_id}/tiffs` — Upload a `.tif` / `.tiff` file to the project.
- `POST /api/projects/{project_id}/run` — Trigger inference (`tiff_filename`, `target_class`, `confidence`):
  - Runs async on the remote GPU server.
  - Records run status (`running` → `completed` / `failed`) and output paths.
  - Returns `tif_url`, `overlay_url`, and run metadata.
- `GET /api/projects/{project_id}/runs/{run_id}` — Check run status / fetch outputs.

---

## 5. Component Details

### `config.py`
- Server: `APP_HOST = "0.0.0.0"`, `APP_PORT = 8000`
- Remote GPU Server: `SSH_HOST = "192.168.1.117"`, `SSH_USER`, `SSH_PASS`, `REMOTE_WORK_DIR`, `REMOTE_PYTHON`
- Model & Tiling: `MODEL_DIR`, `TILE_SIZE = 1024`, `TILE_OVERLAP = 128`, `DEFAULT_CONFIDENCE = 0.25`
- Class Registry (`CLASS_CONFIG`):
  - `"building"`: prompt `"building"`, overlay RGB color (e.g. red/orange)
  - `"forest"`: prompt `"forest, trees"`, overlay RGB color (e.g. green)
  - `"roads"`: prompt `"road"`, overlay RGB color (e.g. yellow/cyan)

### `inference.py` (Remote GPU Server)
- Self-contained script with zero dependency on FastAPI/local UI.
- Checks `MODEL_DIR` for weights; auto-downloads if missing and prints the saved path.
- Runs tiled `segment-anything` / `samgeo` inference on CUDA.
- Outputs:
  1. Georeferenced binary mask GeoTIFF (`.tif`).
  2. Blended RGB + mask Overlay (`.png`).

---

## 6. Path from Stage 1 to Full Platform
Because Stage 1 already separates **Project → Imagery → Processing Run → Outputs** behind async REST endpoints:
- **Stage 2:** Swap `storage.py` (JSON) for PostgreSQL + PostGIS and add Celery/Redis for background job queuing.
- **Stage 3:** Plug the **Automated Model Benchmarking & Selection Harness** winners (`models/registry.yaml`) into `inference.py` per class (`building`, `forest`, `roads`, `water`).
- **Stage 4:** Replace `static/index.html` with Next.js + MapLibre GL + TiTiler/Martin MVT streaming.
