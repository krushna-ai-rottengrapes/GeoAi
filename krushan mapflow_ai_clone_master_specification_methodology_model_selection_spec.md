# Master Product & Technical Specification: GeoAI Earth Observation Platform (Mapflow.ai Parity)

> **Instructions for AI Engineering Agents (e.g., Claude / Coding Agents):**  
> This document is the single source of truth for reverse-engineering and building a production-grade GeoAI platform with full functional parity to **Mapflow.ai**, optimized for **30 cm and sub-30 cm (5–30 cm) imagery**.  
> Your mandate is to:  
> 1. Replicate the exact user experience, workflows, and API architecture of Mapflow.ai.  
> 2. Implement the **Automated Model Benchmarking & Selection Harness** defined in Section 4 to empirically test multiple candidate AI models across all four target domains (**Buildings, Water Bodies, Roads, Forest & Trees**).  
> 3. Automatically select and promote the highest-accuracy model for each domain based on the defined quantitative acceptance gates.

---

## 1. What is Mapflow.ai & What Do They Provide?

**Mapflow.ai** (developed by Geoalert) is a cloud-based **GeoAI (Geospatial Artificial Intelligence) SaaS platform** that automates the extraction of GIS vector features (polygons, polylines, and 3D attributes) from high-resolution satellite, aerial, and drone imagery. Instead of requiring GIS analysts to manually digitize buildings, roads, water bodies, and trees, Mapflow.ai runs deep learning pipelines on cloud GPUs and returns ready-to-use GIS layers.

### 1.1 Core Product Surfaces Provided by Mapflow.ai
1. **Interactive Web Workspace:**
   * Browser-based map canvas where users draw or upload an Area of Interest (AOI) as GeoJSON, KML, or Shapefile.
   * Imagery selector supporting commercial satellite basemaps, custom TMS/WMTS/XYZ endpoints, and direct **GeoTIFF** uploads.
   * Model configuration panel allowing users to select a feature-extraction model and toggle post-processing options (e.g., building regularization, height estimation, classification, OSM merging).
   * Asynchronous job queue with real-time progress tracking, 2D/3D vector preview directly on the map, and one-click export (`GeoJSON`, `GeoPackage`, `Shapefile`, `KML`).
2. **REST API:**
   * Programmatic asynchronous workflow (`Create Project` $\rightarrow$ `Estimate Cost` $\rightarrow$ `Start Processing` $\rightarrow$ `Poll Status` $\rightarrow$ `Download Vector Results`) for enterprise and automated pipelines.
3. **QGIS Plugin:**
   * Desktop PyQGIS plugin connected to the same REST API, allowing GIS professionals to run cloud AI extraction directly on their current QGIS map canvas and load styled vector layers automatically.
4. **AI Agent (Chat-on-Map):**
   * Conversational assistant integrated into the map interface that interprets natural-language requests (e.g., *"Map all buildings and estimate their heights in this 5 km² area"*), selects the appropriate model and imagery, quotes credit costs, and executes jobs upon confirmation.
5. **Imagery Catalog & Credit-Based Metering:**
   * Users pay per square kilometer ($\text{km}^2$) processed, scaled by the selected model, add-on options (e.g., 3D heights), and imagery zoom level.

### 1.2 Core AI Extraction Models Provided by Mapflow.ai
* **Buildings:** Roof/footprint extraction, orthogonal regularization, simplification, building type classification (residential, commercial, industrial, etc.), 3D height estimation, and optional OpenStreetMap (OSM) attribute merging.
* **Roads:** Road network extraction (centerlines and/or road surfaces) across paved and unpaved classes.
* **Forest & Trees:** Forest canopy extent, canopy height classes (low/medium/high), and individual tree crown detection.
* **Water Bodies:** Extraction of rivers, lakes, ponds, canals, and reservoirs.
* **Multi-Class / Bundled Pipelines:** Simultaneous extraction of multiple feature types over the same AOI at a reduced credit cost.

---

## 2. Project Objectives & Success Criteria

### 2.1 Primary Objective
Build a complete, scalable, self-hosted/cloud-native GeoAI web platform that matches Mapflow.ai's user experience and API capabilities, while achieving **state-of-the-art extraction accuracy on 30 cm satellite imagery and sub-30 cm (5–30 cm) aerial/drone imagery** across four core geospatial domains:
1. **Building Footprint Detection** (2D polygons + optional 3D height & classification)
2. **Water Bodies Detection** (lakes, rivers, ponds, canals — resistant to urban shadows)
3. **Road Detection** (routable topological centerlines + optional curb-to-curb road polygons)
4. **Forest & Individual Tree Detection** (forest extent + individual tree crowns + canopy height)

### 2.2 Quantitative Accuracy Objectives (Production Acceptance Gates)
A candidate model **cannot** be promoted to production unless it meets or exceeds the following benchmarks on our standardized $\le 30\text{ cm}$ validation suite:

| Detection Domain | Primary Accuracy Metrics | Minimum Acceptable (MVP) | Production Target ($\le 30\text{ cm}$) |
| :--- | :--- | :--- | :--- |
| **Building Footprints** | Mask IoU / Instance F1 | $\ge 0.78$ IoU / $\ge 0.86$ F1 | $\ge 0.84$ IoU / $\ge 0.91$ F1 |
| **Building Height (Add-on)** | Mean Absolute Error (MAE) | $\le 3.5\text{ m}$ | $\le 2.0\text{ m}$ |
| **Water Bodies** | IoU / Urban Shadow FPR | $\ge 0.85$ IoU (RGB) / $\le 4\%$ FPR | $\ge 0.90$ IoU (RGB), $\ge 0.95$ (RGBN) / $\le 2\%$ FPR |
| **Roads** | APLS / TOPO Connectivity F1 | $\ge 0.68$ APLS | $\ge 0.76$ APLS / $\ge 0.85$ TOPO F1 |
| **Forest & Trees** | Canopy IoU / Crown F1 / Height RMSE | $\ge 0.80$ IoU / $\ge 0.75$ F1 / $\le 3.5\text{ m}$ | $\ge 0.86$ IoU / $\ge 0.83$ F1 / $\le 2.5\text{ m}$ |

---

## 3. System Reverse-Engineering & Functional Architecture

### 3.1 Web Application Reverse-Engineering Checklist (UI/UX Parity)
When building the frontend, replicate the following exact Mapflow.ai layout and interactive flows:
* **Layout:** Full-bleed interactive map canvas (`MapLibre GL JS` + `deck.gl`) with a collapsible left sidebar for **Projects & Processings**, a top-right toolbar for **AOI Drawing & Upload**, and a bottom-right **Layer Switcher & 2D/3D Toggle**.
* **Flow 1 — Project & AOI Creation:** User creates a project $\rightarrow$ draws a polygon/rectangle (`Terra Draw`) or uploads GeoJSON/KML/Shapefile $\rightarrow$ client computes exact area in $\text{km}^2$ (`Turf.js`) and enforces resolution/area limits.
* **Flow 2 — Imagery Selection:** User selects either a built-in basemap/TMS URL, a commercial STAC catalog scene, or uploads a local GeoTIFF (multipart presigned S3 upload $\rightarrow$ converted to Cloud Optimized GeoTIFF [COG] and streamed via `TiTiler`).
* **Flow 3 — Model & Post-Processing Configuration:** User selects one of the 4 models (or Multi-Class bundle) and toggles model-specific options (e.g., *Regularize Buildings*, *Estimate Heights*, *Extract Road Graph*, *Individual Tree Crowns*). Real-time credit cost estimate updates dynamically.
* **Flow 4 — Execution & Live Vector Preview:** Job is submitted asynchronously. Progress bar tracks stages (`PENDING` $\rightarrow$ `TILING` $\rightarrow$ `INFERENCE` $\rightarrow$ `VECTORIZING` $\rightarrow$ `COMPLETED`). Upon completion, results stream immediately as **Mapbox Vector Tiles (MVT)** via `Martin` directly from `PostGIS`, supporting smooth rendering of 500,000+ polygons and 3D `fill-extrusion` for heights.
* **Flow 5 — Export:** One-click download in `GeoJSON`, `GeoPackage (.gpkg)`, `Shapefile (.zip)`, or `FlatGeobuf (.fgb)`.

### 3.2 Technical Stack Architecture

```text
┌────────────────────────────────────────────────────────────────────────────┐
│                           CLIENT LAYER                                     │
│  [Next.js + MapLibre GL + deck.gl]   [QGIS PyQGIS Plugin]   [REST Clients] │
│  [AI Agent Chat Panel (LLM Tools)]                                         │
└───────────────────┬───────────────────────────┬────────────────────────────┘
                    │ HTTPS / REST / SSE        │ MVT / XYZ Tiles
┌───────────────────▼───────────────────────────▼────────────────────────────┐
│                      API & TILE SERVING LAYER                              │
│  [FastAPI Control Plane]     [Martin / pg_tileserv]     [TiTiler (COG)]    │
│  (Auth, Credits, Jobs,       (Fast Vector Tiles         (Dynamic Raster    │
│   STAC Search, LLM Agent)     directly from PostGIS)     Tiles from S3)    │
└───────────┬───────────────────────────┬────────────────────────────────────┘
            │ Enqueue Job DAG           │ Read/Write Spatial State
┌───────────▼──────────────┐  ┌─────────▼────────────────────────────────────┐
│  ORCHESTRATION & QUEUE   │  │             DATA & STORAGE LAYER             │
│  [Celery / Temporal]     │  │  [PostgreSQL + PostGIS]  (Users, Jobs,       │
│  [Redis Broker]          │  │                           Vector Results)    │
└───────────┬──────────────┘  │  [pgSTAC]                (Imagery Catalog)   │
            │                 │  [S3 / MinIO]            (COGs, Exports)     │
            ▼                 └──────────────────────────────────────────────┘
┌────────────────────────────────────────────────────────────────────────────┐
│                     DISTRIBUTED PROCESSING WORKERS                         │
│  1. Imagery Ingest Worker (CPU): Fetch XYZ/STAC or convert upload → COG    │
│  2. Tiler & Preprocessor (CPU):  Reproject, Uint8 stretch, 1024px + 25% ov │
│  3. GPU Inference Pool (Triton): Winning TensorRT FP16 Models (per class)  │
│  4. Stitch & Vectorizer (CPU):   Hann-window blend, polygonize, regularize,│
│                                  cross-tile NMS/dissolve, bulk PostGIS COPY│
└────────────────────────────────────────────────────────────────────────────┘
```

### 3.3 Core REST API Contract
* `POST /api/v1/projects` — Create workspace project.
* `POST /api/v1/imagery/upload-url` — Issue presigned S3 upload URL; trigger COG conversion.
* `POST /api/v1/processings/estimate` — Return exact $\text{km}^2$ area and credit cost.
* `POST /api/v1/processings` — Atomically deduct credits, enqueue processing DAG, return `processing_id`.
* `GET /api/v1/processings/{id}` — Poll status and percentage progress.
* `GET /api/v1/processings/{id}/tiles/{z}/{x}/{y}.mvt` — Stream MVT vector tiles from PostGIS.
* `GET /api/v1/processings/{id}/result?format=geojson|gpkg|shp` — Download exported GIS file.

---

## 4. Detailed Methodology: Automated Model Benchmarking & Selection Pipeline

To guarantee that our platform deploys the **highest-accuracy model for each specific detection type** on 30 cm and sub-30 cm imagery, the engineering agent must build and execute an **Automated Model Evaluation & Selection Harness** before locking in production models.

### 4.1 Step 1: Standardized Validation Dataset Curation ($\le 30\text{ cm}$ GSD)
Create a versioned benchmark suite (`benchmarks/v1/`) stratified across both **30 cm satellite** and **5–15 cm aerial/drone** imagery, covering diverse geographies (structured urban, dense informal settlements, rural/agricultural, coastal, and forested terrain):

| Domain | Benchmark Datasets to Ingest & Standardize | Specific Edge Cases Included |
| :--- | :--- | :--- |
| **Buildings** | SpaceNet 2/4, WHU Building Dataset, Inria Aerial, CrowdAI | Dense touching roofs, off-nadir tall buildings, curved industrial roofs, dark tin shacks |
| **Water Bodies** | LoveDA, DeepGlobe Land Cover, SpaceNet 8, GID-15 (RGB + RGBN) | Tall building shadows in urban canyons, muddy/turbid rivers, sunglint, narrow canals |
| **Roads** | SpaceNet 3/5, DeepGlobe Roads, Massachusetts Roads | Tree-occluded streets, highway overpasses, unpaved rural dirt tracks, dark asphalt shadows |
| **Forest & Trees** | NEON Tree Evaluation (Detectree2/DeepForest), Meta/WRI CHM tiles | Closed-canopy overlapping forests, isolated urban street trees, low shrubs vs. tall trees |

### 4.2 Step 2: Candidate Model Matrix (Models to Test per Domain)
The evaluation harness must wrap and benchmark **3 to 4 competing architectures per detection type** under identical tiling (`1024×1024`, 25% overlap) and hardware conditions:

#### A. Building Footprint Detection Candidates
1. **Candidate B1:** `Mask2Former (Swin-Large)` — Instance segmentation with multi-scale masked attention (excels at separating touching roofs).
2. **Candidate B2:** `Mask2Former (ConvNeXt-Large)` — Pure convolutional hierarchical backbone (strong local edge sharpness).
3. **Candidate B3:** `HiSup` or `Frame Field Learning (FFL)` — Direct polygon/corner-vertex + tangent field prediction (produces crisp 90° CAD-grade footprints).
4. **Candidate B4:** `SegFormer-B5` + Watershed/Boundary Head — Lightweight semantic baseline for speed-vs-accuracy comparison.
* *(Add-on Height Candidate)*: `DINOv2-Large + DPT` monocular height regression head.

#### B. Water Bodies Detection Candidates
1. **Candidate W1:** `Mask2Former (Swin-Large)` on `1024×1024` RGB tiles (large receptive field rejects urban shadows).
2. **Candidate W2:** `SegFormer-B5 (5-Channel RGB + NIR + NDWI)` where $\text{NDWI} = \frac{G - \text{NIR}}{G + \text{NIR}}$ (for 4-band imagery).
3. **Candidate W3:** `SAMWater` (`SAM 2` + LoRA fine-tuning for high-precision shoreline boundaries).
4. **Candidate W4:** `DeepLabV3+ (ConvNeXt-B)` — Classical strong baseline.

#### C. Road Detection & Network Extraction Candidates
1. **Candidate R1:** `SAM-Road / RoadTopo-SAM` — Direct graph/topology extraction (ViT encoder + keypoint/edge transformer decoder trained with `clDice` loss).
2. **Candidate R2:** `CoANet` (Connectivity Attention Network) + Medial-Axis Skeletonization.
3. **Candidate R3:** `SegFormer-B4` trained with joint `Focal + Dice + clDice` topological loss.
4. **Candidate R4:** `D-LinkNet (ResNet101)` — Classic satellite road extraction baseline.

#### D. Forest & Individual Tree Detection Candidates
1. **Candidate F1 (Forest Extent):** `SegFormer-B4` vs. `Mask2Former (Swin-B)` for multi-class canopy density (`shrub`, `sparse`, `dense`).
2. **Candidate F2 (Individual Tree Crowns):** `Detectree2` (Mask R-CNN / Mask2Former tuned for overlapping aerial crowns) vs. `DeepForest` (RetinaNet) vs. `YOLO11-seg + SAM 2` prompt pipeline (optimal for 5–15 cm drone imagery).
3. **Candidate F3 (Canopy Height):** `DINOv2-Large + DPT` (Meta/WRI HighResCanopyHeight architecture).

### 4.3 Step 3: Automated Evaluation Harness & Composite Selection Score
For each domain $d \in \{\text{Buildings}, \text{Water}, \text{Roads}, \text{Forest/Trees}\}$, the agent must run an automated evaluation script (`scripts/run_benchmark.py`) that outputs a structured JSON/CSV leaderboard containing:
* Primary Accuracy Metric ($A_m$, normalized to $[0, 1]$: e.g., Instance F1 for buildings, IoU for water, APLS for roads, Crown F1 for trees).
* Edge-Case Robustness Score ($E_m$, normalized to $[0, 1]$: performance specifically on shadowed/dense/occluded subsets).
* Inference Throughput ($T_m$, normalized tiles/sec on target GPU in TensorRT FP16).
* Peak VRAM Footprint ($V_m$, must fit within 24 GB L4 GPU limit).

**Automated Model Selection Formula:**
Each candidate model $m$ receives a composite score $S_m$:
$$S_m = 0.55 \cdot A_m + 0.25 \cdot E_m + 0.15 \cdot T_m + 0.05 \cdot (1 - \text{VRAM\_Ratio}_m)$$

**Promotion Rule:**
1. Filter out any candidate that fails the **Production Target** accuracy gate (Section 2.2) or exceeds 24 GB VRAM.
2. Select the candidate $m^* = \arg\max_m S_m$ as the **Default Production Model** for domain $d$.
3. Export $m^*$ to ONNX/TensorRT FP16, register its weights and metadata in the Model Registry (`models/registry.yaml`), and bind it to the corresponding FastAPI/Triton endpoint.

---

## 5. End-to-End Geospatial Processing Methodology ($\le 30\text{ cm}$)

Regardless of which candidate model wins the benchmark, all models execute inside a unified, seam-free geospatial pipeline:

1. **GSD Routing & Normalization:**
   * Convert uploaded GeoTIFFs to Cloud Optimized GeoTIFFs (COG) in WGS84 / UTM.
   * For **Buildings, Roads, and Water**: resample ultra-fine drone imagery ($< 10\text{ cm/px}$) to **15–20 cm/px** to prevent receptive-field starvation.
   * For **Individual Tree Crowns**: retain native **5–15 cm/px** resolution.
   * Apply 2nd–98th percentile radiometric stretch for 16-bit $\rightarrow$ Uint8 RGB models.
2. **Overlapping Sliding-Window Tiling:**
   * Slice the AOI into `1024×1024` pixel chips with **25% overlap (`256 px` overlap, `768 px` stride)**.
3. **Seam-Free Cross-Tile Stitching:**
   * *Semantic & Height Models:* Multiply each tile's probability/height output by a **2D Hann (raised-cosine) weight window** before accumulating into a memory-mapped mosaic. This eliminates 100% of tile-border seams.
   * *Instance & Graph Models:* Discard detections touching the outer `64 px` dead-zone of each tile and run **R-tree Soft-NMS / IoU merging** ($\text{IoU} \ge 0.45$) across overlap bands.
4. **Domain-Specific Vector Post-Processing:**
   * **Buildings:** Filter polygons $< 15\text{ m}^2$; apply user-selected **Orthogonal Regularization** (0°/90°/45° dominant-angle snapping) or **Topology-Preserving Simplification**.
   * **Water Bodies:** Morphological closing to bridge small boats/docks; fill interior holes $< 50\text{ m}^2$; apply **Chaikin's corner-cutting** (2–3 iterations) for smooth shorelines.
   * **Roads:** Prune dangling spurs $< 12\text{ m}$; reconnect aligned endpoints across $< 20\text{ m}$ tree/shadow occlusions (heading delta $< 25^\circ$); snap T-junctions within `2.5 m`.
   * **Forest & Trees:** Compute 90th-percentile zonal statistics from the Canopy Height raster inside every individual tree crown polygon to attach `height_m`.
5. **Fast PostGIS Ingestion:**
   * Bulk-insert finalized WKB geometries into `extracted_features` via PostgreSQL `COPY`, build a `GiST` index, and immediately serve live MVT tiles via `Martin`.

---

## 6. Agent-Ready Execution Roadmap (Task Breakdown)

An AI coding agent (such as Claude) should execute this project sequentially across the following 5 phases:

* **Phase 1 — Infrastructure & Core Backend Scaffolding:**
  * [ ] Initialize monorepo (`frontend/`, `backend/`, `ml_benchmark/`, `workers/`, `docker-compose.yml`).
  * [ ] Stand up PostgreSQL + PostGIS, Redis, MinIO (S3), TiTiler, and Martin.
  * [ ] Implement FastAPI auth, project CRUD, credit ledger, and PostGIS schema (`projects`, `processings`, `extracted_features`).
* **Phase 2 — Automated Model Benchmarking & Selection Harness:**
  * [ ] Build `ml_benchmark/` unified data loader (`1024×1024` tiling + Hann blending + cross-tile NMS).
  * [ ] Implement standardized metric evaluators (Instance F1/IoU, Urban Shadow FPR, Road APLS/TOPO, Tree Crown F1, Height MAE).
  * [ ] Run candidate benchmarks for **Buildings (B1–B4)**, **Water (W1–W4)**, **Roads (R1–R4)**, and **Forest/Trees (F1–F3)**.
  * [ ] Generate `benchmark_report.md` and auto-populate `models/registry.yaml` with the winning TensorRT/ONNX model for each class.
* **Phase 3 — Distributed Inference & Vectorization Workers:**
  * [ ] Build Celery workers for COG ingestion, sliding-window GPU inference (loading winners from `registry.yaml`), domain-specific vector post-processing, and bulk PostGIS `COPY`.
  * [ ] Implement GIS export generator (`GeoJSON`, `GeoPackage`, `Shapefile`).
* **Phase 4 — Mapflow.ai-Parity Web Application:**
  * [ ] Build Next.js + MapLibre GL JS + deck.gl workspace with `Terra Draw` AOI tools, GeoTIFF upload, real-time credit estimator, job status tracker, 2D/3D MVT layer viewer, and one-click exports.
* **Phase 5 — QGIS Plugin & AI Agent:**
  * [ ] Build lightweight PyQGIS plugin wired to `/api/v1/processings`.
  * [ ] Add streaming Chat-on-Map AI Agent with deterministic tool calls (`geocode`, `estimate_cost`, `run_processing`, `summarize_results`).