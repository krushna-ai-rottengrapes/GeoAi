# How inference works

We segment a GeoTIFF with **SAM 3** using a short text prompt per class. The result is a
mask with the same size, CRS and geotransform as the input.

## 1. Where each step runs

| Step | Machine | Code |
|---|---|---|
| Receive the upload and stream it to the server | Host PC | `app/api.py`, `app/remote_store.py` |
| Check the GeoTIFF and read its metadata | GPU server | `worker/cli.py`, `worker/metadata.py` |
| Queue the run | Host PC | `app/runner.py` |
| Send the job to the GPU server | Host PC | `app/gpu.py` |
| Tile, predict, stitch, write outputs | GPU server | `worker/pipeline.py` |
| Run SAM 3 | GPU server | `worker/sam3_client.py` |
| Stream results to the browser | Host PC | `app/api.py` |

```text
Browser -> Host                             GPU server (E: drive)
upload  ----- streamed (SFTP) ------------> inputs/<image>.tif, then checked
run     ----- job (JSON line) ------------> read TIFF -> tile -> SAM 3 -> stitch
        <---- progress (JSON) -------------
                                            runs/<run>/ mask, overlay, result
view    <---- streamed (SFTP) -------------
```

Images and results are stored only on the GPU server. The host keeps a small database.

One job runs at a time. The worker process stays alive between jobs, so the model loads
once, and it stops after 10 idle minutes. It talks to the host over the SSH session, so it
opens no network port.

## 2. The model

| Item | Value |
|---|---|
| Model | `facebook/sam3` (image model), pinned to one revision |
| Weights | `sam3.pt`, about 3.45 GB, stored on the GPU server |
| Input | 1008 × 1008 RGB |
| Precision | `bfloat16` autocast on CUDA |
| Training on our data | None. The pretrained model is used as it is |

## 3. Classes and prompts

All of this is set in `worker/config.py`.

| Class | Text prompts | Default confidence | Target resolution |
|---|---|---|---|
| building | `building` | 0.5 | 0.2 m/px |
| forest | `forest`, `tree` | 0.5 | 0.3 m/px |
| roads | `road` | 0.5 | 0.3 m/px |
| water | `water`, `river`, `lake` | 0.5 | 0.5 m/px |

These are starting values that have not been tuned against ground truth. The confidence
chosen in the UI replaces the default and applies to every prompt of the class.

## 4. Preparing the image

1. **Check it.** It must be a GeoTIFF with a CRS and at least 3 bands.
2. **Pick bands.** Bands 1, 2 and 3 are read as red, green and blue. Others are ignored.
3. **Find the ground resolution** (metres per pixel) from the geotransform. Feet are
   converted. Latitude/longitude images are converted approximately, using the latitude
   at the image centre.
4. **Convert to 8-bit** if needed. Each band is stretched between its 2nd and 98th
   percentiles. The limits are computed once from a downsampled copy of the whole image,
   so neighbouring tiles keep the same brightness. 8-bit images are not changed.

## 5. Resampling and tiling

SAM 3 always sees 1008 × 1008 pixels, so the resolution decides how much ground one tile
covers. Each class has a target resolution:

```text
scale  = target resolution / image resolution      (at least 0.5)
window = 1008 × scale                              source pixels read per tile
```

- **Finer imagery than the target** (scale above 1) is downsampled by averaging.
- **Coarser imagery** (scale below 1) is enlarged bilinearly, at most 2×. Enlarging adds
  no detail.

Neighbouring tiles overlap by 128 model pixels. Only the **centre** of each prediction is
kept (64 pixels are dropped on every side), so each output pixel comes from exactly one
tile. Tiles reaching past the image edge are padded with black. Tiles containing only
nodata are skipped. Jobs needing more than 20,000 tiles are rejected.

Example for a 3832 × 3808 image at about 0.366 m/px:

| Class | Source window | Approximate tiles |
|---|---|---|
| building | 551 px | 64 |
| forest, roads | 826 px | 36 |
| water | 1377 px | 16 |

## 6. Running SAM 3 on a tile

```python
processor.set_confidence_threshold(confidence)
state = processor.set_image(tile)          # image encoded once
for prompt in class_prompts:
    output = processor.set_text_prompt(prompt=prompt, state=state)
    mask |= output["masks"][:, 0].any(dim=0)
```

For each prompt, SAM 3 proposes objects. An object is kept when its score (object score ×
the model's score that the concept is present) is above the confidence threshold. Its
pixels are included where the mask probability is above 0.5.

All kept objects, from all prompts, are merged into **one yes/no mask**. Individual
objects and their scores are not saved.

## 7. Building the outputs

The tile mask is mapped back to source pixels (nearest neighbour) and written into place.

| File | Content |
|---|---|
| `mask.tif` | `uint8` GeoTIFF, tiled and compressed: `0` background, `1` class, `255` nodata |
| `overlay.png` | Preview with the class colour at 45% opacity, longest side up to 4096 px |
| `result.json` | Prompts, confidence, resolutions, tile count, detected pixels and area, time |

Detected area is `positive pixels × pixel width × pixel height`, in square metres.

## 8. What affects quality

| Symptom | Try |
|---|---|
| Objects missed | Lower the confidence, for example to 0.3 |
| Too many false detections | Raise the confidence |
| Small objects missed | Use a finer (smaller) target resolution |
| Large areas broken into pieces | Use a coarser (larger) target resolution |
| Wrong things detected | Change the prompt wording |
| Strange colours in the overlay | Check that bands 1–3 really are red, green and blue |

Restart the host app after changing `worker/config.py`.

## 9. Limitations

- Accuracy has not been measured against labelled data.
- Text prompts are likely to work less well for roads (thin networks) and forest
  (shapeless areas) than for distinct objects.
- Each tile is judged on its own, so objects larger than a tile's kept centre can show
  breaks along tile borders.
- Imagery much coarser than the target resolution gives weak results.
- The output is a raster mask only; there are no vector polygons.

---

# Integrating NVIDIA GeoNeMo + Your Existing SAM 3 Model

This section explains how **NVIDIA GeoNeMo** works when you upload a GeoTIFF, whether it requires an **LLM as an instructor**, whether you can use **OpenRouter**, the **end-to-end flow** from TIFF upload to final result, and the key architectural questions to consider next.

## 10. Does GeoNeMo Need an LLM as an Instructor?

**Short answer: Only for the agentic/natural-language layer — not for raw GPU image processing or model inference.**

NVIDIA GeoNeMo is a modular geospatial toolkit (`NVIDIA/GeoNeMo`) rather than a single monolithic model. It has two distinct layers:

| Layer | What it includes | Needs an LLM? | Purpose |
|---|---|---|---|
| **1. Agent & Orchestration Layer** | Geospatial Skills, **MCP (Model Context Protocol)** servers, NVIDIA NeMo Agent Toolkit | **Yes (LLM = Instructor/Planner)** | Understands a user's natural-language request, inspects TIFF metadata, decides *which* tools/models to run in what order, and summarizes results. |
| **2. Core GPU & Model Layer** | `nvTIFF`, `cuGeo`, `cuRF`, foundation/task packs (e.g., `clay`, `nemotron`, `sentinel`, `maritime`), and **your custom SAM 3 model** | **No** | Decodes GeoTIFFs, slices/warps tiles on GPU, computes embeddings, or runs segmentation/detection directly from code or an API call. |

### When you DO need an LLM instructor
- The user uploads a GeoTIFF and types an open-ended goal (e.g., *"Detect all buildings and roads near the river and summarize the flooded area"*).
- You want the system to **dynamically choose** between GeoNeMo's built-in models (e.g., Clay embeddings, maritime vessel detection, Sentinel tools) and **your existing SAM 3 model** without hardcoding every workflow.
- You want multi-step reasoning (e.g., check CRS → pick optimal bands → run SAM 3 for buildings → run a GeoNeMo pack for land-cover/water → compute spatial overlap → write a report).

### When you DO NOT need an LLM instructor
- Your UI has fixed buttons/classes (like the current `building`, `forest`, `roads`, `water` workflow).
- You only want GeoNeMo's **GPU acceleration** (`nvTIFF` for fast GeoTIFF decoding, `cuGeo` for fast tiling/reprojection) or a specific GeoNeMo model pack called directly by your Python pipeline.

---

## 11. Can You Use OpenRouter as the LLM Instructor?

**Yes.** GeoNeMo's agent layer is designed around **MCP tools**, **skills**, and standard agent frameworks (such as the NVIDIA NeMo Agent Toolkit or any OpenAI-compatible agent loop). Because **OpenRouter** provides an **OpenAI-compatible API** (`https://openrouter.ai/api/v1`) with tool/function calling, you can plug OpenRouter in as the LLM brain without hosting a large LLM on your own GPU.

### How OpenRouter fits in
- **Your Host PC (or Agent Service)** sends the user's prompt + available **MCP tool definitions** (e.g., `inspect_geotiff`, `run_sam3_segmentation`, `run_geonemo_clay`, `compute_area_stats`) to OpenRouter.
- **OpenRouter** routes the request to the model you choose (e.g., Claude, GPT, Gemini, Qwen, Llama, or NVIDIA Nemotron).
- The LLM **never receives the raw multi-gigabyte TIFF**; it only receives lightweight **metadata** (bounds, CRS, band count, resolution) and **tool results** (JSON summaries, tile counts, detected areas, preview URLs).
- Your GPU server stays 100% dedicated to **pixels and vision models** (`nvTIFF`, `cuGeo`, GeoNeMo packs, and SAM 3).

### Requirements & Gotchas with OpenRouter
1. **Reliable Tool Calling:** Choose an OpenRouter model with strong structured tool/function-calling support, because the LLM must emit valid JSON arguments (class names, confidence thresholds, model choice, bounding boxes).
2. **Data Privacy & Latency:** Metadata and prompts leave your network to OpenRouter. If your imagery metadata or mission prompts are sensitive, keep a local vLLM/NIM Nemotron model as an option.
3. **Cost Control:** Put guardrails on max agent steps/iterations so an LLM cannot accidentally trigger repeated heavy GPU tiling jobs in a loop.

---

## 12. End-to-End Flow: Uploading a TIFF to Getting the Final Result

Below is the combined flow showing how a GeoTIFF moves from upload through **GeoNeMo** + **your existing SAM 3 model**, with **OpenRouter** acting as the optional LLM instructor.

```text
[1. Browser / User]
   Uploads GeoTIFF + optional natural-language prompt (or selects preset classes)
        │
        ▼
[2. Host PC (FastAPI / App Server)]
   Streams TIFF to GPU server (SFTP / shared storage) & creates job record
        │
        ▼
[3. Metadata & Fast GPU Decode (GeoNeMo Layer)]
   nvTIFF / rasterio reads CRS, resolution (m/px), band count, bounds, percentiles
        │
        ├─────────────────────────────────────────────────────────┐
        │ (Mode A: Direct Preset Pipeline — No LLM)               │ (Mode B: Agentic — OpenRouter LLM Instructor)
        │                                                         ▼
        │                                          [4. OpenRouter LLM Planner]
        │                                             Reads GeoNeMo Skills + MCP schemas + TIFF metadata
        │                                             Decides: which models to run, prompts, thresholds, order
        │                                                         │
        ├─────────────────────────────────────────────────────────┘
        ▼
[5. GPU Tiling & Preprocessing (cuGeo / Worker Pipeline)]
   - Selects bands (e.g., RGB for SAM 3, or multispectral bands for GeoNeMo Clay/Sentinel)
   - Resamples to target resolution & tiles with overlap (skipping nodata tiles)
        │
        ├──────────────────────────────┬──────────────────────────────┐
        ▼                              ▼                              ▼
[6a. Your SAM 3 Model]       [6b. GeoNeMo Packs]            [6c. Your Custom Model]
 Text-prompted segmentation   e.g., Clay embeddings,         Fine-tuned / domain-specific
 (1008×1008 RGB tiles)        Maritime, Sentinel, cuRF       detector or classifier
        │                              │                              │
        └──────────────────────────────┴──────────────────────────────┘
                                       │
                                       ▼
[7. Stitch & Post-Process (GPU / Worker)]
   - Drops tile borders, stitches into full-image GeoTIFF mask
   - Optional: converts raster masks to GeoJSON/vector polygons & computes area/stats
   - Generates `mask.tif`, `overlay.png`, `result.json`
        │
        ▼
[8. Final Output to User]
   - Mode A: Streams `overlay.png`, `mask.tif`, `result.json` directly to the UI
   - Mode B: Returns tool results to OpenRouter LLM → LLM writes a clear geospatial summary
             with attached map overlays, area tables, and downloadable GeoTIFF/GeoJSON
```

### Step-by-step breakdown
1. **Upload & Storage:** The user uploads a `.tif` / `.tiff` file. The host streams it to the GPU server without holding the whole file in RAM.
2. **Metadata Inspection:** Before any model runs, metadata is extracted (CRS, pixel size in meters, band count, nodata value, image dimensions).
3. **Instruction / Planning (Optional LLM via OpenRouter):**
   - If the user gave a natural-language task, OpenRouter receives the task + TIFF metadata + MCP tool list and outputs a plan (e.g., *"Run `sam3_segment` for `building` at 0.2 m/px, and run `geonemo_water` for water extent"*).
   - If the user clicked a fixed UI preset, this step is skipped and the job goes straight to the worker.
4. **GPU Preprocessing & Tiling (`nvTIFF` / `cuGeo` + Pipeline):**
   - `nvTIFF` decodes compressed TIFF strips/tiles on GPU much faster than CPU `rasterio`.
   - `cuGeo` or your tiling pipeline resamples the image to each model's required ground resolution and slices overlapping tiles.
   - **Important:** SAM 3 needs 3-band 8-bit RGB (`1008×1008`), whereas GeoNeMo packs (like Sentinel or Clay) can use **all multispectral bands** (e.g., NIR, SWIR, RedEdge) or SAR radar (`cuRF`).
5. **Model Execution (GeoNeMo + Your Models):**
   - Each model runs on its tiles on the GPU.
   - Your existing SAM 3 worker stays warm in memory; GeoNeMo packs or your custom models can run as sibling workers or MCP tools.
6. **Stitching & Spatial Outputs:**
   - Predictions are stitched back to the exact CRS and geotransform of the input TIFF.
   - Outputs are saved (`mask.tif`, `overlay.png`, `result.json`, and optionally `vectors.geojson`).
7. **Final Delivery:**
   - The UI displays the overlay and stats. If OpenRouter was used, the LLM turns the `result.json` metrics into a human-readable answer or follow-up recommendation.

---

## 13. Combining GeoNeMo Models with Your Existing SAM 3 Model

You can combine them in three practical patterns:

1. **SAM 3 as a GeoNeMo MCP Tool:** Wrap your existing SAM 3 worker (`app/gpu.py` / `worker/pipeline.py`) behind an MCP server tool (e.g., `segment_with_sam3(image_id, class_prompts, confidence, target_resolution)`). The GeoNeMo agent can then call SAM 3 alongside GeoNeMo's own tools.
2. **Two-Stage "Search then Segment" Pipeline:**
   - **Stage 1 (GeoNeMo):** Use a GeoNeMo embedding model (like Clay) to quickly scan a huge GeoTIFF and find *where* interesting regions are (e.g., candidate construction sites or flood zones).
   - **Stage 2 (SAM 3):** Run your high-resolution SAM 3 segmentation *only* on those candidate tiles, cutting GPU time dramatically.
3. **Band-Aware Routing:** Route **RGB / high-res aerial** tasks to SAM 3 (or your custom RGB model) and **multispectral / radar (SAR)** tasks to GeoNeMo (`cuRF`, `sentinel`, `clay`).

---

## 14. Questions You Are Missing (To Make This Project Much Richer)

Asking the right questions early will save weeks of rework. Here are the key questions worth answering next:

### A. Data & GIS Fundamentals
1. **What sensors and bands will users actually upload?**
   - Are they only 3-band RGB drone/aerial orthophotos, or 4–13 band satellite GeoTIFFs (Sentinel-2, Planet, Landsat) or SAR radar? *(SAM 3 ignores bands 4+, while GeoNeMo models can leverage NIR/SWIR for vegetation, water, and burn scars.)*
2. **Do users need vector polygons (GeoJSON / Shapefile / GeoPackage) or only raster masks?**
   - Currently `mask.tif` is raster-only. Most GIS users (QGIS, ArcGIS, web maps) want **polygonized, simplified, attribute-tagged GeoJSON** with per-building or per-parcel areas.
3. **How should huge images (>20,000 tiles) or multi-temporal comparisons be handled?**
   - What if a user uploads two TIFFs ("before" and "after" a flood or construction) and asks *"What changed?"*

### B. Model & Accuracy Strategy
4. **How will you measure accuracy against ground truth?**
   - Right now there is no labeled validation set (IoU, F1, precision/recall). Without ground truth, you won't know whether GeoNeMo's model, SAM 3, or your custom model is actually better for a given class.
5. **What is "your model" bringing that SAM 3 and GeoNeMo don't have?**
   - Is your model a fine-tuned segmenter (e.g., UNet/Mask2Former/YOLO-Seg), a classifier, or a domain-specific detector? Knowing its input size, band requirements, and output format determines how to unify the tiling/stitching pipeline.
6. **How do you handle objects larger than a single tile (e.g., long roads, rivers, large warehouses)?**
   - Tile-by-tile inference breaks large objects at borders. Should you add multi-scale inference or post-stitching morphological/graph cleanup?

### C. LLM & OpenRouter Architecture
7. **Should the LLM run *before* inference (planner), *after* inference (analyst), or *both*?**
   - Running an LLM *only* when the user asks a custom question keeps simple preset runs instant and free of API latency/cost.
8. **What happens when an LLM-instructed job takes 2–5 minutes on the GPU?**
   - Standard synchronous tool calls time out. You will need **async job IDs** where the LLM starts a job, polls/waits for completion notifications, and then summarizes `result.json`.
9. **What are your privacy, cost, and offline requirements?**
   - Can TIFF metadata/prompts go to OpenRouter's cloud API, or do you need a toggle to fall back to a local NVIDIA Nemotron / vLLM model?

### D. Product & UX
10. **Who is the end user — a GIS analyst or a non-technical decision maker?**
    - A GIS analyst wants downloadable GeoTIFF/GeoJSON, CRS preservation, and confidence tuning. A decision maker wants an interactive map, plain-English insights, and automated alerts.
11. **Do you want human-in-the-loop correction?**
    - Letting users click to fix false positives/negatives in the browser turns their corrections into training data for your own custom model.
