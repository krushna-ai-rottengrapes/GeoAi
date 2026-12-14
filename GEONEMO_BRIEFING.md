# GeoNeMo: What It Gives Us, and a Live Demo

**Date:** 12 Dec 2026
**Scope:** NVIDIA GeoNeMo Toolkit v0.2 (Apache-2.0), as checked out in `GeoAi/geonemo/` and integrated by VistaFlow.

---

## 1. Summary

- **GeoNeMo is a data and knowledge layer for AI agents. It is not a model or an inference accelerator.** It gives an LLM agent a spatio-temporal imagery catalog, a raster media gateway, a georeferenced knowledge base (GKB) and embedding retrieval, all through REST and MCP.
- **It does not do LULC, building or road extraction.** Those stay our models. GeoNeMo is where their inputs are catalogued and their outputs become queryable knowledge.
- **Most of it is open and runs on our hardware today.** The parts that need private NVIDIA access are the NeMo Platform agent runtime, GPU job admission, and the image registry for the Sentinel L1B and vessel-detection containers. We don't need any of them.
- **What it gives us:** we don't have to build a catalog, footprint search, raster preview service, findings store or agent tool layer ourselves. An agent can answer "what do we have over this AOI, what was found there, and show me" without custom code.

---

## 2. What GeoNeMo provides

| Capability | What it does | Runs for us today? |
|---|---|---|
| **Catalog** | Records with WGS84 footprint, acquisition time, metadata, `source_uri`. Bbox, time, text and metadata search. Bulk `ingest-directory`. Backed by PostGIS + H3. | Yes |
| **Media gateway** | Reads rasters **in place** (no copy): inspect bands and CRS, bounded previews, tiles, pixel values, histograms. | Yes |
| **GKB (Geospatial Knowledge Base)** | Agents publish findings as Markdown with geometry, time and evidence. PostgreSQL is a rebuildable projection. Query by text, bbox and time, with map and timeline pages. | Yes |
| **Skills** | 7 reviewed procedures served over MCP (imagery discovery, change analysis, GKB research and publish, report generation, credentials). | Available, but **our chat agent does not load them** |
| **MCP server** | 32 tools (catalog, collection layers, ontology, GKB, retrieval, plus vessel-detection tools from the Maritime pack) and 11 skills as resources, for any MCP harness (Claude Code, Cursor, Codex) or our own agent. Media has REST only, no MCP tools. | **Verified 12 Dec over the stdio bridge** (`geonemo-mcp --scope-file`): listed tools and skills, and ran `catalog_list_collections` and `catalog_search`. HTTP MCP (:8200) needs real auth, which is off in our setup. **VistaFlow does not use MCP yet** (our chat calls REST directly). |
| **Collection layers + ontology** | Revisioned layers of vector records inside a collection (e.g. a `buildings` or `roads` layer), plus an ontology that maps concepts ("Building", "Road") onto layer properties so agents query by concept. | Off by default. It's a config flag (`collection_layers.enabled`), **not** dependent on Retrieval. |
| **Retrieval** | Embeds image chips with Clay or Nemotron and runs similarity search ("find areas like this"). Can also **import vectors computed elsewhere**. | No. Needs an embedding model setup. A small CPU index (<1024 vectors) runs without Milvus; Milvus and a GPU encoder are needed at scale. |
| **Event feeds** | Change feeds per collection and per GKB project, which an agent or worker can poll to react to new imagery or findings. | Available, unused |
| **GPU tool jobs and admission** | Durable GPU jobs with GPU time-sharing across agents. | No. Needs NeMo Platform (private). |
| **Reference agents and Agent Console** | NVIDIA's vessel observer, fusion analyst, report generator. | No. Needs NeMo Platform and the private registry. |
| **Packs** | Sentinel (L1B ortho via cuGeo), Maritime vessel detection, Clay, Nemotron. | Clay and Nemotron only, with Retrieval |

Source: `geonemo/docs/get-started/requirements.md` ("Access" table) and the [public docs](https://nvidia.github.io/GeoNeMo/get-started/requirements.html).

### What it does NOT provide
- No LULC, building-footprint or road-extraction models.
- No speed-up of our own models. "GPU acceleration" in GeoNeMo means its own packs (cuGeo, Clay via Triton) and job scheduling on NeMo Platform.
- No training or labelling workflow.

---

## 3. How it fits our goal (LULC, buildings, roads)

```
                        ┌──────────────── GeoNeMo (data + knowledge) ───────────────┐
  GeoTIFF ─ ingest ──►  │ Catalog (footprint, time, metadata)  ──►  Media gateway   │
                        │        │                                    (preview/pixel)│
                        │        ▼                                                   │
                        │ GKB findings  ◄── "LULC / buildings / roads result for X" │
                        └────────▲───────────────────────────▲──────────────────────┘
                                 │ register outputs           │ REST / MCP tools
  Our GPU worker (our models) ───┘                    Chat agent (LLM + tools)
  LULC · building footprints · roads                  "what changed over AOI since June?"
```

1. Imagery is registered in the **catalog**, so it's searchable by AOI and date.
2. **Our models** run on our GPU worker, which GeoNeMo doesn't control.
3. Outputs are registered back: the mask COG as a **catalog record**, building and road polygons as **collection-layer records** (revisioned, queryable by concept via the ontology), and summaries as **GKB findings** (geometry, class areas, model version, evidence links).
4. The **chat agent** uses GeoNeMo tools to find imagery, start our runs (our own tool) and answer questions from the GKB.

Without GeoNeMo we would build steps 1, 3 and 4 ourselves.

---

## 4. Live demo (about 15 minutes, runs today without NVIDIA access)

**Prerequisite:** GeoNeMo running in WSL2 (`run.sh api`, `worker`, `maintenance`, and optionally `mcp`), plus VistaFlow (`python -m app.main`, `npm run dev`). Put 2–3 GeoTIFFs under the GeoNeMo media root (`GEONEMO_MEDIA_ROOTS` in `geonemo/.env`). Every path below the root must be a real directory, not a symlink.

| # | Show | Where | What it proves |
|---|---|---|---|
| 1 | Health and discovery: enabled vs disabled capabilities | `/status`, `/skills` pages (or `GET /v1/discovery`) | It's a real running service, and we're open about what's off |
| 2 | **Ingest a directory** of GeoTIFFs | `/catalog` → Ingest directory | Rasters are catalogued in place, with no copy and footprints read from the files |
| 3 | **Search by bbox and date** | `/catalog` search | Standard spatio-temporal catalog search (PostGIS) |
| 4 | **Inspect and preview** a record: bands, CRS, GSD, quicklook | `/media` | The media gateway serves bounded previews and pixels without moving the file |
| 5 | **Publish a GKB finding** (e.g. "Built-up area in AOI X: N ha", with geometry and evidence) | `/explorer` → `POST /v1/gkb/artifacts` | Results become durable, georeferenced, queryable knowledge |
| 6 | **Ask in chat:** "What imagery do we have over <AOI>, and what findings exist there?" | `/chat` (shows the tool calls) | An LLM agent drives the catalog, media and GKB through tools, without custom glue per question |
| 7 | The same question from **Claude Code over MCP** (stdio bridge). This is the real GeoNeMo MCP: 32 tools and 11 skills, no VistaFlow code involved. | `claude mcp add geonemo -- wsl.exe -e bash -lc "GEONEMO_SERVICES_TOKEN=local ~/.local/share/uv/geonemo-venv/bin/geonemo-mcp --scope-file /mnt/c/Users/scs/Desktop/vistaflow/GeoAi/deploy/host-native/geonemo-scope.json"` | Any MCP agent can use our geospatial backend |
| 8 | *(Context)* Our LULC run on the GPU host | `/lulc` | Where our models plug in. It isn't GeoNeMo itself. |

**Not in the demo:** similarity search, collection layers, GPU job admission, NVIDIA reference agents. Say so up front. Similarity search can be added with Milvus and a GPU encoder; the rest need NeMo Platform access.

---

## 5. Current integration status

| Area | Status |
|---|---|
| Catalog, media, GKB browsing in the UI | Working |
| Chat agent (Groq `gpt-oss-120b`) | **Uses GeoNeMo's MCP directly** (stdio bridge): the tools allowed by `deploy/host-native/geonemo-scope.json` plus all GeoNeMo skills, read on demand. The hand-written REST wrappers are gone. |
| GeoNeMo MCP server | Works over stdio. HTTP MCP on :8200 needs auth enabled. |
| Collection layers, event feeds, vector import | Not enabled or not used |
| LULC on the GPU host | Runs. It **always uses local spectral features**, because the GPU worker can't reach GeoNeMo (`127.0.0.1` is passed to a remote machine). |
| LULC and SAM3 results written to GeoNeMo (catalog/GKB) | **Not implemented.** Results stay on the GPU host disk only. |
| Chat starting or inspecting LULC, building or road runs | **Not implemented** |
| Building footprints (SAM3) | Code exists, disabled |
| Roads (UperNet-Swin, OpenEarthMap) | Weights present, not wired |

**LULC method, stated plainly:** the current LULC is *unsupervised*. Each 512 px tile gets one class: KMeans on tile-mean spectral features, with clusters named by NDVI, NDWI and NDBI heuristics. It's a placeholder for the supervised model being developed and isn't suitable for accuracy claims.

---

## 6. Deployment direction (RunPod / Vast.ai)

GeoNeMo is CPU-only for everything we use, so it belongs on a small **always-on CPU host**. GPU providers stay stateless.

```
 Always-on CPU VM (Linux, Docker Compose)          Rented GPU (RunPod / Vast)
 ┌───────────────────────────────────────┐        ┌────────────────────────────┐
 │ Next.js UI · FastAPI BFF · job queue  │  jobs  │ Worker container (models)  │
 │ GeoNeMo API + worker + MCP            │ ─────► │ pull job → read input URL  │
 │ PostgreSQL/PostGIS                    │ ◄───── │ → infer → write outputs    │
 └─────────────────┬─────────────────────┘ status │ → register in GeoNeMo      │
                   │                              └─────────────┬──────────────┘
                   └──────────── Object storage (S3 / R2 / MinIO) ◄────────────┘
                                 inputs, COG masks, vectors
```

- **Storage moves off the GPU box** to S3-compatible object storage. GeoNeMo's media gateway reads files under its `media_roots`, so either mount the bucket on the CPU host or keep a synced media volume there. *Whether GeoNeMo can read object storage directly still needs checking.*
- **Workers pull jobs** (Redis or Postgres queue) instead of being driven over SSH. That fits RunPod Serverless (scale to zero) and interruptible Vast instances.
- **Auth before exposure:** turn on GeoNeMo auth (`GEONEMO_AUTH_ENABLED=1`, scoped tokens) and add auth to the BFF.

---

## 7. Decisions for leadership

1. **Use GeoNeMo as our catalog, knowledge base and agent interface.** Recommended, since it removes a lot of platform work and it's Apache-2.0.
2. **Request NeMo Platform / registry access from NVIDIA?** Optional. It only matters if we want NVIDIA's reference agents or GPU admission, and our own worker and agent cover those needs.
3. **Similarity search (Milvus + Clay):** a later phase, worth it for "find more like this" over large archives.
