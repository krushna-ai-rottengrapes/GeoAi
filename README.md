# VistaFlow backend

Upload a GeoTIFF, segment it with SAM 3 on a remote GPU server, and download a
georeferenced mask and an overlay preview.

## Layout

| Path | Runs on | Purpose |
|---|---|---|
| `app/` | host | API, storage, job queue, SSH client |
| `worker/` | GPU server | tiling pipeline and SAM 3 (the only code uploaded) |
| `deploy.py` | host | GPU server setup and code upload |

Settings are in `app/config.py` (host) and `worker/config.py` (model, prompts, tiling).
Secrets are in `.env` only.

## Setup

```powershell
uv venv --python 3.12 .venv
uv pip install --python .venv -r requirements.txt
copy .env.example .env          # set SSH_PASSWORD and HF_TOKEN
.venv\Scripts\python deploy.py setup
```

`HF_TOKEN` is needed only to download the weights, and needs approved access to
`facebook/sam3`. A Hugging Face login already saved on the server is used if present.

The server's SSH host key must be in `.known_hosts` or your system known hosts.

## Run

```powershell
.venv\Scripts\python -m app.main
```

- UI: http://127.0.0.1:8000
- API docs: http://127.0.0.1:8000/docs

In the UI: create a project, upload a GeoTIFF (**Metadata** shows its details),
choose a class and confidence, run it, then view or download the results.
The UI files are in `app/static/` and are never uploaded to the GPU server.

The worker starts over SSH on the first run, uploads the current `worker/` code,
and stops after 10 idle minutes. Restart the API to apply worker code changes at once.
Worker logs are in `data/worker.log`, and host logs in `data/app.log`.
Errors name the step that failed. An upload needs free space on the server's data
drive for the file plus 2 GiB.

## Compare models (buildings and roads)

In the UI, section **2. Compare models**: pick an image, the classes and the models, then
**Compare**. Each model runs on the GPU in turn; the result shows a ranking per class (best
model highlighted), every model's overlay side by side, and a GeoJSON download per model.

- **Images already on the GPU server:** in section 1, click **List server images**, pick a
  path (or type one), then **Add**. The file is copied into the project on the server, not
  uploaded. Folders listed: `SERVER_IMAGE_FOLDERS` in `app/config.py`.
- **Scoring:** with *OpenStreetMap* as reference, buildings are ranked by instance F1
  (IoU >= 0.5) and roads by relaxed F1 (3 m buffer). OSM can be incomplete or shifted
  from the image, so treat scores as a ranking, not absolute accuracy. Hand-drawn
  references (`<image>.building.geojson`, `<image>.roads.geojson`) can be used from the
  command line with `--reference`.
- **Results appear as each model finishes.** While a comparison runs, click **View so far**:
  every finished model's picture, counts and GeoJSON are there, and the page updates by
  itself. Scores and the ranking come at the end. If a later model fails or hangs, the
  finished models' results stay viewable.
- **Paved / unpaved roads:** tick *Paved / unpaved roads* (needs Roads). Every road line
  found by each road model is labelled with SUSformer and written to one GeoJSON
  (`<model>/roads_surface.geojson`) with a `surface` property (`unpaved`, `paved` or
  `unknown`) and a `stroke` colour: brown `#d97706`, blue `#2563eb`, grey `#9ca3af`. The same
  lines are also written as `<model>/roads_surface.gpkg` with the QGIS style stored inside, so
  it opens in QGIS already coloured. QGIS ignores colours in a GeoJSON; for that file use
  Symbology > Categorized on `surface`. SUSformer labels only lines it is given; it does
  not find roads. Its weights come under the DINOv3 License (`LICENSE-DINOv3.md` is stored
  beside them).
- **SAM-Road + SUSformer quick test:** click *Use SAM-Road + SUSformer* in the UI. This selects
  `sam_road_spacenet`, `Roads`, and `Paved / unpaved roads` together. The command-line equivalent
  is:

  ```powershell
  python -m worker.compare --images E:/path/to/images --out E:/path/to/results `
    --models sam_road_spacenet --classes roads --surface --reference none
  ```

  You can substitute `sam_road_cityscale`. Both variants require the SAM-Road checkout and its
  checkpoints under `SAM_ROAD_DIR`; SUSformer downloads its ONNX weights on first use.
- **Combined roads:** with two or more road models, the end of a comparison also writes one
  merged network, `combined/roads.geojson` (section *Combined roads* in the UI; paved /
  unpaved too when that is ticked). Rule (`worker/fuse.py`, settings `FUSE_*`):
  1. Base: the best-scored road model, or else the first of `FUSE_BASE_ORDER` that ran.
  2. Road the base missed is added where at least 3 other models agree (within 3 m).
     A road seen by one model alone is left out: on a 26 km² test image only 12% of such
     lines matched OSM, against 50% for 3 models and 86% for 7.
  3. Water is removed using near-infrared (NDWI over 0.07 on band 4). Only for 4-band
     R, G, B, NIR images; on RGB images water is not checked. Sun glint on the sea fooled
     the road models and OpenEarthMap's water class, but not NDWI.
  `sam3_unpaved` is not used (1% of its own lines matched OSM). Each line has `from` (the
  base model or `added`) and `models_agree`. Known limit: railways that several models see
  as road are added too. On the test image: base alone covered 67% of OSM roads, combined
  73%, with the same F1 (0.69).
- **Combined buildings:** when the comparison includes `mask2former_swinl_building`,
  `changestar_vitb_030` and `sam3` (building class), it also writes `combined/building.geojson`
  and `combined/building.gpkg` (section *Combined buildings* in the UI). Only those three
  models are combined, whichever others were run (`BUILDING_FUSE_MODELS` in `worker/config.py`);
  if one of them is missing the page says which, and nothing is combined. Rule (`worker/fuse.py`):
  a building is kept when at least 2 of the 3 models drew it (footprints overlapping by IoU 0.35
  or more), drawn once with the shape of the best-ranked model that found it (the scored
  ranking, else the order above). Each footprint has `models_agree`, `found_by` and
  `shape_from`; the GeoPackage opens in QGIS coloured by `models_agree`. Set
  `BUILDING_FUSE_MIN_AGREE = 1` to keep everything any of the three drew.
  Evidence, from a 9 km² drone image with no usable OSM buildings (so unscored): of 934 buildings,
  441 were drawn by all three, 191 by two, 302 by one. Reviewing crops, the first two groups
  were almost all real buildings; the one-model group was about half false (cars, paths, pits,
  dark water) and half small roof pieces beside bigger buildings. Known limit: a swimming pool or
  a water tank that two models call a building is kept.
- Comparisons share the GPU queue with single runs. Logs: `data/compare.log`.

| Model | Classes | Resolution shown to model | License |
|---|---|---|---|
| `sam3` | building, roads | 0.2 / 0.3 m | SAM License |
| `whu_unetpp` | building | 0.3 m | Apache-2.0 |
| `geoai_maskrcnn` | building | 0.6 m | MIT |
| `oem_upernet` | building, roads | 0.3 m | none stated; research only |
| `yolov8m_building` | building | 0.5 m (guess) | AGPL-3.0 |
| `mask2former_swinl_building`, `mask2former_swinl_building_060` | building | 0.3 m / 0.6 m (guess) | none stated; research only |
| `dinov3s_building` | building | 0.3 m | CC BY 4.0 + DINOv3 License (no military use; show "Built with DINOv3") |
| `sam_road_spacenet`, `sam_road_cityscale` | roads | 1.0 m | MIT |
| `sam3_unpaved` | roads | 0.3 m | SAM License (dirt / gravel / track prompts only) |
| `dlinknet34_deepglobe` | roads | 0.5 m | code MIT; DeepGlobe data terms unverified, research only |

Details and sources: `MODELS` in `worker/config.py`. Command-line equivalents:

```powershell
.venv\Scripts\python deploy.py download          # fetch all weights on the server
.venv\Scripts\python deploy.py compare --images E:/Projects/Gis/output/goa_samples --out E:/Projects/ChangeFormer/vistaflow_data/benchmarks/run1 --fetch-osm
```

SAM-Road runs in its existing venv at `E:/Projects/sam_road` (`SAM_ROAD_DIR`).

## Our DINOv3 building + road model (`dinov3_vistaflow`)

One DINOv3 backbone with two decoders: buildings (building, edge and distance maps) and roads
(dilated centre). **The decoders are untrained**, so this model cannot run until you train it.
In the UI it is marked *train first* and is not ticked by default; tick it after training.

1. Label images. Per image, in one folder: `<stem>.tif`, `<stem>.area.geojson` (areas where
   *every* building and road is drawn), `<stem>.building.geojson` and/or
   `<stem>.roads.geojson` (centrelines). WGS84.
2. Request access to `facebook/dinov3-vitl16-pretrain-sat493m` on Hugging Face (gated) and set
   `HF_TOKEN` on the GPU server.
3. Upload the code with `python deploy.py code`, then on the server, in `vistaflow_worker`:

   ```powershell
   .venv\Scripts\python -m worker.train --data E:/path/to/labelled
   ```

   The best model is saved to `trained/dinov3_vistaflow/model.pt`.

Licence: DINOv3 License (no military use; show "Built with DINOv3").

## Storage and deletion

- Images and results are stored **only on the GPU server**, in `REMOTE_DATA_DIR`
  (`E:/Projects/ChangeFormer/vistaflow_data`). This PC keeps the database and logs.
- Uploads stream through this PC without being saved on it. Downloads stream back.
- Files stay until you delete them in the UI. Deleting needs the server to be reachable,
  and is refused while a related run is queued or running.
- A failed upload or run removes its partial files. If the connection drops, a partial
  file may remain in that folder.
- Layout: `projects/<project>/inputs/<image>.tif` and `projects/<project>/runs/<run>/`.

See [explaination.md](explaination.md) for how inference works.

## API

| Method | Path | Body |
|---|---|---|
| GET | `/api/health`, `/api/classes`, `/api/config` | |
| GET | `/api/images/{image_id}/metadata` | |
| POST | `/api/projects` | `{"name": "..."}` |
| GET | `/api/projects`, `/api/projects/{id}` | |
| GET | `/api/projects/{id}/upload-check?filename=&size=` | |
| POST | `/api/projects/{id}/images?filename=area.tif` | the file's raw bytes |
| POST | `/api/projects/{id}/runs` | `{"image_id": "...", "target_class": "building", "confidence": 0.5}` |
| GET | `/api/runs/{run_id}` | |
| GET | `/api/runs/{run_id}/files/mask`, `.../overlay`, `.../vectors` | |
| GET | `/api/models`, `/api/server-images` | |
| POST | `/api/projects/{id}/images/import` | `{"path": "E:/.../a.tif"}` |
| POST | `/api/projects/{id}/comparisons` | `{"image_id": "...", "classes": ["building", "roads"], "models": ["sam3", ...], "reference": "osm"}` |
| GET | `/api/comparisons/{id}`, `/api/comparisons/{id}/files/...` | |
| DELETE | `/api/runs/{run_id}`, `/api/comparisons/{id}`, `/api/images/{image_id}`, `/api/projects/{id}` | |

Mask values: `0` background, `1` target class, `255` no data.

## Tests

```powershell
.venv\Scripts\python -m pytest
```

Tests use a stand-in model and need no GPU.

## Known limits

- No authentication; the API listens on `127.0.0.1` only.
- Bands 1, 2 and 3 are read as red, green and blue.
- `sam3` imports Triton, which has no Windows build; `worker/sam3_client.py`
  replaces that one video-tracking module with a placeholder.
