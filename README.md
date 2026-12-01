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
| GET | `/api/runs/{run_id}/files/mask`, `.../overlay` | |
| DELETE | `/api/runs/{run_id}`, `/api/images/{image_id}`, `/api/projects/{id}` | |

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
