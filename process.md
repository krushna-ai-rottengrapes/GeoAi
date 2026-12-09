# VistaFlow: how it works, in plain language

## What it does

You give VistaFlow an aerial or satellite photo. You choose what to look for: buildings,
trees, roads or water. It finds those things and gives back:

- a **map file** that marks them, which GIS software can open and which lines up exactly
  with your photo, and
- a **preview picture** with the findings highlighted in colour.

Everything is done from a web page. No technical skills are needed to use it.

## Words used in this document

| Word | Meaning |
|---|---|
| **GeoTIFF** | A photo file that also knows where on Earth it is (ends in `.tif`) |
| **Mask** | A map file with the same shape as the photo. Each point says "found" or "not found" |
| **Overlay** | The photo with the found areas tinted in a colour, for quick viewing |
| **Confidence** | A strictness setting from 0.05 to 0.95. Higher is stricter: fewer findings, fewer mistakes. Lower finds more, but more of it may be wrong |
| **SAM 3** | The AI model that does the finding. It is made by Meta and was not trained by us |
| **Prompt** | A short word or phrase telling the AI what to look for, such as "road" |
| **Resolution** | How much ground one picture dot covers. Sharper photos have smaller numbers |
| **GPU server** | A powerful computer with a graphics card. The AI runs here |
| **Host PC** | The computer running the VistaFlow web page and its records |
| **Run** | One analysis: one photo, one thing to look for, one confidence setting |

## The two computers

| | Host PC | GPU server |
|---|---|---|
| Role | The front desk: the web page, the project list, the queue | The workshop: stores photos and does the AI work |
| Stores | A small database (names, settings, status) and log files | The photos, the results and the AI model |
| Address | Your own computer | `192.168.1.117` on the office network |

The two talk over a secure, password-protected connection. Photos are stored **only on the
GPU server**, so they don't fill up the host PC.

## What happens, step by step

1. **Create a project.** A project is a folder for related photos and results.
2. **Upload a photo.**
   - The page first checks the file type and that the server has enough free space.
   - The photo then travels through the host PC to the GPU server, without being saved on
     the host PC.
   - The server confirms the file is a proper GeoTIFF and notes its details.
3. **Look at the details.** The **Metadata** button shows the photo's size, location,
   sharpness, colour channels and map system.
4. **Choose what to find and press Run.** The run joins a queue. One run is processed at
   a time.
5. **The AI works.**
   - The photo is cut into overlapping squares, because the AI looks at one square at a
     time. Each square is resized so objects appear at a suitable size.
   - For each square, the AI is asked for each phrase set for the chosen thing, for example
     "road", "street". Anything it is confident enough about is kept.
   - The squares are joined back together, and the result is saved as a mask and a
     preview. The page shows progress while this happens.
6. **View the results.** Look at the preview, check the area found, and download the map
   file or the picture.
7. **Delete when finished.** Deleting a result, a photo or a project removes the files from
   the server too.

## What each folder and file is for

### Top level of the project (`GeoAi/`)

| Item | Use |
|---|---|
| `README.md` | Quick technical guide to set up and start the system |
| `process.md` | This document |
| `explaination.md` | A more technical explanation of how the AI analysis works |
| `deploy.py` | Sets up the GPU server and sends it the latest AI worker code |
| `requirements.txt` | The list of software packages the host PC needs |
| `conftest.py` | A small helper for the automatic tests |
| `.env` | **Secrets**: passwords and access keys. Never share or copy this file |
| `.env.example` | An empty template showing which secrets are needed |
| `.gitignore` | Tells version control to ignore secrets and large files |
| `.known_hosts` | Remembers the GPU server's identity so nobody can impersonate it |
| `.venv/` | A private bundle of the software packages the project uses |
| `docs/` | Original planning documents and the project specification |

### `app/`: the front desk (runs on the host PC)

| File | Use |
|---|---|
| `main.py` | Starts the system and sets up logging |
| `config.py` | **All settings**: address, upload limits, server details, folder on the server |
| `api.py` | Receives each request from the web page (create project, upload, run, view, delete) and answers it |
| `storage.py` | The records database: projects, photos, runs and their status |
| `runner.py` | The queue: takes waiting runs one at a time and sends them to the GPU server |
| `gpu.py` | Handles the secure connection to the GPU server, and starts the AI worker |
| `remote_store.py` | Saves, reads and deletes photos and results on the GPU server |

### `app/static/`: the web page

| File | Use |
|---|---|
| `index.html` | The layout of the page |
| `styles.css` | Colours, spacing and fonts |
| `app.js` | What the buttons do and how the page talks to the system |

### `worker/`: the workshop (runs on the GPU server)

This is the only code sent to the GPU server. It is not used on the host PC, except to
share the settings in `config.py`.

| File | Use |
|---|---|
| `config.py` | **The AI settings**: what phrases to look for, confidence, how sharp to make photos, tile size |
| `main.py` | The worker program: waits for jobs, runs them, reports progress |
| `sam3_client.py` | Loads the AI model and asks it to find things in each square |
| `pipeline.py` | The whole analysis: cut into squares, run the AI, join the results, save the files |
| `raster.py` | Checks that a photo is usable and prepares its colours for the AI |
| `metadata.py` | Reads the detailed information shown by the Metadata button |
| `cli.py` | Small tasks run on the server: check a file, read metadata, check free space |
| `errors.py` | Gives each error a plain message that names the step that failed |
| `requirements.txt` | The software packages the GPU server needs |

### `tests/`: automatic checks

| File | Use |
|---|---|
| `test_pipeline.py` | Checks that results line up with the photo, using made-up images and a pretend AI |
| `test_api.py` | Checks uploads, runs, results, deletion and error messages, with a pretend GPU server |

### `data/` (host PC): the small amount stored locally

| File | Use |
|---|---|
| `vistaflow.db` | The project list, photo names, run settings and status |
| `app.log` | A diary of what the front desk did, including errors. First place to look when something fails |
| `worker.log` | A diary of what the AI worker did on the server |

## Where files live on the GPU server

Photos and results go in a dedicated folder, so they are kept apart from the other
project that shares the same drive:

```text
E:\Projects\ChangeFormer\vistaflow_data\projects\
    <project>\inputs\<photo>.tif           the uploaded photo
    <project>\runs\<run>\mask.tif          the map file of findings
    <project>\runs\<run>\overlay.png       the preview picture
    <project>\runs\<run>\result.json       settings and totals for this run
```

Files are named with random codes, not their original names. The original names are
kept only in the database on the host PC.

AI code and the AI model are kept separately, in the `vistaflow_worker` folder in the
server user's home folder.

## What you can adjust, and where

| To change | Edit |
|---|---|
| What the AI looks for (phrases), default strictness, sharpness per class | `worker/config.py` |
| Maximum upload size (currently 20 GB), server address, storage folder, free space required | `app/config.py` |
| Passwords and access keys | `.env` |

Restart the system after any change.

## Good to know

- **Nothing is perfect.** The AI is general-purpose and has not been trained on your
  photos. Roads and forest are harder for it than buildings. Accuracy has not yet been
  measured against hand-checked examples.
- **Confidence changes results.** If buildings are missed, try lowering it. If there
  are false findings, raise it.
- **The server must be on.** Uploading, viewing, running and deleting all need it.
- **Large photos take time.** A 3 GB upload takes several minutes.
- **No login yet.** The page works only on the host PC unless the settings are changed.
  If it is opened to the office network, anyone who can reach it can use and delete
  everything.
- **Privacy.** Photos stay on the office GPU server and on this PC's network. Nothing
  is sent to outside services, apart from a one-time model download from Hugging Face
  (the model's host) the first time the AI is set up.

## If something goes wrong

| Symptom | Likely cause and what to do |
|---|---|
| Upload refused | The error message says why: wrong file type, too large, not a GeoTIFF, or server disk too full |
| Run stuck on "starting the GPU worker" | The AI is loading. This can take a minute after a pause. If it never ends, check `data/worker.log` |
| Run failed | The error is shown next to the run. It names the step that failed |
| Page shows "Cannot reach the server" | The VistaFlow program is not running on the host PC |
| Result is wrong | Adjust confidence, or ask the technical team to adjust the phrases or sharpness |

For anything else, send the on-screen message and the last lines of `data/app.log` to the
technical team.
