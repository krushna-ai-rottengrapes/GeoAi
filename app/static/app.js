"use strict";

const $ = (id) => document.getElementById(id);
const state = { config: null, classes: [], projectId: null, project: null, runId: null, timer: null };
const ACTIVE = ["queued", "running"];

// Builds elements with text nodes only, so names and metadata are never parsed as HTML.
function el(tag, props = {}, ...children) {
  const node = Object.assign(document.createElement(tag), props);
  node.append(...children.filter((c) => c !== null && c !== undefined));
  return node;
}

function errorText(body, status) {
  const detail = body && body.detail;
  if (Array.isArray(detail)) return detail.map((d) => d.msg).join("; ");
  return detail || `Request failed (${status})`;
}

async function api(path, options = {}) {
  if (options.json !== undefined) {
    options.body = JSON.stringify(options.json);
    options.headers = { "Content-Type": "application/json" };
    options.method = options.method || "POST";
  }
  let response;
  try {
    response = await fetch(`/api${path}`, options);
  } catch {
    throw new Error("Cannot reach the server. Is it running?");
  }
  const body = await response.json().catch(() => null);
  if (!response.ok) throw new Error(errorText(body, response.status));
  return body;
}

let toastTimer;
function toast(message) {
  $("toast").textContent = message;
  $("toast").hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => ($("toast").hidden = true), 6000);
}

const guard = (fn) => async (...args) => {
  try { await fn(...args); } catch (error) { toast(error.message); }
};

function formatBytes(bytes) {
  const units = ["B", "KB", "MB", "GB"];
  const i = Math.min(units.length - 1, Math.floor(Math.log(Math.max(bytes, 1)) / Math.log(1024)));
  return `${(bytes / 1024 ** i).toFixed(i ? 1 : 0)} ${units[i]}`;
}

const formatGsd = (m) => (m < 1 ? `${(m * 100).toFixed(1)} cm/px` : `${m.toFixed(2)} m/px`);
const formatArea = (m2) =>
  m2 >= 1e6 ? `${(m2 / 1e6).toFixed(3)} km²` : `${Math.round(m2).toLocaleString()} m²`;
const classOf = (key) => state.classes.find((c) => c.key === key);
const imageName = (id) => state.project.images.find((i) => i.id === id)?.filename || id;

// --- Projects ---
async function loadProjects() {
  const projects = await api("/projects");
  $("project-list").replaceChildren(...projects.map((p) =>
    el("li", {}, el("button", {
      type: "button", textContent: p.name, title: p.name,
      className: p.id === state.projectId ? "active" : "",
      onclick: () => (location.hash = p.id),
    }))));
  return projects;
}

async function openProject(id) {
  clearTimeout(state.timer);
  Object.assign(state, { projectId: id || null, project: null, runId: null });
  hideViewer();
  $("upload-error").hidden = true;
  $("workspace").hidden = true;
  $("empty").hidden = false;
  await loadProjects();
  if (id) await refresh();
}

async function refresh() {
  const id = state.projectId;
  clearTimeout(state.timer);
  let project;
  try {
    project = await api(`/projects/${encodeURIComponent(id)}`);
  } catch (error) {
    // Keep polling through a brief outage while a run is in progress.
    if (id === state.projectId && state.project) schedule();
    throw error;
  }
  if (id !== state.projectId) return; // The user switched projects meanwhile.
  state.project = project;
  $("workspace").hidden = false;
  $("empty").hidden = true;
  $("project-title").textContent = project.name;
  renderImages();
  renderRuns();
  if (project.runs.some((r) => ACTIVE.includes(r.status))) schedule();
}

function schedule() {
  clearTimeout(state.timer);
  state.timer = setTimeout(guard(refresh), state.config.poll_interval_ms);
}

// --- Deletion ---
async function remove(path, question) {
  if (!confirm(question)) return false;
  const result = await api(path, { method: "DELETE" });
  if (!result.gpu_cleaned) {
    toast("Removed from the list, but some files could not be deleted on the GPU server. " +
      "See data/app.log.");
  }
  return true;
}

async function deleteRun(run) {
  if (await remove(`/runs/${encodeURIComponent(run.id)}`, "Delete this result and its files?")) {
    await refresh();
  }
}

async function deleteImage(image) {
  const question = `Delete ${image.filename} and all of its results?`;
  if (await remove(`/images/${encodeURIComponent(image.id)}`, question)) await refresh();
}

async function deleteProject() {
  const { id, name } = state.project;
  const question = `Delete project "${name}" with all of its images and results?`;
  if (await remove(`/projects/${encodeURIComponent(id)}`, question)) {
    if (location.hash.slice(1) === id) {
      clearTimeout(state.timer);
      location.hash = "";
    } else {
      await loadProjects();
    }
  }
}

// --- Images ---
function renderImages() {
  const { images } = state.project;
  $("image-list").replaceChildren(...images.map((image) => {
    const info = image.info;
    const summary = `${info.width.toLocaleString()} × ${info.height.toLocaleString()} px · ` +
      `${info.bands} bands · ${info.dtype} · ${formatGsd(info.gsd_x)} · ${info.crs} · ` +
      formatBytes(image.size);
    return el("li", {},
      el("div", {},
        el("div", { className: "name", textContent: image.filename }),
        el("div", { className: "muted", textContent: summary })),
      el("div", { className: "actions" },
        el("button", { type: "button", textContent: "Metadata", onclick: guard(() => showMetadata(image)) }),
        el("button", { type: "button", textContent: "Segment", onclick: () => {
          $("run-image").value = image.id;
          $("run-form").scrollIntoView({ behavior: "smooth", block: "center" });
          $("run-class").focus();
        } }),
        el("button", { type: "button", className: "danger", textContent: "Delete",
          onclick: guard(() => deleteImage(image)) })));
  }));

  const select = $("run-image");
  const previous = select.value;
  select.replaceChildren(...images.map((i) => el("option", { value: i.id, textContent: i.filename })));
  if (images.some((i) => i.id === previous)) select.value = previous;
  $("run-button").disabled = images.length === 0;
}

function uploadError(message) {
  $("upload-error").textContent = message; // stays until the next attempt
  $("upload-error").hidden = false;
}

async function upload(file) {
  const projectId = state.projectId;
  const base = `/projects/${encodeURIComponent(projectId)}`;
  const query = `filename=${encodeURIComponent(file.name)}`;
  const finish = () => {
    $("upload-status").hidden = true;
    $("dropzone").classList.remove("busy");
    $("file-input").value = "";
  };
  $("upload-error").hidden = true;
  $("dropzone").classList.add("busy");
  try {
    // Asked first, because a browser may lose the reply to a refused large upload.
    await api(`${base}/upload-check?${query}&size=${file.size}`);
  } catch (error) {
    finish();
    return uploadError(`${file.name}: ${error.message}`);
  }

  const request = new XMLHttpRequest(); // fetch cannot report upload progress
  let percent = 0;
  request.upload.onprogress = (event) => {
    percent = event.lengthComputable ? Math.round((event.loaded / event.total) * 100) : 0;
    $("upload-progress").value = percent;
    $("upload-text").textContent =
      percent < 100 ? `Uploading ${file.name}: ${percent}%` : "Checking the GeoTIFF…";
  };
  request.onload = guard(async () => {
    finish();
    let body = null;
    try { body = JSON.parse(request.responseText); } catch { /* not JSON */ }
    if (request.status !== 201) {
      return uploadError(`${file.name}: ${errorText(body, request.status)} [HTTP ${request.status}]`);
    }
    if (projectId === state.projectId) {
      await refresh();
      $("run-image").value = body.id;
    }
  });
  request.onerror = () => {
    finish();
    uploadError(`${file.name}: the connection dropped at ${percent}%. ` +
      "Check the app's terminal or data/app.log.");
  };
  $("upload-status").hidden = false;
  $("upload-progress").value = 0;
  $("upload-text").textContent = `Uploading ${file.name} to the GPU server`;
  request.open("POST", `/api${base}/images?${query}`);
  request.setRequestHeader("Content-Type", "application/octet-stream");
  request.send(file);
}

// --- Metadata ---
function pairs(rows) {
  return el("table", {}, el("tbody", {}, ...rows.map(([label, value]) =>
    el("tr", {}, el("th", { textContent: label }),
      el("td", { textContent: value === null || value === "" ? "—" : String(value) })))));
}

const fixed = (values, digits) => values.map((v) => Number(v).toFixed(digits)).join(", ");
const stat = (v) => (typeof v === "number" ? Number(v.toFixed(3)).toString() : v ?? "—");

async function showMetadata(image) {
  const body = $("metadata-body");
  $("metadata-title").textContent = image.filename;
  body.replaceChildren(el("p", { className: "muted", textContent: "Reading metadata…" }));
  $("metadata-dialog").showModal();
  let m;
  try {
    m = await api(`/images/${encodeURIComponent(image.id)}/metadata`);
  } catch (error) {
    body.replaceChildren(el("p", { className: "error", textContent: error.message }));
    return;
  }
  if ($("metadata-title").textContent !== image.filename) return;
  const { file, raster, georeference: geo, bands, tags } = m;
  const [lon, lat] = geo.center_wgs84;

  const bandTable = el("table", { className: "bands" },
    el("thead", {}, el("tr", {}, ...["Band", "Colour", "Type", "Min", "Max", "Mean", "Description"]
      .map((h) => el("th", { textContent: h })))),
    el("tbody", {}, ...bands.map((b) => el("tr", {},
      ...[b.index, b.color, b.dtype, stat(b.min), stat(b.max), stat(b.mean), b.description || "—"]
        .map((v) => el("td", { textContent: String(v) }))))));

  const tagRows = Object.entries(tags);
  body.replaceChildren(
    el("h4", { textContent: "Raster" }),
    pairs([
      ["Dimensions", `${raster.width} × ${raster.height} px`],
      ["Bands", raster.band_count],
      ["NoData value", raster.nodata],
    ]),
    el("h4", { textContent: "Georeference" }),
    pairs([
      ["CRS", `${geo.crs} (${geo.crs_type}, ${geo.units})`],
      ["Ground resolution", geo.ground_resolution_m.map(formatGsd).join(" × ")],
      ["Pixel size (CRS units)", geo.pixel_size.map((v) => Number(v.toPrecision(8))).join(" × ")],
      ["Covered area", formatArea(geo.area_km2 * 1e6)],
      ["Centre (lat, lon)", `${lat.toFixed(6)}, ${lon.toFixed(6)}`],
      ["Bounds WGS84 (W, S, E, N)", fixed(geo.bounds_wgs84, 6)],
      ["Bounds in CRS (W, S, E, N)", fixed(geo.bounds, geo.crs_type === "Geographic" ? 6 : 2)],
      ["Affine transform", geo.transform.map((v) => Number(v.toPrecision(10))).join(", ")],
    ]),
    el("h4", { textContent: "Bands (statistics are sampled)" }),
    el("div", { className: "scroll" }, bandTable),
    el("h4", { textContent: "File" }),
    pairs([
      ["Size", formatBytes(file.size_bytes)],
      ["Format", file.driver],
      ["Compression", file.compression || "none"],
      ["Interleave", file.interleave],
      ["Layout", `${file.tiled ? "Tiled" : "Striped"}, block ${file.block_size.join(" × ")}`],
      ["Overviews", file.overviews.join(", ") || "none"],
      ["Uploaded", new Date(m.uploaded_at).toLocaleString()],
    ]),
    el("h4", { textContent: "Tags" }),
    tagRows.length ? pairs(tagRows) : el("p", { className: "muted", textContent: "No tags." }),
    el("details", {}, el("summary", { textContent: "CRS definition (WKT)" }), el("pre", { textContent: geo.wkt })),
  );
}

// --- Runs ---
function statusText(run) {
  if (run.status !== "running") return run.status;
  if (!run.tiles_total) return "running: starting the GPU worker…";
  if (run.tiles_done >= run.tiles_total) return "running: writing results…";
  return `running: tile ${run.tiles_done} of ${run.tiles_total}`;
}

function hideViewer() {
  state.runId = null;
  $("viewer").hidden = true;
  $("overlay").removeAttribute("src");
}

function renderRuns() {
  const runs = [...state.project.runs].reverse(); // newest first
  if (state.runId && !runs.some((r) => r.id === state.runId)) hideViewer();
  $("no-runs").hidden = runs.length > 0;
  $("run-table").hidden = runs.length === 0;
  $("run-table").tBodies[0].replaceChildren(...runs.map((run) => {
    const cls = classOf(run.target_class);
    const swatch = el("span", { className: "swatch" });
    if (cls) swatch.style.background = `rgb(${cls.color.join(",")})`;

    const status = el("td", {}, el("div", { className: `status ${run.status}`, textContent: statusText(run) }));
    if (run.status === "running" && run.tiles_total) {
      status.append(el("progress", { max: run.tiles_total, value: run.tiles_done }));
    }
    if (run.error) status.append(el("div", { className: "error", textContent: run.error }));

    const actions = el("div", { className: "actions" });
    if (run.status === "completed") {
      actions.append(
        el("button", { type: "button", textContent: "View", onclick: () => showRun(run) }),
        el("a", { className: "button", href: run.files.mask, textContent: "GeoTIFF", download: "" }),
        el("a", { className: "button", href: run.files.overlay, textContent: "PNG", download: "" }));
    } else if (run.status === "failed") {
      actions.append(el("button", { type: "button", textContent: "Retry",
        onclick: guard(() => startRun(run.image_id, run.target_class, run.confidence)) }));
    }
    if (!ACTIVE.includes(run.status)) {
      actions.append(el("button", { type: "button", className: "danger", textContent: "Delete",
        onclick: guard(() => deleteRun(run)) }));
    }
    return el("tr", { className: run.id === state.runId ? "selected" : "" },
      el("td", { className: "name", textContent: imageName(run.image_id) }),
      el("td", {}, swatch, cls ? cls.label : run.target_class),
      el("td", { textContent: run.confidence.toFixed(2) }),
      status,
      el("td", {}, actions));
  }));
}

function showRun(run) {
  state.runId = run.id;
  const result = run.result;
  const cls = classOf(run.target_class);
  $("viewer-title").textContent = `${cls ? cls.label : run.target_class} · ${imageName(run.image_id)}`;
  const stats = [
    ["Detected area", formatArea(result.positive_area_m2)],
    ["Detected pixels", result.positive_pixels.toLocaleString()],
    ["Confidence", result.confidence.toFixed(2)],
    ["Model resolution", formatGsd(result.model_gsd[0])],
    ["Tiles", result.tiles],
    ["Processing time", `${result.seconds} s`],
    ["Prompts", result.prompts.join(", ")],
  ];
  $("viewer-stats").replaceChildren(...stats.map(([k, v]) =>
    el("div", {}, el("dt", { textContent: k }), el("dd", { textContent: String(v) }))));
  $("overlay").src = run.files.overlay;
  $("download-mask").href = run.files.mask;
  $("download-overlay").href = run.files.overlay;
  $("delete-result").onclick = guard(() => deleteRun(run));
  $("viewer").hidden = false;
  renderRuns();
  $("viewer").scrollIntoView({ behavior: "smooth" });
}

async function startRun(imageId, targetClass, confidence) {
  await api(`/projects/${encodeURIComponent(state.projectId)}/runs`, {
    json: { image_id: imageId, target_class: targetClass, confidence },
  });
  await refresh();
}

// --- Wiring ---
function resetConfidence() {
  const cls = classOf($("run-class").value);
  $("run-confidence").value = cls.default_confidence;
  $("confidence-value").textContent = Number($("run-confidence").value).toFixed(2);
}

function bind() {
  $("project-form").onsubmit = guard(async (event) => {
    event.preventDefault();
    const project = await api("/projects", { json: { name: $("project-name").value } });
    $("project-name").value = "";
    location.hash = project.id;
  });
  const send = guard(upload);
  $("file-input").onchange = (event) => event.target.files[0] && send(event.target.files[0]);
  const zone = $("dropzone");
  zone.ondragover = (event) => { event.preventDefault(); zone.classList.add("over"); };
  zone.ondragleave = () => zone.classList.remove("over");
  zone.ondrop = (event) => {
    event.preventDefault();
    zone.classList.remove("over");
    if (event.dataTransfer.files[0]) send(event.dataTransfer.files[0]);
  };
  // A file dropped outside the drop zone must not replace the page.
  window.addEventListener("dragover", (event) => event.preventDefault());
  window.addEventListener("drop", (event) => event.preventDefault());

  $("run-class").onchange = resetConfidence;
  $("run-confidence").oninput = (event) =>
    ($("confidence-value").textContent = Number(event.target.value).toFixed(2));
  $("run-form").onsubmit = guard(async (event) => {
    event.preventDefault();
    $("run-button").disabled = true; // prevents a double submit
    try {
      await startRun($("run-image").value, $("run-class").value, Number($("run-confidence").value));
    } finally {
      $("run-button").disabled = !state.project?.images.length;
    }
  });
  $("zoom-button").onclick = () => {
    const actual = $("canvas").classList.toggle("actual");
    $("zoom-button").textContent = actual ? "Fit to window" : "Actual size";
  };
  $("delete-project").onclick = guard(deleteProject);
  $("metadata-close").onclick = () => $("metadata-dialog").close();
  window.onhashchange = guard(() => openProject(location.hash.slice(1)));
}

guard(async () => {
  [state.config, state.classes] = await Promise.all([api("/config"), api("/classes")]);
  $("project-name").maxLength = state.config.max_name_length;
  $("file-input").accept = state.config.allowed_extensions.join(",");
  Object.assign($("run-confidence"), {
    min: state.config.min_confidence, max: state.config.max_confidence,
  });
  $("run-class").replaceChildren(...state.classes.map((c) =>
    el("option", { value: c.key, textContent: c.label })));
  resetConfidence();
  bind();
  await openProject(location.hash.slice(1));
})();
