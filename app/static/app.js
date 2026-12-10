"use strict";

const $ = (id) => document.getElementById(id);
const state = {
  config: null, classes: [], models: [], projectId: null, project: null, runId: null,
  comparisonId: null, viewMode: "full", timer: null,
};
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
  hideComparison();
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
  renderComparisons();
  const jobs = [...project.runs, ...project.comparisons];
  if (jobs.some((j) => ACTIVE.includes(j.status))) schedule();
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
        el("button", { type: "button", textContent: "Compare models", onclick: () => {
          $("compare-image").value = image.id;
          $("compare-form").scrollIntoView({ behavior: "smooth", block: "center" });
        } }),
        el("button", { type: "button", textContent: "Segment", onclick: () => {
          $("run-image").value = image.id;
          $("run-form").scrollIntoView({ behavior: "smooth", block: "center" });
          $("run-class").focus();
        } }),
        el("button", { type: "button", className: "danger", textContent: "Delete",
          onclick: guard(() => deleteImage(image)) })));
  }));

  for (const select of [$("run-image"), $("compare-image")]) {
    const previous = select.value;
    select.replaceChildren(...images.map((i) =>
      el("option", { value: i.id, textContent: `${i.filename} (${formatGsd(i.info.gsd_x)})` })));
    if (images.some((i) => i.id === previous)) select.value = previous;
  }
  $("run-button").disabled = images.length === 0;
  $("compare-button").disabled = images.length === 0;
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

// --- GeoTIFFs already on the GPU server ---
async function listServerImages() {
  $("server-list-button").disabled = true;
  try {
    const images = await api("/server-images");
    $("server-images").replaceChildren(...images.map((i) =>
      el("option", { value: i.path, textContent: formatBytes(i.size) })));
    toast(images.length ? `${images.length} GeoTIFFs found. Click the path box to pick one.`
      : "No GeoTIFFs in the configured server folders.");
  } finally {
    $("server-list-button").disabled = false;
  }
}

async function importImage(event) {
  event.preventDefault();
  $("import-button").disabled = true;
  $("import-button").textContent = "Adding…";
  try {
    const image = await api(`/projects/${encodeURIComponent(state.projectId)}/images/import`,
      { json: { path: $("import-path").value } });
    $("import-path").value = "";
    await refresh();
    $("compare-image").value = image.id;
    $("run-image").value = image.id;
  } finally {
    $("import-button").disabled = false;
    $("import-button").textContent = "Add";
  }
}

// --- Model comparisons ---
const CLASS_NAMES = { building: "Building footprints", roads: "Roads", surface: "Paved / unpaved roads" };
const SURFACE_COLORS = { unpaved: "#d97706", paved: "#2563eb", unknown: "#9ca3af" };
const METRICS = {
  building: [["instance_f1", "Building F1"], ["instance_precision", "Precision"],
    ["instance_recall", "Recall"], ["pixel_iou", "Pixel IoU"]],
  roads: [["relaxed_f1", "Road F1"], ["relaxed_completeness", "Completeness"],
    ["relaxed_correctness", "Correctness"], ["pixel_iou", "Pixel IoU"]],
};
const chosenClasses = () =>
  [...document.querySelectorAll("#compare-form input[name=class]:checked")].map((i) => i.value);
const modelOf = (key) => state.models.find((m) => m.key === key);

function renderModelChoices() {
  const classes = chosenClasses();
  const previous = new Set([...document.querySelectorAll("#model-list input:checked")].map((i) => i.value));
  const first = $("model-list").childElementCount === 0;
  $("model-list").replaceChildren(...state.models.map((m) => {
    const wanted = classes.includes("surface") ? [...classes, "roads"] : classes;
    const useful = m.classes.some((c) => wanted.includes(c));
    const box = el("input", { type: "checkbox", value: m.key, disabled: !useful,
      checked: useful && ((first && !m.needs_training) || previous.has(m.key)) });
    if (m.needs_training) box.dataset.needsTraining = "1";
    const tags = m.classes.map((c) => el("span", { className: "tag",
      textContent: `${c} @ ${m.resolution_m[c]} m` }));
    return el("label", { className: useful ? "" : "unavailable", title: `${m.weights}\n${m.notes}` },
      box, el("span", {}, el("strong", { textContent: m.label }), " ", ...tags,
        ...(m.needs_training ? [el("span", { className: "tag", textContent: "train first" })] : []),
        el("small", { textContent: m.license })));
  }));
}

function useSamRoadPreset() {
  const model = state.models.find((m) => m.key === "sam_road_spacenet") ||
    state.models.find((m) => m.key === "sam_road_cityscale");
  if (!model) return toast("SAM-Road is not configured on this server.");
  document.querySelectorAll("#compare-form input[name=class]").forEach((box) => {
    box.checked = box.value === "roads" || box.value === "surface";
  });
  renderModelChoices();
  document.querySelectorAll("#model-list input").forEach((box) => {
    box.checked = box.value === model.key;
  });
  toast(`Preset selected: ${model.label} + SUSformer`);
}

async function startComparison(event) {
  event.preventDefault();
  const classes = chosenClasses();
  const models = [...document.querySelectorAll("#model-list input:checked")].map((i) => i.value);
  if (!classes.length) return toast("Choose at least one class.");
  if (!models.length) return toast("Choose at least one model.");
  $("compare-button").disabled = true;
  try {
    await api(`/projects/${encodeURIComponent(state.projectId)}/comparisons`, {
      json: { image_id: $("compare-image").value, classes, models,
        reference: $("compare-reference").value },
    });
    await refresh();
  } finally {
    $("compare-button").disabled = !state.project?.images.length;
  }
}

function comparisonStatus(job) {
  if (job.status === "queued") return "queued (waits for other GPU jobs)";
  if (job.status !== "running") return job.status;
  if (!job.steps_total) return "running: starting…";
  const n = job.models.length;  // the last step writes the final pictures, after every model
  return `running: ${job.stage} (${Math.min(job.steps_done, n)} of ${n} models finished)`;
}

const finishedModels = (job) => Object.keys(job.result?.partial || {});
const hasPartial = (job) => job.status !== "completed" && !!job.files && finishedModels(job).length > 0;

function bestOf(job, cls) {
  const block = job.result?.summary?.[cls];
  return job.result?.scored && block?.ranking.length ? block.ranking[0] : null;
}

function renderComparisons(refreshViewer = true) {
  const jobs = [...state.project.comparisons].reverse();
  if (state.comparisonId && !jobs.some((j) => j.id === state.comparisonId)) hideComparison();
  $("no-comparisons").hidden = jobs.length > 0;
  $("comparison-table").hidden = jobs.length === 0;
  $("comparison-table").tBodies[0].replaceChildren(...jobs.map((job) => {
    const status = el("td", {}, el("div", { className: `status ${job.status}`, textContent: comparisonStatus(job) }));
    if (job.status === "running" && job.steps_total) {
      status.append(el("progress", { max: job.steps_total, value: job.steps_done }));
    }
    if (hasPartial(job)) {
      status.append(el("div", { className: "muted",
        textContent: `${finishedModels(job).length} of ${job.models.length} models finished: results ready to view` }));
    }
    if (job.error) status.append(el("div", { className: "error", textContent: job.error }));
    if (job.status === "completed") {
      for (const cls of job.classes) {
        const best = bestOf(job, cls);
        if (best) status.append(el("div", { className: "muted",
          textContent: `best ${cls}: ${best.model}` }));
      }
    }
    const actions = el("div", { className: "actions" });
    if (job.status === "completed") {
      actions.append(el("button", { type: "button", textContent: "View", onclick: () => showComparison(job) }));
    } else if (hasPartial(job)) {
      actions.append(el("button", { type: "button", textContent: "View so far", onclick: () => showPartial(job) }));
    }
    if (!ACTIVE.includes(job.status)) {
      actions.append(el("button", { type: "button", className: "danger", textContent: "Delete",
        onclick: guard(async () => {
          if (await remove(`/comparisons/${encodeURIComponent(job.id)}`, "Delete this comparison and its files?")) {
            await refresh();
          }
        }) }));
    }
    return el("tr", { className: job.id === state.comparisonId ? "selected" : "" },
      el("td", { className: "name", textContent: imageName(job.image_id) }),
      el("td", { textContent: job.classes.join(", ") }),
      el("td", { textContent: `${job.models.length}: ${job.models.join(", ")}` }),
      status, el("td", {}, actions));
  }));
  if (!refreshViewer || !state.comparisonId || state.viewMode !== "partial") return;
  const open = jobs.find((j) => j.id === state.comparisonId);
  if (open?.status === "completed") showComparison(open, false); // it finished: show everything
  else if (open && hasPartial(open)) showPartial(open, false);
}

function hideComparison() {
  state.comparisonId = null;
  state.viewMode = "full";
  $("comparison-viewer").hidden = true;
  $("comparison-body").replaceChildren();
}

const pct = (v) => (v === undefined || v === null ? "—" : v.toFixed(3));

function countsText(job, model, cls) {
  const c = job.result.feature_counts.find((f) => f.model === model && f.class === cls);
  if (!c) return "";
  return cls === "building" ? `${c.buildings} buildings, ${Math.round(c.building_area_m2).toLocaleString()} m²`
    : `${c.road_lines} road lines, ${c.road_length_km} km`;
}

function rankingTable(job, cls) {
  const block = job.result.summary[cls];
  const metrics = METRICS[cls];
  const head = ["", "Model", "Threshold", ...metrics.map((m) => m[1]), "Seconds per km²", "GPU memory"];
  return el("div", { className: "scroll" }, el("table", {},
    el("thead", {}, el("tr", {}, ...head.map((h) => el("th", { textContent: h })))),
    el("tbody", {}, ...block.ranking.map((r, i) => el("tr", { className: i === 0 ? "best" : "" },
      el("td", {}, i === 0 ? el("span", { className: "best-label", textContent: "Best" }) : `${i + 1}`),
      el("td", { title: modelOf(r.model)?.license || "" }, el("strong", { textContent: r.model }),
        el("div", { className: "muted", textContent: r.label })),
      el("td", { textContent: r.threshold.toFixed(2) }),
      ...metrics.map(([key]) => el("td", { textContent: pct(r[key]) })),
      el("td", { textContent: r.seconds_per_km2 ?? "—" }),
      el("td", { textContent: r.peak_vram_gb ? `${r.peak_vram_gb} GB` : "—" }))))));
}

function legend() {
  return el("div", { className: "legend" },
    ...[["unpaved", "Unpaved"], ["paved", "Paved"], ["unknown", "Unknown (no clear imagery)"]].map(
      ([key, label]) => el("span", {}, el("i", { style: `background:${SURFACE_COLORS[key]}` }), label)));
}

function surfaceStats(job, model) {
  const r = job.result;
  return job.status === "completed" ? r.surface?.find((x) => x.model === model) : r.partial?.[model]?.surface;
}

function surfaceText(stats) {
  return `unpaved ${stats.unpaved_km} km · paved ${stats.paved_km} km` +
    (stats.unknown_km ? ` · unknown ${stats.unknown_km} km` : "") + ` · ${stats.surface_lines} road lines`;
}

function surfaceSection(job, models) {
  const out = [el("h4", { textContent: CLASS_NAMES.surface }), legend()];
  const cards = [], r = job.result;
  const error = job.status === "completed" ? r.surface_error
    : models.map((m) => r.partial?.[m]?.surface_error).find(Boolean);
  for (const model of models) {
    const overlay = job.files[`${model}/surface/overlay`], stats = surfaceStats(job, model);
    if (!overlay || !stats) continue;
    cards.push(el("div", { className: "card" },
      el("img", { src: overlay, alt: `${model} paved and unpaved`, loading: "lazy", onclick: () => open(overlay) }),
      el("div", { className: "caption" }, el("strong", { textContent: model }),
        el("div", { className: "muted", textContent: modelOf(model)?.label || "" }),
        el("div", { textContent: surfaceText(stats) }),
        ...(job.files[`${model}/surface/gpkg`] ? [el("a", { href: job.files[`${model}/surface/gpkg`], download: "",
          textContent: "Download for QGIS (GeoPackage, opens coloured)" }), el("br")] : []),
        el("a", { href: job.files[`${model}/surface/geojson`], download: "", textContent: "Download GeoJSON" }))));
  }
  if (error) out.push(el("p", { className: "error", textContent: `Paved / unpaved labelling failed: ${error}` }));
  else out.push(el("p", { className: "note", textContent:
    "SUSformer looks at 15 m patches along each road line and labels it. It only labels the lines a road " +
    "model found: a line over a field is still labelled. The GeoPackage opens in QGIS already coloured " +
    "(brown unpaved, blue paved, grey unknown). QGIS ignores colours in a GeoJSON: for that file use " +
    "Symbology, Categorized, field surface." }));
  if (cards.length) out.push(el("div", { className: "gallery" }, ...cards));
  return out;
}

function combinedBuildingsSection(job) {
  const r = job.result, c = r.combined_buildings?.[0], title = "Combined buildings (3 models)";
  if (r.combined_buildings_error) return [el("h4", { textContent: title }),
    el("p", { className: "error", textContent: `Combining the building models failed: ${r.combined_buildings_error}` })];
  if (r.combined_buildings_note) return [el("h4", { textContent: title }),
    el("p", { className: "note", textContent: r.combined_buildings_note })];
  if (!c || !job.files["combined/building/overlay"]) return [];
  const sc = c.score, overlay = job.files["combined/building/overlay"], by = c.clusters_by_agreement || {};
  const links = [el("a", { href: job.files["combined/building/geojson"], download: "", textContent: "Download combined GeoJSON" }),
    el("br"), el("a", { href: job.files["combined/building/gpkg"], download: "",
      textContent: "Download combined GeoPackage (opens coloured in QGIS)" })];
  const card = el("div", { className: "card best" },
    el("img", { src: overlay, alt: "Combined buildings", loading: "lazy", onclick: () => open(overlay) }),
    el("div", { className: "caption" }, el("strong", { textContent: "Combined" }),
      el("div", { textContent: `${c.buildings} buildings · drawn by all 3 models ${by[3] || 0} (yellow) · by 2 models ${by[2] || 0} (blue)` }),
      sc ? el("div", { textContent: `instance_f1 ${pct(sc.instance_f1)} · precision ${pct(sc.instance_precision)} · recall ${pct(sc.instance_recall)}` }) : null,
      ...links));
  return [el("h4", { textContent: title }),
    el("p", { className: "note", textContent:
      `Models: ${c.models.join(", ")}. A building is kept when at least ${c.min_agree} of them drew it ` +
      `(${c.dropped} drawn by only one model were left out; most of those were paths, cars, pits or water). ` +
      "Each footprint has models_agree, found_by and shape_from properties." }),
    el("div", { className: "gallery" }, card)];
}

function combinedSection(job) {
  const r = job.result, c = r.combined?.[0];
  if (r.combined_error) return [el("h4", { textContent: "Combined roads (all models)" }),
    el("p", { className: "error", textContent: `Combining the road models failed: ${r.combined_error}` })];
  if (!c || !job.files["combined/roads/overlay"]) return [];
  const sc = c.score, overlay = job.files["combined/roads/overlay"];
  const links = [el("a", { href: job.files["combined/roads/geojson"], download: "", textContent: "Download combined GeoJSON" })];
  if (job.files["combined/surface/gpkg"]) links.push(el("br"),
    el("a", { href: job.files["combined/surface/gpkg"], download: "", textContent: "Download combined paved / unpaved (GeoPackage, opens coloured)" }));
  const cards = [el("div", { className: "card best" },
    el("img", { src: overlay, alt: "Combined roads", loading: "lazy", onclick: () => open(overlay) }),
    el("div", { className: "caption" }, el("strong", { textContent: "Combined" }),
      el("div", { textContent: `${c.road_length_km} km · ${c.base_km} km from ${c.base} (yellow) · ${c.added_km} km added (blue)` }),
      sc ? el("div", { textContent: `relaxed_f1 ${pct(sc.relaxed_f1)} · completeness ${pct(sc.relaxed_completeness)} · correctness ${pct(sc.relaxed_correctness)}` }) : null,
      ...links))];
  const so = job.files["combined/surface/overlay"];
  if (so) cards.push(el("div", { className: "card" },
    el("img", { src: so, alt: "Combined paved and unpaved", loading: "lazy", onclick: () => open(so) }),
    el("div", { className: "caption" }, el("strong", { textContent: "Combined, paved / unpaved" }),
      c.surface ? el("div", { textContent: surfaceText(c.surface) }) : null)));
  const notes = [`Rule: ${c.rule}.`];
  if (c.excluded?.length) notes.push(`Not used: ${c.excluded.join(", ")} (its lines are rarely confirmed by other models).`);
  notes.push("Every line has a property from (the base model, or added) and models_agree (how many models found it). " +
    "Road seen by a single model is left out unless it is the base model's.");
  return [el("h4", { textContent: "Combined roads (all models)" }),
    el("p", { className: "note", textContent: notes.join(" ") }), el("div", { className: "gallery" }, ...cards)];
}

function partialCounts(stats) {
  if (!stats) return "";
  return stats.buildings !== undefined
    ? `${stats.buildings} buildings, ${Math.round(stats.building_area_m2).toLocaleString()} m²`
    : `${stats.road_lines} road lines, ${stats.road_length_km} km`;
}

function showPartial(job, scroll = true) {
  state.comparisonId = job.id;
  state.viewMode = "partial";
  const partial = job.result.partial, done = finishedModels(job);
  $("comparison-title").textContent = `Results so far · ${imageName(job.image_id)}`;
  $("comparison-report").hidden = true;
  const body = [el("p", { className: job.status === "running" ? "note" : "error", textContent:
    job.status === "running"
      ? `Still running (${job.stage}). Each model appears here as soon as it finishes; scores and the ` +
        `ranking come at the end. This page updates by itself.`
      : `The comparison stopped (${job.error || job.status}), but these models finished first.` })];
  for (const cls of job.classes.filter((c) => c !== "surface")) {
    const models = done.filter((m) => modelOf(m)?.classes.includes(cls));
    if (!models.length) continue;
    body.push(el("h4", { textContent: CLASS_NAMES[cls] || cls }));
    const cards = [el("div", { className: "card" },
      el("img", { src: job.files.image, alt: "Image", loading: "lazy", onclick: () => open(job.files.image) }),
      el("div", { className: "caption" }, el("strong", { textContent: "Original image" })))];
    for (const model of models) {
      const overlay = job.files[`${model}/${cls}/overlay`], c = partial[model].classes?.[cls];
      if (!overlay || !c) continue;
      cards.push(el("div", { className: "card" },
        el("img", { src: overlay, alt: `${model} ${cls}`, loading: "lazy", onclick: () => open(overlay) }),
        el("div", { className: "caption" }, el("strong", { textContent: model }),
          el("div", { className: "muted", textContent: modelOf(model)?.label || "" }),
          el("div", { textContent: [`${partial[model].seconds}s on the GPU`, `threshold ${c.threshold}`, partialCounts(c)].join(" · ") }),
          el("a", { href: job.files[`${model}/${cls}/geojson`], download: "", textContent: "Download GeoJSON" }))));
    }
    body.push(el("div", { className: "gallery" }, ...cards));
  }
  if (job.classes.includes("surface")) body.push(...surfaceSection(job, done));
  const failed = job.result.failed || [];
  if (failed.length) {
    body.push(el("h4", { textContent: "Failed" }),
      el("ul", {}, ...failed.map((m) => el("li", { className: "error", textContent: m }))));
  }
  $("comparison-body").replaceChildren(...body);
  $("comparison-viewer").hidden = false;
  renderComparisons(false);
  if (scroll) $("comparison-viewer").scrollIntoView({ behavior: "smooth" });
}

function showComparison(job, scroll = true) {
  state.comparisonId = job.id;
  state.viewMode = "full";
  $("comparison-report").hidden = false;
  const result = job.result;
  $("comparison-title").textContent = `Model comparison · ${imageName(job.image_id)}`;
  $("comparison-report").href = job.files.report;
  const body = [];
  if (!result.scored && !result.notes?.length) {
    body.push(el("p", { className: "note", textContent: job.reference === "osm"
      ? "OpenStreetMap had no usable data for this area, so nothing could be scored. Compare the pictures."
      : "No reference was used, so nothing is scored. Compare the pictures." }));
  } else if (result.scored) {
    body.push(el("p", { className: "note", textContent:
      "Scores compare each model with OpenStreetMap. OSM can be incomplete or shifted from the image, " +
      "which lowers every model's score, so use the ranking to compare models, not as absolute accuracy. " +
      "Each model's threshold was picked on this image." }));
  }
  for (const cls of job.classes) {
    if (cls === "surface") {
      body.push(...surfaceSection(job, job.models));
      continue;
    }
    body.push(el("h4", { textContent: CLASS_NAMES[cls] || cls }));
    for (const n of (result.notes || []).filter((n) => n.class === cls)) {
      body.push(el("p", { className: "error", textContent: `${n.text} Compare the pictures instead.` }));
    }
    if (result.scored && result.summary[cls]?.ranking.length) body.push(rankingTable(job, cls));
    const best = bestOf(job, cls);
    const metric = result.summary[cls]?.primary_metric;
    const cards = [el("div", { className: "card" },
      el("img", { src: job.files.image, alt: "Image", loading: "lazy", onclick: () => open(job.files.image) }),
      el("div", { className: "caption" }, el("strong", { textContent: "Original image" })))];
    const ranked = result.scored ? result.summary[cls].ranking.map((r) => r.model) : [];
    const order = [...ranked, ...job.models.filter((m) => !ranked.includes(m))];
    for (const model of order) {
      const overlay = job.files[`${model}/${cls}/overlay`];
      if (!overlay) continue;
      const row = result.summary[cls]?.ranking.find((r) => r.model === model);
      const threshold = result.thresholds?.[`${model}/${cls}`];
      const caption = el("div", { className: "caption" },
        el("strong", { textContent: model }), best?.model === model ? el("span", { className: "best-label", textContent: "  Best" }) : null,
        el("div", { className: "muted", textContent: modelOf(model)?.label || "" }),
        el("div", { textContent: [row ? `${metric} ${pct(row[metric])}` : null,
          threshold !== undefined ? `threshold ${threshold}` : null, countsText(job, model, cls)]
          .filter(Boolean).join(" · ") }),
        el("a", { href: job.files[`${model}/${cls}/geojson`], download: "", textContent: "Download GeoJSON" }));
      cards.push(el("div", { className: `card${best?.model === model ? " best" : ""}` },
        el("img", { src: overlay, alt: `${model} ${cls}`, loading: "lazy", onclick: () => open(overlay) }),
        caption));
    }
    body.push(el("div", { className: "gallery" }, ...cards));
    if (cls === "roads") body.push(...combinedSection(job));
    if (cls === "building") body.push(...combinedBuildingsSection(job));
  }
  if (result.failures.length) {
    body.push(el("h4", { textContent: "Failed" }),
      el("ul", {}, ...result.failures.map((f) => el("li", { className: "error", textContent: f }))),
      el("p", { className: "note", textContent: "Details are in data/compare.log." }));
  }
  $("comparison-body").replaceChildren(...body);
  $("comparison-viewer").hidden = false;
  renderComparisons(false);
  if (scroll) $("comparison-viewer").scrollIntoView({ behavior: "smooth" });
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
  $("import-form").onsubmit = guard(importImage);
  $("server-list-button").onclick = guard(listServerImages);
  $("compare-form").onsubmit = guard(startComparison);
  for (const box of document.querySelectorAll("#compare-form input[name=class]")) {
    box.onchange = renderModelChoices;
  }
  const setAll = (on) => document.querySelectorAll("#model-list input:not(:disabled)")
    .forEach((i) => (i.checked = on && !i.dataset.needsTraining));
  $("models-all").onclick = () => setAll(true);
  $("models-none").onclick = () => setAll(false);
  $("sam-road-preset").onclick = useSamRoadPreset;
  $("comparison-close").onclick = () => { hideComparison(); renderComparisons(); };
  $("metadata-close").onclick = () => $("metadata-dialog").close();
  window.onhashchange = guard(() => openProject(location.hash.slice(1)));
}

guard(async () => {
  [state.config, state.classes, state.models] =
    await Promise.all([api("/config"), api("/classes"), api("/models")]);
  $("project-name").maxLength = state.config.max_name_length;
  $("file-input").accept = state.config.allowed_extensions.join(",");
  Object.assign($("run-confidence"), {
    min: state.config.min_confidence, max: state.config.max_confidence,
  });
  $("run-class").replaceChildren(...state.classes.map((c) =>
    el("option", { value: c.key, textContent: c.label })));
  resetConfidence();
  renderModelChoices();
  bind();
  await openProject(location.hash.slice(1));
})();
