"use strict";

const pages = {
  overview: "Overview", analysis: "Audio Analysis", comparison: "Model Comparison",
  benchmarks: "Dataset Benchmarks", analytics: "Research Analytics", experiments: "Experiments",
  architecture: "Model Architecture", demo: "Demo Mode"
};
const models = ["B0", "M1", "M2"];
const page = document.querySelector("#page");
const state = {data: null, error: "", dataset: "", model: "B0", stage: 0,
  file: null, url: "", result: null, busy: false, notice: "", invalid: false, multiWindow: false};

const esc = value => String(value ?? "").replace(/[&<>"']/g, character =>
  ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"})[character]);
const number = value => Number.isFinite(value) ? value.toLocaleString("en-US") : "Unavailable";
const pct = value => Number.isFinite(value) ? (100 * value).toFixed(2) + "%" : "Unavailable";
const decimal = value => Number.isFinite(value) ? value.toFixed(4) : "Unavailable";
const intro = (title, description) => `<section class="intro"><h1>${title}</h1><p>${description}</p></section>`;
const eer = metric => metric?.official_2019_eer_bona_logit ?? metric?.eer;
const selected = () => state.data?.datasets.find(dataset => dataset.id === state.dataset) ?? state.data?.datasets[0];
const modelCaption = {B0:"Original AASIST", M1:"Modified AASIST", M2:"Adaptive fusion"};

function modelPanel(id) {
  const info = state.data?.models?.[id];
  const meta = info?.metadata;
  const run = state.data?.experiments?.training_runs?.[id];
  const status = meta ? "Live detector" : "Unavailable";
  const size = Number.isFinite(info?.size_bytes) ? `${(info.size_bytes / 1024 ** 2).toFixed(2)} MiB checkpoint` : "";
  return `<article class="panel"><div class="panel-head"><h3>${id} <span class="muted">${modelCaption[id]}</span></h3>
    <span class="tag ${meta || run ? "" : "pending"}">${status}</span></div>
    <p>${meta || run ? `${number((meta ?? run).parameters)} trainable parameters · seed ${number((meta ?? run).seed)}` :
      "No verified checkpoint or benchmark result."}${size ? `<br>${size}` : ""}</p>
    ${id === "M2" && run ? '<small class="source">Learned branch weights · uncalibrated score.</small>' : ""}</article>`;
}

function benchmarkCard(dataset) {
  const first = dataset.models.B0;
  return `<article class="panel"><div class="panel-head"><h3>${esc(dataset.name)}</h3>
    <span class="muted">${number(first?.n_trials)} trials</span></div>
    <div class="muted">Equal error rate · lower is better</div>
    ${["B0", "M1"].map(id => {
      const value = eer(dataset.models[id]);
      const width = Number.isFinite(value) ? Math.max(0, Math.min(100, value * 100)) : 0;
      return `<div class="metric"><b>${id}</b><span class="track" aria-hidden="true"><i style="width:${width}%"></i></span><strong>${pct(value)}</strong></div>`;
    }).join("")}</article>`;
}

function heroChart() {
  const datasets = state.data?.datasets ?? [];
  const dots = [];
  const series = ["B0", "M1"].map((id, index) => {
    const color = index ? "#087a75" : "#225bc1";
    const points = datasets.map((dataset, j) => {
      const value = eer(dataset.models[id]);
      if (!Number.isFinite(value)) return null;
      const x = 61 + 231 * j;
      const y = 120 - value * 180;
      dots.push(`<circle cx="${x}" cy="${y}" r="5" fill="${color}" stroke="white" stroke-width="2"><title>${id} ${pct(value)}</title></circle>`);
      return `${x},${y}`;
    }).filter(Boolean);
    return `<polyline points="${points.join(" ")}" stroke="${color}" stroke-width="3.5" fill="none"/>`;
  });
  if (!datasets.length) return "";
  return `<figure class="chart"><svg viewBox="0 0 350 150" role="img" aria-label="Equal error rate across the historical benchmark datasets">
  ${[0,.1,.2,.3,.4,.5,.6].map(n => `<path d="M40 ${120-n*180}H310" stroke="#c1d3ec"/><text x="32" y="${123-n*180}" text-anchor="end" font-size="10" fill="#496484">${n*100|0}%</text>`).join("")}
  ${series.join("")}${dots.join("")}
  <text x="61" y="141" text-anchor="middle" font-size="11" fill="#334e70">ASVspoof 2019</text>
  <text x="292" y="141" text-anchor="middle" font-size="11" fill="#334e70">In-the-Wild</text>
  </svg><figcaption><span style="color:#225bc1">● B0</span> &nbsp; <span style="color:#087a75">● M1</span></figcaption></figure>`;
}

function overview() {
  return `<section class="hero"><div><h1>Audio deepfake<br>detection</h1>
    <p>Compare three scratch-trained AASIST variants and examine how detection changes between benchmark and real-world speech.</p>
    <a class="button" href="#analysis">Analyze audio</a></div>${heroChart()}</section>
    <h2>Historical benchmark results</h2><div class="grid">${(state.data?.datasets ?? []).map(benchmarkCard).join("")}</div>
    <h2>Model registry</h2><div class="grid three">${models.map(modelPanel).join("")}</div>
    <div class="panel"><h2>Research contribution</h2><p>B0 and M1 share the same parameter count. M1 averages its two graph branch readouts, isolating a change in fusion. The single-seed comparison showed lower EER on ASVspoof 2019 LA and higher EER on In-the-Wild.</p></div>`;
}

function selector(includeModel = false) {
  return `<div class="controls"><label>Dataset <select id="dataset">${(state.data?.datasets ?? []).map(dataset =>
    `<option value="${esc(dataset.id)}" ${selected()?.id === dataset.id ? "selected" : ""}>${esc(dataset.name)}</option>`).join("")}</select></label>
    ${includeModel ? `<label>Model <select id="model">${["B0","M1"].map(id => `<option ${state.model === id ? "selected" : ""}>${id}</option>`).join("")}</select></label>` : ""}</div>`;
}

const benchmarkMetrics = [
  ["Trials", "n_trials", number], ["Bona fide trials", "n_bonafide", number], ["Spoof trials", "n_spoof", number],
  ["EER", eer, pct], ["Official min t-DCF", "official_2019_min_tDCF", decimal],
  ["Accuracy", "binary.accuracy", pct], ["Balanced accuracy", "binary.balanced_accuracy", pct],
  ["Precision", "binary.precision", pct], ["Recall", "binary.recall", pct], ["F1-score", "binary.f1", pct],
  ["False-positive rate", "binary.fpr", pct], ["False-negative rate", "binary.fnr", pct],
  ["ROC-AUC", "roc_auc", decimal], ["PR-AUC", "pr_auc", decimal],
  ["minDCF", "mindcf", decimal], ["actDCF", "actdcf", decimal], ["Expected calibration error", "ece", pct],
  ["Brier score", "brier", decimal]
];

function benchmarks() {
  const dataset = selected();
  return `${intro("Dataset benchmarks", "Inspect saved metrics for the historical test splits. ASVspoof 2019 LA development data supported model selection and calibration. These test results informed the V2 research direction.")}
    ${dataset ? `${selector()}<article class="panel"><h2>${esc(dataset.name)}</h2>
    <p>Historical B0 and M1 results. <a href="#experiments">Compare M2 on ASVspoof 5</a> · Test split${typeof dataset.split === "object" && dataset.split?.name ? ` · ${esc(dataset.split.name)}` : ""}. ASVspoof 2019 LA training data was used to train B0 and M1.</p>
    <div class="scroll"><table><thead><tr><th scope="col">Metric</th><th scope="col">B0</th><th scope="col">M1</th></tr></thead><tbody>
    ${benchmarkMetrics.map(([label,key,format]) => `<tr><th scope="row">${label}</th>${["B0","M1"].map(id => {
      const metric = dataset.models[id];
      const value = typeof key === "function" ? key(metric) : key.split(".").reduce((obj, part) => obj?.[part], metric);
      return `<td>${format(value)}</td>`;
    }).join("")}</tr>`).join("")}</tbody></table></div>
    <small class="source">Official EER and min t-DCF use the official ASVspoof 2019 protocol where available. Other operating-point metrics follow the saved report.</small></article>` : ""}`;
}

function plot(title, path) {
  return `<article class="panel"><h3>${title}</h3>${path ?
    `<img class="fig" src="${esc(path)}" alt="${title}" loading="lazy">` : "<p>Saved figure unavailable.</p>"}</article>`;
}

function analytics() {
  const dataset = selected();
  const graphs = dataset?.graphs?.[state.model];
  return `${intro("Research analytics", "Explore the saved decision, ranking and calibration plots for each evaluated checkpoint.")}
    ${dataset ? selector(true) : ""}<div class="grid">${plot("ROC curve",graphs?.roc_curve)}
    ${plot("Confusion matrix",graphs?.confusion_matrix)}${plot("Precision-recall curve",graphs?.pr_curve)}
    ${plot("Calibration reliability",graphs?.reliability_diagram)}${plot("Training loss",state.data?.training_graph)}
    ${plot("Score distribution",graphs?.score_distribution)}</div>
    <h2>Cross-dataset generalization</h2><div class="grid">${(state.data?.datasets ?? []).map(benchmarkCard).join("")}</div>
    <article class="panel"><h2>Failure analysis</h2><p>Both models achieved higher EER on In-the-Wild than on ASVspoof 2019. Generator differences, recording conditions and dataset diversity are plausible contributors. The saved comparison changes these factors together, so it cannot measure their individual effects.</p></article>`;
}

const stages = [
  ["Preprocess", "Decode local audio, convert to mono and resample to 16 kHz. The inference backend selects the analyzed windows."],
  ["Features", "A learned raw-waveform front end and residual encoder produce a feature map for spectral and temporal graphs."],
  ["Graph attention", "Spectral and temporal graph representations pass through heterogeneous graph attention and parallel readout branches."],
  ["Fusion", "B0 takes the elementwise maximum of graph branch outputs. M1 averages the branch readouts. M2 learns input-dependent branch weights."],
  ["Classify", "The readout feeds a bona fide versus spoof classification head. The inference policy can return an uncertain decision."]
];

function architecture() {
  return `${intro("Model architecture", "Select a stage to inspect the shared AASIST pipeline and the branch fusion modification.")}
    <div class="stack"><div class="stage" id="stage"><div class="flow">${stages.map(([name], i) =>
      `<button type="button" data-stage="${i}" aria-pressed="${state.stage === i}">${name}</button>`).join("")}</div></div>
    <article class="panel" id="stage-info" aria-live="polite">${stageInfo()}</article>
    <div class="grid three"><article class="panel"><h3>B0 · Original AASIST</h3><p>Uses elementwise maximum over the magnitudes of two graph branches.</p></article>
    <article class="panel"><h3>M1 · Modified AASIST</h3><p>Replaces that branch merge with equal averaging and preserves the parameter count.</p></article>
    <article class="panel"><h3>M2 · Adaptive fusion</h3><p>Uses learned, input-dependent branch weights. Open Experiments for its checkpoint and labeled evaluation results.</p></article></div></div>`;
}

function stageInfo() {
  return `<h2>${stages[state.stage][0]}</h2><p>${stages[state.stage][1]}</p>`;
}

function predictionPanel(id, predictions) {
  const prediction = predictions?.find(item => item.model === id);
  const result = prediction?.label ?? (predictions ? "Prediction unavailable" : "Awaiting analysis");
  const latency = Number.isFinite(prediction?.inference_ms) ? `<p>${prediction.inference_ms.toFixed(1)} ms model inference</p>` : "";
  const reference = Number.isFinite(prediction?.reference_p_ai) ?
    `<p>Reference P(AI) ${pct(prediction.reference_p_ai)} · ASVspoof 2019 LA development calibration at a 50:50 prior</p>` : "";
  const confidence = Number.isFinite(prediction?.confidence) ?
    `<p>Calibrated confidence ${pct(prediction.confidence)}</p>` : "";
  return `<article class="panel"><div class="panel-head"><h3>${id}</h3><span class="muted">${modelCaption[id]}</span></div>
    <p><strong>${esc(prediction?.error ?? result)}</strong></p>${latency}${confidence}${reference}
    ${id === "M2" && Number.isFinite(prediction?.score) ? prediction.label === "Uncertain" ?
      "<p>Too little active audio for a decision.</p>" :
      `<p>Raw score <strong>${decimal(prediction.score)}</strong> · Zero or higher suggests AI. This score is uncalibrated. M2 flagged 52 of 64 human clips as AI in the ASVspoof 5 pilot.</p>` : ""}</article>`;
}

function comparison() {
  const results = state.result?.predictions;
  return `${intro("Model comparison", "Compare the detector decisions for the same recording and the historical error rates for each model.")}
    <div class="controls"><a class="button" href="#analysis">${results ? "Analyze another file" : "Analyze audio"}</a>
    ${results ? `<span class="muted">${esc(state.file?.name)}</span>` : ""}</div>
    <div class="grid three">${models.map(id => predictionPanel(id,results)).join("")}</div>
    ${(state.data?.experiments?.external_runs ?? []).filter(d => d.id === "asv5-four").map(d =>
      `<h2>ASVspoof 5 · 128 labeled clips</h2>${evaluationComparison(d)}<a href="#experiments">Explore curves and class metrics</a>`).join("")}
    <h2>Cross-dataset results</h2><div class="grid">${(state.data?.datasets ?? []).map(benchmarkCard).join("")}</div>
    <p>M1 had the lower official EER on ASVspoof 2019 LA. B0 had the lower EER on In-the-Wild.</p>`;
}

function multiWindowResult(experimental) {
  if (!experimental) return "";
  if (experimental.status === "insufficient_signal") return `<article class="panel">
    <h3>Experimental M1 multi-window result</h3><p>None of the selected windows passed the active-signal check.</p></article>`;
  return `<article class="panel"><h3>Experimental M1 multi-window result</h3>
    <p>Aggregate raw spoof margin <strong>${decimal(experimental.ai_margin)}</strong>
    ${Number.isFinite(experimental.inference_ms) ? `· ${experimental.inference_ms.toFixed(1)} ms model inference` : ""}</p>
    <p>This raw score has no validated decision threshold.</p>
    <div class="scroll"><table><thead><tr><th scope="col">Window</th><th scope="col">Recording offset</th><th scope="col">Raw spoof margin</th></tr></thead>
    <tbody>${(experimental.windows ?? []).map((window,index) => `<tr><th scope="row">${index + 1}</th>
      <td>${window.start_seconds.toFixed(2)}–${window.end_seconds.toFixed(2)} s</td><td>${decimal(window.ai_margin)}</td></tr>`).join("")}</tbody></table></div></article>`;
}

function audioResults(demo) {
  if (!state.result) return "";
  const result = state.result;
  const primary = result.predictions?.find(item => item.model === "B0");
  const technical = `<div class="stack">
    <div class="visual"><canvas id="waveform" width="920" height="92" aria-label="Waveform with analyzed windows highlighted"></canvas><i class="playhead" id="playhead"></i></div>
    <div class="visual"><canvas id="spectrogram" width="920" height="150" aria-label="Spectrogram with time increasing to the right and frequency increasing upward"></canvas></div>
    <p class="muted">${result.duration_seconds?.toFixed(2)} s recording · ${number(result.sample_rate)} Hz · ${Number.isFinite(result.analysis_ms) ? result.analysis_ms.toFixed(1) + " ms total analysis" : ""}</p>
    <div><h3>Analyzed regions</h3><p>${(result.regions ?? []).map(region => `${region.start_seconds.toFixed(2)}–${region.end_seconds.toFixed(2)} s`).join(" · ") || "Unavailable"}</p></div>
    ${result.repeated_pad ? "<p class=muted>Short input was repeated to fill the model window.</p>" : ""}<h3>Model decisions</h3><div class="grid three">${models.map(id => predictionPanel(id,result.predictions)).join("")}</div>
    ${multiWindowResult(result.experimental_m1)}
  </div>`;
  return demo ? `<article class="panel"><span class="tag">B0 · Original AASIST</span><h2 class="demo-result">${esc(primary?.label ?? "Result unavailable")}</h2>
    <details><summary>Technical details</summary>${technical}</details></article>` : technical;
}

function analysis(demo) {
  return `<div class="${demo ? "demo" : ""}">${intro(demo ? "Detector demo" : "Audio analysis", demo ?
    "Upload a recording, run the detector and view the decision." :
    "Inspect the recording, see which windows were analyzed and compare detector decisions.")}
    <div class="stack"><article class="panel stack"><div class="drop" id="drop"><h2>Upload a recording</h2>
    <p>Drag a WAV, FLAC or MP3 file here, or choose one from your device.</p>
    <input id="file" type="file" aria-label="Choose an audio recording" accept=".wav,.flac,.mp3,audio/wav,audio/flac,audio/mpeg" ${state.busy ? "disabled" : ""}></div>
    ${state.file ? `<h3>${esc(state.file.name)}</h3><audio controls preload="metadata" id="audio" src="${esc(state.url)}"></audio>` : ""}
    <div class="controls"><button type="button" id="analyze" ${!state.file || state.busy ? "disabled" : ""}>${state.busy ? "Analyzing…" : "Analyze audio"}</button>
    ${demo ? "" : `<label class="muted experiment-option"><input id="multi-window" type="checkbox" ${state.multiWindow ? "checked" : ""} ${state.busy ? "disabled" : ""}>Include experimental M1 multi-window scores</label>`}
    <span class="status ${state.invalid ? "error" : ""} ${state.busy ? "scanning" : ""}" id="status" role="status">${esc(state.notice)}</span></div>
    </article>${audioResults(demo)}</div></div>`;
}

function route() {
  const slug = location.hash.slice(1);
  return Object.hasOwn(pages, slug) ? slug : "overview";
}

function render(keepPlayback = false) {
  const slug = route();
  const playing = document.querySelector("#audio");
  const playbackTime = keepPlayback && playing?.getAttribute("src") === state.url ? playing.currentTime : 0;
  document.querySelector("#current").textContent = pages[slug];
  document.querySelectorAll("nav a").forEach(anchor => {
    anchor.removeAttribute("aria-current");
    if (anchor.hash === "#" + slug) anchor.setAttribute("aria-current", "page");
  });
  const views = {overview, analysis: () => analysis(false), comparison, benchmarks, analytics, experiments, architecture, demo: () => analysis(true)};
  const needsData = ["overview","comparison","benchmarks","analytics","experiments"].includes(slug);
  const dataNotice = state.error || "Loading saved benchmark artifacts…";
  page.innerHTML = (needsData && !state.data ? `<p role="status">${esc(dataNotice)}</p>` : "") + views[slug]();
  document.querySelector("#dataset")?.addEventListener("change", event => {state.dataset = event.target.value; render(); document.querySelector("#dataset")?.focus();});
  document.querySelector("#model")?.addEventListener("change", event => {state.model = event.target.value; render(); document.querySelector("#model")?.focus();});
  bindUpload(playbackTime || 0);
  bindScene();
  bindExperiments();
}

function bindScene() {
  const stage = document.querySelector("#stage");
  if (!stage) return;
  stage.querySelectorAll("button").forEach(button => button.addEventListener("click", () => {
    state.stage = Number(button.dataset.stage);
    stage.querySelectorAll("button").forEach(item => item.setAttribute("aria-pressed", item === button));
    document.querySelector("#stage-info").innerHTML = stageInfo();
  }));
  stage.addEventListener("pointermove", event => {
    const bounds = stage.getBoundingClientRect();
    stage.style.setProperty("--rx", `${(0.5-(event.clientY-bounds.top)/bounds.height)*16}deg`);
    stage.style.setProperty("--ry", `${((event.clientX-bounds.left)/bounds.width-0.5)*20}deg`);
  });
  stage.addEventListener("pointerleave", () => stage.removeAttribute("style"));
}

function chooseFile(file) {
  if (!file || state.busy) return;
  if (state.url) URL.revokeObjectURL(state.url);
  state.file = null;
  state.url = "";
  state.result = null;
  state.invalid = !/\.(wav|flac|mp3)$/i.test(file.name) || file.size === 0;
  if (state.invalid) {
    state.notice = "Choose a nonempty WAV, FLAC or MP3 audio file.";
  } else {
    state.notice = "";
    state.file = file;
    state.url = URL.createObjectURL(file);
  }
  render();
  document.querySelector(state.file ? "#analyze" : "#file")?.focus();
}

function bindUpload(playbackTime) {
  const drop = document.querySelector("#drop");
  if (!drop) return;
  const file = document.querySelector("#file");
  const audio = document.querySelector("#audio");
  file.addEventListener("change", () => chooseFile(file.files[0]));
  drop.addEventListener("dragover", event => {event.preventDefault(); if (!state.busy) drop.classList.add("drag");});
  drop.addEventListener("dragleave", () => drop.classList.remove("drag"));
  drop.addEventListener("drop", event => {event.preventDefault(); drop.classList.remove("drag"); chooseFile(event.dataTransfer.files[0]);});
  document.querySelector("#analyze").addEventListener("click", analyze);
  document.querySelector("#multi-window")?.addEventListener("change", event => {state.multiWindow = event.target.checked;});
  if (audio && playbackTime) audio.addEventListener("loadedmetadata", () => {audio.currentTime = playbackTime;}, {once:true});
  audio?.addEventListener("error", () => {
    if (!state.notice) document.querySelector("#status").textContent = "This browser could not preview the file. You can still try analysis.";
  });
  if (audio && state.result) drawAudio(audio);
}

async function analyze() {
  if (!state.file || state.busy) return;
  state.busy = true;
  state.invalid = false;
  state.notice = "Reading audio and running the detectors.";
  state.result = null;
  render(true);
  try {
    const query = new URLSearchParams({filename: state.file.name});
    if (route() === "analysis" && state.multiWindow) query.set("multi_window", "1");
    const response = await fetch("/api/analyze?" + query, {
      method:"POST", body:state.file, headers:{"Content-Type":"application/octet-stream"}
    });
    const result = await response.json();
    if (!response.ok) throw new Error(result.error || "The local detector could not analyze this file.");
    state.result = result;
    state.notice = "Analysis complete.";
  } catch (error) {
    state.invalid = true;
    state.notice = error instanceof TypeError || error instanceof SyntaxError
      ? "The local detector could not respond. Check that the launcher is running." : error.message;
  } finally {
    state.busy = false;
    render(true);
    document.querySelector("#analyze")?.focus();
  }
}

function drawAudio(audio) {
  const result = state.result;
  const waveform = document.querySelector("#waveform");
  const spectrogram = document.querySelector("#spectrogram");
  if (!waveform || !spectrogram) return;
  const context = waveform.getContext("2d");
  const {width,height} = waveform;
  context.fillStyle = "#edf4fd";
  context.fillRect(0,0,width,height);
  context.fillStyle = "#cbe4f0";
  for (const region of result.regions ?? []) {
    context.fillRect(width * region.start_seconds / result.duration_seconds, 0,
      width * (region.end_seconds-region.start_seconds) / result.duration_seconds, height);
  }
  const values = result.waveform ?? [];
  context.strokeStyle = "#225bc1";
  context.lineWidth = 1.6;
  context.beginPath();
  context.moveTo(0,height/2);
  values.forEach((value,i) => {
    const x = width * i / Math.max(1,values.length-1);
    if (Array.isArray(value)) {
      context.moveTo(x,height/2-value[0]*height*.45);
      context.lineTo(x,height/2-value[1]*height*.45);
    } else {
      context.moveTo(x,height/2-value*height*.45);
      context.lineTo(x,height/2+value*height*.45);
    }
  });
  context.stroke();
  const matrix = result.spectrogram?.values ?? [];
  const sc = spectrogram.getContext("2d");
  const rows = matrix.length;
  const columns = matrix[0]?.length ?? 0;
  const floor = result.spectrogram?.min_db ?? -80;
  const ceiling = result.spectrogram?.max_db ?? 0;
  const cellWidth = spectrogram.width / columns;
  const cellHeight = spectrogram.height / rows;
  matrix.forEach((row,y) => row.forEach((value,x) => {
    const level = Math.max(0,Math.min(1,(value-floor)/(ceiling-floor || 1)));
    sc.fillStyle = `rgb(${Math.round(17+level*170)},${Math.round(34+level*201)},${Math.round(68+level*149)})`;
    sc.fillRect(x*cellWidth,spectrogram.height-(y+1)*cellHeight,Math.ceil(cellWidth),Math.ceil(cellHeight));
  }));
  const playhead = document.querySelector("#playhead");
  let frame;
  const updatePlayhead = () => {
    playhead.style.left = `${100 * audio.currentTime / (audio.duration || 1)}%`;
  };
  const animate = () => {
    updatePlayhead();
    if (audio.isConnected && !audio.paused) frame = requestAnimationFrame(animate);
  };
  audio.addEventListener("play", () => {cancelAnimationFrame(frame); animate();});
  audio.addEventListener("timeupdate",updatePlayhead);
  waveform.addEventListener("click",event => {
    if (Number.isFinite(audio.duration)) audio.currentTime = audio.duration * event.offsetX / waveform.clientWidth;
  });
}

document.querySelector("[data-route]").addEventListener("click", event => {location.hash = event.currentTarget.dataset.route;});
window.addEventListener("hashchange", () => {render(); document.querySelector("#main").focus(); window.scrollTo(0,0);});
render();
fetch("/api/benchmarks").then(response => {
  if (!response.ok) throw new Error("Benchmark artifacts are unavailable from the local server.");
  return response.json();
}).then(data => {state.data = data;}).catch(() => {
  state.error = "Saved benchmarks could not be loaded. Check that the local launcher is running.";
}).finally(() => {if (["overview","comparison","benchmarks","analytics","experiments"].includes(route())) render();});



