"use strict";

const experimentView = {dataset: null, model: "M2"};
const experimentColors = {B0: "#225bc1", M1: "#087a75", M2: "#9b4e14"};

function experimentChart({title, xLabel, yLabel, maxX = 1, minX = 0, maxY = 1,
  xTicks = [0, .25, .5, .75, 1], formatY = pct, series, diagonal = false}) {
  const left = 70, top = 20, width = 450, height = 185;
  const x = value => left + (value - minX) / (maxX - minX) * width;
  const y = value => top + height * (1 - value / maxY);
  const grids = Array.from({length: 5}, (_, index) => maxY * index / 4).map(value =>
    `<path d="M${left} ${y(value)}h${width}" stroke="#d9e2ed"/>
      <text x="${left - 7}" y="${y(value) + 4}" text-anchor="end">${formatY(value)}</text>`).join("");
  const curves = series.map(({points, color, selected, name, highlight}) => {
    const line = points.map(([tx, ty]) => `${x(tx).toFixed(2)},${y(ty).toFixed(2)}`).join(" ");
    const markers = selected == null ? "" : points.map(([tx, ty]) =>
      `<circle cx="${x(tx)}" cy="${y(ty)}" r="${tx === selected ? 5 : 3}" fill="${color}" stroke="white">
        <title>${name}, epoch ${tx} · ${formatY(ty)}${tx === selected ? " · selected" : ""}</title></circle>`).join("");
    return `<polyline points="${line}" stroke="${color}" stroke-width="${highlight ? 3.2 : highlight === false ? 1.4 : 2.5}" opacity="${highlight === false ? .65 : 1}" fill="none" stroke-linejoin="round"/>${markers}`;
  }).join("");
  return `<article class="panel experiment-chart"><h3>${title}</h3>
    <svg viewBox="0 0 544 256" role="img" aria-label="${title}. Horizontal axis ${xLabel}. Vertical axis ${yLabel}.">
      <g fill="#536780" font-size="12">${grids}
      <path d="M${left} ${top}v${height}h${width}" fill="none" stroke="#8da1bd"/>
      ${diagonal ? `<path d="M${x(0)} ${y(0)}L${x(1)} ${y(1)}" stroke="#8da1bd" stroke-dasharray="5 4"/>` : ""}
      ${xTicks.map(value => `<text x="${x(value)}" y="225" text-anchor="middle">${value}</text>`).join("")}
      <text x="${left + width / 2}" y="248" text-anchor="middle">${xLabel}</text>
      <text x="15" y="${top + height / 2}" transform="rotate(-90 15 ${top + height / 2})" text-anchor="middle">${yLabel}</text>
      </g>${curves}</svg></article>`;
}

function trainingEvidence(runs) {
  const entries = Object.entries(runs ?? {});
  if (!entries.length) return '<p>Saved epoch metadata is unavailable.</p>';
  const first = entries[0][1];
  const splitRows = [["Training", "train"], ["Checkpoint selection", "select"], ["Calibration", "cal"]];
  const epochs = [...new Set(entries.flatMap(([,run]) => run.epochs.map(record => record.epoch)))].sort((a,b) => a-b);
  const chart = (title, field, yLabel, formatY, step) => experimentChart({title, yLabel, formatY,
    xLabel: "Epoch", xTicks: epochs, minX: 1, maxX: Math.max(2, ...epochs),
    maxY: Math.ceil(Math.max(...entries.flatMap(([,run]) => run.epochs.map(epoch => epoch[field]))) / step) * step,
    series: entries.map(([model,run]) => ({name: model, color: experimentColors[model], selected: run.best_epoch,
      points: run.epochs.map(epoch => [epoch.epoch, epoch[field]])}))});
  return `<section class="experiment-section" aria-labelledby="training-title">
    <div class="experiment-heading"><h2 id="training-title">Training and checkpoint selection</h2>
      <p>All three runs trained from scratch on the same ASVspoof 2019 LA training subset. The lowest development selection EER determined the checkpoint for each model.</p></div>
    <div class="grid three experiment-summary">${entries.map(([id,run]) => `<article class="panel">
      <h3>${esc(id)} <span class="muted">${modelCaption[id]}</span></h3>
      <strong>${pct(run.selection?.eer)}</strong><p>Selection EER at epoch ${number(run.best_epoch)}<br>
      ${number(run.parameters)} trainable parameters · seed ${number(run.seed)}</p></article>`).join("")}</div>
    <div class="experiment-legend" aria-label="Chart legend">${entries.map(([id]) =>
      `<span style="--series:${experimentColors[id]}">${id}</span>`).join("")} <small>Larger markers indicate selected epochs.</small></div>
    <div class="grid">
      ${chart("Training loss by epoch", "train_loss", "Weighted cross-entropy", n => n.toFixed(2), .2)}
      ${chart("Development EER by epoch", "dev_eer", "Selection EER", pct, .04)}
    </div>
    <details class="panel"><summary>Split counts and epoch values</summary><div class="grid">
      <div class="scroll"><table><thead><tr><th scope="col">ASVspoof 2019 LA split</th><th scope="col">Trials</th><th scope="col">Bona fide</th><th scope="col">Spoof</th></tr></thead>
      <tbody>${splitRows.map(([name,key]) => {
        const split = first.splits[key];
        return `<tr><th scope="row">${name}</th><td>${number(split.trials)}</td><td>${number(split.bona_fide)}</td><td>${number(split.spoof)}</td></tr>`;
      }).join("")}</tbody></table><p class="source">The development speakers are split between checkpoint selection and calibration.</p></div>
      <div class="scroll"><table><thead><tr><th scope="col">Model</th><th scope="col">Epoch</th><th scope="col">Training loss</th><th scope="col">Selection EER</th></tr></thead><tbody>
      ${entries.flatMap(([model,run]) => run.epochs.map(epoch => `<tr ${run.best_epoch === epoch.epoch ? 'class="selected-epoch"' : ""}><th scope="row">${model}</th>
        <td>${epoch.epoch}${run.best_epoch === epoch.epoch ? " (selected)" : ""}</td><td>${decimal(epoch.train_loss)}</td><td>${pct(epoch.dev_eer)}</td></tr>`)).join("")}
      </tbody></table></div></div></details></section>`;
}

function classMetrics({tn, fp, fn, tp}) {
  const ratio = (numerator, denominator) => denominator ? numerator / denominator : 0;
  const bona = [ratio(tn, tn + fn), ratio(tn, tn + fp), ratio(2 * tn, 2 * tn + fp + fn), tn + fp];
  const spoof = [ratio(tp, tp + fp), ratio(tp, tp + fn), ratio(2 * tp, 2 * tp + fp + fn), tp + fn];
  const macro = bona.slice(0, 3).map((value, index) => (value + spoof[index]) / 2);
  return [["Bona fide", bona], ["Spoof", spoof], ["Macro average", [...macro, tn + fp + fn + tp]]];
}

function classEvaluation(binary) {
  const {tn, fp, fn, tp} = binary;
  const cell = (value, total, correct) => `<td class="matrix-value ${correct ? "matrix-correct" : ""}">
      <strong>${number(value)}</strong><small>${pct(total ? value / total : null)}</small></td>`;
  return `<div class="grid">
    <article class="panel"><h3>Confusion matrix</h3><div class="scroll"><table class="matrix">
      <thead><tr><th scope="col">Actual class</th><th scope="col">Predicted bona fide</th><th scope="col">Predicted spoof</th></tr></thead>
      <tbody><tr><th scope="row">Bona fide</th>${cell(tn, tn + fp, true)}${cell(fp, tn + fp, false)}</tr>
      <tr><th scope="row">Spoof</th>${cell(fn, fn + tp, false)}${cell(tp, fn + tp, true)}</tr></tbody></table></div>
      <small class="source">Percentages are within each actual class.</small></article>
    <article class="panel"><h3>Classification report</h3><div class="scroll"><table>
      <thead><tr><th scope="col">Class</th><th scope="col">Precision</th><th scope="col">Recall</th><th scope="col">F1</th><th scope="col">Trials</th></tr></thead>
      <tbody>${classMetrics(binary).map(([name,[precision, recall, f1, support]]) =>
        `<tr><th scope="row">${name}</th><td>${pct(precision)}</td><td>${pct(recall)}</td><td>${pct(f1)}</td><td>${number(support)}</td></tr>`).join("")}
      </tbody></table></div><small class="source">Macro metrics weight each class equally. A class with no predicted trials has precision set to zero.</small></article></div>`;
}

function evaluationPlots(dataset, metric, model) {
  const saved = dataset.graphs?.[model];
  if (saved) {
    return `<div class="grid">${[["ROC curve", "roc_curve"], ["Precision–recall curve", "pr_curve"],
      ["Score distribution", "score_distribution"], ["Calibration reliability", "reliability_diagram"]]
      .filter(([,key]) => saved[key]).map(([title,key]) => plot(title, saved[key])).join("")}</div>`;
  }
  if (!metric.curves) return "";
  const curve = (title, key, xLabel, yLabel, diagonal) => experimentChart({title, xLabel, yLabel, diagonal,
    formatY: y => y.toFixed(2), series: [{points: metric.curves[key], color: experimentColors[model]}]});
  const chart = metric.histogram;
  const centres = chart.limits.slice(1).map((end, index) => (end + chart.limits[index]) / 2);
  const minX = Math.floor(chart.limits[0]), maxX = Math.ceil(chart.limits.at(-1));
  return `<div class="grid">${curve("ROC curve", "roc_curve", "False positive rate", "True positive rate", true)}
    ${curve("Precision–recall curve", "pr_curve", "Recall", "Precision", false)}
    ${experimentChart({title: "Score distribution by class", xLabel: "Raw spoof margin", yLabel: "Trials per bin",
      minX, maxX, xTicks: [minX, 0, maxX], maxY: Math.ceil(Math.max(...chart.counts.flat()) / 40) * 40,
      formatY: number, series: chart.counts.map((counts,index) => ({color: ["#225bc1", "#9b4e14"][index],
        points: counts.map((count,bin) => [centres[bin], count])}))})}
    <article class="panel"><h3>Plot notes</h3><p>The ROC and precision–recall curves treat spoof as the positive class and use the raw spoof margin. The dashed ROC line is the chance baseline.</p>
      <div class="experiment-legend"><span style="--series:#225bc1">Bona fide</span><span style="--series:#9b4e14">Spoof</span></div></article>
    </div>`;
}

function compareCurves(dataset, model) {
  if (!dataset.comparison_curves) return "";
  const palette = {...experimentColors, "M1-3W":"#8540a6", "M1-Clean":"#b52b60", "M1-Codec":"#506420"};
  const ids = Object.keys(dataset.comparison_curves);
  const chart = (key, title, xLabel, yLabel) => experimentChart({title, xLabel, yLabel, diagonal:key === "roc",
    series:ids.filter(id => id !== model).concat(model).map(id => ({
      points:dataset.comparison_curves[id][key], color:palette[id], highlight:id === model
    }))});
  return `<h3>Compare detection thresholds</h3><p>Each curve shows what changes as the cutoff moves. The bold line shows ${esc(model)}. AI speech is the positive class.</p>
    <div class="experiment-legend">${ids.map(id => `<span style="--series:${palette[id]}">${esc(id)}</span>`).join("")}</div>
    <div class="grid">${chart("roc","ROC by model","False positive rate","True positive rate")}
    ${chart("pr","Precision–recall by model","Recall","Precision")}</div>`;
}

function evaluationComparison(dataset) {
  const entries = Object.entries(dataset.models ?? {});
  if (!entries.length) return "";
  return `<article class="panel"><h3>Model comparison</h3><div class="scroll"><table>
    <thead><tr>${["Model", "EER", "Macro precision", "Macro recall", "Macro F1", "Accuracy", "Genuine false flags", "Missed spoofs", "Latency p50 / p95"].map(label => `<th scope="col">${label}</th>`).join("")}</tr></thead>
    <tbody>${entries.map(([id, metric]) => {
      const binary = metric.binary;
      const macro = binary ? classMetrics(binary)[2][1] : [];
      const latency = metric.latency_ms;
      const ms = value => `${value.toFixed(1)} ms`;
      return `<tr><th scope="row">${esc(id)}</th><td>${pct(metric.eer)}</td>
        <td>${pct(macro[0])}</td><td>${pct(macro[1])}</td><td>${pct(macro[2])}</td>
        <td>${pct(binary?.accuracy)}</td><td>${binary ? `${binary.fp} / ${metric.n_bonafide}` : "Unavailable"}</td>
        <td>${binary ? `${binary.fn} / ${metric.n_spoof}` : "Unavailable"}</td>
        <td>${latency ? `${ms(latency.p50)} / ${ms(latency.p95)}` : "Unavailable"}</td></tr>`;
    }).join("")}</tbody></table></div>
    <small class="source">EER uses the raw spoof margin. Macro recall equals balanced accuracy. Classification metrics use the stated operating rule.</small></article>`;
}

function evaluationEvidence(datasets, runs) {
  if (!datasets.length) return "";
  const defaultDataset = datasets.find(record => record.id === "asv5-four") ?? datasets.find(record => record.id === "codec-asv5") ??
    datasets.find(record => record.id === "external-pilot") ?? datasets[0];
  const dataset = datasets.find(record => record.id === experimentView.dataset) ?? defaultDataset;
  const choices = Object.keys(dataset.models ?? {});
  const model = choices.includes(experimentView.model) ? experimentView.model : choices[0];
  const metric = dataset.models?.[model];
  const development = dataset.id === "selection-development";
  const protocol = dataset.protocol ?? (dataset.id === "asvspoof2019" ?
    "Historical test on the official ASVspoof 2019 LA evaluation split. Checkpoints were frozen using development selection EER." :
    dataset.id === "in-the-wild" ? "Historical out-of-domain audit of speech from 54 speaker groups, with equal counts of bona fide and spoof trials." :
    "Separately recorded evaluation using frozen checkpoints. Counts and operating points follow the saved report.");
  const operating = {raw_argmax: "Raw margin of zero used across models for comparison. Ties go to spoof. This operating point is uncalibrated.",
    separate_cal_5pct: "Per-model thresholds fixed on separate calibration clips using a 5% genuine false-flag target.",
    calibrated_llr_0: "ASVspoof 2019 LA development-calibrated threshold at LLR = 0.",
    dev_eer_fallback: "Fallback threshold fixed on ASVspoof 2019 LA development calibration data."};
  const officialEer = metric?.official_2019_eer_bona_logit ?? metric?.official?.official_2019_eer_bona_logit;
  const summary = metric ? [["Trials", number(metric.n_trials)], ["Bona fide", number(metric.n_bonafide)],
    ["Spoof", number(metric.n_spoof)], [officialEer == null ? "EER" : "Official EER", pct(officialEer ?? metric.eer)],
    ["Balanced accuracy", pct(metric.binary?.balanced_accuracy)], ["Accuracy", pct(metric.binary?.accuracy)],
    ["ROC-AUC", decimal(metric.roc_auc)], ["PR-AUC", decimal(metric.pr_auc)]] : [];
  return `<section class="experiment-section" aria-labelledby="evaluation-title"><div class="experiment-heading">
    <h2 id="evaluation-title">Evaluation results</h2><p>Inspect a labeled dataset, compare checkpoints, then open a model’s curves and class metrics.</p></div>
    <div class="controls"><label>Evaluation split <select id="experiment-dataset">${datasets.map(item =>
      `<option value="${esc(item.id)}" ${item.id === dataset.id ? "selected" : ""}>${esc(item.name)}</option>`).join("")}</select></label>
    <label>Model <select id="experiment-model">${choices.map(id => `<option ${id === model ? "selected" : ""}>${esc(id)}</option>`).join("")}</select></label></div>
    ${dataset.id === "asv5-four" ? '<p>All six modes use the same zero cutoff here. Live B0 and M1 use separate calibration. Choose the Clean and Codec study in the menu for its separately calibrated results.</p>' : ""}
    ${evaluationComparison(dataset)}${compareCurves(dataset,model)}
    <article class="panel"><div class="panel-head"><h3>${esc(dataset.name)} · ${esc(model)}</h3>
    <span class="tag ${metric ? "" : "pending"}">${development ? "Development selection" : esc(dataset.split ?? "Historical test")}</span></div>
    <p>${esc(protocol)}</p>
    ${dataset.paired_eer?.status === "ok" ? `<p>${dataset.paired_macro_f1 ? "M1-Codec minus M1-Clean" : "M1-3W minus M1"} EER, 95% ${esc(dataset.grouping_unit ?? "prompt")}-cluster interval <strong>${dataset.paired_eer.delta_eer_b_minus_a_ci95.map(value => `${(100 * value).toFixed(2)} pp`).join(" to ")}</strong>.</p>` : ""}
    ${dataset.paired_macro_f1 ? `<p>M1-Codec minus M1-Clean macro F1 <strong>${(100 * dataset.paired_macro_f1.delta).toFixed(2)} pp</strong>. 95% speaker-cluster interval ${dataset.paired_macro_f1.ci95.map(value => `${(100 * value).toFixed(2)} pp`).join(" to ")}.</p>` : ""}
    ${metric ? `<dl class="experiment-metrics">${summary.map(([label,value]) => `<div><dt>${label}</dt><dd>${value}</dd></div>`).join("")}</dl>
    <small class="source">${esc(operating[metric.operating_threshold_source] ?? "Operating point follows the saved report.")}
      ${officialEer == null ? "" : `ROC and PR use spoof margin. Spoof-margin EER is ${pct(metric.eer)}.`}</small>` :
    `<p role="status">${model === "M2" && !development ? "This historical split only covers B0 and M1. Select ASVspoof 5 or MLAAD-tiny for M2." : "Saved results are unavailable for this model and split."}</p>`}
    </article>
    ${metric?.archived_threshold_audit ? `<article class="panel"><h3>Archived development threshold</h3>
      <p>At the separately calibrated historical threshold, ${metric.archived_threshold_audit.fp} / ${metric.n_bonafide} genuine clips were flagged and ${metric.archived_threshold_audit.fn} / ${metric.n_spoof} spoofs were missed on this dataset.</p></article>` : ""}
    ${metric?.binary ? classEvaluation(metric.binary) : ""}${metric ? evaluationPlots(dataset, metric, model) : ""}
    ${matchedTraining(dataset.training)}
    ${development && runs[model] ? `<small class="source">Selected logit scores · ${esc(runs[model].source)}</small>` : ""}
    </section>`;
}

function matchedTraining(runs) {
  const arms = Object.entries(runs ?? {});
  if (!arms.length) return "";
  const epochs = arms[0][1].epochs.map(record => record.epoch);
  const colors = ["#225bc1", "#087a75"];
  const plotTraining = (title, field, yLabel, formatY, increment) => experimentChart({title, yLabel, formatY,
    xLabel: "Epoch", xTicks: epochs, minX: 1, maxX: Math.max(2, ...epochs),
    maxY: Math.max(increment, Math.ceil(Math.max(...arms.flatMap(([,run]) => run.epochs.map(epoch => epoch[field]))) / increment) * increment),
    series: arms.map(([name,run], index) => ({name, color: colors[index], selected: run.best_epoch,
      points: run.epochs.map(epoch => [epoch.epoch, epoch[field]])}))});
  return `<section class="experiment-section"><h3>Matched codec training</h3>
    <div class="experiment-legend">${arms.map(([name,run], i) => `<span style="--series:${colors[i]}">${esc(name)} · selected epoch ${number(run.best_epoch)}</span>`).join("")}</div>
    <div class="grid">${plotTraining("Matched training loss", "train_loss", "Weighted cross-entropy", n => n.toFixed(2), .2)}
    ${plotTraining("Matched development EER", "dev_eer", "Selection EER", pct, .04)}</div></section>`;
}

function experiments() {
  const evidence = state.data?.experiments;
  const runs = evidence?.training_runs ?? {};
  const selections = Object.fromEntries(Object.entries(runs).map(([id,run]) => [id,run.selection]));
  const datasets = [...(state.data?.datasets ?? []), ...(evidence?.external_runs ?? state.data?.external_runs ?? [])];
  if (Object.keys(selections).length) datasets.unshift({id: "selection-development", name: "ASVspoof 2019 LA Development",
    protocol: "Speaker-disjoint development selection subset used to choose the lowest-EER epoch. These trials are distinct from the development calibration subset and the historical test sets.",
    models: selections});
  return `${intro("Experiments", "Compare frozen models on labeled speech and inspect the underlying training curves.")}
    ${state.data ? `${evaluationEvidence(datasets, runs)}${evidence?.codec_status === "pending" ?
      '<p class="source">Matched codec comparison pending. It appears here after both training runs and the fresh ASVspoof 5 test finish.</p>' : ""}${trainingEvidence(runs)}` : ""}`;
}

function bindExperiments() {
  for (const control of ["dataset", "model"]) {
    const selector = "#experiment-" + control;
    document.querySelector(selector)?.addEventListener("change", event => {
      experimentView[control] = event.target.value;
      render();
      document.querySelector(selector)?.focus();
    });
  }
}
