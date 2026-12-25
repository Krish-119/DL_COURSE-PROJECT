exec(open('edit_m2.py', encoding='utf-8-sig').read().split('patch("detector')[0])
patch("project/v2/server.py",('        return {"id": key, "name": metadata["name"]', '''        curves = folder / "curves.json"
        comparison = json.loads(curves.read_text(encoding="utf-8")) if key == "asv5-four" and curves.is_file() else None
        return {"comparison_curves": comparison, "id": key, "name": metadata["name"]'''))
patch("project/v2/web/experiments.js",('function evaluationComparison(dataset) {','''function compareCurves(dataset, model) {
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

function evaluationComparison(dataset) {'''),
('points, color, selected, name','points, color, selected, name, highlight'),
('stroke="${color}" stroke-width="2.5"', 'stroke="${color}" stroke-width="${highlight ? 3.2 : highlight === false ? 1.4 : 2.5}" opacity="${highlight === false ? .65 : 1}"'),
('    ${evaluationComparison(dataset)}','    ${evaluationComparison(dataset)}${compareCurves(dataset,model)}'))
