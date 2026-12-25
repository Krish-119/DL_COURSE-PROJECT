from pathlib import Path
def patch(file,*pairs):
 p=Path(file)
 s=p.read_text(encoding="utf8")
 for a,b in pairs:
  assert a in s,a
  s=s.replace(a,b)
 p.write_text(s,encoding="utf8",newline="\n")
patch("detector/inference.py",('{"B0", "M1", "BL", "ML"}','{"B0", "M1", "M2", "BL", "ML"}'),
('    model = builder(variant)','''    if variant == "M2" and build_model_fn is None:
        from v2.m2.model import build_m2
        model = build_m2()
    else:
        model = builder(variant)'''),('dev EER threshold {thr','decision threshold {thr'))
patch("v2/server.py",('MODELS = ("B0", "M1")','''MODELS = ("B0", "M1", "M2")
M2_WEIGHTS = ROOT / "runs/m2-kaggle-385020012/m2-gate-s7-e6/epoch-006/weights.pt"
ASV5_REPORT = ROOT / "v3/results/asv5-four"'''),
('self.model_status = {"M2": {"status": "pending"}}','self.model_status = {}'),
('weights = ROOT / "checkpoints"', 'weights = M2_WEIGHTS if variant == "M2" else ROOT / "checkpoints"'),
('self.load_external(self.codec_report, "codec-asv5")]','self.load_external(self.codec_report, "codec-asv5"),\n                   self.load_external(ASV5_REPORT, "asv5-four")]'),
('metadata.get("grouping_unit", "prompt")','metadata.get("grouping_unit", "speaker" if key == "asv5-four" else "prompt")'),
('for variant in (*MODELS, "M2"):', 'for variant in MODELS:'),
('predict_clip(bundle, clip)','predict_clip(bundle, clip, fallback_threshold_ai_margin=0.0 if variant == "M2" else None)'))
patch("v2/web/app.js",("Compare two scratch-trained","Compare three scratch-trained"),('Adaptive fusion candidate','Adaptive fusion'),
('meta || run ? "Scratch-trained" : id === "M2" ? "Evaluation pending" : "Status unavailable"','meta ? "Live detector" : "Unavailable"'),
('Training and labeled evaluation in Experiments.', 'Learned branch weights · uncalibrated score.'),
('<th scope="col">M2</th>',''),('<td>Pending</td>',''),
('Historical test split${','Historical B0 and M1 results. <a href="#experiments">Compare M2 on ASVspoof 5</a> · Test split${'),
('id === "M2" ? "Available in dataset Experiments" : predictions ?', 'predictions ?'),
('${latency}${confidence}${reference}', '''${latency}${confidence}${reference}
    ${id === "M2" && Number.isFinite(prediction?.score) ? prediction.label === "Uncertain" ?
      "<p>Too little active audio for a decision.</p>" :
      `<p>Raw score <strong>${decimal(prediction.score)}</strong> · Zero or higher suggests AI. This score is uncalibrated.</p>` : ""}'''),
('    <h2>Cross-dataset results</h2>', '''    ${(state.data?.experiments?.external_runs ?? []).filter(d => d.id === "asv5-four").map(d =>
      `<h2>ASVspoof 5 · 128 labeled clips</h2>${evaluationComparison(d)}<a href="#experiments">Explore curves and class metrics</a>`).join("")}
    <h2>Cross-dataset results</h2>'''))
patch("v2/web/experiments.js",('dataset: null, model: "M1"','dataset: null, model: "M2"'),
('const defaultDataset = datasets.find','const defaultDataset = datasets.find(record => record.id === "asv5-four") ?? datasets.find'),
('M2 historical evaluation is pending for this split. Its development selection results are available above.', 'This historical split only covers B0 and M1. Select ASVspoof 5 or MLAAD-tiny for M2.'),
('    ${evaluationComparison(dataset)}','''    ${dataset.id === "asv5-four" ? '<p>All four modes use the same zero cutoff here. Live B0 and M1 use separate calibration. Choose the Clean and Codec study in the menu for its separately calibrated results.</p>' : ""}
    ${evaluationComparison(dataset)}'''))
