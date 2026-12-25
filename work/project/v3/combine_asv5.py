"""Add archived clean and codec margins at the shared zero threshold after verifying trial identity."""
import csv
import json
from pathlib import Path
import numpy as np
from v3.evaluate import report_metrics, sha256

ROOT = Path(__file__).resolve().parent / "results"

def read(path):
    return json.loads(path.read_text(encoding="utf-8"))

def scores(folder):
    path = folder / "scores.csv"
    if sha256(path) != read(folder / "metrics.json")["scores_sha256"]:
        raise ValueError(path)
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))

def identity(rows):
    return [(r["trial_id"], r["label"], r["group_id"], r["audio_sha256"]) for r in rows]

def main():
    out = ROOT / "asv5-four"
    old = ROOT / "codec-asv5"
    run = read(out / "report.json")
    matched = read(old / "report.json")
    if matched["manifest_sha256"] != run["manifest_sha256"]:
        raise ValueError("Manifest changed")
    base = scores(out / "M2")
    labels = np.array([int(row["label"]) for row in base])
    if len(base) != 128 or sum(labels) != 64 or len(set(r["group_id"] for r in base)) != 64:
        raise ValueError("Unexpected pilot composition")
    for mode in run["modes"]:
        if identity(scores(out / mode)) != identity(base):
            raise ValueError(mode)
    run.update(name="ASVspoof 5 - All models", grouping_unit="speaker",
               provenance="Track 1 evaluation subset with 64 human and 64 synthetic clips from 64 speaker groups. Clean and Codec use saved scores from the same audio. Timing comes from separate runs.",
               additional_scores={})
    for mode in ("M1-Clean", "M1-Codec"):
        rows = scores(old / mode)
        if identity(rows) != identity(base):
            raise ValueError(mode)
        for row in rows:
            row["ai_margin"] = float(row["ai_margin"])
            row["latency_ms"] = float(row["latency_ms"])
            row["windows"] = "[]"
        report_metrics(labels, rows, 0.0, None, out / mode)
        run["modes"].append(mode)
        run["additional_scores"][mode] = dict(source_sha256=sha256(old / mode / "scores.csv"),
            weights_sha256=matched["models"][mode]["weights_sha256"])
    (out / "combined.json").write_text(json.dumps(run, indent=2), encoding="utf8")
    lines = ["# ASVspoof 5 comparison", "", run["provenance"], "",
             "All six modes predict AI when the raw score is zero or higher. Precision, recall and F1 average the two classes equally. EER uses the full score range. The original calibrated Clean and Codec study is separate.", "",
             "|Model|Precision|Recall|F1|EER|Human flagged / 64|AI missed / 64|",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for mode in run["modes"]:
        data = read(out / mode / "metrics.json")
        b = data["binary"]
        p = ((b["genuine_precision"] or 0) + (b["precision"] or 0))/2
        lines.append(f'|{mode}|{p:.2%}|{b["balanced_accuracy"]:.2%}|{b["macro_f1"]:.2%}|{data["eer"]:.2%}|{b["fp"]}|{b["fn"]}|')
    lines += ["", "The sample was previously used in the Clean and Codec study. It is separate from training. These results do not establish performance on arbitrary new recordings.", "",
              "The four newly scored modes are in report.json. The combined view in combined.json also includes archived Clean and Codec margins evaluated at zero via v3.combine_asv5. Their per-window offsets were unavailable. See each model folder for curves and trial scores."]
    print("\n".join(lines))
    (out / "RESULTS.md").write_text("\n".join(lines)+"\n", encoding="utf8")

if __name__ == "__main__":
    main()
