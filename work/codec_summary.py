"""Write the user-facing report after both trained arms pass the held-out scorer."""

import csv
import hashlib
import json
import math
from pathlib import Path

base = Path(__file__).resolve().parent
folder = base / "project/v3/results/codec-asv5"
report = json.loads((folder / "report.json").read_text())
receipt = json.loads((base / "asv5-audio-verified.json").read_text())
assert report["complete"] and report["trial_count"] == 128
assert report["manifest_sha256"] == receipt["manifest_sha256"]
rows = ["| Model | Selected epoch | EER | Macro precision | Macro recall | Macro F1 | Genuine false flags | Missed spoofs |",
        "|---|---:|---:|---:|---:|---:|---:|---:|"]
class_rows = ["| Model | Class | Precision | Recall | F1 |",
              "|---|---|---:|---:|---:|"]
with (base / "asv5-matched-trials.csv").open(newline="", encoding="utf-8") as file:
    expected_trials = [(trial["trial_id"], trial["label"], trial["group_id"]) for trial in csv.DictReader(file)]
for name in report["modes"]:
    model_dir = folder / name
    score_path = model_dir / "scores.csv"
    metric = json.loads((model_dir / "metrics.json").read_text())
    assert hashlib.sha256(score_path.read_bytes()).hexdigest() == metric["scores_sha256"]
    with score_path.open(newline="", encoding="utf-8") as file:
        trials = list(csv.DictReader(file))
    assert [(trial["trial_id"], trial["label"], trial["group_id"]) for trial in trials] == expected_trials
    assert len(trials) == report["trial_count"] and len({trial["trial_id"] for trial in trials}) == len(trials)
    assert {trial["path"]: trial["audio_sha256"] for trial in trials} == receipt["audio_sha256"]
    b = metric["binary"]
    tn, fp, fn, tp = [b[key] for key in ("tn", "fp", "fn", "tp")]
    threshold = report["models"][name]["threshold"]
    assert b["threshold_ai_margin"] == threshold
    decisions = [(trial["label"] == "0", float(trial["ai_margin"]) >= threshold) for trial in trials]
    assert [decisions.count(pair) for pair in ((False, False), (False, True), (True, False), (True, True))] == [tn, fp, fn, tp]
    assert math.isclose(b["macro_f1"], (2*tn/(2*tn+fp+fn) + 2*tp/(2*tp+fp+fn))/2)
    real_precision = tn / (tn + fn) if tn + fn else 0
    fake_precision = tp / (tp + fp) if tp + fp else 0
    macro_precision = (real_precision + fake_precision) / 2
    rows.append(f'| {name} | {report["models"][name]["best_epoch"]} | {metric["eer"]:.2%} | '
                f'{macro_precision:.2%} | {b["balanced_accuracy"]:.2%} | {b["macro_f1"]:.2%} | '
                f'{fp}/{tn + fp} | {fn}/{tp + fn} |')
    class_rows.append(f'| {name} | Bona fide | {real_precision:.2%} | {tn/(tn+fp):.2%} | {2*tn/(2*tn+fp+fn):.2%} |')
    class_rows.append(f'| {name} | Spoof | {fake_precision:.2%} | {tp/(tp+fn):.2%} | {2*tp/(2*tp+fp+fn):.2%} |')

delta = report["paired_macro_f1"]
lower, upper = delta["ci95"]
interval = f"{100*lower:+.2f} to {100*upper:+.2f} percentage points"
conclusion = ("The pilot favored the codec model on macro F1" if lower > 0 else
              "The pilot favored clean M1 on macro F1" if upper < 0 else
              "The pilot was inconclusive on macro F1")
report_text = """# Clean M1 versus G.711 codec M1

Both M1 variants trained from scratch for six epochs on identical ASVspoof 2019 LA splits, with the same seed and model settings. The codec treatment applied an 8 kHz G.711 μ-law round trip to training audio under a common assignment rule for both classes. Checkpoints were selected by development EER. Each model's operating threshold was fixed on separate calibration IDs using a 5% genuine false-flag target.

The fresh ASVspoof 5 Track 1 subset contains 128 English clips across 64 speaker groups, with one genuine and one spoof clip per speaker. Macro recall equals balanced accuracy. EER sweeps the raw margins. Precision and F1 use the deliberately balanced sample. [ASVspoof 5 data card](https://huggingface.co/datasets/SpeechAntiSpoofingBenchmarks/ASVspoof5)

""" + "\n".join(rows) + f"""

{conclusion}. Codec minus clean macro F1 was {100*delta['delta']:+.2f} percentage points, with a 95% speaker-cluster bootstrap interval of {interval}.

""" + "\n".join(class_rows) + "\n\nExperiments includes the epoch curves, ROC and precision–recall curves, confusion counts, and per-class metrics. The evaluation characterizes this balanced subset of the ASVspoof 5 Track 1 test partition.\n"
(folder / "RESULTS.md").write_text(report_text, encoding="utf-8")
(base.parent / "outputs/Codec-ASVspoof5-Results.md").write_text(report_text, encoding="utf-8")
print("Verified both score tables and wrote Codec-ASVspoof5-Results.md")
