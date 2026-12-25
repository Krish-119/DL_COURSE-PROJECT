import csv
import hashlib
import json
from math import isclose
from pathlib import Path

root = Path(__file__).parent / "project/v3/results/mlaad-pilot"
report = json.loads((root / "report.json").read_text())
assert report["trial_count"] == 128
assert report["modes"] == ["B0", "M1", "M1-3W", "M2"]
score_tables = {}
for model in report["modes"]:
    model_root = root / model
    score_file = model_root / "scores.csv"
    with score_file.open(newline="", encoding="utf-8") as source:
        rows = list(csv.DictReader(source))
    metrics = json.loads((model_root / "metrics.json").read_text())
    assert hashlib.sha256(score_file.read_bytes()).hexdigest() == metrics["scores_sha256"]
    assert len({row["trial_id"] for row in rows}) == len({row["audio_sha256"] for row in rows}) == 128
    assert len({row["group_id"] for row in rows}) == 64
    score_tables[model] = rows
    actual = [row["label"] == "0" for row in rows]
    predicted = [float(row["ai_margin"]) >= 0 for row in rows]
    same = list(zip(actual, predicted))
    tp, tn, fp, fn = (same.count(pair) for pair in ((True, True), (False, False), (False, True), (True, False)))
    assert {"tp": tp, "tn": tn, "fp": fp, "fn": fn}.items() <= metrics["binary"].items()
    f1 = (2 * tp / (2 * tp + fp + fn) + 2 * tn / (2 * tn + fp + fn)) / 2
    assert isclose(f1, metrics["binary"]["macro_f1"])
    for kind in ("roc_curve", "pr_curve", "score_distribution", "confusion_matrix"):
        assert (model_root / f"{kind}.png").read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"

for model, rows in score_tables.items():
    lineage = ("trial_id", "label", "group_id", "audio_sha256")
    assert all(all(a[key] == b[key] for key in lineage) for a, b in zip(rows, score_tables["B0"]))
    assert all(float(row["latency_ms"]) > 0 for row in rows)

for baseline, candidate in zip(score_tables["M1"], score_tables["M1-3W"]):
    windows = json.loads(candidate["windows"])
    first = json.loads(baseline["windows"])[0]
    assert isclose(windows[0]["ai_margin"], first["ai_margin"], abs_tol=0.001)
    assert isclose(float(candidate["ai_margin"]), sum(w["ai_margin"] for w in windows) / len(windows), abs_tol=1e-10)

print("Verified matching identities, file and score hashes, both class counts, macro F1, all chart files and M1 window parity")
