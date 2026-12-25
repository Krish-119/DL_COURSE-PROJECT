from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
from decimal import Decimal, ROUND_HALF_UP
import json

base = Path(__file__).resolve().parent
root = base / "project"
outputs = base.parent / "outputs"
pilot = root / "v3/results/mlaad-pilot"
report = json.loads((pilot / "report.json").read_text())
external = {name: json.loads((pilot / name / "metrics.json").read_text()) for name in report["modes"]}
pairs = report["paired_eer"]


def pct(value):
    rounded = (Decimal(str(value)) * 100).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    return f"{rounded}%"


bars = []
for name, metric in external.items():
    b = metric["binary"]
    true_precision = b["genuine_precision"] or 0
    macro_precision = ((b["precision"] or 0) + true_precision) / 2
    latency = metric["latency_ms"]
    bars.append(f'| {name} | {pct(metric["eer"])} | {pct(macro_precision)} | '
                f'{pct(b["balanced_accuracy"])} | {pct(b["macro_f1"])} | '
                f'{b["fp"]}/64 | {b["fn"]}/64 | {latency["p50"]:.1f} / {latency["p95"]:.1f} |')

delta = external["M1-3W"]["eer"] - external["M1"]["eer"]
low, high = pairs["delta_eer_b_minus_a_ci95"]
comparison = ("The pilot did not establish an EER improvement" if low <= 0 <= high
              else "The paired pilot favored M1-3W on EER" if high < 0
              else "The paired pilot favored first-window M1 on EER")
primary = (
    f"{comparison}. M1-3W minus M1 was {100 * delta:+.2f} percentage points "
    f"(95% prompt-cluster interval {100 * low:+.2f} to {100 * high:+.2f}). "
    f"M1-3W scored multiple windows on {external['M1-3W']['multi_window_trials']} of 128 trials."
)
thresholds = []
for name in ("B0", "M1"):
    binary = external[name]["archived_threshold_audit"]
    thresholds.append(f"{name} flagged {binary['fp']}/64 genuine clips and missed {binary['fn']}/64 spoofs")
best_f1_model = max(external, key=lambda mode: external[mode]["binary"]["macro_f1"])
best_f1 = external[best_f1_model]["binary"]["macro_f1"]
smoke_file = root / "v3/results/training-smoke.json"
smoke = json.loads(smoke_file.read_text()) if smoke_file.is_file() else {}
training_note = ("The clean and codec arms passed a synthetic CPU forward/backward smoke check. "
                 if smoke.get("status") == "passed" else "")
codec_summary = root / "v3/results/codec-asv5/RESULTS.md"
codec_note = ("The completed matched codec experiment is documented in `v3/results/codec-asv5/RESULTS.md`."
              if codec_summary.is_file() else "Full codec training remains pending.")
results = """# MLAAD-tiny English pilot

Scored the same 128 held-out English clips for all four frozen models, including 64 genuine files from M-AILABS and 64 synthetic files spanning 64 generator categories. Identical prompt basenames were grouped. Each precision, recall and F1 measure below uses the fixed raw-margin threshold of zero. Equal error rate (EER) sweeps the raw margins and lower is better. Macro recall is balanced accuracy.

| Model | EER | Macro precision | Macro recall | Macro F1 | Genuine false flags | Missed spoofs | Decode + score p50 / p95 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
""" + "\n".join(bars) + f"""

{primary}

{best_f1_model} had the highest macro F1 at the fixed threshold ({best_f1:.2%}). The M1-3W ranking result came with lower macro F1 and longer latency than first-window M1. The upload demo keeps B0 as its main result and offers the M1-3W preview in Audio Analysis.

At the two separately calibrated historical operating points, {thresholds[0]} and {thresholds[1]}. These operating points were fixed on ASVspoof 2019 development data.

This balanced convenience pilot provides cross-corpus evidence for the frozen checkpoints. One example per generator, unknown speaker overlap, and prompt-level clustering limit claims about deployment or unseen datasets. The chart and score files travel with the project. Per-trial scores include audio hashes, margins, crop offsets and timing. {training_note}{codec_note}

The exact set is in `mlaad-pilot.csv`. Acquisition pins revision `9143e5ea709575ebab6bec52840a1043aada7bb1`. The audio is available from the dataset authors under its original licenses and is separate from this report. [MLAAD-tiny data card](https://huggingface.co/datasets/mueller91/MLAAD-tiny)
"""
(pilot / "RESULTS.md").write_text(results, encoding="utf-8")
(outputs / "Pilot-Results.md").write_text(results, encoding="utf-8")

included = {root / p for p in ("START-V3.md", "DATASETS.md", "app.py", "requirements.txt", "launch-demo.cmd")}
included.update(root.glob("ASVspoof5-Frozen-Pilot.csv"))
for folder in ("detector", "checkpoints", "notebooks", "tools", "tests", "v2", "v3", "output/benchmarks"):
    included.update(p for p in (root / folder).rglob("*") if p.is_file()
                    and not any(part.startswith(".") or part == "__pycache__" for part in p.relative_to(root).parts))
for run in (root / "runs").glob("*-kaggle-*"):
    for path in run.rglob("*"):
        if path.is_file() and (path.name in {"best.json", "metadata.json", "select-scores.csv", "train.csv", "select.csv", "cal.csv"}
                               or ("m2-kaggle" in run.name and path.parent.name == "epoch-006" and path.name == "weights.pt")):
            included.add(path)

archive = outputs / "Audio-Deepfake-Lab.zip"
with ZipFile(archive, "w", ZIP_DEFLATED, compresslevel=5) as zip:
    for path in sorted(included):
        zip.write(path, path.relative_to(root).as_posix())
    if codec_summary.is_file():
        for path in sorted((base / "matched-m1").rglob("*")):
            if path.is_file():
                zip.write(path, path.relative_to(base).as_posix())
with ZipFile(archive) as zip:
    assert zip.testzip() is None
    assert not any(name.lower().endswith((".wav", ".flac", ".mp3")) for name in zip.namelist())
    for expected in ["START-V3.md", "v2/web/experiments.js", "notebooks/Deepfake-Experiments-Colab.ipynb",
                     "v3/results/mlaad-pilot/report.json", "v3/results/mlaad-pilot/M2/scores.csv",
                     "runs/m2-kaggle-385020012/m2-gate-s7-e6/epoch-006/weights.pt"]:
        assert expected in zip.namelist(), expected
    if codec_summary.is_file():
        for expected in ("v3/results/codec-asv5/RESULTS.md", "v3/results/codec-asv5/M1-Codec/pr_curve.png",
                         "matched-m1/clean/best.json", "matched-m1/codec/best.json"):
            assert expected in zip.namelist(), expected
print(f"Archive verified: {archive.name}, {archive.stat().st_size:,} bytes")
