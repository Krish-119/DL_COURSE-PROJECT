"""Evaluate the completed clean and codec M1 arms on identical sealed external trials."""

import argparse
import csv
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from detector.data import decode_audio
from detector.evaluate import (cluster_bootstrap_ci, evaluate_scores, save_evaluation_plots)
from detector.model import build_model
from tools.score_checkpoints import sha256
from v3.evaluate import read_trials
from v3.training.run import EPOCHS, HASHES, MANIFESTS
from v3.windows import score_windows

ARMS = {"M1-Clean": "clean", "M1-Codec": "codec"}
FALSE_FLAG_TARGET = 0.05


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    with path.open("x", encoding="utf-8") as file:
        json.dump(value, file, indent=2, allow_nan=False)
        file.write("\n")


def calibration_threshold(path):
    expected_path = MANIFESTS / "cal.csv"
    if sha256(expected_path) != HASHES["cal"]:
        raise ValueError("Calibration manifest hash mismatch")
    with expected_path.open(newline="", encoding="utf-8") as file:
        expected = {r["trial_id"]: r["label"] for r in csv.DictReader(file)}
    with path.open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    if (len(rows) != len(expected) or {r["trial_id"]: r["label"] for r in rows} != expected
            or {r["split"] for r in rows} != {"cal"}):
        raise ValueError("Scores must exactly match the reserved calibration IDs and labels")
    scores = np.asarray([float(row["ai_margin"]) for row in rows])
    if not np.isfinite(scores).all():
        raise ValueError("Nonfinite calibration scores")
    genuine = np.sort(scores[[row["label"] == "1" for row in rows]])
    budget = int(len(genuine) * FALSE_FLAG_TARGET)
    # >= threshold is spoof. Place it just above the boundary including ties.
    return float(np.nextafter(genuine[-1-budget], np.inf))


def arm_snapshot(root, arm):
    folder = root / arm
    settings_path = folder / "settings.json"
    settings = load_json(settings_path)
    if (settings["arm"] != arm or settings["variant"] != "M1"
            or settings["manifests"] != HASHES or settings["epochs"] != EPOCHS):
        raise ValueError(f"Unexpected settings for {arm}")
    records = [load_json(folder / f"epoch-{i:03d}" / "metadata.json") for i in range(1, EPOCHS + 1)]
    if any(record["epoch"] != i or record["arm"] != arm for i, record in enumerate(records, 1)):
        raise ValueError(f"Unexpected epoch sequence for {arm}")
    best = load_json(folder / "best.json")
    epoch = min(records, key=lambda row: (row["dev_eer"], row["epoch"]))
    if best != {**epoch, "artifact": f"epoch-{epoch['epoch']:03d}"}:
        raise ValueError(f"Selected checkpoint is inconsistent with the minimum development EER for {arm}")
    weights = folder / best["artifact"] / "weights.pt"
    calibration_path = folder / "calibration.json"
    scores_path = folder / "cal-scores.csv"
    calibration = load_json(calibration_path)
    digest = sha256(weights)
    if (digest != best["sha256"] or digest != calibration["weights_sha256"]
            or sha256(scores_path) != calibration["scores_sha256"]):
        raise ValueError(f"Calibration or checkpoint digest mismatch for {arm}")
    evidence = {"best_epoch": epoch["epoch"], "weights_sha256": digest,
                "threshold": calibration_threshold(scores_path), "cal_scores_sha256": sha256(scores_path),
                "settings_sha256": sha256(settings_path),
                "epochs": [{key: row[key] for key in ("epoch", "train_loss", "dev_eer")} for row in records]}
    return settings, weights, evidence


def lock(args):
    rows = read_trials(args.manifest)
    if any(not row.get("group_id") for row in rows) or len({row["group_id"] for row in rows}) < 20:
        raise ValueError("At least 20 real speaker group IDs are required for the paired report")
    arms = {name: arm_snapshot(args.training, arm) for name, arm in ARMS.items()}
    clean, codec = [item[0] for item in arms.values()]
    varied = {"arm", "transform", "train_transform_probability"}
    if ({key: value for key, value in clean.items() if key not in varied}
            != {key: value for key, value in codec.items() if key not in varied}
            or clean["transform"] != "identity" or clean["train_transform_probability"] != 0
            or codec["transform"] != "16k-8k-G711-mulaw-16k" or codec["train_transform_probability"] != 0.5):
        raise ValueError("The two jobs must vary only by the specified codec treatment")
    report = dict(name="ASVspoof 5 Track 1 speaker-paired pilot", split="Fresh external test",
                  provenance=("Balanced ASVspoof 5 English evaluation subset with genuine/spoof pairs by speaker, "
                              "one trial per label per speaker. Selected before scoring. "
                              "Thresholds fixed from the separate ASVspoof 2019 LA calibration split."),
                  dataset="ASVspoof 5", manifest_sha256=sha256(args.manifest), torch=str(torch.__version__),
                  threads=args.threads, primary="M1-Codec minus M1-Clean macro F1",
                  threshold_rule="Fixed using a 5% genuine false-flag target on separate calibration IDs",
                  models={name: arm[2] for name, arm in arms.items()},
                  evaluator_sha256=sha256(Path(__file__)), window_sha256=sha256(Path(__file__).parents[1] / "windows.py"))
    return rows, arms, report


def macro_f1(labels, predicted):
    actual = labels == 0
    a = (2 * np.count_nonzero(actual & predicted)) / max(1, actual.sum() + predicted.sum())
    b = (2 * np.count_nonzero(~actual & ~predicted)) / max(1, (~actual).sum() + (~predicted).sum())
    return float((a+b)/2)


def score(args, trials, arms, report):
    if load_json(args.freeze) != report:
        raise ValueError("Training artifacts, manifest, or scoring config changed since the freeze")
    torch.set_num_threads(args.threads)
    root = args.data.resolve()
    all_scores = {name: [] for name in arms}
    models = {}
    for name, (_, weights, _) in arms.items():
        model = build_model("M1").eval()
        model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True), strict=True)
        score_windows(model, np.zeros(64600, dtype=np.float32), three=False)
        models[name] = model
    seen = set()
    for i, trial in enumerate(trials, 1):
        path = (root / trial["path"]).resolve()
        path.relative_to(root)
        digest = sha256(path)
        if digest in seen:
            raise ValueError(f"Duplicate test audio: {trial['trial_id']}")
        seen.add(digest)
        start = perf_counter()
        waveform = decode_audio(path)
        decode_ms = (perf_counter()-start)*1000
        for name, model in models.items():
            result = score_windows(model, waveform, three=False)
            all_scores[name].append({**trial, "ai_margin": result["ai_margin"], "audio_sha256": digest,
                                     "latency_ms": decode_ms + result["inference_ms"]})
        if i % 16 == 0:
            print(f"Scored {i}/{len(trials)} trials", flush=True)
    args.out.mkdir(parents=True, exist_ok=False)
    labels = np.asarray([int(r["label"]) for r in trials])
    margins, predictions = [], []
    for name, rows in all_scores.items():
        folder = args.out / name
        folder.mkdir()
        score_path = folder / "scores.csv"
        with score_path.open("x", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        margin = np.asarray([row["ai_margin"] for row in rows])
        threshold = report["models"][name]["threshold"]
        margins.append(margin)
        predictions.append(margin >= threshold)
        metrics = evaluate_scores(labels, margin, fallback_threshold_ai_margin=threshold)
        metrics["binary"]["macro_f1"] = macro_f1(labels, predictions[-1])
        metrics.update(operating_threshold_source="separate_cal_5pct", scores_sha256=sha256(score_path),
                       coverage=1, latency_ms=dict(zip(("p50", "p95"), map(float, np.percentile(
                           [row["latency_ms"] for row in rows], [50, 95])))))
        save_evaluation_plots(labels, margin, metrics, folder)
        write_json(folder / "metrics.json", metrics)
    groups = np.asarray([row["group_id"] for row in trials])
    indices = [np.flatnonzero(groups == group) for group in np.unique(groups)]
    rng = np.random.default_rng(7)
    paired = []
    for _ in range(2000):
        boot = np.concatenate([indices[k] for k in rng.integers(len(indices), size=len(indices))])
        paired.append(macro_f1(labels[boot], predictions[1][boot]) - macro_f1(labels[boot], predictions[0][boot]))
    write_json(args.out / "report.json", {**report, "complete": True, "modes": list(arms),
               "trial_count": len(trials), "grouping_unit": "speaker",
               "paired_eer": cluster_bootstrap_ci(labels, margins[0], groups=groups, ai_margin_b=margins[1]),
               "paired_macro_f1": {"delta": macro_f1(labels, predictions[1]) - macro_f1(labels, predictions[0]),
                                   "ci95": np.percentile(paired, [2.5, 97.5]).tolist()}})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "score"))
    parser.add_argument("--training", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--freeze", type=Path, required=True)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    if args.stage == "score" and (args.data is None or args.out is None or args.out.exists()):
        parser.error("score requires --data and a fresh --out directory")
    trials, arms, report = lock(args)
    if args.stage == "freeze":
        write_json(args.freeze, report)
    else:
        score(args, trials, arms, report)


if __name__ == "__main__":
    main()
