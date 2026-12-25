"""Freeze and score a labeled external corpus on identical trials for all four modes."""

import argparse
import csv
import json
from pathlib import Path
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from detector.data import decode_audio
from detector.evaluate import (cluster_bootstrap_ci, evaluate_scores, plot_confusion_matrix,
                               plot_pr_curve, plot_roc_curve, plot_score_distribution)
from tools.score_checkpoints import sha256
from v2.m2.evaluate_frozen import load_weights
from v3.windows import score_windows

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = {
    "B0": "checkpoints/B0/weights.pt",
    "M1": "checkpoints/M1/weights.pt",
    "M2": "runs/m2-kaggle-385020012/m2-gate-s7-e6/epoch-006/weights.pt",
}
MODES = {"B0": "B0", "M1": "M1", "M1-3W": "M1", "M2": "M2"}


def write_json(path, contents):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(contents, stream, indent=2, allow_nan=False)
        stream.write("\n")


def policy():
    """Lock a shared argmax diagnostic and a separate archived-policy check."""
    weights = {model: sha256(ROOT / path) for model, path in WEIGHTS.items()}
    thresholds = dict.fromkeys(MODES, 0.0)
    archived_thresholds = {}
    calibration = {}
    for model in ("B0", "M1"):
        path = (ROOT / WEIGHTS[model]).with_name("calibration.json")
        saved = json.loads(path.read_text(encoding="utf-8"))
        if not saved["valid"] or saved["weights_sha256"] != weights[model] or saved["slope"] <= 0:
            raise ValueError(f"Unusable archived calibration for {model}")
        archived_thresholds[model] = saved["intercept"] / saved["slope"]
        calibration[model] = sha256(path)
    sources = (Path(__file__), Path(__file__).with_name("windows.py"), ROOT / "detector/model.py",
               ROOT / "detector/upstream/AASIST.py", ROOT / "v2/m2/model.py", ROOT / "detector/data.py",
               ROOT / "detector/evaluate.py")
    return {"weights_sha256": weights, "calibration_sha256": calibration,
            "source_sha256": {p.relative_to(ROOT).as_posix(): sha256(p) for p in sources},
            "thresholds": thresholds, "archived_thresholds": archived_thresholds,
            "score": "logit_spoof - logit_bona_fide; higher = spoof",
            "primary_comparison": "M1-3W minus M1 EER; both share frozen M1 weights",
            "threshold_rule": "Raw margin >= 0 for spoof on all modes, plus archived B0/M1 LLR=0 audit"}


def read_trials(path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    ids = [row["trial_id"] for row in rows]
    paths = [row["path"] for row in rows]
    if (not rows or not all(ids) or len(ids) != len(set(ids)) or not all(paths)
            or len(paths) != len(set(paths)) or {r["label"] for r in rows} != {"0", "1"}
            or {r["split"] for r in rows} != {"test"}):
        raise ValueError("Require both labels with unique, nonempty trial IDs and paths; all rows must be test")
    return rows


def report_metrics(labels, scored, threshold, archived_threshold, output):
    margins = np.array([row["ai_margin"] for row in scored])
    metrics = evaluate_scores(labels, margins, fallback_threshold_ai_margin=threshold)
    if threshold is not None:
        metrics["operating_threshold_source"] = "raw_argmax"
        binary = metrics["binary"]
        tp, tn, fp, fn = (binary[key] for key in ("tp", "tn", "fp", "fn"))
        true_f1 = 2 * tn / (2 * tn + fp + fn)
        fake_f1 = 2 * tp / (2 * tp + fp + fn)
        binary.update(macro_f1=(true_f1 + fake_f1) / 2, genuine_f1=true_f1,
                      genuine_precision=tn / (tn + fn) if tn + fn else None,
                      genuine_recall=tn / (tn + fp), spoof_f1=fake_f1)
    if archived_threshold is not None:
        from detector.evaluate import compute_binary_metrics
        metrics["archived_threshold_audit"] = compute_binary_metrics(labels, margins, archived_threshold)
    metrics["latency_ms"] = dict(zip(("p50", "p95"), map(float, np.percentile(
        [r["latency_ms"] for r in scored], [50, 95]))))
    metrics["coverage"] = len(scored) / len(labels)
    metrics["multi_window_trials"] = sum(len(json.loads(r["windows"])) > 1 for r in scored)
    figures = {"roc_curve": plot_roc_curve(labels, margins), "pr_curve": plot_pr_curve(labels, margins),
               "score_distribution": plot_score_distribution(labels, margins, threshold_ai_margin=threshold)}
    if metrics["binary"] is not None:
        figures["confusion_matrix"] = plot_confusion_matrix(metrics["binary"])
    output.mkdir()
    with (output / "scores.csv").open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(scored[0]))
        writer.writeheader()
        writer.writerows(scored)
    metrics["scores_sha256"] = sha256(output / "scores.csv")
    for kind, figure in figures.items():
        figure.savefig(output / f"{kind}.png", dpi=150)
        plt.close(figure)
    write_json(output / "metrics.json", metrics)
    return margins


def score(args):
    frozen = json.loads(args.freeze.read_text(encoding="utf-8"))
    current = {**policy(), "manifest_sha256": sha256(args.manifest), "name": args.name,
               "provenance": args.provenance, "device": args.device, "threads": args.threads,
               "torch": torch.__version__}
    if current != frozen:
        raise ValueError("Evaluation no longer matches the frozen configuration")
    trials = read_trials(args.manifest)
    root = args.data.resolve()
    paths = [(root / row["path"]).resolve() for row in trials]
    for path in paths:
        path.relative_to(root)
        if not path.is_file():
            raise FileNotFoundError(path)
    torch.set_num_threads(args.threads)
    models = {name: load_weights(ROOT / path, args.device)[0] for name, path in WEIGHTS.items()}
    # Warm up each candidate outside timing. Per-trial latency includes decoding and its scorer.
    for mode, name in MODES.items():
        score_windows(models[name], np.zeros(130000, dtype=np.float32), three=mode == "M1-3W", device=args.device)
    results = {mode: [] for mode in MODES}
    digests = set()
    for index, (row, path) in enumerate(zip(trials, paths), 1):
        digest = sha256(path)
        if digest in digests:
            raise ValueError(f"Duplicate audio bytes at trial {row['trial_id']}")
        digests.add(digest)
        start = perf_counter()
        audio = decode_audio(path)
        decode_ms = (perf_counter() - start) * 1000
        for mode, name in MODES.items():
            value = score_windows(models[name], audio, three=mode == "M1-3W", device=args.device)
            results[mode].append({**row, "audio_sha256": digest, "ai_margin": value["ai_margin"],
                                  "latency_ms": decode_ms + value["inference_ms"],
                                  "windows": json.dumps(value["windows"], separators=(",", ":"))})
        if index % 20 == 0:
            print(f"Scored {index}/{len(trials)} trials", flush=True)
    labels = np.array([int(row["label"]) for row in trials])
    args.out.mkdir(parents=True, exist_ok=False)
    margins = {mode: report_metrics(labels, rows, frozen["thresholds"][mode],
                                   frozen["archived_thresholds"].get(mode), args.out / mode)
               for mode, rows in results.items()}
    groups = [row.get("group_id") for row in trials]
    paired = None
    if all(groups) and len(set(groups)) >= 20:
        paired = cluster_bootstrap_ci(labels, margins["M1"], groups=groups,
                                      ai_margin_b=margins["M1-3W"], n_boot=2000, seed=7)
    write_json(args.out / "report.json", {**frozen, "split": "External labeled pilot",
               "trial_count": len(trials), "test_freeze_sha256": sha256(args.freeze),
               "paired_eer": paired, "modes": list(MODES), "complete": True})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "score"))
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--freeze", type=Path, required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--provenance", required=True)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    if args.action == "freeze":
        read_trials(args.manifest)
        write_json(args.freeze, {**policy(), "manifest_sha256": sha256(args.manifest), "name": args.name,
                                 "provenance": args.provenance, "device": args.device, "threads": args.threads,
                                 "torch": torch.__version__})
    else:
        if args.data is None or args.out is None or args.out.exists():
            parser.error("scoring requires --data and a fresh --out directory")
        score(args)


if __name__ == "__main__":
    main()
