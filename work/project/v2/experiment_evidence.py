"""Read training and selection evidence from the frozen Kaggle run artifacts."""

from collections import Counter
import csv
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import precision_recall_curve, roc_curve

from detector.evaluate import compute_binary_metrics, evaluate_scores


RUNS = {
    "B0": "b0-kaggle-384730896/b0-s7-e6",
    "M1": "m1-kaggle-384752375/m1-s7-e6",
    "M2": "m2-kaggle-385020012/m2-gate-s7-e6",
}


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def read_trials(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8-sig") as source:
        return list(csv.DictReader(source))


def compact_curve(x: np.ndarray, y: np.ndarray) -> list[list[float]]:
    """Retain endpoints and limit browser payload while preserving numerical metrics."""
    indices = np.linspace(0, len(x) - 1, min(len(x), 360), dtype=int)
    return np.column_stack((x[indices], y[indices])).round(5).tolist()


def selection_result(path: Path, best: dict, selected: list[dict]) -> dict:
    rows = read_trials(path)
    labels = np.array([int(row["label"]) for row in rows])
    expected = {row["trial_id"]: int(row["label"]) for row in selected}
    actual = {row["trial_id"]: int(row["label"]) for row in rows}
    if len(rows) != len(expected) or expected != actual:
        raise ValueError(f"Selection score labels or trial identities differ: {path}")
    scores = np.array([float(row["logit_spoof"]) - float(row["logit_bona_fide"]) for row in rows])
    stats = evaluate_scores(labels, scores)
    bona_fpr, bona_tpr, _ = roc_curve(labels, -scores)
    train_eer = float(np.interp(0, bona_fpr - (1 - bona_tpr), bona_fpr))
    if not np.isclose(train_eer, best["dev_eer"]):
        raise ValueError(f"Selection EER differs from the checkpoint pointer: {path}")
    fpr, tpr, _ = roc_curve(labels == 0, scores)
    precision, recall, _ = precision_recall_curve(labels == 0, scores)
    limits = np.histogram_bin_edges(scores, bins=24)
    distributions = []
    for label in (1, 0):
        counts, _ = np.histogram(scores[labels == label], bins=limits)
        distributions.append(counts.tolist())
    return {
        **{key: stats[key] for key in ("n_trials", "n_bonafide", "n_spoof", "roc_auc", "pr_auc")},
        "eer": train_eer,
        "operating_threshold_source": "raw_argmax",
        "binary": compute_binary_metrics(labels, scores, 0.0),
        "curves": {"roc_curve": compact_curve(fpr, tpr), "pr_curve": compact_curve(recall, precision)},
        "histogram": {"limits": limits.tolist(), "counts": distributions},
    }


def experiment_evidence(root: Path) -> dict:
    records = {}
    for variant, relative in RUNS.items():
        directory = root / "runs" / relative
        if not (directory / "best.json").is_file():
            continue
        best = read_json(directory / "best.json")
        epochs = [read_json(path) for path in sorted(directory.glob("epoch-*/metadata.json"))]
        if not epochs:
            continue
        manifests = {name: read_trials(directory / f"{name}.csv") for name in ("train", "select", "cal")}
        counts = {}
        for name, manifest in manifests.items():
            classes = Counter(row["label"] for row in manifest)
            counts[name] = {"trials": len(manifest), "bona_fide": classes["1"], "spoof": classes["0"]}
        score_file = directory / best["artifact"] / "select-scores.csv"
        records[variant] = {
            "source": score_file.relative_to(root).as_posix(),
            "seed": epochs[0]["seed"],
            "parameters": epochs[0]["parameters"],
            "best_epoch": best["epoch"],
            "epochs": [{key: record[key] for key in ("epoch", "train_loss", "dev_eer")} for record in epochs],
            "splits": counts,
            "selection": selection_result(score_file, best, manifests["select"]),
        }
    return {"training_runs": records}
