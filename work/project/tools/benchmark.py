"""Freeze grouped calibration and create auditable paired benchmark summaries."""

import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from detector.evaluate import (
    CalibrationModel, cluster_bootstrap_ci, evaluate_scores,
    fit_logistic_calibration, save_evaluation_plots,
)
from detector.upstream import evaluation as official


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def write_json(path, payload):
    with path.open("x", encoding="utf-8") as file:
        json.dump(payload, file, indent=2, allow_nan=False)


def table(path, split):
    rows = pd.read_csv(path, keep_default_na=False)
    required = {"trial_id", "label", "split", "group_id", "ai_margin"}
    if not required.issubset(rows.columns):
        raise ValueError("score table lacks identifiers or score fields")
    if set(rows["split"]) != {split} or not rows.trial_id.is_unique:
        raise ValueError(f"expected unique score rows solely from split {split}")
    if not np.isfinite(rows.ai_margin).all() or set(rows.label) != {0, 1}:
        raise ValueError("invalid scores or class membership")
    return rows.sort_values("trial_id")


def equal_prior_diagnostics(labels, probabilities):
    correct = 1 - labels
    probability = np.clip(probabilities, 1e-12, 1 - 1e-12)
    weight = np.where(labels == 1, .5 / np.count_nonzero(labels),
                      .5 / np.count_nonzero(labels == 0))
    brier = np.sum(weight * (probability - correct) ** 2)
    nll = -np.sum(weight * (correct * np.log(probability) + (1-correct) * np.log1p(-probability)))
    ordered = np.argsort(probability, kind="stable")
    ece = sum(abs(np.sum(weight[idx] * (probability[idx] - correct[idx])))
              for idx in np.array_split(ordered, 10))
    return float(brier), float(nll), float(ece)


def calibrate(args):
    rows = table(args.scores, "cal")
    labels = rows.label.to_numpy()
    raw = rows.ai_margin.to_numpy()
    groups = rows.group_id.to_numpy()
    fitted = fit_logistic_calibration(labels, raw)
    predictions = np.full(raw.size, np.nan)
    if 2 <= len(set(groups)) and not any(g == "" for g in groups):
        gkf = GroupKFold(n_splits=min(4, len(set(groups))))
        for train, hold in gkf.split(raw, labels, groups=groups):
            fold = fit_logistic_calibration(labels[train], raw[train])
            if np.isfinite([fold.slope, fold.intercept]).all() and fold.slope > 0:
                predictions[hold] = fold.predict_p_ai(-raw[hold])
    if np.isfinite(predictions).all() and fitted.slope > 0 and np.isfinite(fitted.intercept):
        brier, nll, ece = equal_prior_diagnostics(labels, predictions)
        valid = brier < 0.25 and ece <= 0.10
        reason = "grouped out-of-fold calibration passed" if valid else "grouped calibration gate failed"
        fitted = replace(fitted, valid=valid, reason=reason, brier=brier, nll=nll, ece=ece)
    else:
        fitted = replace(fitted, valid=False, reason="insufficient grouped calibration evidence",
                         brier=None, nll=None, ece=None)
    width = None
    if fitted.dev_eer_threshold_ai_margin is not None:
        width = float(np.quantile(np.abs(raw - fitted.dev_eer_threshold_ai_margin), .1))
    payload = dict(fitted.to_dict(), weights_sha256=digest(args.weights), scores_sha256=digest(args.scores),
                   fit_split="cal", method="balanced affine logistic + grouped OOF validation",
                   group_count=len(set(groups)), raw_uncertainty_halfwidth=width)
    write_json(args.out, payload)
    print(json.dumps(payload, indent=2))


def official_2019(rows, keys, asv_file):
    official_trials = {}
    for line in keys.read_text().splitlines():
        _, utt, _, attack, label = line.split()
        official_trials[utt] = (attack, int(label == "bonafide"))
    actual = dict(zip(rows.trial_id, zip(rows.generator, rows.label)))
    if actual != official_trials:
        raise ValueError("official 2019 scoring requires exactly the untouched official eval trials")
    asv = np.genfromtxt(asv_file, dtype=str)
    scores = asv[:, 2].astype(float)
    target, non, spoof = (scores[asv[:, 1] == label] for label in ("target", "nontarget", "spoof"))
    _, threshold = official.compute_eer(target, non)
    rates = official.obtain_asv_error_rates(target, non, spoof, threshold)
    costs = {"Pspoof": .05, "Ptar": .95 * .99, "Pnon": .95 * .01,
             "Cmiss_asv": 1, "Cfa_asv": 10, "Cmiss_cm": 1, "Cfa_cm": 10}
    genuine = rows.loc[rows.label == 1, "logit_bona_fide"].to_numpy()
    fake = rows.loc[rows.label == 0, "logit_bona_fide"].to_numpy()
    curve, _ = official.compute_tDCF(genuine, fake, *rates, costs, print_cost=False)
    error, _ = official.compute_eer(genuine, fake)
    return {"official_2019_eer_bona_logit": float(error), "official_2019_min_tDCF": float(curve.min())}


def analyze(args):
    left = table(args.b0, "test")
    right = table(args.m1, "test")
    alignment = ["trial_id", "label", "group_id"]
    if not left[alignment].reset_index(drop=True).equals(right[alignment].reset_index(drop=True)):
        raise ValueError("model trials, labels or uncertainty groups do not match")
    frozen = json.loads(args.freeze.read_text(encoding="utf-8"))
    recorded_cal = frozen["calibration_sha256"]
    attestation = json.loads(args.scoring.read_text(encoding="utf-8"))
    if (attestation["manifest_sha256"] != frozen["manifest_sha256"]
            or sorted(entry["sha256"] for entry in attestation["models"].values()) != sorted(frozen["weights_sha256"])):
        raise ValueError("scoring provenance failed its freeze check")
    args.out.mkdir(parents=True, exist_ok=False)
    labels, groups = left.label.to_numpy(), left.group_id.to_numpy()
    comparison = cluster_bootstrap_ci(labels, left.ai_margin, groups=groups,
                                      ai_margin_b=right.ai_margin, n_boot=args.n_boot)
    summary = dict(dataset=args.name, trials=len(left), groups=len(set(groups)),
                   freeze_sha256=digest(args.freeze), paired_bootstrap=comparison)
    for variant, rows, path, cal_path in zip(("B0", "M1"), (left, right),
                                            (args.b0, args.m1), (args.b0_cal, args.m1_cal)):
        verified = attestation["models"][variant]
        calibration_data = json.loads(cal_path.read_text(encoding="utf-8"))
        if (digest(path) != verified["scores_sha256"] or digest(cal_path) != recorded_cal[variant]
                or calibration_data["weights_sha256"] != verified["sha256"]):
            raise ValueError(f"{variant} scores or calibration failed hash validation")
        cal = CalibrationModel.from_dict(calibration_data)
        metrics = evaluate_scores(labels, rows.ai_margin, calibration=cal,
                                  fallback_threshold_ai_margin=cal.dev_eer_threshold_ai_margin)
        metrics.update(dataset=args.name, model=variant, weights_sha256=verified["sha256"])
        if args.keys and args.asv:
            metrics.update(official_2019(rows, args.keys, args.asv))
        binary = metrics.get("binary")
        if binary:
            spoof_rows = rows[rows.label == 0]
            metrics["spoof_generator_slices"] = {
                str(key): {"spoof_trials": len(group),
                           "fnr": float(np.mean(group.ai_margin < binary["threshold_ai_margin"]))}
                for key, group in spoof_rows.groupby("generator")
            }
        destination = args.out / variant
        destination.mkdir()
        write_json(destination / "metrics.json", metrics)
        save_evaluation_plots(labels, rows.ai_margin.to_numpy(), metrics, destination)
        summary[variant] = {"eer": metrics["eer"], "mindcf": metrics["mindcf"],
                            "accuracy": binary["accuracy"] if binary else None,
                            "fpr": binary["fpr"] if binary else None}
    summary["delta_eer_m1_minus_b0"] = summary["M1"]["eer"] - summary["B0"]["eer"]
    write_json(args.out / "comparison.json", summary)
    print(json.dumps(summary, indent=2))


def plot_training(args):
    histories = [sorted((json.loads(path.read_text()) for path in root.glob("epoch-*/metadata.json")),
                        key=lambda row: row["epoch"]) for root in args.runs]
    if any(not rows for rows in histories):
        raise ValueError("each run must have recorded epoch metadata")
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), layout="constrained")
    for rows in histories:
        x = [row["epoch"] for row in rows]
        axes[0].plot(x, [row["train_loss"] for row in rows], marker="o", label=rows[0]["variant"])
        axes[1].plot(x, [100 * row["dev_eer"] for row in rows], marker="o", label=rows[0]["variant"])
    for ax, title, ylabel in zip(axes, ("Training objective", "Checkpoint selection"),
                                 ("Weighted cross-entropy", "Selection EER (%)")):
        ax.set(title=title, xlabel="Epoch", ylabel=ylabel)
        ax.legend()
        ax.grid(alpha=.2)
    fig.savefig(args.out, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    cal = sub.add_parser("calibrate")
    for flag in ("scores", "weights", "out"):
        cal.add_argument(f"--{flag}", type=Path, required=True)
    cmp = sub.add_parser("compare")
    for flag in ("b0", "m1", "b0-cal", "m1-cal", "out", "freeze", "scoring"):
        cmp.add_argument(f"--{flag}", type=Path, required=True)
    cmp.add_argument("--name", required=True)
    cmp.add_argument("--keys", type=Path)
    cmp.add_argument("--asv", type=Path)
    cmp.add_argument("--n-boot", type=int, default=2000)
    graph = sub.add_parser("training-plot")
    graph.add_argument("--runs", type=Path, nargs="+", required=True)
    graph.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    {"calibrate": calibrate, "compare": analyze, "training-plot": plot_training}[args.action](args)


if __name__ == "__main__":
    main()
