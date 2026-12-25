"""Evaluate B0, M1 and M2 with validation calibration serialized before test scoring."""

from argparse import ArgumentParser
from csv import DictReader
import json
from pathlib import Path
from statistics import median
from types import SimpleNamespace

import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")

from detector.evaluate import (CalibrationModel, _load_score_table, cluster_bootstrap_ci,
                               evaluate_scores, fit_logistic_calibration, save_evaluation_plots)
from detector.model import build_model
from tools import score_checkpoints
from v2.m2.model import build_m2

VARIANTS = {"B0", "M1", "M2"}


def checkpoint_metadata(path):
    meta = json.loads(path.with_name("metadata.json").read_text(encoding="utf-8"))
    if meta["sha256"] != score_checkpoints.sha256(path):
        raise ValueError(f"weights SHA-256 mismatch: {path}")
    return meta


def load_weights(path, device):
    meta = checkpoint_metadata(path)
    model = build_m2() if meta["variant"] == "M2" else build_model(meta["variant"])
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
    return model.to(device).eval(), meta, meta["sha256"]


def run_scorer(args, split, out, freeze=None):
    original_loader = score_checkpoints.load_weights
    score_checkpoints.load_weights = load_weights
    try:
        score_checkpoints.score(SimpleNamespace(
            weights=args.weights, manifest=args.manifest, data=args.data, split=split,
            device=args.device, batch=args.batch, workers=args.workers, out=out, freeze=freeze,
        ))
    finally:
        score_checkpoints.load_weights = original_loader


def write_json(path, data):
    with path.open("x", encoding="utf-8") as file:
        json.dump(data, file, indent=2)
        file.write("\n")


def freeze_calibration(args, metadata):
    m2_metadata = metadata["M2"]
    if score_checkpoints.sha256(args.manifest) != m2_metadata["settings"]["manifests"]["cal"]:
        raise ValueError("calibration manifest differs from the frozen M2 train-time manifest")
    best_path = next(path for path in args.weights if score_checkpoints.sha256(path) == m2_metadata["sha256"])
    best = json.loads((best_path.parent.parent / "best.json").read_text(encoding="utf-8"))
    if best["artifact"] != best_path.parent.name or best["epoch"] != m2_metadata["epoch"]:
        raise ValueError("M2 checkpoint must match the published selection-dev best epoch")
    run_scorer(args, "cal", args.out / "scores")
    models = {}
    for variant, meta in metadata.items():
        path = args.out / "scores" / f"{variant}-scores.csv"
        labels, margins, _ = _load_score_table(path)
        fit = fit_logistic_calibration(labels, margins)
        if fit.dev_eer_threshold_ai_margin is None:
            raise ValueError(f"{variant} lacks a development-derived EER operating point")
        models[variant] = {"calibration": fit.to_dict(), "weights_sha256": meta["sha256"],
                           "scores_sha256": score_checkpoints.sha256(path)}
    write_json(args.out / "calibration-freeze.json", {
        "manifest_sha256": score_checkpoints.sha256(args.manifest),
        "models": models, "device_type": args.device, "prior_ai": 0.5,
    })


def test(args, metadata):
    frozen = json.loads(args.calibration_freeze.read_text(encoding="utf-8"))
    if set(frozen["models"]) != VARIANTS or frozen["device_type"] != args.device:
        raise ValueError("calibration record models or scoring device type mismatch")
    for variant, meta in metadata.items():
        if frozen["models"][variant]["weights_sha256"] != meta["sha256"]:
            raise ValueError(f"{variant} weights differ from the calibration record")
    freeze = json.loads(args.test_freeze.read_text(encoding="utf-8"))
    if freeze["calibration_freeze_sha256"] != score_checkpoints.sha256(args.calibration_freeze):
        raise ValueError("test freeze does not match the serialized calibration record")
    if freeze["dataset_role"] not in {"historical", "untouched-final"}:
        raise ValueError("test freeze must identify the dataset role")
    if not str(freeze["dataset_provenance"]).strip():
        raise ValueError("test freeze requires dataset provenance")
    run_scorer(args, "test", args.out / "scores", args.test_freeze)
    comparison = {}
    for variant, meta in metadata.items():
        scores = args.out / "scores" / f"{variant}-scores.csv"
        labels, margins, groups = _load_score_table(scores)
        with scores.open(newline="", encoding="utf-8") as file:
            rows = list(DictReader(file))
        trial_ids = [row["trial_id"] for row in rows]
        median_ms = median(float(row["batch_amortized_model_ms"]) for row in rows)
        comparison[variant] = (trial_ids, labels, margins, groups)
        calibration = CalibrationModel.from_dict(frozen["models"][variant]["calibration"])
        metrics = evaluate_scores(labels, margins, calibration=calibration,
                                  fallback_threshold_ai_margin=calibration.dev_eer_threshold_ai_margin,
                                  prior_ai=frozen["prior_ai"])
        if groups is not None:
            metrics["bootstrap"] = cluster_bootstrap_ci(labels, margins, groups=groups, n_boot=2000, seed=7)
        model_path = next(path for path in args.weights if score_checkpoints.sha256(path) == meta["sha256"])
        model, _, _ = load_weights(model_path, "cpu")
        variant_out = args.out / variant
        variant_out.mkdir()
        metrics.update(batch_amortized_model_ms_median=median_ms,
                       trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
                       checkpoint_size_bytes=model_path.stat().st_size,
                       checkpoint_sha256=meta["sha256"], calibration_model=calibration.to_dict(),
                       dataset_role=freeze["dataset_role"], dataset_provenance=freeze["dataset_provenance"],
                       test_freeze_sha256=score_checkpoints.sha256(args.test_freeze))
        if args.official_keys:
            from pandas import read_csv
            from tools.benchmark import official_2019

            if score_checkpoints.sha256(args.official_keys) != freeze["official_keys_sha256"] or (
                score_checkpoints.sha256(args.official_asv) != freeze["official_asv_sha256"]
            ):
                raise ValueError("official LA protocol or ASV scores differ from the freeze record")
            metrics["official"] = official_2019(read_csv(scores), args.official_keys, args.official_asv)
        write_json(variant_out / "metrics.json", metrics)
        save_evaluation_plots(labels, margins, metrics, variant_out)
    ids, labels, margins, groups = comparison["M2"]
    paired = {}
    for baseline in ("B0", "M1"):
        previous_ids, previous_labels, previous_margins, _ = comparison[baseline]
        if ids != previous_ids or not np.array_equal(labels, previous_labels):
            raise ValueError("paired evaluation trial identities or labels differ")
        paired[f"M2_minus_{baseline}"] = cluster_bootstrap_ci(
            labels, previous_margins, groups=groups, ai_margin_b=margins, n_boot=2000, seed=7)
    write_json(args.out / "paired_eer.json", paired)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["calibrate", "test"])
    parser.add_argument("--weights", type=Path, nargs=3, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--batch", type=int, default=12)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--calibration-freeze", type=Path)
    parser.add_argument("--test-freeze", type=Path)
    parser.add_argument("--official-keys", type=Path)
    parser.add_argument("--official-asv", type=Path)
    args = parser.parse_args()
    if bool(args.official_keys) != bool(args.official_asv):
        parser.error("official LA metrics require both official protocol and ASV score paths")
    if args.out.exists():
        parser.error("use a fresh evaluation output directory")
    if args.mode == "test" and (not args.calibration_freeze or not args.test_freeze):
        parser.error("test requires both --calibration-freeze and --test-freeze")
    metadata = {meta["variant"]: meta for meta in map(checkpoint_metadata, args.weights)}
    if set(metadata) != VARIANTS:
        parser.error("one verified checkpoint is required for each of B0, M1, M2")
    if args.mode == "calibrate":
        freeze_calibration(args, metadata)
    else:
        test(args, metadata)


if __name__ == "__main__":
    main()
