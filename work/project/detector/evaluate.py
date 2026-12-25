"""Standalone evaluation, grouped calibration, uncertainty, and plotting."""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    auc,
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

from detector.upstream.evaluation import compute_det_curve, compute_eer

TRACK1_PI_SPOOF = 0.05
TRACK1_C_MISS = 1.0
TRACK1_C_FA = 10.0
DEFAULT_UNCERTAINTY_BAND = (0.35, 0.65)
CALIBRATION_MAX_BRIER = 0.25
CALIBRATION_MAX_ECE = 0.10


@dataclass(frozen=True)
class CalibrationModel:
    """Affine logistic calibration mapping bona fide margin to equal-prior LLR."""

    slope: float
    intercept: float
    valid: bool
    reason: str
    n_samples: int
    n_bonafide: int
    n_spoof: int
    brier: float | None = None
    nll: float | None = None
    ece: float | None = None
    dev_eer_threshold_ai_margin: float | None = None
    raw_uncertainty_halfwidth: float | None = None
    weights_sha256: str | None = None

    def predict_llr(self, bona_margin: np.ndarray) -> np.ndarray:
        """Return calibrated log-likelihood ratio (higher = more bona fide)."""
        return self.slope * np.asarray(bona_margin, dtype=np.float64) + self.intercept

    def predict_p_ai(self, bona_margin: np.ndarray, prior_ai: float = 0.5) -> np.ndarray:
        """Return posterior P(AI) under the specified prior."""
        llr = self.predict_llr(bona_margin)
        log_prior_odds_ai = math.log(prior_ai / (1.0 - prior_ai))
        logit_ai = -llr + log_prior_odds_ai
        return _sigmoid(logit_ai)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "CalibrationModel":
        return cls(
            slope=float(data["slope"]),
            intercept=float(data["intercept"]),
            valid=bool(data["valid"]),
            reason=str(data["reason"]),
            n_samples=int(data["n_samples"]),
            n_bonafide=int(data["n_bonafide"]),
            n_spoof=int(data["n_spoof"]),
            brier=None if data.get("brier") is None else float(data["brier"]),
            nll=None if data.get("nll") is None else float(data["nll"]),
            ece=None if data.get("ece") is None else float(data["ece"]),
            dev_eer_threshold_ai_margin=(
                None
                if data.get("dev_eer_threshold_ai_margin") is None
                else float(data["dev_eer_threshold_ai_margin"])
            ),
            raw_uncertainty_halfwidth=(
                None
                if data.get("raw_uncertainty_halfwidth") is None
                else float(data["raw_uncertainty_halfwidth"])
            ),
            weights_sha256=(
                None
                if data.get("weights_sha256") is None
                else str(data["weights_sha256"])
            ),
        )


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    return np.where(x >= 0, 1.0 / (1.0 + np.exp(-x)), np.exp(x) / (1.0 + np.exp(x)))


def _softplus(x: np.ndarray) -> np.ndarray:
    return np.logaddexp(0.0, np.asarray(x, dtype=np.float64))


def validate_scores_and_labels(
    labels: Sequence[int] | np.ndarray,
    ai_margin: Sequence[float] | np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Validate label convention (spoof=0, bona_fide=1) and finite AI margins."""
    y = np.asarray(labels, dtype=np.int64)
    s = np.asarray(ai_margin, dtype=np.float64)
    if y.ndim != 1 or s.ndim != 1 or y.shape[0] != s.shape[0]:
        raise ValueError("labels and ai_margin must be 1-D arrays of equal length.")
    if y.size == 0:
        raise ValueError("Empty evaluation set.")
    if not np.all(np.isin(y, (0, 1))):
        raise ValueError("Labels must be integer spoof=0 or bona_fide=1.")
    if not np.all(np.isfinite(s)):
        raise ValueError("ai_margin contains non-finite values.")
    return y, s


def compute_mindcf(
    bona_scores: np.ndarray,
    spoof_scores: np.ndarray,
    pi_spoof: float = TRACK1_PI_SPOOF,
    c_miss: float = TRACK1_C_MISS,
    c_fa: float = TRACK1_C_FA,
) -> tuple[float, float]:
    """Compute standalone normalized minDCF and its bona_margin threshold."""
    frr, far, thresholds = compute_det_curve(bona_scores, spoof_scores)
    c1 = c_miss * (1.0 - pi_spoof)
    c2 = c_fa * pi_spoof
    norm = min(c1, c2)
    dcf_curve = (c1 * frr + c2 * far) / norm
    idx = int(np.argmin(dcf_curve))
    return float(dcf_curve[idx]), float(thresholds[idx])


def compute_actdcf(
    bona_llr: np.ndarray,
    spoof_llr: np.ndarray,
    pi_spoof: float = TRACK1_PI_SPOOF,
    c_miss: float = TRACK1_C_MISS,
    c_fa: float = TRACK1_C_FA,
) -> tuple[float, float]:
    """Compute normalized actDCF at the Bayes LLR threshold."""
    tau = math.log((c_fa * pi_spoof) / (c_miss * (1.0 - pi_spoof)))
    p_miss = float(np.mean(bona_llr < tau))
    p_fa = float(np.mean(spoof_llr >= tau))
    c1 = c_miss * (1.0 - pi_spoof)
    c2 = c_fa * pi_spoof
    act_dcf = (c1 * p_miss + c2 * p_fa) / min(c1, c2)
    return float(act_dcf), float(tau)


def compute_cllr(bona_llr: np.ndarray, spoof_llr: np.ndarray) -> float:
    """Compute Cllr in bits using numerically stable softplus."""
    ln2 = math.log(2.0)
    c_bona = float(np.mean(_softplus(-bona_llr) / ln2))
    c_spoof = float(np.mean(_softplus(spoof_llr) / ln2))
    return 0.5 * (c_bona + c_spoof)


def compute_calibration_diagnostics(
    labels: np.ndarray,
    p_ai: np.ndarray,
    n_bins: int = 10,
) -> dict[str, Any]:
    """Compute Brier, NLL, and equal-frequency ECE with AI as positive (1 - label)."""
    y_ai = 1.0 - labels.astype(np.float64)
    p = np.clip(np.asarray(p_ai, dtype=np.float64), 1e-12, 1.0 - 1e-12)
    brier = float(np.mean((p - y_ai) ** 2))
    nll = float(-np.mean(y_ai * np.log(p) + (1.0 - y_ai) * np.log(1.0 - p)))

    # Equal-frequency bins over sorted predictions
    order = np.argsort(p, kind="mergesort")
    bins = np.array_split(order, min(n_bins, len(order)))
    ece = 0.0
    bin_rows: list[dict[str, float | int]] = []
    n_total = len(p)
    for b_idx, idx in enumerate(bins):
        if len(idx) == 0:
            continue
        conf = float(np.mean(p[idx]))
        acc = float(np.mean(y_ai[idx]))
        weight = len(idx) / n_total
        ece += weight * abs(acc - conf)
        bin_rows.append(
            {
                "bin": b_idx,
                "count": int(len(idx)),
                "mean_p_ai": conf,
                "empirical_ai_freq": acc,
            }
        )
    return {"brier": brier, "nll": nll, "ece": float(ece), "bins": bin_rows}


def fit_logistic_calibration(
    labels: Sequence[int] | np.ndarray,
    ai_margin: Sequence[float] | np.ndarray,
    c_reg: float = 1.0,
) -> CalibrationModel:
    """Fit class-balanced logistic calibration on bona_margin -> equal-prior LLR."""
    y, s = validate_scores_and_labels(labels, ai_margin)
    bona_margin = -s
    n_bona = int(np.sum(y == 1))
    n_spoof = int(np.sum(y == 0))
    n_total = int(y.size)

    dev_eer_bona_thr: float | None = None
    if n_bona > 0 and n_spoof > 0:
        _, dev_eer_bona_thr = compute_eer(bona_margin[y == 1], bona_margin[y == 0])
    dev_eer_ai_thr = None if dev_eer_bona_thr is None else float(-dev_eer_bona_thr)

    if n_bona < 2 or n_spoof < 2 or np.std(bona_margin) == 0.0:
        return CalibrationModel(
            slope=0.0,
            intercept=0.0,
            valid=False,
            reason="Insufficient class counts or zero score variance on calibration split.",
            n_samples=n_total,
            n_bonafide=n_bona,
            n_spoof=n_spoof,
            dev_eer_threshold_ai_margin=dev_eer_ai_thr,
        )

    # Fit P(y=1 | bona_margin) with balanced class weights -> targets equal-prior LLR
    clf = LogisticRegression(C=c_reg, class_weight="balanced", solver="lbfgs", max_iter=1000)
    clf.fit(bona_margin.reshape(-1, 1), y)
    slope = float(clf.coef_[0, 0])
    intercept = float(clf.intercept_[0])

    if not math.isfinite(slope) or not math.isfinite(intercept) or slope <= 0.0:
        return CalibrationModel(
            slope=slope,
            intercept=intercept,
            valid=False,
            reason="Calibration slope is non-positive or non-finite on bona_margin.",
            n_samples=n_total,
            n_bonafide=n_bona,
            n_spoof=n_spoof,
            dev_eer_threshold_ai_margin=dev_eer_ai_thr,
        )

    model = CalibrationModel(
        slope=slope,
        intercept=intercept,
        valid=True,
        reason="ok",
        n_samples=n_total,
        n_bonafide=n_bona,
        n_spoof=n_spoof,
        dev_eer_threshold_ai_margin=dev_eer_ai_thr,
    )
    p_ai = model.predict_p_ai(bona_margin, prior_ai=0.5)
    diag = compute_calibration_diagnostics(y, p_ai, n_bins=10)
    gates_ok = diag["brier"] < CALIBRATION_MAX_BRIER and diag["ece"] <= CALIBRATION_MAX_ECE
    reason = (
        "ok"
        if gates_ok
        else f"Failed calibration gates (Brier={diag['brier']:.4f}, ECE={diag['ece']:.4f})."
    )
    return CalibrationModel(
        slope=slope,
        intercept=intercept,
        valid=gates_ok,
        reason=reason,
        n_samples=n_total,
        n_bonafide=n_bona,
        n_spoof=n_spoof,
        brier=diag["brier"],
        nll=diag["nll"],
        ece=diag["ece"],
        dev_eer_threshold_ai_margin=dev_eer_ai_thr,
    )


def _safe_ratio(num: float, den: float) -> float | None:
    return None if den == 0 else float(num / den)


def compute_binary_metrics(
    labels: np.ndarray,
    ai_margin: np.ndarray,
    threshold_ai_margin: float,
) -> dict[str, Any]:
    """Compute confusion matrix and binary classification metrics (AI=0 is positive)."""
    y_ai = (labels == 0).astype(np.int64)
    # Ties assigned to AI per S08
    pred_ai = (ai_margin >= threshold_ai_margin).astype(np.int64)

    tp = int(np.sum((y_ai == 1) & (pred_ai == 1)))
    tn = int(np.sum((y_ai == 0) & (pred_ai == 0)))
    fp = int(np.sum((y_ai == 0) & (pred_ai == 1)))
    fn = int(np.sum((y_ai == 1) & (pred_ai == 0)))
    total = tp + tn + fp + fn

    tpr = _safe_ratio(tp, tp + fn)
    tnr = _safe_ratio(tn, tn + fp)
    precision = _safe_ratio(tp, tp + fp)
    fpr = _safe_ratio(fp, fp + tn)
    fnr = _safe_ratio(fn, fn + tp)
    acc = _safe_ratio(tp + tn, total)
    bal_acc = None if (tpr is None or tnr is None) else 0.5 * (tpr + tnr)
    f1 = _safe_ratio(2 * tp, 2 * tp + fp + fn)
    mcc_den = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = _safe_ratio(tp * tn - fp * fn, mcc_den)

    row_norm = [
        [_safe_ratio(tn, tn + fp), _safe_ratio(fp, tn + fp)],
        [_safe_ratio(fn, fn + tp), _safe_ratio(tp, fn + tp)],
    ]
    return {
        "threshold_ai_margin": float(threshold_ai_margin),
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "accuracy": acc,
        "balanced_accuracy": bal_acc,
        "precision": precision,
        "recall": tpr,
        "specificity": tnr,
        "f1": f1,
        "fpr": fpr,
        "fnr": fnr,
        "mcc": mcc,
        "confusion_matrix_row_norm": row_norm,
    }


def evaluate_scores(
    labels: Sequence[int] | np.ndarray,
    ai_margin: Sequence[float] | np.ndarray,
    calibration: CalibrationModel | None = None,
    fallback_threshold_ai_margin: float | None = None,
    prior_ai: float = 0.5,
) -> dict[str, Any]:
    """Compute full S08 standalone metrics for a single score vector."""
    y, s = validate_scores_and_labels(labels, ai_margin)
    bona_margin = -s
    y_ai = (y == 0).astype(np.int64)
    n_bona = int(np.sum(y == 1))
    n_spoof = int(np.sum(y == 0))

    result: dict[str, Any] = {
        "n_trials": int(y.size),
        "n_bonafide": n_bona,
        "n_spoof": n_spoof,
        "ai_prevalence": float(np.mean(y_ai)),
        "calibration_available": bool(calibration is not None and calibration.valid),
        "calibration_reason": (
            "not_provided" if calibration is None else calibration.reason
        ),
    }

    if n_bona == 0 or n_spoof == 0:
        result.update(
            {
                "eer": None,
                "eer_threshold_ai_margin": None,
                "mindcf": None,
                "mindcf_threshold_ai_margin": None,
                "roc_auc": None,
                "pr_auc": None,
                "average_precision": None,
                "actdcf": None,
                "cllr": None,
                "brier": None,
                "nll": None,
                "ece": None,
                "reliability_bins": [],
                "binary": None,
            }
        )
        return result

    bona_scores = bona_margin[y == 1]
    spoof_scores = bona_margin[y == 0]
    eer, eer_bona_thr = compute_eer(bona_scores, spoof_scores)
    mindcf, mindcf_bona_thr = compute_mindcf(bona_scores, spoof_scores)

    roc_auc = float(roc_auc_score(y_ai, s))
    prec_curve, rec_curve, _ = precision_recall_curve(y_ai, s)
    pr_auc = float(auc(rec_curve, prec_curve))
    avg_prec = float(average_precision_score(y_ai, s))

    result.update(
        {
            "eer": float(eer),
            "eer_threshold_ai_margin": float(-eer_bona_thr),
            "mindcf": float(mindcf),
            "mindcf_threshold_ai_margin": float(-mindcf_bona_thr),
            "mindcf_cost_model": {
                "pi_spoof": TRACK1_PI_SPOOF,
                "c_miss": TRACK1_C_MISS,
                "c_fa": TRACK1_C_FA,
            },
            "roc_auc": roc_auc,
            "pr_auc": pr_auc,
            "average_precision": avg_prec,
        }
    )

    if calibration is not None and calibration.valid:
        llr = calibration.predict_llr(bona_margin)
        p_ai = calibration.predict_p_ai(bona_margin, prior_ai=prior_ai)
        actdcf, bayes_tau = compute_actdcf(llr[y == 1], llr[y == 0])
        cllr = compute_cllr(llr[y == 1], llr[y == 0])
        cal_diag = compute_calibration_diagnostics(y, p_ai, n_bins=10)
        # LLR = 0 under 0.5 prior -> bona_margin = -intercept / slope -> ai_margin = intercept / slope
        op_ai_thr = float(calibration.intercept / calibration.slope)
        result.update(
            {
                "actdcf": actdcf,
                "actdcf_bayes_llr_threshold": bayes_tau,
                "cllr": cllr,
                "brier": cal_diag["brier"],
                "nll": cal_diag["nll"],
                "ece": cal_diag["ece"],
                "reliability_bins": cal_diag["bins"],
                "operating_threshold_source": "calibrated_llr_0",
                "binary": compute_binary_metrics(y, s, op_ai_thr),
            }
        )
    else:
        result.update(
            {
                "actdcf": None,
                "cllr": None,
                "brier": None,
                "nll": None,
                "ece": None,
                "reliability_bins": [],
            }
        )
        if fallback_threshold_ai_margin is not None:
            result["operating_threshold_source"] = "dev_eer_fallback"
            result["binary"] = compute_binary_metrics(y, s, fallback_threshold_ai_margin)
        else:
            result["operating_threshold_source"] = "unavailable"
            result["binary"] = None

    return result


def cluster_bootstrap_ci(
    labels: Sequence[int] | np.ndarray,
    ai_margin_a: Sequence[float] | np.ndarray,
    groups: Sequence[Any] | np.ndarray | None = None,
    ai_margin_b: Sequence[float] | np.ndarray | None = None,
    n_boot: int = 2000,
    seed: int = 7,
) -> dict[str, Any]:
    """Run deterministic grouped cluster bootstrap for EER and optional paired delta (B - A)."""
    y, s_a = validate_scores_and_labels(labels, ai_margin_a)
    s_b = None
    if ai_margin_b is not None:
        _, s_b = validate_scores_and_labels(y, ai_margin_b)

    if groups is None:
        group_arr = np.arange(y.size)
        unit = "utterance_exploratory"
    else:
        group_arr = np.asarray(groups)
        if group_arr.shape[0] != y.size:
            raise ValueError("groups length must match labels.")
        unit = "cluster"

    unique_groups, inverse = np.unique(group_arr, return_inverse=True)
    n_groups = int(unique_groups.size)
    if n_groups < 2:
        return {
            "unit": unit,
            "n_groups": n_groups,
            "n_boot": n_boot,
            "valid_replicates": 0,
            "status": "insufficient_groups",
        }

    group_indices = [np.flatnonzero(inverse == g) for g in range(n_groups)]
    rng = np.random.default_rng(seed)

    eers_a: list[float] = []
    eers_b: list[float] = []
    deltas: list[float] = []
    skipped = 0

    for _ in range(n_boot):
        sampled_groups = rng.integers(0, n_groups, size=n_groups)
        idx = np.concatenate([group_indices[g] for g in sampled_groups])
        y_rep = y[idx]
        if np.all(y_rep == 0) or np.all(y_rep == 1):
            skipped += 1
            continue
        bona_mask = y_rep == 1
        spoof_mask = y_rep == 0
        eer_a, _ = compute_eer(-s_a[idx][bona_mask], -s_a[idx][spoof_mask])
        eers_a.append(float(eer_a))
        if s_b is not None:
            eer_b, _ = compute_eer(-s_b[idx][bona_mask], -s_b[idx][spoof_mask])
            eers_b.append(float(eer_b))
            deltas.append(float(eer_b - eer_a))

    if not eers_a:
        return {
            "unit": unit,
            "n_groups": n_groups,
            "n_boot": n_boot,
            "valid_replicates": 0,
            "skipped_single_class": skipped,
            "status": "no_valid_replicates",
        }

    out: dict[str, Any] = {
        "unit": unit,
        "n_groups": n_groups,
        "n_boot": n_boot,
        "valid_replicates": len(eers_a),
        "skipped_single_class": skipped,
        "status": "ok",
        "eer_a_ci95": [float(np.percentile(eers_a, 2.5)), float(np.percentile(eers_a, 97.5))],
    }
    if s_b is not None and deltas:
        out["eer_b_ci95"] = [
            float(np.percentile(eers_b, 2.5)),
            float(np.percentile(eers_b, 97.5)),
        ]
        out["delta_eer_b_minus_a_ci95"] = [
            float(np.percentile(deltas, 2.5)),
            float(np.percentile(deltas, 97.5)),
        ]
    return out


def plot_roc_curve(labels: np.ndarray, ai_margin: np.ndarray, title: str = "ROC Curve") -> plt.Figure:
    """Create a matplotlib ROC curve figure (AI=0 is positive)."""
    y_ai = (labels == 0).astype(np.int64)
    fpr, tpr, _ = roc_curve(y_ai, ai_margin)
    score = roc_auc_score(y_ai, ai_margin)
    fig, ax = plt.subplots(figsize=(5.5, 4.2))
    ax.plot(fpr, tpr, label=f"AUC = {score:.4f}", linewidth=2)
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", linewidth=1)
    ax.set_xlabel("False Positive Rate (Human flagged as AI)")
    ax.set_ylabel("True Positive Rate (AI detected)")
    ax.set_title(title)
    ax.legend(loc="lower right")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    return fig


def plot_pr_curve(labels: np.ndarray, ai_margin: np.ndarray, title: str = "Precision-Recall Curve") -> plt.Figure:
    """Create a matplotlib Precision-Recall curve figure (AI=0 is positive)."""
    y_ai = (labels == 0).astype(np.int64)
    precision, recall, _ = precision_recall_curve(y_ai, ai_margin)
    ap = average_precision_score(y_ai, ai_margin)
    fig, ax = plt.subplots(figsize=(5.5, 4.2))
    ax.plot(recall, precision, label=f"AP = {ap:.4f}", linewidth=2)
    ax.axhline(float(np.mean(y_ai)), linestyle="--", color="gray", linewidth=1, label="Prevalence")
    ax.set_xlabel("Recall (AI)")
    ax.set_ylabel("Precision (AI)")
    ax.set_title(title)
    ax.legend(loc="lower left")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    return fig


def plot_score_distribution(
    labels: np.ndarray,
    ai_margin: np.ndarray,
    threshold_ai_margin: float | None = None,
    title: str = "AI Margin Distribution",
) -> plt.Figure:
    """Create overlapping histograms of AI margin for bona fide vs spoof."""
    fig, ax = plt.subplots(figsize=(5.5, 4.2))
    ax.hist(ai_margin[labels == 1], bins=30, alpha=0.6, density=True, label="Bona fide (Human)")
    ax.hist(ai_margin[labels == 0], bins=30, alpha=0.6, density=True, label="Spoof (AI)")
    if threshold_ai_margin is not None:
        ax.axvline(threshold_ai_margin, color="black", linestyle="--", label=f"Thr={threshold_ai_margin:.2f}")
    ax.set_xlabel("AI Margin (z_spoof - z_bona)")
    ax.set_ylabel("Density")
    ax.set_title(title)
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    return fig


def plot_reliability_diagram(
    bins: Sequence[Mapping[str, Any]],
    title: str = "Reliability Diagram (Prior 0.5)",
) -> plt.Figure:
    """Create a reliability plot from compute_calibration_diagnostics bins."""
    fig, ax = plt.subplots(figsize=(5.5, 4.2))
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Perfect")
    if bins:
        xs = [float(b["mean_p_ai"]) for b in bins]
        ys = [float(b["empirical_ai_freq"]) for b in bins]
        counts = [int(b["count"]) for b in bins]
        ax.plot(xs, ys, marker="o", linewidth=2, label="Calibrated")
        for x, y, c in zip(xs, ys, counts):
            ax.annotate(str(c), (x, y), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=8)
    ax.set_xlabel("Mean Predicted P(AI)")
    ax.set_ylabel("Empirical AI Frequency")
    ax.set_title(title)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.legend(loc="upper left")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    return fig


def plot_confusion_matrix(binary_metrics: Mapping[str, Any], title: str = "Confusion Matrix") -> plt.Figure:
    """Plot row-normalized confusion matrix with raw counts."""
    tn = int(binary_metrics["tn"])
    fp = int(binary_metrics["fp"])
    fn = int(binary_metrics["fn"])
    tp = int(binary_metrics["tp"])
    counts = np.array([[tn, fp], [fn, tp]], dtype=np.int64)
    row_sums = counts.sum(axis=1, keepdims=True)
    norm = np.divide(counts, np.where(row_sums == 0, 1, row_sums), dtype=np.float64)

    fig, ax = plt.subplots(figsize=(4.6, 4.0))
    im = ax.imshow(norm, cmap="Blues", vmin=0.0, vmax=1.0)
    ax.set_xticks([0, 1], labels=["Pred Human", "Pred AI"])
    ax.set_yticks([0, 1], labels=["True Human", "True AI"])
    ax.set_title(title)
    for i in range(2):
        for j in range(2):
            color = "white" if norm[i, j] > 0.5 else "black"
            ax.text(j, i, f"{norm[i, j]:.1%}\n({counts[i, j]})", ha="center", va="center", color=color)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    return fig


def save_evaluation_plots(
    labels: np.ndarray,
    ai_margin: np.ndarray,
    metrics: Mapping[str, Any],
    out_dir: str | Path,
) -> list[Path]:
    """Generate and save all applicable evaluation plots to out_dir."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    if metrics.get("eer") is None:
        return saved

    thr = (
        metrics["binary"]["threshold_ai_margin"]
        if metrics.get("binary") is not None
        else metrics.get("eer_threshold_ai_margin")
    )
    figures = {
        "roc_curve.png": plot_roc_curve(labels, ai_margin),
        "pr_curve.png": plot_pr_curve(labels, ai_margin),
        "score_distribution.png": plot_score_distribution(labels, ai_margin, threshold_ai_margin=thr),
    }
    if metrics.get("reliability_bins"):
        figures["reliability_diagram.png"] = plot_reliability_diagram(metrics["reliability_bins"])
    if metrics.get("binary") is not None:
        figures["confusion_matrix.png"] = plot_confusion_matrix(metrics["binary"])

    for filename, fig in figures.items():
        target = out_path / filename
        fig.savefig(target, dpi=150)
        plt.close(fig)
        saved.append(target)
    return saved


def _load_score_table(path: str | Path) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    df = pd.read_csv(path)
    if "label" not in df.columns or "ai_margin" not in df.columns:
        raise ValueError(f"Score CSV {path} must contain 'label' and 'ai_margin' columns.")
    groups = None
    if "group_id" in df.columns:
        groups = df["group_id"].to_numpy()
    elif "speaker" in df.columns:
        groups = df["speaker"].to_numpy()
    return df["label"].to_numpy(), df["ai_margin"].to_numpy(), groups


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Standalone audio deepfake evaluation.")
    parser.add_argument("--scores-csv", required=True, help="CSV with label, ai_margin, optional group_id/speaker.")
    parser.add_argument("--cal-csv", help="Optional calibration split CSV with label and ai_margin.")
    parser.add_argument("--out-dir", help="Optional directory to write metrics.json and PNG plots.")
    parser.add_argument("--n-boot", type=int, default=2000, help="Bootstrap replicates (0 to disable).")
    parser.add_argument("--seed", type=int, default=7, help="Bootstrap RNG seed.")
    args = parser.parse_args(argv)

    labels, ai_margin, groups = _load_score_table(args.scores_csv)
    cal_model: CalibrationModel | None = None
    fallback_thr: float | None = None
    if args.cal_csv:
        cal_labels, cal_margins, _ = _load_score_table(args.cal_csv)
        cal_model = fit_logistic_calibration(cal_labels, cal_margins)
        fallback_thr = cal_model.dev_eer_threshold_ai_margin

    metrics = evaluate_scores(
        labels,
        ai_margin,
        calibration=cal_model,
        fallback_threshold_ai_margin=fallback_thr,
    )
    if args.n_boot > 0:
        metrics["bootstrap"] = cluster_bootstrap_ci(
            labels, ai_margin, groups=groups, n_boot=args.n_boot, seed=args.seed
        )
    if cal_model is not None:
        metrics["calibration_model"] = cal_model.to_dict()

    if args.out_dir:
        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        save_evaluation_plots(labels, ai_margin, metrics, out_dir)

    print(json.dumps(metrics, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
