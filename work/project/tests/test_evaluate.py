"""Unit tests for detector.evaluate."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from detector.evaluate import (
    CalibrationModel,
    cluster_bootstrap_ci,
    compute_cllr,
    evaluate_scores,
    fit_logistic_calibration,
    main as evaluate_cli_main,
    save_evaluation_plots,
)


def test_perfect_reversed_and_tied_scores():
    labels = np.array([0, 0, 0, 1, 1, 1])  # spoof=0, bona_fide=1

    # Perfect separation: higher ai_margin for spoof=0
    perfect_scores = np.array([3.0, 2.5, 2.0, -2.0, -2.5, -3.0])
    m_perf = evaluate_scores(labels, perfect_scores)
    assert m_perf["eer"] == pytest.approx(0.0)
    assert m_perf["mindcf"] == pytest.approx(0.0)
    assert m_perf["roc_auc"] == pytest.approx(1.0)
    assert m_perf["pr_auc"] == pytest.approx(1.0)
    assert m_perf["average_precision"] == pytest.approx(1.0)
    assert m_perf["actdcf"] is None
    assert m_perf["cllr"] is None

    # Reversed scores: higher ai_margin for bona_fide=1
    reversed_scores = -perfect_scores
    m_rev = evaluate_scores(labels, reversed_scores)
    assert m_rev["eer"] == pytest.approx(1.0)
    assert m_rev["roc_auc"] == pytest.approx(0.0)

    # Zero LLR on all trials yields Cllr = 1.0
    zero_llr = np.zeros(3)
    assert compute_cllr(zero_llr, zero_llr) == pytest.approx(1.0)


def test_calibration_and_calibrated_metrics(tmp_path: Path):
    rng = np.random.default_rng(42)
    n = 120
    labels = np.array([0] * (n // 2) + [1] * (n // 2))
    # bona_fide=1 has negative ai_margin, spoof=0 has positive ai_margin
    ai_margin = np.concatenate(
        [rng.normal(2.5, 0.7, size=n // 2), rng.normal(-2.5, 0.7, size=n // 2)]
    )
    cal = fit_logistic_calibration(labels, ai_margin)
    assert cal.valid is True
    assert cal.slope > 0.0
    assert cal.brier is not None and cal.brier < 0.25
    assert cal.ece is not None and cal.ece <= 0.10

    metrics = evaluate_scores(labels, ai_margin, calibration=cal)
    assert metrics["calibration_available"] is True
    assert metrics["actdcf"] >= metrics["mindcf"] - 1e-9
    assert 0.0 <= metrics["cllr"] < 1.0
    assert metrics["binary"] is not None
    assert metrics["binary"]["accuracy"] > 0.9

    saved = save_evaluation_plots(labels, ai_margin, metrics, tmp_path)
    assert len(saved) == 5
    for p in saved:
        assert p.is_file() and p.stat().st_size > 0


def test_invalid_calibration_falls_back_cleanly():
    # Single-class calibration split must mark calibration invalid and hide probabilities
    labels = np.array([1, 1, 1, 1])
    margins = np.array([-1.0, -2.0, -0.5, -1.5])
    cal = fit_logistic_calibration(labels, margins)
    assert cal.valid is False

    test_labels = np.array([0, 0, 1, 1])
    test_margins = np.array([1.5, 0.8, -0.8, -1.5])
    metrics = evaluate_scores(
        test_labels, test_margins, calibration=cal, fallback_threshold_ai_margin=0.0
    )
    assert metrics["calibration_available"] is False
    assert metrics["actdcf"] is None
    assert metrics["brier"] is None
    assert metrics["operating_threshold_source"] == "dev_eer_fallback"
    assert metrics["binary"]["accuracy"] == pytest.approx(1.0)


def test_cluster_bootstrap_paired_ci():
    rng = np.random.default_rng(7)
    groups = np.repeat(np.arange(20), 4)
    labels = np.tile([0, 0, 1, 1], 20)
    s_a = np.where(labels == 0, 1.0, -1.0) + rng.normal(0, 0.8, size=80)
    s_b = np.where(labels == 0, 2.0, -2.0) + rng.normal(0, 0.5, size=80)

    ci_1 = cluster_bootstrap_ci(labels, s_a, groups=groups, ai_margin_b=s_b, n_boot=100, seed=7)
    ci_2 = cluster_bootstrap_ci(labels, s_a, groups=groups, ai_margin_b=s_b, n_boot=100, seed=7)
    assert ci_1 == ci_2
    assert ci_1["status"] == "ok"
    assert ci_1["unit"] == "cluster"
    assert len(ci_1["delta_eer_b_minus_a_ci95"]) == 2
    assert ci_1["delta_eer_b_minus_a_ci95"][0] <= ci_1["delta_eer_b_minus_a_ci95"][1]


def test_evaluate_cli(tmp_path: Path):
    scores_csv = tmp_path / "scores.csv"
    cal_csv = tmp_path / "cal.csv"
    out_dir = tmp_path / "eval_out"
    scores_csv.write_text(
        "label,ai_margin,group_id\n"
        "0,2.1,g1\n0,1.9,g1\n1,-2.2,g2\n1,-1.8,g2\n0,1.5,g3\n1,-1.6,g4\n",
        encoding="utf-8",
    )
    cal_csv.write_text(
        "label,ai_margin\n0,2.0\n0,1.8\n1,-2.0\n1,-1.7\n0,2.3\n1,-2.1\n",
        encoding="utf-8",
    )
    rc = evaluate_cli_main(
        [
            "--scores-csv",
            str(scores_csv),
            "--cal-csv",
            str(cal_csv),
            "--out-dir",
            str(out_dir),
            "--n-boot",
            "50",
        ]
    )
    assert rc == 0
    assert (out_dir / "metrics.json").is_file()
    data = json.loads((out_dir / "metrics.json").read_text(encoding="utf-8"))
    assert data["eer"] == pytest.approx(0.0)
    assert (out_dir / "roc_curve.png").is_file()
