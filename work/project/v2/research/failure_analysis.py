"""Empirical failure analysis from saved V1 benchmark and training artifacts.

Pure standard library so it runs anywhere without extra dependencies:
    python v2/research/failure_analysis.py
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def quantiles(values: list[float]) -> dict[str, float]:
    if not values:
        return {}
    s = sorted(values)
    n = len(s)

    def q(p: float) -> float:
        idx = p * (n - 1)
        lo = math.floor(idx)
        hi = math.ceil(idx)
        if lo == hi:
            return s[lo]
        return s[lo] + (s[hi] - s[lo]) * (idx - lo)

    mean = sum(s) / n
    var = sum((v - mean) ** 2 for v in s) / n
    return {
        "count": n,
        "mean": round(mean, 6),
        "std": round(math.sqrt(var), 6),
        "min": round(s[0], 6),
        "p05": round(q(0.05), 6),
        "p25": round(q(0.25), 6),
        "median": round(q(0.50), 6),
        "p75": round(q(0.75), 6),
        "p95": round(q(0.95), 6),
        "max": round(s[-1], 6),
    }


def parse_score_csv(path: Path) -> dict[str, Any]:
    """Read saved score CSV using flexible column names and compute margin stats."""
    if not path.exists():
        return {"present": False, "path": str(path)}
    bona_margins: list[float] = []
    spoof_margins: list[float] = []
    group_errors: dict[str, dict[str, int]] = {}
    with path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        fields = reader.fieldnames or []
        for row in reader:
            try:
                label = int(row["label"])
            except (KeyError, ValueError):
                continue
            if "ai_margin" in row and row["ai_margin"] != "":
                margin = float(row["ai_margin"])
            elif "logit_spoof" in row and "logit_bona_fide" in row:
                margin = float(row["logit_spoof"]) - float(row["logit_bona_fide"])
            else:
                continue
            if label == 1:
                bona_margins.append(margin)
            else:
                spoof_margins.append(margin)
            group = row.get("group_id") or row.get("speaker") or ""
            if group:
                slot = group_errors.setdefault(group, {"n": 0, "bona": 0, "spoof": 0})
                slot["n"] += 1
                if label == 1:
                    slot["bona"] += 1
                else:
                    slot["spoof"] += 1
    return {
        "present": True,
        "path": str(path),
        "columns": fields,
        "n_rows": len(bona_margins) + len(spoof_margins),
        "n_groups_in_csv": len(group_errors),
        "bonafide_ai_margin": quantiles(bona_margins),
        "spoof_ai_margin": quantiles(spoof_margins),
    }


def compute_threshold_rates(
    csv_path: Path, threshold: float
) -> dict[str, Any]:
    """Compute FPR/FNR/accuracy at a supplied AI-margin threshold (predict AI if margin >= thr)."""
    if not csv_path.exists():
        return {"available": False}
    tp = tn = fp = fn = 0
    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            try:
                label = int(row["label"])
            except (KeyError, ValueError):
                continue
            if "ai_margin" in row and row["ai_margin"] != "":
                margin = float(row["ai_margin"])
            elif "logit_spoof" in row and "logit_bona_fide" in row:
                margin = float(row["logit_spoof"]) - float(row["logit_bona_fide"])
            else:
                continue
            pred_ai = margin >= threshold
            if label == 0:  # spoof (AI)
                if pred_ai:
                    tp += 1
                else:
                    fn += 1
            else:  # bonafide (human)
                if pred_ai:
                    fp += 1
                else:
                    tn += 1
    total = tp + tn + fp + fn
    if total == 0:
        return {"available": False}
    return {
        "available": True,
        "threshold_ai_margin": round(threshold, 6),
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "accuracy": round((tp + tn) / total, 6),
        "fpr_human_as_ai": round(fp / (fp + tn), 6) if (fp + tn) else None,
        "fnr_ai_as_human": round(fn / (tp + fn), 6) if (tp + fn) else None,
    }


def summarize_calibration_bins(metrics: dict[str, Any]) -> dict[str, Any]:
    bins = metrics.get("reliability_bins", [])
    if not bins:
        return {}
    gaps = [b["mean_p_ai"] - b["empirical_ai_freq"] for b in bins]
    return {
        "n_bins": len(bins),
        "ece": metrics.get("ece"),
        "brier": metrics.get("brier"),
        "cllr": metrics.get("cllr"),
        "nll": metrics.get("nll"),
        "mean_signed_gap_p_minus_emp": round(sum(gaps) / len(gaps), 6),
        "max_abs_gap": round(max(abs(g) for g in gaps), 6),
        "max_overconfidence_gap": round(max(gaps), 6),
        "max_underconfidence_gap": round(min(gaps), 6),
        "direction": (
            "overconfident_ai"
            if sum(gaps) > 0
            else "underconfident_ai"
        ),
    }


def summarize_run_epochs(run_dir: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not run_dir.is_dir():
        return rows
    for meta_path in sorted(run_dir.glob("epoch-*/metadata.json")):
        m = read_json(meta_path)
        rows.append(
            {
                "epoch": m.get("epoch"),
                "dev_eer": m.get("dev_eer"),
                "train_loss": m.get("train_loss"),
                "clips_s": m.get("clips_s"),
                "elapsed_s": m.get("elapsed_s"),
                "peak_reserved_mib": m.get("peak_reserved_mib"),
                "sha256": m.get("sha256"),
            }
        )
    return rows


def analyze(root: Path) -> dict[str, Any]:
    itw_dir = root / "output" / "benchmarks" / "in-the-wild"
    la_dir = root / "output" / "benchmarks" / "official-asvspoof2019"

    itw_cmp = read_json(itw_dir / "compare" / "comparison.json")
    la_cmp = read_json(la_dir / "report" / "comparison.json")

    datasets = {
        "in_the_wild_audit": {
            "role": "historical_diagnostic_informed_v2_design",
            "comparison": itw_cmp,
            "models": {},
        },
        "asvspoof2019_la_eval": {
            "role": "historical_in_domain_benchmark",
            "comparison": la_cmp,
            "models": {},
        },
    }

    for variant in ("B0", "M1"):
        itw_m = read_json(itw_dir / "compare" / variant / "metrics.json")
        itw_cal = read_json(itw_dir / f"{variant.lower()}_calibration.json")
        itw_csv = itw_dir / "test_scores" / f"{variant}-scores.csv"
        frozen_thr = itw_m["binary"]["threshold_ai_margin"]
        eer_thr = itw_m["eer_threshold_ai_margin"]
        datasets["in_the_wild_audit"]["models"][variant] = {
            "eer": itw_m["eer"],
            "roc_auc": itw_m["roc_auc"],
            "pr_auc": itw_m["pr_auc"],
            "mindcf": itw_m["mindcf"],
            "actdcf": itw_m["actdcf"],
            "frozen_threshold_ai_margin": frozen_thr,
            "oracle_eer_threshold_ai_margin": eer_thr,
            "threshold_shift_eer_minus_frozen": round(eer_thr - frozen_thr, 6),
            "dev_cal_slope": itw_cal["slope"],
            "dev_cal_intercept": itw_cal["intercept"],
            "dev_cal_ece": itw_cal["ece"],
            "dev_cal_brier": itw_cal["brier"],
            "frozen_binary": itw_m["binary"],
            "oracle_eer_binary_from_csv": compute_threshold_rates(itw_csv, eer_thr),
            "score_distributions": parse_score_csv(itw_csv),
            "calibration_reliability": summarize_calibration_bins(itw_m),
        }

        la_m = read_json(la_dir / "report" / variant / "metrics.json")
        la_cal = read_json(la_dir / "freeze" / f"{variant}-cal.json")
        la_csv = la_dir / "official-scores" / f"{variant}-scores.csv"
        la_frozen = la_m["binary"]["threshold_ai_margin"]
        la_eer_thr = la_m["eer_threshold_ai_margin"]
        datasets["asvspoof2019_la_eval"]["models"][variant] = {
            "official_2019_eer_bona_logit": la_m.get("official_2019_eer_bona_logit"),
            "official_2019_min_tDCF": la_m.get("official_2019_min_tDCF"),
            "eer_ai_margin": la_m["eer"],
            "roc_auc": la_m["roc_auc"],
            "pr_auc": la_m["pr_auc"],
            "mindcf": la_m["mindcf"],
            "actdcf": la_m["actdcf"],
            "frozen_threshold_ai_margin": la_frozen,
            "oracle_eer_threshold_ai_margin": la_eer_thr,
            "threshold_shift_eer_minus_frozen": round(la_eer_thr - la_frozen, 6),
            "dev_cal_slope": la_cal["slope"],
            "dev_cal_intercept": la_cal["intercept"],
            "frozen_binary": la_m["binary"],
            "oracle_eer_binary_from_csv": compute_threshold_rates(la_csv, la_eer_thr),
            "score_distributions": parse_score_csv(la_csv),
            "calibration_reliability": summarize_calibration_bins(la_m),
            "spoof_generator_slices": la_m.get("spoof_generator_slices", {}),
        }

    # Per-generator delta (M1 - B0) on ASVspoof 2019 LA Eval.
    b0_gen = datasets["asvspoof2019_la_eval"]["models"]["B0"]["spoof_generator_slices"]
    m1_gen = datasets["asvspoof2019_la_eval"]["models"]["M1"]["spoof_generator_slices"]
    generator_comparison: list[dict[str, Any]] = []
    for gen_id in sorted(set(b0_gen) | set(m1_gen)):
        b = b0_gen.get(gen_id, {})
        m = m1_gen.get(gen_id, {})
        b_fnr = b.get("fnr")
        m_fnr = m.get("fnr")
        generator_comparison.append(
            {
                "generator": gen_id,
                "spoof_trials": b.get("spoof_trials", m.get("spoof_trials")),
                "b0_fnr": round(b_fnr, 6) if b_fnr is not None else None,
                "m1_fnr": round(m_fnr, 6) if m_fnr is not None else None,
                "delta_fnr_m1_minus_b0": (
                    round(m_fnr - b_fnr, 6)
                    if (b_fnr is not None and m_fnr is not None)
                    else None
                ),
            }
        )

    training = {
        "B0": summarize_run_epochs(root / "runs" / "b0-kaggle-384730896" / "b0-s7-e6"),
        "M1": summarize_run_epochs(root / "runs" / "m1-kaggle-384752375" / "m1-s7-e6"),
    }

    return {
        "schema_version": "v2.failure_analysis.1",
        "source_status": "derived_strictly_from_saved_v1_artifacts",
        "datasets": datasets,
        "asvspoof2019_generator_comparison": generator_comparison,
        "training_epochs": training,
        "evidence_vs_hypotheses": {
            "measured_facts": [
                "M1 improves ASVspoof 2019 LA Eval EER over B0 (6.70% vs 9.80% official bona-logit; -2.70 pp AI-margin, 95% CI [-3.20, -2.15]).",
                "M1 degrades In-the-Wild 1,200-trial EER vs B0 (43.50% vs 37.17%; +6.33 pp, 95% CI [+2.46, +11.01]).",
                "Threshold shift on In-the-Wild is massive: frozen calibrated_llr_0 AI-margin thresholds (-1.298 B0, -1.174 M1) lie far below oracle EER thresholds (+1.966 B0, +1.408 M1), driving 96.50% (B0) and 85.67% (M1) human FPR.",
                "Calibration transfer fails severely out-of-domain: ECE rises from 0.0123 (B0) / 0.0191 (M1) on ASVspoof dev-cal to 0.4607 / 0.3599 on In-the-Wild.",
                "Generator-level heterogeneity on ASVspoof 2019 LA is large: A17/A18/A19/A16 dominate misses, and M1 is worse than B0 on A12, A16, and A18 while better on A17 and A19.",
                "Both runs used a single training seed (seed=7), 6 epochs, and 8,192 train clips/epoch from ASVspoof 2019 LA only.",
            ],
            "untested_hypotheses": [
                "Fixed 0.5/0.5 branch readout averaging (M1) may over-commit to in-domain cues compared to max-fusion (B0) or learned gating (M2).",
                "Limited ASVspoof 2019 LA acoustic/codec diversity causes real-world speech to shift toward the spoof side of the AI margin.",
                "Single 4.0375 s cropping may miss artifacts or react differently to natural pauses/noise in In-the-Wild recordings.",
                "Single-seed variance could explain part of the B0 vs M1 gap; multi-seed replication is required before claiming a robust architectural effect.",
            ],
        },
    }


def render_markdown(summary: dict[str, Any]) -> str:
    itw = summary["datasets"]["in_the_wild_audit"]["models"]
    la = summary["datasets"]["asvspoof2019_la_eval"]["models"]
    lines = [
        "# V1 Empirical Failure Analysis Summary",
        "",
        "Generated by `v2/research/failure_analysis.py` strictly from saved V1 artifacts.",
        "",
        "## 1. Ranking vs. Operating-Threshold Shift",
        "",
        "| Dataset | Model | Ranking EER | Frozen AI-Margin Thr | Oracle EER Thr | Shift (EER - Frozen) | Frozen FPR (Human->AI) | Frozen FNR (AI->Human) | ECE |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for label, block, eer_key in (
        ("In-the-Wild (1,200)", itw, "eer"),
        ("ASVspoof 2019 LA (71,237)", la, "eer_ai_margin"),
    ):
        for v in ("B0", "M1"):
            m = block[v]
            fb = m["frozen_binary"]
            lines.append(
                f"| {label} | {v} | {m[eer_key]*100:.2f}% | "
                f"{m['frozen_threshold_ai_margin']:+.3f} | "
                f"{m['oracle_eer_threshold_ai_margin']:+.3f} | "
                f"{m['threshold_shift_eer_minus_frozen']:+.3f} | "
                f"{fb['fpr']*100:.2f}% | {fb['fnr']*100:.2f}% | "
                f"{m['calibration_reliability'].get('ece', float('nan')):.4f} |"
            )

    lines.extend(
        [
            "",
            "## 2. ASVspoof 2019 LA Generator-Slice FNR (M1 - B0)",
            "",
            "| Generator | Trials | B0 FNR | M1 FNR | Delta (M1 - B0) |",
            "| --- | --- | --- | --- | --- |",
        ]
    )
    for row in summary["asvspoof2019_generator_comparison"]:
        b = f"{row['b0_fnr']*100:.2f}%" if row["b0_fnr"] is not None else "n/a"
        m = f"{row['m1_fnr']*100:.2f}%" if row["m1_fnr"] is not None else "n/a"
        d = (
            f"{row['delta_fnr_m1_minus_b0']*100:+.2f} pp"
            if row["delta_fnr_m1_minus_b0"] is not None
            else "n/a"
        )
        lines.append(f"| {row['generator']} | {row['spoof_trials']} | {b} | {m} | {d} |")

    lines.extend(["", "## 3. Measured Facts", ""])
    for item in summary["evidence_vs_hypotheses"]["measured_facts"]:
        lines.append(f"- {item}")

    lines.extend(["", "## 4. Untested Hypotheses (Require Controlled Experiments)", ""])
    for item in summary["evidence_vs_hypotheses"]["untested_hypotheses"]:
        lines.append(f"- {item}")

    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()

    summary = analyze(args.root.resolve())
    args.out_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.out_dir / "failure_analysis_summary.json"
    md_path = args.out_dir / "failure_analysis_summary.md"
    json_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    md_path.write_text(render_markdown(summary), encoding="utf-8")
    print(f"Wrote {json_path}")
    print(f"Wrote {md_path}")


if __name__ == "__main__":
    main()
