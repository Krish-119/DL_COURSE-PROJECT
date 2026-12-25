"""Offline Streamlit demonstration app for audio deepfake detection."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from detector.inference import (
    ALLOWED_FORMATS,
    MAX_DURATION_SEC,
    MAX_FILE_BYTES,
    ArtifactValidationError,
    AudioValidationError,
    LoadedDetector,
    PredictionResult,
    discover_local_artifacts,
    load_verified_detector,
    predict_clip,
    prepare_clip_from_source,
)

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_ARTIFACT_DIRS = [
    PROJECT_ROOT / "checkpoints",
    PROJECT_ROOT / "artifacts",
    PROJECT_ROOT / "models",
    PROJECT_ROOT / "output" / "checkpoints",
]
DEFAULT_BENCHMARK_DIR = PROJECT_ROOT / "output" / "benchmarks"


def _format_metric(val: float | None, fmt: str = ".4f") -> str:
    if val is None:
        return "NA (unavailable)"
    return format(val, fmt)


@st.cache_resource(show_spinner=False)
def _cached_load_detector(weights_path_str: str, expected_variant: str) -> LoadedDetector:
    return load_verified_detector(weights_path_str, expected_variant=expected_variant)


def _render_prediction_panel(
    col: Any,
    title: str,
    bundle: LoadedDetector | None,
    load_error: str | None,
    result: PredictionResult | None,
) -> None:
    with col:
        st.subheader(title)
        if bundle is None:
            st.warning(
                load_error
                or f"No verified `{title}` weights found locally. Trained weights and calibration are not yet available."
            )
            return

        meta = bundle.metadata
        cal_status = (
            f"Valid (Brier={bundle.calibration.brier:.4f}, ECE={bundle.calibration.ece:.4f})"
            if bundle.calibration is not None and bundle.calibration.valid
            else "Unavailable / uncalibrated (probabilities hidden)"
        )
        st.caption(
            f"Run: `{meta['run_id']}` | Epoch: `{meta['epoch']}` | Seed: `{meta['seed']}` | "
            f"SHA-256: `{str(meta['sha256'])[:12]}`"
        )
        st.caption(f"Calibration: {cal_status}")

        if result is None:
            st.info("Upload a WAV or FLAC file to run CPU inference.")
            return

        if result.verdict == "Likely AI-generated speech":
            st.error(f"**{result.verdict}**")
        elif result.verdict == "Likely human speech":
            st.success(f"**{result.verdict}**")
        else:
            st.warning(f"**{result.verdict}**")

        st.write(result.reason)
        m1, m2, m3 = st.columns(3)
        m1.metric("AI Margin", f"{result.ai_margin:+.3f}")
        m2.metric(
            "P(AI) [50:50 prior]",
            f"{result.p_ai:.1%}" if result.p_ai is not None else "Hidden",
        )
        m3.metric("Model Time", f"{result.inference_ms:.1f} ms")
        st.caption(f"End-to-end (decode + model): {result.total_ms:.1f} ms | z_bona={result.z_bona:+.3f}")


def _render_upload_tab() -> None:
    st.markdown(
        "Upload a local **WAV or FLAC** clip (max **20 MiB**, max **60 s**). "
        "All decoding and CPU inference run strictly offline. "
        "Single-clip outputs are isolated from benchmark tables and do not certify provenance."
    )

    discovered = discover_local_artifacts(DEFAULT_ARTIFACT_DIRS)
    with st.expander("Local Model Artifacts (B0 / M1)", expanded=False):
        b0_input = st.text_input(
            "B0 weights.pt path",
            value=str(discovered.get("B0", "")),
            placeholder="Path to verified B0 weights.pt",
        )
        m1_input = st.text_input(
            "M1 weights.pt path (optional)",
            value=str(discovered.get("M1", "")),
            placeholder="Path to verified M1 weights.pt",
        )

    bundles: dict[str, LoadedDetector | None] = {"B0": None, "M1": None}
    errors: dict[str, str | None] = {"B0": None, "M1": None}
    for variant, raw_path in [("B0", b0_input.strip()), ("M1", m1_input.strip())]:
        if not raw_path:
            errors[variant] = f"No local `{variant}` weights path configured."
            continue
        try:
            bundles[variant] = _cached_load_detector(raw_path, variant)
        except (ArtifactValidationError, ImportError, OSError) as exc:
            errors[variant] = f"Failed to load `{variant}`: {exc}"

    uploaded = st.file_uploader(
        "Choose a WAV or FLAC audio file",
        type=[fmt.lower() for fmt in sorted(ALLOWED_FORMATS)],
        accept_multiple_files=False,
    )

    results: dict[str, PredictionResult | None] = {"B0": None, "M1": None}
    if uploaded is not None:
        raw_bytes = uploaded.getvalue()
        if len(raw_bytes) > MAX_FILE_BYTES:
            st.error(f"File exceeds {MAX_FILE_BYTES // (1024 * 1024)} MiB limit.")
            return

        st.audio(raw_bytes)
        try:
            clip = prepare_clip_from_source(raw_bytes)
        except AudioValidationError as exc:
            st.error(f"Audio validation failed: {exc}")
            return

        info_cols = st.columns(4)
        info_cols[0].metric("Analyzed Window", f"{clip.analyzed_start_sec:.2f}s - {clip.analyzed_end_sec:.2f}s")
        info_cols[1].metric("Original Duration", f"{clip.original_duration_sec:.2f}s")
        info_cols[2].metric("Source Format", f"{clip.original_sample_rate} Hz, {clip.original_channels}ch")
        info_cols[3].metric("Active Signal", f"{clip.active_seconds:.2f}s ({'OK' if clip.signal_ok else 'Low'})")

        if clip.repeated_pad:
            st.info("Clip is shorter than 4.04s (64,600 samples) and was repeat-padded for model input.")
        if clip.original_duration_sec > clip.analyzed_end_sec:
            st.info(
                f"Clip is longer than 4.04s; only the initial {clip.analyzed_end_sec:.2f}s window was analyzed."
            )
        if not clip.signal_ok:
            st.warning("Signal activity gate failed (< 1.0s active speech/energy). Verdicts will report Uncertain.")

        for variant in ("B0", "M1"):
            if bundles[variant] is not None:
                results[variant] = predict_clip(bundles[variant], clip)

        if results["B0"] is not None and results["M1"] is not None:
            if results["B0"].verdict != results["M1"].verdict:
                st.warning(
                    f"Model disagreement: B0 reports **{results['B0'].verdict}** while M1 reports **{results['M1'].verdict}**."
                )

    col_b0, col_m1 = st.columns(2)
    _render_prediction_panel(col_b0, "Baseline B0 (AASIST)", bundles["B0"], errors["B0"], results["B0"])
    _render_prediction_panel(col_m1, "Modified M1 (Branch Readout)", bundles["M1"], errors["M1"], results["M1"])


def _render_benchmark_tab() -> None:
    st.markdown(
        "Immutable benchmark summaries and evaluation plots. "
        "Results shown here come strictly from saved evaluation runs and are never altered by single-clip uploads."
    )

    bench_dir_str = st.text_input(
        "Benchmark directory",
        value=str(DEFAULT_BENCHMARK_DIR),
    )
    bench_dir = Path(bench_dir_str.strip()) if bench_dir_str.strip() else DEFAULT_BENCHMARK_DIR
    json_files = (
        sorted(
            [p for p in bench_dir.rglob("*.json") if p.name in {"comparison.json", "metrics.json"}],
            key=lambda p: (0 if p.name == "comparison.json" else 1, str(p)),
        )
        if bench_dir.is_dir()
        else []
    )

    if not json_files:
        st.info(
            f"No benchmark `comparison.json` or `metrics.json` summaries found in `{bench_dir}`. "
            "Run `python -m detector.evaluate --scores-csv ... --out-dir ...` after training to populate benchmark results."
        )
        return

    selected_file = st.selectbox(
        "Select benchmark summary",
        options=json_files,
        format_func=lambda p: str(p.relative_to(bench_dir)),
    )
    data = json.loads(Path(selected_file).read_text(encoding="utf-8"))
    is_comparison = "B0" in data and "M1" in data and "delta_eer_m1_minus_b0" in data

    if is_comparison:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Dataset", str(data.get("dataset", "NA")))
        c2.metric("Trials / Groups", f"{data.get('trials', 'NA')} / {data.get('groups', 'NA')}")
        c3.metric("B0 EER", f"{data['B0']['eer'] * 100:.2f}%" if data["B0"].get("eer") is not None else "NA")
        c4.metric("M1 EER", f"{data['M1']['eer'] * 100:.2f}%" if data["M1"].get("eer") is not None else "NA")
    else:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Trials", str(data.get("n_trials", "NA")))
        c2.metric("EER", f"{data['eer'] * 100:.2f}%" if data.get("eer") is not None else "NA")
        c3.metric("minDCF", _format_metric(data.get("mindcf")))
        c4.metric("ROC-AUC", _format_metric(data.get("roc_auc")))

        c5, c6, c7, c8 = st.columns(4)
        c5.metric("actDCF", _format_metric(data.get("actdcf")))
        c6.metric("Cllr", _format_metric(data.get("cllr")))
        c7.metric("Brier", _format_metric(data.get("brier")))
        c8.metric("ECE (10-bin)", _format_metric(data.get("ece")))

    if "bootstrap" in data and data["bootstrap"].get("status") == "ok":
        ci = data["bootstrap"].get("eer_a_ci95")
        if ci:
            st.caption(
                f"95% {data['bootstrap']['unit']} bootstrap CI for EER: "
                f"[{ci[0] * 100:.2f}%, {ci[1] * 100:.2f}%] "
                f"(n_groups={data['bootstrap']['n_groups']}, reps={data['bootstrap']['valid_replicates']})"
            )

    if data.get("binary"):
        st.subheader("Binary Operating Point Metrics (AI = Positive)")
        bin_df = pd.DataFrame(
            [
                {
                    "Threshold (AI margin)": data["binary"]["threshold_ai_margin"],
                    "Source": data.get("operating_threshold_source", "unknown"),
                    "Accuracy": data["binary"]["accuracy"],
                    "Balanced Acc": data["binary"]["balanced_accuracy"],
                    "Precision": data["binary"]["precision"],
                    "Recall (TPR)": data["binary"]["recall"],
                    "F1": data["binary"]["f1"],
                    "FPR (Human->AI)": data["binary"]["fpr"],
                    "FNR (AI->Human)": data["binary"]["fnr"],
                    "MCC": data["binary"]["mcc"],
                }
            ]
        )
        st.dataframe(bin_df, use_container_width=True, hide_index=True)

    # Render saved PNG plots next to the selected summary (and B0/M1 subdirs for comparison.json)
    if "B0" in data and "M1" in data and "delta_eer_m1_minus_b0" in data:
        st.subheader("Matched B0 vs M1 Comparison")
        comp_df = pd.DataFrame(
            [
                {"Variant": "B0", **data["B0"]},
                {"Variant": "M1", **data["M1"]},
            ]
        )
        st.dataframe(comp_df, use_container_width=True, hide_index=True)
        delta_pp = float(data["delta_eer_m1_minus_b0"]) * 100.0
        st.metric("EER Delta (M1 - B0)", f"{delta_pp:+.2f} pp")
        pb = data.get("paired_bootstrap", {})
        if pb.get("status") == "ok" and pb.get("delta_eer_b_minus_a_ci95"):
            dci = pb["delta_eer_b_minus_a_ci95"]
            st.caption(
                f"Paired {pb['unit']} bootstrap 95% CI for EER delta (M1 - B0): "
                f"[{dci[0] * 100:+.2f} pp, {dci[1] * 100:+.2f} pp] "
                f"(n_groups={pb['n_groups']}, reps={pb['valid_replicates']})"
            )

    summary_dir = Path(selected_file).parent
    plot_paths = sorted(summary_dir.glob("*.png"))
    for sub_variant in ("B0", "M1"):
        sub_dir = summary_dir / sub_variant
        if sub_dir.is_dir():
            plot_paths.extend(sorted(sub_dir.glob("*.png")))

    if plot_paths:
        st.subheader("Evaluation Graphs")
        cols = st.columns(2)
        for idx, p_path in enumerate(plot_paths):
            with cols[idx % 2]:
                label = f"{p_path.parent.name}: {p_path.stem.replace('_', ' ').title()}"
                st.image(str(p_path), caption=label, use_container_width=True)

    # Display saved training.png from benchmark root (or summary_dir) with fallback to dynamic curves
    saved_training_plots = sorted(
        {
            p
            for p in [summary_dir / "training.png", bench_dir / "training.png", *bench_dir.rglob("training.png")]
            if p.is_file()
        }
    )
    if saved_training_plots:
        st.subheader("Training Curves (Development Selection)")
        for t_plot in saved_training_plots:
            st.image(str(t_plot), caption=str(t_plot.relative_to(bench_dir)) if t_plot.is_relative_to(bench_dir) else t_plot.name, use_container_width=True)
    else:
        run_histories: list[list[dict[str, Any]]] = []
        for candidate_root in [bench_dir, *DEFAULT_ARTIFACT_DIRS, PROJECT_ROOT / "runs"]:
            if not candidate_root.is_dir():
                continue
            for run_dir in [candidate_root, *[p for p in candidate_root.rglob("*") if p.is_dir()]]:
                epoch_metas = sorted(run_dir.glob("epoch-*/metadata.json"))
                if epoch_metas:
                    rows = [json.loads(p.read_text(encoding="utf-8")) for p in epoch_metas]
                    rows = [r for r in rows if "epoch" in r and "train_loss" in r and "dev_eer" in r]
                    if rows:
                        run_histories.append(sorted(rows, key=lambda r: r["epoch"]))

        if run_histories:
            st.subheader("Training Curves (Development Selection)")
            fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), layout="constrained")
            for rows in run_histories:
                xs = [r["epoch"] for r in rows]
                lbl = f"{rows[0].get('variant', 'run')} ({rows[0].get('run_id', '')})"
                axes[0].plot(xs, [r["train_loss"] for r in rows], marker="o", label=lbl)
                axes[1].plot(xs, [100.0 * r["dev_eer"] for r in rows], marker="o", label=lbl)
            axes[0].set(title="Training Objective", xlabel="Epoch", ylabel="Weighted Cross-Entropy")
            axes[1].set(title="Checkpoint Selection", xlabel="Epoch", ylabel="Dev-Select EER (%)")
            for ax in axes:
                ax.legend()
                ax.grid(alpha=0.25)
            st.pyplot(fig)
            plt.close(fig)


def main() -> None:
    st.set_page_config(
        page_title="Audio Deepfake Detector (Offline Demo)",
        layout="wide",
    )
    st.title("Audio Deepfake Detector — Offline Research Demo")
    st.caption(
        "Localhost-only CPU evaluation & comparison interface (B0 vs M1). "
        "No external network calls or telemetry."
    )

    tab_upload, tab_bench = st.tabs(["Offline Audio Uploader", "Benchmark Results & Graphs"])
    with tab_upload:
        _render_upload_tab()
    with tab_bench:
        _render_benchmark_tab()


if __name__ == "__main__":
    main()
