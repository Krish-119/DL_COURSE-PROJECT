# Preliminary Academic Report: Scratch-Trained AASIST Audio Deepfake Detection & Offline Deployment

**Date:** 19 December 2026  
**Status:** Preliminary (Both `B0` and `M1` scratch training completed and verified locally; grouped `cal` scoring on `ASVspoof2019_LA_dev` and sealed test evaluation pending)  
**Scope Notice:** All benchmark and independent test sets remain sealed. Development selection metrics reported below are non-benchmark progress indicators and must not be cited as test performance.

---

## 1. Abstract & Research Objective

This project evaluates whether replacing componentwise branch max-fusion in the scratch-trained **AASIST** raw-waveform countermeasure (**B0**) with separate per-branch readout averaging (**M1**) improves out-of-distribution generalization on modern audio deepfakes without degrading historical ASVspoof 2019 Logical Access (LA) performance. Both models are trained strictly from scratch (no pretrained weights or cross-variant parameter transfer) under matched seeds, manifests, and compute budgets, and are paired with an offline CPU demonstration application enforcing signal-activity gating and calibrated uncertainty reporting.

---

## 2. Experimental Design & Controls

### 2.1 Architecture & Controlled Intervention
- **Baseline (`B0`)**: Pinned upstream AASIST topology (`detector/upstream/AASIST.py`, `AASIST.conf`), **297,866** trainable scalar parameters, taking 1-D `float32` mono 16 kHz waveforms of **64,600 samples** (4.0375 s; initial slice or repeat-padded for evaluation, seeded random crop `[0, L - 64600]` for training). Forward returns `(embedding, logits)` with logits ordered `[spoof, bona_fide]` and AI margin `s = z_spoof - z_bona`.
- **Intervention (`M1`, owned by parallel training session)**: Preserves all upstream encoder, sinc-filter, homogeneous GAT, and heterogeneous branch layers and parameter counts (`297,866`), modifying only the final branch fusion from componentwise `max(branch1, branch2)` before readout to separate 160-D branch readouts averaged with fixed `0.5` weights before the final dropout and linear classifier.

### 2.2 Training Budget & Reproducibility
- **Runner & Schedule (`notebooks/b0-s7-e6.ipynb`, `tools/kaggle_train.py`)**: Seed `7`, `6` epochs, `8,192` training clips / `2,048` dev-selection clips per epoch, microbatch `12`, gradient accumulation `2`, `4` DataLoader workers, FP16 AMP on Kaggle T4 (15,360 MiB physical VRAM).
- **Artifact Contract**: Weights-only PyTorch state dict (`weights.pt`) paired with `metadata.json` (`variant`, `sha256`, `seed`, `epoch`, `run_id`) verified via SHA-256 and strict CPU reload (`weights_only=True`).

### 2.3 Evaluation & Sealing Protocol
- **Development Partition**: `train`, `select` (checkpoint selection), and `cal` (grouped affine logistic calibration targeting equal-prior LLR, `LLR = a * bona_margin + b`).
- **Calibration Gates**: Positive finite slope on `bona_margin`, grouped out-of-fold equal-prior `Brier < 0.25`, and 10-bin equal-frequency `ECE <= 0.10`. When invalid or unavailable, probabilities are hidden and a development-only fallback margin band is used.
- **Sealed Independent Test**: `data/in-the-wild-audit/test.csv` (**1,200** CRC-verified trials, 600 spoof / 600 bona fide across **54** speaker groups; SHA-256 `57322c133f92610edc3f2256157fd44c1dbe770d3585dd726d0f127cb8352ec5`). Remains sealed until both `B0` and `M1` checkpoints, grouped calibrators, and manifest digests are frozen.
- **Metrics**: Standalone `EER`, Track 1 normalized `minDCF` (`pi_spoof=0.05`, `C_miss=1`, `C_fa=10`), `actDCF`, `Cllr`, `ROC-AUC`, `PR-AUC`, `Average Precision`, binary operating-point metrics (`Accuracy`, `Balanced Accuracy`, `Precision`, `Recall`, `F1`, `FPR`, `FNR`, `MCC`), and 2,000-replicate deterministic speaker-cluster bootstrap 95% CIs.

---

## 3. Preliminary Observed Results

### 3.1 Matched `B0` (`b0-s7-e6`) vs `M1` (`m1-s7-e6`) Kaggle Training Runs
| Metric / Observation | B0 (`b0-s7-e6`) | M1 (`m1-s7-e6`) | Notes |
| --- | --- | --- | --- |
| Trainable Parameters | 297,866 | 297,866 | Exact parameter-count parity |
| Manifests (`train`/`select`/`cal`) | `cc69a34c...` / `8622c3ce...` / `359440c2...` | Identical SHA-256 | Verified byte-for-byte |
| Epoch 1 Dev-Select EER | 22.6013% | 21.5885% | Both passed CPU reload |
| Selected Best Checkpoint | **Epoch 5 — 6.39535%** | **Epoch 6 — 2.50533%** | Development selection only |
| Laptop CPU Reload (30 iters) | p50 `285.66 ms`, p95 `301.82 ms` | p50 `295.81 ms`, p95 `308.70 ms` | M1 within +2.3% of B0 p95 (gate <=20%) |
| Training Curve Plot | `output/benchmarks/training.png` | `output/benchmarks/training.png` | Generated from `epoch-*/metadata.json` |
| Sealed Test / Official Eval | **Pending (Sealed)** | **Pending (Sealed)** | Blocked on `dev cal` freeze |

### 3.2 Offline Evaluation, Inference & Demo Suite
- **Implemented Modules**: `detector/model.py` (`B0`/`BL`; `M1` locked pending export), `detector/data.py`, `detector/evaluate.py`, `detector/inference.py`, `app.py`, `launch-demo.cmd`, and `VERIFICATION.md`.
- **Automated Verification**: `10/10` unit tests passing (`tests/test_evaluate.py`, `tests/test_inference.py`, `tests/test_model_and_data.py`, `tests/test_app_smoke.py`) covering score orientation, calibration gates, `weights_sha256` validation, fallback uncertainty band, cluster bootstrap, WAV/FLAC validation, 20 ms RMS signal activity gating, and `297,866`-parameter `B0` forward pass.

---

## 4. Known Limitations & Pending Work
1. **Grouped `cal` Scoring & Freeze**: `ASVspoof2019_LA_dev` audio is mounted on Kaggle (not extracted locally; `data/LA.zip.part` is partial). Both `B0` (`epoch-005`) and `M1` (`epoch-006`) must be scored on `cal.csv` on Kaggle, then frozen via `tools/post_freeze_finish.py` before unsealing `data/in-the-wild-audit/test.csv`.
2. **Calibration & Test Metrics**: Calibrated `actDCF`, `Cllr`, `Brier`, `ECE`, and sealed test metrics remain unmeasured until `dev cal` scores are frozen.
3. **Claim Boundaries**: Initial 4.04 s windowing can miss late/partial synthesis; silence-heavy or non-English clips may trigger the `< 1.0 s` active-energy `Uncertain` gate; single-clip demo outputs do not certify provenance.
