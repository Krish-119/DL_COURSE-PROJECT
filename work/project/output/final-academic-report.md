# Final Academic Report: Scratch-Trained AASIST vs Branch Readout Fusion (B0 vs M1)

**Date:** 19 December 2026  
**Status:** Complete (In-the-Wild 1,200-trial audit, Official ASVspoof 2019 LA 71,237-trial evaluation, `output/checkpoint-verification.json`, and Sol's native browser upload verification all completed).  
**Model Recommendation:** **Retain Baseline `B0` as default** (M1 promotion criteria unmet on the independent In-the-Wild test, despite M1's in-domain gain on ASVspoof 2019 LA).

---

## 1. Abstract

We evaluate whether replacing componentwise branch max-fusion in a scratch-trained **AASIST** raw-waveform deepfake detector (**B0**) with separate per-branch readout averaging (**M1**) improves out-of-distribution generalization on modern audio deepfakes while preserving historical ASVspoof 2019 Logical Access (LA) performance. Both models (`297,866` trainable parameters) were trained strictly from scratch under identical seeds (`7`), 6-epoch schedules, and SHA-256-verified manifests, calibrated via grouped out-of-fold affine logistic regression on `5,235` development clips, and evaluated on a sealed `1,200`-trial In-the-Wild audit (`54` speaker groups) plus the official `71,237`-trial ASVspoof 2019 LA evaluation set. Although `M1` achieved lower development-selection EER (`2.51%` vs `6.40%`), `B0` generalized significantly better on In-the-Wild (`37.17%` vs `43.50%` EER; paired cluster bootstrap delta `+6.33 pp`, 95% CI `[+2.46 pp, +11.01 pp]`). Per our preregistered promotion rule, **B0 is retained**.

---

## 2. Architecture, Training & Calibration Protocol

### 2.1 Controlled Architectural Intervention
- **Baseline (`B0`)**: Pinned upstream AASIST (`detector/upstream/AASIST.py`, `AASIST.conf`), **297,866** trainable parameters, `64,600`-sample (4.0375 s) 16 kHz mono float32 input. Computes componentwise `max(T1, T2)`, `max(S1, S2)`, `max(m1, m2)` across the two heterogeneous graph branches prior to readout and `Linear(160, 2)` (`[spoof, bona_fide]`).
- **Intervention (`M1`)**: Identical backbone, initialization, and parameter count (`297,866`), computing separate 160-D readouts for each heterogeneous branch and averaging them (`0.5 * (r1 + r2)`) before the shared dropout and classifier.

### 2.2 Matched Scratch Training & Development Calibration
- **Schedule**: Seed `7`, `6` epochs, `8,192` train / `2,048` dev-select clips per epoch, microbatch `12`, accumulation `2`, FP16 AMP on Kaggle T4.
- **Manifest Parity**: `train.csv` (`cc69a34c...`), `select.csv` (`8622c3ce...`), and `cal.csv` (`359440c2...`) matched byte-for-byte between `runs/b0-kaggle-384730896/b0-s7-e6` and `runs/m1-kaggle-384752375/m1-s7-e6`.
- **Selected Checkpoints**:
  - `B0`: **Epoch 5** (`6.39535%` dev-select EER, `sha256=570efe2abb7c672c928ff3dbe7e15f72b5a326e6f75a1097393f5c5479313ec1`).
  - `M1`: **Epoch 6** (`2.50533%` dev-select EER, `sha256=dad817c7cdcc3fc8d0f35759099b22c3f1f786d9d3a1494f594137cf98fe4405`).
- **Grouped Calibration (`5,235` dev-`cal` trials, `8` speaker groups)**:
  - `B0`: `Brier = 0.07296`, `NLL = 0.24845`, `ECE = 0.01225`, `slope = 1.7806`, `intercept = -2.3104` (passed gates: `Brier < 0.25`, `ECE <= 0.10`).
  - `M1`: `Brier = 0.07630`, `NLL = 0.25479`, `ECE = 0.01913`, `slope = 1.3416`, `intercept = -1.5750` (passed gates).

---

## 3. Evaluation Results

### 3.1 Independent In-the-Wild Audit (`N = 1,200`, `600` bona fide / `600` spoof, `54` speaker groups)
Scored on RTX 3050 CUDA (`batch=8`, `38.51 s` total) under freeze `7a74aa0d...` and manifest `57322c133f92610edc3f2256157fd44c1dbe770d3585dd726d0f127cb8352ec5`:

| Metric | B0 (`epoch-005`) | M1 (`epoch-006`) | Delta (`M1 - B0`) |
| --- | --- | --- | --- |
| **EER** | **37.17%** | **43.50%** | **+6.33 pp** |
| **95% Cluster Bootstrap CI (2,000 reps)** | `[32.23%, 42.50%]` | `[38.03%, 50.21%]` | `[+2.46 pp, +11.01 pp]` |
| **Track 1 minDCF** (`pi_spf=0.05`) | 0.9372 | 1.0000 | +0.0628 |
| **ROC-AUC** | 0.6736 | 0.6044 | -0.0692 |
| **PR-AUC / Average Precision** | 0.6151 / 0.6163 | 0.5552 / 0.5565 | -0.0599 / -0.0598 |
| **actDCF / Cllr** | 1.7928 / 3.7358 | 1.5455 / 2.5224 | -0.2473 / -1.2134 |
| **Brier / 10-bin ECE** | 0.4533 / 0.4607 | 0.3794 / 0.3599 | -0.0739 / -0.1008 |
| **Frozen-Threshold Accuracy** | 51.33% | 54.67% | +3.33 pp |
| **FPR (Human->AI) / FNR (AI->Human)** | 96.50% / 0.83% | 85.67% / 5.00% | -10.83 pp / +4.17 pp |
| **MCC** | 0.0916 | 0.1579 | +0.0663 |

### 3.2 Official ASVspoof 2019 LA Evaluation (`71,237` trials, `67` speaker groups — `v384850641`)
Scored on Kaggle (`runs/eval-kaggle-384850641/eval-output`, staged at `output/benchmarks/official-asvspoof2019/`, byte-for-byte calibration parity verified):

| Protocol / Metric | B0 (`epoch-005`) | M1 (`epoch-006`) | Delta (`M1 - B0`) |
| --- | --- | --- | --- |
| **Official 2019 `bona-logit` EER** | 9.80265% | 6.70295% | -3.09970 pp |
| **Official 2019 `min t-DCF`** | 0.252890 | 0.185776 | -0.067114 |
| **AI-Margin EER** (`distinct protocol`) | 9.43830% `[8.66%, 10.28%]` | 6.74135% `[5.91%, 7.57%]` | -2.69695 pp `[-3.20, -2.15]` |
| **Track 1 `minDCF`** (`pi_spf=0.05`) | 0.22948 | 0.17484 | -0.05464 |
| **Frozen-Threshold Accuracy / FPR** | 89.54% / 7.57% | 89.90% / 3.54% | +0.36 pp / -4.04 pp |

---

## 4. Runtime Performance & Offline Demonstration

- **Checkpoint & CPU Reload Verification (`output/checkpoint-verification.json`, 30 deterministic CPU forwards on `LA_D_1047731.flac`)**:
  - All 12 epoch weights (`6` B0 + `6` M1) passed SHA-256 checks; selected resume model tensors match exported weights (`resume_state_restored=true`, `resumed_training_executed=false`). Both variants: `297,866` parameters, `1,267,445` weight bytes.
  - `B0`: `p50 = 197.47 ms` (`197.47455 ms`), `p95 = 232.87 ms` (`consistent_cpu_reload=true`).
  - `M1`: `p50 = 197.41 ms` (`197.40520 ms`), `p95 = 235.19 ms` (`consistent_cpu_reload=true`, well within `<= 2.0 s` target and `<= 20%` gate).
- **Offline Streamlit App (`launch-demo.cmd` -> `http://127.0.0.1:8501`, `--server.maxUploadSize 20`)**:
  - Verified `streamlit.testing.v1.AppTest` (`tabs=2, metrics=8`, zero exceptions across both benchmark suites) and `10/10` pytest unit tests.
  - Native browser upload verification (completed by Sol with `LA_D_1047731.flac`): `B0` **Likely human speech** (`P(AI) = 0.040`, `386.6 ms`); `M1` **Likely human speech** (`P(AI) = 0.015`, `252.8 ms`); Benchmark tab rendered matched ITW comparison (`+6.33 pp`), evaluation graphs, and training curves.

---

## 5. Limitations, Domain Tradeoff & Conclusion

1. **Domain Tradeoff (`B0` vs `M1`)**: `M1` (per-branch readout averaging) outperformed `B0` in-domain on ASVspoof 2019 LA (`6.70%` vs `9.80%` official `bona-logit` EER; `0.1858` vs `0.2529` min t-DCF), but `B0` generalized significantly better on the unseen In-the-Wild corpus (`37.17%` vs `43.50%` EER, paired 95% CI `[+2.46 pp, +11.01 pp]`). Per our preregistered independent-primary rule, **B0 is retained as the default model**.
2. **Single-Seed Scope**: Both runs used a single matched seed (`seed = 7`, `6` epochs); multi-seed replication (`3` seeds) remains future work.
3. **Out-of-Domain Calibration Shift**: Both ASVspoof 2019 dev-calibrated models exhibited severe probability miscalibration on In-the-Wild (`ECE = 0.461` / `0.360`), confirming that domain-specific calibration does not transfer across acoustic shifts without target-domain recalibration.
