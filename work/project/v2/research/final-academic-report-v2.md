# Audio Deepfake Detection V2: Empirical Failure Analysis, Controlled M2 Design & Independent Evaluation Protocol

**Date:** 19 December 2026  
**Project Root:** `C:\Users\ariha\Documents\ChatGPT\dl`  
**Status:** V1 baseline and M1 Kaggle runs complete and verified locally. V2 failure-analysis script, M2 gated-readout candidate (`v2/m2/`), and independent evaluation protocol are prepared. M2 was committed as private Kaggle version 385020012. Verified checkpoint and benchmark results are pending.  
**Default Model Recommendation:** **Retain V1 Baseline `B0` (`epoch-005`)** until M2 completes matched training, multi-seed replication, and sealed independent evaluation on ASVspoof 5.

---

## 1. Abstract

This report documents the empirical transition from Version 1 (V1) to Version 2 (V2) of our scratch-trained raw-waveform audio deepfake detection project. In V1, replacing componentwise heterogeneous branch max-fusion in **AASIST** (**B0**) with fixed equal-weight per-branch readout averaging (**M1**) reduced Equal Error Rate (EER) on the official 71,237-trial ASVspoof 2019 Logical Access (LA) evaluation set (`6.70%` vs `9.80%` official `bona-logit` EER; `min t-DCF 0.1858` vs `0.2529`), but degraded generalization on the 1,200-trial In-the-Wild audit (`43.50%` vs `37.17%` EER; paired speaker-cluster bootstrap delta `+6.33 pp`, 95% CI `[+2.46 pp, +11.01 pp]`). Both V1 runs share a single training seed (`seed = 7`).

Re-examining the saved V1 artifacts isolates two distinct failure modes on In-the-Wild: (1) **severe ranking degradation** (`ROC-AUC 0.6736` for B0 and `0.6044` for M1) and (2) **extreme operating-threshold and calibration shift** (frozen ASVspoof 2019 dev-calibrated thresholds produce `96.50%` and `85.67%` human false-positive rates and ECE values of `0.4607` and `0.3599`). Generator-level slices on ASVspoof 2019 LA further show heterogeneous attack behavior, where M1 outperforms B0 on A17 and A19 but regresses on A12, A16, and A18. Guided by this evidence, V2 isolates a single architectural intervention (**M2**: an input-dependent, zero-initialized convex gate over complete branch readouts, exact M1 initialization at step zero) and reserves **ASVspoof 5 evaluation** (Zenodo `14498691`, ODC Attribution v1.0) for independent verification, while labeling both ASVspoof 2019 LA and the In-the-Wild audit as historical comparisons.

---

## 2. Historical V1 Verified Results

> **Evaluation Policy Notice:** Both the official ASVspoof 2019 LA evaluation (`71,237` trials) and the In-the-Wild audit (`1,200` trials) informed V2 architecture and protocol decisions. They are **historical benchmarks** and must not be cited as untouched final tests for M2.

### 2.1 Matched V1 Training Runs (Single Seed: `seed = 7`)
- **Dataset**: ASVspoof 2019 LA (`train` limit `8,192`/epoch, `dev-select` limit `2,048`/epoch, `dev-cal` `5,235` trials across `8` speaker groups).
- **Schedule**: `6` epochs, microbatch `12`, gradient accumulation `2`, Adam (`lr=1e-4`, `weight_decay=1e-4`), CosineAnnealingLR (`eta_min=5e-6`), class weights `[0.1, 0.9]`, FP16 AMP on Kaggle T4.
- **Manifest SHA-256 parity (byte-for-byte identical between B0 and M1)**:
  - `train.csv`: `cc69a34c2b1f2fb0514c4d15f9bb3999df1f68de62e805348f824ef35b63692e`
  - `select.csv`: `8622c3ce5241be278b883cf3d493754175cc9b82635223dca97fcf4d59bb738b`
  - `cal.csv`: `359440c2252fca924e0c3939962117028d8b6d7382b2c4c72b83fb8d6286a888`
- **Selected Checkpoints**:
  - **B0** (`b0-s7-e6`, epoch 5): `6.39535%` dev-select EER, `297,866` params, `1,267,445` bytes, `sha256=570efe2abb7c672c928ff3dbe7e15f72b5a326e6f75a1097393f5c5479313ec1`.
  - **M1** (`m1-s7-e6`, epoch 6): `2.50533%` dev-select EER, `297,866` params, `1,267,445` bytes, `sha256=dad817c7cdcc3fc8d0f35759099b22c3f1f786d9d3a1494f594137cf98fe4405`.
- **CPU Reload Latency** (30 deterministic forwards on `LA_D_1047731.flac`): B0 `197.47 ms` p50 / `232.87 ms` p95; M1 `197.41 ms` p50 / `235.19 ms` p95.

### 2.2 Benchmark Summary

| Benchmark (Role) | Metric | B0 (`epoch-005`) | M1 (`epoch-006`) | Delta (`M1 - B0`) |
| --- | --- | --- | --- | --- |
| **ASVspoof 2019 LA Eval** (`71,237`, `67` groups, historical) | Official `bona-logit` EER | `9.80265%` | `6.70295%` | `-3.09970 pp` |
| ASVspoof 2019 LA Eval | Official `min t-DCF` | `0.252890` | `0.185776` | `-0.067114` |
| ASVspoof 2019 LA Eval | AI-margin EER `[95% CI]` | `9.43830%` `[8.66%, 10.28%]` | `6.74135%` `[5.91%, 7.57%]` | `-2.69695 pp` `[-3.20, -2.15]` |
| ASVspoof 2019 LA Eval | Track 1 `minDCF` | `0.22948` | `0.17484` | `-0.05464` |
| ASVspoof 2019 LA Eval | `ROC-AUC` / `PR-AUC` | `0.9652` / `0.9956` | `0.9806` / `0.9975` | `+0.0154` / `+0.0019` |
| ASVspoof 2019 LA Eval | Frozen Thr Acc / FPR / FNR | `89.54%` / `7.57%` / `10.80%` | `89.90%` / `3.54%` / `10.86%` | `+0.36 pp` / `-4.04 pp` / `+0.06 pp` |
| ASVspoof 2019 LA Eval | `ECE` / `Brier` / `Cllr` | `0.0881` / `0.0724` / `0.3540` | `0.1052` / `0.0714` / `0.2652` | `+0.0171` / `-0.0010` / `-0.0888` |
| **In-the-Wild Audit** (`1,200`, `54` groups, historical) | EER `[95% CI]` | **`37.17%`** `[32.23%, 42.50%]` | `43.50%` `[38.03%, 50.21%]` | **`+6.33 pp`** `[+2.46, +11.01]` |
| In-the-Wild Audit | Track 1 `minDCF` | `0.9372` | `1.0000` | `+0.0628` |
| In-the-Wild Audit | `ROC-AUC` / `PR-AUC` | `0.6736` / `0.6151` | `0.6044` / `0.5552` | `-0.0692` / `-0.0599` |
| In-the-Wild Audit | Frozen Thr Acc / FPR / FNR | `51.33%` / `96.50%` / `0.83%` | `54.67%` / `85.67%` / `5.00%` | `+3.33 pp` / `-10.83 pp` / `+4.17 pp` |
| In-the-Wild Audit | `ECE` / `Brier` / `Cllr` | `0.4607` / `0.4533` / `3.7358` | `0.3599` / `0.3794` / `2.5224` | `-0.1008` / `-0.0739` / `-1.2134` |

---

## 3. Empirical Failure Analysis (Measured Facts vs. Hypotheses)

All statistics below are reproducible with `python v2/research/failure_analysis.py` (pure standard library).

### 3.1 Ranking Degradation vs. Operating-Threshold Shift

| Dataset | Model | Ranking EER | Frozen Thr (`llr=0`) | Oracle EER Thr | Threshold Shift | Frozen FPR (Human→AI) | Frozen FNR (AI→Human) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| ASVspoof 2019 LA Eval | B0 | `9.44%` | `-1.298` | `-1.461` | `-0.164` | `7.57%` | `10.80%` |
| ASVspoof 2019 LA Eval | M1 | `6.74%` | `-1.174` | `-1.833` | `-0.660` | `3.54%` | `10.86%` |
| In-the-Wild Audit | B0 | `37.17%` | `-1.298` | `+1.966` | **`+3.264`** | **`96.50%`** | `0.83%` |
| In-the-Wild Audit | M1 | `43.50%` | `-1.174` | `+1.408` | **`+2.582`** | **`85.67%`** | `5.00%` |

- **Measured fact:** On ASVspoof 2019 LA, dev-calibrated thresholds sit close to the evaluation EER point (shift `-0.164` B0, `-0.660` M1). On In-the-Wild, the optimal EER threshold jumps by **`+3.264` (B0)** and **`+2.582` (M1)** in AI margin. Consequently, B0 flags `579/600` genuine human recordings as AI (`96.50%` FPR) and M1 flags `514/600` (`85.67%` FPR).
- **Measured fact (calibration transfer):** On `dev-cal` (`5,235` trials), B0 achieved `ECE = 0.0123` (`slope = 1.7806`, `intercept = -2.3104`) and M1 achieved `ECE = 0.0191` (`slope = 1.3416`, `intercept = -1.5750`). On In-the-Wild, B0's reliability bins are severely overconfident toward AI in every single bin (e.g., lowest decile predicts mean `P(AI) = 0.681` vs empirical `0.142`; highest decile predicts `0.99996` vs `0.675`). M1 is similarly overconfident (`ECE = 0.3599`, lowest decile `0.281` vs `0.250`, highest decile `0.9997` vs `0.575`).
- **Measured fact (independent of threshold):** Even with an oracle dataset threshold, B0 still misclassifies `37.17%` and M1 `43.50%` of In-the-Wild clips. Thus, **calibration failure does not explain the ranking gap**—both ranking and threshold transfer must be measured separately in V2.

### 3.2 Generator-Slice Heterogeneity on ASVspoof 2019 LA Eval (`4,914` trials per attack)

| Attack | B0 FNR | M1 FNR | Delta (`M1 - B0`) | Interpretation |
| --- | --- | --- | --- | --- |
| A07 | `0.41%` | `0.53%` | `+0.12 pp` | Near ceiling for both |
| A08 | `1.32%` | `3.13%` | `+1.81 pp` | Slight B0 advantage |
| A09 | `0.00%` | `0.00%` | `0.00 pp` | Solved for both |
| A10 | `0.83%` | `1.20%` | `+0.37 pp` | Near ceiling for both |
| A11 | `0.06%` | `0.06%` | `0.00 pp` | Solved for both |
| **A12** | `4.58%` | `10.97%` | **`+6.39 pp`** | **M1 regression** |
| A13 | `0.00%` | `0.04%` | `+0.04 pp` | Solved for both |
| A14 | `0.69%` | `2.38%` | `+1.69 pp` | Slight B0 advantage |
| A15 | `1.30%` | `3.87%` | `+2.56 pp` | Moderate B0 advantage |
| **A16** | `15.59%` | `18.62%` | **`+3.03 pp`** | **M1 regression** |
| **A17** | `56.45%` | `40.37%` | **`-16.08 pp`** | **Large M1 gain** |
| **A18** | `32.13%` | `41.51%` | **`+9.38 pp`** | **Large M1 regression** |
| **A19** | `26.98%` | `18.44%` | **`-8.55 pp`** | **Large M1 gain** |

- **Measured fact:** M1's aggregate in-domain gain comes heavily from **A17** (`-16.08 pp`) and **A19** (`-8.55 pp`), while simultaneously losing substantial ground on **A18** (`+9.38 pp`), **A12** (`+6.39 pp`), and **A16** (`+3.03 pp`).
- **Implication:** Fixed `0.5/0.5` averaging across the two heterogeneous graph branches does not uniformly dominate max-fusion across attack families.

### 3.3 Explicit Separation: Measured Facts vs. Untested Hypotheses

**Measured facts (supported directly by V1 artifacts):**
1. B0 outperforms M1 on In-the-Wild EER (`37.17%` vs `43.50%`, 95% CI on delta `[+2.46 pp, +11.01 pp]`).
2. M1 outperforms B0 on ASVspoof 2019 LA Eval EER (`6.70%` vs `9.80%` official `bona-logit`).
3. Both models suffer severe threshold shift (`+3.26` / `+2.58` AI-margin) and miscalibration (`ECE 0.461` / `0.360`) on In-the-Wild.
4. M1's per-generator FNR improves on A17/A19 and regresses on A12/A16/A18.
5. V1 covers a single seed (`seed = 7`), single training corpus (ASVspoof 2019 LA), and fixed `64,600`-sample window.

**Untested hypotheses (must not be stated as causes without controlled experiments):**
1. *Branch fusion hypothesis:* An input-dependent convex gate between the two complete branch readouts (M2) could combine branch strengths better than fixed `0.5/0.5` averaging (M1) or hard componentwise max (B0).
2. *Training-data diversity hypothesis:* Acoustic/codec and generator narrowness of ASVspoof 2019 LA drives the massive human→AI margin shift on In-the-Wild.
3. *Windowing hypothesis:* Single `4.0375 s` deterministic cropping misses late artifacts or reacts poorly to natural pauses/noise in wild audio.
4. *Seed-variance hypothesis:* Some portion of the B0 vs M1 gap may reflect single-seed variance (`seed = 7`).

---

## 4. Controlled V2 Candidate Architecture: M2 (`GatedReadoutAASIST`)

Per `HANDOFF_V2/SUPERVISOR.md`, V2 isolates **one architectural change** while keeping the upstream backbone, data recipe, optimizer, loss weights, and training schedule identical to M1:

- **Source:** `v2/m2/model.py` (`GatedReadoutAASIST`, `build_m2()`) and `v2/m2/train.py`.
- **Change vs. M1:** Replaces fixed `0.5 * (first + second)` with an input-dependent convex gate over the concatenated 160-D branch readouts:
  $$\mathbf{w}(x) = \sigma\!\left(W_g [\mathbf{r}_1; \mathbf{r}_2] + b_g\right), \quad \mathbf{h}(x) = \mathbf{w}(x)\,\mathbf{r}_1 + \left(1 - \mathbf{w}(x)\right)\mathbf{r}_2$$
- **Zero initialization:** `ZeroInitializedLinear(320, 1)` initializes `weight = 0, bias = 0`, so at step zero $\mathbf{w}(x) = 0.5$ identically for every input (exact M1 parity) without consuming RNG state.
- **Parameter count (computed from source):** `297,866` (B0/M1) + `320 * 1 + 1` = **`298,187` trainable parameters**.
- **Training status:** **Untrained.** Self-contained Kaggle notebook generated at `v2/m2/m2-gate-s7-e6.ipynb` via `v2/m2/build_notebook.py`.
- **Deferred separate experiments:** RawBoost/audio augmentation, multi-segment/longer-window inference, multi-dataset training, and multi-seed replication are deliberately kept out of the initial M2 gate run so attribution remains clean.

---

## 5. Datasets & Independent Verification Plan

| Dataset | Source / License | Status | V2 Role | Notes |
| --- | --- | --- | --- | --- |
| **ASVspoof 2019 LA** | Edinburgh DataShare `DOI 10.7488/ds/2555` (ODC-By) | Train/Dev/Eval on Kaggle; local `LA.zip.part` incomplete | Training (`train`/`select`/`cal`), historical eval | `train/select/cal` manifests SHA-256 frozen across B0/M1/M2. |
| **In-the-Wild English** | Fraunhofer / HF `mueller91/In-The-Wild` (noncommercial research; stricter label applies) | Local 1,200-trial audit (`data/in-the-wild-audit/test.csv`) | Historical diagnostic only | Informed V2 design; not an untouched final test. |
| **ASVspoof 5** | Zenodo `14498691` (ODC Attribution v1.0, `142.3 GB`) | Protocols downloaded to `HANDOFF_V2/asv5-protocols.tar.gz` (MD5 `865d0e894ea9f686f0f37e5ae3ae3616`); audio **not local** | **Reserved independent eval** | Held-out audio/labels unopened. Free local disk ~`92.0 GB` requires partial transfer or cloud mount. Exclude archive from redistribution. |
| **WaveFake** | Zenodo `5642694` (CC BY-SA 4.0, `28.9 GB` generated archive) | Candidate only; **not local** | Candidate supplementary eval / stress test | Requires genuine controls and careful speaker matching before evaluation. |

### Promotion Gate for M2
Before promoting M2 over B0, freeze candidate checkpoint, grouped calibration artifact, operating thresholds, speaker groups, and trial IDs. Require:
1. Lower **independent** EER than B0 with a paired speaker-cluster bootstrap 95% CI strictly below zero.
2. Acceptable false-alarm rate (human→AI FPR) and calibration metrics (`actDCF`, `Cllr`, `ECE`, `Brier`) at **frozen** thresholds.
3. Multi-seed replication (recommended: seeds `7, 19, 42`) before claiming a robust architectural improvement.

---

## 6. Limitations & Integrity Statement

- All detector weights in V1 and V2 are trained **strictly from scratch** (no pretrained encoders or detector weights).
- No credentials, API tokens, or redistributable-restricted corpus audio are included in this repository or its V2 handoff archives.
- M2 training was submitted. ASVspoof 5 audio scoring and WaveFake evaluation remain pending. All numerical results in this report derive exclusively from saved V1 artifacts.
