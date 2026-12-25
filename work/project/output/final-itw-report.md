# Independent Evaluation & Offline Demo Report (In-the-Wild 1,200-Trial Audit)

**Date:** 19 December 2026  
**Status:** Independent In-the-Wild paired evaluation complete; official ASVspoof 2019 LA 71,237-trial Kaggle archive pending arrival (`v384850641`).  
**Recommendation:** **Retain Baseline `B0`** (M1 promotion criteria unmet: M1 EER deteriorated by `+6.33 pp` vs B0 on In-the-Wild).

---

## 1. Frozen Artifacts & Provenance
- **B0 (`b0-s7-e6`, epoch 5)**: `runs/b0-kaggle-384730896/b0-s7-e6/epoch-005/weights.pt` (`sha256=570efe2abb7c672c928ff3dbe7e15f72b5a326e6f75a1097393f5c5479313ec1`), `297,866` params, `6.39535%` dev-select EER.
- **M1 (`m1-s7-e6`, epoch 6)**: `runs/m1-kaggle-384752375/m1-s7-e6/epoch-006/weights.pt` (`sha256=dad817c7cdcc3fc8d0f35759099b22c3f1f786d9d3a1494f594137cf98fe4405`), `297,866` params, `2.50533%` dev-select EER.
- **Frozen Grouped Calibrators (`runs/eval-kaggle-384850641-provenance/freeze/{B0,M1}-cal.json`)**: Fit on 5,235 dev-`cal` clips (`903` bona fide, `4,332` spoof, `8` speaker groups):
  - `B0`: `Brier=0.07296`, `ECE=0.01225`, `slope=1.7806`, `intercept=-2.3104` (passed gates).
  - `M1`: `Brier=0.07630`, `ECE=0.01913`, `slope=1.3416`, `intercept=-1.5750` (passed gates).
- **Sealed Independent Test Manifest**: `data/in-the-wild-audit/test.csv` (`sha256=57322c133f92610edc3f2256157fd44c1dbe770d3585dd726d0f127cb8352ec5`, `1,200` trials: `600` bona fide / `600` spoof across `54` speaker groups).
- **Freeze & Scoring Records**: `output/benchmarks/in-the-wild/freeze.json` (`sha256=7a74aa0d446246c234f53ba8c35bfe2238ca8a38e2588d65c0069c02c64a4b9c`), `output/benchmarks/in-the-wild/test_scores/scoring.json` (RTX 3050 CUDA, `batch=8`, `38.51 s` for both models).

---

## 2. Independent In-the-Wild Paired Results (`N = 1,200`, `54` speaker groups)

| Metric | B0 (`epoch-005`) | M1 (`epoch-006`) | Delta (`M1 - B0`) |
| --- | --- | --- | --- |
| **EER** | **37.17%** | **43.50%** | **+6.33 pp** |
| **95% Cluster Bootstrap CI (2,000 reps)** | `[32.23%, 42.50%]` | `[38.03%, 50.21%]` | `[+2.46 pp, +11.01 pp]` |
| **Track 1 minDCF** (`pi_spf=0.05`) | 0.9372 | 1.0000 | +0.0628 |
| **ROC-AUC** | 0.6736 | 0.6044 | -0.0692 |
| **PR-AUC / Average Precision** | 0.6151 / 0.6163 | 0.5552 / 0.5565 | -0.0599 / -0.0598 |
| **actDCF** (`LLR` Bayes thr `-0.642`) | 1.7928 | 1.5455 | -0.2473 |
| **Cllr** (bits) | 3.7358 | 2.5224 | -1.2134 |
| **Brier / ECE (10-bin)** | 0.4533 / 0.4607 | 0.3794 / 0.3599 | -0.0739 / -0.1008 |
| **Frozen-Threshold Accuracy / Bal. Acc** | 51.33% / 51.33% | 54.67% / 54.67% | +3.33 pp |
| **FPR (Human flagged AI) / FNR (AI missed)** | 96.50% / 0.83% | 85.67% / 5.00% | -10.83 pp / +4.17 pp |
| **MCC** | 0.0916 | 0.1579 | +0.0663 |

### Scientific Interpretation
1. **Domain-Shift Generalization**: While `M1` achieved a lower development-selection EER on ASVspoof 2019 LA (`2.51%` vs `6.40%`), `B0` generalized significantly better on the unseen In-the-Wild corpus (`37.17%` vs `43.50%` EER; paired cluster bootstrap 95% CI `[+2.46 pp, +11.01 pp]` excludes zero in favor of `B0`). Preserving componentwise max-fusion (`B0`) acted as a better regularizer under the 6-epoch scratch budget.
2. **Calibration Shift Under Domain Shift**: Both ASVspoof 2019 dev-calibrated models exhibited severe threshold and probability miscalibration on In-the-Wild (`FPR = 96.50%` for B0 and `85.67%` for M1 at `LLR = 0`, `ECE = 0.461` / `0.360`), confirming the S08/S09 warning that domain-specific calibration degrades under out-of-domain acoustic shifts.

---

## 3. Generated Graphs, Persisted Run Commands & Runnable Paths
- **Paired Comparison & Plots**: `output/benchmarks/in-the-wild/compare/comparison.json`, `B0/metrics.json`, `M1/metrics.json`, and PNGs (`roc_curve.png`, `pr_curve.png`, `score_distribution.png`, `reliability_diagram.png`, `confusion_matrix.png`).
- **Training Curves**: `output/benchmarks/training.png`
- **Staged Demo Checkpoints**: `checkpoints/B0/{weights.pt,metadata.json,calibration.json}` and `checkpoints/M1/{weights.pt,metadata.json,calibration.json}`.
- **Intended Offline Demo URL**: `http://127.0.0.1:8501` via `launch-demo.cmd` (passes `--global.developmentMode false --server.address 127.0.0.1 --server.port 8501 --browser.serverAddress 127.0.0.1 --browser.serverPort 8501 --browser.gatherUsageStats false --server.fileWatcherType none`). Native browser upload verification with the official development fixture is owned by Sol.
- **Persisted Commands & Observed Results**:
  - Extract M1 export: `python tools/extract_corpus.py "$env:USERPROFILE\Downloads\results (1).zip" runs\m1-kaggle-384752375` -> 39 entries passed ZIP CRC validation.
  - CPU reload (30 iters): `python tools/verify_artifact.py runs\b0-kaggle-384730896\b0-s7-e6\epoch-005\weights.pt <fixture> --iterations 30` -> `p50=285.66 ms`, `p95=301.82 ms`; `M1 epoch-006` -> `p50=295.81 ms`, `p95=308.70 ms` (`consistent_cpu_reload=true`).
  - ITW freeze + CUDA scoring + compare: `python tools/post_freeze_finish.py --device cuda --batch 8 --workers 2` -> `1,200` trials scored in `38.51 s`, `B0` EER `37.17%`, `M1` EER `43.50%`, delta `+6.33 pp`.
  - Training plot: `python tools/benchmark.py training-plot --runs runs\b0-kaggle-384730896\b0-s7-e6 runs\m1-kaggle-384752375\m1-s7-e6 --out output\benchmarks\training.png`.
  - Automated tests: `python -m pytest tests/ -v` -> `10 passed`; `streamlit.testing.v1.AppTest` -> `tabs=2, metrics=8`, zero exceptions.
  - Official Archive Parity Check (pending `v384850641` export): `python tools/post_freeze_finish.py --official-dir <EXTRACTED_OFFICIAL_DIR> --watch-official-sec 1800`.
