# Scratch-Trained AASIST Audio Deepfake Detector

Controlled comparison of baseline **B0** (upstream AASIST componentwise branch max-fusion) vs **M1** (per-branch readout averaging) trained from scratch on ASVspoof 2019 Logical Access (LA), evaluated with grouped out-of-fold calibration on a sealed 1,200-trial In-the-Wild audit and official 71,237-trial ASVspoof 2019 LA eval, and served via an offline localhost Streamlit demonstration.

---

## Key Results Summary

| Split / Benchmark | B0 (`epoch-005`) | M1 (`epoch-006`) | Delta (`M1 - B0`) | Status |
| --- | --- | --- | --- | --- |
| ASVspoof 2019 LA Dev-Select (`2,048` trials) | 6.39535% EER | 2.50533% EER | -3.89 pp | Measured |
| ASVspoof 2019 LA Grouped Cal (`5,235` trials, `8` groups) | Brier `0.07296`, ECE `0.01225` | Brier `0.07630`, ECE `0.01913` | Both passed gates | Measured |
| **In-the-Wild Audit** (`1,200` trials, `54` groups) | **37.17% EER** `[32.23%, 42.50%]` | **43.50% EER** `[38.03%, 50.21%]` | **+6.33 pp** `[+2.46, +11.01]` | **Measured (Retain B0)** |
| Official ASVspoof 2019 LA Eval (`71,237` trials, `bona-logit`) | **9.80265% EER** (`min t-DCF 0.252890`) | **6.70295% EER** (`min t-DCF 0.185776`) | **-3.09970 pp** | **Measured (`v384850641`)** |
| Official ASVspoof 2019 LA Eval (`71,237` trials, `AI-margin`) | **9.43830% EER** (`minDCF 0.22948`) | **6.74135% EER** (`minDCF 0.17484`) | **-2.69695 pp** | **Measured (distinct protocol)** |

---

## Runtime Dependencies & Installation

- **Tested Environment**: Python `3.13.2` (Windows) with [requirements.txt](file:///C:/Users/ariha/Documents/ChatGPT/dl/requirements.txt) (`torch==2.11.0`, `numpy==2.5.5`, `pandas==3.1.2`, `scipy==1.17.1`, `scikit-learn==1.9.0`, `matplotlib==3.9.3`, `soundfile==0.14.0`, `streamlit==1.68.0`, `pytest==9.2.0`).
- **One-Time Setup (Fresh Submission ZIP / Clean Environment)**:
  ```powershell
  python -m venv .venv
  .venv\Scripts\Activate.ps1
  pip install -r requirements.txt
  ```
- **Offline Use (Vendored Runtime or Installed `.venv`)**:
  - If `runtime/packages/` is present locally, `launch-demo.cmd` uses it automatically (`PYTHONPATH=.;runtime\packages`).
  - If `runtime/packages/` is absent (such as in `output/submission-package.zip`), `launch-demo.cmd` sets `PYTHONPATH=.` and uses your active virtual environment / `site-packages`.
  - All inference, audio decoding, and benchmark viewing run strictly offline with zero network calls.

---

## Quick Start

1. **Launch Offline Streamlit Demo** (intended URL: `http://127.0.0.1:8501`):
   ```cmd
   launch-demo.cmd
   ```
   Compares staged `checkpoints/B0/` and `checkpoints/M1/` side-by-side on WAV/FLAC uploads (<= 20 MiB, <= 60 s, 20 ms RMS activity gate, calibrated `P(AI)` under 50:50 prior) and displays frozen benchmark metrics/plots separately.

2. **Stage Official Kaggle Export (`runs/eval-kaggle-384850641/eval-output`) & Package Submission**:
   ```powershell
   $env:PYTHONPATH=".;runtime\packages"
   python tools/post_freeze_finish.py --official-dir runs\eval-kaggle-384850641\eval-output
   python tools/package_submission.py --official-dir runs\eval-kaggle-384850641\eval-output --out output\submission-package.zip
   ```

3. **Run Automated Verification Suite**:
   ```powershell
   $env:PYTHONPATH=".;runtime\packages"
   python -m pytest tests/ -v
   ```

---

## Repository Structure

- `detector/`: Core package (`model.py`, `data.py`, `evaluate.py`, `inference.py`, `upstream/` pinned AASIST source).
- `tools/`: Training, verification, scoring, benchmarking, post-freeze runner (`post_freeze_finish.py`), and submission packager (`package_submission.py`).
- `app.py`, `launch-demo.cmd`: Offline localhost Streamlit application and launcher.
- `checkpoints/{B0,M1}/`: Verified selected weights (`weights.pt`, `metadata.json`, `calibration.json`).
- `output/`: Reports (`final-academic-report.md`, `final-itw-report.md`, `preliminary-academic-report.md`), benchmark JSONs/plots (`output/benchmarks/`), and research PDFs (`output/pdf/`).
- `research/`: Preserved S01–S10 research reports and specifications.
- `tests/`: Automated unit and smoke test suite (`10` tests).
- `runs/`: Local preserved Kaggle training/evaluation exports (all 6 epochs kept locally; excluded from submission ZIP except selected bundles & provenance).
