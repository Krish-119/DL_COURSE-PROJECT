# Audio Deepfake Detection V2 — Antigravity Handoff

**Date:** 19 December 2026  
**Project Directory:** `C:\Users\ariha\Documents\ChatGPT\dl`  
**V1 Recovery Archive:** `output/submission-package.zip` (SHA-256 `3012f1cef5417e04562378b4ac4efc700af6938925f991de1932276e791e45c5`)  
**Current Default Model:** **V1 Baseline `B0` (`epoch-005`)** — M2 training was committed to private Kaggle version 385020012. A verified candidate checkpoint and independent evaluation are pending.

---

## 1. What Is Complete vs. Pending

### Completed (V1, preserved intact)
- **B0** scratch training (`seed=7`, `6` epochs, Kaggle `scriptVersionId=384730896`): exported to `runs/b0-kaggle-384730896/b0-s7-e6`, selected `epoch-005` (`6.39535%` dev-select EER).
- **M1** scratch training (`seed=7`, `6` epochs, Kaggle `scriptVersionId=384752375`): exported to `runs/m1-kaggle-384752375/m1-s7-e6`, selected `epoch-006` (`2.50533%` dev-select EER).
- **Frozen paired evaluations**:
  - Official ASVspoof 2019 LA Eval (`71,237` trials, `67` groups, Kaggle `scriptVersionId=384850641`): staged at `output/benchmarks/official-asvspoof2019/`.
  - In-the-Wild Audit (`1,200` trials, `54` groups): staged at `output/benchmarks/in-the-wild/`.
- **Offline Streamlit V1 Demo**: `launch-demo.cmd`, `app.py`, verified with `10/10` pytest tests and native browser upload.

### Completed (V2 preparation)
- **M2 model, trainer & notebook** (`v2/m2/`, owned by peer agent): `GatedReadoutAASIST` (`ZeroInitializedLinear(320, 1)` convex gate initialized equal 0.5/0.5 vs M1), `v2/m2/train.py`, `v2/m2/build_notebook.py`, `v2/m2/m2-gate-s7-e6.ipynb`.
- **Frontend/backend** (`v2/web/`, v2 backend, owned by peer agents): implemented and tested on Windows. See `frontend.md`, `backend.md` and `m2.md`.
- **Empirical failure analysis script**: `v2/research/failure_analysis.py` (pure stdlib).
- **V2 academic report**: `v2/research/final-academic-report-v2.md`.
- **ASVspoof 5 protocol archive**: `HANDOFF_V2/asv5-protocols.tar.gz` (verified MD5 `865d0e894ea9f686f0f37e5ae3ae3616`, excluded from redistribution).
- **Complete handoff suite**: all 12 requested files under `HANDOFF_V2/` + `CONTINUATION_PROMPT.txt` + `CHANGE_INVENTORY.md` + `v2.verify_release`.

### Pending scientific verification
- Research summaries are available in `v2/research/failure_analysis_summary.json` and `.md`.
- Recover and verify the existing private M2 Kaggle run 385020012.
- Calibrate and freeze M2 on `dev-cal`, then evaluate on **ASVspoof 5 eval** (reserved independent test, Zenodo `14498691`, ODC Attribution v1.0) via cloud mount or verified partial transfer.
- Optionally run multi-seed replication (`seeds 7, 19, 42`), augmentation (RawBoost), and multi-segment inference as **separate** ablations.
- The local app and extracted archive passed smoke tests. Update the evidence and rerun the release checks after adding verified model artifacts.

---

## 2. Exact Key Commands (For Supervisor)

```powershell
# 1. Empirical failure analysis (pure stdlib, no venv required)
python v2/research/failure_analysis.py

# 2. Verify V1 checkpoint integrity (uses vendored runtime)
$env:PYTHONPATH=".;runtime\packages"
python tools/verify_artifact.py checkpoints\B0\weights.pt <DEV_AUDIO_FLAC> --iterations 30

# 3. Regenerate M2 self-contained Kaggle notebook after any v2/m2 edits
python v2/m2/build_notebook.py

# 4. Run M2 training locally or on Kaggle (GPU required)
python -u -m v2.m2.train --data <ASVSPOOF2019_ROOT> --out runs/m2-gate-s7-e6 --train-limit 8192 --select-limit 2048 --epochs 6 --batch 12 --accumulation 2 --workers 4 --seed 7

# 5. Build reproducible V2 project ZIP and Antigravity handoff ZIP (excludes audio/secrets/protocols archive)
python -m v2.verify_release
```

---

## 3. Kaggle Run & Dataset References

- **B0 Kaggle Run**: `https://www.kaggle.com/code/arihantnarayanankar/audio-deepfake-detection-aasist-scratch?scriptVersionId=384730896`
- **M1 Kaggle Run**: `https://www.kaggle.com/code/arihantnarayanankar/audio-deepfake-detection-m1-scratch?scriptVersionId=384752375`
- **V1 Frozen Eval Run**: `https://www.kaggle.com/code/arihantnarayanankar/audio-deepfake-detection-frozen-evaluation?scriptVersionId=384850641`
- **M2 notebook**: `v2/m2/m2-gate-s7-e6.ipynb`. [Private run 385020012](https://www.kaggle.com/code/arihantnarayanankar/audio-deepfake-detection-m2-gate-scratch?scriptVersionId=385020012)
- **ASVspoof 2019 LA**: DOI `10.7488/ds/2555` (ODC-By); Kaggle mirror `awsaf49/asvpoof-2019-dataset`.
- **In-the-Wild Audit**: `data/in-the-wild-audit/test.csv` (`1,200` trials, `54` groups, historical diagnostic only).
- **ASVspoof 5 (Reserved Eval)**: Zenodo `14498691` (ODC Attribution v1.0, `142.3 GB`). Protocols MD5 verified; audio not local.
- **WaveFake (Candidate)**: Zenodo `5642694` (CC BY-SA 4.0, `28.9 GB` generated archive). Not local.

---

## 4. Security & Redistribution Rules

- Never commit or include credentials, Kaggle tokens, `.env`, or session logs.
- Exclude all corpus audio (`data/`, `*.flac`, `*.wav`, `*.mp3`, `*.part`) and `HANDOFF_V2/asv5-protocols.tar.gz` from redistributed ZIPs.
- Preserve V1 files, checkpoints (`checkpoints/{B0,M1}`), and `output/submission-package.zip` untouched.

The independent acquisition and frozen sampling procedure is in independent.md. Use CONTINUATION_PROMPT.txt as the ready-to-paste continuation.
