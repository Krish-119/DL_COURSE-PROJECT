# Project Status V2

**Updated:** 19 December 2026  
**Project Root:** `C:\Users\ariha\Documents\ChatGPT\dl`  
**V1 Recovery Point:** `output/submission-package.zip` (`sha256: 3012f1cef5417e04562378b4ac4efc700af6938925f991de1932276e791e45c5`)

| Phase / Workstream | Status | Owner | Evidence / Notes |
| --- | --- | --- | --- |
| V1 Baseline B0 (`seed=7`, `6` ep) | Complete & verified | V1 (preserved) | `runs/b0-kaggle-384730896/b0-s7-e6`, `checkpoints/B0/` (`epoch-005`, `6.40%` dev-select EER). |
| V1 M1 Readout Avg (`seed=7`, `6` ep) | Complete & verified | V1 (preserved) | `runs/m1-kaggle-384752375/m1-s7-e6`, `checkpoints/M1/` (`epoch-006`, `2.51%` dev-select EER). |
| V1 Historical Evaluations | Complete & verified | V1 (preserved) | ASVspoof 2019 LA Eval (`71,237`, `9.80%` B0 / `6.70%` M1 bona-logit EER) & ITW (`1,200`, `37.17%` B0 / `43.50%` M1 EER). |
| V2 Failure Analysis Script | Executed | Helium (`v2/research`) | `v2/research/failure_analysis.py` (pure stdlib; generated JSON and Markdown summaries). |
| V2 Academic Report | Complete (V1 evidence + M2 design) | Helium (`v2/research`) | `v2/research/final-academic-report-v2.md`. |
| V2 M2 Gated Readout | Committed to Kaggle, checkpoint verification pending | Sol (`v2/m2`) | `v2/m2/model.py`, `v2/m2/train.py`, `v2/m2/build_notebook.py`, `v2/m2/m2-gate-s7-e6.ipynb` (`298,187` computed params). |
| V2 Frontend (`v2/web`) | Implemented and Chrome-tested | Sol (`v2/web`) | `v2/web/index.html`, `v2/web/style.css` present; see `frontend.md` for browser checks. |
| V2 Backend | Implemented and launcher-tested | Sol (v2 backend) | See `backend.md` for measured local results. |
| ASVspoof 5 Protocol Access | Verified locally | Supervisor | `HANDOFF_V2/asv5-protocols.tar.gz` (MD5 `865d0e894ea9f686f0f37e5ae3ae3616`). Held-out audio/labels unopened. Excluded from ZIPs. |
| ASVspoof 5 / WaveFake Audio | Not local (cloud/partial needed) | Pending | Local free space ~`92.0 GB`. ASVspoof 5 is `142.3 GB`; WaveFake is `28.9 GB` generated. |
| V2 Handoff Docs & ZIP Builder | Built and verified | Helium (`HANDOFF_V2`, `v2/research`) | All 12 handoff files, continuation prompt, change inventory, and `v2.verify_release`. |

## Gate Status
- **B0 remains default** for all demonstrations and claims.
- **M2 promotion gate:** Blocked until M2 finishes matched training, grouped calibration, frozen evaluation on **ASVspoof 5**, and multi-seed replication.
- **No fabricated results:** Private M2 training was committed. No verified M2 benchmark scores are available.

## Private M2 run

The candidate notebook was committed at 17:48 IST on 19 December 2026 as version 385020012. Recover its existing output and verify checkpoint metadata and hashes before considering a retry. The recipe uses six epochs, seed 7, microbatch 12 and accumulation 2, with matched ASVspoof 2019 LA train and development selection caps of 8,192 and 2,048. [Private M2 Kaggle run](https://www.kaggle.com/code/arihantnarayanankar/audio-deepfake-detection-m2-gate-scratch?scriptVersionId=385020012)
