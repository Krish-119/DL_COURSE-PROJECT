# Acceptance Checklist V2

## Preserved V1 Baseline
- [x] V1 source, reports, `checkpoints/{B0,M1}/`, and `runs/` preserved untouched.
- [x] V1 archive `output/submission-package.zip` SHA-256 recorded (`3012f1cef5417e04562378b4ac4efc700af6938925f991de1932276e791e45c5`).
- [x] B0 remains default model until M2 clears the independent promotion gate.

## Research & Handoff Artifacts (`HANDOFF_V2`, `v2/research`)
- [x] `v2/research/failure_analysis.py` written (pure stdlib).
- [x] `v2/research/final-academic-report-v2.md` written with measured facts separated from hypotheses.
- [x] All 12 requested handoff files created in `HANDOFF_V2/`.
- [x] `HANDOFF_V2/CONTINUATION_PROMPT.txt` created.
- [x] `HANDOFF_V2/CHANGE_INVENTORY.md` created.
- [x] `v2.verify_release` written (excludes secrets, audio, `asv5-protocols.tar.gz`).
- [x] Verified with `python v2/research/failure_analysis.py` and inspects `failure_analysis_summary.{json,md}`.
- [x] Verified with `python -m v2.verify_release` and confirms `testzip()` OK + SHA-256 output.

## M2 Model & Independent Evaluation
- [x] ASVspoof 5 protocol and acquisition pre-registration verified. See independent.md.
- [x] `v2/m2/model.py` implements zero-initialized convex branch gate (`298,187` computed params).
- [x] `v2/m2/train.py` and `v2/m2/m2-gate-s7-e6.ipynb` prepared for matched Kaggle training.
- [x] M2 committed privately as Kaggle 385020012.
- [ ] M2 trained privately on Kaggle (`seed=7`, `6` epochs) with manifest SHA-256 parity verified.
- [ ] M2 checkpoint SHA-256, CPU reload determinism, and latency verified locally.
- [ ] Grouped `dev-cal` calibration and freeze record created before unsealing ASVspoof 5.
- [ ] ASVspoof 5 eval scored once with frozen B0, M1, M2 (paired cluster-bootstrap 95% CI reported).
- [ ] Multi-seed replication (`seeds 19, 42`) executed before claiming robust architectural improvement.

## V2 Application & Packaging (Peer-Owned `v2/web` + Backend)
- [x] `HANDOFF_V2/frontend.md`, `HANDOFF_V2/backend.md`, and `HANDOFF_V2/m2.md` present and preserved.
- [x] Offline audio upload, playback, waveform/spectrogram, and invalid-audio handling verified.
- [x] Side-by-side B0/M1/M2 comparison clearly labels pending M2.
- [x] All benchmark charts/metrics loaded from saved artifacts (no fabricated values).
- [x] Final V2 project ZIP and Antigravity handoff ZIP verified clean (no credentials or corpus audio).
