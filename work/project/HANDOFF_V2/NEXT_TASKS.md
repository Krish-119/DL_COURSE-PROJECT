# Next Tasks (Prioritized)

1. **Run V1 failure analysis & verify output** (no GPU needed)
   - Execute: `python v2/research/failure_analysis.py`
   - Confirm `v2/research/failure_analysis_summary.json` and `.md` match `output/benchmarks/`.
2. **Recover M2 gated-readout candidate artifacts (`seed=7`, `6` epochs)**
   - Inspect existing private Kaggle version 385020012. Use m2.md for exact training and resume commands before considering another run.
   - Record Kaggle `scriptVersionId`, verify `train/select/cal` manifest SHA-256 parity with B0/M1 (`cc69a34c...`, `8622c3ce...`, `359440c2...`), and export all 6 epochs locally under `runs/m2-gate-s7-e6/`.
3. **Verify M2 checkpoint integrity & CPU reload**
   - Compute `weights.pt` SHA-256, verify exact parameter count (`298,187`), and measure CPU latency (p50/p95 over 30 forwards on `LA_D_1047731.flac`).
4. **Fit grouped development calibration & freeze M2**
   - Score `cal.csv` (`5,235` trials, `8` speaker groups) with B0, M1, and M2.
   - Freeze weights SHA-256, calibration SHA-256, operating thresholds, speaker groups, and trial IDs before unsealing ASVspoof 5 eval.
5. **Independent evaluation on ASVspoof 5 eval (Reserved)**
   - Use independent.md for the preregistered sampling and acquisition commands.
   - Audit speaker/audio overlap against ASVspoof 2019 LA and check free disk (~`92.0 GB` local vs `142.3 GB` full record → use cloud mount or verified partial transfer).
   - Score frozen B0, M1, and M2 **once** on the reserved eval split. Report EER, paired speaker-cluster bootstrap 95% CI vs B0, frozen-threshold FPR/FNR, minDCF/actDCF, Cllr, Brier, ECE, ROC-AUC, PR-AUC, F1, MCC.
6. **Optional WaveFake supplementary evaluation**
   - Download WaveFake (Zenodo `5642694`, CC BY-SA 4.0) only after confirming matching genuine speech controls and speaker disjointness.
7. **Separate follow-up ablations (do NOT mix into step 2)**
   - Multi-seed replication (`seeds 19, 42`) for winning architecture(s) vs B0.
   - Audio augmentation (e.g., RawBoost / codec simulation).
   - Multi-segment / sliding-window inference for clips > 4.04 s.
8. **Recheck the demo after verified M2 artifacts are integrated**
   - Confirm `HANDOFF_V2/frontend.md`, `HANDOFF_V2/backend.md`, and `HANDOFF_V2/m2.md` are checked in.
   - Verify offline audio upload (WAV/FLAC/supported MP3), playback, B0/M1/M2 comparison view, dataset selector, and Windows launcher.
9. **Build final V2 project ZIP and Antigravity handoff ZIP**
   - Execute: `python -m v2.verify_release`
   - Verify `testzip()` OK and SHA-256 digests; confirm zero secrets, audio files, or `asv5-protocols.tar.gz`.
