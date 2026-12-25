# Known Issues & Limitations

| ID | Severity | Area | Description | Reproduction / Status |
| --- | --- | --- | --- | --- |
| KI-01 | High | Generalization | Both V1 models degrade sharply on In-the-Wild (`B0 37.17%`, `M1 43.50%` EER) vs ASVspoof 2019 LA (`9.80%` / `6.70%` bona-logit EER). | Confirmed in `output/benchmarks/in-the-wild/compare/comparison.json`. Cause not yet isolated (dataset diversity vs fusion vs windowing). |
| KI-02 | High | Calibration Transfer | Frozen ASVspoof 2019 `dev-cal` thresholds produce `96.50%` (B0) and `85.67%` (M1) human FPR on In-the-Wild (`ECE 0.4607` / `0.3599`). | Oracle EER threshold shifts by `+3.264` (B0) and `+2.582` (M1) AI margin. Do not trust raw V1 probabilities on wild audio without target-domain recalibration. |
| KI-03 | Medium | Statistical Power | V1 compares only a single training seed (`seed=7`). | Multi-seed replication (`seeds 7, 19, 42`) pending. |
| KI-04 | Medium | M2 Untrained | `v2/m2/model.py` (`GatedReadoutAASIST`) has no trained weights, calibration, or evaluation results. | `v2/m2/m2-gate-s7-e6.ipynb` ready to run privately on Kaggle. |
| KI-05 | Medium | Storage / Data Access | Local free disk (`92.0 GB`) cannot hold the full ASVspoof 5 release (`142.3 GB`, Zenodo `14498691`). Local `data/LA.zip.part` is incomplete. | Use Kaggle/cloud mount or verified partial transfer for ASVspoof 5 eval. |
| KI-06 | Medium | Historical Contamination | ASVspoof 2019 LA Eval and In-the-Wild 1,200-trial audit both informed V2 design. | Label both historical; reserve ASVspoof 5 eval for untouched independent verification. |
| KI-07 | Low | Windowing | Fixed `64,600`-sample (`4.0375 s`) leading crop at inference may miss late or partial synthesis in longer clips. | Multi-segment inference planned as a separate V2 ablation. |
| KI-08 | Low | Generator Coverage | ASVspoof 2019 LA attacks A17 (`56.45%` B0 / `40.37%` M1 FNR) and A18 (`32.13%` / `41.51%`) dominate in-domain misses; In-the-Wild lacks per-generator IDs. | Track per-generator slices in `failure_analysis.py` and ASVspoof 5 protocols. |
| KI-09 | Low | WaveFake Controls | WaveFake (Zenodo `5642694`) contains generated audio (`28.9 GB`) and requires matched genuine controls and speaker-disjoint splitting before scoring. | Candidate only; not downloaded. |
| KI-10 | Low | Agent Tool Limits | Antigravity/Helium sessions in this workflow do not run browser automation, Kaggle jobs, or model training. | Supervisor executes scripts/notebooks and records outputs. |
