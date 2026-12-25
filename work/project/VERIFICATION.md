# Verification checklist

## 1. B0 Baseline & Preservation Gate (Completed on Kaggle; Export Pending)
1. Kaggle private version #1 (`scriptVersionId=384730896`) completed all 6 epochs and selected **epoch 5 at 6.39535% dev-select EER** (epoch 1 was 22.6013%).
2. Sol exports and preserves `b0-s7-e6/epoch-001`..`epoch-006` (`weights.pt`, `metadata.json`, `resume.pt`, `select-scores.csv`) and `best.json` locally under a scoped checkpoint directory (e.g. `checkpoints/b0-s7-e6/`).
3. Verify `B0` checkpoint integrity and CPU reload repeatability on a development clip:
   ```powershell
   $env:PYTHONPATH=".;runtime\packages"
   python tools/verify_artifact.py checkpoints\b0-s7-e6\epoch-005\weights.pt <DEV_AUDIO_FLAC_OR_WAV> --iterations 30
   ```
4. Verify `build_model("B0")` parameter count is `297,866` trainable scalars (already verified by `tests/test_model_and_data.py`).

## 2. M1 Unlock & Paired Comparison Gate
1. Implement M1 branch readout averaging (`0.5 * (readout(branch1) + readout(branch2))`) in `detector/model.py` only after Section 1 passes.
2. Run matched M1 training on Kaggle (seed 7, 6 epochs, train/select limits 8192/2048, microbatch 12, accumulation 2, 4 workers, AMP, identical manifest SHA-256).
3. Fit grouped calibration on the `cal` split for both frozen `B0` and `M1` using `tools/benchmark.py calibrate`.
4. Record both `weights_sha256`, `calibration_sha256`, and `manifest_sha256` (`57322c133f92610edc3f2256157fd44c1dbe770d3585dd726d0f127cb8352ec5` for `data/in-the-wild-audit/test.csv`) in the freeze JSON before unsealing `test`.
5. Score sealed test once with `tools/score_checkpoints.py` and generate paired report + plots with `tools/benchmark.py compare` and `tools/benchmark.py training-plot`.

## 3. Offline Demo & Checkpoint Verification (Completed)
1. Launch with `launch-demo.cmd` (passes `--global.developmentMode false --server.address 127.0.0.1 --server.port 8501 --browser.serverAddress 127.0.0.1 --browser.serverPort 8501 --server.maxUploadSize 20 --browser.gatherUsageStats false --server.fileWatcherType none` with `PYTHONPATH=.;runtime\packages`).
2. Intended URL: `http://127.0.0.1:8501`.
3. **Automated checks**: `streamlit.testing.v1.AppTest` (`tabs=2, metrics=8`, zero exceptions across both `in-the-wild` and `official-asvspoof2019` suites) and `python -m pytest tests/ -v` (`10 passed`).
4. **Checkpoint & resume verification (`output/checkpoint-verification.json`)**:
   - All 12 epoch weights (`6` B0 + `6` M1) passed SHA-256 checks; selected resume model tensors match exported weights (`resume_state_restored=true`, `resumed_training_executed=false`).
   - 30 deterministic CPU forwards on real development FLAC `LA_D_1047731.flac`: `B0` median/p95 `197.47455`/`232.87313 ms`, `M1` median/p95 `197.40520`/`235.18606 ms`; both `297,866` parameters and `1,267,445` weight bytes (`consistent_cpu_reload=true`).
5. **Native browser upload check (completed by Sol)**:
   - Uploaded `LA_D_1047731.flac` at `http://127.0.0.1:8501` with both calibrated models loaded:
     - `B0`: **Likely human speech**, `P(AI) = 0.040`, `386.6 ms`.
     - `M1`: **Likely human speech**, `P(AI) = 0.015`, `252.8 ms`.
   - Browser Benchmark tab displayed matched In-the-Wild comparison (`+6.33 pp`), evaluation graphs, and training curves.
