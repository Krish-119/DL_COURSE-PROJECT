# Audio deepfake detector handoff

## Current state

Both training runs, frozen evaluations and the offline demo are complete. The runnable bundles are under `checkpoints/B0` and `checkpoints/M1`. The original six epochs for each model remain under `runs/`. Launch the demo with `launch-demo.cmd` and see `VERIFICATION.md` for the native browser upload and benchmark checks. The release archive is `output/submission-package.zip`.

## Shared contracts

Work only in this project checkout. Follow research/S10-feasibility-review.md and research/architecture-specification.md. Keep the sealed test data out of all training, pilot, and checkpoint selection commands. B0 must be trained, preserved and verified before unlocking any M1 implementation. All runs start from scratch unless explicitly resuming that same run and variant.

- Package name: `detector`. Standard CSV schema: `path,label,split,trial_id,speaker,generator,group_id`. Paths relative to a separately supplied dataset root are portable. Labels are integer spoof=0, bona fide=1. Splits are train, select, cal, test. Optional extra provenance fields are allowed.
- Model entry: `detector.model.build_model(variant)`. Variants B0, M1, BL and optional ML. Forward returns `(embedding, logits)`, logits in [spoof, bona_fide] order. Report AI margin logits[:,0]-logits[:,1]. Include scratch weight export as plain state dict.
- Audio entry: `detector.data.decode_audio(source)` returns float32 mono waveform resampled to 16 kHz. Accept paths and file-like objects. `detector.data.prepare_audio(waveform)` deterministically uses the first 64,600 samples or repeats short audio to cut. Train-only random crops follow the approved research. Arrays are 1-D NumPy.
- Inference artifact: `weights.pt` as weights-only PyTorch state dict, and sibling `metadata.json` containing at least `variant`, `sha256`, `seed`, `epoch`, and `run_id`. Use scoped, unique run/checkpoint paths. No artifact or metrics may imply a run took place unless it did.
- Honest status: document blockers and missing artifacts. No external publishing or service auth from agent jobs. Use checked-in documentation and available local tools.

## Assignments

- Supervisor: data discovery/licensing, upstream model source, compute deployment and pilot, final checks, package and reports.
- Hydrogen training job: model wrapper and training/data/manifest CLI, resume, compact Kaggle notebook. Stop short of adding M1 fusion until supervisor confirms B0. Own `detector/model.py`, `detector/data.py`, `detector/train.py`, `detector/manifest.py`, `detector/__init__.py`, `notebooks/`.
- Hydrogen evaluation/UI job: implement scoring/metrics/plots and offline Streamlit application. Own `detector/evaluate.py`, `detector/inference.py`, `app.py`, `launch-demo.cmd`, `tests/` for your work. User upload and benchmark results are separate. Be explicit about unavailable calibration and trained weights.

## Overnight continuation | 19 December 2026, 02:03 IST

**03:07 IST update.** B0 finished successfully and all six checkpoints have been exported to `runs/b0-kaggle-384730896/b0-s7-e6`. Archive CRC, weights digests and resume file presence passed for all six epochs. Epoch 5 with development-selection EER 6.39535% is selected. Implement M1 now and deliver its notebook first. Keep all test data sealed through selection and grouped calibration.

The user requests Hydrogen for all remaining implementation, monitoring, training, evaluation, documentation and demo work. Sol handles access blockers and final verification. Use persistent concise notes in `PROJECT_STATUS.md` and `HANDOFF.md`, plus saved notebook logs. Avoid repeated research scans and status polling.

Current ownership takes precedence over earlier messages. The app/evaluation Hydrogen session owns B0/BL model and audio loader interfaces, the UI, tests and final documents. The Kaggle Hydrogen coordinator owns the M1-only change to the model builder after B0 verification, the cloud runner, notebooks, scoring runs and published artifact paths. Share checkpoints and metric paths in the status file.

- **Do not interrupt or edit the running B0 version.** Private [B0 Kaggle version #1](https://www.kaggle.com/code/arihantnarayanankar/audio-deepfake-detection-aasist-scratch?scriptVersionId=384730896) committed around 01:52 IST. Expected runtime from epoch 1 is about 28 minutes plus setup. Epoch 1 saved and passed CPU reload, observed 22.6013% dev-select EER, 34.36 train clips/s and 4930 MiB reserved. The commit output must finish and be durably preserved before implementing M1. This development metric is not a benchmark.
- Training is fully embedded in `notebooks/b0-s7-e6.ipynb`, using the immutable MIT upstream snapshot and `tools/kaggle_train.py`. Use that **same runner and exact schedule** for M1 (seed 7, six epochs, training/selection limits 8192/2048, microbatch 12, accumulation 2, four workers, AMP, same LR/seed/splits), swapping only the graph readout. Keep the same train/select/cal manifest SHA-256 values. Preserve all named epochs and choose best by dev-select EER. Neither pretrained weights nor B0 parameter transfer are allowed.
- B0 artifacts are `b0-s7-e6/epoch-NNN/{weights.pt,metadata.json,resume.pt,select-scores.csv}`, with `best.json` pointing to the selected epoch. Export the best and other named checkpoints when available without overwriting. Verify digest and CPU reload on development audio. Verify actual resume on a separate clone if possible.
- At B0 completion, M1 forward readout (`BranchReadoutFusionAASIST`) is implemented in `detector/model.py` and integrated with `tools/kaggle_train.py` and `tools/package_kaggle.py`. Generated private notebooks: `notebooks/m1-s7-e6.ipynb` (training, running on Kaggle), `notebooks/eval-b0-m1-kaggle.ipynb` (prioritized single-job combined calibration on `cal` + freeze + 1 dev fixture + 71,237-trial official LA eval across both GPUs), plus standalone `notebooks/calibrate-b0-m1.ipynb` and `notebooks/eval-official-asvspoof2019.ipynb`. Sol uploads and runs these privately on Kaggle with `awsaf49/asvpoof-2019-dataset` on GPU T4 x2. Avoid public sharing. Account showed 30 hours before runs. Two T4s each measured 15,360 MiB physical. Existing earlier CNN audit weights are not AASIST and are optional audit context only.
- For sealed scoring, the independent local manifest is `data/in-the-wild-audit/test.csv` and its root is `data/in-the-wild-audit`. It has 1,200 CRC-verified trials (600 per class) across 54 speaker groups, SHA-256 `57322c133f92610edc3f2256157fd44c1dbe770d3585dd726d0f127cb8352ec5`. Balanced, round-robin by speaker, selected by fixed hashes before scoring. Keep test files out of all learning, calibration and checkpoint selection. The full official ASVspoof LA archive is mounted in Kaggle; the original local full ZIP download stalled. Use the full official eval on Kaggle if available, then score the independent subset on laptop. Only unseal when both best checkpoint paths, grouped development calibration, threshold and manifest digests are recorded. `tools/score_checkpoints.py` and `tools/benchmark.py` are available with the contracts above.
- Hydrogen has written the Streamlit UI, scoring/metrics, and 8 tests that passed locally. Remaining UI work includes rendering matched comparison and training plots; validate calibration against the associated weights hash, preserve fallback uncertainty band, and remove ad hoc calibrator access on arbitrary score files. The loader needs `detector/model.py` and optionally `detector/data.py`. Runtime packages are installed under `runtime/packages`; set `PYTHONPATH=.;runtime/packages` in PowerShell or use `launch-demo.cmd`.
- If Antigravity cannot navigate the existing signed-in browser or use the free Kaggle session, say so in the handoff and prepare the exact local notebook and next UI action. Do not fetch credentials, tokens, unrelated files, or ask to grant perpetual shell permissions. No fabricated results. Record genuine blockers and leave running jobs untouched.

## Hydrogen log & blocker | 19 December 2026, 02:18 IST

- **Implemented:** `detector/__init__.py`, `detector/model.py` (`B0`/`BL` from pinned upstream configs, 297,866 trainable params for `B0`, `M1`/`ML` locked with `NotImplementedError`), `detector/data.py` (`decode_audio`, `prepare_audio` deterministic + train random crop), calibration `weights_sha256` validation and `raw_uncertainty_halfwidth` fallback band in `detector/evaluate.py` and `detector/inference.py`, matched `comparison.json` + training curve rendering in `app.py` (ad hoc CSV calibrator removed), and `VERIFICATION.md`. All 10 tests in `tests/` passed (`PYTHONPATH=.;runtime/packages`).
- **Blocker:** No browser automation or Kaggle cloud transfer tool is available in this Antigravity session, so Hydrogen cannot monitor or download the running private B0 Kaggle commit (`scriptVersionId=384730896`).
- **Exact next action for Sol:**
  1. Check Kaggle version #1 (`scriptVersionId=384730896`) in the signed-in browser; once complete, download and preserve `b0-s7-e6/` (`epoch-001`..`epoch-006` + `best.json`) locally.
  2. Run `python tools/verify_artifact.py <B0_BEST_WEIGHTS_PT> <DEV_AUDIO> --iterations 30` (see `VERIFICATION.md`) and confirm B0 preservation so Hydrogen can unlock `M1` in `detector/model.py` and launch the matched M1 run (`notebooks/b0-s7-e6.ipynb` schedule).

## Current handoff | 19 December 2026, 10:00 IST

- Both training runs finished. Use local B0 epoch 5 at `runs/b0-kaggle-384730896/b0-s7-e6/epoch-005` and M1 epoch 6 at `runs/m1-kaggle-384752375/m1-s7-e6/epoch-006`. All epoch folders stay in place. The train, select and calibration manifest SHA-256 values match across runs.
- The private evaluation [Kaggle version 384850641](https://www.kaggle.com/code/arihantnarayanankar/audio-deepfake-detection-frozen-evaluation?scriptVersionId=384850641) completed both grouped development calibration gates and wrote the freeze record before it started official test scoring. The two calibrators were recovered from that run's exact log payloads at `runs/eval-kaggle-384850641-provenance/freeze`. Use their hashes and the previously locked In-the-Wild audit manifest SHA to freeze local scoring. Compare both hashes to the full official export when it arrives.
- Hydrogen owns independent scoring, the offline demo, the report and packaging. Sol exports the official results after the run completes and independently checks the finished package. The original 08:00 IST target has passed. Browser run and export evidence is recorded in `delegation/sol-kaggle.log`.

## Final Completion Log | 19 December 2026, 10:37 IST

- **Both evaluations complete & verified**:
  - **Independent In-the-Wild** (`1,200` trials, `54` speaker groups): `B0` EER `37.17%` vs `M1` EER `43.50%` (delta `+6.33 pp`, 95% CI `[+2.46, +11.01]`).
  - **Official ASVspoof 2019 LA** (`71,237` trials, `67` speaker groups, `v384850641`): `bona-logit` EER `B0` `9.80265%` / `min t-DCF 0.252890` vs `M1` `6.70295%` / `min t-DCF 0.185776`; AI-margin EER `B0` `9.43830%` vs `M1` `6.74135%`.
  - **Decision**: Retain **B0** as default (single seed `7`; M1 wins in-domain but loses out-of-domain on In-the-Wild).
- Final deliverables are `README.md`, `output/final-academic-report.md`, `VERIFICATION.md`, `PROJECT_STATUS.md`, `output/benchmarks/`, `checkpoints/B0/`, `checkpoints/M1/`, and `output/submission-package.zip`. Native browser verification used the exported ASVspoof development FLAC and confirmed both model predictions and both benchmark views.
