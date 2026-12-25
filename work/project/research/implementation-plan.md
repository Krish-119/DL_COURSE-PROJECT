# Implementation plan | From baseline to offline demonstration

## Entry and decision records

S10 passed the research plan conditionally on 19 December 2026. Start with data verification and the original baseline. For every gated decision log date, owner, candidate choices, data allowed for the decision, observed evidence and resolved values. Keep the stage reports for methodological context. [S10 review](S10-feasibility-review.md)

## 1. Intake, provenance and environment

- Pin upstream AASIST revision and preserve its MIT notice. Pin Python, PyTorch, decoder and resampler versions for Kaggle and laptop. Record source, version and hash for each official benchmark evaluator.
- Obtain official 2019 LA archive and keys. Reconcile expected downloads, license and official split counts against the actual archive. Use permitted mount paths. Persist a read-only asset manifest with digests, decoder metadata, source speaker, parent, generator, scenario and explicit unknowns.
- Audit speaker and parent isolation and exact/near duplicate candidates across splits and corpora using provenance or fingerprints. Reconcile any speaker count discrepancies with organizers' maps. Retain official protocol results where feasible and report a fixed deduplicated sensitivity subset separately.
- Identify a feasible independent English test and modern supplement. Record fallback choice before score access. Assign development groups about 60:40 to selection and calibration using only known metadata. Write manifests read-only and restrict test scoring during development. [2019 official archive](https://doi.org/10.7488/ds/2555) · [Official 2021 scorer](https://github.com/asvspoof-challenge/2021/tree/main/eval-package)

**Exit evidence:** rights register, environment lock, independent access decision, signed manifests and no unresolved blocking group overlaps.

## 2. Baseline CPU checks and GPU pilot

- Assemble B0 data path and original model. Validate waveform shape, sample rate, labels, parameters, scores and official evaluator. Fix crop boundary and disable upstream online eval. Initialize fresh detector weights and verify pretrained paths are absent.
- Build a diagnostic runner that measures decode and GPU step time, allocated and reserved peak VRAM, AMP skip rate, memory headroom and checkpoint save/restore. Confirm scores and repeatability on fixed CPU inference fixtures.
- Check actual quota, available accelerator, filesystem and persistence. Set batch and precision jointly and lock shared optimizer budget with the S7 cost model. Reserve remaining compute for scoring and demo. Choose single-device FP32 if stable AMP becomes impractical.
- Dry-run interruption after an epoch/scheduled boundary. Recover model, optimizer, scheduler, scaler, cursor and RNG state from a verified private artifact. Resume reproducing the next samples and configuration. [Kaggle Notebooks](https://www.kaggle.com/docs/notebooks) · [PyTorch AMP](https://docs.pytorch.org/tutorials/recipes/recipes/amp_recipe.html)

**Exit evidence:** pilot log, resource decision, selected step budget, resume integrity and matched comparison configuration.

## 3. Train and preserve baseline

Run B0 seed 7 using the frozen core recipe. Log train loss, selection EER, lr, gradient/skipped steps, timing and configuration. Select checkpoint by minimum dev EER with earliest tie. Preserve unique checkpoint and CPU export, verify reload and baseline gate from S10. Never write to an existing named checkpoint. An append-only manifest can point to the latest and best distinct artifacts. Durable storage must stay private when dataset terms or institutional rules require it.

**Exit evidence:** at least one functioning B0 checkpoint, reload and inference evidence, selected ID, training log and reproducible scratch initialization trail. Only after this gate implement the M1 fusion.

## 4. Matched experimentation and freeze

- Implement the single M1 readout change. Train M1 seed 7 and then paired seeds 17 and 29 as budget allows. Run optional W cells in matched pairs. Report if any rows are missing and why.
- Fit calibration per frozen checkpoint on its separate development groups. Fit and validate reference probabilities separately from ranking scores. Use the same group set for both variants. Export calibration and uncertainty decisions with matching checkpoint hashes.
- Preregister test memberships and masks, test-time preprocessing, paired bootstrap units and engine, scoring versions, error/coverage definitions, report units, and candidate IDs. Freeze the bundle with a commit and manifest digests before unsealing. Use first crops for core tests and regard multi-crop results as a separate inference policy.

**Exit evidence:** population of the experiment matrix, signed freeze metadata and no test access by training or model selection.

## 5. Test, diagnose and package findings

- Run challenge scorers on full defined tracks and custom scorers on documented slices. Publish immutable score rows and computed metrics with dataset and release IDs. Archive official scorer stdout and join evidence.
- Evaluate primary EER deltas, paired group-bootstrap intervals and error guardrails. Analyze clean/stress pairs and provenance and provide descriptive per-generator/condition results. Down-weight no failure by dropping its denominator. Discuss uncertainty when groups are few or labels are suspect.
- For calibration on arbitrary cohorts, report metrics at observed prevalence for operational posterior reporting and additionally at the reference prior using class weights. If a prior-adjusted posterior is used for observed-prevalence curves, label the curve as retrospective analysis. Keep deployment decisions frozen.
- Apply the declared promotion rule. Preserve B0 and document what drove any fallback. Include a negative or inconclusive result in the submitted work.

**Exit evidence:** reproducible score bundle, scientific report, decision and frozen demo references.

## 6. Offline acceptance and academic handoff

- Wire one inference library into a localhost Streamlit uploader and a command-line fallback. Deliver locked requirements, local inference exports, start instructions and reviewed demo fixtures.
- Test valid WAV/FLAC, stereo and mono, too-short files, silence, long and oversized uploads, malformed input, missing checkpoint and mismatched digest. Verify the two model cards, benchmark tab, uncertainty band, actual analyzed interval and no-network execution.
- Record laptop CPU p50/p95 warm and cold timings, model-only latency, resident memory and package bytes. Rehearse with labeled uploads and report one example each of correct classification, uncertainty and disagreement/error where observed.
- Submit editable research sources and PDFs, methodology, key assets/checkpoints where allowed, data retrieval instructions, experiment result tables and reproducibility evidence.

**Exit evidence:** offline demonstration test record plus recoverable source, model and evaluation artifacts.

## Scope recovery

If time tightens, remove optional transforms, LFCC and W runs before dropping replication. If compute allows only one pair, retain full valid scores and label inference exploratory. If the full baseline fails despite reduced feasible microbatch, preserve attempts and train AASIST-L as a documented fallback. If the primary independent test is impossible, use the prespecified clean ASVspoof 5 subset or report the missing domain rather than claiming transfer. If calibrator or CPU latency fails, use the raw-score uncertainty policy or smaller supported model and publish measured tradeoffs.
