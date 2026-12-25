
# READ FIRST — Audio Deepfake Detection | Self-contained AI team handoff
**Snapshot: Dec 19, 2026.** Monday Dec 21 course-project demo. No earlier chat is needed. Upload this file and the project ZIP to your own ChatGPT if supported. If upload is too large, provide this file first; extract the ZIP locally and attach only the cited code/config/report files needed for the next step. Send the ZIP as a document on WhatsApp. Do not send credentials or raw datasets. This package is for the academic team, not a public model release.

## What already works / what is pending
- The project detects AI-generated speech versus genuine speech from uploaded English audio. The V2 laptop app runs locally and accepts WAV/FLAC/MP3 with B0/M1. It analyzes a fixed window, can show Uncertain for inactive clips, and does not claim a calibrated probability for arbitrary audio.
- B0 and M1 completed scratch training, frozen historical evaluation and a fresh cross-corpus audit in the original project. M2 training also completed; six epoch weights, resume states, exact code, manifests, scores and logs are included and verified. **M2 is not deployed in the current app and has no measured independent test result in this package.** New robust variants in the Monday plan are proposals, not completed work.
- Keep B0 as the existing demo default to avoid breaking the app, because its ranking EER was better on the historical In-the-Wild audit. Its operating threshold transferred poorly; do not call it a reliable general-purpose detector.
- Keep original files and checkpoints immutable. The newer files M2_CURRENT_STATUS.json / M2_VERIFICATION.json and this handoff supersede pre-training “queued/untrained” statements in original reports and nested original ZIP snapshots.

## Exact architecture and processing
All models start from scratch, with the audited upstream AASIST at commit a04c9863f63d44471dde8a6abcb3b082b07cd1d1. Core: detector/upstream/AASIST.py and detector/upstream/AASIST.conf, with upstream LICENSE retained. Input and cropping: detector/data.py. Decode to mono float32, resample to 16 kHz, use 64,600 samples (4.0375 s); evaluation takes the leading crop and repeat-pads shorter audio; training uses seeded random offsets. The model returns a 160-dimensional embedding and two logits ordered [spoof, bona_fide]. An AI margin is logit_spoof minus logit_bona_fide, not automatically a calibrated probability.

| Variant | Source and exact change | Trainable parameters |
|---|---|---:|
| B0 | detector/model.py build_model("B0") creates the pinned AASIST Model. After two heterogeneous temporal/spectral graph branches, it takes componentwise max of temporal outputs, spectral outputs and master nodes, then makes one readout. | 297,866 |
| M1 | detector/model.py BranchReadoutFusionAASIST. Instead of max-merging branch nodes first, compute two 160-D readouts; each concatenates temporal absolute max, temporal mean, spectral absolute max, spectral mean and master vector. Then average equally: 0.5 × (r1 + r2). No new params. | 297,866 |
| M2 | v2/m2/model.py GatedReadoutAASIST. Keep the M1 readouts but concatenate them into 320 features. Linear(320,1) followed by sigmoid gives an input-dependent scalar w; fuse w×r1 + (1−w)×r2. Zero weights and bias make w=0.5 at initialization, matching M1 without consuming random initialization draws for the gate. | 298,187 |

Upstream shared pathway: first Sinc-style convolution/filterbank, absolute max-pooling, batch normalization, SELU and residual encoder; separate temporal/spectral GATs and pooling, then heterogeneous ST11/ST12 and ST21/ST22 branches with pooled intermediate activations and residual additions. All variants retain dropout and a 160→2 linear classification head. Upstream config: filter settings [70, [1,32], [32,32], [32,64], [64,64]], GAT widths [64,32], pool ratios [0.5,0.7,0.5,0.5]. The model learns statistical clues across time/frequency, not a universal pitch rule. These clues can be specific to generators, codecs or recording conditions.

## Data and exact reproducibility
1. **Actual training corpus: ASVspoof 2019 Logical Access.** On Kaggle, use Add Input → [awsaf49/asvpoof-2019-dataset](https://www.kaggle.com/datasets/awsaf49/asvpoof-2019-dataset). The slug deliberately spells **asvpoof** (single s). Expected mount /kaggle/input/datasets/awsaf49/asvpoof-2019-dataset or fallback /kaggle/input/asvpoof-2019-dataset. Official [University of Edinburgh LA.zip](https://doi.org/10.7488/ds/2555), ODC Attribution. The raw data is not in this ZIP, and training can use the Kaggle mount without a laptop transfer.
2. **Frozen project splits:** 8,192 train rows (8,184 examples consumed per epoch with drop_last), 2,048 development-selection rows, 5,235 separate development-calibration rows. The manifest CSVs and digests match for B0, M1 and M2. Open train.csv / select.csv / cal.csv under each run listed below. The official historical evaluation manifest contains 71,237 clips at output/benchmarks/official-asvspoof2019/official-la-test.csv.
3. **Historical external audit:** [In-the-Wild author archive](https://huggingface.co/datasets/mueller91/In-The-Wild/blob/main/release_in_the_wild.zip), 1,200 balanced audit clips (600 real/600 spoof, 54 groups). Exact project list: data/in-the-wild-audit/test.csv. This set informed V2 design; it is not a new untouched M2 holdout. Use publisher source/terms and attribution; no audio is bundled.
4. **Proposed untouched test:** [ASVspoof 5 Track 1 release](https://zenodo.org/records/14498691), unused so far. HANDOFF_V2/independent.md describes the fixed 1,200-clip selection plan and source terms. v2/independent/acquire_asvspoof5.py plans/acquires using a frozen JSON manifest, which is not directly the scorer's CSV format. Do not open held-out labels before model/threshold lock. If unavailable, predeclare a separate licensed holdout not used to select any model. Full details: DATASET-AND-TRAINING-NOTES.md and DATASETS.md.

## Training configuration and retained artifacts
B0/M1: tools/kaggle_train.py; Kaggle notebooks notebooks/b0-s7-e6.ipynb and notebooks/m1-s7-e6.ipynb. M2: v2/m2/train.py and v2/m2/m2-gate-s7-e6.ipynb, with downloaded source under runs/m2-kaggle-385020012/m2-source. All ran seed 7, 6 epochs, microbatch 12, gradient accumulation 2, loader workers 4, Adam (initial 1e-4, weight decay 1e-4), cosine annealing to 5e-6, FP16 autocast and GradScaler, weighted cross-entropy [0.1,0.9] for [spoof,genuine]. T4×2 was allocated; the trainer code uses one CUDA device, not 2-GPU data parallelism. Best epoch was selected by EER on frozen selection dev, not test.

| Model | Selected checkpoint | Full run & provenance |
|---|---|---|
| B0 | checkpoints/B0/weights.pt, epoch 5 | runs/b0-kaggle-384730896/b0-s7-e6/ |
| M1 | checkpoints/M1/weights.pt, epoch 6 | runs/m1-kaggle-384752375/m1-s7-e6/ |
| M2 | runs/m2-kaggle-385020012/m2-gate-s7-e6/epoch-006/weights.pt | runs/m2-kaggle-385020012/; Kaggle committed run ID 385020012 |

Each run has individual epoch weights and optimizer resume state; don't load other people's unknown checkpoint files. For this package, checkpoint hashes, strict M2 state loading, equality of weight/resume model tensors, selected epoch pointer, split/file hashes, score IDs/labels, exact training/model-source digests and increasing scheduler steps were checked. SHA256SUMS.txt validates the package files. M2 finished epoch 6 around 26:30 and rendered notebook output around 26:41; stale Kaggle running badge is not evidence of additional training.

## Results — keep protocols distinct
| Evaluation | B0 | M1 | M2 |
|---|---|---|---|
| Matched ASVspoof 2019 LA dev selection EER (lower is better) | 6.40% | **2.51%** | 3.49% |
| Official ASVspoof 2019 LA eval 71,237, bona-logit EER / min t-DCF | 9.80% / 0.2529 | **6.70% / 0.1858** | Pending |
| Same historical official clips; separate AI-margin EER | 9.44% | **6.74%** | Pending |
| Same historical official clips, reported fixed thresholds: accuracy / macro F1 | 89.54% / 79.23% | **89.90% / 80.21%** | Pending |
| In-the-Wild 1,200 historical audit, EER | **37.17%** | 43.50% | Pending |
| In-the-Wild at reported fixed thresholds: accuracy / macro F1 | 51.33% / 36.89% | 54.67% / 45.86% | Pending |

M2 earned **89.01% raw-logit-argmax accuracy, 76.97% macro F1 and 93.74% balanced accuracy** on its 2,048 development-selection clips. Of 172 genuine clips, 1 flagged fake; of 1,876 fake clips, 224 called genuine. M2 fake-class F1 was 93.62% and genuine-class F1 60.32%; report which F1 you mean. The same split selected epoch 6, so these numbers are not independent performance. On In-the-Wild, B0 flagged **579/600 genuine** and M1 **514/600 genuine** at the report thresholds; lower EER did not make either operating point safe. Benchmark JSON paths are output/benchmarks/official-asvspoof2019/report/ and output/benchmarks/in-the-wild/compare/. Macro F1 for B0/M1 above is computed from the recorded confusion counts. EER, accuracy and F1 answer different questions; do not compare M2 dev F1 directly with B0/M1 historical test F1 as if all were one test.

## Run or verify
Run from the extracted project root. The ZIP has source, models and requirements, not a bundled Python runtime or raw audio. Use Python 3.13 x64, install matching CPU PyTorch/dependencies for the app, then the app runs offline. If Windows py is unavailable use the full path of an installed Python 3.13 x64 interpreter. V2 reference: v2/README.md.

~~~powershell
py -3.13 -m venv v2\.venv
.\v2\.venv\Scripts\python.exe -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.11.0
.\v2\.venv\Scripts\python.exe -m pip install -r v2\requirements.txt
.\v2\launch-demo.cmd
~~~

Localhost UI: http://127.0.0.1:8765. Rehearse one approved genuine and one synthetic file, silence/invalid input, and the reports while offline. To run project tests after dependencies, use that Python interpreter with -m pytest tests -q or -m v2.smoke_test. This consolidated archive itself passed byte/hash/CRC verification; the app and GPU runs are earlier project evidence, not a new end-to-end app execution during this packaging step.

For selected training reruns prefer the pinned notebooks with the exact dataset mount. Equivalent baseline clean CLI from repo root with the correct environment is below. Change M1/B0 or output path as needed. Do not overwrite existing runs; if experimenting, make separate versioned configs and ensure the archived code runs before implementing the new treatment.

~~~bash
python -m tools.kaggle_train --variant B0 --data "$LA" --out runs/new-b0 --train-limit 8192 --select-limit 2048 --epochs 6 --batch 12 --accumulation 2 --workers 4 --seed 7
python -m v2.m2.train --data "$LA" --out runs/new-m2 --train-limit 8192 --select-limit 2048 --epochs 6 --batch 12 --accumulation 2 --workers 4 --seed 7
python -m v2.m2.verify_run runs/m2-kaggle-385020012/m2-gate-s7-e6 --out m2-recheck.json
~~~

For scoring, set LA to extracted LA root, TEST_ROOT to the untouched dataset root, and TEST_CSV to a frozen manifest with path,label,trial_id,speaker,generator,split,group_id and split=test. Complete calibration and save a test-freeze JSON first: it must bind exact manifest SHA-256, list of weight hashes, calibration-freeze SHA, dataset_role ("untouched-final" or "historical"), and provenance. M2 evaluator requires all three weight files and same scoring device type as calibration; fresh output paths required. v2/m2/kaggle_historical.py shows the tested historic setup pattern and uses official keys and ASV files only for historical protocol metrics; do not mistake it for a new result. The held-out extraction script writes JSON, so adapt it to frozen scorer CSV before testing a new dataset; validate rows, clip mapping, labels and id-set once, then freeze hashes.

~~~bash
M2_RUN=runs/m2-kaggle-385020012/m2-gate-s7-e6
python -m v2.m2.evaluate_frozen calibrate --weights checkpoints/B0/weights.pt checkpoints/M1/weights.pt "$M2_RUN/epoch-006/weights.pt" --manifest "$M2_RUN/cal.csv" --data "$LA" --out evaluation/calibration --device cuda
python -m v2.m2.evaluate_frozen test --weights checkpoints/B0/weights.pt checkpoints/M1/weights.pt "$M2_RUN/epoch-006/weights.pt" --manifest "$TEST_CSV" --data "$TEST_ROOT" --out evaluation/final --device cuda --calibration-freeze evaluation/calibration/calibration-freeze.json --test-freeze evaluation/test-freeze.json
~~~

## Copy/paste prompt for your ChatGPT / Astra / Antigravity
> Read READ-FIRST-AI-HANDOFF.md, MONDAY-PLAN.md and DATASET-AND-TRAINING-NOTES.md first. If you can access the extracted project, verify the facts against detector/model.py, detector/upstream/AASIST.py, v2/m2/model.py, training code, M2_CURRENT_STATUS.json, the frozen manifests, and existing benchmark reports. Tell us which files you actually accessed. Do not claim you trained or scored anything if you did not. Keep all archived checkpoints and the current offline B0/M1 demo unchanged.
>
> Tonight verify the data mount, assign an independent teammate to freeze one common untouched labeled test and score existing B0/M1/M2, and lock thresholds without using or leaking test results into development. If ASVspoof 5 is not feasible, predeclare another legitimately available, unseen evaluation corpus before scoring. Produce the lowest-risk runnable config, assign work and state exact inputs and output locations. Check whether a same-weights M1 single-leading-window versus deterministic three-window mean AI-margin experiment improves behavior on validation; this is inference-only, not new training or proven novelty.
>
> Tomorrow split the jobs: one data-only track uses one research-backed augmentation such as RawBoost where justified, across both real/fake training classes, against the same unaugmented model; one architecture-only track varies a single readout/gate change with the same clean training recipe. M1 is the strongest current development checkpoint and a useful architecture starting point, but no claim about its generalization is warranted. Train from scratch, identical seeds/splits/budget for each controlled pair, with short preflight and separate run folders. Save source, logs, configs, resume states, checkpoints and predictions. Compare Sunday evening on exactly the same sealed clips with calibration frozen; show accuracy, macro F1, EER, class-specific precision/recall, genuine false flags, fake misses, confusion counts, and latency. Preserve the app; only switch its default after evidence, compatibility and offline verification support it. Rehearse Monday and be explicit about limits. Do not fabricate or re-label a dev result as final, use test scores to pick the winner before decisions are locked, expose secrets, or spend other people's GPU resources without their approval.

