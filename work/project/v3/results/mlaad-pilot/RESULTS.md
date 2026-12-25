# MLAAD-tiny English pilot

Scored the same 128 held-out English clips for all four frozen models, including 64 genuine files from M-AILABS and 64 synthetic files spanning 64 generator categories. Identical prompt basenames were grouped. Each precision, recall and F1 measure below uses the fixed raw-margin threshold of zero. Equal error rate (EER) sweeps the raw margins and lower is better. Macro recall is balanced accuracy.

| Model | EER | Macro precision | Macro recall | Macro F1 | Genuine false flags | Missed spoofs | Decode + score p50 / p95 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| B0 | 32.81% | 76.12% | 68.75% | 66.38% | 3/64 | 37/64 | 389.5 / 516.1 |
| M1 | 32.81% | 80.48% | 67.97% | 64.31% | 0/64 | 41/64 | 380.5 / 517.2 |
| M1-3W | 28.13% | 79.36% | 64.84% | 59.89% | 0/64 | 45/64 | 1046.7 / 1401.4 |
| M2 | 34.38% | 75.39% | 72.66% | 71.90% | 7/64 | 28/64 | 386.6 / 533.8 |

The pilot did not establish an EER improvement. M1-3W minus M1 was -4.69 percentage points (95% prompt-cluster interval -9.38 to +1.56). M1-3W scored multiple windows on 105 of 128 trials.

M2 had the highest macro F1 at the fixed threshold (71.90%). The M1-3W ranking result came with lower macro F1 and longer latency than first-window M1. The upload demo keeps B0 as its main result and offers the M1-3W preview in Audio Analysis.

At the two separately calibrated historical operating points, B0 flagged 35/64 genuine clips and missed 15/64 spoofs and M1 flagged 9/64 genuine clips and missed 27/64 spoofs. These operating points were fixed on ASVspoof 2019 development data.

This balanced convenience pilot provides cross-corpus evidence for the frozen checkpoints. One example per generator, unknown speaker overlap, and prompt-level clustering limit claims about deployment or unseen datasets. The chart and score files travel with the project. Per-trial scores include audio hashes, margins, crop offsets and timing. The clean and codec arms passed a synthetic CPU forward/backward smoke check. The completed matched codec experiment is documented in `v3/results/codec-asv5/RESULTS.md`.

The exact set is in `mlaad-pilot.csv`. Acquisition pins revision `9143e5ea709575ebab6bec52840a1043aada7bb1`. The audio is available from the dataset authors under its original licenses and is separate from this report. [MLAAD-tiny data card](https://huggingface.co/datasets/mueller91/MLAAD-tiny)
