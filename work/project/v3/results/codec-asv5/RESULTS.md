# Clean M1 versus G.711 codec M1

Both M1 variants trained from scratch for six epochs on identical ASVspoof 2019 LA splits, with the same seed and model settings. The codec treatment applied an 8 kHz G.711 μ-law round trip to training audio under a common assignment rule for both classes. Checkpoints were selected by development EER. Each model's operating threshold was fixed on separate calibration IDs using a 5% genuine false-flag target.

The fresh ASVspoof 5 Track 1 subset contains 128 English clips across 64 speaker groups, with one genuine and one spoof clip per speaker. Macro recall equals balanced accuracy. EER sweeps the raw margins. Precision and F1 use the deliberately balanced sample. [ASVspoof 5 data card](https://huggingface.co/datasets/SpeechAntiSpoofingBenchmarks/ASVspoof5)

| Model | Selected epoch | EER | Macro precision | Macro recall | Macro F1 | Genuine false flags | Missed spoofs |
|---|---:|---:|---:|---:|---:|---:|---:|
| M1-Clean | 6 | 31.25% | 67.49% | 53.12% | 41.01% | 59/64 | 1/64 |
| M1-Codec | 6 | 26.56% | 71.69% | 56.25% | 46.78% | 55/64 | 1/64 |

The pilot was inconclusive on macro F1. Codec minus clean macro F1 was +5.76 percentage points, with a 95% speaker-cluster bootstrap interval of +0.00 to +12.57 percentage points.

| Model | Class | Precision | Recall | F1 |
|---|---|---:|---:|---:|
| M1-Clean | Bona fide | 83.33% | 7.81% | 14.29% |
| M1-Clean | Spoof | 51.64% | 98.44% | 67.74% |
| M1-Codec | Bona fide | 90.00% | 14.06% | 24.32% |
| M1-Codec | Spoof | 53.39% | 98.44% | 69.23% |

Experiments includes the epoch curves, ROC and precision–recall curves, confusion counts, and per-class metrics. The evaluation characterizes this balanced subset of the ASVspoof 5 Track 1 test partition.
