# Audio deepfake detector architecture review

All three checkpoints were trained from scratch. The shared input is mono speech at 16 kHz, shaped `[batch, 64600]`. The waveform encoder feeds spectral and temporal attention, then two heterogeneous graph branches. Each model produces a 160-feature embedding and two logits in `[spoof, bona_fide]` order. The score is the spoof logit minus the bona fide logit. [AASIST architecture paper](https://arxiv.org/abs/2110.01200)

| Checkpoint or mode | Fusion and coverage | Trainable parameters |
|---|---|---:|
| B0 | Componentwise maximum over graph branch outputs, then pooled readout. First window. | 297,866 |
| M1 | Equal mean of the two 160-feature branch readouts. First window. | 297,866 |
| M1-3W | Frozen M1. Mean of raw margins from unique start, middle and end crops. | 297,866 |
| M2 | Sigmoid gate over the concatenated 320 features, initialized at equal weights. First window. | 298,187 |

`detector/model.py` and `v2/m2/model.py` contain the fusion changes. Checked code paths share the pinned encoder in `detector/upstream/AASIST.py`. A clip shorter than 4.0375 seconds is repeat-padded. A longer clip can still have gaps between scored windows. The upload view lists actual offsets and displays experimental scores only when at least one selected region has sufficient signal. Dataset scoring records a raw margin for every valid labeled trial.

### Evidence and follow-up

- The historical transfer gap is substantial. On the raw-margin protocol, M1 went from 6.74% EER on ASVspoof 2019 LA eval to 43.50% on the historical In-the-Wild audit. M2 added 321 parameters and had 3.49% selection EER versus M1's 2.51%. Broader research has also observed sharp transfer losses when evaluating on other recording sources and generators. [Does Audio Deepfake Detection Generalize?](https://www.isca-archive.org/interspeech_2022/muller22_interspeech.html)
- The new 128-trial pilot fixes a common list with 64 different matched prompt basenames and one spoof per English generator category. Real files come from M-AILABS, with model training on ASVspoof 2019 LA. Speaker overlap and dependence among generators are unresolved. The 50:50 sampling ratio affects precision and F1. The paired interval resamples prompts and should be read as exploratory. [MLAAD-tiny data card and license](https://huggingface.co/datasets/mueller91/MLAAD-tiny)
- The next training comparison is scratch M1 with and without a training-only telephone codec. Both labels share the same assignment rule. This targets channel sensitivity. Evaluate the clean and codec runs first on frozen development to measure channel robustness, then compare on a fresh cross-corpus test with a separate calibration split. [ASVspoof 2024 augmentation study](https://www.isca-archive.org/asvspoof_2024/tran24_asvspoof.html)
- A larger spectral or phase branch needs a matched magnitude-only control and a shared training budget. Published phase ablations motivate testing phase as a separate experiment. Keep the compact M1 as the reference and use ASVspoof 5 or a documented subset for a larger independent evaluation. [Phase ablation study](https://www.isca-archive.org/interspeech_2023/muller23_interspeech.html), [ASVspoof 5 evaluation data](https://zenodo.org/records/14498691)
