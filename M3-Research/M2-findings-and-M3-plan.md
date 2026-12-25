# Why M2 flagged human voices and what to test in M3

**Research proposal for the Audio Deepfake Lab.** The measurements below come from the existing models. M3 is a proposed experiment. The running demo uses B0, M1 and M2.

## What happened to the 64 human voices?

The ASVspoof 5 pilot contains 64 speaker groups, each with one genuine and one synthetic clip. M2 called 113 of the 128 clips AI. It got 61 AI clips right and made 52 false accusations. Only 12 human recordings received the correct label. On this sample the high AI recall of 95.31% came with just 18.75% human recall and 53.98% AI precision.

M2 subtracts its human score from its spoof score. A result of zero or higher gets the AI label in the pilot. The typical human score shifted from below zero to above zero on the newer dataset.

| Data used for the check | Median score for human audio | Median score for AI audio | Human clips flagged | AI clips missed |
|---|---:|---:|---:|---:|
| ASVspoof 2019 LA development selection | −3.466 | +3.096 | 1 / 172 | 224 / 1,876 |
| MLAAD-tiny English pilot | −1.307 | +0.543 | 7 / 64 | 28 / 64 |
| ASVspoof 5 pilot | +2.126 | +4.697 | 52 / 64 | 3 / 64 |

The development set helped select the checkpoint. The two pilots are small, previously examined sets. The percentages describe these samples. Live uploads also have a signal check that can return “Uncertain.”

**Two problems show up in the saved scores.** First, zero puts too many ASVspoof 5 human voices on the AI side. Second, the scores overlap. We checked every possible single cutoff on the existing scores to measure the ceiling of a cutoff-only fix.

| Diagnostic on the same 128 scores | Humans correct | AI correct | Total correct |
|---|---:|---:|---:|
| Existing zero cutoff | 12 / 64 | 61 / 64 | 73 / 128 (57.03%) |
| Best overall accuracy in hindsight | 48 / 64 | 46 / 64 | 94 / 128 (73.44%) |
| Require at least 85% human recall | At least 55 / 64 | At most 34 / 64 | Depends on cutoff |

These retrospective results use test labels and cannot serve as a deployment cutoff. For 85% on each class, the model would need to get at least 55 human and 55 AI clips right. No cutoff on M2's saved scores does that.

## How much does the architecture explain?

- **A shared failure is likely.** M1 flagged 44 of the same human voices. All six modes agreed on 38 false flags. M2 added eight human errors versus M1 while catching one extra AI clip. M2 underperformed M1 on this pilot. The comparison alone cannot isolate its learned weighting as the cause.
- **What the gate does.** M2 learns one weight per clip for two parallel branches. Each branch already combines both time and frequency information. Earlier explanations that described the gate as choosing between time and frequency oversimplified the architecture. The diagram to remember is shared encoder, time and frequency features, two joint graph branches, then fusion.
- **The data source changed.** The checkpoint learned from a subset of ASVspoof 2019 LA. That run used 833 human and 7,359 spoof files. Its class weights of 0.9 for human and 0.1 for spoof almost balance total loss weight. Class counts alone give an incomplete explanation. Diversity of speakers, recording environments, synthesis methods and microphones remains a concern.
- **Checks on alternative explanations.** The frozen audio hashes, label direction and checkpoint matched the experiment records. All 64 ASVspoof 5 human clips filled the first 4.04 seconds, so repeat padding cannot account for their false flags. M2 flagged 40 of 50 human clips with a codec ID and 12 of 14 without one. Compression alone is insufficient to explain this pattern. The pilot does not isolate any spoken word, including “hello.”
- **Shortcuts worth testing.** Volume, silence at the edges and clip length can correlate with the label. Test the same recordings with controlled changes, one at a time, while keeping the label fixed. The ASVspoof authors describe these risks in their [dataset analysis, section 4.2](https://arxiv.org/html/2502.08857).

## Recommended M3 experiment

Start with **a pretrained wav2vec 2.0 speech encoder, an AASIST graph classifier, and a separate decision calibration step**. Use a checkpoint with documented LibriSpeech-only pretraining, such as the large 960-hour model family studied by Fraunhofer. Verify the exact revision and training sources before a run. This proposal targets better separation first, then a threshold that protects both classes.

1. **Audio.** Keep 16 kHz mono and the existing first 64,600 samples for the first comparison. This keeps coverage fixed while the encoder changes. Test start, middle and end windows separately after that comparison.
2. **Speech features.** Freeze the pretrained encoder first. Extract frame embeddings and project them to a smaller feature map. A small frame-level projection and shared convolutional block can supply AASIST with time nodes and learned feature nodes. The learned channels have no guaranteed physical frequency interpretation.
3. **Graph processing.** Use the AASIST attention layers to model relationships across frames and feature channels. Combine the two joint branch readouts by the M1 equal mean as the first baseline. Test the M2 gate separately with everything else fixed. Record gate weights by class, source and codec to check for extreme or source-dependent behavior.
4. **Decision.** Train a two-class output and save the spoof-minus-human score. On separate calibration speakers, choose one cutoff that maximizes the smaller of human recall and AI recall. Break ties by balanced accuracy. Freeze the cutoff and model before opening fresh test labels. Check calibration again whenever the audio processing or model changes.
5. **Single T4 budget.** Cache frozen features for a small first study. Compare a simple pooled linear classifier to the graph head. If the graph model benefits from further training, test unfreezing the last two encoder blocks with a smaller learning rate, mixed precision and gradient accumulation. Measure latency and memory before considering any demo use.

Fraunhofer reported 6.06% equal error rate on the ASVspoof 5 full evaluation for its open-condition wav2vec 2.0 plus AASIST system. Its training and operating point differ from this proposal. EER sweeps cutoffs, so it cannot be read as the accuracy of our model at a fixed threshold. The same paper found that some stronger audio transformations harmed its pretrained systems. [Schäfer et al., Tables 3–4](https://www.isca-archive.org/asvspoof_2024/schafer24_asvspoof.pdf)

Independent research also found large changes in performance across datasets and supports testing a frozen encoder with a simple classifier before spending a full training budget. [Speech DF Arena, Table 2](https://arxiv.org/html/2509.02859) and [Pascu et al., Tables 2–3](https://arxiv.org/html/2309.05384)

## Where to get training data

| Source | Proposed role | Key restriction for the experiment |
|---|---|---|
| [ASVspoof 5 official archives](https://huggingface.co/datasets/jungjee/asvspoof5/tree/5d4b1565bc0e3e79343af0b5eacc0ea395405d59) | Primary training corpus. TRAIN has 18,797 human and 163,560 spoof clips from 400 speakers. | Use the T archives for training. Divide D speakers between checkpoint selection and calibration. Reserve E for evaluation. [Release guide](https://huggingface.co/datasets/jungjee/asvspoof5/blob/main/README.txt) |
| [ASVspoof 2019 LA](https://doi.org/10.7488/ds/2555) | Reproduce the original baseline, then compare mixed training on 2019 and 5. | Keep the original evaluation partition out of training. Check shared sources before treating newer releases as independent. |
| [MLAAD](https://huggingface.co/datasets/mueller91/MLAAD) with matching M-AILABS recordings | Separate academic study for more languages and generators. | Match genuine sources and review research-use terms. Hold out existing pilot speakers, utterances and generator families. |
| [WaveFake](https://zenodo.org/records/5642694) with LJ Speech or JSUT originals | Additional test of unfamiliar generation methods. | Keep related source audio and generated versions together. Limited speaker diversity constrains conclusions. |

The [ASVspoof 5 evaluation plan, section 4.2](https://www.asvspoof.org/file/ASVspoof5___Evaluation_Plan_Phase2.pdf#page=5) excludes several external sources, including MLS English and LibriLight, from the open condition. Check encoder pretraining and all additional corpora before claiming protocol compliance. A model trained using ASVspoof 5 TRAIN can be evaluated on its unseen speakers and attacks, but a claim about transfer to another dataset requires another corpus.

## How to tell which change helped

| Comparison | Hold fixed | What it answers |
|---|---|---|
| Existing M2 at zero versus independent calibration | Same weights and clips | How much of the error comes from the cutoff? |
| M1 mean versus M2 gate | Same training data, seed, features and cutoff procedure | Does the learned gate help on new speakers? |
| 2019 only versus 2019 plus 5 TRAIN | Same architecture and number of updates | Does the broader training set help? |
| Raw AASIST versus pretrained encoder plus AASIST | Same mixed data and label balance | Does the encoder improve separation? |
| Frozen encoder with simple pooling versus AASIST graph head | Same frozen features | Is the graph head worth the added complexity? |
| Clean versus matched mild noise and compression | Same label-independent transform assignment policy | Does augmentation help genuine recordings without hiding synthetic ones? |

Use balanced sampling by corpus and class. Keep speaker, source recording and every derived encoding together. Keep a group of generators out of training. Test at least three seeds on the finalists. Freeze the model, decision policy and audio rules before scoring a new external corpus. Use the existing two pilots only for comparison with past results.

**Proposed success criteria.** Aim for at least 85% correct human decisions and at least 85% correct AI decisions on each fresh test set. Treat 95% as a stretch target. Use at least 1,000 files per class and 200 speaker groups per evaluation where feasible. Report both recalls, human false flags, AI misses, macro F1, precision, ROC and precision–recall curves, EER, and confidence intervals grouped by speaker. Report uncertain predictions separately, count them as unresolved in the primary all-file success rate, and show performance by codec and generator. If the lower confidence bound falls below the target, report the measured uncertainty.

## Local evidence

The audit used the [ASVspoof 5 result table](../outputs/ASVspoof5-All-Models.md), [per-clip M2 scores](../work/project/v3/results/asv5-four/M2/scores.csv), [MLAAD pilot](../outputs/Pilot-Results.md), [M2 selection scores](../work/project/runs/m2-kaggle-385020012/m2-gate-s7-e6/epoch-006/select-scores.csv), [M2 architecture](../work/project/v2/m2/model.py) and [training code](../work/project/v2/m2/train.py). The model comparisons above are proposed research. No M3 accuracy has been measured.
