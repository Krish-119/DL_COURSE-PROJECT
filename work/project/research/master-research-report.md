# Master research report | English speech deepfake detection

**Research cutoff** 19 December 2026  
**Feasibility verdict** Conditional pass for development and a measured GPU pilot

## Research question and scope

Does replacing AASIST's elementwise branch fusion with a mean of branch readouts improve generalization to independent genuine and AI-generated English speech under a matched scratch-training regime? The detector classifies whole clips containing bona fide, TTS or voice-converted English speech. Partial edits, replay of genuine speech, arbitrary languages and speaker verification require independently defined tasks. The deliverable is an upload-only, offline laptop application plus an independently rerunnable experiment.

## Evidence and decision

The compact raw-waveform AASIST reference has published ASVspoof 2019 LA best single-run EER of 0.83% and min t-DCF of 0.0275. Those outcomes are historical references. The paper's own readout-related ablation supports keeping the original competitive fusion as the control. Recent results from ASVspoof 5, SAFE, XMAD and VoxENES show that changes in synthesis, source, speakers and channel complicate transfer. AASIST4 is a December 2026 preprint with a pretrained frontend and training scale beyond this project. Its findings on data and augmentation inform the experimental design. [Jung et al., ICASSP 2022](https://doi.org/10.1109/ICASSP43922.2022.9747766) · [Wang et al., IEEE TASLP 2026](https://doi.org/10.1109/TASLPRO.2026.3682962) · [SAFE, ACM 2025](https://doi.org/10.1145/3733102.3736707) · [XMAD, Findings of EACL 2026](https://aclanthology.org/2026.findings-eacl.162/) · [VoxENES, Interspeech 2026](https://www.isca-archive.org/interspeech_2026/sharma26b_interspeech.html) · [AASIST4 preprint](https://arxiv.org/abs/2612.23279)

VITS-like variational/adversarial systems, neural-codec language modelling, continuous flow-based systems and voice conversion create overlapping but distinct sources of artifacts. Generator identity should include checkpoint, components and provenance when available. Keep the raw waveform representation for both paired cells. STFT magnitude and LFCC offer useful compact controls after the core comparison. Compression, native bandwidth, duration, silence, and genuine-recording source can drive detector outputs. Audit them with matched inputs and metadata-only classifiers. [VITS, ICML 2021](https://proceedings.mlr.press/v139/kim21f.html) · [VALL-E, IEEE TASLP 2025](https://doi.org/10.1109/TASLPRO.2025.3530270) · [F5-TTS, ACL 2025](https://aclanthology.org/2025.acl-long.313/) · [Magnitude analysis, NDSS 2026](https://www.ndss-symposium.org/ndss-paper/rethinking-fake-speech-detection-a-generalized-framework-leveraging-spectrogram-magnitude/) · [Shortcut audit preprint](https://arxiv.org/abs/2612.07089)

## Architecture and controlled experiment

**B0:** original raw-waveform AASIST with a deterministic sinc filterbank, residual encoder, two heterogeneous graph branches, competitive fusion and two-class classifier. The released configuration implies 297,866 trainable scalars. Train and save B0 before implementing M1 and verify CPU reload, resume, data provenance and development performance.

**M1:** keep the learned modules identical. Compute the tensor summaries in each graph path before fusion. Arithmetic-average the two 160-dimensional branch readouts and pass through existing final dropout and classifier. Fusing after set-wise readout avoids matching graph nodes by independently selected rank. It can also damp complementary signals. The experiment tests which behavior dominates.

**Comparison:** pair B0 and M1 on seeds 7, 17 and 29, same manifest, crop, loss, optimizer, precision and capped updates. Project recipe uses weighted CE and Adam with cosine scheduling. Prefer a common 20 epoch cap after timed pilot. A development EER selector chooses an individual checkpoint per seed. A sample-independent robustness recipe W is optional and gets its own ablation.

## Data split and evaluation

- **Train and develop:** ASVspoof 2019 LA official train and development. Split development into grouped selection and calibration partitions. Published results on the official full-year eval can serve as historical context, with differences in score convention and training budget documented. [2019 archive](https://doi.org/10.7488/ds/2555)
- **Reference test:** ASVspoof 2019 LA official eval. Report complete official EER and min t-DCF with the pinned evaluator. Preserve both logits to reproduce historical score convention and compare internal margins. [AASIST evaluation code](https://github.com/clovaai/aasist/blob/main/evaluation.py)
- **Primary independent test:** In-the-Wild English, with predeclared clean ASVspoof 5 fallback if rights, access or provenance prevent use. **Modern supplemental:** VoxENES English originals where terms permit. Keep clean and transformed derivatives grouped. [In-the-Wild release](https://deepfake-demo.aisec.fraunhofer.de/in_the_wild) · [ASVspoof 5 release](https://zenodo.org/records/14498691) · [VoxENES release](https://www.kaggle.com/datasets/interspeech2712/voxenes-2026)
- **Robustness:** measure clean versus compressed, noisy and short variants under a frozen recipe. ASVspoof 2021 LA is related channel transfer. DF is an optional codec/source analysis. Benchmark official subsets and custom audit lists carry distinct names. [2021 official evaluation package](https://github.com/asvspoof-challenge/2021/tree/main/eval-package)

Keep tests sealed until run IDs, checkpoint hashes, calibration, decision thresholds and score code are frozen. Primary effect is mean paired M1−B0 EER difference across completed seeds. Provide a 95% parent/speaker-group paired bootstrap interval conditional on those seeds and state where group IDs are unavailable. Summarize per-generator FNR and genuine FPR, subgroup coverage, minDCF, actDCF, Cllr, accuracy, balanced accuracy, precision, recall, specificity, F1, ROC-AUC, PR-AUC, AP, MCC, confusion counts, Brier, NLL and ECE. Both class prevalence and score direction accompany metrics. Official stand-alone cost parameters accompany ASVspoof 5 Track 1 scores. [Official ASVspoof 5 evaluator](https://github.com/asvspoof-challenge/asvspoof5/tree/main/evaluation-package)

## Promotion rule and negative result

Predeclare a meaningful 1.0 percentage point minimum reduction in primary EER, a paired interval excluding zero, completed three-seed comparison and guardrails of at most +1.0 pp historical EER or +2.0 pp independent genuine FPR. Require M1 p95 ≤2.0 s on reference laptop uploads and ≤120% of B0 p95 per the deployment report. Keep B0 if the rule does not pass. A reported negative or inconclusive comparison meets the research objective when split integrity, test coverage and computation match these design constraints.

## Compute, deployment and fallback

Profile one available free Kaggle accelerator, initially a single T4-class device. Choose batch, precision and epoch cap together from measured throughput, memory and account quota, reserving evaluation time. Keep revisitable named checkpoint states and separate small CPU inference exports. B0 first, matched M1 second, replication third, augmentation last. Preserve working B0 and use AASIST-L as a documented fallback when full training fails under resource constraints. [Kaggle Notebooks](https://www.kaggle.com/docs/notebooks) · [AASIST configurations](https://github.com/clovaai/aasist/tree/main/config)

Serve the upload interface locally through Streamlit. Report analyzed region, human/AI/uncertain, eligible reference-domain probabilities, model IDs and measured latency. Use a separate benchmark view and keep upload contents local. If probabilities fail calibration checks use raw decision margins and an uncertainty band. Test offline before the demo.

## Research limits and next acceptance evidence

This is a research deliverable with no trained artifacts, benchmark scores, measured Kaggle throughput, populated manifests or completed laptop demo. Rights and access, effective groups and observed calibration remain prerequisites for downstream claims. A dated, immutable score release, paired comparison and offline playback of known-label audio are the evidence required at project completion.

## Companion deliverables

The [progress tracker](README.md) links the PDF and Markdown for all ten stages. The [architecture specification](architecture-specification.md), [implementation plan](implementation-plan.md) and [experiment matrix](experiment-matrix.md) define the next project phase.
