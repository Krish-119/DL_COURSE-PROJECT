# S01 | Global literature review


## Research objective

Determine which claims a scratch-trained detector can test for uploaded English speech. The binary task covers bona fide speech and fully synthesized or voice-converted speech. Partial edits, pure replay of genuine speech, speaker authentication, non-speech audio and language identification are separate tasks.

## Verified literature

This targeted review used search terms for audio deepfakes, spoofing, unseen generators, codec language models and 2025–2026 proceedings. Included sources had an identifiable primary paper or official proceedings record, a relevant task and a traceable experimental protocol. Foundational AASIST and VITS remain relevant. The search was qualitative and reached material public by 19 December 2026. Publication status appears in the references.

- AASIST reported 0.83% EER and 0.0275 min t-DCF on ASVspoof 2019 LA in its original paper. Its lightweight variant reported 0.99% EER with about 85,000 parameters. These are historical protocol-specific results. [Jung et al., Table 2](https://mm.kaist.ac.kr/pubs/pdfs/jung22c.pdf#page=4)
- ASVspoof 5 evaluates crowdsourced speech, modern and legacy synthesis, and codec effects. The organizers report sensitivity to neural encoding and substantial differences between threshold-independent and calibration-sensitive results. The challenge leaderboard and its open or constrained conditions define the comparison population. [Wang et al., IEEE 2026](https://arxiv.org/html/2601.03944v3)
- VoxENES reports 28.98% overall EER for its best evaluated pretrained detector under the authors' bilingual protocol. XMAD-Bench independently varies source corpora, speakers and generation methods across splits. The numbers from these protocols cannot be directly compared to ASVspoof 2019. [Sharma et al., Interspeech 2026](https://www.isca-archive.org/interspeech_2026/sharma26b_interspeech.html) · [Ciobanu et al., Findings of EACL 2026](https://aclanthology.org/2026.findings-eacl.162/)
- AASIST4 uses a W2V-BERT 2.0 frontend and a scaled graph backend trained on data from 42 corpora. Its cross-benchmark study motivates holding data and frontend fixed when isolating architecture effects. It is a December 2026 preprint and its pretrained frontend is outside the project constraints. [Borodin et al., arXiv](https://arxiv.org/abs/2612.23279)
- The ACM SAFE challenge evaluates diverse authentic sources, unknown generators and post-processing. Deepfake-Eval-2024 reports a 48% relative decline in audio AUC for the studied systems compared with older benchmarks. That aggregate depends on the authors' models and protocol. [SAFE, ACM 2025](https://doi.org/10.1145/3733102.3736707) · [Chandra et al., arXiv](https://arxiv.org/abs/2503.02857)

## Technical findings

**Synthesis families.** VITS combines a variational model, flows and adversarial waveform generation. VALL-E predicts discrete neural-codec tokens and renders them through a decoder. F5-TTS models a continuous flow toward speech using a transformer and a waveform vocoder. Voice conversion changes speaker characteristics using source speech and can preserve timing differently from text-conditioned generation. Hybrid systems share vocoders, codecs or training data, so a marketing name is an imperfect grouping key. [VITS](https://proceedings.mlr.press/v139/kim21f.html) · [VALL-E](https://doi.org/10.1109/TASLPRO.2025.3530270) · [F5-TTS](https://aclanthology.org/2025.acl-long.313/) · [VoxENES](https://www.isca-archive.org/interspeech_2026/sharma26b_interspeech.html)

**Detector families.** Fixed acoustic features with compact classifiers offer interpretability and low cost. Raw waveform learners can learn filter responses and local artifacts directly. Pretrained speech encoders and ensembles are common reference classes in recent challenge reports. Reconstruction-based detectors introduce different supervision and compute requirements. Dataset age, audio channel and operating threshold can dominate a ranking. [AASIST](https://mm.kaist.ac.kr/pubs/pdfs/jung22c.pdf) · [ASVspoof 5](https://arxiv.org/html/2601.03944v3) · [Cheng et al.](https://www.isca-archive.org/interspeech_2026/cheng26_interspeech.html)

## Existing limitations

Recent benchmark papers vary in language mix, label definitions, compression, score pooling and access to training data. Low error on an individual benchmark supports a claim about its protocol. English read speech underrepresents spontaneous dialogue and many accents, and online labels and generator provenance can be incomplete. This review did not perform a systematic meta-analysis or independently replicate publications.

## Alternative approaches

A fixed-feature CNN can provide a low-cost comparator if the core runs finish. A pretrained ensemble could contextualize a literature table. Training a reconstruction system would create a new experimental question and consume GPU budget that could support repeated baseline comparisons.

## Computational feasibility

Use the original compact waveform architecture as the anchor. Prioritize well-isolated test sets and condition slices over a broad model leaderboard. A model's parameter count alone cannot predict graph activation memory, loader throughput or total training time. S7 defines a measured feasibility check.

## Recommended decisions

Use separate benchmark, channel and generator outcomes. Freeze the model and operating points before external testing. Keep basic analysis scoped to file-level classification of English speech. Require matched splits and training recipes before attributing an improvement to architecture.

## Unresolved questions

Can modern English test material be sourced with acceptable terms and usable provenance? Do paired changes survive channel stress and generator-family holdout? How much of the remaining error comes from authentic recordings scored as synthetic? S3, S5 and S8 resolve the experimental handling.

## Stage verdict

Proceed with original scratch AASIST and a compact controlled comparison. Treat generalization and threshold transfer as measured outcomes and withhold broad forensic claims.

## References

- Jung et al. (2022), AASIST. Peer-reviewed ICASSP. [10.1109/ICASSP43922.2022.9747766](https://doi.org/10.1109/ICASSP43922.2022.9747766)
- Wang et al. (2026), ASVspoof 5 evaluation. Peer-reviewed IEEE TASLP. [10.1109/TASLPRO.2026.3682962](https://doi.org/10.1109/TASLPRO.2026.3682962)
- Sharma and Wang (2026), VoxENES. Peer-reviewed Interspeech. [10.21437/Interspeech.2026-2712](https://www.isca-archive.org/interspeech_2026/sharma26b_interspeech.html)
- Ciobanu et al. (2026), XMAD-Bench. Peer-reviewed Findings of EACL. [ACL Anthology record](https://aclanthology.org/2026.findings-eacl.162/)
- Borodin et al. (2026), AASIST4. Preprint. [arXiv:2612.23279](https://arxiv.org/abs/2612.23279)
- SAFE (2025), Synthetic Audio Forensics Evaluation Challenge. ACM IH&MMSec proceedings. [10.1145/3733102.3736707](https://doi.org/10.1145/3733102.3736707)
- Chandra et al. (2025), Deepfake-Eval-2024. Preprint record used here. [arXiv:2503.02857](https://arxiv.org/abs/2503.02857)
- Kim, Kong and Son (2021), VITS. Peer-reviewed ICML. [PMLR 139](https://proceedings.mlr.press/v139/kim21f.html)
- Wang et al. (2025), VALL-E. Peer-reviewed IEEE TASLP. [10.1109/TASLPRO.2025.3530270](https://doi.org/10.1109/TASLPRO.2025.3530270)
- Chen et al. (2025), F5-TTS. Peer-reviewed ACL. [10.18653/v1/2025.acl-long.313](https://aclanthology.org/2025.acl-long.313/)
- Cheng et al. (2026), Diffusion reconstruction. Peer-reviewed Interspeech. [10.21437/Interspeech.2026-158](https://www.isca-archive.org/interspeech_2026/cheng26_interspeech.html)
