# S03 | Dataset research


## Research objective

Select reproducible English corpora for baseline development, closely related channel shift, and independent testing. Track terms, provenance, imbalance, speaker and generator coverage, and staging requirements.

## Verified literature

Official archives and protocols establish membership. Published statistics refer to the corresponding release or protocol slice. Freeze archive digests, license snapshots, revision and count reconciliation before training. Sizes below are publisher-reported download sizes unless identified as estimates.

## Technical findings

| Resource | Composition and intended use | Access and budget |
| --- | --- | --- |
| ASVspoof 2019 LA | VCTK studio English, 20/10/48 source speakers as documented for train/dev/eval. Bona fide + spoof: 2,580 + 22,800; 2,548 + 22,296; 7,355 + 63,882. Train/dev share attack IDs A01–A06. Eval uses A07–A19, with related components possible. | Edinburgh LA.zip 7.12 GB. ODC Attribution per README. Primary training and historical test. |
| ASVspoof 2021 LA / DF | Evaluation additions. LA applies telephone/VoIP codecs and shares speakers/generation algorithms with 2019 eval. DF adds compression and source corpora including VCC. Analyzed eval subsets in Tran et al. have LA 14,816 + 133,360 and DF 14,869 + 519,059. Reconcile with full archive keys and masks. | LA 7.8 GB; full DF 34.5 GB. Organizers list ODC Attribution for the databases. Check the terms bundled with the selected release before cloud staging. |
| ASVspoof 5 | Crowdsourced English MLS recordings, diverse devices and speaker-disjoint splits. Train 18,797 + 163,560, dev 31,334 + 109,616, Track 1 eval 138,688 + 542,086. There are 8/8/16 attack IDs by split. Track 1 eval includes codecs and adversarial material. | Release license file uses ODC Attribution. Zenodo lists 142.3 GB for all files and about 20.0 GB in dev archive parts. Use a frozen, clearly labeled clean audit slice if full Track 1 evaluation is infeasible. |
| VoxENES 2026 | English and Spanish plus 10 TTS/VC methods. English genuine subset has 1,500 LibriSpeech clips from 40 speakers. Originals and processed versions share parents. The paper documents original and transformed synthetic trials separately. | Authors' Kaggle release. Verify English paths, storage and applicable terms before adoption. Primary modern supplemental candidate. |
| In-the-Wild | 58 public figures with both classes, 20.8 h genuine and 17.2 h spoof. Natural media offers channel diversity, but sourcing and label confidence differ from controlled corpora. | Authors' CC BY-NC 4.0 release. Use an English-only, source-checked manifest. Candidate for primary independent test. |
| SpoofCeleb | VoxCeleb1-derived in-the-wild speech, over 2.5 million utterances, 1,251 speakers and TTS variants. Source video and channel overlap must be checked with other media corpora. | 134 GB displayed by publisher host. CC BY 4.0 tag with gated terms and affiliation requirement. Defer from required runs. |

[2019 archive and README](https://datashare.ed.ac.uk/items/31074a11-b6f6-4e92-a4ad-07093f8c0c45) · [2019 protocol](https://www.asvspoof.org/asvspoof2019/asvspoof2019_evaluation_plan.pdf) · [2021 LA](https://zenodo.org/records/4837263) · [2021 DF](https://zenodo.org/records/4835108) · [2021 subset counts](https://www.isca-archive.org/interspeech_2024/tran24_interspeech.pdf#page=3) · [ASVspoof 5 Table II](https://arxiv.org/html/2601.03944v3) · [ASVspoof 5 archive](https://zenodo.org/records/14498691) · [ASVspoof 5 license](https://huggingface.co/datasets/jungjee/asvspoof5/blob/main/LICENSE.txt) · [VoxENES paper](https://www.isca-archive.org/interspeech_2026/sharma26b_interspeech.pdf) · [In-the-Wild terms](https://deepfake-demo.aisec.fraunhofer.de/in_the_wild) · [SpoofCeleb terms](https://huggingface.co/datasets/jungjee/spoofceleb)

**Manifest protocol.** Store corpus and revision, official split, ID, label, language and provenance, speaker and source recording, parent/reference/target IDs, transcript ID, generator/model/vocoder family, codec, duration, sample rate, SHA-256 for file and normalized decoded audio, and missingness flags. Retain derivative families and shared sources in the same group for sampling or resampling. Inspect near duplicates by stable fingerprints and verified candidates. Record related datasets, affected trials and reason codes. Keep raw sources read-only and separate from generated splits.

## Existing limitations

Most datasets have more synthetic than genuine files. Count precision and accuracy at the resulting prevalence and summarize balanced discrimination. Dataset host licenses and underlying media permissions can differ. English labels, speaker aliases and generator provenance are uneven. ASVspoof 2021 LA supplies a paired shift perspective and cannot support a claim of fully independent provenance with 2019 eval. Shared audiobook readers can also connect VoxENES and ASVspoof 5 through LibriSpeech/MLS origins. [Challenge file maps](https://www.asvspoof.org/index2021.html) · [ASVspoof 5 data design](https://doi.org/10.1016/j.csl.2025.101825)

## Alternative approaches

MLAAD v9 provides labeled English TTS and architecture metadata under research-use CC BY-NC 4.0. Pair with documented M-AILABS originals and group by text, reference and speaker. XMAD-Bench provides cross-source splits and an English view, but the host README's explicit license statement covers code and models. Check audio terms separately. If In-the-Wild and VoxENES are unavailable, a deterministically selected, source-checked clean ASVspoof 5 slice is the replacement independent domain. [MLAAD release and terms](https://huggingface.co/datasets/mueller91/MLAAD/blob/main/README.md) · [XMAD-Bench paper](https://aclanthology.org/2026.findings-eacl.162/) · [XMAD release](https://huggingface.co/datasets/unibuc-cs/XMAD-Bench/blob/main/README.md)

## Computational feasibility

Keep training FLAC in a read-only mount and decode on access. Budget archive plus extraction only when storing both. PCM16 at 16 kHz mono costs 115.2 MB per hour. For 38 h of In-the-Wild, about 4.38 GB is the decoded PCM16 equivalent. This is a storage derivation, not the download size. Inspect actual archive footprint and session scratch before staging. Evaluate sequentially by corpus or by immutable score shards.

## Recommended decisions

B0 and its successor train on 2019 LA train. Partition development by speaker/parent into selection and calibration partitions. Keep official 2019 LA eval, the independent In-the-Wild manifest, and modern VoxENES originals sealed through model selection. Treat 2021 LA as optional channel-transfer evidence and official DF as optional under resource and rights checks. Predeclare any subset by metadata and deterministic sampling with test access restricted to manifest preparation absent model scores.

## Unresolved questions

Audit exact English filter rules, access rights for cloud mounting, cross-corpus duplicates, complete 2021 key coverage, and missing speakers/generator metadata. For an unavailable tier record its reason, fallback and revised claim before reading results.

## Stage verdict

ASVspoof 2019 LA provides the reference benchmark. Use In-the-Wild for independent media-domain testing and target VoxENES originals for modern generator evidence. Data access and realized manifest quality remain startup gates.

## References

- ASVspoof 2019 dataset. [10.7488/ds/2555](https://doi.org/10.7488/ds/2555)
- Liu et al. (2023). Peer-reviewed IEEE/ACM TASLP. [10.1109/TASLP.2023.3285283](https://doi.org/10.1109/TASLP.2023.3285283)
- Wang et al. (2026 issue, 2025 online). ASVspoof 5 data design, peer-reviewed Computer Speech & Language. [10.1016/j.csl.2025.101825](https://doi.org/10.1016/j.csl.2025.101825)
- Wang et al. (2026). ASVspoof 5 evaluation, peer-reviewed IEEE TASLP. [10.1109/TASLPRO.2026.3682962](https://doi.org/10.1109/TASLPRO.2026.3682962)
- Sharma and Wang (2026). VoxENES, peer-reviewed Interspeech. [Authors' dataset release](https://www.kaggle.com/datasets/interspeech2712/voxenes-2026)
- Müller et al. (2022). In-the-Wild release. [Fraunhofer AISEC](https://deepfake-demo.aisec.fraunhofer.de/in_the_wild)
- Jung et al. (2025). SpoofCeleb, peer-reviewed IEEE OJSP. [10.1109/OJSP.2025.3529377](https://doi.org/10.1109/OJSP.2025.3529377)
