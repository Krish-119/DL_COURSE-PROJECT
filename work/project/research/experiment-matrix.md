# Experiment matrix | Registered comparisons and scoring

## Core training runs

All cells use identical ASVspoof 2019 LA training membership and selection/calibration partitions. Model weights are initialized from scratch per seed. Default seeds are 7, 17 and 29. Choose the shared update cap, precision, microbatch and augmentation fallback from development-only feasibility before matched runs. Pilot results are excluded.

| ID | Architecture | Train recipe | Seeds | Purpose and priority |
| --- | --- | --- | --- | --- |
| B0 | Original full AASIST | Clean | 7, 17, 29 | Required reference. Preserve first working checkpoint before M1 implementation. |
| M1 | Branch readout mean | Clean | 7, 17, 29 | Primary architecture effect M1−B0 at fixed settings. |
| B0-W | Original full AASIST | W | Prefer same three | Optional recipe-only effect B0-W−B0. |
| M1-W | Branch readout mean | W | Match B0-W | Optional architecture effect given W and factorial interaction. |
| BL | Released AASIST-L | Clean | 7 first | Resource fallback if full B0 cannot complete. Record changed capacity, avoid conflating with B0. |
| F1 | Compact log-STFT or LFCC CNN | Clean | 7 first | Optional fixed-feature comparator on the same splits and input duration. |

**Clean** uses natural class mix, weighted CE [0.1, 0.9], Adam and cosine decay, no extra training audio. **W** changes only the specified waveform transform probabilities: 70% clean, 20% synthetic noise, 10% MP3 with exact settings in S6. The preregistered codec-unavailable fallback uses 80% clean and 20% noise in both W cells. Compare architecture effects on matched seeds. The optional interaction uses the difference between the W-conditioned architecture effect and the clean architecture effect.

## Scoring schedule

| Test | Scope | Required analysis |
| --- | --- | --- |
| Dev-select | ASVspoof 2019 LA development groups | Choose earliest checkpoint among minimum-EER ties. Do not fit the calibrator here. |
| Dev-cal | Remaining grouped development | Fit and validate affine LLR, decision thresholds and abstention. Freeze artifact metadata. |
| T1 | Complete ASVspoof 2019 LA official eval | EER, min t-DCF, fixed-threshold metrics and attack-ID slices. Preserve upstream z_bona reference row. |
| T2 | In-the-Wild English with provenance | Primary EER delta and paired CI, minDCF/actDCF/Cllr, classwise errors, full score metrics, calibration. |
| T2 fallback | Preset ASVspoof 5 clean Track 1 subset | If T2 unavailable before scoring. Freeze hashed selection, report official-valid subset or label custom Track 1-style protocol. |
| T3 | VoxENES English originals | Modern TTS/VC comparison with per-generator misses. Both-class metrics only where reference genuine trials are present. |
| T4 | Matched transformed T1 sample | MP3 and held-out Opus, held-out noise and 1/2/4 s evidence. Group paired effects by original parent and speaker. |
| T5 | ASVspoof 2021 LA/DF where feasible | Related channel/source transfer. Pin official keys and masks. LA: EER/min t-DCF. DF: EER. |
| T6 | Laptop repeat timing | B0/M1 batch-one p50/p95, cold startup, model-only time, RAM, footprint and real-time factor. |

[2019 agreement and plan](https://www.asvspoof.org/asvspoof2019/asvspoof2019_evaluation_plan.pdf) · [2021 scorer](https://github.com/asvspoof-challenge/2021/tree/main/eval-package) · [ASVspoof 5 scorer](https://github.com/asvspoof-challenge/asvspoof5/tree/main/evaluation-package) · [VoxENES paper](https://www.isca-archive.org/interspeech_2026/sharma26b_interspeech.html)

## Falsification checks

- Score constant, reversed, tied and perfect toy inputs before challenge runs. Check label join cardinality and leakage asserts, including across 2019 and 2021 related subsets.
- Use metadata-only duration, silence, loudness and bandwidth classifiers with fitted parameters confined to training data. Compare under the same domain shift and record descriptively.
- Require exact comparison membership within each test pair. Repeat windows from a parent stay in one group. Hold repeated stress measurements together in paired resampling. Keep generator annotations immutable during review.
- Report the mean and each seed's delta and the paired 95% group-bootstrap interval. Keep thresholds frozen. Label slices with unverified generator families by their available attack IDs or mark family provenance unknown.

## Decision row to populate after testing

| Criterion | Rule | Measurement |
| --- | --- | --- |
| Replication | 3 matched seeds on T1 and T2 or its locked fallback | Pending |
| Primary effect | Mean M1−B0 EER ≤ −1.0 pp and 95% interval upper bound < 0 | Pending |
| Reference performance | Mean T1 EER rise ≤ 1.0 pp | Pending |
| Authentic speech | Mean independent FPR rise ≤ 2.0 pp at fixed operating thresholds | Pending |
| Deployability | M1 p95 ≤2.0 s and ≤1.2× B0 on 4 s WAV | Pending |
| Recommendation | M1 only if every promotion gate and artifact sanity check passes | Pending |

**Score row fields:** run, variant, seed, checkpoint hash, model code hash, dataset revision, manifest hash, trial ID, label, source group, speaker, generator, stress condition, two logits, signed margin, optional LLR, decision threshold ID, inference time and status. Aggregate rows give numerator/denominator, unit, evaluator version and score direction. Save exact score joins, per-seed metrics, CI configuration and laptop timing metadata.

**Reporting files after the experiment:** raw score table, official scorer output, independent comparison with confidence intervals, failure-slice tables, calibration plot with reference prior, compute profile and model selection record. This matrix is preregistration material. Its measurement column remains pending until experiment runs are completed.
