# S05 | Failure analysis


## Research objective

Define failure tests that distinguish generator novelty, corrupted acoustic evidence, dataset shortcuts and shifted operating thresholds. Give genuine-speech false positives independent visibility.

## Verified literature

Bona fide cross testing shows the value of varying the source of authentic evaluation speech. ReplayDF reports that one W2V2-AASIST system moved from 4.7% EER to 18.2% on its replay comparison. That result concerns its model and conditions. The 2026 audit of 39 corpora documents limits on demographic analyses. Recent diagnostic work exposes model-specific dependence on compression and silence. [Kwok et al., 2025](https://www.isca-archive.org/interspeech_2025/kwok25_interspeech.html) · [Müller et al., 2025](https://www.isca-archive.org/interspeech_2025/muller25_interspeech.html) · [Stanek et al., 2026 dataset audit](https://www.isca-archive.org/interspeech_2026/stanek26b_interspeech.html) · [Stanek et al., 2026 detector analysis](https://www.isca-archive.org/interspeech_2026/stanek26_interspeech.html)

## Technical findings

| Failure mode | Paired or stratified test | Readout |
| --- | --- | --- |
| Unknown generators | Group by actual model/checkpoint and vocoder family. Use official attack IDs and run a modern originals-only test. Fix membership before score access. | Per-generator miss rate at the frozen threshold and matched genuine-reference EER where both classes exist. Report unknown provenance separately. |
| Codec / sample rate | Apply MP3 or Opus round trips to both classes from the same clean parent. Use separate seen-family and untrained-family conditions. Add a narrow-band resampling test if feasible. | Paired EER and false-positive change, threshold transfer and score shifts by native bandwidth. |
| Noise / recording | Compare clean versus additive noise at 20 and 10 dB SNR using consistent active-speech energy and matched process. Keep different noise realizations in dev and test. Include real recording variation through ITW or a designated replacement. | FPR by condition, FNR by condition, examples of score reversal and known provenance uncertainty. |
| Short / silence-heavy | Use natural duration strata and matched 1 s, 2 s and approximately 4 s crops of eligible files. Add results from a symmetric edge-silence treatment while preserving a fixed reference window. | FPR/FNR by crop, paired change, score histograms, number of eligible and rejected files. |
| Accent | Use verified metadata for English accents only where available. Report unknown group separately. Compare FPR on bona fide speech at the same frozen threshold. | Counts of speakers and clips, speaker-cluster intervals and confidence in attribution. Descriptive counts for small groups. |
| Overfit / leakage | Plot train/development loss and EER, run speaker/parent/duplicate overlap checks, and fit train-only shortcut baselines on duration, silence, loudness and bandwidth. | Train/dev gap, seed spread, label prevalence, and changes after matching. |

Build the stress manifest from a fixed sample of up to 1,000 genuine and 1,000 spoof parents selected by stable ID hash while preserving attack strata. Apply one transformation at a time before any model preprocessing. Use manifest-level transformation seeds independent of variant. Report native-duration analyses separately from fixed-length transformations. Transformations under the same parent remain correlated and share a bootstrap cluster.

**Error review.** Audit representative high-confidence false flags and misses after model lock. For false flags, examine decode integrity, speech duration, noise, clipping, channel, accent provenance and annotation uncertainty. Use pseudonymous IDs and adjudication notes. Preserve originals and record suspicion separately. Any post hoc label correction is a sensitivity analysis with the original result intact.

## Existing limitations

2019 LA attack IDs can share techniques. Generator novelty claims require an explicit mapping and provenance. A device condition or corpus can be confounded with accent. A single class subgroup cannot produce meaningful EER and PR-AUC. An energy gate will miss some non-speech and may abstain on quiet speech. Synthetic distortion stresses identify vulnerabilities in the tested conditions and do not establish typical real-world error.

## Alternative approaches

Add a supervised metadata-aware debiasing objective after adequate metadata and a clean baseline. Use test-time aggregation as a separate comparison when longer audio is common. A speaker- or accent-specific threshold needs representative calibration and a justified use case. Start with the single transferable threshold.

## Computational feasibility

Stress testing reuses checkpoints and requires inference alone. Generate variants on the fly or store one verified condition at a time. Use a small paired manifest before optional replay, multiple codecs and additional corpora. Budget first for untouched cross-domain scores and group structure.

## Recommended decisions

Include raw and frozen-threshold metrics for both classes. Make MP3 an example training augmentation and keep Opus and real recording transfer as distinct tests. Prioritize per-condition and per-generator results over a single pooled leaderboard score. Withhold accent coverage claims when accent metadata or speaker counts are inadequate.

## Unresolved questions

Check speaker and source IDs for external bootstrap, online ground-truth quality, availability of metadata for accent audit, and decoder equivalence for round-trip scripts. Verify no dataset-specific normalization accidentally removes or inserts cues.

## Stage verdict

Proceed with a paired stress manifest plus an independent corpus. Treat false positives on genuine speech, short inputs and transfer calibration as explicit outcomes.

## References

- Kwok et al. (2025). Bona fide cross testing, peer-reviewed Interspeech. [ISCA record](https://www.isca-archive.org/interspeech_2025/kwok25_interspeech.html)
- Müller et al. (2025). ReplayDF, peer-reviewed Interspeech. [ISCA record](https://www.isca-archive.org/interspeech_2025/muller25_interspeech.html)
- Stanek et al. (2026). Ethical and technical dataset limits, peer-reviewed Interspeech. [ISCA record](https://www.isca-archive.org/interspeech_2026/stanek26b_interspeech.html)
- Stanek et al. (2026). What do detectors hear, peer-reviewed Interspeech. [ISCA record](https://www.isca-archive.org/interspeech_2026/stanek26_interspeech.html)
- Müller et al. (2026). Trivial shortcut study, preprint. [arXiv:2612.07089](https://arxiv.org/abs/2612.07089)
- Wang et al. (2026). ASVspoof 5 evaluation, peer-reviewed IEEE TASLP. [10.1109/TASLPRO.2026.3682962](https://doi.org/10.1109/TASLPRO.2026.3682962)
