# Audio deepfake detection V2 research report

## Objective and method

The project tests whether branch fusion improves speech deepfake detection under distribution shift. B0 is a scratch-trained AASIST baseline. M1 moves fusion after complete branch readouts. Both have 297,866 trainable parameters and use one matched training seed. Development partitions serve model selection and calibration, and historical evaluation spans the official ASVspoof 2019 Logical Access evaluation protocol and a speaker-grouped In-the-Wild audit.

## Existing verified results

| Historical test | Trials | B0 EER | M1 EER | Official B0 min t-DCF | Official M1 min t-DCF |
| --- | ---: | ---: | ---: | ---: | ---: |
| ASVspoof 2019 LA | 71,237 | 9.80% | 6.70% | 0.2529 | 0.1858 |
| In-the-Wild audit | 1,200 | 37.17% | 43.50% | — | — |

The ASVspoof headline EER uses the official bona fide logit convention. The reports also provide an AI-margin EER that uses both logits. On In-the-Wild, the M1-minus-B0 EER change was +6.33 percentage points. Its paired cluster-bootstrap 95% interval was +2.46 to +11.01 percentage points. At the published operating points, B0 and M1 incorrectly flagged 96.5% and 85.67% of bona fide audit trials. A lower false-positive rate at those thresholds can coexist with worse overall ranking as measured by EER.

## Interpretation and V2 contribution

Changes in ranking and calibration across these datasets establish limited generalization for the current runs. The measurements do not isolate training coverage, audio preprocessing, specific generators, channel noise or fusion as the cause. The M2 candidate isolates one architectural change by learning an input-dependent convex mix of the same complete branch readouts. Its initial mix matches M1. Separate follow-up experiments can test augmentation and inference window coverage.

The offline V2 demo loads both verified models and serves historical metrics from saved artifacts. The deployed model choice remains B0. M2 and a modern independent final evaluation remain pending. Independent scoring should freeze speaker groups, held-out trials, checkpoints and operating thresholds, then quantify paired effects and repeat across feasible training seeds.

Source artifacts are under `output/benchmarks/official-asvspoof2019/report` and `output/benchmarks/in-the-wild/compare`. Model provenance is under `checkpoints`. See `backend.md` for measured demo latency.
