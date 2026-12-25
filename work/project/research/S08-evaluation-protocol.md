# S08 | Evaluation metrics and protocol


## Research objective

Freeze model selection, test access, metric calculations, thresholds and uncertainty reporting before experimental comparisons. Support exact benchmark-compatible scores and a separate deployment operating point.

## Verified literature

2019 and 2021 LA use historical tandem costs with ASV reference scores. 2021 DF evaluates stand-alone EER. ASVspoof 5 Track 1 uses stand-alone minDCF, with EER, Cllr and actDCF as companion metrics. ASVspoof 5 Track 2 targets speaker verification and is outside binary detector evaluation. [2019 plan](https://www.asvspoof.org/asvspoof2019/asvspoof2019_evaluation_plan.pdf) · [2021 package](https://github.com/asvspoof-challenge/2021/tree/main/eval-package) · [ASVspoof 5 Track 1](https://github.com/asvspoof-challenge/asvspoof5/tree/main/evaluation-package) · [2026 evaluation paper](https://arxiv.org/html/2601.03944v3)

## Technical findings

**Scores and sign.** Record both raw logits and the internal AI margin s = z_spoof − z_bona. Higher s means greater spoof evidence. For ASVspoof scoring derive the bona fide score as −s, or use the calibrated bona fide LLR as required. Store upstream bona fide logit z_bona as an additional historical replay field and use it for the 2019 upstream-score reproduction row. Score sign is checked with toy perfect, reversed and tied data. Join by unique official utterance ID and enforce complete expected trial coverage before official reporting.

| Metric | Definition and reporting |
| --- | --- |
| EER | Threshold-independent summary where the two class error rates meet. Use the relevant official script for benchmark aggregation and tie behavior. |
| minDCF | Minimum normalized cost over thresholds. With Pmiss = genuine rejected and Pfa = spoof accepted, cost is Cmiss(1−πspf)Pmiss + Cfaπspf Pfa. Normalize by min[Cmiss(1−πspf), Cfaπspf]. |
| actDCF | Same normalized cost evaluated at a fixed Bayes threshold for calibrated higher-bona fide LLR. With Track 1 πspf=0.05, Cmiss=1, Cfa=10, use log[10×0.05/(1×0.95)] ≈ −0.642. Report the assumed cost/prior and verify actDCF ≥ minDCF. |
| Cllr | Half the sum of mean log2(1+exp(−LLR)) on bona fide and mean log2(1+exp(LLR)) on spoof. Use stable softplus. Zero LLR on all trials yields 1. |
| Accuracy and balanced accuracy | (TP+TN)/N and mean of TPR and TNR at the frozen decision threshold. AI is positive for these metrics. |
| Precision, recall, specificity, F1 | TP/(TP+FP), TP/(TP+FN), TN/(TN+FP), 2TP/(2TP+FP+FN). |
| Error rates and confusion | FPR=FP/(FP+TN) for genuine flagged AI. FNR=FN/(FN+TP) for spoof missed. Report TP, TN, FP, FN and row-normalized matrix. |
| ROC-AUC, PR-AUC, MCC | ROC-AUC from continuous s. Report trapezoidal PR-AUC and separately average precision with AI as positive. Report test prevalence. MCC=(TP×TN−FP×FN)/sqrt[(TP+FP)(TP+FN)(TN+FP)(TN+FN)]. |
| Calibration | Brier, NLL, equal-frequency 10-bin ECE, reliability plot with counts. Use calibrated probabilities, consistent labels and a declared reference prevalence. |
| Efficiency | Parameters, byte size, peak GPU memory, laptop CPU RAM, median and p95 end-to-end times, model-only timing, and real-time factor. Record device, precision, threading, file duration and crop count. |

For undefined ratios or missing classes report NA with the denominator. EER/minDCF use threshold sweeps and describe discrimination. For benchmark-faithful output, pin versions of the released [2019 evaluator used by AASIST](https://github.com/clovaai/aasist/blob/main/evaluation.py), [2021 evaluator](https://github.com/asvspoof-challenge/2021/tree/main/eval-package) and [ASVspoof 5 package](https://github.com/asvspoof-challenge/asvspoof5/tree/main/evaluation-package). Apply official metrics to complete official tracks and recognized subsets. Label comparable costs on other datasets as project metrics using the Track 1 costs.

**Development partition.** After manifest verification, assign whole speaker/parent groups to selection and calibration near 60:40 by target trial counts with both classes and train-seen attacks represented. Persist assignments. Select checkpoints only on selection. Fit class-balanced, regularized logistic calibration for each fixed checkpoint on calibration, with positive slope on bona fide margin. This targets equal-prior LLR; deploy with an explicit demonstration prior of 0.5. Use raw-scores 2019 evaluation and preserve ranking under any monotone fit. Operational single threshold is posterior 0.5 or LLR 0 under the displayed prior, with ties assigned to AI in binary tables. S9 abstention sits above the binary evaluation. If calibration is invalid or too sparse, mark probability-dependent metrics unavailable and use a dev-only EER cutoff for the thresholded project metrics. [ASVspoof 5 calibration](https://arxiv.org/html/2601.03944v3) · [BOSARIS](https://arxiv.org/abs/1304.2865)

## Existing limitations

Thresholds may fail under changes in prior, corpus and channel. Probability estimates can appear precise when calibration is poor. Metric denominators, parent repetition and bootstrap units materially affect interpretation. Three seed pairs allow descriptive seed sensitivity and do not characterize all initialization variability.

## Alternative approaches

Use session-level resampling when speakers are unverified. When both are missing and provenance cannot be recovered, report an utterance bootstrap explicitly as exploratory. Isotonic calibration can distort ranking via ties and needs more held-out data. Prefer affine calibration and leave optional methods for future validation.

## Computational feasibility

Retain immutable score tables and aggregate offline on CPU. For inferential reporting use 2,000 paired cluster bootstrap replicates with deterministic seed. Sample speaker/source connected groups with replacement and carry all correlated trials and variants. For each resample calculate each seed's M1−B0 EER and then the mean across the same seeds. Report percentile 95% intervals conditional on trained seeds, plus per-seed deltas. Reuse pre-sorted indices and multiplicity weights for large datasets. Report if replicates lack a class or valid clustering, and label smaller per-generator samples descriptive. Allocate intervals first to primary EER delta, reference EER and real-speech FPR.

## Recommended decisions

Primary hypothesis: clean M1 reduces EER versus clean B0 on predeclared independent test, default In-the-Wild English. Order of fallback if access fails before scoring is clean ASVspoof 5 subset, then report no primary independent conclusion. Keep VoxENES originals as separate modern-generator evidence. Record per-attack FNR with fixed thresholds, paired change under stress, historical 2019 EER/min t-DCF and frozen-threshold Confusion matrices. A promotion requires three matched seeds, mean EER gain at least 1.0 percentage point with paired interval excluding zero, plus 2019 EER deterioration ≤1.0 pp, independent FPR increase ≤2.0 pp and the deployment performance gate in S9. These are preregistered project choices, not literature standards.

## Unresolved questions

Audit actual group counts, score orientation and challenge args with pinned official scripts. Determine how much calibration data remains after grouping. Check whether an independent set supports sufficiently precise speaker-cluster estimates.

## Stage verdict

Use one primary hypothesis and frozen scoring/calibration artifacts. Publish failed and inconclusive comparisons and retain B0 if the promotion rule is unmet.

## References

- ASVspoof consortium. [2019 protocol](https://www.asvspoof.org/asvspoof2019/asvspoof2019_evaluation_plan.pdf) · [2021 protocol](https://www.asvspoof.org/asvspoof2021/asvspoof2021_evaluation_plan.pdf) · [ASVspoof 5 Phase 2](https://www.asvspoof.org/file/ASVspoof5___Evaluation_Plan_Phase2.pdf)
- Wang et al. (2026). Peer-reviewed IEEE TASLP. [10.1109/TASLPRO.2026.3682962](https://doi.org/10.1109/TASLPRO.2026.3682962)
- Brümmer and de Villiers. BOSARIS technical preprint. [arXiv:1304.2865](https://arxiv.org/abs/1304.2865)
- scikit-learn, official documentation. [Calibration](https://scikit-learn.org/stable/modules/calibration) · [Average precision](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.average_precision_score.html)
