# Monday DL Course Project: marks-focused handoff

**Start with the existing models; don't burn time rebuilding them.**

## Tonight — one owner for the independent check
1. Verify checkpoint SHA values using the project ZIP; load B0, M1, and M2 epoch 6. Preserve the working B0/M1 demo.
2. Lock one common, labeled, untouched test set before any tuning. Specify speakers/generators, trial IDs, planned metrics, which errors are most important, and release source. Start by checking availability of the reserved ASVspoof 5 test; do not delay the fallback while waiting for the full 142 GB release. If unavailable, predeclare another independent licensed cohort that nobody on the project used to tune or select models. Never label the historical In-the-Wild results or the M2 selection split as a new final test.
3. Set each model's threshold on separate calibration data and freeze it before anyone opens the test results. Score B0, M1 and M2 on the exact same clips. Ideally a teammate who won't tune tomorrow's variants controls the sealed test results: save baseline outputs now; don't feed their test errors back into the architecture choice.

## Tomorrow — two controlled workstreams
- **Data-only:** keep the architecture fixed, then run scratch training with one declared augmentation (e.g. RawBoost if applicable). Compare against the *same architecture trained without it*. Apply augmentation to training only, with the same treatment to real and fake samples.
- **Architecture-only:** compare one explicit gate/readout change against its unmodified architecture using the same clean training data. Verify tested source, first-batch behavior and checkpoint save/resume. Compare baseline to variant with identical split, seed, training budget, scoring and reporting.
- Have Astra read the actual model and report the chosen changes; run the two jobs in parallel with two teammates' available Kaggle setups. Record exact config, versions, logs and outputs. If a condition changes, label the comparison rather than pretending it was matched. Only make architecture/generalization claims supported by measured results.

## Sunday evening — compare without tuning on test
Use the same sealed clips and every model's frozen, non-test threshold. Show **accuracy, macro F1, EER, and the counts of genuine speech flagged fake and fake speech accepted as genuine**. Report denominator, dataset, checkpoint, threshold, and unresolved failures. B0 had lower EER on the historical In-the-Wild audit (37.17% versus M1's 43.50%), yet falsely flagged 579 of 600 genuine clips at its report threshold. This shows that better ranking did not make that decision threshold reliable. M2's 89.01% accuracy, 76.97% macro F1 and 3.49% EER are development results and not proof of generalization.

## Monday — demo and viva
- Rehearse offline upload of one approved genuine audio and one approved synthetic file. Keep B0 as fallback unless a better model is independently verified and integrated, and show “Uncertain” honestly.
- Tell ma'am: what we built (working upload app and scratch-trained models), what improved (use the benchmark and controlled variants), and what generalized (only the untouched test). If testing is incomplete, disclose that rather than inventing a result.

