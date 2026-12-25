# S10 | Final scientific and feasibility review


## Research objective

Audit S1–S9, challenge the central hypothesis, define what counts as a defensible outcome, and decide whether the work can enter baseline implementation.

## Verified literature

The original AASIST paper gives the strongest reason to preserve competitive fusion as the control. ASVspoof 5 and VoxENES give the strongest reason to demand modern, domain-shifted evidence. The December shortcut preprint supplies a falsification test for apparently strong results. Current accounting from Kaggle and license files supports a conditional plan. [AASIST Table 3](https://mm.kaist.ac.kr/pubs/pdfs/jung22c.pdf#page=4) · [ASVspoof 5](https://arxiv.org/html/2601.03944v3) · [VoxENES](https://www.isca-archive.org/interspeech_2026/sharma26b_interspeech.html) · [Shortcut preprint](https://arxiv.org/abs/2612.07089) · [Kaggle resources](https://www.kaggle.com/docs/notebooks)

## Technical findings

| Stage | Scientific challenge | Decision or verification gate |
| --- | --- | --- |
| S1 | Recent leaderboards often use pretrained weights, added data and distinct protocols. | Use them as context. Make a paired scratch-training claim on fixed manifests. |
| S2 | Paper, repository and project recipe differ. Fixed sinc filters can be mistaken for trainable weights. | Pin repository and check tensors, 297,866 analytical count, initialization lineage, input boundaries and historic score parity. |
| S3 | Label imbalance, shared corpus roots and uncertain rights create weak or inadmissible tests. | Require versioned usable license, English evidence, group identifiers, checksums and feasible storage. Lock a fallback before scoring. |
| S4 | Model might learn bandwidth or repeated padding cues. | Preserve original preprocessing for the comparison. Audit shortcut baselines and matched transformations. |
| S5 | Real-speech errors or unsupported accents can be hidden by pooled scores. | Include fixed-threshold FPR, provenance and paired errors. Use subgroup FPR only with adequate documented speaker counts. |
| S6 | M1 could erase useful branch specialization. Separate branch readout changes the pooling order and vote bias simultaneously. | Treat M1 as a single readout intervention. An optional follow-up can decompose averaging versus change in readout order using development data. |
| S7 | Quota, GPU type, drivers, loader and session persistence are unmeasured. | Measure before main runs. Protect original baseline checkpoint and set common cap and precision before final comparisons. |
| S8 | Flexible thresholds, corpus pooling or selecting the best test seed can create a favorable result by construction. | One independent primary, grouped calibration, paired seed estimates and no post-test selection. |
| S9 | Single-window upload and calibration can mislead a classroom audience. | Show region, uncertainty, score context, frozen benchmark tables and clear eligibility of formats. Check network-off behavior. |

## Existing limitations

No dataset archives or protocol keys were downloaded during this research pass. Data quality, deduplication, effective sample counts, runtime, VRAM and calibration remain unmeasured. The literature review is targeted through 19 December 2026. Mixed or partial synthesis and broad accent performance remain outside the validated claim even after completion. Numeric thresholds are project acceptance choices.

## Alternative approaches

If a full baseline runs slowly, lower the matched budget after a pilot and report the bounded comparison. If the full model cannot complete on available compute after reducing batch size and testing accumulation, record B0 failure and train scratch AASIST-L to preserve a valid AASIST-family demo. If the independent corpus is unavailable, predeclare a clean ASVspoof 5 slice before scoring and describe its limited scope. If the independent comparison is inconclusive or M1 is worse, present the strongest preserved model chosen by the promotion rule and publish the paired outcomes.

## Computational feasibility

Pass for a staged plan on one T4-class device and a laptop CPU, subject to observed pilot gates. Because the 100-epoch upstream recipe and multi-seed program may exceed quota, budget one complete B0–M1 pair, then two replication pairs, then optional ablations. Hold back time for evaluation and the offline demo. Keep compressed corpus bytes out of notebook output and use durable private model storage.

## Recommended decisions

1. **Baseline entry.** Pin source, data rights, decoder, challenge protocol and environment. Verify independent test eligibility and set signed-off manifest versions. Establish artifact and resume contracts.
2. **Baseline completion gate.** Require scratch lineage, loss and score finiteness, a development ROC above chance (AUC >0.5), full score coverage on selection, repeatable scores after reload, resume verified, and a named immutable export in durable storage. Engineering target is development EER ≤15%. Investigate poor performance using development only and document any reduced-budget outcome. A functioning B0 with these checks precedes M1 implementation.
3. **Comparison gate.** Match architecture cells across seeds and settings. Freeze candidate checkpoints, calibration, thresholds, stress manifests and code hash before final scoring. Use seed 7 as the designated demo seed, or the first completed preregistered seed if seed 7 cannot complete. Do not change that choice based on test rank.
4. **Scientific acceptance.** Publish 2019 LA EER/min t-DCF, independent results and uncertainty when available, subset sizes, seed-level deltas, speed and costs. For promotion require all prespecified S8 statistical and guardrail criteria and S9 latency checks. A weak or negative architecture result is academically valid when evaluation is sound and B0 works.
5. **Demo acceptance.** Verify offline WAV/FLAC upload, B0/M1 side-by-side when both available, quality and uncertainty output, timing, separate aggregate metrics and real fixtures. Use the frozen model recommendation and record latency on the laptop.

## Unresolved questions

Which permitted dataset mounts and GPU resources are actually available? Does the preferred independent set have enough identifiable groups for a defensible uncertainty interval? Can enough runs be completed for confirmation? Do calibrated confidence and latency gates pass on the target device? These control downstream claims and stop conditions.

## Stage verdict

**Conditional feasibility pass.** The research plan can proceed to baseline setup and a measured pilot. Verify data rights, manifest isolation, compute and recovery before committing GPU hours. The proposed model has no measured performance. Its implementation follows preservation of the functioning original baseline.

## References

- Jung et al. (2022). AASIST, peer-reviewed ICASSP. [10.1109/ICASSP43922.2022.9747766](https://doi.org/10.1109/ICASSP43922.2022.9747766)
- Liu et al. (2023). ASVspoof 2021, peer-reviewed IEEE/ACM TASLP. [10.1109/TASLP.2023.3285283](https://doi.org/10.1109/TASLP.2023.3285283)
- Wang et al. (2026). ASVspoof 5 evaluation, peer-reviewed IEEE TASLP. [10.1109/TASLPRO.2026.3682962](https://doi.org/10.1109/TASLPRO.2026.3682962)
- Sharma and Wang (2026). VoxENES, peer-reviewed Interspeech. [10.21437/Interspeech.2026-2712](https://www.isca-archive.org/interspeech_2026/sharma26b_interspeech.html)
- Müller et al. (2026). Trivial shortcuts, preprint. [arXiv:2612.07089](https://arxiv.org/abs/2612.07089)
- Kaggle, official platform documentation. [Efficient GPU usage](https://www.kaggle.com/docs/efficient-gpu-usage)
