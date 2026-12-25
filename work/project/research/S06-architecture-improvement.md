# S06 | Architecture improvement


## Research objective

Choose one parameter-neutral modification addressing a concrete failure mechanism and design a matched ablation. Evaluate alternatives by technical fit, evidence strength and student GPU cost.

## Verified literature

Original AASIST ablates heterogeneous attention, the stack node and competitive fusion on ASVspoof 2019 LA. That evidence supports keeping the original fusion as a strong control. SpAArSIST proposes simpler graph pooling and mean stack aggregation in a different SSL-based backend. It is a 2026 preprint. Data-centric work and RawBoost support testing train-time transformations separately. [Jung et al., Table 3](https://mm.kaist.ac.kr/pubs/pdfs/jung22c.pdf#page=4) · [SpAArSIST](https://arxiv.org/abs/2606.11674) · [Combei et al.](https://www.isca-archive.org/interspeech_2025/combei25_interspeech.html) · [RawBoost](https://resourcecenter.ieee.org/conferences/icassp-2022/spsicassp22vid0316)

## Technical findings

**Proposed M1.** Retain the waveform frontend, graph paths, dropout placements and classifier. Replace nodewise maximum of two independently pooled paths with arithmetic averaging of the two branch summary vectors. For each branch b, let r_b = concat(max over time nodes of abs(T_b), mean over time nodes of T_b, max over spectral nodes of abs(S_b), mean over spectral nodes of S_b, master_b). Each r_b has 160 dimensions and uses the existing branch-dropped tensors. Emit the shared final dropout and existing linear layer on (r_1 + r_2)/2. No new trainable values or input features.

**Hypothesis.** Independently learned pools sort by branch-specific scores. Equal rank positions across branches can refer to different source regions. Applying summary functions separately treats each set independently and averages the evidence vectors without a rank-wise pairing, while preserving a peak statistic per branch. This may damp responses that dominate only one path under channel shifts. Branch feature channels remain aligned only through the shared training objective, and averaging can suppress useful complementary signals. This specific fusion has no direct empirical evidence yet.

**Controlled training policy W.** Start with a prespecified label-independent recipe of 70% unchanged, 20% additive synthetic noise, 10% MP3 round trip. Choose white or pink noise equiprobably with target SNR uniformly from 15 to 30 dB relative to a shared active-frame energy rule. MP3 uses one pinned encoder and a fixed 64 kbps mono target. Transform the selected crop for long files or the original short clip before repeat padding, preserve output length via fixed decoder alignment, and log the transformation. Reserve Opus and disjoint noise seeds for stress evaluation. If codec throughput or availability fails before training, use 80% unchanged and 20% noise for every W cell and update the preregistration. No test metrics guide this choice.

## Existing limitations

Speech artifacts can be erased by excessive perturbation, and fixed training codecs can create new shortcuts. Focal hard-example mining can overweight mislabeled or corpus-specific examples. A single augmentation comparison cannot establish which transformation helped. The proposed M1 preserves most activation costs, and distinct branch output values do not guarantee useful ensemble diversity.

## Alternative approaches

- **Smaller graph or a single path.** Reduce quadratic graph cost or deployment complexity. Original ablations support keeping two paths as the first control. Prefer published AASIST-L for a resource fallback.
- **Learned spectral/temporal fusion or additive STFT branch.** Can measure the complementarity suggested by recent spectral work, but adds capacity or data movement. A future run needs a width-matched comparator and input ablation. [ICASSP spectro-temporal aggregation](https://ieeexplore.ieee.org/document/10889337/) · [NDSS magnitude study](https://www.ndss-symposium.org/ndss-paper/rethinking-fake-speech-detection-a-generalized-framework-leveraging-spectrogram-magnitude/)
- **SSL, spectral experts, reconstruction or distillation.** Literature examples use additional weights, objectives or data that complicate a matched scratch comparison. Defer them for this project. [Interspeech spectral experts](https://www.isca-archive.org/interspeech_2026/qiu26_interspeech.html) · [Interspeech reconstruction](https://www.isca-archive.org/interspeech_2026/cheng26_interspeech.html)

## Computational feasibility

M1 uses the same 297,866 trainable scalars as B0 under the released configuration. It replaces nodewise max operations with extra short reductions and one vector mean. Predict little change to total compute given the shared encoder, and measure latency. W's codec CPU cost warrants profiling and possible bounded cache reuse keyed by seed, parent, crop and transformation settings.

## Recommended decisions

Train and verify B0 first, then train M1 clean with the identical budget, seeds, order and loss for the primary architecture comparison. Add B0+W and M1+W as a matched optional factorial pair. If only B0+W fits, treat it as a recipe-only comparison. Record interaction with W only if all four cells exist. Use development data to select one checkpoint per seed and a demo candidate before sealed testing.

## Unresolved questions

Will branch-gradient distribution become more balanced? Does M1 hold up on compressed, short or unseen-generator speech and genuine cross-domain examples? Plot branch and fused feature scale or disagreement from frozen checkpoints without using it to tune on test.

## Stage verdict

Approve M1 as a falsifiable, size-matched hypothesis for S10 consideration. Retain B0 as the working model until its replacement passes preregistered checks.

## References

- Jung et al. (2022). Peer-reviewed ICASSP. [10.1109/ICASSP43922.2022.9747766](https://doi.org/10.1109/ICASSP43922.2022.9747766)
- SpAArSIST (2026). Preprint. [arXiv:2606.11674](https://arxiv.org/abs/2606.11674)
- Combei et al. (2025). Data-centric spoofing detection, peer-reviewed Interspeech. [ISCA record](https://www.isca-archive.org/interspeech_2025/combei25_interspeech.html)
- Tak et al. (2022). RawBoost, peer-reviewed ICASSP. [IEEE resource](https://resourcecenter.ieee.org/conferences/icassp-2022/spsicassp22vid0316)
- Borodin et al. (2026). AASIST4, December preprint. [arXiv:2612.23279](https://arxiv.org/abs/2612.23279)
