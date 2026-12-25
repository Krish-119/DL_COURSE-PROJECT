# S04 | Signal processing research


## Research objective

Choose representations for the fixed baseline, a controlled secondary feature probe and diagnostics. Evaluate invariance, signal loss and computation under 16 kHz mono input.

## Verified literature

ASVspoof 2021 released LFCC, CQCC and waveform baselines. A 2026 NDSS paper motivates magnitude texture, and 2026 Interspeech work evaluates magnitude plus phase with pretrained WavLM. Its finding motivates a phase hypothesis under those conditions. The December 2026 shortcut audit is a preprint and motivates explicit confound measurement. [ASVspoof baselines](https://github.com/asvspoof-challenge/2021) · [Liu et al.](https://www.ndss-symposium.org/ndss-paper/rethinking-fake-speech-detection-a-generalized-framework-leveraging-spectrogram-magnitude/) · [Qiu et al.](https://www.isca-archive.org/interspeech_2026/qiu26_interspeech.html) · [Shortcut preprint](https://arxiv.org/abs/2612.07089)

## Technical findings

| Representation | Information and limitation | Project role |
| --- | --- | --- |
| Raw waveform | Preserves acquisition bandwidth, sign, fine timing and phase before the network. Sensitive to resampling, alignment and channel. AASIST filters then rectifies early. | Primary input for B0 and M1. |
| Log STFT power | Windowed Fourier magnitude retains linear-bin harmonic and transient textures. Loses phase and makes a fixed time/frequency tradeoff. | Optional inexpensive feature CNN. |
| LFCC | DCT of logged linear filterbank energies. Even filter spacing provides greater relative coverage of high frequencies than mel spacing. Truncation compresses local texture. | Fixed-feature comparator if time permits. |
| MFCC | DCT of logged mel filterbank energies. Coarse spectral-envelope features can support compact learning. High-frequency detail is compressed and top coefficients are discarded. | Diagnostic comparison under matched CNN capacity. |
| CQT / CQCC | A constant center-frequency to bandwidth ratio yields finer low-frequency resolution with longer windows. CQCC adds uniform frequency resampling and cepstral compression to CQT log power. | Defer full runs. Valuable if low-band discrimination becomes the follow-up hypothesis. |
| Complex phase | Use wrapped temporal phase deviation or adjacent-bin phase differences as sin/cos pairs. Raw phase is sensitive to time origin and low-power bins. | Optional follow-up with magnitude-only and capacity-matched controls. |
| Temporal summaries | Energy contour, silence ratio, envelope dynamics, repetition and voicing characterize context. Depend on duration, alignment, genre and speaker. | Confound diagnostics. The demo uses an energy-based low-signal gate. |

[SciPy STFT](https://docs.scipy.org/doc/scipy/tutorial/signal.html) · [librosa CQT](https://librosa.org/doc/main/generated/librosa.cqt.html) · [ASVspoof feature baselines](https://www.isca-archive.org/asvspoof_2021/yamagishi21_asvspoof.pdf#page=4)

For a real signal x, X(t,k) is the DFT of x around frame t multiplied by a Hann window. For the proposed magnitude probe use 400-sample window, hop 160, FFT 512, center=False, and log(max(abs(X)^2, 1e-8)). At 16 kHz this is a 25 ms window, 10 ms hop and 31.25 Hz bin spacing. The 512-sample framing yields 401 frames of 257 bins for 64,600 samples with torch's noncentered convention. Publish the window convention. Fit normalization for the probe on training only. Compare with linear or mel filterbank energies and the same number of DCT coefficients when probing LFCC/MFCC.

A useful phase control computes the wrapped phase step from X(t,k) times the conjugate of X(t-1,k), removing the expected bin-center advance of 2πkH/N. Report results with a common power mask. An undefined phase estimate in near-zero bins must not become a label-dependent missing-value signal. Keep the same train/dev samples, parameters and augmentation across the phase comparison. [Qiu et al., Interspeech 2026](https://www.isca-archive.org/interspeech_2026/qiu26_interspeech.pdf#page=2)

## Existing limitations

A 16 kHz model cannot access frequencies above 8 kHz. Upsampling telephone speech does not restore removed bands. The original repeat padding can turn source duration into a periodicity cue. Noise suppression, loudness normalization, clipping, and codecs all change genuine signals. An observed spectral difference in one corpus can reflect acquisition and preprocessing.

## Alternative approaches

Multi-resolution STFT captures a range of temporal scales at higher activation and feature costs. Layered magnitude models can encode richer texture, while a tiny LFCC classifier tests whether the benchmark is accessible to simpler fixed features. Either adds a separate model comparison and cannot establish which feature helps the original graph design without controls.

## Computational feasibility

The specified STFT power array uses about 0.39 MiB in FP32 per crop, before CNN activations. Cache only after measuring decode or transform bottlenecks. A second feature stream must share the same time crop and channel transform. Phase, CQT and multi-resolution probes are optional because they add comparison runs and I/O.

## Recommended decisions

Keep the waveform frontend faithful. Preserve original archive audio and log native sample rate, channels, peak, clipping, duration and silence estimates. Resample with a pinned anti-aliasing method for uploads. Audit duration/silence/loudness using train-fitted, lightweight metadata models and matched evaluation slices. Exclude container metadata from detector inputs.

## Unresolved questions

Does a low-frequency cutoff account for observed failures? Are phase effects still detectable after commodity compression? How much of the detector margin disappears with duration matching and symmetrical transformations? Answer on the prespecified evaluation plan.

## Stage verdict

Retain raw-waveform AASIST for the primary question. Carry log STFT and LFCC forward as optional compact controls and defer phase fusion until the main comparison is complete.

## References

- Jung et al. (2022). AASIST, peer-reviewed ICASSP. [10.1109/ICASSP43922.2022.9747766](https://doi.org/10.1109/ICASSP43922.2022.9747766)
- Yamagishi et al. (2021). Challenge systems and features, ASVspoof workshop proceedings. [Paper](https://www.isca-archive.org/asvspoof_2021/yamagishi21_asvspoof.pdf)
- Liu et al. (2026). Magnitude representation, peer-reviewed NDSS. [10.14722/ndss.2026.231024](https://www.ndss-symposium.org/ndss-paper/rethinking-fake-speech-detection-a-generalized-framework-leveraging-spectrogram-magnitude/)
- Qiu et al. (2026). Spectral Experts, peer-reviewed Interspeech. [ISCA record](https://www.isca-archive.org/interspeech_2026/qiu26_interspeech.html)
- Right for the Wrong Reasons (2026). Preprint. [arXiv:2612.07089](https://arxiv.org/abs/2612.07089)
