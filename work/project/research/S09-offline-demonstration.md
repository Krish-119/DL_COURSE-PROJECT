# S09 | Offline deployment and demonstration


## Research objective

Design a laptop demonstration that accepts audio files, compares two verified scratch-trained detectors, displays uncertainty and latency, and keeps prediction outputs separate from benchmark results.

## Verified literature

ASVspoof 5 reports a discrimination and calibration gap across challenge scores. Interspeech 2026 documents fixed-length input as a constraint for spoofing detection. Local execution uses Streamlit's uploader and PyTorch's explicit inference mode and weight state loading. [ASVspoof 5 evaluation](https://arxiv.org/html/2601.03944v3) · [Duration-aware self-attention](https://www.isca-archive.org/interspeech_2026/tu26_interspeech.html) · [Streamlit upload](https://docs.streamlit.io/develop/api-reference/widgets/st.file_uploader) · [PyTorch inference](https://docs.pytorch.org/docs/stable/generated/torch.autograd.grad_mode.inference_mode.html)

## Technical findings

**Local flow.** A localhost-only Streamlit page accepts one WAV or FLAC clip, with maximum 20 MiB and 60 seconds. Check container, decoded frames, finite values, channel count (mono/stereo) and sample rate before running inference. Decode with a pinned local library, average stereo channels and use a pinned anti-aliasing resampler to mono 16 kHz. Use the first 64,600 samples or repeat-pad short files after quality checks. Display the analyzed start/end interval and whether a repeat was required. Optional MP3 support is conditional on a verified local decoder and a validation pass. Decoding runs locally, no microphone path is needed, and the app keeps audio in bounded session memory.

**Output layout.** Show an upload control and the inspected region. Display the original and modified models in adjacent panels with artifact IDs, one of Likely human speech / Likely AI-generated speech / Uncertain, probability only where supported, and measured times. If the modified model is missing, show its state and keep B0 usable. Use a separate benchmark tab loading immutable summaries with dataset, split, model revision, sample counts, metric units and confidence intervals. Scores from a single upload never change benchmark results.

**Uncertainty.** On the pre-padding analyzed clip, compute 20 ms non-overlapping RMS frames. For a proposed signal gate, mark insufficient activity when frames above max(−50 dBFS, peak frame RMS minus 35 dB) total under 1 s. This tests audible energy and is evaluated on calibration and documented demo fixtures. Once frozen, it applies equally to both models. Valid calibration uses an illustrative uncertainty band 0.35 < P(AI) < 0.65 under the declared 50:50 reference prior, with probability endpoints using their corresponding class. Use grouped calibration cross-predictions to decide whether to enable probabilities (positive finite slope, equal-prior Brier below 0.25 and 10-bin equal-prior ECE ≤0.10 as provisional acceptance gates). Evaluate and report label coverage and selective error. If calibration is inadequate, hide probability and use a development-only raw margin band around the frozen binary threshold. One option is the 10th percentile of absolute signed distance from the threshold on grouped calibration input. Mark separately when B0 and M1 disagree. These operating choices need validation and do not certify provenance.

**Model package.** Export weights-only state dict, metadata JSON with variant, architecture source hash, allowed format, training configuration fingerprint, sample rate, crop, class index, metric and calibration artifact digests. Verify startup SHA-256 and schema, instantiate model locally, load state dict strictly on CPU, call eval and inference mode. Pin Python, PyTorch CPU and decoder dependencies. Prepare an offline wheel cache or equivalent documented installation bundle ahead of the demonstration. [PyTorch serialization](https://docs.pytorch.org/docs/stable/notes/serialization) · [Saving and loading models](https://docs.pytorch.org/tutorials/beginner/saving_loading_models.html)

## Existing limitations

An initial 4.04 s window can miss late or localized synthesis. Unsupported, silence-heavy or non-English inputs may score unreliably. The energy rule will accept some music or noise and may reject quiet speech. A calibrated posterior from a curated split is a reference-domain estimate and can shift substantially for arbitrary uploads.

## Alternative approaches

Use a CLI as the CPU fallback for file analysis and compare through saved outputs. Optionally test start, center and end windows with mean raw margin. Calibrate that aggregate separately and report coverage, accuracy and speed. A native desktop wrapper adds distribution costs with limited benefit for a classroom demo.

## Computational feasibility

Use two verified FP32 CPU states loaded once and score on demand. Plan a user-experience target of p95 ≤2.0 s per warm single-model end-to-end prediction for a 4 s WAV on the demo laptop. M1 should also stay within 20% of B0 warm p95 for promotion. These are acceptance targets. Measure at least 30 warm timings, five cold starts, report CPU model/threads and separately time decoding, inference and dual-model request. Profile 1/4/15/60 s accepted inputs and record RSS.

## Recommended decisions

Show the stable B0 and experimental M1 even if they disagree, then label which model earned the deployment recommendation. Verify airplane-mode operation, zero network dependencies, valid mono/stereo playback, deterministic repeated results, clean missing-model handling, malformed files, short clips and low signal. Use licensed or consented demonstration samples with known labels and remove fixtures from benchmark scoring.

## Unresolved questions

Can the actual laptop meet the latency target? Does the energy gate reject too many valid quiet clips? Is local decoding reproducible across Windows and Kaggle? What is the measured coverage of the uncertainty band on held-out corpora?

## Stage verdict

The upload-only demo is buildable with CPU inference and authenticated local artifacts. It can demonstrate the detector and its uncertainty, with broader claims limited to reported benchmarks and scope.

## References

- Wang et al. (2026). ASVspoof 5 evaluation, peer-reviewed IEEE TASLP. [10.1109/TASLPRO.2026.3682962](https://doi.org/10.1109/TASLPRO.2026.3682962)
- Tu et al. (2026). Duration-aware attention, peer-reviewed Interspeech. [ISCA paper](https://www.isca-archive.org/interspeech_2026/tu26_interspeech.pdf)
- Streamlit. [Uploader API](https://docs.streamlit.io/develop/api-reference/widgets/st.file_uploader) · [Local configuration](https://docs.streamlit.io/develop/api-reference/configuration/config.toml)
- PyTorch. [Serialization](https://docs.pytorch.org/docs/stable/notes/serialization) · [Inference mode](https://docs.pytorch.org/docs/stable/generated/torch.autograd.grad_mode.inference_mode.html)
