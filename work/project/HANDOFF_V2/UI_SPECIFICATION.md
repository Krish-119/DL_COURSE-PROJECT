# UI Specification V2 (`v2/web`)

Owner: peer frontend agent (`v2/web/`). Detailed implementation notes belong in `HANDOFF_V2/frontend.md` and `HANDOFF_V2/backend.md`. This spec captures the required contract from `BRIEF.txt` so handoff documentation is complete.

## Visual & Technical Requirements
- Clean **light theme**, restrained blue, charcoal, and teal accents.
- Professional typography (`Inter` or `Poppins` with offline system fallback).
- No generic purple gradients or excessive animation.
- Responsive laptop and desktop layouts.
- **Strictly offline** after local installation (zero external CDN or API calls required for inference or benchmark display).

## Required 7 Views (`v2/web/index.html`)
1. **Overview Dashboard** (`#overview`) — verified benchmark results, model versions (`B0`, `M1`, `M2`), training status (`M2: pending verification`), and concise research contribution summary.
2. **Audio Analysis** (`#analysis`) — drag-and-drop WAV/FLAC/supported MP3 upload, playback, waveform & spectrogram visualization, one-click analysis, Likely Human / Likely AI-generated / Uncertain verdict, calibrated confidence where valid, inference latency, and analyzed window (`64,600` samples = `4.0375 s`).
3. **Model Comparison** (`#comparison`) — side-by-side B0, M1, and M2 predictions (mark M2 pending until weights exist) with benchmark-level winner explanation.
4. **Dataset Benchmarks** (`#benchmarks`) — dataset selector (`ASVspoof 2019 LA Eval [historical]`, `In-the-Wild 1,200 [historical]`, `ASVspoof 5 [reserved]`), trial counts, EER, accuracy, F1, minDCF, FPR, FNR, ECE.
5. **Research Analytics** (`#analytics`) — confusion matrices, ROC curves, training loss curves, generalization comparisons, and V1 empirical failure analysis.
6. **Model Architecture** (`#architecture`) — interactive visualization of audio preprocessing, sinc-conv/encoder, graph attention, branch fusion/gating (`B0` max vs `M1` mean vs `M2` learned convex gate), and classifier.
7. **Demo Mode** (`#demo`) — simplified single-flow presentation screen: Upload audio → Analyze → View result, with expandable technical details.

## Data Integrity Rule
- All numbers and plots must come strictly from saved experiment artifacts (`output/benchmarks/`, `HANDOFF_V2/RESULTS.json`, `v2/research/failure_analysis_summary.json`). Never display hardcoded or placeholder scores as measured results.
