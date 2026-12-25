# V2 frontend

Audio Forensics Lab is the static interface in v2/web. Start it with v2\launch-demo.cmd and open the loopback URL printed by the launcher. The frontend uses native HTML, CSS and JavaScript so the bundled launcher needs neither a JavaScript build toolchain nor a package registry. The system font stack starts with Inter if installed and falls back to Segoe UI on Windows.

| Section | Behavior |
| --- | --- |
| Overview | Saved historical EER, training status and parameter counts |
| Audio Analysis | WAV, FLAC and MP3 upload, browser playback, waveform, spectrogram, inference results and analyzed intervals |
| Model Comparison | Same-file B0/M1 decisions, checkpoint status and historical generalization summary |
| Dataset Benchmarks | Artifact-backed dataset selection and test statistics |
| Research Analytics | Dataset and model selectors with saved decision, calibration, ranking and training plots |
| Model Architecture | Pointer-controlled CSS perspective with keyboard-selectable inference stages |
| Demo Mode | B0 decision and expandable shared analysis details |

The page loads all statistics and plot paths from GET /api/benchmarks. It submits the file as the raw body of POST /api/analyze with a filename parameter. Audio playback uses a browser-local object URL. Visualizations use the locally returned audio features and mark the actual analyzed interval. Reference probabilities are identified with the applicable ASVspoof calibration context. The M2 panels reflect pending checkpoint evaluation.

The frontend serves all resources from the local runtime. System fonts, visible keyboard focus and reduced-motion support are built in.

## Checks

- node --check v2/web/app.js

- Chrome smoke test passed at desktop width 1366 px and mobile width 390 px. It used the Windows launcher on loopback port 8795 with every non-loopback request blocked. Checks covered the saved overview metrics, dataset switching, a live ROC image, model switching, architecture controls, unsupported extensions, corrupt WAV rejection, valid WAV playback, B0/M1 prediction, M2 pending status, waveform and spectrogram, Demo Mode and absence of page errors or horizontal overflow.
- The generated two-second sine-wave fixture exercised the full inference path. On that run B0 took 412.4 ms, M1 308.2 ms and total analysis took 739.0 ms. The backend reported an analyzed interval of 0–2 s. The fixture has no human or synthetic speech ground-truth label.
- Reproduce from the repository root with node HANDOFF_V2/frontend-smoke.cjs after making Playwright available to Node. The script launches the installed Windows Chrome executable at C:\Program Files\Google\Chrome\Application\chrome.exe. For this run, NODE_PATH pointed to the installed Playwright MCP node_modules directory.
- Browser smoke coverage uses WAV. Format support for FLAC and MP3 follows the backend decoder and installed browser playback codecs.
