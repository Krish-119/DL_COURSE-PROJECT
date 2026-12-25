# V2 offline backend verification

Run `v2\launch-demo.cmd` from the Windows project or open it in Explorer. The default address is `http://127.0.0.1:8765`. For installation and smoke testing, see `v2/README.md`.

The standard-library HTTP server binds loopback. NumPy, SoundFile and SciPy decode and visualize the upload. Existing detector code creates the model input and checks both checkpoint digests before strict CPU loading. Uploads are processed in memory. The frontend and graphs are served from the local project.

## Test results

The smoke test ran from the Windows launcher using Python 3.13.2, SoundFile 0.14.0, SciPy 1.17.1 and Torch 2.11.0+cu128 on CPU with four Torch threads. It used the local In-the-Wild speech file `10516.wav` and uploaded WAV, FLAC and MP3 encodings of that clip. Both detectors ran for each encoding and WAV/FLAC scores agreed within the test tolerance. The test verified 71,237 and 1,200 report trials, all 21 saved plot files, fallback to Uncertain on silence, and rejection of malformed, unsupported and empty uploads.

The verified run measured median model-only latency of 291.5 ms for B0 and 275.4 ms for M1. Median analysis time including both models, preprocessing and visualization was 576.5 ms. This is a three-request local smoke sample. The earlier 30-run model-only timing artifact is `output/checkpoint-verification.json`. The smoke sample does not measure classification accuracy or browser rendering.

## Operational choices

Both deployed models analyze the first 4.0375 seconds at most. Short clips are repeat-padded for the model and the reported region accounts for original audio only. The raw AI logit margin is exposed. Supported calibration weights may yield an optional balanced-prior reference probability fitted on ASVspoof 2019 LA development audio. The API leaves upload confidence unspecified because there is no validated calibration for unrestricted audio. M2 is pending.

The bundles contain selected B0 and M1 checkpoints and local evidence. They require Python dependencies obtained separately, either from the installed runtime on this machine or the installation steps in `v2/README.md`. Datasets, browser state, raw logs, and the workstation's large vendored runtime are excluded.

Rebuild and check both ZIPs from the repository root after the handoff documents and frontend have landed.

```powershell
$env:PYTHONPATH = "$PWD\runtime\packages"
python -m v2.verify_release --smoke-extracted
```
