# V2 offline demo

On this Windows machine, double-click **launch-demo.cmd** in this directory. The launcher reuses the repository's bundled Python 3.13 x64 packages and opens the default browser at http://127.0.0.1:8765. Keep the console open while using the demo. Press Ctrl+C in that console to stop it.

From the project root, run the launcher with a port argument to start without opening a browser. This also provides a fallback when the default port is already occupied.

```powershell
.\v2\launch-demo.cmd --port 8766
```

If the bundled runtime is absent, create a dedicated environment from a Windows x64 Python 3.13 installation. Installation needs package access or a prepopulated wheelhouse. Once installed, the demo runs offline.

```powershell
py -3.13 -m venv v2\.venv
.\v2\.venv\Scripts\python.exe -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.11.0
.\v2\.venv\Scripts\python.exe -m pip install -r v2\requirements.txt
.\v2\launch-demo.cmd
```

Keep `detector/`, both `checkpoints/` bundles, `output/benchmarks/`, and `v2/` in the same extracted project. The V2 application reads the existing B0 and M1 weights and saved evaluation artifacts. M2 appears as pending until it has a trained, independently evaluated checkpoint and deployment support.

The demo accepts WAV, FLAC and MP3 files up to 20 MiB and 60 seconds. It accepts mono or stereo at 8–192 kHz. Playback uses the browser's local audio decoder. Both detectors analyze the first 64,600 samples after mono conversion and resampling to 16 kHz, repeating short clips to fill the input. A full-clip waveform and spectrogram provide context, and the analysis overlay identifies the model window. The active-signal check is based on energy and can return Uncertain for silent or short clips. A displayed score is a model logit margin. The API does not treat development-domain calibration as confidence on arbitrary uploads.

## Verification

Run this from the project root with the bundled runtime. With a dedicated environment, run its Python interpreter instead.

```powershell
$env:PYTHONPATH = "$PWD\runtime\packages"
python -m v2.smoke_test
```

The smoke test starts the Windows launcher on a temporary loopback port, checks the benchmark and graph routes, tests WAV/FLAC/MP3 analysis with both checkpoints, and checks invalid files and silence. It uses a local In-the-Wild audio file when available and generates a tone otherwise.
