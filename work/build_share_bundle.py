from pathlib import Path, PurePosixPath
from zipfile import ZIP_DEFLATED, ZipFile


workspace = Path(__file__).resolve().parents[1]
outputs = workspace / "outputs"
root = "Audio-Deepfake-Lab"
target = outputs / f"{root}-Share.zip"
staging = workspace / "work" / target.name

demo_audio = (
    "human voice.wav",
    "Deep-Learning-Lab-AI-Demo.wav",
    "AI-Voice-David.wav",
    "AI-Voice-Ravi.wav",
    "AI-Voice-Heera.wav",
)
quick_start = """# Audio Deepfake Lab

Extract this ZIP and open [START-V3.md](START-V3.md) for setup and launch instructions. Setup installs the Python dependencies. After launch, open [Experiments](http://127.0.0.1:8765/#experiments) to see the ASVspoof 5 results and curves, or [Audio Analysis](http://127.0.0.1:8765/#analysis) to try your own recording.

- [ASVspoof 5 model comparison](v3/results/asv5-four/RESULTS.md) shows all six modes at a common cutoff. Open Audio Analysis for live B0, M1 and M2 predictions.
- [Calibrated ASVspoof 5 report](v3/results/codec-asv5/RESULTS.md) contains precision, recall, F1 and confusion counts for clean and codec M1.
- [MLAAD-tiny pilot report](v3/results/mlaad-pilot/RESULTS.md) compares B0, M1, M1 with three windows and M2. The screenshot in `docs/` shows the ASVspoof 5 comparison.
- `matched-m1/` contains the selected clean and codec checkpoints, six epoch logs per model and calibration scores. `notebooks/` contains the Colab replay and the Kaggle training notebook.
- `demo-audio/` contains the supplied human recording in WAV format and four Microsoft text-to-speech samples. Upload them one at a time in Audio Analysis.

The benchmark manifests and scores are included. The benchmark recordings are available separately from their publishers as described in [DATASETS.md](DATASETS.md).
"""

with ZipFile(outputs / f"{root}.zip") as project, ZipFile(
    outputs / "M1-Clean-vs-Codec-Results.zip"
) as training:
    for name in training.namelist():
        assert project.read(f"matched-m1/{name}") == training.read(name), name
    standalone = {
        "ASVspoof5-Frozen-Pilot.csv": "ASVspoof5-Frozen-Pilot.csv",
        "Codec-ASVspoof5-Results.md": "v3/results/codec-asv5/RESULTS.md",
        "Pilot-Results.md": "v3/results/mlaad-pilot/RESULTS.md",
        "M1-Clean-vs-Codec-Kaggle.ipynb": "notebooks/M1-Clean-vs-Codec-Kaggle.ipynb",
    }
    for filename, entry in standalone.items():
        assert (outputs / filename).read_bytes() == project.read(entry), filename

    with ZipFile(staging, "w", ZIP_DEFLATED, compresslevel=5) as share:
        for item in project.infolist():
            path = PurePosixPath(item.filename)
            assert not path.is_absolute() and ".." not in path.parts
            share.writestr(f"{root}/{path}", project.read(item))
        share.writestr(f"{root}/README.md", quick_start)
        share.write(outputs / "Experiments.png", f"{root}/docs/ASVspoof5-Experiments.png")
        for name in demo_audio:
            share.write(outputs / name, f"{root}/demo-audio/{name}")

    with ZipFile(staging) as share:
        assert share.testzip() is None
        assert len(share.namelist()) == len(set(share.namelist())) == len(project.namelist()) + 7
        assert {PurePosixPath(name).parts[0] for name in share.namelist()} == {root}
        assert {name for name in share.namelist() if name.endswith(".wav")} == {
            f"{root}/demo-audio/{name}" for name in demo_audio
        }
        for name in demo_audio:
            assert share.read(f"{root}/demo-audio/{name}") == (outputs / name).read_bytes()

staging.replace(target)
print(f"Verified {target.name} ({target.stat().st_size:,} bytes)")
