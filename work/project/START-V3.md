# Audio Deepfake Lab

Open **Audio Analysis** and upload a WAV, FLAC or compatible MP3. B0, M1 and M2 each give a decision. M2 uses its epoch 6 checkpoint and a fixed raw score cutoff of zero. It has no calibrated probability. Insufficient active signal gives an uncertain result. Demo Mode leads with B0 and shows all three under Technical details.

**Experiments** opens the [ASVspoof 5 comparison](v3/results/asv5-four/RESULTS.md) with M2 selected. Choose a model to see the confusion matrix, class metrics, ROC and precision-recall curves. Scroll down for training loss and development EER. All six modes use the same zero cutoff for this comparison. Live B0 and M1 use calibration and can give different decisions.

Use the dataset menu for the clean-versus-codec ASVspoof 5 pilot, per-model classification reports, and matched training curves. The dataset menu also includes the MLAAD-tiny pilot, the archived development split, the ASVspoof 2019 LA test and the In-the-Wild audit. Use **Audio Analysis** for a single upload and enable the M1 multi-window preview to see the raw score for each analyzed region.

## Run locally

Extract the bundle. From the extracted root on Linux or WSL, with Python and its `venv` support available, run:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r v3/requirements-app.txt
python -m v2.server
```

Open `http://127.0.0.1:8765/#experiments`. Once installed, the app reads local checkpoints and reports. The scored audio itself stays with its publisher and is acquired only for a replay. On Windows with a Python environment that can load the required native libraries, the equivalent launch is `python -m v2.server`. This package was scored and served under Ubuntu on WSL with PyTorch 2.16.0 CPU.

## Reproduce the notebook and training

Open `notebooks/Deepfake-Experiments-Colab.ipynb` in Colab. The notebook reads the supplied epoch logs and scores to regenerate the training charts and classification report. Its optional CPU replay downloads the exact pilot IDs and repeats inference. Its optional GPU cell runs matched scratch M1 clean and G.711 codec arms on your own ASVspoof 2019 LA audio. The project keeps full settings, epoch logs, resumable optimizer state, calibration and selected weights in separate run directories. The two full new training arms require access to the corpus and a CUDA runtime.

```bash
python -m v3.training.smoke --out smoke.json
python -m v3.training.run --data /path/to/LA --out /path/to/matched-m1
```

To resume, repeat the training command with the same output directory, code, dataset and GPU environment. Use the same `--workers` and dependency versions for both runs. The seed and manifests match. Both arms use a new matched shuffle schedule and therefore form a new comparison with each other.

### Matched codec run on Kaggle and final evaluation

The self-contained `notebooks/M1-Clean-vs-Codec-Kaggle.ipynb` runs both six-epoch jobs in one private GPU notebook with `awsaf49/asvpoof-2019-dataset` attached. It exports `M1-Clean-vs-Codec-Results.zip` after both models calibrate. The completed project bundle includes those selected checkpoints, epoch logs and calibration score tables in `matched-m1/`. [Final pilot results](v3/results/codec-asv5/RESULTS.md)

The separate frozen ASVspoof 5 pilot uses 128 trials from 64 speaker groups. It uses balanced class counts and one genuine and one spoof trial per speaker. Scoring locks the checkpoint hashes and per-model thresholds chosen for a 5% genuine false-flag target on the prior calibration split. The primary metric is the change in macro F1 for codec minus clean. The paired interval resamples speakers.

```bash
python -m v3.asv5_pilot ASVspoof5-Frozen-Pilot.csv --download-to asv5-audio
args=(--training matched-m1 --manifest ASVspoof5-Frozen-Pilot.csv --freeze codec-asv5-freeze.json)
python -m v3.training.compare_external freeze "${args[@]}"
python -m v3.training.compare_external score "${args[@]}" --data asv5-audio --out codec-asv5-replay
python -m v2.server --codec-evaluation codec-asv5-replay
```

The completed ASVspoof 5 report appears in the **Experiments** dataset menu alongside the MLAAD pilot. It includes the two training curves, class metrics, confusion counts, ROC and precision–recall curves. The ASVspoof 5 result is a subset pilot. [Data and Track 1 provenance](https://huggingface.co/datasets/SpeechAntiSpoofingBenchmarks/ASVspoof5)

## Test another labeled dataset

Use a CSV with `path,label,trial_id,speaker,generator,split,group_id`. Paths are relative to the audio root. Use labels `0` for spoof and `1` for bona fide, and write `test` in every row. Use distinct trial IDs and files. Only populate `group_id` with the unit that should be resampled together, such as a speaker or a source utterance. Keep the candidate selection and operating rule fixed before scoring.

```bash
args=(--manifest trials.csv --freeze external-freeze.json --name 'New speech corpus' \
      --provenance 'Provenance, selection procedure, and grouping unit')
python -m v3.evaluate freeze "${args[@]}"
python -m v3.evaluate score "${args[@]}" --data /path/to/audio --out external-report
python -m v2.server --evaluation external-report
```

The evaluator records scores, crop offsets, hashes, class counts, ROC and PR curves, confusion counts, precision, recall and F1, and CPU p50/p95. It stops before reporting metrics if a trial cannot be decoded. Single uploads have raw scores and no ground-truth metrics. Pilot precision and F1 use the balanced sample and the declared zero-margin rule. Archived B0/M1 operating points are reported separately.

See [Architecture review](v3/ARCHITECTURE-REVIEW.md) and [Pilot results](v3/results/mlaad-pilot/RESULTS.md). The source data for the pilot is licensed for non-commercial research. [MLAAD-tiny data card](https://huggingface.co/datasets/mueller91/MLAAD-tiny)
