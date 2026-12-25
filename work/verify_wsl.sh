#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")/project"
export PYTHONPATH=/var/tmp/audio-lab-runtime/torch:/var/tmp/audio-lab-runtime/science
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
python3 -m pytest -q tests/test_v3_windows.py tests/test_evaluate.py tests/test_model_and_data.py tests/test_inference.py
python3 -m v3.training.smoke --out v3/results/training-smoke.json
