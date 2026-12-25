#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")/project"
export PYTHONPATH=/var/tmp/audio-lab-runtime/torch:/var/tmp/audio-lab-runtime/science
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
exec python3 -u -m v2.server --port 8765
