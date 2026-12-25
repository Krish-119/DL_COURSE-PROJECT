#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")/project"
export PYTHONPATH=/tmp/dl-astra/torch:/tmp/dl-astra/science
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
config=(--manifest ../mlaad-pilot.csv --freeze ../mlaad-frozen-before-scoring.json
    --name 'MLAAD-tiny English pilot'
    --provenance 'Pinned MLAAD-tiny English pilot. 64 distinct matched prompts and 64 generator categories. Balanced convenience sample with unknown speaker overlap. Genuine M-AILABS, spoof MLAAD. Intervals cluster by prompt only.')
python3 -m v3.evaluate freeze "${config[@]}"
python3 -u -m v3.evaluate score "${config[@]}" --data ../mlaad-audio --out v3/results/mlaad-pilot
cp ../mlaad-pilot.csv ../mlaad-frozen-before-scoring.json v3/results/mlaad-pilot/
