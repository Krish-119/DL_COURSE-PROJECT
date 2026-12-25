#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")/project"
export PYTHONPATH=/var/tmp/audio-lab-runtime/torch:/var/tmp/audio-lab-runtime/science
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
archive=$1
if [[ "$archive" != /* ]]; then
    archive="$(pwd)/../$archive"
fi
python3 - "$archive" <<'PY'
from pathlib import Path
from zipfile import ZipFile
import hashlib
import json
import sys

zip_path = Path(sys.argv[1])
output = Path("../matched-m1").resolve()
with ZipFile(zip_path) as archive:
    expected = {"comparison.json"}
    for arm in ("clean", "codec"):
        expected.update(f"{arm}/{name}" for name in ("settings.json", "best.json", "calibration.json", "cal-scores.csv"))
        expected.update(f"{arm}/epoch-{i:03d}/metadata.json" for i in range(1, 7))
        best = json.loads(archive.read(f"{arm}/best.json"))
        epoch = best["epoch"]
        if type(epoch) is not int or not 1 <= epoch <= 6 or best["artifact"] != f"epoch-{epoch:03d}":
            raise ValueError(f"Unexpected selected epoch for {arm}")
        expected.update(f"{arm}/{best['artifact']}/{name}" for name in ("weights.pt", "select-scores.csv"))
    if len(archive.namelist()) != len(expected) or set(archive.namelist()) != expected or archive.testzip() is not None:
        raise ValueError("Training export differs from expected ZIP layout")
    output.mkdir(exist_ok=False)
    archive.extractall(output)

receipt = json.loads(Path("../asv5-audio-verified.json").read_text())
assert hashlib.sha256(Path("../asv5-matched-trials.csv").read_bytes()).hexdigest() == receipt["manifest_sha256"]
for name, digest in receipt["audio_sha256"].items():
    assert hashlib.sha256((Path("../asv5-matched-audio") / name).read_bytes()).hexdigest() == digest, name
print("Validated Kaggle ZIP and all held-out audio hashes", flush=True)
PY
args=(--training ../matched-m1 --manifest ../asv5-matched-trials.csv --freeze ../codec-asv5-freeze.json)
python3 -u -m v3.training.compare_external freeze "${args[@]}"
python3 -u -m v3.training.compare_external score "${args[@]}" --data ../asv5-matched-audio --out v3/results/codec-asv5
cp ../asv5-matched-trials.csv ../codec-asv5-freeze.json v3/results/codec-asv5/
