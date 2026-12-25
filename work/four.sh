set -eu
cd work/project
export PYTHONPATH=/var/tmp/audio-lab-runtime/torch:/var/tmp/audio-lab-runtime/science OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
python3 - <<'PY'
import hashlib,json,pathlib
p=pathlib.Path('..')
r=json.loads((p/'asv5-audio-verified.json').read_text())
assert hashlib.sha256((p/'asv5-matched-trials.csv').read_bytes()).hexdigest()==r['manifest_sha256']
assert len(r['audio_sha256'])==128
for n,h in r['audio_sha256'].items(): assert hashlib.sha256((p/'asv5-matched-audio'/n).read_bytes()).hexdigest()==h
PY
args=(--manifest ../asv5-matched-trials.csv --freeze ../asv5-four.json --name 'ASVspoof 5 ? Live models' --provenance 'Track 1 evaluation subset. Same 128 clips and 64 speakers as the Clean and Codec M1 study. All four modes use a fixed zero margin. Results are exploratory.')
python3 -m v3.evaluate freeze "${args[@]}"
python3 -u -m v3.evaluate score "${args[@]}" --data ../asv5-matched-audio --out v3/results/asv5-four
cp ../asv5-four.json ../asv5-matched-trials.csv v3/results/asv5-four/
