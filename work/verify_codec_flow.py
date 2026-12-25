"""Exercise the codec report contract with a disposable synthetic fixture."""

import csv
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import mkdtemp

import numpy as np
import soundfile as sf

from tools.score_checkpoints import sha256
from v3.training.run import HASHES
from v2.server import Demo

root = Path.cwd()
fixture = Path(mkdtemp(prefix="codec-flow-", dir=root.parent))
weights = root / "checkpoints/M1/weights.pt"
cal = root / "output/benchmarks/official-asvspoof2019/cal-scores/M1-scores.csv"
for arm in ("clean", "codec"):
    target = fixture / arm
    target.mkdir()
    cfg = dict(arm=arm, variant="M1", epochs=6, manifests=HASHES,
               transform="identity" if arm == "clean" else "16k-8k-G711-mulaw-16k",
               train_transform_probability=0 if arm == "clean" else 0.5)
    (target / "settings.json").write_text(json.dumps(cfg))
    for epoch in range(1, 7):
        artifact = f"epoch-{epoch:03d}"
        path = target / artifact
        path.mkdir()
        rec = dict(epoch=epoch, arm=arm, sha256=sha256(weights), train_loss=.65/epoch, dev_eer=.5/epoch)
        (path / "metadata.json").write_text(json.dumps(rec))
    (target / "best.json").write_text(json.dumps(dict(rec, artifact=artifact)))
    shutil.copyfile(weights, path / "weights.pt")
    shutil.copyfile(cal, target / "cal-scores.csv")
    (target / "calibration.json").write_text(json.dumps(dict(weights_sha256=sha256(weights), scores_sha256=sha256(cal))))

manifest = fixture / "manifest.csv"
data = fixture / "audio"
data.mkdir()
with manifest.open("w", newline="") as handle:
    writer = csv.writer(handle)
    writer.writerow(["path", "label", "trial_id", "split", "group_id"])
    for i in range(40):
        name = f"fixture-{i:03}.wav"
        sf.write(data / name, np.sin(np.arange(16000) * (i+20)/1000) * .2, 16000)
        writer.writerow([name, i % 2, name, "test", f"pair-{i//2:02}"])

out = fixture / "report"
args = ["--training", str(fixture), "--manifest", str(manifest), "--freeze", str(fixture / "freeze.json")]
command = [sys.executable, "-m", "v3.training.compare_external"]
subprocess.run([*command, "freeze", *args], check=True)
subprocess.run([*command, "score", *args, "--data", str(data), "--out", str(out)], check=True)
demo = Demo(codec_report=out)
content = demo.benchmarks()["experiments"]
assert content["codec_status"] == "complete"
report = next(r for r in content["external_runs"] if r["id"] == "codec-asv5")
assert report["paired_macro_f1"] == {"delta": 0.0, "ci95": [0.0, 0.0]}
assert len(report["training"]["M1-Codec"]["epochs"]) == 6
assert report["models"]["M1-Codec"]["n_trials"] == 40
assert report["models"]["M1-Codec"]["binary"]["macro_f1"] == report["models"]["M1-Clean"]["binary"]["macro_f1"]
assert len(report["graphs"]["M1-Codec"]) == 4
print(f"Synthetic codec report contract verified at {out}", flush=True)
