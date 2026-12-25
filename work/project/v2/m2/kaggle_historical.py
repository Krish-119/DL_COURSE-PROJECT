"""Execute the historical LA comparison in a new private Kaggle notebook."""

import csv
import json
from pathlib import Path
import subprocess
import sys

from tools.score_checkpoints import sha256
from v2.m2.evaluate_frozen import checkpoint_metadata

B0 = "570efe2abb7c672c928ff3dbe7e15f72b5a326e6f75a1097393f5c5479313ec1"
M1 = "dad817c7cdcc3fc8d0f35759099b22c3f1f786d9d3a1494f594137cf98fe4405"
LA_TEST = "bc4260ba09a9efcc8dafb2b7dfd1a6c08d0e70cd5722a7eac167011872bef04e"


def only(paths, label):
    matches = list(paths)
    if len(matches) != 1:
        raise ValueError(f"Expected exactly one {label}, found {len(matches)}")
    return matches[0]


def main():
    inputs = Path("/kaggle/input")
    working = Path("/kaggle/working/m2-historical-la")
    working.mkdir()
    full = only(inputs.rglob("m2-gate-s7-e6"), "M2 run output")
    if not (full / "epoch-006" / "weights.pt").is_file():
        raise ValueError("M2 training did not publish all six epochs")
    m2_weights = full / json.loads((full / "best.json").read_text())["artifact"] / "weights.pt"
    b0_weights = only((p for p in inputs.rglob("weights.pt") if sha256(p) == B0), "frozen B0")
    m1_weights = only((p for p in inputs.rglob("weights.pt") if sha256(p) == M1), "frozen M1")
    weights = [b0_weights, m1_weights, m2_weights]
    metadata = [checkpoint_metadata(path) for path in weights]
    if [meta["variant"] for meta in metadata] != ["B0", "M1", "M2"]:
        raise ValueError("unexpected detector variants")
    if any(meta["settings"]["manifests"] != metadata[0]["settings"]["manifests"] for meta in metadata):
        raise ValueError("M2, B0 and M1 train/selection/calibration manifests differ")
    source = only(inputs.rglob("ASVspoof2019_LA_train"), "LA train directory").parent
    command = [sys.executable, "-u", "-m", "v2.m2.evaluate_frozen",
               "--weights", *map(str, weights), "--data", str(source), "--device", "cuda"]
    cal = working / "calibration"
    subprocess.run(command + ["calibrate", "--manifest", str(full / "cal.csv"), "--out", str(cal)],
                   check=True)
    calibration = cal / "calibration-freeze.json"

    # Create the historical evaluation manifest after the calibration record is published.
    keys = only(inputs.rglob("ASVspoof2019.LA.cm.eval.trl.txt"), "official LA keys")
    asv = only(inputs.rglob("ASVspoof2019.LA.asv.eval.gi.trl.scores.txt"), "official LA ASV scores")
    test_manifest = working / "official-la-test.csv"
    with test_manifest.open("x", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["path", "label", "trial_id", "speaker", "generator", "split", "group_id"])
        for line in keys.read_text(encoding="utf-8").splitlines():
            speaker, trial, _, attack, label = line.split()
            if label not in {"spoof", "bonafide"}:
                raise ValueError(f"unexpected label {label}")
            writer.writerow([f"ASVspoof2019_LA_eval/flac/{trial}.flac", int(label == "bonafide"),
                             trial, speaker, attack, "test", speaker])
    if sha256(test_manifest) != LA_TEST:
        raise ValueError("LA test manifest differs from the previously evaluated full official set")
    freeze = working / "historical-la-freeze.json"
    freeze.write_text(json.dumps({
        "manifest_sha256": LA_TEST, "dataset_role": "historical",
        "dataset_provenance": "ASVspoof 2019 LA official eval, previously scored on Kaggle run 384850641.",
        "weights_sha256": [meta["sha256"] for meta in metadata],
        "calibration_freeze_sha256": sha256(calibration),
        "official_keys_sha256": sha256(keys),
        "official_asv_sha256": sha256(asv),
    }, indent=2), encoding="utf-8")
    subprocess.run(command + ["test", "--manifest", str(test_manifest), "--out", str(working / "test"),
                              "--calibration-freeze", str(calibration), "--test-freeze", str(freeze),
                              "--official-keys", str(keys), "--official-asv", str(asv)], check=True)


if __name__ == "__main__":
    main()

