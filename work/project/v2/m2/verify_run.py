"""Verify a downloaded private Kaggle M2 output before using its weights."""

import argparse
import csv
import json
from pathlib import Path

import torch

from tools.score_checkpoints import sha256
from v2.m2.model import build_m2


def verify(run, reference):
    hashes = {kind: sha256(run / f"{kind}.csv") for kind in ("train", "select", "cal")}
    reference_hashes = {kind: sha256(reference / f"{kind}.csv") for kind in hashes}
    if hashes != reference_hashes:
        raise ValueError("M2 split manifests do not match the reference")
    with (run / "select.csv").open(newline="", encoding="utf-8") as selected:
        selected_labels = {row["trial_id"]: row["label"] for row in csv.DictReader(selected)}
    model = build_m2()
    parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
    records = []
    updates = []
    for epoch in range(1, 7):
        folder = run / f"epoch-{epoch:03d}"
        metadata = json.loads((folder / "metadata.json").read_text(encoding="utf-8"))
        expected = {"variant": "M2", "seed": 7, "epochs": 6, "batch": 12, "accumulation": 2,
                    "manifests": hashes}
        if any(metadata["settings"].get(key) != value for key, value in expected.items()):
            raise ValueError(f"training settings differ at {folder.name}")
        if metadata["epoch"] != epoch or metadata["parameters"] != parameters:
            raise ValueError(f"epoch or parameter count mismatch at {folder.name}")
        weights = folder / "weights.pt"
        if sha256(weights) != metadata["sha256"]:
            raise ValueError(f"checkpoint digest mismatch at {folder.name}")
        state = torch.load(weights, map_location="cpu", weights_only=True)
        model.load_state_dict(state, strict=True)
        resume_path = folder / "resume.pt"
        resume = torch.load(resume_path, map_location="cpu", weights_only=True)
        if (resume["epoch"] != epoch or resume["settings"] != metadata["settings"] or
                state.keys() != resume["model"].keys() or any(not torch.equal(t, resume["model"][key])
                                                            for key, t in state.items())):
            raise ValueError(f"resume state mismatch at {folder.name}")
        with (folder / "select-scores.csv").open(newline="", encoding="utf-8") as score_file:
            rows = list(csv.DictReader(score_file))
        if len(rows) != len(selected_labels) or {row["trial_id"]: row["label"] for row in rows} != selected_labels:
            raise ValueError(f"selection score IDs or labels differ at {folder.name}")
        updates.append(resume["scheduler"]["last_epoch"])
        records.append(metadata)
    best = min(records, key=lambda row: row["dev_eer"])
    pointer = json.loads((run / "best.json").read_text(encoding="utf-8"))
    best_directory = f"epoch-{best['epoch']:03d}"
    if pointer != {"epoch": best["epoch"], "artifact": best_directory, "dev_eer": best["dev_eer"]}:
        raise ValueError("best pointer does not match selection EER")
    if updates[0] <= 0 or any(later <= earlier for earlier, later in zip(updates, updates[1:])):
        raise ValueError("optimizer scheduler chronology is inconsistent")
    return {"verified_full_run": True, "epochs": records, "optimizer_updates_by_epoch": updates,
            "best_checkpoint": str(run / best_directory / "weights.pt"), "best": best,
            "matches_reference_manifests": hashes}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--reference", type=Path,
                        default=Path("runs/m1-kaggle-384752375/m1-s7-e6"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = verify(args.run, args.reference)
    with args.out.open("x", encoding="utf-8") as file:
        json.dump(report, file, indent=2)
        file.write("\n")
    print(report["best_checkpoint"])


if __name__ == "__main__":
    main()
