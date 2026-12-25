"""Score matching trusted checkpoints on one explicitly frozen manifest."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from detector.data import decode_audio, prepare_audio
from detector.model import build_model


def sha256(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


class Trials(Dataset):
    def __init__(self, manifest, root, split):
        with manifest.open(newline="", encoding="utf-8-sig") as file:
            self.rows = [row for row in csv.DictReader(file) if row["split"] == split]
        ids = [row["trial_id"] for row in self.rows]
        if not ids or len(ids) != len(set(ids)):
            raise ValueError("requested split is empty or contains duplicate IDs")
        if {row["label"] for row in self.rows} != {"0", "1"}:
            raise ValueError("manifest split must contain both bona fide and spoof labels")
        self.root = root.resolve()

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        trial = self.rows[index]
        path = (self.root / trial["path"]).resolve()
        path.relative_to(self.root)
        return np.asarray(prepare_audio(decode_audio(path)), dtype=np.float32), index


def load_weights(path, device):
    meta = json.loads(path.with_name("metadata.json").read_text(encoding="utf-8"))
    digest = sha256(path)
    if digest != meta["sha256"]:
        raise ValueError(f"weights SHA-256 mismatch: {path.name}")
    model = build_model(meta["variant"]).to(device)
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
    return model.eval(), meta, digest


@torch.inference_mode()
def score(args):
    if args.batch < 1 or args.workers < 0:
        raise ValueError("invalid batching controls")
    if args.device == "cuda" and torch.cuda.device_count() == 0:
        raise ValueError("CUDA scoring unavailable")
    torch.set_num_threads(4)
    devices = ["cpu"] * len(args.weights)
    if args.device == "cuda":
        devices = [f"cuda:{i % torch.cuda.device_count()}" for i in range(len(args.weights))]
    models = [load_weights(path, device) for path, device in zip(args.weights, devices)]
    digests = [entry[2] for entry in models]
    variants = [entry[1]["variant"] for entry in models]
    if len(set(variants)) != len(variants):
        raise ValueError("pass at most one checkpoint for each architecture variant")
    manifest_digest = sha256(args.manifest)
    if args.split == "test":
        if args.freeze is None:
            raise ValueError("sealed scoring requires a freeze JSON")
        document = json.loads(args.freeze.read_text(encoding="utf-8"))
        if document["manifest_sha256"] != manifest_digest or sorted(document["weights_sha256"]) != sorted(digests):
            raise ValueError("manifest and checkpoint hashes do not match the freeze record")
    trials = Trials(args.manifest, args.data, args.split)
    batches = DataLoader(trials, batch_size=args.batch, num_workers=args.workers,
                         pin_memory=args.device == "cuda", shuffle=False)
    columns = ("trial_id", "label", "group_id", "speaker", "generator", "split", "logit_spoof",
               "logit_bona_fide", "ai_margin", "batch_amortized_model_ms")
    args.out.mkdir(parents=True, exist_ok=False)
    paths = [args.out / f"{variant}-scores.csv" for variant in variants]
    files = [path.with_suffix(".csv.part").open("x", newline="", encoding="utf-8") for path in paths]
    try:
        writers = [csv.DictWriter(file, fieldnames=columns) for file in files]
        for writer in writers:
            writer.writeheader()
        timer = time.perf_counter()
        seen = 0
        for batch, indices in batches:
            for (model, _, _), device, writer in zip(models, devices, writers):
                x = batch.to(device, non_blocking=True)
                if args.device == "cuda":
                    torch.cuda.synchronize(device)
                begin = time.perf_counter()
                with torch.autocast(device_type=args.device, dtype=torch.float16,
                                    enabled=args.device == "cuda"):
                    _, logits = model(x)
                if args.device == "cuda":
                    torch.cuda.synchronize(device)
                timing = (time.perf_counter() - begin) * 1000 / len(x)
                values = logits.float().cpu().numpy()
                if not np.isfinite(values).all():
                    raise ValueError("nonfinite logits")
                for index, (spoof, bona) in zip(indices.tolist(), values):
                    row = {field: trials.rows[index].get(field, "") for field in columns[:6]}
                    row.update(logit_spoof=float(spoof), logit_bona_fide=float(bona),
                               ai_margin=float(spoof - bona), batch_amortized_model_ms=timing)
                    writer.writerow(row)
            seen += len(batch)
            if seen % (args.batch * 100) == 0:
                print(f"scored {seen}/{len(trials)} {args.split} clips on {len(models)} models", flush=True)
        elapsed = time.perf_counter() - timer
        if seen != len(trials):
            raise RuntimeError("incomplete scoring pass")
    finally:
        for file in files:
            file.close()
    for path in paths:
        path.with_suffix(".csv.part").rename(path)
    record = {
        "split": args.split, "manifest_sha256": manifest_digest, "trial_count": seen,
        "elapsed_seconds": elapsed, "batch": args.batch, "devices": devices,
        "models": {variant: {"sha256": digest, "scores_sha256": sha256(path)}
                   for variant, digest, path in zip(variants, digests, paths)},
    }
    (args.out / "scoring.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(json.dumps(record), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--weights", type=Path, nargs="+", required=True)
    cli.add_argument("--manifest", type=Path, required=True)
    cli.add_argument("--data", type=Path, required=True)
    cli.add_argument("--split", choices=["cal", "select", "test"], required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--freeze", type=Path)
    cli.add_argument("--device", choices=["cpu", "cuda"], default="cuda" if torch.cuda.is_available() else "cpu")
    cli.add_argument("--batch", type=int, default=12)
    cli.add_argument("--workers", type=int, default=2)
    score(cli.parse_args())
