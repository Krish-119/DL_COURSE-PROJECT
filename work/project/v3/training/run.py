"""Matched scratch M1 runs on the historical ASVspoof 2019 LA manifests.

From the project root: python -m v3.training.run --help
"""
import argparse
import csv
import hashlib
import json
import platform
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace

import numpy as np
import scipy
import sklearn
import soundfile as sf
import torch
from torch.utils.data import DataLoader

from detector.model import build_model
from tools.benchmark import calibrate
from tools.kaggle_train import Audio, dump_csv, eer, score, train_epoch
from v3.training.codec import CodecTrainingAudio, uses_codec


ROOT = Path(__file__).resolve().parents[2]
MANIFESTS = ROOT / "runs/m1-kaggle-384752375/m1-s7-e6"
HASHES = {
    "train": "cc69a34c2b1f2fb0514c4d15f9bb3999df1f68de62e805348f824ef35b63692e",
    "select": "8622c3ce5241be278b883cf3d493754175cc9b82635223dca97fcf4d59bb738b",
    "cal": "359440c2252fca924e0c3939962117028d8b6d7382b2c4c72b83fb8d6286a888",
}
SEED, EPOCHS, BATCH, ACCUMULATION = 7, 6, 12, 2


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, value):
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as f:
        json.dump(value, f, indent=2, allow_nan=False)
    Path(f.name).replace(path)


def load_parts(data):
    parts = {}
    for split, expected in HASHES.items():
        manifest = MANIFESTS / f"{split}.csv"
        if digest(manifest) != expected:
            raise ValueError(f"Hash mismatch for frozen {manifest}")
        with manifest.open(newline="", encoding="utf-8") as f:
            rows = [(str(data / r["path"]), int(r["label"]), r["trial_id"], r["speaker"], r["generator"])
                    for r in csv.DictReader(f)]
        for path, *_ in rows:
            if not Path(path).is_file():
                raise FileNotFoundError(f"Supply the LA parent containing train/dev FLAC folders. Missing {path}")
        parts[split] = rows
    return parts


def loader(dataset, workers, epoch=None):
    generator = None if epoch is None else torch.Generator().manual_seed(SEED + epoch)
    return DataLoader(dataset, batch_size=BATCH, shuffle=epoch is not None, generator=generator,
                      drop_last=epoch is not None, pin_memory=True, num_workers=workers)


def settings(arm, workers):
    sources = ["detector/model.py", "detector/upstream/AASIST.py", "detector/upstream/AASIST.conf",
               "tools/kaggle_train.py", "v3/training/codec.py", "v3/training/run.py",
               "tools/benchmark.py", "detector/evaluate.py"]
    return dict(variant="M1", arm=arm, seed=SEED, epochs=EPOCHS, batch=BATCH, accumulation=ACCUMULATION,
                transform="16k-8k-G711-mulaw-16k" if arm == "codec" else "identity",
                train_transform_probability=0.5 if arm == "codec" else 0.0,
                optimizer="Adam", lr=0.0001, weight_decay=0.0001, cosine_eta_min=0.000005,
                class_weights=[0.1, 0.9], workers=workers, manifests=HASHES,
                code={s: digest(ROOT / s) for s in sources},
                versions=dict(python=platform.python_version(), torch=str(torch.__version__),
                              numpy=np.__version__, scipy=scipy.__version__, sklearn=sklearn.__version__,
                              soundfile=sf.__version__, libsndfile=sf.__libsndfile_version__,
                              cuda=torch.version.cuda, device=torch.cuda.get_device_name()))


def train_arm(arm, parts, out, workers):
    folder = out / arm
    folder.mkdir(parents=True, exist_ok=True)
    cfg = settings(arm, workers)
    cfg_path = folder / "settings.json"
    if cfg_path.exists() and json.loads(cfg_path.read_text()) != cfg:
        raise ValueError(f"Settings changed for {arm}; select a new output folder")
    write_json(cfg_path, cfg)
    torch.manual_seed(SEED)
    model = build_model("M1").cuda()
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    batches = len(parts["train"]) // BATCH
    steps = (batches + ACCUMULATION - 1) // ACCUMULATION
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, EPOCHS * steps, eta_min=cfg["cosine_eta_min"])
    scaler = torch.amp.GradScaler("cuda")
    weights = torch.tensor(cfg["class_weights"], device="cuda")
    dev = loader(Audio(parts["select"]), workers)
    epochs = sorted(folder.glob("epoch-[0-9][0-9][0-9]"))
    if epochs:
        state = torch.load(epochs[-1] / "resume.pt", map_location="cpu", weights_only=True)
        if state["epoch"] != len(epochs) or state["settings"] != cfg:
            raise ValueError("Epoch sequence or resume configuration differs")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        torch.set_rng_state(state["cpu_rng"])
        torch.cuda.set_rng_state(state["cuda_rng"])
    for epoch in range(len(epochs) + 1, EPOCHS + 1):
        dataset = (CodecTrainingAudio(parts["train"], epoch, SEED) if arm == "codec"
                   else Audio(parts["train"], epoch))
        start = time.perf_counter()
        loss, count = train_epoch(model, loader(dataset, workers, epoch), optimizer, scaler,
                                  scheduler, weights, ACCUMULATION)
        scores = score(model, dev)
        staging = Path(tempfile.mkdtemp(prefix="pending-", dir=folder))
        weight_file = staging / "weights.pt"
        torch.save({k: v.cpu() for k, v in model.state_dict().items()}, weight_file)
        torch.save(dict(epoch=epoch, settings=cfg, cpu_rng=torch.get_rng_state(),
                        cuda_rng=torch.cuda.get_rng_state(), model=model.state_dict(),
                        optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
                        scaler=scaler.state_dict()), staging / "resume.pt")
        dump_csv(staging / "select-scores.csv", ("trial_id", "label", "logit_spoof", "logit_bona_fide"), scores)
        rec = dict(epoch=epoch, arm=arm, variant="M1", train_loss=loss, training_examples=count,
                   dev_eer=eer(scores), seconds=time.perf_counter()-start, sha256=digest(weight_file))
        eligible = {"spoof": 0, "bona_fide": 0}
        assigned = eligible.copy()
        for _, label, trial_id, _, _ in parts["train"]:
            name = "bona_fide" if label == 1 else "spoof"
            eligible[name] += 1
            if arm == "codec" and uses_codec(trial_id, epoch, SEED):
                assigned[name] += 1
        rec["manifest_transform_assignment"] = {"eligible": eligible, "assigned": assigned,
                                                  "scope": "all manifest IDs before dropping the final batch"}
        write_json(staging / "metadata.json", rec)
        staging.rename(folder / f"epoch-{epoch:03d}")
        print(json.dumps(rec), flush=True)
    records = [json.loads(path.read_text()) for path in sorted(folder.glob("epoch-*/metadata.json"))]
    best = min(records, key=lambda r: (r["dev_eer"], r["epoch"]))
    artifact = folder / f"epoch-{best['epoch']:03d}"
    if digest(artifact / "weights.pt") != best["sha256"]:
        raise ValueError("Selected weight hash differs from epoch metadata")
    model.load_state_dict(torch.load(artifact / "weights.pt", weights_only=True, map_location="cpu"))
    best_summary = dict(best, artifact=artifact.name)
    write_json(folder / "best.json", best_summary)
    with tempfile.TemporaryDirectory(dir=folder) as temp:
        temp = Path(temp)
        scores = score(model, loader(Audio(parts["cal"]), workers))
        groups = {utt: speaker for _, _, utt, speaker, _ in parts["cal"]}
        dump_csv(temp / "cal-scores.csv",
                 ("trial_id", "label", "logit_spoof", "logit_bona_fide", "split", "group_id", "ai_margin"),
                 ((utt, y, s, b, "cal", groups[utt], s-b) for utt, y, s, b in scores))
        calibrate(SimpleNamespace(scores=temp / "cal-scores.csv", weights=artifact / "weights.pt",
                                  out=temp / "calibration.json"))
        for name in ("cal-scores.csv", "calibration.json"):
            (temp / name).replace(folder / name)
    return best_summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Directory containing ASVspoof2019_LA_train and _dev")
    parser.add_argument("--out", type=Path, required=True, help="Dedicated directory for both new arms")
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    if args.workers < 0:
        parser.error("--workers must be nonnegative")
    if not torch.cuda.is_available():
        parser.error("The matched replay uses CUDA AMP. Select a Colab GPU runtime.")
    parts = load_parts(args.data)
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    summaries = {arm: train_arm(arm, parts, args.out, args.workers) for arm in ("clean", "codec")}
    write_json(args.out / "comparison.json", dict(best_by_selection_eer=summaries,
               delta_selection_eer_codec_minus_clean=summaries["codec"]["dev_eer"] - summaries["clean"]["dev_eer"],
               units="fraction", split="select"))


if __name__ == "__main__":
    main()
