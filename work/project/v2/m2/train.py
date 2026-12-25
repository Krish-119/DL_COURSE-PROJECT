"""Single-device Kaggle training entry for the initial, time-capped scratch run."""

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import time

import numpy as np
from sklearn.metrics import roc_curve
import soundfile as sf
import torch
from torch.utils.data import DataLoader, Dataset

from v2.m2.model import build_m2


UPSTREAM = Path(__file__).resolve().parents[2] / "detector" / "upstream"
CUT = 64600


def stable_rank(value):
    return hashlib.sha256(value.encode()).hexdigest()


def get_partition(protocols, audio_root, split):
    suffix = "train.trn" if split == "train" else "dev.trl"
    trials = []
    for line in (protocols / f"ASVspoof2019.LA.cm.{suffix}.txt").read_text().splitlines():
        speaker, utt, _, attack, label = line.split()
        if label not in {"bonafide", "spoof"}:
            raise ValueError(f"unexpected label {label}")
        path = audio_root / f"ASVspoof2019_LA_{split}" / "flac" / f"{utt}.flac"
        trials.append((str(path), int(label == "bonafide"), utt, speaker, attack))
    if len({row[2] for row in trials}) != len(trials):
        raise ValueError("duplicate protocol utterance")
    return trials


def subset(rows, limit, salt):
    if len(rows) <= limit:
        return rows
    grouped = {}
    for row in rows:
        grouped.setdefault((row[1], row[4]), []).append(row)
    order = {key: sorted(value, key=lambda r: stable_rank(salt + r[2])) for key, value in grouped.items()}
    quota = {key: math.floor(limit * len(value) / len(rows)) for key, value in order.items()}
    remainders = sorted(order, key=lambda key: quota[key] - limit * len(order[key]) / len(rows))
    for key in remainders[: limit - sum(quota.values())]:
        quota[key] += 1
    return [row for key, items in order.items() for row in items[:quota[key]]]


class Audio(Dataset):
    def __init__(self, trials, epoch=None):
        self.trials = trials
        self.epoch = epoch

    def __len__(self):
        return len(self.trials)

    def __getitem__(self, index):
        path, label, utt, _, _ = self.trials[index]
        with sf.SoundFile(path) as file:
            if file.samplerate != 16000 or file.channels != 1 or len(file) == 0:
                raise ValueError(f"invalid benchmark input {utt}")
            if len(file) > CUT and self.epoch is not None:
                # An utterance's offset is invariant to worker count and batching.
                rank = int(stable_rank(f"{self.epoch}:{utt}")[:16], 16)
                file.seek(rank % (len(file) - CUT + 1))
            data = file.read(CUT, dtype="float32")
        if data.size < CUT:
            data = np.tile(data, (CUT + data.size - 1) // data.size)[:CUT]
        return data, label, utt


def train_epoch(model, batches, optimizer, scaler, scheduler, weights, accumulation):
    model.train()
    size = len(batches)
    processed = 0
    sum_weighted_loss = 0.0
    sum_weight = 0.0
    update_weight = torch.zeros((), device="cuda")
    optimizer.zero_grad(set_to_none=True)
    for index, (x, y, _) in enumerate(batches):
        x = x.cuda(non_blocking=True)
        y = y.cuda(non_blocking=True)
        with torch.autocast("cuda", dtype=torch.float16):
            _, logits = model(x)
            loss = torch.nn.functional.cross_entropy(logits, y, weights, reduction="sum")
        batch_weight = weights[y].sum()
        update_weight += batch_weight
        scaler.scale(loss).backward()
        if (index + 1) % accumulation == 0 or index + 1 == size:
            scaler.unscale_(optimizer)
            for parameter in model.parameters():
                if parameter.grad is not None:
                    parameter.grad.div_(update_weight)
            scale_before = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            if scaler.get_scale() >= scale_before:
                scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            update_weight.zero_()
        processed += len(y)
        sum_weighted_loss += loss.item()
        sum_weight += batch_weight.item()
        if (index + 1) % 100 == 0:
            print(f"training {index + 1}/{size} batches, loss {sum_weighted_loss / sum_weight:.5f}", flush=True)
    if not math.isfinite(sum_weighted_loss):
        raise ValueError("nonfinite training loss")
    return sum_weighted_loss / sum_weight, processed


@torch.inference_mode()
def score(model, batches):
    model.eval()
    results = []
    for x, y, utt in batches:
        with torch.autocast("cuda", dtype=torch.float16):
            _, logits = model(x.cuda(non_blocking=True))
        values = logits.float().cpu().numpy()
        if not np.isfinite(values).all():
            raise ValueError("nonfinite logits")
        results.extend((key, int(label), float(z[0]), float(z[1])) for key, label, z in zip(utt, y, values))
    return results


def eer(rows):
    y = [row[1] for row in rows]
    bona = [row[3] - row[2] for row in rows]
    fpr, tpr, _ = roc_curve(y, bona)
    fnr = 1 - tpr
    return float(np.interp(0, fpr - fnr, fpr))


def dump_csv(path, header, rows):
    with path.open("x", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(header)
        writer.writerows(rows)


def train(args):
    if not torch.cuda.is_available():
        raise RuntimeError("Start this notebook on a Kaggle GPU.")
    torch.manual_seed(args.seed)
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = True
    protocol, = args.data.rglob("ASVspoof2019.LA.cm.train.trn.txt")
    training_dir, = args.data.rglob("ASVspoof2019_LA_train")
    source = training_dir.parent
    training = get_partition(protocol.parent, source, "train")
    development = get_partition(protocol.parent, source, "dev")
    dev_speakers = sorted({row[3] for row in development}, key=stable_rank)
    if set(dev_speakers) & {row[3] for row in training}:
        raise ValueError("official train/dev speaker intersection")
    calibration_speakers = set(dev_speakers[math.ceil(0.6 * len(dev_speakers)):])
    selection = subset([row for row in development if row[3] not in calibration_speakers],
                       args.select_limit, "select-7")
    calibration = [row for row in development if row[3] in calibration_speakers]
    training = subset(training, args.train_limit, "train-7")
    args.out.mkdir(parents=True, exist_ok=args.resume is not None)
    columns = ("path", "label", "trial_id", "speaker", "generator")
    partitions = (("train", training), ("select", selection), ("cal", calibration))
    manifest_sha = {}
    for kind, rows in partitions:
        path = args.out / f"{kind}.csv"
        normalized = [((Path(r[0]).relative_to(source)).as_posix(), *r[1:], kind, r[3]) for r in rows]
        if not path.exists():
            dump_csv(path, (*columns, "split", "group_id"), normalized)
        else:
            with path.open(newline="", encoding="utf-8") as prior:
                known = list(csv.reader(prior))[1:]
            if known != [list(map(str, row)) for row in normalized]:
                raise ValueError(f"resume split {kind} differs")
        manifest_sha[kind] = hashlib.sha256(path.read_bytes()).hexdigest()
    print(f"frozen rows train={len(training)} select={len(selection)} cal={len(calibration)} manifest={manifest_sha}", flush=True)
    model = build_m2().cuda()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.0001, weight_decay=0.0001)
    steps = math.ceil(math.floor(len(training) / args.batch) / args.accumulation)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs * steps, eta_min=5e-6)
    scaler = torch.amp.GradScaler("cuda")
    weights = torch.tensor([0.1, 0.9], device="cuda")
    settings = dict(variant=args.variant, epochs=args.epochs, batch=args.batch, accumulation=args.accumulation,
                    seed=args.seed, manifests=manifest_sha,
                    recipe_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                    model_sha256=hashlib.sha256(Path(__file__).with_name("model.py").read_bytes()).hexdigest(),
                    upstream=(UPSTREAM / "REVISION").read_text().strip())
    best_eer = float("inf")
    start = 1
    if args.resume:
        state = torch.load(args.resume, map_location="cpu", weights_only=True)
        if state["settings"] != settings:
            raise ValueError("resume settings differ")
        model.load_state_dict(state["model"], strict=True)
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        torch.set_rng_state(state["cpu_rng"])
        torch.cuda.set_rng_state(state["cuda_rng"])
        best_eer = state["best_eer"]
        start = state["epoch"] + 1
    dev_loader = DataLoader(Audio(selection), batch_size=args.batch, num_workers=args.workers, pin_memory=True)
    final_epoch = min(args.stop_after or args.epochs, args.epochs)
    for epoch in range(start, final_epoch + 1):
        generator = torch.Generator().manual_seed(args.seed + epoch)
        train_loader = DataLoader(Audio(training, epoch), batch_size=args.batch, shuffle=True,
                                  generator=generator, drop_last=True, num_workers=args.workers, pin_memory=True)
        before = time.perf_counter()
        torch.cuda.reset_peak_memory_stats()
        loss, seen = train_epoch(model, train_loader, optimizer, scaler, scheduler, weights, args.accumulation)
        training_seconds = time.perf_counter() - before
        scores = score(model, dev_loader)
        epoch_eer = eer(scores)
        path = args.out / f"epoch-{epoch:03d}"
        staging = path.with_name(path.name + ".staging")
        if path.exists():
            raise FileExistsError(path)
        staging.mkdir()
        is_best = epoch_eer < best_eer
        if is_best:
            best_eer = epoch_eer
        cpu_rng = torch.get_rng_state()
        torch.save(
            dict(model=model.state_dict(), optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
                 scaler=scaler.state_dict(), cpu_rng=cpu_rng, cuda_rng=torch.cuda.get_rng_state(),
                 settings=settings, epoch=epoch, best_eer=best_eer),
            staging / "resume.pt",
        )
        weight_path = staging / "weights.pt"
        torch.save({key: value.cpu() for key, value in model.state_dict().items()}, weight_path)
        record = dict(variant=args.variant, run_id=args.out.name, seed=args.seed, epoch=epoch,
                      sha256=hashlib.sha256(weight_path.read_bytes()).hexdigest(), dev_eer=epoch_eer,
                      train_loss=loss, training_examples=seen, training_seconds=training_seconds,
                      clips_s=seen/training_seconds, elapsed_s=time.perf_counter()-before,
                      peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20,
                      parameters=sum(p.numel() for p in model.parameters()), settings=settings)
        (staging / "metadata.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
        dump_csv(staging / "select-scores.csv", ("trial_id", "label", "logit_spoof", "logit_bona_fide"), scores)
        # Reconstruct a CPU model to check the trusted model state and score reproducibility.
        with torch.random.fork_rng(devices=[]):
            restored = build_m2().eval()
        restored.load_state_dict(torch.load(weight_path, map_location="cpu", weights_only=True), strict=True)
        with torch.inference_mode():
            audio, _, _ = Audio(selection)[0]
            _, first = restored(torch.from_numpy(audio).unsqueeze(0))
            _, second = restored(torch.from_numpy(audio).unsqueeze(0))
            if not torch.isfinite(first).all():
                raise ValueError("CPU reload produced nonfinite logits")
            torch.testing.assert_close(first, second)
        os.rename(staging, path)
        if is_best:
            pointer = args.out / "best.json.tmp"
            pointer.write_text(json.dumps({"epoch": epoch, "artifact": path.name, "dev_eer": epoch_eer}),
                               encoding="utf-8")
            os.replace(pointer, args.out / "best.json")
        print(json.dumps(record), flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.set_defaults(variant="M2")
    cli.add_argument("--stop-after", type=int, help="Stop after publishing this epoch")
    cli.add_argument("--train-limit", type=int, default=8192)
    cli.add_argument("--select-limit", type=int, default=2048)
    cli.add_argument("--epochs", type=int, default=6)
    cli.add_argument("--batch", type=int, default=12)
    cli.add_argument("--accumulation", type=int, default=2)
    cli.add_argument("--workers", type=int, default=4)
    cli.add_argument("--seed", type=int, default=7)
    cli.add_argument("--resume", type=Path)
    args = cli.parse_args()
    if min(args.epochs, args.batch, args.accumulation, args.select_limit) < 1 or args.train_limit < args.batch:
        cli.error("invalid training limits")
    train(args)


if __name__ == "__main__":
    main()
