"""Plan and acquire the pinned English MLAAD-tiny paired research pilot."""

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import json
from pathlib import Path, PurePosixPath
from time import sleep
from urllib.parse import quote
from urllib.request import Request, urlopen

REPO = "mueller91/MLAAD-tiny"
REVISION = "9143e5ea709575ebab6bec52840a1043aada7bb1"
SEED = "dl-v3-mlaad-pilot-1"
FIELDS = ("path", "label", "trial_id", "speaker", "generator", "split", "group_id")
PROVENANCE = ("Pinned MLAAD-tiny English pilot. One genuine and one synthetic file per matched prompt "
              "basename, one distinct prompt per available generator. Balanced convenience sample with "
              "unknown speaker overlap. Genuine M-AILABS, spoof MLAAD. Intervals cluster by prompt only.")


def get(url):
    for attempt in range(4):
        try:
            with urlopen(Request(url, headers={"User-Agent": "DL-course-research-pilot/1.0"}),
                         timeout=30) as response:
                return response.read(16 * 1024 * 1024)
        except OSError:
            if attempt == 3:
                raise
            sleep(1 + attempt)


def rank(value):
    return hashlib.sha256(f"{SEED}:{value}".encode()).digest(), value


def plan(manifest):
    payload = json.loads(get(f"https://huggingface.co/api/datasets/{REPO}/revision/{REVISION}"))
    if payload["sha"] != REVISION:
        raise ValueError("Dataset revision mismatch")
    genuine, generated = {}, defaultdict(dict)
    for entry in payload["siblings"]:
        parts = PurePosixPath(entry["rfilename"]).parts
        if parts[-1].endswith(".wav") and parts[:2] == ("original", "en") and len(parts) == 3:
            genuine[parts[-1]] = entry["rfilename"]
        elif parts[-1].endswith(".wav") and parts[:2] == ("fake", "en") and len(parts) == 4:
            generated[parts[2]][parts[-1]] = entry["rfilename"]
    pools = {generator: set(files) & genuine.keys() for generator, files in generated.items()}
    chosen = set()
    rows = []
    for generator in sorted(pools, key=lambda g: (len(pools[g]), rank(g))):
        prompt = min(pools[generator] - chosen, key=lambda p: rank(f"{generator}/{p}"))
        chosen.add(prompt)
        for label, source, system in ((1, genuine[prompt], ""), (0, generated[generator][prompt], generator)):
            rows.append(dict(path=source, label=label, trial_id=f"{len(chosen):03d}-{label}",
                             speaker="", generator=system, split="test", group_id=prompt))
    if len(chosen) != 64:
        raise ValueError(f"Expected 64 English generator categories, got {len(chosen)}")
    with manifest.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Locked {len(rows)} paths in {manifest}", flush=True)


def acquire(manifest, root, workers):
    import soundfile as sf

    root = root.resolve()

    def download(row):
        name = row["path"]
        path = (root / name).resolve()
        path.relative_to(root)
        if not path.is_file():
            path.parent.mkdir(parents=True, exist_ok=True)
            raw = get(f"https://huggingface.co/datasets/{REPO}/resolve/{REVISION}/{quote(name)}")
            if raw[:4] != b"RIFF" or raw[8:12] != b"WAVE":
                raise ValueError(f"Expected WAVE at {name}")
            partial = path.with_suffix(".part")
            partial.write_bytes(raw)
            if sf.info(partial).frames < 1:
                raise ValueError(f"Empty WAVE at {name}")
            partial.replace(path)
        return path

    with manifest.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, _ in enumerate(pool.map(download, rows), 1):
            if i % 16 == 0:
                print(f"Acquired {i}/{len(rows)} files", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--download-to", type=Path)
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()
    if args.download_to is None:
        plan(args.manifest)
    else:
        acquire(args.manifest, args.download_to, args.workers)


if __name__ == "__main__":
    main()
