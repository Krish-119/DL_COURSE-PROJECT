"""Lock and acquire a small speaker-paired ASVspoof 5 Track 1 subset."""

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import json
from pathlib import Path
import re
from time import sleep
from urllib.parse import urlencode
from urllib.error import HTTPError
from urllib.request import urlopen

REPO = "SpeechAntiSpoofingBenchmarks/ASVspoof5"
REVISION = "af0dd6a5f39a6f6748030790aaa949c4cd04225f"
SEED = "matched-m1-asv5-track1-2026-12-20"
TOTAL = 680774
WINDOWS = 32
WINDOW_SIZE = 80
SPEAKERS = 64
FIELDS = ("path", "label", "trial_id", "speaker", "generator", "split", "group_id",
          "source_id", "codec", "row_index", "offset")


def get(url):
    for attempt in range(5):
        try:
            with urlopen(url, timeout=30) as reply:
                return reply.read(15 * 1024 * 1024)
        except HTTPError as error:
            if attempt == 4 or error.code not in (429, 500, 502, 503, 504):
                raise
            retry = error.headers.get("Retry-After", "")
            rate_limit = re.search(r"(?:^|;)\s*t=(\d+)", error.headers.get("RateLimit", ""))
            delay = int(retry) if retry.isdigit() else 2 ** (attempt + 1)
            if error.code == 429:
                delay = max(delay, int(rate_limit.group(1)) + 1 if rate_limit else 45)
            print(f"HTTP {error.code}, retrying after {delay}s", flush=True)
            sleep(delay)
        except OSError:
            if attempt == 4:
                raise
            sleep(attempt + 1)


def rank(value):
    return hashlib.sha256(f"{SEED}:{value}".encode()).hexdigest()


def window(offset):
    query = urlencode(dict(dataset=REPO, config="default", split="test", offset=offset, length=WINDOW_SIZE))
    payload = json.loads(get(f"https://datasets-server.huggingface.co/rows?{query}"))
    label = next(entry["type"] for entry in payload["features"] if entry["name"] == "label")
    if payload["num_rows_total"] != TOTAL or label["names"] != ["bonafide", "spoof"]:
        raise ValueError("ASVspoof 5 row count or label schema changed")
    return payload["rows"]


def trial(entry, offset):
    row = entry["row"]
    notes = json.loads(row["notes"])
    trial_id = notes["utterance_id"]
    speaker = notes["speaker_id"]
    if not re.fullmatch(r"E_\d+", trial_id) or row["path"] != f"{trial_id}.flac" or not speaker:
        raise ValueError("ASVspoof 5 row identity mismatch")
    return dict(path=row["path"], label=1-int(row["label"]), trial_id=trial_id, speaker=speaker,
                generator=notes["attack_id"], split="test", group_id=speaker, source_id=notes["source_id"],
                codec=notes["codec"], row_index=entry["row_idx"], offset=offset)


def plan(target):
    metadata = json.loads(get(f"https://huggingface.co/api/datasets/{REPO}"))
    if metadata["sha"] != REVISION:
        raise ValueError("Dataset viewer revision changed before lock")
    width = TOTAL // WINDOWS
    offsets = [i*width + int(rank(f"range/{i}")[:12], 16) % (width-WINDOW_SIZE) for i in range(WINDOWS)]
    pools = defaultdict(list)
    with ThreadPoolExecutor(max_workers=8) as pool:
        for offset, entries in zip(offsets, pool.map(window, offsets)):
            for entry in entries:
                row = trial(entry, offset)
                pools[row["speaker"], row["label"]].append(row)
    eligible = {speaker for speaker, label in pools if label == 1 and (speaker, 0) in pools}
    used = set()
    selected = []
    for speaker in sorted(eligible, key=rank):
        chosen = []
        for label in (1, 0):
            for row in sorted(pools[speaker, label], key=lambda r: rank(r["trial_id"])):
                source = row["source_id"]
                if source in ("", "-"):
                    source = row["trial_id"]
                if source not in used:
                    chosen.append((row, source))
                    break
        if len(chosen) == 2 and chosen[0][1] != chosen[1][1]:
            selected.extend(row for row, _ in chosen)
            used.update(source for _, source in chosen)
        if len(selected) == SPEAKERS * 2:
            break
    if len(selected) != SPEAKERS * 2:
        raise ValueError(f"Could lock only {len(selected)//2} of {SPEAKERS} speaker pairs")
    with target.open("x", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, FIELDS)
        writer.writeheader()
        writer.writerows(selected)
    print(f"Locked {len(selected)} trials in {target}", flush=True)


def acquire(manifest, output):
    output.mkdir(parents=True, exist_ok=True)
    with manifest.open(newline="", encoding="utf-8") as file:
        grouped = defaultdict(list)
        for row in csv.DictReader(file):
            grouped[int(row["offset"])].append(row)

    def download(item):
        offset, rows = item
        pending = [row for row in rows if not (output / row["path"]).is_file()]
        if not pending:
            return 0
        entries = {entry["row_idx"]: entry for entry in window(offset)}
        for row in pending:
            entry = entries[int(row["row_index"])]
            current = trial(entry, offset)
            if any(str(current[key]) != row[key] for key in FIELDS):
                raise ValueError("ASVspoof 5 metadata differs from the frozen manifest")
            path = output / row["path"]
            content = get(entry["row"]["audio"][0]["src"])
            if content[:4] != b"fLaC" and (content[:4] != b"RIFF" or content[8:12] != b"WAVE"):
                raise ValueError(f"Unexpected audio container: {path.name}")
            partial = path.with_suffix(".part")
            partial.write_bytes(content)
            partial.replace(path)
        return len(pending)

    count = 0
    for item in grouped.items():
        added = download(item)
        count += added
        if added:
            print(f"Acquired {count} additional files", flush=True)
    print(f"Acquired {count} additional files in {output}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--download-to", type=Path)
    args = parser.parse_args()
    if args.download_to is None:
        plan(args.manifest)
    else:
        acquire(args.manifest, args.download_to)
