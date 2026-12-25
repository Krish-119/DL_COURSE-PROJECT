"""Fetch a fixed speaker-stratified sample from the public English In-the-Wild release."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import io
import os
from pathlib import Path
import struct
import threading
import time
import zipfile
import zlib

import requests


URL = (
    "https://huggingface.co/datasets/mueller91/In-The-Wild/resolve/"
    "226b68c2ea2d28f3b45ff7e2c564ec2014f3949b/release_in_the_wild.zip"
)
THREAD = threading.local()


def get_range(first=None, last=None, tail=None):
    if not hasattr(THREAD, "session"):
        THREAD.session = requests.Session()
    value = f"bytes=-{tail}" if tail is not None else f"bytes={first}-{last}"
    for attempt in range(4):
        try:
            with THREAD.session.get(URL, headers={"Range": value}, timeout=(10, 30)) as response:
                response.raise_for_status()
                if response.status_code != 206:
                    raise ValueError("archive server ignored HTTP Range")
                span, total = response.headers["Content-Range"].removeprefix("bytes ").split("/")
                begin, end = map(int, span.split("-"))
                data = response.content
                if len(data) != end - begin + 1 or (first is not None and begin != first):
                    raise ValueError("archive server returned incompatible byte offsets")
                return data, int(total)
        except (requests.RequestException, KeyError, ValueError) as failure:
            if attempt == 3:
                raise RuntimeError(f"archive byte range failed: {value}") from failure
            time.sleep(1 + attempt)


class RemoteIndex(io.RawIOBase):
    def __init__(self):
        tail, self.length = get_range(tail=65536)
        self.current = 0
        self.cache = tail
        self.cache_start = self.length - len(tail)

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.current

    def seek(self, offset, whence=os.SEEK_SET):
        start = {os.SEEK_SET: 0, os.SEEK_CUR: self.current, os.SEEK_END: self.length}[whence]
        self.current = start + offset
        if self.current < 0:
            raise OSError("negative archive offset")
        return self.current

    def read(self, amount=-1):
        end = self.length if amount == -1 else min(self.length, self.current + amount)
        if end <= self.current:
            return b""
        index = self.current - self.cache_start
        if index >= 0 and end <= self.cache_start + len(self.cache):
            data = self.cache[index:index + end - self.current]
        else:
            self.cache, _ = get_range(self.current, end - 1)
            self.cache_start = self.current
            data = self.cache
        self.current = end
        return data


def choose(metadata, per_class):
    by_class = {0: {}, 1: {}}
    for row in metadata:
        name = row["file"].strip()
        if Path(name).name != name or not name.endswith(".wav"):
            raise ValueError(f"unexpected archive filename {name}")
        speaker = row["speaker"].strip()
        label = row["label"].strip().lower().replace("-", "")
        if label not in {"bonafide", "spoof"} or not speaker:
            raise ValueError(f"invalid label or speaker for {name}")
        truth = int(label == "bonafide")
        by_class[truth].setdefault(speaker, []).append(name)
    rows = []
    for truth, groups in by_class.items():
        order = sorted(groups, key=lambda name: hashlib.sha256(("itw-7-" + name).encode()).digest())
        for items in groups.values():
            items.sort(key=lambda name: hashlib.sha256(("itw-7-" + name).encode()).digest())
        count = 0
        for index in range(max(map(len, groups.values()))):
            for speaker in order:
                if index >= len(groups[speaker]):
                    continue
                rows.append((groups[speaker][index], truth, speaker))
                count += 1
                if count == per_class:
                    break
            if count == per_class:
                break
        if count != per_class:
            raise ValueError("archive lacks enough files for the frozen per-class count")
    return rows


def read_member(entry, length):
    start = entry.header_offset
    stop = min(start + entry.compress_size + 4096, length - 1)
    raw, _ = get_range(start, stop)
    if raw[:4] != b"PK\x03\x04":
        raise ValueError("invalid local ZIP member")
    name_size, extra_size = struct.unpack_from("<HH", raw, 26)
    offset = 30 + name_size + extra_size
    info = raw[offset:offset + entry.compress_size]
    if len(info) != entry.compress_size:
        raise ValueError("incomplete local ZIP member")
    if entry.compress_type == zipfile.ZIP_DEFLATED:
        data = zlib.decompress(info, -15)
    elif entry.compress_type == zipfile.ZIP_STORED:
        data = info
    else:
        raise ValueError(f"unsupported corpus ZIP compression {entry.compress_type}")
    if len(data) != entry.file_size or zlib.crc32(data) != entry.CRC:
        raise ValueError(f"CRC/length mismatch for {entry.filename}")
    return data


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("destination", type=Path)
    cli.add_argument("--per-class", type=int, default=600)
    cli.add_argument("--workers", type=int, default=6)
    args = cli.parse_args()
    if not 1 <= args.workers <= 8 or args.per_class <= 0:
        cli.error("workers must be 1–8 and per-class must be positive")
    out = args.destination.resolve()
    audio_dir = out / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    remote = RemoteIndex()
    with zipfile.ZipFile(remote) as corpus:
        contents = corpus.infolist()
    index = {Path(info.filename).name: info for info in contents if not info.is_dir()}
    if len(index) != sum(not entry.is_dir() for entry in contents):
        raise ValueError("duplicate filename in corpus archive")
    key = next(name for name in index if name.lower().endswith("meta.csv"))
    labels = list(csv.DictReader(io.StringIO(read_member(index[key], remote.length).decode("utf-8-sig"))))
    chosen = choose(labels, args.per_class)
    manifest = out / "test.csv"
    expected = [
        ("audio/" + name, truth, Path(name).stem, speaker, "unknown", speaker, "test")
        for name, truth, speaker in chosen
    ]
    if manifest.exists():
        with manifest.open(newline="", encoding="utf-8") as f:
            if list(csv.reader(f))[1:] != [list(map(str, item)) for item in expected]:
                raise ValueError("refusing to change the existing sealed independent manifest")
    else:
        with manifest.open("x", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(("path", "label", "trial_id", "speaker", "generator", "group_id", "split"))
            writer.writerows(expected)
    print(f"Frozen manifest {len(expected)} trials, {len({row[3] for row in expected})} speakers", flush=True)

    def fetch(row):
        name, _, _ = row
        entry = index[name]
        target = audio_dir / name
        if target.exists():
            present = target.read_bytes()
            if len(present) != entry.file_size or zlib.crc32(present) != entry.CRC:
                raise ValueError(f"existing file does not match archive: {name}")
            return
        part = target.with_name(target.name + ".part")
        part.write_bytes(read_member(entry, remote.length))
        part.rename(target)

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for count, _ in enumerate(pool.map(fetch, chosen), 1):
            if count % 100 == 0 or count == len(chosen):
                print(f"Verified {count}/{len(chosen)} archive waveforms", flush=True)
    print(hashlib.sha256(manifest.read_bytes()).hexdigest(), manifest, flush=True)


if __name__ == "__main__":
    main()
