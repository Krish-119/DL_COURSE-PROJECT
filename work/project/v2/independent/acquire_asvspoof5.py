"""Prepare and acquire the preregistered ASVspoof 5 Track 1 subset after freeze."""

import argparse
import hashlib
import json
import re
import shutil
import tarfile
from collections import defaultdict
from pathlib import Path
from urllib.request import Request, urlopen

API = "https://zenodo.org/api/records/14498691"
PROTOCOL = "ASVspoof5.eval.track_1.tsv"
PROTOCOL_MD5 = "865d0e894ea9f686f0f37e5ae3ae3616"
SEED = "dl-v2-asvspoof5-independent-2026-12-19"
SPEAKERS = 60
PER_CLASS = 10
CLASSES = ("bonafide", "spoof")
CLIP_ID = re.compile(r"E_[0-9]+")
SHARDS = tuple(f"flac_E_a{letter}.tar" for letter in "abcdefghij")
MODELS = ("B0", "M1", "M2")


def digest_file(path, algorithm="sha256"):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, algorithm).hexdigest()


def rank(key):
    return hashlib.sha256(f"{SEED}:{key}".encode()).hexdigest(), key


def verify_freeze(path):
    freeze = json.loads(path.read_text(encoding="utf-8-sig"))
    records = freeze["models"]
    if set(records) != set(MODELS) or freeze.get("selection_and_calibration_complete") is not True:
        raise ValueError("A completed model freeze for B0, M1 and M2 is required.")
    if freeze.get("cross_corpus_overlap_review_complete") is not True:
        raise ValueError("Record the completed independent-test provenance and overlap review first.")
    for model, record in records.items():
        for kind in ("checkpoint", "calibration", "decision_policy"):
            item = record[kind]
            artifact = path.parent / item["path"]
            if digest_file(artifact) != item["sha256"].lower():
                raise ValueError(f"{model} {kind} hash mismatch.")
    return digest_file(path)


def sample(protocol_path):
    if digest_file(protocol_path, "md5") != PROTOCOL_MD5:
        raise ValueError("Official protocol archive MD5 mismatch.")
    pools = defaultdict(dict)
    seen = set()
    with tarfile.open(protocol_path, "r:gz") as archive:
        member = archive.extractfile(PROTOCOL)
        if member is None:
            raise ValueError("Track 1 protocol is missing.")
        for line_no, raw in enumerate(member, 1):
            fields = raw.decode().split()
            if len(fields) != 10:
                raise ValueError(f"Unexpected Track 1 column count at line {line_no}.")
            speaker, clip, _, _, _, source, _, attack, label, _ = fields
            clip = clip.removesuffix(".flac")
            source = source.removesuffix(".flac")
            if not CLIP_ID.fullmatch(clip) or label not in CLASSES or clip in seen:
                raise ValueError(f"Invalid or duplicate Track 1 trial at line {line_no}.")
            seen.add(clip)
            family = clip if source == "-" else source
            pool = pools[speaker, label]
            if family not in pool or rank(clip) < rank(pool[family]["trial"]):
                pool[family] = {"speaker": speaker, "trial": clip, "label": label,
                                "codec_family": family, "attack": attack}
    if len(seen) != 680774:
        raise ValueError("Unexpected number of Track 1 trials.")
    eligible = sorted({speaker for speaker, _ in pools if all(
        len(pools.get((speaker, label), {})) >= PER_CLASS for label in CLASSES
    )}, key=rank)
    if len(eligible) < SPEAKERS:
        raise ValueError("The preregistered quota cannot be met.")
    return [
        trial
        for speaker in eligible[:SPEAKERS]
        for label in CLASSES
        for trial in sorted(pools[speaker, label].values(), key=lambda row: rank(row["trial"]))[:PER_CLASS]
    ]


def open_remote(url):
    return urlopen(Request(url, headers={"Accept-Encoding": "identity"}), timeout=60)


class StreamHash:
    def __init__(self, source):
        self.source = source
        self.md5 = hashlib.md5()
        self.size = 0

    def read(self, size):
        block = self.source.read(size)
        self.size += len(block)
        self.md5.update(block)
        return block


def verified_outputs(folder, wanted):
    completion = folder / "verified-shard.json"
    if not completion.is_file():
        raise ValueError(f"Incomplete shard directory {folder}; move it aside before retrying.")
    metadata = json.loads(completion.read_text(encoding="utf-8"))
    files = metadata["files"]
    for name, sha256 in files.items():
        if name not in wanted or digest_file(folder / name) != sha256:
            raise ValueError(f"Subset or file digest mismatch in {folder}.")
    return set(files)


def extract_shard(name, site, root, wanted):
    final = root / name.removesuffix(".tar")
    if final.exists():
        found = verified_outputs(final, wanted)
        marker = json.loads((final / "verified-shard.json").read_text(encoding="utf-8"))
        if marker["archive_checksum"] != site["checksum"]:
            raise ValueError(f"Published checksum changed for {name}.")
        return found
    work = final.with_suffix(".partial")
    work.mkdir()
    found = {}
    with open_remote(f"{API}/files/{name}/content") as response:
        if response.status != 200:
            raise ValueError(f"Expected a complete archive stream for {name}.")
        stream = StreamHash(response)
        with tarfile.open(fileobj=stream, mode="r|", bufsize=1024 * 1024) as archive:
            for member in archive:
                basename = Path(member.name.replace("\\", "/")).name
                if not member.isfile() or basename not in wanted:
                    continue
                if basename in found:
                    raise ValueError(f"Duplicate audio in {name}.")
                path = work / basename
                audio = archive.extractfile(member)
                with path.open("xb") as output:
                    shutil.copyfileobj(audio, output)
                with path.open("rb") as handle:
                    if handle.read(4) != b"fLaC":
                        raise ValueError(f"Invalid FLAC header for {basename}.")
                found[basename] = digest_file(path)
        while stream.read(1024 * 1024):
            pass
        if stream.size != site["size"] or f"md5:{stream.md5.hexdigest()}" != site["checksum"]:
            raise ValueError(f"Official archive size or MD5 mismatch for {name}.")
    (work / "verified-shard.json").write_text(
        json.dumps({"archive_checksum": site["checksum"], "files": found}, indent=2),
        encoding="utf-8",
    )
    work.rename(final)
    return set(found)


def acquire(manifest, root):
    wanted = {row["trial"] + ".flac" for row in manifest["trials"]}
    if len(wanted) != SPEAKERS * PER_CLASS * len(CLASSES) or any(
        not CLIP_ID.fullmatch(name.removesuffix(".flac")) for name in wanted
    ):
        raise ValueError("Unexpected subset manifest.")
    with open_remote(API) as response:
        metadata = json.load(response)
    license_id = metadata["metadata"]["license"]["id"]
    files = {item["key"]: item for item in metadata["files"] if item["key"].startswith("flac_E_")}
    if license_id != "odc-by" or set(files) != set(SHARDS):
        raise ValueError("Unexpected release license or archive inventory.")
    root.mkdir(parents=True, exist_ok=True)
    found = set()
    for shard in SHARDS:
        print(f"Verifying {shard} ({files[shard]['size']:,} bytes)", flush=True)
        extracted = extract_shard(shard, files[shard], root, wanted)
        if found.intersection(extracted):
            raise ValueError("Duplicate selected file across shards.")
        found.update(extracted)
    if found != wanted:
        raise ValueError(f"{len(wanted - found)} selected files missing.")
    print(f"Verified official archives and acquired {len(found)} selected files.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("plan", "acquire"))
    parser.add_argument("--freeze", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--protocol", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--acknowledge-held-out", action="store_true", required=True)
    args = parser.parse_args()
    if args.stage == "plan" and not args.protocol:
        parser.error("plan requires --protocol")
    if args.stage == "acquire" and (not args.out or not args.protocol):
        parser.error("acquire requires --out and --protocol")
    freeze_hash = verify_freeze(args.freeze)
    trials = sample(args.protocol)
    expected = {"record": 14498691, "seed": SEED, "freeze_sha256": freeze_hash, "trials": trials}
    if args.stage == "plan":
        with args.manifest.open("x", encoding="utf-8") as handle:
            json.dump(expected, handle, indent=2)
        print(f"Manifest SHA-256: {digest_file(args.manifest)}")
    else:
        if json.loads(args.manifest.read_text(encoding="utf-8")) != expected:
            raise ValueError("Manifest does not match the frozen artifacts and sampling plan.")
        acquire(expected, args.out)


if __name__ == "__main__":
    main()
