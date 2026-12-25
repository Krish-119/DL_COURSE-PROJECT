"""Extract a complete local corpus ZIP without overwriting an existing extraction."""

import argparse
import os
import shutil
import stat
import zipfile
from pathlib import Path, PurePosixPath


def extract(archive, destination):
    temporary = destination.with_name(destination.name + ".extracting")
    if destination.exists():
        raise FileExistsError(destination)
    with zipfile.ZipFile(archive) as corpus:
        entries = corpus.infolist()
        if not entries:
            raise ValueError("Corpus archive is empty.")
        for entry in entries:
            name = PurePosixPath(entry.filename)
            if name.is_absolute() or ".." in name.parts or ":" in entry.filename or "\\" in entry.filename:
                raise ValueError(f"Invalid archive member: {entry.filename}")
            if stat.S_ISLNK(entry.external_attr >> 16):
                raise ValueError(f"Unexpected symbolic link: {entry.filename}")
        if shutil.disk_usage(destination.parent).free <= sum(entry.file_size for entry in entries):
            raise OSError("Insufficient free space to extract this corpus.")
        temporary.mkdir()
        corpus.extractall(temporary)
    os.rename(temporary, destination)
    print(f"{len(entries)} entries passed ZIP CRC validation and extracted to {destination}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    extract(args.archive.resolve(), args.destination.resolve())
