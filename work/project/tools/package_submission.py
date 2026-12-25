"""Stage official Kaggle outputs (when exported) and build a reproducible submission ZIP."""

from __future__ import annotations

import argparse
import hashlib
import shutil
import zipfile
from pathlib import Path

FIXED_ZIP_TIME = (2026, 12, 19, 0, 0, 0)

INCLUDE_ROOT_FILES = (
    "README.md",
    "requirements.txt",
    "DATASETS.md",
    "VERIFICATION.md",
    "PROJECT_STATUS.md",
    "HANDOFF.md",
    "app.py",
    "launch-demo.cmd",
)
INCLUDE_DIRS = (
    "detector",
    "tools",
    "tests",
    "notebooks",
    "research",
    "checkpoints/B0",
    "checkpoints/M1",
    "output/benchmarks",
    "runs/eval-kaggle-384850641-provenance",
)
INCLUDE_REPORT_FILES = (
    "output/final-academic-report.md",
    "output/final-itw-report.md",
    "output/preliminary-academic-report.md",
    "output/checkpoint-verification.json",
)

EXCLUDED_DIR_NAMES = {"__pycache__", ".pytest_cache", ".git", "data", "runtime"}
EXCLUDED_SUFFIXES = {
    ".wav", ".flac", ".mp3", ".ogg", ".m4a", ".zip", ".part",
    ".pyc", ".pyo", ".key", ".pem", ".p12", ".pfx",
}
EXCLUDED_FILENAMES = {".env", "kaggle.json", "credentials.json"}


def _is_allowed(path: Path) -> bool:
    if any(part in EXCLUDED_DIR_NAMES for part in path.parts):
        return False
    if path.name.lower() in EXCLUDED_FILENAMES:
        return False
    if path.suffix.lower() in EXCLUDED_SUFFIXES:
        return False
    return True


def stage_official_outputs(official_dir: Path, dest_dir: Path, local_itw_dir: Path) -> None:
    """Stage official Kaggle results and verify calibration digest parity."""
    if not official_dir.is_dir():
        raise FileNotFoundError(f"Official export directory not found: {official_dir}")

    for name, local_name in (("B0-cal.json", "b0_calibration.json"), ("M1-cal.json", "m1_calibration.json")):
        matches = list(official_dir.rglob(name))
        local_cal = local_itw_dir / local_name
        if matches and local_cal.is_file():
            if matches[0].read_bytes() != local_cal.read_bytes():
                raise ValueError(f"Calibration parity mismatch for {name} vs {local_cal}")
            print(f"Verified byte-for-byte calibration parity: {name}", flush=True)

    dest_dir.mkdir(parents=True, exist_ok=True)
    staged = 0
    for item in sorted(official_dir.rglob("*")):
        if not item.is_file() or not _is_allowed(item):
            continue
        if item.suffix.lower() in {".json", ".png", ".md", ".csv"}:
            rel = item.relative_to(official_dir)
            target = dest_dir / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(item, target)
            staged += 1
    print(f"Staged {staged} official evaluation files into {dest_dir}", flush=True)


def collect_package_files(root: Path) -> list[Path]:
    files: set[Path] = set()
    for rel in (*INCLUDE_ROOT_FILES, *INCLUDE_REPORT_FILES):
        p = root / rel
        if p.is_file() and _is_allowed(p.relative_to(root)):
            files.add(p)
    for rel_dir in INCLUDE_DIRS:
        d = root / rel_dir
        if not d.is_dir():
            continue
        for p in d.rglob("*"):
            if p.is_file() and _is_allowed(p.relative_to(root)):
                files.add(p)
    return sorted(files, key=lambda p: p.relative_to(root).as_posix())


def build_zip(root: Path, out_zip: Path, dry_run: bool = False) -> None:
    files = collect_package_files(root)
    total_bytes = sum(p.stat().st_size for p in files)
    if dry_run:
        print(f"Dry run: {len(files)} files, {total_bytes / (1024 * 1024):.2f} MiB uncompressed -> {out_zip}")
        return

    out_zip.parent.mkdir(parents=True, exist_ok=True)
    tmp_zip = out_zip.with_suffix(".zip.part")
    with zipfile.ZipFile(tmp_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for p in files:
            arcname = p.relative_to(root).as_posix()
            info = zipfile.ZipInfo(arcname, date_time=FIXED_ZIP_TIME)
            info.compress_type = zipfile.ZIP_DEFLATED
            zf.writestr(info, p.read_bytes())
    tmp_zip.replace(out_zip)
    digest = hashlib.sha256(out_zip.read_bytes()).hexdigest()
    print(f"Wrote {out_zip} ({len(files)} files, {out_zip.stat().st_size / (1024 * 1024):.2f} MiB, sha256={digest})")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--out", type=Path, default=Path("output/submission-package.zip"))
    parser.add_argument("--official-dir", type=Path, help="Optional runs/eval-kaggle-384850641/eval-output dir to stage first.")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    root = args.root.resolve()
    if args.official_dir:
        stage_official_outputs(
            args.official_dir.resolve(),
            root / "output" / "benchmarks" / "official-asvspoof2019",
            root / "output" / "benchmarks" / "in-the-wild",
        )
    build_zip(root, args.out.resolve(), dry_run=args.dry_run)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
