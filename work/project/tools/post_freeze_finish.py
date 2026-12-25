"""Post-freeze persistent finish runner: verify frozen cal, score sealed ITW test, compare, and stage demo."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

ITW_MANIFEST_SHA256 = "57322c133f92610edc3f2256157fd44c1dbe770d3585dd726d0f127cb8352ec5"


def sha256(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def run_step(cmd: list[str]) -> None:
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def _verify_cal_json(cal_path: Path, weights_path: Path, expected_variant: str) -> dict:
    data = json.loads(cal_path.read_text(encoding="utf-8"))
    w_sha = sha256(weights_path)
    if data.get("weights_sha256") != w_sha:
        raise ValueError(
            f"{expected_variant} calibration weights_sha256 mismatch: "
            f"expected {w_sha}, got {data.get('weights_sha256')}"
        )
    if not data.get("valid", False):
        raise ValueError(f"{expected_variant} calibration is not valid: {data.get('reason')}")
    return data


def _scores_match_freeze(scores_dir: Path, freeze_payload: dict) -> bool:
    scoring_path = scores_dir / "scoring.json"
    b0_csv = scores_dir / "B0-scores.csv"
    m1_csv = scores_dir / "M1-scores.csv"
    if not (scoring_path.is_file() and b0_csv.is_file() and m1_csv.is_file()):
        return False
    att = json.loads(scoring_path.read_text(encoding="utf-8"))
    if att.get("manifest_sha256") != freeze_payload["manifest_sha256"]:
        return False
    models = att.get("models", {})
    if sorted(m.get("sha256", "") for m in models.values()) != sorted(freeze_payload["weights_sha256"]):
        return False
    for variant, csv_path in (("B0", b0_csv), ("M1", m1_csv)):
        if models.get(variant, {}).get("scores_sha256") != sha256(csv_path):
            return False
    return True


def _compare_official_freeze(official_dir: Path, b0_cal_json: Path, m1_cal_json: Path) -> None:
    for name, local_path in (("B0-cal.json", b0_cal_json), ("M1-cal.json", m1_cal_json)):
        matches = list(official_dir.rglob(name))
        if not matches:
            raise FileNotFoundError(f"Official freeze missing {name} under {official_dir}")
        official_bytes = matches[0].read_bytes()
        local_bytes = local_path.read_bytes()
        if official_bytes != local_bytes:
            raise ValueError(
                f"Byte-for-byte mismatch for {name}: "
                f"local={hashlib.sha256(local_bytes).hexdigest()} vs "
                f"official={hashlib.sha256(official_bytes).hexdigest()}"
            )
        print(f"Verified byte-for-byte parity for {name} (sha256={sha256(local_path)})", flush=True)


def _watch_for_path(target: Path, timeout_sec: int, poll_sec: int = 15) -> bool:
    deadline = time.monotonic() + timeout_sec
    while time.monotonic() < deadline:
        if target.exists():
            return True
        time.sleep(poll_sec)
    return target.exists()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--b0-weights", type=Path, default=Path("runs/b0-kaggle-384730896/b0-s7-e6/epoch-005/weights.pt"))
    parser.add_argument("--m1-weights", type=Path, default=Path("runs/m1-kaggle-384752375/m1-s7-e6/epoch-006/weights.pt"))
    parser.add_argument("--b0-cal-json", type=Path, default=Path("runs/eval-kaggle-384850641-provenance/freeze/B0-cal.json"))
    parser.add_argument("--m1-cal-json", type=Path, default=Path("runs/eval-kaggle-384850641-provenance/freeze/M1-cal.json"))
    parser.add_argument("--b0-cal-scores", type=Path, help="Optional raw B0 cal scores CSV (if not using --b0-cal-json).")
    parser.add_argument("--m1-cal-scores", type=Path, help="Optional raw M1 cal scores CSV (if not using --m1-cal-json).")
    parser.add_argument("--test-manifest", type=Path, default=Path("data/in-the-wild-audit/test.csv"))
    parser.add_argument("--expected-manifest-sha256", default=ITW_MANIFEST_SHA256)
    parser.add_argument("--test-data", type=Path, default=Path("data/in-the-wild-audit"))
    parser.add_argument("--out-root", type=Path, default=Path("output/benchmarks/in-the-wild"))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--official-dir", type=Path, help="Optional extracted official Kaggle eval dir for byte-for-byte cal parity check.")
    parser.add_argument("--watch-official-sec", type=int, default=0, help="Optional seconds to wait for --official-dir before exiting.")
    args = parser.parse_args()

    out = args.out_root
    out.mkdir(parents=True, exist_ok=True)
    b0_cal_out = out / "b0_calibration.json"
    m1_cal_out = out / "m1_calibration.json"
    freeze_json = out / "freeze.json"
    scores_dir = out / "test_scores"
    compare_dir = out / "compare"

    manifest_sha = sha256(args.test_manifest)
    if args.expected_manifest_sha256 and manifest_sha != args.expected_manifest_sha256:
        raise ValueError(
            f"Test manifest SHA-256 mismatch: expected {args.expected_manifest_sha256}, got {manifest_sha}"
        )

    # 1. Obtain or verify grouped calibration for both models before any test scoring
    if args.b0_cal_scores and args.m1_cal_scores:
        if not b0_cal_out.is_file():
            run_step([sys.executable, "tools/benchmark.py", "calibrate", "--scores", str(args.b0_cal_scores), "--weights", str(args.b0_weights), "--out", str(b0_cal_out)])
        if not m1_cal_out.is_file():
            run_step([sys.executable, "tools/benchmark.py", "calibrate", "--scores", str(args.m1_cal_scores), "--weights", str(args.m1_weights), "--out", str(m1_cal_out)])
    else:
        _verify_cal_json(args.b0_cal_json, args.b0_weights, "B0")
        _verify_cal_json(args.m1_cal_json, args.m1_weights, "M1")
        shutil.copy2(args.b0_cal_json, b0_cal_out)
        shutil.copy2(args.m1_cal_json, m1_cal_out)

    # 2. Write or verify immutable freeze record
    freeze_payload = {
        "manifest_sha256": manifest_sha,
        "weights_sha256": sorted([sha256(args.b0_weights), sha256(args.m1_weights)]),
        "calibration_sha256": {
            "B0": sha256(b0_cal_out),
            "M1": sha256(m1_cal_out),
        },
    }
    if freeze_json.is_file():
        existing_freeze = json.loads(freeze_json.read_text(encoding="utf-8"))
        if existing_freeze != freeze_payload:
            raise ValueError(f"Existing freeze.json differs from current inputs: {freeze_json}")
        print(f"Reusing verified freeze record: {freeze_json}", flush=True)
    else:
        freeze_json.write_text(json.dumps(freeze_payload, indent=2), encoding="utf-8")
        print(f"Wrote freeze record: {freeze_json}", flush=True)

    # 3. Score sealed independent test once (reuse if already completed & hash-verified)
    if _scores_match_freeze(scores_dir, freeze_payload):
        print(f"Reusing verified test scores in {scores_dir}", flush=True)
    else:
        if scores_dir.exists():
            raise FileExistsError(f"{scores_dir} exists but failed freeze hash check; inspect manually.")
        run_step([
            sys.executable, "tools/score_checkpoints.py",
            "--weights", str(args.b0_weights), str(args.m1_weights),
            "--manifest", str(args.test_manifest),
            "--data", str(args.test_data),
            "--split", "test",
            "--freeze", str(freeze_json),
            "--out", str(scores_dir),
            "--device", args.device,
            "--batch", str(args.batch),
            "--workers", str(args.workers),
        ])

    # 4. Generate paired comparison & plots (reuse if already completed)
    comparison_json = compare_dir / "comparison.json"
    if comparison_json.is_file():
        comp_data = json.loads(comparison_json.read_text(encoding="utf-8"))
        if comp_data.get("freeze_sha256") != sha256(freeze_json):
            raise ValueError("Existing comparison.json freeze_sha256 does not match freeze.json")
        print(f"Reusing verified paired comparison in {compare_dir}", flush=True)
    else:
        run_step([
            sys.executable, "tools/benchmark.py", "compare",
            "--b0", str(scores_dir / "B0-scores.csv"),
            "--m1", str(scores_dir / "M1-scores.csv"),
            "--b0-cal", str(b0_cal_out),
            "--m1-cal", str(m1_cal_out),
            "--freeze", str(freeze_json),
            "--scoring", str(scores_dir / "scoring.json"),
            "--name", "In-the-Wild (1200-trial audit)",
            "--out", str(compare_dir),
        ])

    # 5. Stage verified B0 & M1 bundles into checkpoints/ for offline Streamlit demo
    for variant, w_path, cal_path in (
        ("B0", args.b0_weights, b0_cal_out),
        ("M1", args.m1_weights, m1_cal_out),
    ):
        dest = Path("checkpoints") / variant
        dest.mkdir(parents=True, exist_ok=True)
        shutil.copy2(w_path, dest / "weights.pt")
        shutil.copy2(w_path.with_name("metadata.json"), dest / "metadata.json")
        shutil.copy2(cal_path, dest / "calibration.json")

    # 6. Optional official Kaggle archive byte-for-byte calibration parity check
    if args.official_dir:
        if args.watch_official_sec > 0 and not args.official_dir.exists():
            print(f"Watching for {args.official_dir} (timeout {args.watch_official_sec}s)...", flush=True)
            if not _watch_for_path(args.official_dir, args.watch_official_sec):
                print(f"Official dir not present after {args.watch_official_sec}s; exiting cleanly.", flush=True)
                return 0
        if args.official_dir.exists():
            _compare_official_freeze(args.official_dir, b0_cal_out, m1_cal_out)

    print("Post-freeze finish complete. Launch offline demo with launch-demo.cmd.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
