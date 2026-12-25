"""Build and verify the two V2 release archives from explicit file allowlists."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]
HANDOFF = ROOT / "HANDOFF_V2"
APP_FILES = (
    "v2/server.py", "v2/launch-demo.cmd", "v2/README.md", "v2/requirements.txt",
    "v2/smoke_test.py", "v2/verify_release.py", "v2/web/index.html",
    "v2/web/style.css", "v2/web/app.js", "v2/web/*.woff2", "v2/web/*.svg",
    "detector/*.py", "detector/upstream/*.py", "detector/upstream/*.conf",
    "detector/upstream/LICENSE", "detector/upstream/REVISION",
    "checkpoints/B0/weights.pt", "checkpoints/B0/metadata.json",
    "checkpoints/B0/calibration.json", "checkpoints/M1/weights.pt",
    "checkpoints/M1/metadata.json", "checkpoints/M1/calibration.json",
    "output/benchmarks/official-asvspoof2019/report/*/*.png",
    "output/benchmarks/official-asvspoof2019/report/*/metrics.json",
    "output/benchmarks/official-asvspoof2019/report/comparison.json",


    "output/benchmarks/official-asvspoof2019/freeze/training-curves.png",
    "output/benchmarks/in-the-wild/compare/*/*.png",
    "output/benchmarks/in-the-wild/compare/*/metrics.json",
    "output/benchmarks/in-the-wild/compare/comparison.json",
    "output/checkpoint-verification.json",
    "output/final-academic-report.md", "output/final-itw-report.md",
)
DOC_NAMES = (
    "backend.md", "frontend.md", "analysis.md", "m2.md", "independent.md", "HANDOFF_V2.md", "PROJECT_STATUS_V2.md", "NEXT_TASKS.md",
    "ARCHITECTURE_V2.md", "EXPERIMENT_MATRIX_V2.csv", "DATASET_MANIFEST.csv",
    "ENVIRONMENT.md", "MODEL_CHECKPOINTS.json", "RESULTS.json", "UI_SPECIFICATION.md",
    "KNOWN_ISSUES.md", "ACCEPTANCE_CHECKLIST.md",
    "ACADEMIC_REPORT_V2.md", "CHANGE_INVENTORY.md", "CONTINUATION_PROMPT.txt",
)
DOC_FILES = tuple(f"HANDOFF_V2/{name}" for name in DOC_NAMES) + DOC_NAMES[1:]
HANDOFF_FILES = (
    "HANDOFF_V2/frontend-smoke.cjs", "v2/independent/acquire_asvspoof5.py", "v2/independent/.gitignore", "v2/m2/*.py", "v2/m2/*.json", "v2/m2/*.md", "v2/m2/*.ipynb",
    "v2/research/failure_analysis.py", "v2/research/*.md", "v2/research/*.csv", "v2/research/*.json",
    "output/benchmarks/official-asvspoof2019/official-la-test.csv",
    "output/benchmarks/official-asvspoof2019/freeze/*.json",
    "research/*.md", "DATASETS.md", "VERIFICATION.md",
    "tools/kaggle_train.py", "tools/verify_artifact.py", "tools/score_checkpoints.py",
    "tools/benchmark.py", "tools/post_freeze_finish.py", "tools/kaggle_preflight.py",
    "tests/test_model_and_data.py", "tests/test_inference.py", "tests/test_evaluate.py",
)


def expand(patterns: tuple[str, ...]) -> list[Path]:
    return sorted({
        path.relative_to(ROOT)
        for pattern in patterns for path in ROOT.glob(pattern)
        if path.is_file() and path.resolve().is_relative_to(ROOT) and not path.is_symlink()
    })


def build(name: str, paths: list[Path]) -> dict:
    target = HANDOFF / name
    temporary = target.with_suffix(".tmp")
    inventory = {
        relative.as_posix(): hashlib.sha256((ROOT / relative).read_bytes()).hexdigest()
        for relative in paths
    }
    with zipfile.ZipFile(temporary, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for relative in paths:
            archive.write(ROOT / relative, relative.as_posix())
        archive.writestr("FILE_INVENTORY.json", json.dumps(inventory, indent=2) + "\n")
    with zipfile.ZipFile(temporary) as archive:
        assert archive.testzip() is None
        assert archive.namelist() == [*inventory, "FILE_INVENTORY.json"]
        assert all(hashlib.sha256(archive.read(name)).hexdigest() == digest for name, digest in inventory.items())
        for model in ("B0", "M1"):
            prefix = f"checkpoints/{model}"
            metadata = json.loads(archive.read(f"{prefix}/metadata.json"))
            assert hashlib.sha256(archive.read(f"{prefix}/weights.pt")).hexdigest() == metadata["sha256"]
    temporary.replace(target)
    return {
        "archive": name, "files": len(paths) + 1, "bytes": target.stat().st_size,
        "sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
    }


def read_json(path: str):
    return json.loads((ROOT / path).read_text(encoding="utf-8-sig"))


def refresh_evidence() -> None:
    models = {}
    for name, version in (("B0", "384730896"), ("M1", "384752375")):
        prefix = f"checkpoints/{name}"
        models[name] = {
            **read_json(f"{prefix}/metadata.json"), "kaggle_version": version,
            "weights": f"{prefix}/weights.pt", "calibration": f"{prefix}/calibration.json",
            "weight_bytes": (ROOT / f"{prefix}/weights.pt").stat().st_size,
            "status": "verified",
        }
    run_status = HANDOFF / "M2_RUN.json"
    models["M2"] = json.loads(run_status.read_text(encoding="utf-8-sig")) if run_status.is_file() else {
        "status": "pending", "local_checkpoint": None,
    }
    reports = {}
    base = "output/benchmarks"
    for dataset, path in (
        ("ASVspoof 2019 LA Eval", "official-asvspoof2019/report"),
        ("In-the-Wild audit", "in-the-wild/compare"),
    ):
        reports[dataset] = {
            "role": "historical",
            **{name: read_json(f"{base}/{path}/{name}/metrics.json") for name in ("B0", "M1")},
            "comparison": read_json(f"{base}/{path}/comparison.json"),
        }
    reports["independent"] = {"status": "pending", "preferred_dataset": "ASVspoof 5"}
    reports["checkpoint_cpu_timing"] = read_json("output/checkpoint-verification.json")
    for filename, data in (("MODEL_CHECKPOINTS.json", models), ("RESULTS.json", reports)):
        (HANDOFF / filename).write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke-extracted", action="store_true")
    args = parser.parse_args()
    HANDOFF.mkdir(exist_ok=True)
    refresh_evidence()
    app_paths = expand(APP_FILES)
    required = {"v2/web/index.html", "v2/web/app.js", "v2/web/style.css", "v2/launch-demo.cmd"}
    missing = required - {path.as_posix() for path in app_paths}
    if missing:
        parser.error("Missing app files: " + ", ".join(sorted(missing)))
    reports = [
        build("Audio-Deepfake-Detection-V2.zip", app_paths),
        build("Antigravity-Handoff-V2.zip", expand(APP_FILES + DOC_FILES + HANDOFF_FILES + ("HANDOFF_V2/M2_RUN.json",))),
    ]
    if args.smoke_extracted:
        with tempfile.TemporaryDirectory(prefix="audio-v2-release-") as directory:
            with zipfile.ZipFile(HANDOFF / reports[0]["archive"]) as archive:
                archive.extractall(directory)
            subprocess.run([sys.executable, "-m", "v2.smoke_test"], cwd=directory, check=True)
            reports[0]["extracted_smoke"] = "passed"
    (HANDOFF / "RELEASE_VERIFICATION.json").write_text(json.dumps(reports, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(reports, indent=2))


if __name__ == "__main__":
    main()
