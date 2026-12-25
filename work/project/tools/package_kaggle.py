"""Bundle repository source into a portable, private-draft Kaggle notebook."""

import argparse
import base64
import io
import json
from pathlib import Path
import zipfile


def _bundle_source(files):
    bundle = io.BytesIO()
    with zipfile.ZipFile(bundle, "w", zipfile.ZIP_DEFLATED) as archive:
        for file in files:
            if file.is_file():
                archive.write(file, file.as_posix())
            elif file.name == "model.py":
                raise FileNotFoundError(file)
    return base64.b64encode(bundle.getvalue()).decode()


def _write_notebook(path, title, readme, code, overwrite=False):
    notebook = {
        "nbformat": 4, "nbformat_minor": 5,
        "metadata": {"accelerator": "GPU", "kernelspec": {
            "display_name": "Python 3", "language": "python", "name": "python3"}},
        "cells": [
            {"cell_type": "markdown", "id": "readme", "metadata": {}, "source": [f"# {title}\n", readme]},
            {"cell_type": "code", "id": "run", "metadata": {}, "execution_count": None,
             "outputs": [], "source": code.splitlines(keepends=True)},
        ],
    }
    path.parent.mkdir(exist_ok=True)
    mode = "w" if overwrite else "x"
    with path.open(mode, encoding="utf-8") as file:
        json.dump(notebook, file, indent=1)
    print(path)


def _calibrate_code(encoded):
    return f'''import base64, hashlib, io, json, subprocess, sys, zipfile
from pathlib import Path

project = Path("/kaggle/working/source")
project.mkdir(exist_ok=True)
with zipfile.ZipFile(io.BytesIO(base64.b64decode({encoded!r}))) as archive:
    archive.extractall(project)

def find_run(name):
    matches = [p for p in Path("/kaggle/input").rglob("best.json") if p.parent.name == name]
    if not matches:
        matches = [p for p in Path("/kaggle/input").rglob("best.json") if name in str(p)]
    assert len(matches) == 1, f"Expected exactly one {{name}} output under /kaggle/input, found {{matches}}"
    return matches[0].parent

b0_dir = find_run("b0-s7-e6")
m1_dir = find_run("m1-s7-e6")

def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

for split in ("train.csv", "select.csv", "cal.csv"):
    assert sha256(b0_dir / split) == sha256(m1_dir / split), f"Manifest mismatch for {{split}}"

dev_dirs = list(Path("/kaggle/input").rglob("ASVspoof2019_LA_dev"))
assert dev_dirs, "Attach awsaf49/asvpoof-2019-dataset to this private notebook."
dataset = dev_dirs[0].parent

b0_best = json.loads((b0_dir / "best.json").read_text(encoding="utf-8"))
m1_best = json.loads((m1_dir / "best.json").read_text(encoding="utf-8"))
b0_weights = b0_dir / b0_best["artifact"] / "weights.pt"
m1_weights = m1_dir / m1_best["artifact"] / "weights.pt"

cal_scores = Path("/kaggle/working/cal-scores")
subprocess.run([
    sys.executable, "-u", "-m", "tools.score_checkpoints",
    "--weights", str(b0_weights), str(m1_weights),
    "--manifest", str(b0_dir / "cal.csv"),
    "--data", str(dataset),
    "--split", "cal",
    "--out", str(cal_scores),
], cwd=project, check=True)

freeze_dir = Path("/kaggle/working/freeze")
freeze_dir.mkdir(parents=True, exist_ok=True)
for variant, w_path in (("B0", b0_weights), ("M1", m1_weights)):
    subprocess.run([
        sys.executable, "-u", "-m", "tools.benchmark", "calibrate",
        "--scores", str(cal_scores / f"{{variant}}-scores.csv"),
        "--weights", str(w_path),
        "--out", str(freeze_dir / f"{{variant}}-cal.json"),
    ], cwd=project, check=True)

subprocess.run([
    sys.executable, "-u", "-m", "tools.benchmark", "training-plot",
    "--runs", str(b0_dir), str(m1_dir),
    "--out", str(freeze_dir / "training-curves.png"),
], cwd=project, check=True)

freeze = {{
    "weights_sha256": [sha256(b0_weights), sha256(m1_weights)],
    "calibration_sha256": {{
        "B0": sha256(freeze_dir / "B0-cal.json"),
        "M1": sha256(freeze_dir / "M1-cal.json"),
    }},
    "manifests_sha256": {{
        split.removesuffix(".csv"): sha256(b0_dir / split)
        for split in ("train.csv", "select.csv", "cal.csv")
    }},
    "variants": {{
        "B0": {{"epoch": b0_best["epoch"], "artifact": b0_best["artifact"], "weights_sha256": sha256(b0_weights)}},
        "M1": {{"epoch": m1_best["epoch"], "artifact": m1_best["artifact"], "weights_sha256": sha256(m1_weights)}},
    }},
}}
(freeze_dir / "freeze.json").write_text(json.dumps(freeze, indent=2), encoding="utf-8")
print("Frozen calibration written to", freeze_dir)
'''


def _eval_code(encoded):
    return f'''import base64, csv, hashlib, io, json, subprocess, sys, zipfile
from pathlib import Path

project = Path("/kaggle/working/source")
project.mkdir(exist_ok=True)
with zipfile.ZipFile(io.BytesIO(base64.b64decode({encoded!r}))) as archive:
    archive.extractall(project)

def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

freeze_files = list(Path("/kaggle/input").rglob("freeze.json"))
assert len(freeze_files) == 1, f"Refusing to score: expected 1 freeze.json under /kaggle/input, found {{freeze_files}}"
freeze_dir = freeze_files[0].parent
freeze = json.loads(freeze_files[0].read_text(encoding="utf-8"))
b0_cal = freeze_dir / "B0-cal.json"
m1_cal = freeze_dir / "M1-cal.json"
assert b0_cal.is_file() and m1_cal.is_file(), "Refusing to score: missing B0-cal.json or M1-cal.json."
assert sha256(b0_cal) == freeze["calibration_sha256"]["B0"], "B0-cal.json SHA-256 mismatch with freeze.json."
assert sha256(m1_cal) == freeze["calibration_sha256"]["M1"], "M1-cal.json SHA-256 mismatch with freeze.json."

def find_weights(variant, expected_sha):
    for p in Path("/kaggle/input").rglob("weights.pt"):
        meta = p.with_name("metadata.json")
        if meta.is_file() and json.loads(meta.read_text(encoding="utf-8")).get("variant") == variant:
            if sha256(p) == expected_sha:
                return p
    raise FileNotFoundError(f"Refusing to score: missing {{variant}} weights matching {{expected_sha}}")

b0_weights = find_weights("B0", freeze["variants"]["B0"]["weights_sha256"])
m1_weights = find_weights("M1", freeze["variants"]["M1"]["weights_sha256"])

eval_dirs = list(Path("/kaggle/input").rglob("ASVspoof2019_LA_eval"))
keys_files = list(Path("/kaggle/input").rglob("ASVspoof2019.LA.cm.eval.trl.txt"))
asv_files = list(Path("/kaggle/input").rglob("ASVspoof2019.LA.asv.eval.gi.trl.scores.txt"))
assert eval_dirs and keys_files and asv_files, "Attach awsaf49/asvpoof-2019-dataset for official LA eval."
dataset = eval_dirs[0].parent

out_root = Path("/kaggle/working/official-eval")
out_root.mkdir(parents=True, exist_ok=True)
manifest_path = out_root / "test.csv"
with manifest_path.open("w", newline="", encoding="utf-8") as handle:
    writer = csv.writer(handle)
    writer.writerow(["path", "label", "trial_id", "speaker", "generator", "split", "group_id"])
    for line in keys_files[0].read_text(encoding="utf-8").splitlines():
        speaker, utt, _, attack, label = line.split()
        rel = f"ASVspoof2019_LA_eval/flac/{{utt}}.flac"
        writer.writerow([rel, int(label == "bonafide"), utt, speaker, attack, "test", speaker])

eval_freeze = dict(freeze, manifest_sha256=sha256(manifest_path))
eval_freeze_path = out_root / "eval-freeze.json"
eval_freeze_path.write_text(json.dumps(eval_freeze, indent=2), encoding="utf-8")

scores_dir = out_root / "scores"
subprocess.run([
    sys.executable, "-u", "-m", "tools.score_checkpoints",
    "--weights", str(b0_weights), str(m1_weights),
    "--manifest", str(manifest_path),
    "--data", str(dataset),
    "--split", "test",
    "--freeze", str(eval_freeze_path),
    "--out", str(scores_dir),
], cwd=project, check=True)

subprocess.run([
    sys.executable, "-u", "-m", "tools.benchmark", "compare",
    "--b0", str(scores_dir / "B0-scores.csv"),
    "--m1", str(scores_dir / "M1-scores.csv"),
    "--b0-cal", str(b0_cal),
    "--m1-cal", str(m1_cal),
    "--freeze", str(eval_freeze_path),
    "--scoring", str(scores_dir / "scoring.json"),
    "--name", "ASVspoof 2019 LA Eval",
    "--keys", str(keys_files[0]),
    "--asv", str(asv_files[0]),
    "--out", str(out_root / "report"),
], cwd=project, check=True)
'''


def _combined_eval_code(encoded):
    return f'''import base64, csv, hashlib, io, json, shutil, subprocess, sys, zipfile
from pathlib import Path

project = Path("/kaggle/working/source")
project.mkdir(exist_ok=True)
with zipfile.ZipFile(io.BytesIO(base64.b64decode({encoded!r}))) as archive:
    archive.extractall(project)

def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def find_run(name):
    matches = [p for p in Path("/kaggle/input").rglob("best.json") if p.parent.name == name]
    if not matches:
        matches = [p for p in Path("/kaggle/input").rglob("best.json") if name in str(p)]
    assert len(matches) == 1, f"Expected exactly one {{name}} output under /kaggle/input, found {{matches}}"
    return matches[0].parent

# Gate 1: Validate best pointers, checkpoints, metadata, and manifest parity
b0_dir = find_run("b0-s7-e6")
m1_dir = find_run("m1-s7-e6")
for split in ("train.csv", "select.csv", "cal.csv"):
    assert sha256(b0_dir / split) == sha256(m1_dir / split), f"Manifest mismatch for {{split}}"

def verified_best(run_dir, expected_variant):
    best = json.loads((run_dir / "best.json").read_text(encoding="utf-8"))
    ep_dir = run_dir / best["artifact"]
    w_path = ep_dir / "weights.pt"
    meta = json.loads((ep_dir / "metadata.json").read_text(encoding="utf-8"))
    assert meta["variant"] == expected_variant, f"Expected {{expected_variant}}, got {{meta['variant']}}"
    digest = sha256(w_path)
    assert digest == meta["sha256"], f"SHA-256 mismatch for {{w_path}}"
    return best, w_path, digest

b0_best, b0_weights, b0_sha = verified_best(b0_dir, "B0")
m1_best, m1_weights, m1_sha = verified_best(m1_dir, "M1")

dev_dirs = list(Path("/kaggle/input").rglob("ASVspoof2019_LA_dev"))
eval_dirs = list(Path("/kaggle/input").rglob("ASVspoof2019_LA_eval"))
keys_files = list(Path("/kaggle/input").rglob("ASVspoof2019.LA.cm.eval.trl.txt"))
asv_files = list(Path("/kaggle/input").rglob("ASVspoof2019.LA.asv.eval.gi.trl.scores.txt"))
assert dev_dirs and eval_dirs and keys_files and asv_files, "Attach awsaf49/asvpoof-2019-dataset."
dataset = dev_dirs[0].parent

# Gate 2: Grouped development-only calibration on cal.csv and freeze artifacts
out_root = Path("/kaggle/working/eval-output")
freeze_dir = out_root / "freeze"
cal_scores = out_root / "cal-scores"
freeze_dir.mkdir(parents=True, exist_ok=True)

if not (cal_scores / "scoring.json").is_file():
    shutil.rmtree(cal_scores, ignore_errors=True)
    subprocess.run([
        sys.executable, "-u", "-m", "tools.score_checkpoints",
        "--weights", str(b0_weights), str(m1_weights),
        "--manifest", str(b0_dir / "cal.csv"),
        "--data", str(dataset),
        "--split", "cal",
        "--out", str(cal_scores),
    ], cwd=project, check=True)

for variant, w_path in (("B0", b0_weights), ("M1", m1_weights)):
    cal_out = freeze_dir / f"{{variant}}-cal.json"
    if not cal_out.is_file():
        subprocess.run([
            sys.executable, "-u", "-m", "tools.benchmark", "calibrate",
            "--scores", str(cal_scores / f"{{variant}}-scores.csv"),
            "--weights", str(w_path),
            "--out", str(cal_out),
        ], cwd=project, check=True)

subprocess.run([
    sys.executable, "-u", "-m", "tools.benchmark", "training-plot",
    "--runs", str(b0_dir), str(m1_dir),
    "--out", str(freeze_dir / "training-curves.png"),
], cwd=project, check=True)

manifest_path = out_root / "official-la-test.csv"
with manifest_path.open("w", newline="", encoding="utf-8") as handle:
    writer = csv.writer(handle)
    writer.writerow(["path", "label", "trial_id", "speaker", "generator", "split", "group_id"])
    for line in keys_files[0].read_text(encoding="utf-8").splitlines():
        speaker, utt, _, attack, label = line.split()
        writer.writerow([f"ASVspoof2019_LA_eval/flac/{{utt}}.flac", int(label == "bonafide"), utt, speaker, attack, "test", speaker])

b0_cal = freeze_dir / "B0-cal.json"
m1_cal = freeze_dir / "M1-cal.json"
assert b0_cal.is_file() and m1_cal.is_file(), "Calibration gate failed: missing cal JSONs."
freeze = {{
    "manifest_sha256": sha256(manifest_path),
    "weights_sha256": [b0_sha, m1_sha],
    "calibration_sha256": {{"B0": sha256(b0_cal), "M1": sha256(m1_cal)}},
    "manifests_sha256": {{s.removesuffix(".csv"): sha256(b0_dir / s) for s in ("train.csv", "select.csv", "cal.csv")}},
    "variants": {{
        "B0": {{"epoch": b0_best["epoch"], "artifact": b0_best["artifact"], "weights_sha256": b0_sha}},
        "M1": {{"epoch": m1_best["epoch"], "artifact": m1_best["artifact"], "weights_sha256": m1_sha}},
    }},
}}
freeze_path = freeze_dir / "freeze.json"
freeze_path.write_text(json.dumps(freeze, indent=2), encoding="utf-8")

# Save one development audio fixture (ODC-By) for demo verification
with (b0_dir / "cal.csv").open(newline="", encoding="utf-8") as handle:
    first_dev = next(csv.DictReader(handle))
fixture_dir = out_root / "demo-fixture"
fixture_dir.mkdir(parents=True, exist_ok=True)
shutil.copy2(dataset / first_dev["path"], fixture_dir / Path(first_dev["path"]).name)
(fixture_dir / "fixture.json").write_text(json.dumps(first_dev, indent=2), encoding="utf-8")

# Gate 3: Official 2019 LA 71,237-trial scoring (both CUDA devices used when available)
eval_scores = out_root / "official-scores"
if not (eval_scores / "scoring.json").is_file():
    shutil.rmtree(eval_scores, ignore_errors=True)
    subprocess.run([
        sys.executable, "-u", "-m", "tools.score_checkpoints",
        "--weights", str(b0_weights), str(m1_weights),
        "--manifest", str(manifest_path),
        "--data", str(dataset),
        "--split", "test",
        "--freeze", str(freeze_path),
        "--out", str(eval_scores),
    ], cwd=project, check=True)

report_dir = out_root / "report"
if not (report_dir / "comparison.json").is_file():
    shutil.rmtree(report_dir, ignore_errors=True)
    subprocess.run([
        sys.executable, "-u", "-m", "tools.benchmark", "compare",
        "--b0", str(eval_scores / "B0-scores.csv"),
        "--m1", str(eval_scores / "M1-scores.csv"),
        "--b0-cal", str(b0_cal),
        "--m1-cal", str(m1_cal),
        "--freeze", str(freeze_path),
        "--scoring", str(eval_scores / "scoring.json"),
        "--name", "ASVspoof 2019 LA Eval",
        "--keys", str(keys_files[0]),
        "--asv", str(asv_files[0]),
        "--out", str(report_dir),
    ], cwd=project, check=True)
print("Combined calibration + official LA evaluation complete:", out_root)
'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["train", "calibrate", "eval", "combined-eval"], default="train")
    parser.add_argument("--variant", choices=["B0", "BL", "M1", "ML"], default="B0")
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--train-limit", type=int, default=8192)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--resume-epoch", type=str, default=None, help="Optional epoch-NNN dir name for Kaggle resume")
    args = parser.parse_args()

    if args.mode == "combined-eval":
        files = [
            Path("tools/score_checkpoints.py"), Path("tools/benchmark.py"),
            Path("detector/__init__.py"), Path("detector/data.py"),
            Path("detector/model.py"), Path("detector/evaluate.py"),
            *Path("detector/upstream").glob("*"),
        ]
        encoded = _bundle_source(files)
        _write_notebook(
            Path("notebooks/eval-b0-m1-kaggle.ipynb"),
            "Combined B0 + M1 Calibration and Official ASVspoof 2019 LA Evaluation",
            "Keep this notebook private. Attach awsaf49/asvpoof-2019-dataset and both B0 (b0-s7-e6) and "
            "M1 (m1-s7-e6) output folders. Gate 1 validates manifests & SHA-256s; Gate 2 fits grouped "
            "calibration on cal.csv only and writes freeze artifacts + 1 dev fixture; Gate 3 scores all "
            "71,237 official LA eval trials across available GPUs.\n",
            _combined_eval_code(encoded),
            overwrite=args.overwrite,
        )
        return

    if args.mode == "calibrate":
        files = [
            Path("tools/score_checkpoints.py"), Path("tools/benchmark.py"),
            Path("detector/__init__.py"), Path("detector/data.py"),
            Path("detector/model.py"), Path("detector/evaluate.py"),
            *Path("detector/upstream").glob("*"),
        ]
        encoded = _bundle_source(files)
        _write_notebook(
            Path("notebooks/calibrate-b0-m1.ipynb"),
            "Grouped calibration on cal only (B0 + M1)",
            "Keep this notebook private. Attach B0 output, M1 output, and awsaf49/asvpoof-2019-dataset. "
            "Scores cal.csv only, fits grouped OOF logistic calibration, and writes freeze.json. Test stays sealed.\n",
            _calibrate_code(encoded),
        )
        return

    if args.mode == "eval":
        files = [
            Path("tools/score_checkpoints.py"), Path("tools/benchmark.py"),
            Path("detector/__init__.py"), Path("detector/data.py"),
            Path("detector/model.py"), Path("detector/evaluate.py"),
            *Path("detector/upstream").glob("*"),
        ]
        encoded = _bundle_source(files)
        _write_notebook(
            Path("notebooks/eval-official-asvspoof2019.ipynb"),
            "Official ASVspoof 2019 LA Evaluation (Locked)",
            "Keep this notebook private. Attach freeze/calibration output, B0 output, M1 output, and "
            "awsaf49/asvpoof-2019-dataset. Refuses to score unless freeze.json and calibration hashes verify.\n",
            _eval_code(encoded),
        )
        return

    files = [Path("tools/kaggle_train.py"), *Path("detector/upstream").glob("*")]
    files += [Path("detector/model.py")] if args.variant in {"M1", "ML"} else []
    encoded = _bundle_source(files)
    run_id = f"{args.variant.lower()}-s{args.seed}-e{args.epochs}"
    resume_snippet = ""
    resume_suffix = ""
    if args.resume_epoch:
        resume_suffix = f"-resume-{args.resume_epoch}"
        resume_snippet = f'''import shutil
prior_matches = [p.parent for p in Path("/kaggle/input").rglob("best.json") if p.parent.name == "{run_id}"]
assert len(prior_matches) == 1, f"Attach prior {run_id} output to resume: {{prior_matches}}"
work_out = Path("/kaggle/working/{run_id}")
if not work_out.exists():
    shutil.copytree(prior_matches[0], work_out)
resume_pt = work_out / {args.resume_epoch!r} / "resume.pt"
assert resume_pt.is_file(), f"Missing {{resume_pt}}"
'''
    extra_args = f'    "--resume", str(resume_pt),\n' if args.resume_epoch else ""
    code = f'''import base64, io, subprocess, sys, zipfile
from pathlib import Path
project = Path("/kaggle/working/source")
project.mkdir(exist_ok=True)
bundle = base64.b64decode({encoded!r})
with zipfile.ZipFile(io.BytesIO(bundle)) as archive:
    archive.extractall(project)
dataset = Path("/kaggle/input/datasets/awsaf49/asvpoof-2019-dataset")
if not dataset.exists():
    dataset = Path("/kaggle/input/asvpoof-2019-dataset")
assert dataset.exists(), "Attach ASVspoof 2019 Dataset to this private notebook."
{resume_snippet}command = [
    sys.executable, "-u", "-m", "tools.kaggle_train",
    "--data", str(dataset), "--out", "/kaggle/working/{run_id}",
    "--variant", {args.variant!r}, "--train-limit", {str(args.train_limit)!r},
    "--select-limit", "2048", "--epochs", {str(args.epochs)!r},
    "--batch", "12", "--accumulation", "2", "--workers", "4", "--seed", {str(args.seed)!r},
{extra_args}]
subprocess.run(command, cwd=project, check=True)
'''
    _write_notebook(
        Path(f"notebooks/{run_id}{resume_suffix}.ipynb"),
        f"{args.variant} scratch training",
        "Keep this notebook private. Attach awsaf49/asvpoof-2019-dataset and choose GPU T4 x2. "
        "The script uses one device, the published LA training split and grouped development. "
        "It records the exact bounded run and writes new immutable checkpoint folders. "
        "Evaluation partitions are not used in this notebook.\n",
        code,
        overwrite=args.overwrite,
    )


if __name__ == "__main__":
    main()
