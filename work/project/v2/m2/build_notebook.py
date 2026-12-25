"""Regenerate the self-contained Kaggle notebook from the checked-in source."""

import base64
import io
import json
from pathlib import Path
import zipfile


def main():
    root = Path(__file__).resolve().parents[2]
    paths = ["v2/m2/model.py", "v2/m2/train.py", "detector/model.py"]
    paths.extend("detector/upstream/" + name for name in
                 ("AASIST.py", "AASIST.conf", "AASIST-L.conf", "REVISION", "LICENSE"))
    bundle = io.BytesIO()
    with zipfile.ZipFile(bundle, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in paths:
            archive.writestr(path, (root / path).read_bytes())
    encoded = base64.b64encode(bundle.getvalue()).decode()
    intro = """# M2 gated readout, scratch training

Keep this notebook private. Attach the same ASVspoof 2019 mirror used for M1
(`awsaf49/asvpoof-2019-dataset`). Select a GPU accelerator. One GPU is used.
Training uses official LA train and grouped LA dev only.

Save the run directory as private output before the session ends. For a fresh
session, attach that output privately and set RESUME_RUN to its run directory.
The latest committed epoch restores model, optimizer, scheduler, scaler and RNG.
Keep STOP_AFTER=None for all six epochs, or set it to an absolute epoch to save
an intermediate run. Record the run version and archive its outputs."""
    code = f"""import base64, io, shutil, subprocess, sys, zipfile
from pathlib import Path

DATASET = Path("/kaggle/input/datasets/awsaf49/asvpoof-2019-dataset")
if not DATASET.exists():
    DATASET = Path("/kaggle/input/asvpoof-2019-dataset")
RESUME_RUN = None
STOP_AFTER = None

assert DATASET.is_dir(), "Attach the ASVspoof 2019 data source."
project = Path("/kaggle/working/m2-source")
project.mkdir(exist_ok=True)
with zipfile.ZipFile(io.BytesIO(base64.b64decode({encoded!r}))) as archive:
    archive.extractall(project)
out = Path("/kaggle/working/m2-gate-s7-e6")
command = [
    sys.executable, "-u", "-m", "v2.m2.train",
    "--data", str(DATASET), "--out", str(out),
    "--train-limit", "8192", "--select-limit", "2048", "--epochs", "6",
    "--batch", "12", "--accumulation", "2", "--workers", "4", "--seed", "7",
]
if RESUME_RUN:
    shutil.copytree(RESUME_RUN, out, ignore=shutil.ignore_patterns("*.staging"))
if out.is_dir():
    completed = sorted(out.glob("epoch-*/resume.pt"))
    if not completed:
        raise RuntimeError("Run directory has no committed checkpoint. Use a fresh working directory.")
    command.extend(["--resume", str(completed[-1])])
if STOP_AFTER is not None:
    command.extend(["--stop-after", str(STOP_AFTER)])
subprocess.run(command, cwd=project, check=True)
"""
    notebook = {"nbformat": 4, "nbformat_minor": 5,
                "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python",
                                           "name": "python3"}},
                "cells": [{"cell_type": "markdown", "id": "m2-intro",
                           "metadata": {}, "source": intro.splitlines(True)},
                          {"cell_type": "code", "id": "m2-run", "metadata": {},
                           "execution_count": None, "outputs": [], "source": code.splitlines(True)}]}
    Path(__file__).with_name("m2-gate-s7-e6.ipynb").write_text(json.dumps(notebook, indent=1) + "\n")


if __name__ == "__main__":
    main()
