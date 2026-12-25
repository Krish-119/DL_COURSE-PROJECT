"""Regenerate the self-contained private historical LA evaluation notebook."""

import base64
import io
import json
from pathlib import Path
import zipfile


def main():
    here = Path(__file__).resolve().parent
    root = here.parents[1]
    paths = ["v2/m2/model.py", "v2/m2/evaluate_frozen.py", "v2/m2/kaggle_historical.py",
             "tools/score_checkpoints.py", "tools/benchmark.py", "detector/model.py",
             "detector/data.py", "detector/evaluate.py"]
    paths.extend("detector/upstream/" + name for name in
                 ("AASIST.py", "AASIST.conf", "AASIST-L.conf", "REVISION", "LICENSE", "evaluation.py"))
    bundle = io.BytesIO()
    with zipfile.ZipFile(bundle, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in paths:
            archive.writestr(path, (root / path).read_bytes())
    encoded = base64.b64encode(bundle.getvalue()).decode()
    introduction = """# Three-way historical ASVspoof 2019 LA comparison

Keep private, select a free GPU and disable Internet. Attach awsaf49/asvpoof-2019-dataset
and the private notebook outputs for B0 run 384730896, M1 run 384752375 and M2 run 385020012.
Uses the frozen B0 and M1 checkpoint digests and the selection-dev M2 best checkpoint.
The full official LA evaluation list is historical. ASVspoof 5 is reserved for untouched verification."""
    code = f"""import base64, io, subprocess, sys, zipfile
from pathlib import Path

source = Path("/kaggle/working/m2-eval-source")
source.mkdir(exist_ok=True)
with zipfile.ZipFile(io.BytesIO(base64.b64decode({encoded!r}))) as archive:
    archive.extractall(source)
subprocess.run([sys.executable, "-u", "-m", "v2.m2.kaggle_historical"], cwd=source, check=True)
"""
    notebook = {"nbformat": 4, "nbformat_minor": 5,
                "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python",
                                           "name": "python3"}},
                "cells": [{"cell_type": "markdown", "id": "m2-eval-intro", "metadata": {},
                           "source": introduction.splitlines(True)},
                          {"cell_type": "code", "id": "m2-eval-run", "metadata": {},
                           "execution_count": None, "outputs": [], "source": code.splitlines(True)}]}
    (here / "m2-historical-la.ipynb").write_text(json.dumps(notebook, indent=1) + "\n")


if __name__ == "__main__":
    main()
