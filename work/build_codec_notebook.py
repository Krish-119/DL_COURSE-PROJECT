from pathlib import Path
import os
import sys

base = Path(__file__).resolve().parent
root = base / "project"
os.chdir(root)
sys.path.insert(0, str(root))
from tools.package_kaggle import _bundle_source, _write_notebook

folder = Path("runs/m1-kaggle-384752375/m1-s7-e6")
paths = [*Path("detector").glob("*.py"), *Path("detector/upstream").glob("*"),
         Path("tools/benchmark.py"), Path("tools/kaggle_train.py"),
         *Path("v3/training").glob("*.py"),
         *[folder / f"{name}.csv" for name in ("train", "select", "cal")]]
bundle = _bundle_source(paths)
code = f'''import base64, io, json, os, subprocess, sys, zipfile
from pathlib import Path
import torch

# Kaggle: attach awsaf49/asvpoof-2019-dataset and enable one GPU.
assert torch.cuda.is_available(), "Enable a Kaggle GPU accelerator, then run again."
project = Path('/kaggle/working/codec-source')
project.mkdir(parents=True, exist_ok=True)
with zipfile.ZipFile(io.BytesIO(base64.b64decode({bundle!r}))) as archive:
    archive.extractall(project)

def find_la():
    for location, folders, _ in os.walk('/kaggle/input'):
        if {{'ASVspoof2019_LA_train', 'ASVspoof2019_LA_dev'}} <= set(folders):
            return Path(location)
        folders[:] = [name for name in folders if name != 'flac']
    raise FileNotFoundError('Attach the ASVspoof 2019 LA dataset to the notebook.')

data = find_la()
output = Path('/kaggle/working/matched-m1')
print('GPU:', torch.cuda.get_device_name(), '\\nLA:', data, flush=True)
subprocess.run([sys.executable, '-u', '-m', 'v3.training.run', '--data', str(data),
                '--out', str(output), '--workers', '4'], cwd=project, check=True)

with zipfile.ZipFile('/kaggle/working/M1-Clean-vs-Codec-Results.zip', 'w', zipfile.ZIP_DEFLATED) as archive:
    archive.write(output / 'comparison.json', 'comparison.json')
    for arm in ('clean', 'codec'):
        folder = output / arm
        best = json.loads((folder / 'best.json').read_text())
        paths = [folder / name for name in ('settings.json', 'best.json', 'calibration.json', 'cal-scores.csv')]
        paths.extend(folder.glob('epoch-*/metadata.json'))
        paths.extend((folder / best['artifact'] / name for name in ('weights.pt', 'select-scores.csv')))
        for path in paths:
            archive.write(path, path.relative_to(output).as_posix())
print('Finished both arms and created M1-Clean-vs-Codec-Results.zip', flush=True)
'''
doc = ("Private Kaggle GPU job. Attach the ASVspoof 2019 dataset `awsaf49/asvpoof-2019-dataset`. "
       "The cell runs both six-epoch scratch models with the same frozen manifests. It exports a small ZIP "
       "with the selected checkpoints, six epoch logs per arm, and locked calibration score tables. "
       "The unseen ASVspoof 5 pilot is scored separately after training.\n")
_write_notebook(base.parent / "outputs/M1-Clean-vs-Codec-Kaggle.ipynb",
                "Matched clean and G.711 codec M1 retraining", doc, code, overwrite=True)
