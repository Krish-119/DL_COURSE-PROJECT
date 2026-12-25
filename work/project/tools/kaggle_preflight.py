"""Create the portable GPU preflight notebook from the pinned AASIST source."""

import base64
import json
from pathlib import Path


def main():
    upstream = Path("detector/upstream")
    model = base64.b64encode((upstream / "AASIST.py").read_bytes()).decode()
    config = (upstream / "AASIST.conf").read_text(encoding="utf-8")
    revision = (upstream / "REVISION").read_text(encoding="utf-8").strip()
    source = f'''import base64, csv, json, random, subprocess, time
from pathlib import Path
import numpy as np
import soundfile as sf
import torch

print(subprocess.check_output(["nvidia-smi", "--query-gpu=name,memory.total,memory.free,driver_version", "--format=csv"], text=True))
assert torch.cuda.is_available(), "Select a free GPU accelerator before running."
torch.manual_seed(7)
torch.backends.cudnn.benchmark = False
code = base64.b64decode({model!r})
module = {{"__name__": "pinned_aasist"}}
exec(compile(code, "pinned_aasist.py", "exec"), module)
config = json.loads({config!r})["model_config"]
root = Path("/kaggle/input/datasets/awsaf49/asvpoof-2019-dataset")
if not root.exists():
    root = Path("/kaggle/input/asvpoof-2019-dataset")
protocol, = root.rglob("ASVspoof2019.LA.cm.train.trn.txt")
train_dir, = root.rglob("ASVspoof2019_LA_train")
rows = [line.split() for line in protocol.read_text().splitlines() if line.strip()]
generator = random.Random(7)
generator.shuffle(rows)
batch_size = 12
model = module["Model"](config).cuda()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-4)
scaler = torch.amp.GradScaler("cuda")
weights = torch.tensor([0.1, 0.9], device="cuda")
def batches():
    for index in range(20):
        pick = rows[index*batch_size:(index+1)*batch_size]
        x = []
        y = []
        for _, utt, _, _, label in pick:
            wave, rate = sf.read(train_dir / "flac" / (utt+".flac"), dtype="float32")
            assert rate == 16000 and wave.ndim == 1 and wave.size and np.isfinite(wave).all()
            if wave.size < 64600:
                wave = np.tile(wave, (64600+wave.size-1)//wave.size)
            start = generator.randint(0, wave.size-64600)
            x.append(wave[start:start+64600])
            y.append(int(label == "bonafide"))
        yield torch.from_numpy(np.stack(x)).cuda(), torch.tensor(y, device="cuda")

torch.cuda.reset_peak_memory_stats()
for step, (x, y) in enumerate(batches()):
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast("cuda", dtype=torch.float16):
        _, logits = model(x)
        loss = torch.nn.functional.cross_entropy(logits, y, weight=weights)
    assert torch.isfinite(loss)
    scaler.scale(loss).backward()
    scaler.step(optimizer)
    scaler.update()
    if step == 4:
        torch.cuda.synchronize()
        started = time.perf_counter()
torch.cuda.synchronize()
probe = dict(device=torch.cuda.get_device_name(), cuda=torch.version.cuda, pytorch=torch.__version__,
             variant="B0", scope="preflight only (train data)", batch=batch_size, train_count=len(rows),
             reserved_mib=torch.cuda.max_memory_reserved()/2**20,
             samples_s=15*batch_size/(time.perf_counter()-started),
             parameter_count=sum(p.numel() for p in model.parameters()),
             upstream_revision={revision!r})
print(json.dumps(probe, indent=2))
Path("/kaggle/working/preflight.json").write_text(json.dumps(probe, indent=2))
'''
    document = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "accelerator": "GPU",
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        },
        "cells": [
            {
                "cell_type": "markdown",
                "id": "instructions",
                "metadata": {},
                "source": ["# Scratch AASIST GPU preflight\n",
                           "Use GPU T4 x2 and attach ASVspoof 2019 Dataset (awsaf49/asvpoof-2019-dataset). "
                           "This notebook uses official training data only. It measures throughput and memory."],
            },
            {"cell_type": "code", "execution_count": None, "id": "preflight", "metadata": {},
             "outputs": [], "source": source.splitlines(keepends=True)},
        ],
    }
    path = Path("notebooks/00_kaggle_preflight.ipynb")
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(document, indent=1), encoding="utf-8")
    print(path)


if __name__ == "__main__":
    main()
