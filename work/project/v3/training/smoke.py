"""CPU wiring check using synthesized tones. Writes a JSON receipt and keeps no audio."""
import argparse
import json
import tempfile
from pathlib import Path
from time import perf_counter

import numpy as np
import soundfile as sf
import torch

from detector.model import build_model
from tools.kaggle_train import Audio, CUT
from v3.training.codec import CodecTrainingAudio, uses_codec
from v3.training.run import HASHES, MANIFESTS, digest, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    receipts = {}
    with tempfile.TemporaryDirectory() as temp:
        rows = []
        grid = np.arange(CUT + 3000) / 16000
        path = Path(temp) / "synthetic.wav"
        sf.write(path, 0.3*np.sin(2*np.pi*410*grid) + 0.2*np.sin(2*np.pi*5100*grid), 16000)
        # Exercise the same utterance with both labels and require identical treatment.
        selected = next(f"synthetic-{i}" for i in range(100) if uses_codec(f"synthetic-{i}", 1, 7))
        rows = [(str(path), label, selected, "synthetic", "-") for label in (0, 1)]
        clean = Audio(rows, 1)
        changed = CodecTrainingAudio(rows, 1, 7)
        assert np.array_equal(changed[0][0], changed[1][0])
        assert np.array_equal(changed[0][0], changed[0][0])
        untouched = next(f"synthetic-{i}" for i in range(100) if not uses_codec(f"synthetic-{i}", 1, 7))
        skipped = [(str(path), 0, untouched, "synthetic", "-")]
        assert np.array_equal(CodecTrainingAudio(skipped, 1, 7)[0][0], Audio(skipped, 1)[0][0])
        delta = float(np.sqrt(np.mean((clean[0][0]-changed[0][0])**2)))
        assert delta > 0 and len(changed[0][0]) == CUT
        for arm, dataset in (("clean", clean), ("codec", changed)):
            torch.manual_seed(7)
            model = build_model("M1").train()
            optimizer = torch.optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-4)
            before = model.out_layer.weight.detach().clone()
            started = perf_counter()
            x = torch.from_numpy(np.stack([dataset[i][0] for i in range(2)]))
            labels = torch.tensor([dataset[i][1] for i in range(2)])
            _, logits = model(x)
            loss = torch.nn.functional.cross_entropy(logits, labels, torch.tensor([0.1, 0.9]))
            loss.backward()
            optimizer.step()
            diff = (model.out_layer.weight.detach()-before).abs().max().item()
            assert np.isfinite(loss.item()) and diff > 0
            receipts[arm] = dict(shape=list(logits.shape), weighted_cross_entropy=loss.item(),
                                 output_layer_max_abs_update=diff,
                                 two_example_step_ms=(perf_counter() - started) * 1000)
    for split, expected in HASHES.items():
        if digest(MANIFESTS / f"{split}.csv") != expected:
            raise ValueError(f"{split} manifest hash changed")
    report = dict(status="passed", scope="Synthetic CPU float32 gradient check; no corpus training or accuracy estimate",
                  seed=7, torch=str(torch.__version__), libsndfile=sf.__libsndfile_version__, samples=CUT,
                  transform_rms_delta=delta, manifest_hashes=HASHES, arms=receipts)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.out, report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
