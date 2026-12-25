"""Fit and restore two synthetic GPU epochs, and check initial CPU equivalence."""

import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import soundfile as sf
import torch

from detector.model import build_model
from v2.m2.model import build_m2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=int, default=12)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(7)
    legacy = build_model("M1").eval()
    torch.manual_seed(7)
    gated = build_m2().eval()
    waveform = torch.randn(1, 64600)
    with torch.inference_mode():
        for expected, actual in zip(legacy(waveform), gated(waveform)):
            torch.testing.assert_close(expected, actual, atol=0, rtol=0)
    print(json.dumps({"initial_cpu_outputs_exact": True,
                      "parameters": sum(p.numel() for p in gated.parameters())}), flush=True)
    with tempfile.TemporaryDirectory(prefix="m2-smoke-") as work:
        root = Path(work)
        protocols = root / "data" / "protocols"
        protocols.mkdir(parents=True)
        rng = np.random.default_rng(7)
        for split, suffix, count in [("train", "trn", 16 * args.batch), ("dev", "trl", 10)]:
            audio = root / "data" / f"ASVspoof2019_LA_{split}" / "flac"
            audio.mkdir(parents=True)
            lines = []
            for i in range(count):
                trial = f"{split}{i:04d}"
                speaker = f"{split}-speaker-{i // 2}"
                attack, label = ("A01", "spoof") if i % 2 else ("-", "bonafide")
                sf.write(audio / (trial + ".flac"), rng.normal(0, 0.1, 64600), 16000)
                lines.append(f"{speaker} {trial} - {attack} {label}")
            (protocols / f"ASVspoof2019.LA.cm.{split}.{suffix}.txt").write_text("\n".join(lines))
        out = root / "synthetic"
        command = [sys.executable, "-m", "v2.m2.train", "--data", str(root / "data"),
                   "--out", str(out), "--epochs", "2", "--batch", str(args.batch),
                   "--workers", "0"]
        subprocess.run(command + ["--stop-after", "1"], check=True)
        first_path = out / "epoch-001" / "resume.pt"
        subprocess.run(command + ["--resume", str(first_path)], check=True)
        first = torch.load(first_path, map_location="cpu", weights_only=True)
        final = torch.load(out / "epoch-002" / "resume.pt", map_location="cpu", weights_only=True)
        assert first["scheduler"]["last_epoch"] > 0
        assert final["scheduler"]["last_epoch"] > first["scheduler"]["last_epoch"]
        gate = final["model"]["branch_gate.weight"]
        assert torch.count_nonzero(gate) and not torch.equal(gate, first["model"]["branch_gate.weight"])
        print(json.dumps({"verified_resume_epoch": final["epoch"], "device": torch.cuda.get_device_name(),
                          "torch": torch.__version__, "gate_learned": True}), flush=True)


if __name__ == "__main__":
    main()

