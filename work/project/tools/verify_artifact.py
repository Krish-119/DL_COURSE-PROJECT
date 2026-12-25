"""Verify a trained artifact's integrity and repeatability without using test data."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

from detector.data import decode_audio, prepare_audio
from detector.model import build_model


def verify(weights_path, development_audio, iterations):
    metadata = json.loads(weights_path.with_name("metadata.json").read_text(encoding="utf-8"))
    digest = hashlib.file_digest(weights_path.open("rb"), "sha256").hexdigest()
    if digest != metadata["sha256"]:
        raise ValueError("Weights digest differs from metadata.")
    variant = metadata["variant"]
    torch.set_num_threads(4)
    model = build_model(variant)
    state = torch.load(weights_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    model.eval()
    encoded = torch.from_numpy(prepare_audio(decode_audio(development_audio))).unsqueeze(0)
    with torch.inference_mode():
        _, expected = model(encoded)
        elapsed = []
        for _ in range(iterations):
            start = time.perf_counter()
            _, observed = model(encoded)
            elapsed.append(1000 * (time.perf_counter() - start))
            torch.testing.assert_close(observed, expected, rtol=1e-5, atol=1e-6)
    if not torch.isfinite(expected).all():
        raise ValueError("Non-finite model logits.")
    return {
        "variant": variant,
        "sha256": digest,
        "parameters": sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad),
        "weight_bytes": weights_path.stat().st_size,
        "model_only_ms_p50": float(np.median(elapsed)),
        "model_only_ms_p95": float(np.percentile(elapsed, 95)),
        "iterations": iterations,
        "consistent_cpu_reload": True,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("weights", type=Path)
    cli.add_argument("development_audio", type=Path)
    cli.add_argument("--iterations", type=int, default=30)
    args = cli.parse_args()
    if args.iterations < 1:
        cli.error("--iterations must be positive")
    print(json.dumps(verify(args.weights, args.development_audio, args.iterations), indent=2))
