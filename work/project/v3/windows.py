"""Deterministic clip coverage shared by upload preview and dataset scoring."""

from time import perf_counter

import numpy as np
import torch

from detector.data import CUT_SAMPLES, TARGET_SAMPLE_RATE, prepare_audio


def window_starts(samples: int, three: bool) -> list[int]:
    if samples <= 0:
        raise ValueError("Expected a nonempty waveform")
    last = max(0, samples - CUT_SAMPLES)
    return sorted({0, last // 2, last}) if three else [0]


@torch.inference_mode()
def score_windows(model, audio: np.ndarray, *, three: bool, device: str = "cpu") -> dict:
    started = perf_counter()
    starts = window_starts(len(audio), three)
    waveforms = np.stack([prepare_audio(audio[i:i + CUT_SAMPLES]) for i in starts])
    _, logits = model(torch.from_numpy(waveforms).to(device))
    values = logits.detach().cpu().numpy().astype(np.float64)
    if values.shape != (len(starts), 2) or not np.isfinite(values).all():
        raise RuntimeError("Expected finite [spoof, bona fide] logits per window")
    margins = values[:, 0] - values[:, 1]
    return {
        "ai_margin": float(margins.mean()),
        "windows": [
            {"start_seconds": i / TARGET_SAMPLE_RATE,
             "end_seconds": min(i + CUT_SAMPLES, len(audio)) / TARGET_SAMPLE_RATE,
             "ai_margin": float(margin)}
            for i, margin in zip(starts, margins)
        ],
        "inference_ms": (perf_counter() - started) * 1000,
    }
