"""Audio decoding and deterministic/training window preparation (16 kHz mono)."""

from __future__ import annotations

import math
import os
from fractions import Fraction
from pathlib import Path
from typing import BinaryIO

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

TARGET_SAMPLE_RATE = 16_000
CUT_SAMPLES = 64_600


def decode_audio(source: str | os.PathLike[str] | BinaryIO) -> np.ndarray:
    """Decode an audio path or file-like object into a 1-D float32 mono 16 kHz NumPy array."""
    if isinstance(source, (str, os.PathLike)):
        path = Path(source)
        if not path.is_file():
            raise FileNotFoundError(f"Audio file not found: {path}")
        audio, sr = sf.read(str(path), dtype="float32", always_2d=True)
    else:
        if hasattr(source, "seek"):
            try:
                source.seek(0)
            except Exception:
                pass
        audio, sr = sf.read(source, dtype="float32", always_2d=True)

    if sr <= 0 or audio.size == 0:
        raise ValueError("Decoded audio is empty or has an invalid sample rate.")
    if not np.all(np.isfinite(audio)):
        raise ValueError("Decoded audio contains non-finite values.")

    mono = np.mean(audio, axis=1, dtype=np.float32) if audio.shape[1] > 1 else audio[:, 0]
    if sr != TARGET_SAMPLE_RATE:
        frac = Fraction(TARGET_SAMPLE_RATE, int(sr)).limit_denominator(1000)
        mono = resample_poly(mono, frac.numerator, frac.denominator).astype(np.float32)

    mono = np.asarray(mono, dtype=np.float32).reshape(-1)
    if mono.size == 0 or not np.all(np.isfinite(mono)):
        raise ValueError("Resampled audio is empty or contains non-finite values.")
    return mono


def prepare_audio(
    waveform: np.ndarray,
    *,
    train: bool = False,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Prepare a 1-D float32 waveform of exactly 64,600 samples.

    Evaluation/validation deterministically uses the first 64,600 samples or repeat-pads
    shorter audio. Training draws a random start offset inclusively from [0, L - 64600].
    """
    arr = np.asarray(waveform, dtype=np.float32).reshape(-1)
    if arr.size == 0:
        raise ValueError("Waveform cannot be empty.")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Waveform contains non-finite values.")

    n = arr.shape[0]
    if n == CUT_SAMPLES:
        return arr.copy()
    if n < CUT_SAMPLES:
        reps = math.ceil(CUT_SAMPLES / n)
        return np.tile(arr, reps)[:CUT_SAMPLES].astype(np.float32, copy=False)

    if train:
        gen = rng if rng is not None else np.random.default_rng()
        offset = int(gen.integers(0, n - CUT_SAMPLES + 1))
        return arr[offset : offset + CUT_SAMPLES].copy()

    return arr[:CUT_SAMPLES].copy()
