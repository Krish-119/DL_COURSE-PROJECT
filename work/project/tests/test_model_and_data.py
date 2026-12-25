"""Unit tests for detector.model and detector.data contracts."""

from __future__ import annotations

import io

import numpy as np
import pytest
import soundfile as sf
import torch

from detector.data import CUT_SAMPLES, TARGET_SAMPLE_RATE, decode_audio, prepare_audio
from detector.model import build_model


def test_build_model_b0_bl_m1_ml():
    b0 = build_model("B0")
    b0.eval()
    n_params = sum(p.numel() for p in b0.parameters() if p.requires_grad)
    assert n_params == 297_866

    x = torch.zeros(1, CUT_SAMPLES, dtype=torch.float32)
    with torch.inference_mode():
        emb, logits = b0(x)
    assert emb.shape == (1, 160)
    assert logits.shape == (1, 2)
    assert torch.isfinite(logits).all()

    bl = build_model("BL")
    bl.eval()
    with torch.inference_mode():
        _, bl_logits = bl(x)
    assert bl_logits.shape == (1, 2)

    m1 = build_model("M1")
    m1.eval()
    assert sum(p.numel() for p in m1.parameters() if p.requires_grad) == 297_866
    m1.load_state_dict(b0.state_dict(), strict=True)
    with torch.inference_mode():
        m1_emb, m1_logits = m1(x)
    assert m1_emb.shape == (1, 160)
    assert m1_logits.shape == (1, 2)
    assert torch.isfinite(m1_logits).all()

    ml = build_model("ML")
    ml.eval()
    with torch.inference_mode():
        _, ml_logits = ml(x)
    assert ml_logits.shape == (1, 2)


def test_decode_audio_and_prepare_audio():
    # Stereo 22.05 kHz -> mono 16 kHz float32 1-D
    sr = 22_050
    t = np.linspace(0.0, 1.0, sr, endpoint=False, dtype=np.float32)
    stereo = np.stack([0.2 * np.sin(2 * np.pi * 440 * t), 0.2 * np.sin(2 * np.pi * 440 * t)], axis=1)
    buf = io.BytesIO()
    sf.write(buf, stereo, sr, format="WAV")
    buf.seek(0)

    wav = decode_audio(buf)
    assert wav.ndim == 1
    assert wav.dtype == np.float32
    assert abs(wav.size - TARGET_SAMPLE_RATE) <= 2

    # Short audio repeat-padded deterministically
    padded = prepare_audio(wav, train=False)
    assert padded.shape == (CUT_SAMPLES,)
    assert np.allclose(padded[: wav.size], wav)

    # Long audio: eval takes first 64,600; train draws deterministic seeded offset
    long_wav = np.arange(CUT_SAMPLES + 500, dtype=np.float32)
    eval_cut = prepare_audio(long_wav, train=False)
    assert np.array_equal(eval_cut, long_wav[:CUT_SAMPLES])

    rng1 = np.random.default_rng(7)
    rng2 = np.random.default_rng(7)
    train_cut_1 = prepare_audio(long_wav, train=True, rng=rng1)
    train_cut_2 = prepare_audio(long_wav, train=True, rng=rng2)
    assert np.array_equal(train_cut_1, train_cut_2)
    assert train_cut_1.shape == (CUT_SAMPLES,)
