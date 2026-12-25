"""Unit tests for detector.inference."""

from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import torch
import torch.nn as nn

from detector.evaluate import fit_logistic_calibration
from detector.inference import (
    CROP_SAMPLES,
    TARGET_SAMPLE_RATE,
    ArtifactValidationError,
    AudioValidationError,
    compute_file_sha256,
    discover_local_artifacts,
    load_verified_detector,
    predict_clip,
    prepare_clip_from_source,
)


class _DummyDetector(nn.Module):
    def __init__(self, bias_spoof: float = 1.5, bias_bona: float = -1.5):
        super().__init__()
        self.proj = nn.Linear(1, 2)
        with torch.no_grad():
            self.proj.weight.zero_()
            self.proj.bias.copy_(torch.tensor([bias_spoof, bias_bona]))

    def forward(self, x: torch.Tensor):
        feat = x.mean(dim=1, keepdim=True)
        logits = self.proj(feat)
        return feat, logits


def _wav_bytes(audio: np.ndarray, sr: int = 16_000, fmt: str = "WAV") -> bytes:
    buf = io.BytesIO()
    sf.write(buf, audio, sr, format=fmt)
    return buf.getvalue()


def test_audio_validation_and_resampling():
    # Stereo 44.1 kHz, 2.0 s sine -> resampled to 16 kHz mono and repeat-padded to 64,600
    t = np.linspace(0.0, 2.0, 2 * 44_100, endpoint=False, dtype=np.float32)
    tone = 0.25 * np.sin(2 * np.pi * 440.0 * t)
    stereo = np.stack([tone, tone], axis=1)
    clip = prepare_clip_from_source(_wav_bytes(stereo, sr=44_100))

    assert clip.waveform_64600.shape == (CROP_SAMPLES,)
    assert clip.waveform_64600.dtype == np.float32
    assert clip.original_sample_rate == 44_100
    assert clip.original_channels == 2
    assert clip.repeated_pad is True
    assert clip.signal_ok is True
    assert clip.active_seconds >= 1.5

    # Exact-length 64,600 samples at 16 kHz -> no repeat-pad
    exact = 0.2 * np.sin(2 * np.pi * 300.0 * np.arange(CROP_SAMPLES) / TARGET_SAMPLE_RATE)
    clip_exact = prepare_clip_from_source(_wav_bytes(exact.astype(np.float32), sr=TARGET_SAMPLE_RATE))
    assert clip_exact.repeated_pad is False
    assert clip_exact.analyzed_end_sec == pytest.approx(CROP_SAMPLES / TARGET_SAMPLE_RATE)

    # Low-energy silence -> signal_ok is False
    silence = np.zeros(TARGET_SAMPLE_RATE * 2, dtype=np.float32)
    clip_silent = prepare_clip_from_source(_wav_bytes(silence, sr=TARGET_SAMPLE_RATE))
    assert clip_silent.signal_ok is False

    # Reject empty, >60s, and corrupted bytes
    with pytest.raises(AudioValidationError):
        prepare_clip_from_source(b"")
    with pytest.raises(AudioValidationError):
        prepare_clip_from_source(b"not-an-audio-file")
    too_long = np.zeros(TARGET_SAMPLE_RATE * 61, dtype=np.float32)
    with pytest.raises(AudioValidationError):
        prepare_clip_from_source(_wav_bytes(too_long, sr=TARGET_SAMPLE_RATE))


def test_artifact_verification_and_inference(tmp_path: Path):
    model = _DummyDetector(bias_spoof=2.0, bias_bona=-2.0)
    run_dir = tmp_path / "B0_seed7"
    run_dir.mkdir()
    w_path = run_dir / "weights.pt"
    torch.save(model.state_dict(), w_path)
    sha = compute_file_sha256(w_path)

    meta = {
        "variant": "B0",
        "sha256": sha,
        "seed": 7,
        "epoch": 1,
        "run_id": "test-run-b0",
    }
    m_path = run_dir / "metadata.json"
    m_path.write_text(json.dumps(meta), encoding="utf-8")

    # Tampered sha256 must fail
    bad_meta = dict(meta, sha256="0" * 64)
    bad_m_path = run_dir / "bad_metadata.json"
    bad_m_path.write_text(json.dumps(bad_meta), encoding="utf-8")
    with pytest.raises(ArtifactValidationError):
        load_verified_detector(w_path, metadata_path=bad_m_path, build_model_fn=lambda v: _DummyDetector())

    # Variant mismatch must fail
    with pytest.raises(ArtifactValidationError):
        load_verified_detector(
            w_path, expected_variant="M1", build_model_fn=lambda v: _DummyDetector()
        )

    # Valid load without calibration -> probability hidden, Uncertain without threshold
    bundle = load_verified_detector(
        w_path, expected_variant="B0", build_model_fn=lambda v: _DummyDetector()
    )
    t = np.linspace(0.0, 2.0, 2 * TARGET_SAMPLE_RATE, endpoint=False, dtype=np.float32)
    clip = prepare_clip_from_source(_wav_bytes(0.2 * np.sin(2 * np.pi * 440 * t)))
    res_uncal = predict_clip(bundle, clip)
    assert res_uncal.calibrated is False
    assert res_uncal.p_ai is None
    assert res_uncal.verdict == "Uncertain"
    assert res_uncal.ai_margin == pytest.approx(4.0)

    # With valid calibration.json -> probability computed and verdict Likely AI-generated speech
    cal_labels = np.array([0] * 20 + [1] * 20)
    cal_margins = np.array([3.0] * 20 + [-3.0] * 20)
    cal = fit_logistic_calibration(cal_labels, cal_margins)
    (run_dir / "calibration.json").write_text(json.dumps(cal.to_dict()), encoding="utf-8")

    bundle_cal = load_verified_detector(
        w_path, expected_variant="B0", build_model_fn=lambda v: _DummyDetector()
    )
    res_cal = predict_clip(bundle_cal, clip)
    assert res_cal.calibrated is True
    assert res_cal.p_ai is not None and res_cal.p_ai > 0.65
    assert res_cal.verdict == "Likely AI-generated speech"

    discovered = discover_local_artifacts([tmp_path])
    assert discovered["B0"] == w_path

    # Mismatched calibration weights_sha256 must invalidate calibration & preserve fallback uncertainty band
    mismatched_cal = dict(
        cal.to_dict(),
        weights_sha256="f" * 64,
        dev_eer_threshold_ai_margin=3.9,
        raw_uncertainty_halfwidth=0.5,
    )
    (run_dir / "calibration.json").write_text(json.dumps(mismatched_cal), encoding="utf-8")
    bundle_mismatch = load_verified_detector(
        w_path, expected_variant="B0", build_model_fn=lambda v: _DummyDetector()
    )
    assert bundle_mismatch.calibration is not None
    assert bundle_mismatch.calibration.valid is False
    res_mismatch = predict_clip(bundle_mismatch, clip)
    assert res_mismatch.calibrated is False
    assert res_mismatch.p_ai is None
    assert res_mismatch.verdict == "Uncertain"
    assert "fallback uncertainty band" in res_mismatch.reason
