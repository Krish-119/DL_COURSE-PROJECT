"""Offline CPU inference, artifact verification, audio validation, and signal gating."""

from __future__ import annotations

import hashlib
import io
import json
import math
import time
from dataclasses import asdict, dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any, BinaryIO, Sequence

import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly

from detector.evaluate import CalibrationModel, DEFAULT_UNCERTAINTY_BAND

TARGET_SAMPLE_RATE = 16_000
CROP_SAMPLES = 64_600
MAX_FILE_BYTES = 20 * 1024 * 1024
MAX_DURATION_SEC = 60.0
ALLOWED_FORMATS = {"WAV", "FLAC"}
ALLOWED_VARIANTS = {"B0", "M1", "M2", "BL", "ML"}
REQUIRED_METADATA_FIELDS = {"variant", "sha256", "seed", "epoch", "run_id"}

FRAME_SAMPLES_20MS = int(TARGET_SAMPLE_RATE * 0.020)  # 320 samples
MIN_ACTIVE_SECONDS = 1.0
MIN_DBFS_FLOOR = -50.0
PEAK_RELATIVE_DB = 35.0


class AudioValidationError(ValueError):
    """Raised when uploaded or local audio fails S09 format/quality checks."""


class ArtifactValidationError(ValueError):
    """Raised when model weights or metadata fail schema or SHA-256 checks."""


@dataclass(frozen=True)
class PreparedClip:
    """Validated, decoded, and window-prepared audio with provenance metadata."""

    waveform_64600: np.ndarray
    pre_pad_clip: np.ndarray
    original_sample_rate: int
    original_channels: int
    original_samples: int
    original_duration_sec: float
    analyzed_start_sec: float
    analyzed_end_sec: float
    repeated_pad: bool
    active_seconds: float
    signal_ok: bool
    decode_ms: float


@dataclass(frozen=True)
class LoadedDetector:
    """Verified CPU model bundle with optional calibration."""

    variant: str
    model: torch.nn.Module
    metadata: dict[str, Any]
    weights_path: Path
    metadata_path: Path
    calibration: CalibrationModel | None = None


@dataclass(frozen=True)
class PredictionResult:
    """Single-clip prediction output with explicit calibration and uncertainty state."""

    variant: str
    verdict: str
    reason: str
    ai_margin: float
    bona_margin: float
    z_spoof: float
    z_bona: float
    p_ai: float | None
    llr: float | None
    calibrated: bool
    uncertainty_band: tuple[float, float] | None
    inference_ms: float
    total_ms: float
    artifact_id: str
    sha256_prefix: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_file_sha256(path: str | Path) -> str:
    """Compute hex SHA-256 digest of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _import_build_model():
    try:
        from detector.model import build_model
    except ImportError as exc:
        raise ImportError(
            "detector.model.build_model is unavailable; training-job model wrapper must be present to instantiate weights."
        ) from exc
    return build_model


def _try_detector_data_helpers():
    try:
        from detector import data as detector_data
        decode_fn = getattr(detector_data, "decode_audio", None)
        prepare_fn = getattr(detector_data, "prepare_audio", None)
        return decode_fn, prepare_fn
    except ImportError:
        return None, None


def compute_signal_activity(pre_pad_clip: np.ndarray, sample_rate: int = TARGET_SAMPLE_RATE) -> tuple[float, bool]:
    """Compute S09 20ms non-overlapping RMS activity duration in seconds."""
    if pre_pad_clip.size < FRAME_SAMPLES_20MS:
        return 0.0, False
    n_frames = pre_pad_clip.size // FRAME_SAMPLES_20MS
    frames = pre_pad_clip[: n_frames * FRAME_SAMPLES_20MS].reshape(n_frames, FRAME_SAMPLES_20MS)
    rms = np.sqrt(np.mean(frames.astype(np.float64) ** 2, axis=1))
    eps = 1e-12
    dbfs = 20.0 * np.log10(np.maximum(rms, eps))
    peak_db = float(np.max(dbfs))
    threshold_db = max(MIN_DBFS_FLOOR, peak_db - PEAK_RELATIVE_DB)
    active_frames = int(np.sum(dbfs >= threshold_db))
    active_seconds = active_frames * (FRAME_SAMPLES_20MS / float(sample_rate))
    return float(active_seconds), bool(active_seconds >= MIN_ACTIVE_SECONDS)


def _decode_with_soundfile(raw_bytes: bytes) -> tuple[np.ndarray, int, int]:
    """Decode WAV/FLAC bytes via pinned soundfile, validate, average stereo, resample to 16 kHz."""
    if len(raw_bytes) == 0:
        raise AudioValidationError("Audio file is empty.")
    if len(raw_bytes) > MAX_FILE_BYTES:
        raise AudioValidationError(
            f"Audio file exceeds {MAX_FILE_BYTES // (1024 * 1024)} MiB limit."
        )
    try:
        info = sf.info(io.BytesIO(raw_bytes))
    except Exception as exc:
        raise AudioValidationError(f"Unsupported or corrupted audio container: {exc}") from exc

    if info.format not in ALLOWED_FORMATS:
        raise AudioValidationError(
            f"Unsupported format '{info.format}'. Allowed formats: {sorted(ALLOWED_FORMATS)}."
        )
    if info.channels not in (1, 2):
        raise AudioValidationError(
            f"Unsupported channel count {info.channels}; only mono or stereo is accepted."
        )
    if info.samplerate <= 0 or info.frames <= 0:
        raise AudioValidationError("Audio contains zero frames or invalid sample rate.")

    duration_sec = info.frames / float(info.samplerate)
    if duration_sec > MAX_DURATION_SEC:
        raise AudioValidationError(
            f"Audio duration {duration_sec:.2f}s exceeds {MAX_DURATION_SEC:.0f}s limit."
        )

    audio, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32", always_2d=True)
    if audio.size == 0 or not np.all(np.isfinite(audio)):
        raise AudioValidationError("Decoded audio is empty or contains non-finite values.")

    mono = np.mean(audio, axis=1, dtype=np.float32) if audio.shape[1] > 1 else audio[:, 0]
    if sr != TARGET_SAMPLE_RATE:
        frac = Fraction(TARGET_SAMPLE_RATE, sr).limit_denominator(1000)
        mono = resample_poly(mono, frac.numerator, frac.denominator).astype(np.float32)

    if mono.size == 0 or not np.all(np.isfinite(mono)):
        raise AudioValidationError("Resampled audio is empty or contains non-finite values.")
    return mono, int(sr), int(info.channels)


def prepare_clip_from_source(source: str | Path | bytes | BinaryIO) -> PreparedClip:
    """Validate, decode, resample, and window-prepare an audio source for offline inference."""
    t0 = time.perf_counter()
    if isinstance(source, (str, Path)):
        path = Path(source)
        if not path.is_file():
            raise AudioValidationError(f"Audio file not found: {path}")
        if path.stat().st_size > MAX_FILE_BYTES:
            raise AudioValidationError(
                f"Audio file exceeds {MAX_FILE_BYTES // (1024 * 1024)} MiB limit."
            )
        raw_bytes = path.read_bytes()
    elif isinstance(source, (bytes, bytearray)):
        raw_bytes = bytes(source)
    else:
        raw_bytes = source.read()

    # Validate container & limits first with soundfile
    mono_16k, orig_sr, orig_ch = _decode_with_soundfile(raw_bytes)

    # If detector.data.decode_audio is available, prefer it for exact training/eval parity
    decode_fn, prepare_fn = _try_detector_data_helpers()
    if decode_fn is not None:
        decoded = np.asarray(decode_fn(io.BytesIO(raw_bytes)), dtype=np.float32).reshape(-1)
        if decoded.size == 0 or not np.all(np.isfinite(decoded)):
            raise AudioValidationError("detector.data.decode_audio returned empty/non-finite data.")
        mono_16k = decoded

    orig_samples_16k = int(mono_16k.size)
    orig_duration_sec = orig_samples_16k / float(TARGET_SAMPLE_RATE)
    pre_pad = mono_16k[:CROP_SAMPLES]
    repeated_pad = orig_samples_16k < CROP_SAMPLES

    if prepare_fn is not None:
        win = np.asarray(prepare_fn(mono_16k), dtype=np.float32).reshape(-1)
        if win.shape[0] != CROP_SAMPLES:
            raise AudioValidationError(
                f"detector.data.prepare_audio returned {win.shape[0]} samples, expected {CROP_SAMPLES}."
            )
    else:
        if orig_samples_16k >= CROP_SAMPLES:
            win = pre_pad.copy()
        else:
            reps = math.ceil(CROP_SAMPLES / orig_samples_16k)
            win = np.tile(mono_16k, reps)[:CROP_SAMPLES].astype(np.float32)

    active_sec, signal_ok = compute_signal_activity(pre_pad, TARGET_SAMPLE_RATE)
    decode_ms = (time.perf_counter() - t0) * 1000.0

    return PreparedClip(
        waveform_64600=win,
        pre_pad_clip=pre_pad,
        original_sample_rate=orig_sr,
        original_channels=orig_ch,
        original_samples=orig_samples_16k,
        original_duration_sec=orig_duration_sec,
        analyzed_start_sec=0.0,
        analyzed_end_sec=float(pre_pad.size) / float(TARGET_SAMPLE_RATE),
        repeated_pad=repeated_pad,
        active_seconds=active_sec,
        signal_ok=signal_ok,
        decode_ms=float(decode_ms),
    )


def load_verified_detector(
    weights_path: str | Path,
    metadata_path: str | Path | None = None,
    calibration_path: str | Path | None = None,
    expected_variant: str | None = None,
    build_model_fn: Any = None,
) -> LoadedDetector:
    """Verify SHA-256 and metadata schema, then load weights-only CPU model."""
    w_path = Path(weights_path)
    if not w_path.is_file():
        raise ArtifactValidationError(f"Weights file not found: {w_path}")

    m_path = Path(metadata_path) if metadata_path is not None else w_path.with_name("metadata.json")
    if not m_path.is_file():
        raise ArtifactValidationError(f"Sibling metadata.json not found: {m_path}")

    try:
        metadata = json.loads(m_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ArtifactValidationError(f"Failed to parse metadata.json: {exc}") from exc

    missing = REQUIRED_METADATA_FIELDS - set(metadata.keys())
    if missing:
        raise ArtifactValidationError(f"metadata.json missing required fields: {sorted(missing)}")

    variant = str(metadata["variant"])
    if variant not in ALLOWED_VARIANTS:
        raise ArtifactValidationError(f"Unsupported variant '{variant}' in metadata.json.")
    if expected_variant is not None and variant != expected_variant:
        raise ArtifactValidationError(
            f"Variant mismatch: expected '{expected_variant}', got '{variant}'."
        )

    actual_sha = compute_file_sha256(w_path)
    expected_sha = str(metadata["sha256"]).lower()
    if actual_sha.lower() != expected_sha:
        raise ArtifactValidationError(
            f"SHA-256 mismatch for {w_path.name}: expected {expected_sha}, got {actual_sha}."
        )

    builder = build_model_fn if build_model_fn is not None else _import_build_model()
    if variant == "M2" and build_model_fn is None:
        from v2.m2.model import build_m2
        model = build_m2()
    else:
        model = builder(variant)
    state_dict = torch.load(w_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state_dict, strict=True)
    model.to("cpu")
    model.eval()

    calibration: CalibrationModel | None = None
    c_path = (
        Path(calibration_path)
        if calibration_path is not None
        else w_path.with_name("calibration.json")
    )
    if c_path.is_file():
        cal_data = json.loads(c_path.read_text(encoding="utf-8"))
        calibration = CalibrationModel.from_dict(cal_data)
    elif isinstance(metadata.get("calibration"), dict):
        calibration = CalibrationModel.from_dict(metadata["calibration"])

    if calibration is not None and calibration.weights_sha256 is not None:
        if calibration.weights_sha256.lower() != actual_sha.lower():
            calibration = CalibrationModel(
                slope=calibration.slope,
                intercept=calibration.intercept,
                valid=False,
                reason="Calibration weights_sha256 does not match loaded weights.pt.",
                n_samples=calibration.n_samples,
                n_bonafide=calibration.n_bonafide,
                n_spoof=calibration.n_spoof,
                brier=calibration.brier,
                nll=calibration.nll,
                ece=calibration.ece,
                dev_eer_threshold_ai_margin=calibration.dev_eer_threshold_ai_margin,
                raw_uncertainty_halfwidth=calibration.raw_uncertainty_halfwidth,
                weights_sha256=calibration.weights_sha256,
            )

    return LoadedDetector(
        variant=variant,
        model=model,
        metadata=metadata,
        weights_path=w_path,
        metadata_path=m_path,
        calibration=calibration,
    )


def predict_clip(
    detector_bundle: LoadedDetector,
    clip: PreparedClip,
    uncertainty_band: tuple[float, float] = DEFAULT_UNCERTAINTY_BAND,
    fallback_threshold_ai_margin: float | None = None,
) -> PredictionResult:
    """Run CPU inference on a prepared clip and format calibrated or uncalibrated verdict."""
    t0 = time.perf_counter()
    tensor = torch.from_numpy(clip.waveform_64600).to(dtype=torch.float32).unsqueeze(0)
    with torch.inference_mode():
        _, logits = detector_bundle.model(tensor)
    inference_ms = (time.perf_counter() - t0) * 1000.0

    logits_np = logits.detach().cpu().numpy().reshape(-1)
    if logits_np.shape[0] != 2 or not np.all(np.isfinite(logits_np)):
        raise RuntimeError(f"Model produced invalid logits: {logits_np}")

    z_spoof = float(logits_np[0])
    z_bona = float(logits_np[1])
    ai_margin = z_spoof - z_bona
    bona_margin = -ai_margin

    cal = detector_bundle.calibration
    p_ai: float | None = None
    llr: float | None = None
    calibrated = bool(cal is not None and cal.valid)

    if calibrated and cal is not None:
        llr = float(cal.predict_llr(np.array([bona_margin]))[0])
        p_ai = float(cal.predict_p_ai(np.array([bona_margin]), prior_ai=0.5)[0])

    if not clip.signal_ok:
        verdict = "Uncertain"
        reason = (
            f"Insufficient active speech/signal ({clip.active_seconds:.2f}s < {MIN_ACTIVE_SECONDS:.1f}s)."
        )
    elif calibrated and p_ai is not None:
        low, high = uncertainty_band
        if low < p_ai < high:
            verdict = "Uncertain"
            reason = f"Calibrated P(AI)={p_ai:.3f} falls inside uncertainty band ({low:.2f}, {high:.2f})."
        elif p_ai >= 0.5:
            verdict = "Likely AI-generated speech"
            reason = f"Calibrated P(AI)={p_ai:.3f} >= 0.50 (50:50 reference prior)."
        else:
            verdict = "Likely human speech"
            reason = f"Calibrated P(AI)={p_ai:.3f} < 0.50 (50:50 reference prior)."
    else:
        thr = (
            cal.dev_eer_threshold_ai_margin
            if (cal is not None and cal.dev_eer_threshold_ai_margin is not None)
            else fallback_threshold_ai_margin
        )
        if thr is None:
            verdict = "Uncertain"
            reason = "No valid calibration or development threshold available; probability hidden."
        elif (
            cal is not None
            and cal.raw_uncertainty_halfwidth is not None
            and abs(ai_margin - thr) < cal.raw_uncertainty_halfwidth
        ):
            verdict = "Uncertain"
            reason = (
                f"Uncalibrated AI margin {ai_margin:.3f} is within fallback uncertainty band "
                f"[{thr - cal.raw_uncertainty_halfwidth:.3f}, {thr + cal.raw_uncertainty_halfwidth:.3f}] "
                "(probability hidden)."
            )
        elif ai_margin >= thr:
            verdict = "Likely AI-generated speech"
            reason = f"Uncalibrated AI margin {ai_margin:.3f} >= decision threshold {thr:.3f} (probability hidden)."
        else:
            verdict = "Likely human speech"
            reason = f"Uncalibrated AI margin {ai_margin:.3f} < decision threshold {thr:.3f} (probability hidden)."

    artifact_id = f"{detector_bundle.metadata['run_id']} (ep {detector_bundle.metadata['epoch']}, seed {detector_bundle.metadata['seed']})"
    sha_prefix = str(detector_bundle.metadata["sha256"])[:12]

    return PredictionResult(
        variant=detector_bundle.variant,
        verdict=verdict,
        reason=reason,
        ai_margin=ai_margin,
        bona_margin=bona_margin,
        z_spoof=z_spoof,
        z_bona=z_bona,
        p_ai=p_ai,
        llr=llr,
        calibrated=calibrated,
        uncertainty_band=uncertainty_band if calibrated else None,
        inference_ms=float(inference_ms),
        total_ms=float(clip.decode_ms + inference_ms),
        artifact_id=artifact_id,
        sha256_prefix=sha_prefix,
    )


def discover_local_artifacts(search_roots: Sequence[str | Path]) -> dict[str, Path]:
    """Scan local directories for verified variant weight bundles (weights.pt + metadata.json)."""
    found: dict[str, Path] = {}
    for root in search_roots:
        root_path = Path(root)
        if not root_path.exists():
            continue
        for weights_path in sorted(root_path.rglob("weights.pt")):
            meta_path = weights_path.with_name("metadata.json")
            if not meta_path.is_file():
                continue
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                variant = str(meta.get("variant", ""))
            except Exception:
                continue
            if variant in ALLOWED_VARIANTS and variant not in found:
                found[variant] = weights_path
    return found
