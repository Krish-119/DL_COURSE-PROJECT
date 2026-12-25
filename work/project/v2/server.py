"""Loopback-only application for the offline V2 demo."""
from __future__ import annotations

import argparse
import io
import json
import logging
import mimetypes
import re
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock, Timer
from time import perf_counter
from urllib.parse import parse_qs, unquote, urlsplit
import webbrowser

import numpy as np
import soundfile as sf
import torch
from scipy.signal import stft

from detector.data import decode_audio, prepare_audio
from detector.inference import (
    AudioValidationError, CROP_SAMPLES, MAX_DURATION_SEC, MAX_FILE_BYTES,
    PreparedClip, TARGET_SAMPLE_RATE, compute_signal_activity,
    load_verified_detector, predict_clip,
)
from v2.experiment_evidence import experiment_evidence
from v3.windows import score_windows, window_starts

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "v2" / "web"
MODELS = ("B0", "M1", "M2")
M2_WEIGHTS = ROOT / "runs/m2-kaggle-385020012/m2-gate-s7-e6/epoch-006/weights.pt"
ASV5_REPORT = ROOT / "v3/results/asv5-four"
FORMATS = {".wav": {"WAV", "WAVEX"}, ".flac": {"FLAC"}, ".mp3": {"MP3"}}
REPORT_ROOT = ROOT / "output" / "benchmarks"
REPORTS = (
    ("asvspoof2019", "ASVspoof 2019 LA Eval", "official-asvspoof2019/report"),
    ("in-the-wild", "In-the-Wild (1,200-trial audit)", "in-the-wild/compare"),
)
GRAPHS = ("roc_curve", "pr_curve", "reliability_diagram", "confusion_matrix", "score_distribution")
TRAINING_GRAPH = "official-asvspoof2019/freeze/training-curves.png"
EXTERNAL_REPORT = ROOT / "v3" / "results" / "mlaad-pilot"
CODEC_REPORT = ROOT / "v3" / "results" / "codec-asv5"
LABELS = {
    "Likely human speech": "Likely Human",
    "Likely AI-generated speech": "Likely AI-generated",
    "Uncertain": "Uncertain",
}


def decode_upload(raw: bytes, filename: str) -> tuple[np.ndarray, PreparedClip]:
    start = perf_counter()
    accepted = FORMATS.get(Path(filename).suffix.lower())
    if accepted is None:
        raise AudioValidationError("Choose a WAV, FLAC, or supported MP3 file.")
    if not raw:
        raise AudioValidationError("The audio file is empty.")
    try:
        info = sf.info(io.BytesIO(raw))
        if info.format not in accepted:
            raise AudioValidationError("The audio container does not match the file extension.")
        if not 8000 <= info.samplerate <= 192000 or info.channels not in (1, 2) or info.frames <= 0:
            raise AudioValidationError("Use mono or stereo audio with a sample rate of 8–192 kHz.")
        duration = info.frames / info.samplerate
        if duration > MAX_DURATION_SEC:
            raise AudioValidationError(f"Audio duration exceeds the {MAX_DURATION_SEC:.0f}-second limit.")
        audio = decode_audio(io.BytesIO(raw))
    except (sf.LibsndfileError, RuntimeError, ValueError) as exc:
        if isinstance(exc, AudioValidationError):
            raise
        raise AudioValidationError("The audio file is corrupted or this encoding is unsupported.") from exc
    if not audio.size or not np.isfinite(audio).all():
        raise AudioValidationError("Decoded audio is empty or contains invalid samples.")

    window = audio[:CROP_SAMPLES]
    active_seconds, signal_ok = compute_signal_activity(window)
    return audio, PreparedClip(
        waveform_64600=prepare_audio(audio),
        pre_pad_clip=window,
        original_sample_rate=info.samplerate,
        original_channels=info.channels,
        original_samples=info.frames,
        original_duration_sec=duration,
        analyzed_start_sec=0.0,
        analyzed_end_sec=min(duration, window.size / TARGET_SAMPLE_RATE),
        repeated_pad=audio.size < CROP_SAMPLES,
        active_seconds=active_seconds,
        signal_ok=signal_ok,
        decode_ms=(perf_counter() - start) * 1000,
    )


def visualizations(audio: np.ndarray) -> dict:
    waveform = [
        float(part[np.abs(part).argmax()])
        for part in np.array_split(audio, min(audio.size, 768))
    ]
    # 32 ms Hann windows, 16 ms hop. Max-pool time and frequency bins for display.
    padded = np.pad(audio, (0, max(0, 512 - audio.size)))
    _, _, spectrum = stft(padded, fs=TARGET_SAMPLE_RATE, nperseg=512, noverlap=256)
    magnitude = np.abs(spectrum)
    columns = np.minimum(np.arange(magnitude.shape[1]) * 192 // magnitude.shape[1], 191)
    pooled_time = np.zeros((magnitude.shape[0], columns[-1] + 1))
    np.maximum.at(pooled_time.T, columns, magnitude.T)
    bands = np.arange(magnitude.shape[0]) * 64 // magnitude.shape[0]
    pooled = np.zeros((64, pooled_time.shape[1]))
    np.maximum.at(pooled, bands, pooled_time)
    db = np.clip(20 * np.log10(np.maximum(pooled, 1e-4)), -80, 0)
    return {
        "waveform": waveform,
        "spectrogram": {"values": db.round(1).tolist(), "min_db": -80, "max_db": 0,
                        "max_hz": TARGET_SAMPLE_RATE // 2},
    }


class Demo:
    def __init__(self, external_report: Path = EXTERNAL_REPORT,
                 codec_report: Path = CODEC_REPORT) -> None:
        self.inference_lock = Lock()
        self.external_report = external_report
        self.codec_report = codec_report
        self.models = {}
        self.model_status = {}
        self.art = {}
        for variant in MODELS:
            weights = M2_WEIGHTS if variant == "M2" else ROOT / "checkpoints" / variant / "weights.pt"
            try:
                bundle = load_verified_detector(weights, expected_variant=variant)
                self.models[variant] = bundle
                self.model_status[variant] = {
                    "status": "ready", "metadata": bundle.metadata,
                    "size_bytes": weights.stat().st_size,
                }
            except (OSError, ValueError, RuntimeError):
                logging.exception("Unable to load %s", variant)
                self.model_status[variant] = {"status": "unavailable"}

    def graph(self, relative: str) -> str | None:
        path = REPORT_ROOT / relative
        if not path.is_file():
            return None
        url = "/artifacts/" + relative
        self.art[url] = path
        return url

    def benchmarks(self) -> dict:
        datasets = []
        for dataset_id, name, report in REPORTS:
            models = {}
            graphs = {}
            for variant in MODELS:
                subdir = f"{report}/{variant}"
                file = REPORT_ROOT / subdir / "metrics.json"
                if file.is_file():
                    models[variant] = json.loads(file.read_text(encoding="utf-8"))
                graphs[variant] = {
                    key: self.graph(f"{subdir}/{key}.png") for key in GRAPHS
                }
            datasets.append({
                "id": dataset_id, "name": name, "split": "Historical test",
                "models": models, "graphs": graphs,
            })
        evidence = experiment_evidence(ROOT)
        reports = [self.load_external(self.external_report, "external-pilot"),
                   self.load_external(self.codec_report, "codec-asv5"),
                   self.load_external(ASV5_REPORT, "asv5-four")]
        evidence["external_runs"] = [report for report in reports if report is not None]
        evidence["codec_status"] = "complete" if reports[1] else "pending"
        return {"datasets": datasets, "models": self.model_status,
                "experiments": evidence,
                "training_graph": self.graph(TRAINING_GRAPH)}

    def load_external(self, folder: Path, key: str) -> dict | None:
        metadata_file = folder / "report.json"
        if key == "asv5-four" and (folder / "combined.json").is_file():
            metadata_file = folder / "combined.json"
        if not metadata_file.is_file():
            return None
        metadata = json.loads(metadata_file.read_text(encoding="utf-8"))
        if metadata.get("complete") is not True:
            return None
        models, graphs = {}, {}
        for mode in metadata["modes"]:
            if not re.fullmatch(r"[A-Za-z0-9-]+", mode):
                raise ValueError(f"Invalid model name in {metadata_file}")
            report = folder / mode
            models[mode] = json.loads((report / "metrics.json").read_text(encoding="utf-8"))
            graphs[mode] = {}
            for graph in GRAPHS:
                path = report / f"{graph}.png"
                if path.is_file():
                    url = f"/artifacts/external/{key}/{mode}/{graph}.png"
                    self.art[url] = path
                    graphs[mode][graph] = url
        curves = folder / "curves.json"
        comparison = json.loads(curves.read_text(encoding="utf-8")) if key == "asv5-four" and curves.is_file() else None
        return {"comparison_curves": comparison, "id": key, "name": metadata["name"], "split": metadata["split"],
                "protocol": metadata["provenance"], "models": models, "graphs": graphs,
                "paired_eer": metadata.get("paired_eer"), "paired_macro_f1": metadata.get("paired_macro_f1"),
                "grouping_unit": metadata.get("grouping_unit", "speaker" if key == "asv5-four" else "prompt"),
                "training": {name: data for name, data in metadata.get("models", {}).items()
                             if "epochs" in data}}

    def analyze(self, raw: bytes, filename: str, multi_window: bool = False) -> dict:
        started = perf_counter()
        audio, clip = decode_upload(raw, filename)
        predictions = []
        for variant in MODELS:
            bundle = self.models.get(variant)
            result = {
                "model": variant, "status": self.model_status[variant]["status"],
                "label": None, "score": None, "confidence": None, "inference_ms": None,
            }
            if bundle is not None:
                with self.inference_lock:
                    predicted = predict_clip(bundle, clip, fallback_threshold_ai_margin=0.0 if variant == "M2" else None)
                result.update(
                    label=LABELS[predicted.verdict],
                    score=predicted.ai_margin,
                    inference_ms=predicted.inference_ms,
                    reason=predicted.reason,
                    reference_p_ai=predicted.p_ai if clip.signal_ok else None,
                    artifact_id=predicted.artifact_id,
                )
            predictions.append(result)
        experimental = {}
        if multi_window and "M1" in self.models:
            starts = window_starts(len(audio), three=True)
            if any(compute_signal_activity(audio[i:i + CROP_SAMPLES])[1] for i in starts):
                with self.inference_lock:
                    experimental["experimental_m1"] = score_windows(self.models["M1"].model, audio, three=True)
            else:
                experimental["experimental_m1"] = {"status": "insufficient_signal"}
        return {
            **experimental,
            **visualizations(audio),
            "duration_seconds": clip.original_duration_sec,
            "sample_rate": clip.original_sample_rate,
            "regions": [{"start_seconds": clip.analyzed_start_sec, "end_seconds": clip.analyzed_end_sec}]
            if self.models else [],
            "repeated_pad": clip.repeated_pad,
            "audio_active_seconds": clip.active_seconds,
            "predictions": predictions,
            "analysis_ms": (perf_counter() - started) * 1000,
        }


class Handler(BaseHTTPRequestHandler):
    def setup(self) -> None:
        super().setup()
        self.connection.settimeout(15)

    def respond(self, code: int, body: bytes, content_type: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)

    def reply(self, code: int, data: dict) -> None:
        self.respond(code, json.dumps(data, allow_nan=False).encode(), "application/json")

    def valid_host(self) -> bool:
        port = self.server.server_port
        if self.headers.get("Host") in {f"127.0.0.1:{port}", f"localhost:{port}"}:
            return True
        self.reply(403, {"error": "Use the local demo address."})
        return False

    def do_GET(self) -> None:
        if not self.valid_host():
            return
        route = unquote(urlsplit(self.path).path)
        if route == "/api/benchmarks":
            self.reply(200, self.server.benchmarks)
            return
        if route == "/api/health":
            self.reply(200, {"status": "ok", "models": self.server.demo.model_status})
            return
        path = self.server.demo.art.get(route)
        if path is None:
            relative = route.lstrip("/") or "index.html"
            path = (WEB / relative).resolve()
            if not path.is_relative_to(WEB.resolve()) or path.suffix not in {
                ".html", ".css", ".js", ".mjs", ".svg", ".png", ".webp", ".ico", ".woff", ".woff2"
            }:
                self.reply(404, {"error": "Page not found."})
                return
        if not path.is_file():
            self.reply(404, {"error": "Page not found."})
            return
        self.respond(200, path.read_bytes(), mimetypes.guess_type(path.name)[0] or "application/octet-stream")

    def do_POST(self) -> None:
        if not self.valid_host():
            return
        url = urlsplit(self.path)
        if url.path != "/api/analyze":
            self.reply(404, {"error": "Endpoint not found."})
            return
        origin = self.headers.get("Origin")
        if origin and origin != "http://" + self.headers["Host"]:
            self.reply(403, {"error": "Open the demo locally before uploading."})
            return
        try:
            length = int(self.headers.get("Content-Length", ""))
        except ValueError:
            self.reply(411, {"error": "Upload size is missing or invalid."})
            return
        if length <= 0:
            self.reply(400, {"error": "The audio file is empty."})
            return
        if length > MAX_FILE_BYTES:
            self.reply(413, {"error": "Upload exceeds the 20 MiB limit."})
            return
        params = parse_qs(url.query)
        filename = params.get("filename", [""])[0]
        try:
            raw = self.rfile.read(length)
            if len(raw) != length:
                raise AudioValidationError("The upload ended before the complete audio file arrived.")
            result = self.server.demo.analyze(raw, filename, params.get("multi_window") == ["1"])
        except (AudioValidationError, TimeoutError) as exc:
            self.reply(422, {"error": str(exc) or "The audio upload timed out."})
            return
        except Exception:
            logging.exception("Audio analysis failed")
            self.reply(500, {"error": "The local analysis failed. Check the launcher output."})
            return
        self.reply(200, result)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--open-browser", action="store_true")
    parser.add_argument("--evaluation", type=Path, default=EXTERNAL_REPORT,
                        help="Show a completed v3.evaluate report in Experiments")
    parser.add_argument("--codec-evaluation", type=Path, default=CODEC_REPORT,
                        help="Show a completed matched codec report in Experiments")
    args = parser.parse_args()
    torch.set_num_threads(4)
    demo = Demo(args.evaluation.resolve(), args.codec_evaluation.resolve())
    with ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as server:
        server.demo = demo
        server.benchmarks = demo.benchmarks()
        url = f"http://127.0.0.1:{server.server_port}"
        print(f"V2 offline demo: {url}", flush=True)
        if args.open_browser:
            Timer(0.2, webbrowser.open, args=(url,)).start()
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
