"""Exercise the Windows launch path and genuine local checkpoints with HTTP requests."""
import io
import json
import os
import signal
from pathlib import Path
from socket import socket
from statistics import median
import subprocess
import time
import urllib.error
import urllib.parse
import urllib.request

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]


def run() -> None:
    with socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    base = f"http://127.0.0.1:{port}"
    # Kill subprocess children on cleanup as cmd.exe otherwise outlives its test owner.
    command = ["cmd.exe", "/c", "v2\\launch-demo.cmd", "--port", str(port)]
    server = subprocess.Popen(
        command, cwd=ROOT, env={**os.environ, "PYTHONUNBUFFERED": "1"},
        creationflags=subprocess.CREATE_NEW_PROCESS_GROUP,
    )

    def get(path: str) -> bytes:
        with urllib.request.urlopen(base + path, timeout=15) as response:
            return response.read()

    def upload(filename: str, raw: bytes, status: int = 200) -> dict:
        request = urllib.request.Request(
            base + "/api/analyze?" + urllib.parse.urlencode({"filename": filename}),
            data=raw, headers={"Content-Type": "application/octet-stream", "Origin": base},
        )
        try:
            response = urllib.request.urlopen(request, timeout=15)
        except urllib.error.HTTPError as exc:
            response = exc
        with response:
            assert response.code == status, (filename, response.code, response.read())
            return json.load(response)

    try:
        deadline = time.monotonic() + 45
        while True:
            try:
                health = json.loads(get("/api/health"))
                break
            except urllib.error.URLError:
                if server.poll() is not None or time.monotonic() > deadline:
                    raise
                time.sleep(0.25)
        assert health["models"]["B0"]["status"] == health["models"]["M1"]["status"] == "ready"
        assert b"<!doctype html" in get("/").lower()
        data = json.loads(get("/api/benchmarks"))
        assert [d["models"]["B0"]["n_trials"] for d in data["datasets"]] == [71237, 1200]
        for dataset in data["datasets"]:
            for graph_group in dataset["graphs"].values():
                for graph in graph_group.values():
                    assert get(graph).startswith(b"\x89PNG")
        assert get(data["training_graph"]).startswith(b"\x89PNG")

        fixture = ROOT / "data" / "in-the-wild-audit" / "audio" / "10516.wav"
        if fixture.is_file():
            audio, sr = sf.read(fixture, dtype="float32")
            audio = audio[:sr * 6]
        else:
            sr = 16000
            audio = 0.2 * np.sin(2 * np.pi * 220 * np.arange(sr * 6) / sr)
        results = []
        for encoding in ("WAV", "FLAC", "MP3"):
            buffer = io.BytesIO()
            sf.write(buffer, audio, sr, format=encoding)
            result = upload(f"smoke.{encoding.lower()}", buffer.getvalue())
            assert result["sample_rate"] == sr
            assert result["regions"][0]["end_seconds"] <= 4.0375
            assert len(result["waveform"]) == 768 and len(result["spectrogram"]["values"]) == 64
            assert [r["status"] for r in result["predictions"]] == ["ready", "ready", "pending"]
            assert all(r["confidence"] is None for r in result["predictions"])
            assert all(r["inference_ms"] > 0 for r in result["predictions"][:2])
            results.append(result)
        np.testing.assert_allclose(
            [r["score"] for r in results[0]["predictions"][:2]],
            [r["score"] for r in results[1]["predictions"][:2]],
            atol=0.01,
        )

        silence = io.BytesIO()
        sf.write(silence, np.zeros(sr // 2), sr, format="WAV")
        result = upload("silence.wav", silence.getvalue())
        assert result["repeated_pad"]
        assert all(r["label"] == "Uncertain" for r in result["predictions"][:2])
        assert upload("fake.wav", b"malformed audio", 422)["error"]
        assert upload("file.ogg", b"unsupported audio", 422)["error"]
        assert upload("empty.flac", b"", 400)["error"]
        print(json.dumps({
            "speech_fixture": fixture.is_file(),
            "timings_ms": {model: round(median(r["predictions"][i]["inference_ms"] for r in results), 1)
                           for i, model in enumerate(("B0", "M1"))},
            "analysis_median_ms": round(median(r["analysis_ms"] for r in results), 1),
            "formats": ["WAV", "FLAC", "MP3"],
        }), flush=True)
    finally:
        if server.poll() is None:
            server.send_signal(signal.CTRL_BREAK_EVENT)
            try:
                server.wait(timeout=5)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait(timeout=5)


if __name__ == "__main__":
    run()
