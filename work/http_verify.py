import io
import json
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import soundfile as sf

base = "http://127.0.0.1:8765"


def get(path):
    with urlopen(base + path, timeout=30) as reply:
        return reply.read()


def upload(name, payload, expected=200):
    request = Request(f"{base}/api/analyze?" + urlencode({"filename": name, "multi_window": 1}),
                      data=payload, headers={"Origin": base, "Content-Type": "application/octet-stream"})
    try:
        reply = urlopen(request, timeout=30)
    except HTTPError as error:
        reply = error
    with reply:
        assert reply.status == expected, (reply.status, reply.read())
        return json.load(reply)


benchmark = json.loads(get("/api/benchmarks"))
assert len(benchmark["experiments"]["training_runs"]) == 3
historical = benchmark["datasets"]
assert [item["models"]["B0"]["n_trials"] for item in historical] == [71237, 1200]
external = benchmark["experiments"]["external_runs"][0]
assert [m["n_trials"] for m in external["models"].values()] == [128] * 4
for dataset in [*historical, external]:
    for model_paths in dataset["graphs"].values():
        for path in model_paths.values():
            if path is not None:
                assert get(path).startswith(b"\x89PNG\r\n\x1a\n")
stream = io.BytesIO()
sf.write(stream, [0.0] * 4000, 16000, format="WAV")
silent = upload("silence.wav", stream.getvalue())
assert silent["experimental_m1"]["status"] == "insufficient_signal"
assert all(row["label"] == "Uncertain" for row in silent["predictions"][:2])
assert upload("corrupt.wav", b"not audio", 422)["error"]
assert upload("clip.ogg", b"not audio", 422)["error"]
print("HTTP verified model metadata, historical and pilot chart routes, silence and invalid upload handling")
