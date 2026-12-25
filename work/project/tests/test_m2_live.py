from pathlib import Path
import io

import numpy as np
import soundfile as sf

from v2.server import Demo


def test_live_m2_and_silence():
    demo = Demo()
    assert set(demo.models) == {"B0", "M1", "M2"}
    for active in (False, True):
        stream = io.BytesIO()
        signal = np.sin(np.arange(34000) * .05) * (0.25 if active else 0)
        sf.write(stream, signal, 16000, format="WAV")
        results = demo.analyze(stream.getvalue(), "sample.wav")["predictions"]
        assert [r["model"] for r in results] == ["B0", "M1", "M2"]
        m2 = results[-1]
        assert m2["reference_p_ai"] is None
        assert m2["status"] == "ready"
        expected = "Likely AI-generated" if m2["score"] >= 0 else "Likely Human"
        assert m2["label"] == (expected if active else "Uncertain")
