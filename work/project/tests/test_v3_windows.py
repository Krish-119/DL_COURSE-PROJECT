import numpy as np
import pytest
import torch

from detector.data import CUT_SAMPLES
from v3.windows import score_windows, window_starts


class SampleModel(torch.nn.Module):
    def forward(self, batch):
        assert batch.shape[1] == CUT_SAMPLES
        return None, torch.stack((batch[:, 0], -batch[:, 0]), dim=1)


@pytest.mark.parametrize("extra, expected", [(-2, [0]), (0, [0]), (1, [0, 1]), (22, [0, 11, 22])])
def test_starts(extra, expected):
    assert window_starts(CUT_SAMPLES + extra, True) == expected
    assert window_starts(CUT_SAMPLES + extra, False) == [0]


def test_results_average_raw_margins_and_match_serial_scores():
    audio = np.linspace(-1, 1, num=2 * CUT_SAMPLES, dtype=np.float32)
    model = SampleModel().eval()
    result = score_windows(model, audio, three=True)
    starts = window_starts(len(audio), True)
    expected = [score_windows(model, audio[start:start + CUT_SAMPLES], three=False)["ai_margin"]
                for start in starts]
    assert [row["ai_margin"] for row in result["windows"]] == expected
    assert result["ai_margin"] == pytest.approx(np.mean(expected))
    assert result["windows"][-1]["end_seconds"] == len(audio) / 16000
