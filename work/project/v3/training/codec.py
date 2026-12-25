"""Deterministic training-only 8 kHz G.711 mu-law channel for the M1 ablation."""
from io import BytesIO

import numpy as np
from scipy.signal import resample_poly
import soundfile as sf

from tools.kaggle_train import Audio, stable_rank


def uses_codec(trial_id, epoch, seed):
    # Half the hash space. Label, speaker and generator do not enter assignment.
    return int(stable_rank(f"g711:{seed}:{epoch}:{trial_id}")[:16], 16) < 2**63


def telephone_roundtrip(audio):
    narrow = resample_poly(audio, 1, 2)
    with BytesIO() as stream:
        sf.write(stream, narrow, 8000, format="WAV", subtype="ULAW")
        stream.seek(0)
        decoded, rate = sf.read(stream, dtype="float32")
    if rate != 8000 or len(decoded) != len(narrow):
        raise ValueError("Unexpected G.711 decode result")
    restored = resample_poly(decoded, 2, 1)[:len(audio)]
    if restored.shape != audio.shape or not np.isfinite(restored).all():
        raise ValueError("Invalid channel output")
    return restored.astype(np.float32, copy=False)


class CodecTrainingAudio(Audio):
    def __init__(self, trials, epoch, seed):
        super().__init__(trials, epoch)
        if epoch is None:
            raise ValueError("Codec training requires an explicit epoch")
        self.seed = seed

    def __getitem__(self, index):
        audio, label, utt = super().__getitem__(index)
        if uses_codec(utt, self.epoch, self.seed):
            audio = telephone_roundtrip(audio)
        return audio, label, utt
