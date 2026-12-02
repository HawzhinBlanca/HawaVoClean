"""Run in the private ONNX environment. Standard pyannote 3.0 powerset labels."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np


def one_speaker(logits: np.ndarray) -> bool:
    """Require sustained solo speech, rejecting overlap or a second speaking turn."""
    if logits.ndim != 2 or logits.shape[1] != 7 or not np.isfinite(logits).all():
        return False
    labels = logits.argmax(axis=1)
    counts = np.bincount(labels, minlength=7)
    solo = sorted(counts[1:4], reverse=True)
    # A 16.875 ms frame, at least 0.4 s of speech, at most two ambiguous frames.
    return bool(solo[0] >= 24 and solo[1] + solo[2] + counts[4:].sum() <= 2)


def main() -> int:
    from importlib import import_module
    from math import gcd

    import soundfile as sf
    from scipy.signal import resample_poly

    audio, rate = sf.read(sys.argv[2], dtype="float32")
    if audio.ndim != 1 or not 0 < len(audio) <= 10 * rate:
        return 2
    divisor = gcd(rate, 16000)
    x = resample_poly(audio, 16000 // divisor, rate // divisor)
    if np.max(np.abs(x)) < 1e-5:
        return 2
    ort = import_module("onnxruntime")  # Installed in the isolated speaker-check runtime.
    ort.disable_telemetry_events()
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    session = ort.InferenceSession(
        str(Path(sys.argv[1])), options, providers=["CPUExecutionProvider"]
    )
    padded = np.pad(x, (0, 160000 - len(x)))
    scores = session.run(None, {"input_values": padded[None, None]})[0][0]
    return 0 if one_speaker(scores[: max(0, (len(x) - 991) // 270 + 1)]) else 2


if __name__ == "__main__":
    raise SystemExit(main())
