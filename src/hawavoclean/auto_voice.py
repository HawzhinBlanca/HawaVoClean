"""Optional, hash-verified local speech evidence; never a music exclusion model."""

from __future__ import annotations

import hashlib
import io
import os
import threading
import warnings
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from hawavoclean.audio.resample import resample_audio
from hawavoclean.paths import app_data_root, models_dir

MODEL_SHA256 = "07b3e9d41c520f59db3ca3f38fb944eb87e641bc3108ba14254f062b3fd9b24a"
MODEL_SIZE = 2241404
UPSTREAM_COMMIT = "bfa5f8cef40abb5de2bd4a2f4c3f22778172dfec"
_LOCK = threading.Lock()


@lru_cache(maxsize=1)
def _model(raw: bytes) -> Any:
    import torch

    # Load the verified bytes themselves, not a pathname that can change
    # between verification and deserialization. No hub loader or downloads.
    # Retain the hash-pinned TorchScript archive (MODEL_SHA256/MODEL_SIZE)
    # until an upstream pinned ONNX/torch.export replacement is qualified,
    # scoping warning suppression strictly to PyTorch's Python 3.14+ JIT
    # load deprecation notice.
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=r"`?torch\.jit\.load`? is not supported in Python 3\.14\+",
            category=DeprecationWarning,
        )
        model = torch.jit.load(io.BytesIO(raw), map_location="cpu")  # type: ignore[no-untyped-call]
    return model.eval()


def analyze_speech_activity(audio: np.ndarray, sr: int) -> dict[str, Any]:
    """Support a noisy-speech decision without relaxing music/overlap checks.

    Scores are unqualified speech-activity evidence, not confidence in words,
    language, speaker identity, foreground selection or absence of music.
    """
    result: dict[str, Any] = {
        "available": False,
        "backend": "silero_vad",
        "model_sha256": MODEL_SHA256,
        "qualification": "experimental",
        "channels": [],
    }
    override = os.environ.get("HAWAVOCLEAN_SPEECH_DETECTOR_WEIGHTS")
    candidates = (
        [Path(override)]
        if override
        else [
            models_dir() / "silero-vad" / "silero_vad.jit",
            app_data_root() / "models/silero-vad/silero_vad.jit",
            Path(__file__).resolve().parents[2] / ".local-ai/models/silero-vad/silero_vad.jit",
        ]
    )
    if (
        sr <= 0
        or audio.ndim != 2
        or not 1 <= audio.shape[0] <= 2
        or not audio.size
        or not np.isfinite(audio).all()
    ):
        result["reason"] = "Reliable speech activity could not be established."
        return result
    try:
        path = next((p for p in candidates if p.is_file() and not p.is_symlink()), None)
        if path is None or path.stat().st_size != MODEL_SIZE:
            raise OSError("Missing bounded model asset")
        with path.open("rb") as stream:
            raw = stream.read(MODEL_SIZE + 1)
    except OSError:
        result["reason"] = "The verified local speech detector is unavailable."
        return result
    if len(raw) != MODEL_SIZE or hashlib.sha256(raw).hexdigest() != MODEL_SHA256:
        result["reason"] = "The local speech detector did not match its pinned identity."
        return result
    try:
        import torch

        # The caller is an isolated, one-job audio process. Do not create a
        # second thread pool for this subsecond CPU analysis.
        torch.set_num_threads(1)
        with _LOCK:
            model = _model(raw)
        with _LOCK, torch.inference_mode():
            for channel in audio:
                working = resample_audio(channel, sr, 16000)
                model.reset_states()
                high_seconds = 0.0
                window_samples = 6400  # native 0.4-second decision windows at 16 kHz
                activity = np.zeros((len(working) + window_samples - 1) // window_samples)
                for start in range(0, len(working), 512):
                    frame = working[start : start + 512]
                    observed = len(frame) / 16000
                    frame = np.pad(frame, (0, 512 - len(frame)))
                    value = float(model(torch.from_numpy(frame.copy()), 16000).item())
                    if not np.isfinite(value) or not 0 <= value <= 1:
                        raise ValueError("Invalid speech model evidence")
                    if value >= 0.8:
                        high_seconds += observed
                        # A 512-sample detector frame can cross a decision boundary.
                        end = min(start + 512, len(working))
                        for index in range(
                            start // window_samples, (end - 1) // window_samples + 1
                        ):
                            overlap = min(end, (index + 1) * window_samples) - max(
                                start, index * window_samples
                            )
                            activity[index] += overlap
                duration = len(channel) / sr
                coverage = high_seconds / duration
                result["channels"].append(
                    {
                        "high_activity_seconds": high_seconds,
                        "observed_seconds": duration,
                        "high_activity_fraction": coverage,
                        "supports_speech": high_seconds >= 1 and coverage >= 0.20,
                        "window_seconds": 0.4,
                        "active_windows": [
                            bool(
                                count
                                >= 0.5 * min(window_samples, len(working) - index * window_samples)
                            )
                            for index, count in enumerate(activity)
                        ],
                    }
                )
    except (ImportError, RuntimeError, ValueError, OSError):
        result["channels"] = []
        result["reason"] = "The local speech detector could not provide verified evidence."
        return result
    result.update(available=True, reason="Local model speech activity was measured.")
    return result
