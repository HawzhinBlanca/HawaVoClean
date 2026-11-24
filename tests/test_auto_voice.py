from __future__ import annotations

import hashlib
import sys
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest

from hawavoclean import auto_voice as voice
from hawavoclean.auto_clean import _eligible
from hawavoclean.smart_safe.analyzer import StreamingAcousticReport


def report(**overrides: Any) -> StreamingAcousticReport:
    return cast(
        StreamingAcousticReport,
        SimpleNamespace(
            **{
                "valid": True,
                "speech_dominance": SimpleNamespace(conservative=0.56),
                "music_risk": SimpleNamespace(conservative=0.15),
                "crosstalk_risk": SimpleNamespace(conservative=0.20),
                "uncertainty": 0.53,
                **overrides,
            }
        ),
    )


def test_independent_speech_support_can_admit_hiss_without_lowering_music_protection() -> None:
    audio = np.ones((1, 100), np.float32) * 0.1
    support = {"available": True, "channels": [{"supports_speech": True}]}
    assert not _eligible([report()], audio)[0]
    assert _eligible([report()], audio, support)[0]
    for change in (
        {"music_risk": SimpleNamespace(conservative=0.31)},
        {"crosstalk_risk": SimpleNamespace(conservative=0.56)},
        {"uncertainty": 0.66},
        {"valid": False},
    ):
        assert not _eligible([report(**change)], audio, support)[0]
    assert not _eligible([report()], np.zeros_like(audio), support)[0]
    stereo = np.concatenate([audio, -audio])
    both = {"available": True, "channels": [{"supports_speech": True}] * 2}
    assert not _eligible([report(), report()], stereo, both)[0]
    assert not _eligible([report(), report()], np.concatenate([audio, audio]), support)[0]
    assert not _eligible([report()], audio, {**support, "available": False})[0]


def test_missing_corrupt_or_symlinked_weights_never_load_a_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    p = tmp_path / "weights.jit"
    monkeypatch.setenv("HAWAVOCLEAN_SPEECH_DETECTOR_WEIGHTS", str(p))
    monkeypatch.setattr(voice, "_model", lambda _: pytest.fail("Unverified model was loaded"))
    x = np.ones((1, 32000), np.float32) * 0.1
    assert not voice.analyze_speech_activity(x, 16000)["available"]
    p.write_bytes(b"wrong content")
    monkeypatch.setattr(voice, "MODEL_SIZE", p.stat().st_size)
    assert not voice.analyze_speech_activity(x, 16000)["available"]
    link = tmp_path / "linked.jit"
    link.symlink_to(p)
    monkeypatch.setenv("HAWAVOCLEAN_SPEECH_DETECTOR_WEIGHTS", str(link))
    assert not voice.analyze_speech_activity(x, 16000)["available"]


@pytest.mark.parametrize("value", [0.95, 0.1, float("nan")])
def test_every_channel_has_independent_state_and_observed_duration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, value: float
) -> None:
    raw = b"verified test asset"
    path = tmp_path / "weights.jit"
    path.write_bytes(raw)
    monkeypatch.setenv("HAWAVOCLEAN_SPEECH_DETECTOR_WEIGHTS", str(path))
    monkeypatch.setattr(voice, "MODEL_SIZE", len(raw))
    monkeypatch.setattr(voice, "MODEL_SHA256", hashlib.sha256(raw).hexdigest())
    resets = []

    class Model:
        def reset_states(self) -> None:
            resets.append(True)

        def __call__(self, frame: np.ndarray, sr: int) -> np.float32:
            assert frame.shape == (512,) and sr == 16000
            return np.float32(value)

    def load(received: bytes) -> Model:
        assert received == raw
        return Model()

    monkeypatch.setattr(voice, "_model", load)
    monkeypatch.setitem(
        sys.modules,
        "torch",
        SimpleNamespace(
            set_num_threads=lambda _: None,
            inference_mode=nullcontext,
            from_numpy=lambda x: x,
        ),
    )
    result = voice.analyze_speech_activity(np.ones((2, 32123), np.float32), 16000)
    if not np.isfinite(value):
        assert not result["available"] and not result["channels"]
        return
    assert result["available"] and len(resets) == 2
    for channel in result["channels"]:
        assert channel["observed_seconds"] == 32123 / 16000
        assert channel["high_activity_fraction"] == pytest.approx(float(value > 0.8))
        assert channel["supports_speech"] is (value > 0.8)
