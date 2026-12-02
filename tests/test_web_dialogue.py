from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from hawavoclean.finishing import web_dialogue
from hawavoclean.website_edit import _dialogue_request


@pytest.mark.parametrize(
    ("text", "mode"),
    [
        ("Even out the dialogue without compression", "level"),
        ("level the speech and add gentle compression", "both"),
        ("Please use a smooth compressor", "compress"),
        ("Level the voice but don't compress", "level"),
        ("remove voices and compress the audio", None),
        ("level the dialogue and keep the second voice natural", "level"),
    ],
)
def test_chat_dynamics_scope(text: str, mode: str | None) -> None:
    assert _dialogue_request(text) == mode


def test_compression_is_optional_linked_and_bounded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sr = 16000
    t = np.arange(sr * 5) / sr
    x = (0.06 * np.sin(2 * np.pi * 200 * t)).astype(np.float32)
    x[3 * sr : 3 * sr + 1600] *= 8
    path = tmp_path / "speech.wav"
    sf.write(path, np.stack([x, -x], axis=1), sr, subtype="FLOAT")
    monkeypatch.setattr(
        web_dialogue,
        "analyze_speech_activity",
        lambda _a, _r: {"available": True, "channels": [{"active_windows": [True] * 13}] * 2},
    )
    ta, a, quiet = web_dialogue._controls(path, "level", lambda: None)
    tb, b, loud = web_dialogue._controls(path, "both", lambda: None)
    np.testing.assert_array_equal(ta, tb)
    assert quiet["compression_max_db"] == 0 and np.all(a == 0)
    assert 0.5 <= loud["compression_max_db"] <= 2
    assert np.min(b) >= -2 and np.max(b) <= 0 and b[0] == 0
