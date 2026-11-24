from __future__ import annotations

import numpy as np
import pytest
from scipy.signal import chirp

from hawavoclean.auto_defects import analyze_mains_lines, subtract_mains_lines


@pytest.mark.parametrize("sr", [8000, 44100, 48000])
def test_measured_mains_removal_preserves_other_content_and_exact_preview_phase(sr: int) -> None:
    t = np.arange(sr * 10) / sr
    rng = np.random.default_rng(34)
    background = np.asarray(
        0.02 * rng.normal(size=len(t)) + 0.03 * np.sin(2 * np.pi * 183 * t), np.float32
    )
    hum = 0.015 * np.sin(2 * np.pi * 50 * t + 0.7)
    x = np.asarray(background + hum, np.float32)
    info = analyze_mains_lines(x, sr)
    assert len(info["lines"]) == 1 and info["lines"][0]["hz"] == 50
    y = subtract_mains_lines(x, sr, info["lines"])
    assert y.shape == x.shape and np.isfinite(y).all()
    assert np.sqrt(np.mean((y - background) ** 2)) < 0.02 * np.sqrt(np.mean(hum**2))
    start, end = 3 * sr + 17, 7 * sr + 11
    preview = subtract_mains_lines(x[start:end], sr, info["lines"], start_sample=start)
    assert np.array_equal(preview, y[start:end])


def test_short_unstable_and_competing_lines_are_preserved() -> None:
    sr = 8000
    t = np.arange(sr * 12) / sr
    tone = np.asarray(0.02 * np.sin(2 * np.pi * 50 * t), np.float32)
    assert not analyze_mains_lines(tone[: sr * 3], sr)["lines"]
    drifting = np.asarray(0.02 * chirp(t, 49, 12, 51), np.float32)
    assert not analyze_mains_lines(drifting, sr)["lines"]
    competing = np.asarray(tone + 0.02 * np.sin(2 * np.pi * 60 * t), np.float32)
    assert not analyze_mains_lines(competing, sr)["lines"]
    assert not analyze_mains_lines(np.zeros_like(tone), sr)["lines"]
    assert np.array_equal(subtract_mains_lines(tone, sr, []), tone)
