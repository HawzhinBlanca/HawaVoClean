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


@pytest.mark.parametrize("f0", [50.0, 60.0])
def test_measured_harmonics_are_qualified_individually_and_removed_cleanly(f0: float) -> None:
    sr = 48000
    t = np.arange(sr * 10) / sr
    rng = np.random.default_rng(77)
    speech_proxy = np.asarray(
        0.025 * rng.normal(size=len(t)) + 0.03 * np.sin(2 * np.pi * 217.0 * t),
        np.float32,
    )
    hum = (
        0.020 * np.sin(2 * np.pi * f0 * t + 0.4)
        + 0.010 * np.sin(2 * np.pi * (2 * f0) * t + 1.1)
        + 0.006 * np.sin(2 * np.pi * (3 * f0) * t - 0.6)
    )
    x = np.asarray(speech_proxy + hum, np.float32)
    info = analyze_mains_lines(x, sr)
    found_hz = [line["hz"] for line in info["lines"]]
    assert found_hz == [f0, 2 * f0, 3 * f0]
    y = subtract_mains_lines(x, sr, info["lines"])
    residual_err = float(np.sqrt(np.mean((y - speech_proxy) ** 2)))
    hum_rms = float(np.sqrt(np.mean(hum**2)))
    assert residual_err < 0.03 * hum_rms

    # Exact preview-window phase parity across all qualified harmonics.
    start, end = 4 * sr + 23, 6 * sr + 91
    preview = subtract_mains_lines(x[start:end], sr, info["lines"], start_sample=start)
    assert np.array_equal(preview, y[start:end])


def test_unmeasured_harmonics_and_vibrato_musical_bass_are_preserved() -> None:
    sr = 48000
    t = np.arange(sr * 10) / sr
    rng = np.random.default_rng(91)
    # 50 Hz fundamental + 3rd harmonic (150 Hz) ONLY; 2nd harmonic (100 Hz) absent.
    base = 0.02 * rng.normal(size=len(t))
    x = np.asarray(
        base + 0.02 * np.sin(2 * np.pi * 50.0 * t) + 0.008 * np.sin(2 * np.pi * 150.0 * t),
        np.float32,
    )
    info = analyze_mains_lines(x, sr)
    assert [line["hz"] for line in info["lines"]] == [50.0, 150.0]

    # Vibrato musical bass centered at 50 Hz (±0.4 Hz at 0.35 Hz) must NOT be notched.
    inst_phase = 2 * np.pi * (50.0 * t + (0.4 / (2 * np.pi * 0.35)) * np.sin(2 * np.pi * 0.35 * t))
    musical_bass = np.asarray(0.05 * np.sin(inst_phase) + base, np.float32)
    assert not analyze_mains_lines(musical_bass, sr)["lines"]

    # Mixed 50 Hz + 60 Hz families are rejected fail-closed in subtract_mains_lines.
    with pytest.raises(ValueError, match="mixed 50 Hz and 60 Hz"):
        subtract_mains_lines(
            x,
            sr,
            [
                {"hz": 50.0, "real": 0.01, "imag": 0.0},
                {"hz": 120.0, "real": 0.01, "imag": 0.0},
            ],
        )
