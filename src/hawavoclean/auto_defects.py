"""Conservative source-derived stationary mains-line evidence for automatic finishing."""

from __future__ import annotations

from typing import Any

import numpy as np


def analyze_mains_lines(channel: np.ndarray, sr: int) -> dict[str, Any]:
    """Qualify persistent, phase-coherent exact 50/60 Hz lines only.

    This deliberately misses drifting/intermittent hum. It does not notch all
    harmonics merely because a low fundamental was found, or diagnose musical
    intent. The caller must still apply content eligibility and output checks.
    """
    block = 2 * sr
    count = len(channel) // block
    if count < 4:
        return {"lines": [], "reason": "Too little context for stationary hum verification."}
    # Up to eight whole windows span the real timeline, with absolute phase.
    indices = np.unique(np.linspace(0, count - 1, min(count, 8), dtype=int))
    rms = float(np.sqrt(np.mean(channel.astype(np.float64) ** 2)))
    lines = []
    for frequency in (50.0, 60.0):
        values = []
        floors = []
        for index in indices:
            start = int(index) * block
            chunk = channel[start : start + block].astype(np.float64)
            t = np.arange(start, start + block, dtype=np.float64) / sr
            values.append(2 * np.mean(chunk * np.exp(-2j * np.pi * frequency * t)))
            floors.append(
                max(
                    abs(2 * np.mean(chunk * np.exp(-2j * np.pi * (frequency + offset) * t)))
                    for offset in (-3, -2, 2, 3)
                )
            )
        coefficients = np.asarray(values)
        coefficient = complex(np.mean(coefficients))
        amplitude = abs(coefficient)
        coherence = amplitude / max(1e-12, float(np.mean(np.abs(coefficients))))
        prominence = amplitude / max(1e-12, float(np.median(floors)))
        stable = float(np.mean(np.abs(coefficients - coefficient) <= 0.35 * amplitude))
        if (
            amplitude >= max(0.0005, 0.02 * rms)
            and coherence >= 0.95
            and prominence >= 8
            and stable >= 0.75
        ):
            lines.append(
                {
                    "hz": frequency,
                    "real": coefficient.real,
                    "imag": coefficient.imag,
                    "amplitude": amplitude,
                    "coherence": coherence,
                    "prominence": prominence,
                    "stable_window_fraction": stable,
                }
            )
    # Adjacent mains choices cannot both be assumed to be a single supply.
    if len(lines) > 1:
        return {
            "lines": [],
            "reason": "Competing stable tones were preserved as ambiguous content.",
        }
    return {
        "lines": lines,
        "reason": "A persistent mains-frequency line was measured."
        if lines
        else "No sufficiently persistent, coherent mains line was established.",
    }


def subtract_mains_lines(
    channel: np.ndarray,
    sr: int,
    lines: list[dict[str, Any]],
    *,
    start_sample: int = 0,
) -> np.ndarray:
    """Replay the fixed source estimate, preserving sample count and native phase."""
    if not lines:
        return channel.copy()
    t = np.arange(start_sample, start_sample + len(channel), dtype=np.float64) / sr
    current = channel.astype(np.float64, copy=True)
    for line in lines:
        hz, real, imag = (float(line[key]) for key in ("hz", "real", "imag"))
        if (
            hz not in (50.0, 60.0)
            or not np.isfinite([real, imag]).all()
            or abs(complex(real, imag)) > 1
        ):
            raise ValueError("Invalid fixed mains-line plan.")
        phase = 2 * np.pi * hz * t
        current -= real * np.cos(phase) - imag * np.sin(phase)
    return np.asarray(current, dtype=np.float32)
