"""Conservative source-derived stationary mains-line evidence for automatic finishing."""

from __future__ import annotations

from typing import Any

import numpy as np

_FUNDAMENTAL_FREQS = (50.0, 60.0)
_HARMONIC_ORDERS = (1, 2, 3)
_ALLOWED_MAINS_FREQS = frozenset(f0 * k for f0 in _FUNDAMENTAL_FREQS for k in _HARMONIC_ORDERS)


def _measure_stationary_line(
    channel: np.ndarray,
    sr: int,
    frequency: float,
    indices: np.ndarray,
    block: int,
) -> dict[str, float]:
    """Measure cross-block phase coherence, leave-one-out SNR, and sideband prominence."""
    sideband_offsets = (-3.0, -2.0, -1.0, -0.5, 0.5, 1.0, 2.0, 3.0)
    values = []
    block_floors = []
    sideband_vals: dict[float, list[complex]] = {off: [] for off in sideband_offsets}
    sub_values = []
    half_block = block // 2
    for index in indices:
        start = int(index) * block
        chunk = channel[start : start + block].astype(np.float64)
        t = np.arange(start, start + block, dtype=np.float64) / sr
        values.append(complex(2.0 * np.mean(chunk * np.exp(-2j * np.pi * frequency * t))))
        # Sub-block (1s) phasors catch intra-block FM vibrato on musical bass tones.
        if half_block > 0:
            for sub in range(2):
                s0 = sub * half_block
                s1 = s0 + half_block
                sub_values.append(
                    complex(
                        2.0 * np.mean(chunk[s0:s1] * np.exp(-2j * np.pi * frequency * t[s0:s1]))
                    )
                )
        outer_floor = 0.0
        for offset in sideband_offsets:
            sb = complex(2.0 * np.mean(chunk * np.exp(-2j * np.pi * (frequency + offset) * t)))
            sideband_vals[offset].append(sb)
            if abs(offset) >= 2.0:
                outer_floor = max(outer_floor, abs(sb))
        block_floors.append(outer_floor)

    coefficients = np.asarray(values, dtype=np.complex128)
    # Componentwise median phasor is immune to occasional loud voiced speech blocks.
    coefficient = complex(float(np.median(coefficients.real)), float(np.median(coefficients.imag)))
    mean_coeff = complex(np.mean(coefficients))
    amplitude = float(abs(coefficient))
    coherence = float(abs(mean_coeff)) / max(1e-12, float(np.mean(np.abs(coefficients))))
    sub_coeffs = np.asarray(sub_values, dtype=np.complex128)
    sub_coherence = (
        float(abs(np.mean(sub_coeffs))) / max(1e-12, float(np.mean(np.abs(sub_coeffs))))
        if sub_coeffs.size > 0
        else coherence
    )
    prominence = amplitude / max(1e-12, float(np.median(block_floors)))
    # Coherent sideband prominence cancels incoherent speech in neighboring bins while
    # still catching FM vibrato sidebands (e.g. +/- 0.5-1.0 Hz around a musical bass note).
    max_coherent_sideband = max(
        float(abs(np.mean(np.asarray(sb_list, dtype=np.complex128))))
        for sb_list in sideband_vals.values()
    )
    coherent_prominence = amplitude / max(1e-12, max_coherent_sideband)
    stable = float(np.mean(np.abs(coefficients - coefficient) <= 0.35 * amplitude))

    # Leave-one-block-out cross-validated phasor stability (vetoes drifting tones).
    n_blocks = len(coefficients)
    if n_blocks >= 2:
        lolo_preds = np.array(
            [
                complex(
                    float(np.median(np.delete(coefficients.real, b))),
                    float(np.median(np.delete(coefficients.imag, b))),
                )
                for b in range(n_blocks)
            ],
            dtype=np.complex128,
        )
        total_energy = float(np.sum(np.abs(coefficients) ** 2))
        residual_energy = float(np.sum(np.abs(coefficients - lolo_preds) ** 2))
        lolo_snr = (total_energy - residual_energy) / max(1e-12, residual_energy)
    else:
        lolo_snr = 0.0

    return {
        "hz": float(frequency),
        "real": float(coefficient.real),
        "imag": float(coefficient.imag),
        "amplitude": amplitude,
        "coherence": coherence,
        "sub_coherence": sub_coherence,
        "prominence": prominence,
        "coherent_prominence": coherent_prominence,
        "stable_window_fraction": stable,
        "lolo_snr": lolo_snr,
    }


def analyze_mains_lines(channel: np.ndarray, sr: int) -> dict[str, Any]:
    """Qualify persistent, phase-coherent exact 50/60 Hz lines and measured 2nd/3rd harmonics.

    This deliberately misses drifting/intermittent hum and vibrato/drifting low-frequency
    musical tones. Harmonics (k = 2, 3) are never blindly notched from a fundamental:
    each harmonic must independently pass cross-block coherence, sub-block phase stability,
    coherent sideband prominence, and amplitude gates. The caller must still apply content
    eligibility and output checks.
    """
    block = 2 * sr
    count = len(channel) // block
    if count < 4:
        return {"lines": [], "reason": "Too little context for stationary hum verification."}
    # Up to eight whole 2-second windows span the real timeline with integer cycles
    # of 50/60 Hz and their 2nd/3rd harmonics, preserving exact absolute phase.
    indices = np.unique(np.linspace(0, count - 1, min(count, 8), dtype=int))
    rms = float(np.sqrt(np.mean(channel.astype(np.float64) ** 2)))
    fundamentals: list[dict[str, Any]] = []
    for frequency in _FUNDAMENTAL_FREQS:
        stats = _measure_stationary_line(channel, sr, frequency, indices, block)
        if (
            stats["amplitude"] >= max(0.0005, 0.02 * rms)
            and stats["coherence"] >= 0.95
            and stats["sub_coherence"] >= 0.92
            and stats["prominence"] >= 8.0
            and stats["coherent_prominence"] >= 8.0
            and stats["stable_window_fraction"] >= 0.75
            and stats["lolo_snr"] >= 4.0
        ):
            stats["harmonic"] = 1
            fundamentals.append(stats)
    # Adjacent mains choices cannot both be assumed to be a single supply.
    if len(fundamentals) > 1:
        return {
            "lines": [],
            "reason": "Competing stable tones were preserved as ambiguous content.",
        }
    if not fundamentals:
        return {
            "lines": [],
            "reason": "No sufficiently persistent, coherent mains line was established.",
        }

    base = fundamentals[0]
    base_hz = float(base["hz"])
    lines: list[dict[str, Any]] = [base]
    for harmonic in _HARMONIC_ORDERS[1:]:
        harm_hz = base_hz * harmonic
        if harm_hz >= 0.45 * sr:
            continue
        stats = _measure_stationary_line(channel, sr, harm_hz, indices, block)
        # 2nd/3rd harmonics (100-180 Hz) overlap male vocal F0, so use cross-block coherent
        # sideband prominence (which cancels incoherent speech energy) + sub-block coherence.
        if (
            stats["amplitude"] >= max(0.00025, 0.006 * rms)
            and stats["coherence"] >= 0.90
            and stats["sub_coherence"] >= 0.85
            and stats["coherent_prominence"] >= 3.5
            and stats["lolo_snr"] >= 2.0
        ):
            stats["harmonic"] = harmonic
            lines.append(stats)

    reason = (
        f"A persistent {int(base_hz)} Hz mains line and {len(lines) - 1} phase-coherent "
        f"harmonic{'s were' if len(lines) - 1 != 1 else ' was'} measured."
        if len(lines) > 1
        else "A persistent mains-frequency line was measured."
    )
    return {"lines": lines, "reason": reason}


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
    families: set[float] = set()
    parsed: list[tuple[float, float, float]] = []
    for line in lines:
        hz, real, imag = (float(line[key]) for key in ("hz", "real", "imag"))
        if (
            hz not in _ALLOWED_MAINS_FREQS
            or not np.isfinite([real, imag]).all()
            or abs(complex(real, imag)) > 1.0
        ):
            raise ValueError("Invalid fixed mains-line plan.")
        families.add(50.0 if hz in (50.0, 100.0, 150.0) else 60.0)
        parsed.append((hz, real, imag))
    if len(families) > 1:
        raise ValueError("Invalid fixed mains-line plan: mixed 50 Hz and 60 Hz families.")
    t = np.arange(start_sample, start_sample + len(channel), dtype=np.float64) / sr
    current = channel.astype(np.float64, copy=True)
    for hz, real, imag in parsed:
        phase = 2.0 * np.pi * hz * t
        current -= real * np.cos(phase) - imag * np.sin(phase)
    return np.asarray(current, dtype=np.float32)
