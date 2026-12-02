"""File-wide, speech-gated dynamics. All channels share one smooth gain curve."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from hawavoclean.auto_strategy import speech_rider_controls
from hawavoclean.auto_voice import analyze_speech_activity


def _controls(
    path: Path, mode: str, check: Callable[[], None]
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    levels, fine_levels, activity, center_times, fine_times = [], [], [], [], []
    with sf.SoundFile(path) as reader:
        sr = reader.samplerate
        frame = max(20, round(sr * 0.4))
        for start in range(0, reader.frames, frame * 80):
            check()
            block = reader.read(frame * 80, dtype="float32", always_2d=True).T
            evidence = analyze_speech_activity(block, sr)
            if not evidence.get("available"):
                raise ValueError("The local speech detector could not verify dialogue levels.")
            windows = [channel["active_windows"] for channel in evidence["channels"]]
            power = np.mean(block.astype(np.float64) ** 2, axis=0)
            for i, left in enumerate(range(0, len(power), frame)):
                right = min(left + frame, len(power))
                active = all(i < len(w) and w[i] for w in windows)
                activity.append(active)
                levels.append(10 * np.log10(max(1e-12, float(np.mean(power[left:right])))))
                center_times.append(start + (left + right - 1) / 2)
                # Exactly twenty subwindows per 400ms frame, including non-integral rates.
                for j in range(20):
                    a = left + round(frame * j / 20)
                    b = min(right, left + round(frame * (j + 1) / 20))
                    if b > a:
                        fine_levels.append(10 * np.log10(max(1e-12, float(np.mean(power[a:b])))))
                        fine_times.append(start + (a + b - 1) / 2)
    db = np.asarray(levels)
    active_mask = np.asarray(activity, dtype=bool)
    steps, evidence = speech_rider_controls(db, active_mask)
    # A long interview can have a few quiet replies despite a narrow overall spread.
    # Ride only sustained outliers when the ordinary file-wide rider abstains.
    reliable = np.count_nonzero(active_mask) >= 8 and float(np.median(db[active_mask])) >= -62
    if not evidence["needed"] and reliable:
        delta = np.median(db[active_mask]) - db
        for direction in (1, -1):
            away = active_mask & (direction * delta > 4)
            edges = np.flatnonzero(np.diff(np.r_[False, away, False]))
            for start, end in edges.reshape(-1, 2):
                if end - start >= 4 and np.median(direction * delta[start:end]) >= 5.5:
                    steps[start:end] = np.clip(0.35 * delta[start:end], -3, 2)
    # More headroom for already-even dialogue. Narrow the knee placement smoothly
    # when the speech analysis finds a larger level mismatch between phrases.
    headroom_db = 12 - min(4.0, 2 * float(np.max(np.abs(steps))))
    if mode == "compress":
        steps.fill(0)
    times = np.asarray(fine_times)
    slow = np.interp(times, center_times, steps)
    fine_mask = np.repeat(active_mask, 20)[: len(times)]
    reduction = np.zeros(len(times))
    if mode in ("compress", "both") and reliable:
        # A soft 4 dB knee above normal speech acts on emphatic syllables only.
        fine = np.asarray(fine_levels)
        threshold = max(
            float(np.median(db[active_mask])) + headroom_db,
            float(np.percentile(fine[fine_mask], 90)) + 1,
            -45,
        )
        over = fine + slow - threshold
        wanted = np.where(over <= -2, 0, np.where(over < 2, (over + 2) ** 2 / 8, over)) / 3
        wanted = np.where(fine_mask, np.clip(wanted, 0, 2), 0)
        previous = 0.0
        for i, value in enumerate(wanted):
            coefficient = 0.64 if value > previous else 0.12
            previous += coefficient * (value - previous)
            reduction[i] = previous
    # Preserve isolated small excursions; require 120 ms of meaningful reduction or a strong peak.
    if np.max(reduction) < 1.25 and np.count_nonzero(reduction >= 0.5) < 6:
        reduction.fill(0)
    info = {
        "leveling_requested": mode != "compress",
        "compression_requested": mode != "level",
        "active_speech_windows": int(np.count_nonzero(active_mask)),
        "speech_spread_db": round(float(evidence.get("speech_spread_db", 0)), 2),
        "level_min_db": round(float(np.min(slow)), 3),
        "level_max_db": round(float(np.max(slow)), 3),
        "compression_max_db": round(float(np.max(reduction)), 3),
    }
    return times, slow - reduction, info


def finish_dialogue(
    reference: Path,
    mode: str,
    source_digest: str,
    check: Callable[[], None],
    phase: Callable[[str], None],
    original: dict[str, float | None],
) -> dict[str, Any]:
    from hawavoclean.auto_clean import (
        _json,
        _listening_match,
        _measure_file_streaming,
        _stream_copy_or_resample_wav,
    )

    times, db, info = _controls(reference, mode, check)
    fmt = sf.info(reference)
    result = reference
    final = original
    if np.max(np.abs(db)) >= 0.1:
        phase("balancing")
        tmp = reference.with_name("dialogue-working.wav")
        result = reference.with_name("result.wav")
        try:
            with (
                sf.SoundFile(reference) as src,
                sf.SoundFile(tmp, "w", fmt.samplerate, fmt.channels, subtype="FLOAT") as dst,
            ):
                for start in range(0, fmt.frames, 262144):
                    check()
                    block = src.read(262144, dtype="float32", always_2d=True)
                    gain = 10 ** (np.interp(np.arange(start, start + len(block)), times, db) / 20)
                    dst.write(block * gain[:, None])
            phase("checking")
            peak = _measure_file_streaming(tmp, check=check, measure_loudness=False)[
                "true_peak_dbtp"
            ]
            trim = min(0.0, -1.10 - peak) if peak is not None else 0.0
            info["peak_trim_db"] = round(trim, 3)
            _stream_copy_or_resample_wav(
                tmp,
                result,
                target_sr=fmt.samplerate,
                target_frames=fmt.frames,
                channels=fmt.channels,
                subtype=fmt.subtype,
                gain_linear=10 ** (trim / 20),
                check=check,
            )
            final = _measure_file_streaming(result, check=check)
            measured_peak = final["true_peak_dbtp"]
            if (
                measured_peak is None
                or measured_peak > -1.0
                or sf.info(result).frames != fmt.frames
            ):
                raise ValueError("Dialogue output failed peak or timeline verification.")
        finally:
            tmp.unlink(missing_ok=True)
    changed = result != reference
    outcome = "processed" if changed else "preserved_original"
    message = (
        (
            "Dialogue levels checked. "
            + f"Level adjustment {info['level_min_db']:+.1f} to {info['level_max_db']:+.1f} dB. "
            + (
                f"Gentle compression reduced peaks by up to {info['compression_max_db']:.1f} dB."
                if mode != "level"
                else "Compression off."
            )
        )
        if changed
        else "Your dialogue needed no audible level change. Original kept."
    )
    summary = {
        "version": 1,
        "outcome": outcome,
        "sourceDigest": source_digest,
        "selectedCandidate": "level" if changed else "preserve",
        "message": message,
        "analysis": {"level_decisions": [info]},
        "finishing": info,
        "measurements": {"original": original, "result": final},
        "listen_match": _listening_match(original, final),
        "reconstruction": {"allowed": False, "applied": False},
    }
    _json(reference.with_name("summary.json"), summary)
    manifest = {
        "version": 1,
        "outcome": outcome,
        "reference": reference.name,
        "result": result.name,
        "summary": "summary.json",
        "sample_rate": fmt.samplerate,
        "channels": fmt.channels,
        "frames": fmt.frames,
        "reconstruction_applied": False,
    }
    _json(reference.with_name("manifest.json"), manifest)
    return manifest
