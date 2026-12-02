"""Small, deterministic comparison policy for the local speech-cleaning worker.

Scores are non-reference predictions, never proof of speech content. Keep
separate chronological windows so one good passage cannot hide a bad one.
"""

from __future__ import annotations

from typing import Any

import numpy as np

STRATEGY_REVISION = "speech-evidence-finishing-2026-11-29"


def verification_windows(length: int, sr: int) -> list[tuple[int, int]]:
    """Cover the actual final recording, without tiny trailing score fragments."""
    windows = [(start, min(length, start + 12 * sr)) for start in range(0, length, 12 * sr)]
    if len(windows) > 1 and windows[-1][1] - windows[-1][0] < 3 * sr:
        windows[-2:] = [(windows[-2][0], length)]
    return windows


def select_comparison_windows(audio: np.ndarray, sr: int) -> list[tuple[int, int]]:
    """At most ten scored seconds, with real context supplied by the caller.

    Long recordings contribute an active passage from each temporal third.
    Later passages favor sustained background exposure over sheer loudness;
    silent thirds retain their real position instead of duplicating a loud part.
    The model never receives concatenated unrelated source passages.
    """
    length = audio.shape[-1]
    if length <= 10 * sr:
        return [(0, length)]
    # Channel power, rather than a mono sum, preserves anti-phase recordings.
    frame = max(1, round(sr * 0.1))
    power = np.array(
        [
            np.mean(audio[:, start : start + frame].astype(np.float64) ** 2)
            for start in range(0, length, frame)
        ]
    )
    global_active = max(1e-10, float(np.quantile(power, 0.85)) * 0.04)
    width = 10 * sr // 3
    boundaries = np.linspace(0, length, 4, dtype=int)
    windows = []
    for region in range(3):
        left, right = int(boundaries[region]), int(boundaries[region + 1])
        starts = list(range(left, max(left + 1, right - width + 1), frame))
        starts.append(right - width)
        ranked = []
        for start in starts:
            segment = power[start // frame : max(start // frame + 1, (start + width) // frame)]
            high = float(np.quantile(segment, 0.85))
            low = float(np.quantile(segment, 0.20))
            if high >= global_active:
                score = high if region == 0 else low / max(high, 1e-12)
                ranked.append((score, high, -start))
        start = -max(ranked)[2] if ranked else left + (right - left - width) // 2
        windows.append((start, start + width))
    return windows


def quality_regression(after: dict[str, Any], before: dict[str, Any]) -> bool:
    """A material local loss cannot be cancelled by gains in another passage."""
    if after.get("backend") not in ("nisqa_v2", "dnsmos"):
        return True
    if before.get("backend") != after["backend"]:
        return True
    return any(
        float(after[axis]) < float(before[axis]) - tolerance
        for axis, tolerance in (
            ("discontinuity", 0.12),
            ("coloration", 0.12),
            ("mos", 0.10),
            ("noisiness", 0.15),
        )
    )


def prefer_denoiser_comparison(evidence: dict[str, Any]) -> bool:
    """Use observed source noise predictions to choose the second trial.

    This threshold only allocates the two-model comparison budget; it never
    authorizes delivery or overrides content/music eligibility or final guards.
    """
    return any(
        item.get("baseline_quality", {}).get("backend") in ("nisqa_v2", "dnsmos")
        and item["baseline_quality"].get("noisiness", 5.0) < 3.8
        for item in evidence.get("windows", [])
        if isinstance(item.get("baseline_quality"), dict)
    )


def denoiser_showed_noise_benefit(evidence: dict[str, Any]) -> bool:
    """Return True when the first denoiser trial actually improved speech noisiness.

    Used to keep room-echo reduction (`dereverb`) eligible as the second trial
    when a reverberant recording did not respond to speech denoising.
    """
    windows = evidence.get("windows", [evidence])
    for item in windows:
        after = item.get("quality")
        before = item.get("baseline_quality")
        if (
            isinstance(after, dict)
            and isinstance(before, dict)
            and after.get("backend") in ("nisqa_v2", "dnsmos")
            and before.get("backend") == after["backend"]
            and float(after["noisiness"]) - float(before["noisiness"]) >= 0.15
        ):
            return True
    return False


def aggregate_window_evidence(windows: list[dict[str, Any]]) -> dict[str, Any]:
    """Retain all window verdicts; mean scores are for preference only."""
    if not windows:
        raise ValueError("Comparison needs a real source window.")
    passed = all(item.get("passed") for item in windows)
    qualities = [item.get("quality") for item in windows]
    baselines = [item.get("baseline_quality") for item in windows]
    complete = all(qualities) and all(baselines)
    result = dict(windows[0])
    result.update(passed=passed, windows=windows)
    result["reason"] = (
        "All chronological comparison windows passed technical checks."
        if passed
        else next(item["reason"] for item in windows if not item.get("passed"))
    )
    for field, scores in (("quality", qualities), ("baseline_quality", baselines)):
        result[field] = None
        if complete:
            available: list[dict[str, Any]] = [item for item in scores if isinstance(item, dict)]
            backends = {item["backend"] for item in available}
            if len(backends) != 1:
                raise ValueError("Comparison windows used inconsistent quality backends.")
            result[field] = {
                "backend": available[0]["backend"],
                "calibrated": all(item.get("calibrated") for item in available),
                **{
                    axis: float(np.mean([item[axis] for item in available]))
                    for axis in ("mos", "noisiness", "discontinuity", "coloration")
                },
            }
    return result


def speech_rider_controls(
    levels: np.ndarray, active_mask: np.ndarray
) -> tuple[np.ndarray, dict[str, Any]]:
    if np.count_nonzero(active_mask) < 8:
        return np.zeros(len(levels)), {
            "needed": False,
            "reason": "Too few reliable speech windows for automatic riding.",
        }
    speech = levels[active_mask]
    spread = float(np.percentile(speech, 90) - np.percentile(speech, 20))
    info: dict[str, Any] = {"needed": False, "speech_spread_db": spread}
    if spread <= 10 or float(np.median(speech)) < -62:
        info["reason"] = "Measured speech dynamics did not require automatic riding."
        return np.zeros(len(levels)), info
    desired = np.zeros(len(levels))
    desired[active_mask] = np.clip(0.35 * (np.median(speech) - speech), -3, 2)
    info["needed"] = True
    return desired, info


def plan_speech_leveling(
    channel: np.ndarray,
    sr: int,
    activity: dict[str, Any] | None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Bounded slow riding from verified speech windows, never noise-floor swings.

    Natural speech dynamics remain unless the robust active-speech spread
    exceeds 10 dB. The same source-derived envelope is replayed on all candidates.
    """
    if isinstance(sr, bool) or not isinstance(sr, int) or sr <= 0:
        raise ValueError(f"sample rate must be a positive integer, got {sr!r}")
    arr = np.asarray(channel, dtype=np.float32)
    if arr.ndim != 1:
        raise ValueError(f"channel must be 1D, got shape {arr.shape}")
    gains = np.ones_like(arr)
    if arr.size == 0 or not np.all(np.isfinite(arr)):
        return gains, {
            "needed": False,
            "reason": "Channel signal is empty or non-finite; automatic riding skipped.",
        }
    frame = max(1, round(sr * 0.4))
    count = (len(arr) + frame - 1) // frame
    reason = "Reliable local speech windows were unavailable; automatic riding skipped."
    if not activity or activity.get("window_seconds") != 0.4:
        return gains, {"needed": False, "reason": reason}
    active = activity.get("active_windows", [])
    if len(active) != count or not all(type(value) is bool for value in active):
        return gains, {"needed": False, "reason": reason}
    active_mask = np.asarray(active, dtype=bool)
    if np.count_nonzero(active_mask) < 8:
        return gains, {
            "needed": False,
            "reason": "Too few reliable speech windows for automatic riding.",
        }
    rms = np.array(
        [
            np.sqrt(np.mean(arr[start : start + frame].astype(np.float64) ** 2))
            for start in range(0, len(arr), frame)
        ]
    )
    levels = 20 * np.log10(np.maximum(rms, 1e-9))
    desired, info = speech_rider_controls(levels, active_mask)
    if not info["needed"]:
        return gains, info
    centers = np.array(
        [
            0.5 * (start + min(start + frame, len(channel)) - 1)
            for start in range(0, len(channel), frame)
        ]
    )
    gain_db = np.interp(np.arange(len(channel)), centers, desired)
    gains = np.asarray(10 ** (gain_db / 20), dtype=np.float32)
    info.update(
        needed=True,
        reason="Uneven measured speech levels justified bounded slow gain riding.",
        gain_min_db=float(np.min(gain_db)),
        gain_max_db=float(np.max(gain_db)),
    )
    return gains, info


def plan_linked_speech_leveling(
    audio: np.ndarray,
    sr: int,
    activity: dict[str, Any] | None,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Share one gain curve across stereo so automatic riding cannot move the image."""
    if isinstance(sr, bool) or not isinstance(sr, int) or sr <= 0:
        raise ValueError(f"sample rate must be a positive integer, got {sr!r}")
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] < 1:
        raise ValueError(f"audio must be 2D (channels, samples), got shape {arr.shape}")
    channels = activity.get("channels", []) if activity and activity.get("available") else []
    shared = None
    if len(channels) == arr.shape[0]:
        windows = [item.get("active_windows", []) for item in channels]
        if windows and all(item.get("window_seconds") == 0.4 for item in channels):
            length = len(windows[0])
            if all(len(values) == length for values in windows):
                shared = {
                    "window_seconds": 0.4,
                    "active_windows": [
                        all(values[i] is True for values in windows) for i in range(length)
                    ],
                }
    # RMS channel power cannot cancel out-of-phase signals. It is only a level
    # measurement; per-channel speech/content/stereo eligibility is unchanged.
    power = np.asarray(np.sqrt(np.mean(arr.astype(np.float64) ** 2, axis=0)), np.float32)
    gain, info = plan_speech_leveling(power, sr, shared)
    gains = np.repeat(gain[None, :], arr.shape[0], axis=0)
    return gains, [{**info, "linked_channels": arr.shape[0]} for _ in arr]
