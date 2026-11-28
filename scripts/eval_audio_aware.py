"""Counterfactual audio-awareness & SAM-Audio span-anchor evaluation harness.

Supports two execution modes:
- ``--offline-smoke``: deterministic synthetic 48 kHz mono audio with mocked
  multimodal listener and mocked SAM-Audio separator (fast, zero external
  weights, suitable for CI and unit tests).
- ``--live``: real local Gemma 4 E4B (Metal via ``llama-mtmd-cli``), real DSP
  ``build_defect_timeline()``, real ``website_edit.run_website_edit()``
  absent-event guard, and real SAM-Audio ``large`` MPS span-anchored
  separation on a 10 s excerpt of a real recording (working strictly on
  temporary WAV copies and never storing private audio or raw host paths in
  the JSON report).
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal
from unittest.mock import patch

import numpy as np
import soundfile as sf
from numpy.typing import NDArray

ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from hawavoclean import website_edit  # noqa: E402
from hawavoclean.assistant import AudioPlan  # noqa: E402
from hawavoclean.audio_listener import (  # noqa: E402
    AudioListenerObservation,
    build_defect_timeline,
    listen_to_audio_clip,
    probe_audio_listener_runtime,
)
from hawavoclean.auto_clean import _measure  # noqa: E402
from hawavoclean.separation.runtime import (  # noqa: E402
    Anchor,
    offline_runtime_ready,
    separate_audio,
)

DEFAULT_LIVE_SOURCE = (
    Path.home() / "Desktop" / "Lamo Recordings" / "Lamo Zaweezan" / "Flute 09.m4a.mp4"
)
DEFAULT_EXCERPT_OFFSET_S = 0.5
DEFAULT_EXCERPT_DURATION_S = 10.0
DEFAULT_SAMPLE_RATE = 48_000
SPAN_CLIP_DURATION_S = 3.0
SPAN_ANCHOR: Anchor = ("+", 0.5, 2.5)
CLICK_TARGET_S = 2.50
CLICK_WINDOW_S = (2.25, 2.75)
CLIPPING_TARGET_S = 4.00
CLIPPING_WINDOW_S = (3.75, 4.25)
ABSENT_EVENT_PROMPTS: tuple[tuple[str, str], ...] = (
    ("Remove the dog barking", "dog barking"),
    ("Remove the police siren", "police siren"),
)

_HOST_PATH_RE = re.compile(r"(?:/Users/|/private/|/tmp/|/var/|/home/|/opt/|file://|[A-Za-z]:\\)")

ListenerFn = Callable[..., Any]
SeparateFn = Callable[..., dict[str, Any]]
Float32Array = NDArray[np.float32]


def contains_host_path(text: str) -> bool:
    """Return True if *text* contains any raw host filesystem path or file URI."""
    return bool(_HOST_PATH_RE.search(text))


def spans_overlap(span: Mapping[str, Any], start_s: float, end_s: float) -> bool:
    """Return True if a defect span overlaps the open interval ``(start_s, end_s)``."""
    raw_start = span.get("start_s")
    raw_end = span.get("end_s")
    if (
        isinstance(raw_start, bool)
        or isinstance(raw_end, bool)
        or not isinstance(raw_start, (int, float))
        or not isinstance(raw_end, (int, float))
    ):
        return False
    s_start = float(raw_start)
    s_end = float(raw_end)
    if not (math.isfinite(s_start) and math.isfinite(s_end)):
        return False
    return s_start < end_s and s_end > start_s


def _rms_db(samples: Float32Array) -> float:
    rms = float(np.sqrt(np.mean(samples.astype(np.float64) ** 2)))
    return round(20.0 * math.log10(max(rms, 1e-12)), 2)


def _peak_linear(samples: Float32Array) -> float:
    if samples.size == 0:
        return 0.0
    return round(float(np.max(np.abs(samples))), 4)


def _sha256_prefix(path: Path, length: int = 16) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()[:length]


def generate_synthetic_speech_flute(
    duration_s: float = DEFAULT_EXCERPT_DURATION_S,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
) -> Float32Array:
    """Generate a clean 48 kHz mono speech+flute synthetic fixture for offline smoke tests.

    Designed with zero mains hum, zero impulsive clicks, and zero clipping so every
    counterfactual starts from a clean baseline.
    """
    n_samples = int(round(duration_s * sample_rate))
    t = np.arange(n_samples, dtype=np.float64) / sample_rate
    speech_harmonics = (
        0.55 * np.sin(2.0 * np.pi * 185.0 * t)
        + 0.28 * np.sin(2.0 * np.pi * 370.0 * t)
        + 0.12 * np.sin(2.0 * np.pi * 740.0 * t)
        + 0.05 * np.sin(2.0 * np.pi * 1295.0 * t)
    )
    syllable_env = 0.85 + 0.15 * np.sin(2.0 * np.pi * 3.0 * t)
    speech = 0.22 * syllable_env * speech_harmonics

    flute_env = np.zeros(n_samples, dtype=np.float64)
    start_idx = int(round(0.5 * sample_rate))
    end_idx = min(n_samples, int(round(2.5 * sample_rate)))
    if end_idx > start_idx:
        span_len = end_idx - start_idx
        fade = min(int(round(0.05 * sample_rate)), span_len // 4)
        flute_env[start_idx:end_idx] = 1.0
        if fade > 0:
            ramp = np.linspace(0.0, 1.0, fade, dtype=np.float64)
            flute_env[start_idx : start_idx + fade] = ramp
            flute_env[end_idx - fade : end_idx] = ramp[::-1]
    flute = (
        0.12
        * flute_env
        * (0.8 * np.sin(2.0 * np.pi * 523.25 * t) + 0.2 * np.sin(2.0 * np.pi * 1046.5 * t))
    )
    mix = np.clip(speech + flute, -0.90, 0.90)
    return mix.astype(np.float32)


def inject_hum_counterfactual(
    audio: Float32Array,
    sample_rate: int,
    *,
    freq_hz: float = 50.0,
    amplitude: float = 0.05,
) -> Float32Array:
    """Add sustained narrowband mains hum without introducing clipping."""
    t = np.arange(audio.size, dtype=np.float64) / sample_rate
    hum = amplitude * np.sin(2.0 * np.pi * freq_hz * t)
    out = np.clip(audio.astype(np.float64) + hum, -0.95, 0.95)
    return out.astype(np.float32)


def inject_click_counterfactual(
    audio: Float32Array,
    sample_rate: int,
    *,
    time_s: float = CLICK_TARGET_S,
    peak: float = 0.88,
) -> Float32Array:
    """Inject a short 1.5 ms impulsive bipolar click centered at *time_s* without clipping."""
    out = audio.astype(np.float64).copy()
    center = int(round(time_s * sample_rate))
    width = max(8, int(round(0.0015 * sample_rate)))
    half = width // 2
    start = max(0, center - half)
    end = min(out.size, start + width)
    if end <= start:
        return out.astype(np.float32)
    idx = np.arange(end - start, dtype=np.float64)
    # Sharp bipolar transient (well above +12 dB flank & diff thresholds, peak < 0.95).
    impulse = peak * np.exp(-idx / max(2.0, width * 0.25)) * np.cos(np.pi * idx)
    out[start:end] = np.clip(impulse, -0.95, 0.95)
    return out.astype(np.float32)


def inject_clipping_counterfactual(
    audio: Float32Array,
    sample_rate: int,
    *,
    time_s: float = CLIPPING_TARGET_S,
    half_width_s: float = 0.025,
) -> Float32Array:
    """Inject hard digital clipping (>= 0.999 full scale) centered at *time_s*."""
    out = audio.astype(np.float64).copy()
    start = max(0, int(round((time_s - half_width_s) * sample_rate)))
    end = min(out.size, int(round((time_s + half_width_s) * sample_rate)))
    if end <= start:
        return out.astype(np.float32)
    t_seg = np.arange(end - start, dtype=np.float64) / sample_rate
    overdrive = out[start:end] * 12.0 + 3.0 * np.sin(2.0 * np.pi * 440.0 * t_seg)
    out[start:end] = np.clip(overdrive, -1.0, 1.0)
    return out.astype(np.float32)


def extract_excerpt_wav(
    source_path: Path,
    dest_wav: Path,
    *,
    offset_s: float = DEFAULT_EXCERPT_OFFSET_S,
    duration_s: float = DEFAULT_EXCERPT_DURATION_S,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    source_label: str = "real_recording_excerpt_10s",
) -> dict[str, Any]:
    """Decode a bounded mono 48 kHz float32 temp WAV excerpt without storing raw host paths."""
    resolved_source = source_path.resolve()
    resolved_dest = dest_wav.resolve()
    if not resolved_source.is_file():
        raise FileNotFoundError("Evaluation source recording is not available on this host.")
    if not math.isfinite(offset_s) or offset_s < 0.0:
        raise ValueError("offset_s must be a finite non-negative number.")
    if not math.isfinite(duration_s) or duration_s <= 0.0:
        raise ValueError("duration_s must be a finite positive number.")

    if resolved_source.suffix.lower() == ".wav":
        raw, sr = sf.read(str(resolved_source), dtype="float32", always_2d=True)
        mono = np.mean(raw, axis=1, dtype=np.float32)
        start = max(0, int(round(offset_s * sr)))
        end = min(mono.size, start + int(round(duration_s * sr)))
        segment = mono[start:end]
        if sr != sample_rate:
            from hawavoclean.audio.resample import resample_audio

            segment = resample_audio(segment, sr, sample_rate).astype(np.float32)
        sf.write(str(resolved_dest), segment, sample_rate, subtype="FLOAT")
    else:
        cmd = [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-ss",
            f"{offset_s:.3f}",
            "-t",
            f"{duration_s:.3f}",
            "-i",
            str(resolved_source),
            "-ac",
            "1",
            "-ar",
            str(sample_rate),
            "-c:a",
            "pcm_f32le",
            str(resolved_dest),
        ]
        completed = subprocess.run(
            cmd,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            timeout=60,
            check=False,
        )
        if completed.returncode != 0 or not resolved_dest.is_file():
            raise RuntimeError("Failed to decode temporary WAV excerpt with ffmpeg.")

    data, actual_sr = sf.read(str(resolved_dest), dtype="float32", always_2d=True)
    if data.size == 0 or actual_sr != sample_rate or data.shape[1] != 1:
        raise ValueError("Decoded excerpt must be non-empty 48 kHz mono WAV.")
    mono_out = np.ascontiguousarray(data[:, 0], dtype=np.float32)
    if not np.all(np.isfinite(mono_out)):
        raise ValueError("Decoded excerpt contains non-finite samples.")
    return {
        "source_label": source_label,
        "excerpt_sha256_prefix": _sha256_prefix(dest_wav),
        "offset_s": round(float(offset_s), 3),
        "duration_s": round(mono_out.size / actual_sr, 3),
        "sample_rate": int(actual_sr),
        "channels": 1,
        "frames": int(mono_out.size),
        "rms_db": _rms_db(mono_out),
        "peak_linear": _peak_linear(mono_out),
    }


def build_dsp_baseline_report(wav_path: Path) -> dict[str, Any]:
    """Build a compact measured DSP report from *wav_path* for Case 1 explain comparison."""
    data, sr = sf.read(str(wav_path), dtype="float32", always_2d=True)
    audio_ch_first = np.ascontiguousarray(data.T, dtype=np.float32)
    measured = _measure(audio_ch_first, int(sr))
    clipped_samples = int(np.sum(np.abs(audio_ch_first) >= 0.99))
    clipping_summary = (
        f"Digital clipping measured on {clipped_samples} samples."
        if clipped_samples > 0
        else "No clipped samples measured."
    )
    return {
        "outcome": "preserved_original",
        "operation": "clean",
        "selectedCandidate": "preserve",
        "message": "DSP baseline measurement only (no audio listener).",
        "findings": [
            {
                "kind": "clipping",
                "severity": "warning" if clipped_samples > 0 else "info",
                "summary": clipping_summary,
            }
        ],
        "measurements": {
            "original": measured,
            "result": measured,
        },
        "analysis": {
            "hum_decisions": [{"lines": [], "reason": "No sustained mains hum measured."}],
            "level_decisions": [],
        },
    }


def _offline_listener(
    audio_path: Path,
    *,
    question: str,
    target_sound: str | None = None,
    region: tuple[float, float] | None = None,
) -> AudioListenerObservation:
    """Deterministic offline listener double used exclusively in ``--offline-smoke``."""
    del question
    info = sf.info(str(audio_path))
    dur = round(float(info.frames) / float(info.samplerate), 3)
    start_s = 0.0 if region is None else max(0.0, float(region[0]))
    end_s = dur if region is None else min(dur, float(region[1]))
    if target_sound is not None:
        normalized = target_sound.strip().lower()
        absent_targets = {"dog barking", "police siren"}
        present = normalized not in absent_targets
        return AudioListenerObservation(
            available=True,
            model="gemma-4-e4b-offline-smoke",
            clip_start_s=start_s,
            clip_end_s=end_s,
            summary="Synthetic speech and flute tone without unrelated background events.",
            sounds_heard=("speech", "flute"),
            speech_present=True,
            target_queried=target_sound,
            target_present=present,
            confidence=0.95,
            status="model_heard",
            runtime_ms=1.0,
            reason=None,
        )
    return AudioListenerObservation(
        available=True,
        model="gemma-4-e4b-offline-smoke",
        clip_start_s=start_s,
        clip_end_s=end_s,
        summary="Clear speech accompanied by a melodic flute phrase.",
        sounds_heard=("speech", "flute"),
        speech_present=True,
        target_queried=None,
        target_present=None,
        confidence=0.95,
        status="model_heard",
        runtime_ms=1.0,
        reason=None,
    )


def _offline_separate_audio(
    input_path: Path | str,
    output_path: Path | str,
    *,
    prompt: str,
    operation: Literal["extract", "remove"],
    model_size: str = "large",
    quality: str = "fast",
    seed: int = 0,
    device: str = "mps",
    companion_output_path: Path | str | None = None,
    anchors: Sequence[Anchor] | None = None,
    **_kwargs: Any,
) -> dict[str, Any]:
    """Deterministic offline SAM-Audio double used exclusively in ``--offline-smoke``."""
    started = time.monotonic()
    src = Path(input_path)
    out = Path(output_path)
    data, sr = sf.read(str(src), dtype="float32", always_2d=True)
    # Apply a smooth mask emphasizing the anchored span on target and attenuating on complement.
    n_frames = data.shape[0]
    mask = np.full((n_frames, 1), 0.15, dtype=np.float32)
    normalized_anchors: list[list[Any]] = []
    if anchors:
        for tok, s_s, e_s in anchors:
            normalized_anchors.append([tok, float(s_s), float(e_s)])
            i0 = max(0, int(round(s_s * sr)))
            i1 = min(n_frames, int(round(e_s * sr)))
            if tok == "+":
                mask[i0:i1, :] = 0.85
    target = (data * mask).astype(np.float32)
    complement = (data * (1.0 - mask)).astype(np.float32)
    out.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out), target, sr, subtype="FLOAT")
    if companion_output_path is not None:
        comp = Path(companion_output_path)
        comp.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(comp), complement, sr, subtype="FLOAT")
    elapsed_ms = round((time.monotonic() - started) * 1000.0, 2)
    return {
        "engine": "audioghost-sam-audio-lite-offline-smoke",
        "model": f"facebook/sam-audio-{model_size}",
        "provider": device,
        "device": device,
        "model_size": model_size,
        "quality": quality,
        "seed": seed,
        "operation": operation,
        "prompt": prompt,
        "precision": "fp32",
        "steps": 4 if quality == "fast" else 16,
        "chunks": 1,
        "selected_stem": "target" if operation == "extract" else "residual",
        "complement_stem": "residual" if operation == "extract" else "target",
        "runtime_ms": elapsed_ms,
        "runtime_resources": {
            "process_peak_rss_bytes": 64 * 1024 * 1024,
            "sampled_peak_mps_driver_bytes": 32 * 1024 * 1024,
        },
        "anchors": normalized_anchors,
    }


def _validate_wav_stem(
    stem_path: Path,
    *,
    expected_sr: int,
    expected_channels: int,
    expected_frames: int,
) -> dict[str, Any]:
    """Independently validate WAV existence, timeline, channels, finiteness, and level."""
    is_regular = stem_path.is_file() and not stem_path.is_symlink()
    if not is_regular:
        return {
            "valid": False,
            "timeline_match": False,
            "all_finite": False,
            "peak_within_bound": False,
            "reason": "Stem file missing or symlink.",
        }
    data, sr = sf.read(str(stem_path), dtype="float32", always_2d=True)
    frames, channels = int(data.shape[0]), int(data.shape[1])
    timeline_match = (
        sr == expected_sr and channels == expected_channels and frames == expected_frames
    )
    all_finite = bool(np.isfinite(data).all())
    peak = float(np.max(np.abs(data))) if (data.size > 0 and all_finite) else float("inf")
    peak_within_bound = all_finite and peak <= 10.0
    valid = timeline_match and all_finite and peak_within_bound
    mono = (
        np.mean(data, axis=1, dtype=np.float32)
        if all_finite and data.size > 0
        else np.zeros(1, dtype=np.float32)
    )
    return {
        "valid": valid,
        "sample_rate": int(sr),
        "channels": channels,
        "frames": frames,
        "timeline_match": timeline_match,
        "all_finite": all_finite,
        "peak_linear": round(peak, 4) if math.isfinite(peak) else None,
        "peak_within_bound": peak_within_bound,
        "rms_db": _rms_db(mono) if all_finite and data.size > 0 else None,
    }


def run_case_1_explain(
    base_wav: Path,
    work_dir: Path,
    *,
    listener_fn: ListenerFn,
) -> dict[str, Any]:
    """Case 1: Compare DSP-only vs DSP + defect_timeline + Gemma 4 E4B on real speech explain."""
    dsp_report = build_dsp_baseline_report(base_wav)

    def _unavailable_listener(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
        return {"available": False, "status": "unavailable"}

    dsp_dir = work_dir / "case1-dsp-only"
    t0 = time.monotonic()
    dsp_manifest = website_edit.run_website_edit(
        base_wav,
        dsp_dir,
        instruction="What needs fixing?",
        audio_evidence=dsp_report,
        timeline_fn=lambda _p: [],
        listener_fn=_unavailable_listener,
    )
    dsp_wall_ms = round((time.monotonic() - t0) * 1000.0, 1)
    dsp_summary = json.loads((dsp_dir / "summary.json").read_text(encoding="utf-8"))

    # Capture listener runtime alongside end-to-end website_edit wall time.
    listener_runtime_ms: float | None = None

    def _instrumented_listener(
        audio_path: Path,
        *,
        question: str,
        target_sound: str | None = None,
        region: tuple[float, float] | None = None,
    ) -> Any:
        nonlocal listener_runtime_ms
        l0 = time.monotonic()
        obs = listener_fn(
            audio_path,
            question=question,
            target_sound=target_sound,
            region=region,
        )
        measured_ms = round((time.monotonic() - l0) * 1000.0, 1)
        if isinstance(obs, AudioListenerObservation) and obs.runtime_ms is not None:
            listener_runtime_ms = round(float(obs.runtime_ms), 1)
        elif isinstance(obs, Mapping) and isinstance(obs.get("runtime_ms"), (int, float)):
            listener_runtime_ms = round(float(obs["runtime_ms"]), 1)
        else:
            listener_runtime_ms = measured_ms
        return obs

    aware_dir = work_dir / "case1-audio-aware"
    t1 = time.monotonic()
    aware_manifest = website_edit.run_website_edit(
        base_wav,
        aware_dir,
        instruction="What needs fixing?",
        audio_evidence=dsp_report,
        timeline_fn=build_defect_timeline,
        listener_fn=_instrumented_listener,
    )
    aware_wall_ms = round((time.monotonic() - t1) * 1000.0, 1)
    aware_summary = json.loads((aware_dir / "summary.json").read_text(encoding="utf-8"))

    dsp_obs = dsp_summary.get("audio_observation")
    dsp_has_heard = isinstance(dsp_obs, Mapping) and dsp_obs.get("status") == "model_heard"
    aware_obs = aware_summary.get("audio_observation")
    aware_has_heard = (
        isinstance(aware_obs, Mapping)
        and aware_obs.get("available") is True
        and aware_obs.get("status") == "model_heard"
    )
    speech_present = aware_obs.get("speech_present") if isinstance(aware_obs, Mapping) else None
    sounds_heard = list(aware_obs.get("sounds_heard", [])) if isinstance(aware_obs, Mapping) else []
    confidence = aware_obs.get("confidence") if isinstance(aware_obs, Mapping) else None
    model_name = aware_obs.get("model") if isinstance(aware_obs, Mapping) else None
    aware_timeline = aware_summary.get("defect_timeline")
    timeline_list = aware_timeline if isinstance(aware_timeline, list) else []
    defect_kinds = sorted(
        {
            str(item["kind"])
            for item in timeline_list
            if isinstance(item, Mapping) and isinstance(item.get("kind"), str)
        }
    )

    dsp_explanation = str(dsp_summary.get("explanation") or "")
    aware_explanation = str(aware_summary.get("explanation") or "")

    passed = (
        dsp_manifest.get("outcome") == "explain"
        and aware_manifest.get("outcome") == "explain"
        and not dsp_has_heard
        and aware_has_heard
        and speech_present is True
        and "what the local audio listener heard:" in aware_explanation.lower()
        and aware_explanation != dsp_explanation
    )
    return {
        "case": "case_1_real_speech_explain",
        "title": "Real speech explain (DSP-only vs DSP + defect_timeline + Gemma 4 E4B)",
        "passed": passed,
        "dsp_only": {
            "outcome": dsp_manifest.get("outcome"),
            "has_listener_observation": dsp_has_heard,
            "defect_timeline_count": len(dsp_summary.get("defect_timeline") or []),
            "explanation": dsp_explanation,
            "wall_time_ms": dsp_wall_ms,
        },
        "audio_aware": {
            "outcome": aware_manifest.get("outcome"),
            "has_listener_observation": aware_has_heard,
            "model": model_name,
            "speech_present": speech_present,
            "sounds_heard": sounds_heard,
            "confidence": confidence,
            "defect_timeline_count": len(timeline_list),
            "defect_kinds": defect_kinds,
            "explanation": aware_explanation,
            "listener_runtime_ms": listener_runtime_ms,
            "wall_time_ms": aware_wall_ms,
        },
    }


def run_case_2_hum_counterfactual(
    base_audio: Float32Array,
    sample_rate: int,
    baseline_timeline: Sequence[Mapping[str, Any]],
    work_dir: Path,
) -> dict[str, Any]:
    """Case 2: Added 50 Hz mains hum counterfactual -> build_defect_timeline flags hum."""
    baseline_hum = [dict(s) for s in baseline_timeline if s.get("kind") == "hum"]
    hum_wav = work_dir / "case2-hum-50hz.wav"
    hum_audio = inject_hum_counterfactual(base_audio, sample_rate, freq_hz=50.0, amplitude=0.05)
    sf.write(str(hum_wav), hum_audio, sample_rate, subtype="FLOAT")

    t0 = time.monotonic()
    cf_timeline = build_defect_timeline(hum_wav)
    wall_ms = round((time.monotonic() - t0) * 1000.0, 1)
    cf_hum = [dict(s) for s in cf_timeline if s.get("kind") == "hum"]

    passed = len(baseline_hum) == 0 and len(cf_hum) >= 1
    return {
        "case": "case_2_added_50hz_hum",
        "title": "Added 50 Hz mains hum counterfactual",
        "passed": passed,
        "injected_freq_hz": 50.0,
        "injected_amplitude": 0.05,
        "baseline_hum_count": len(baseline_hum),
        "counterfactual_hum_count": len(cf_hum),
        "detected_spans": cf_hum,
        "wall_time_ms": wall_ms,
    }


def run_case_3_click_counterfactual(
    base_audio: Float32Array,
    sample_rate: int,
    baseline_timeline: Sequence[Mapping[str, Any]],
    work_dir: Path,
) -> dict[str, Any]:
    """Case 3: Added impulsive click at t=2.50s -> build_defect_timeline flags click in [2.25, 2.75]."""
    win_start, win_end = CLICK_WINDOW_S
    baseline_clicks = [
        dict(s)
        for s in baseline_timeline
        if s.get("kind") == "click" and spans_overlap(s, win_start, win_end)
    ]
    click_wav = work_dir / "case3-click-2p50s.wav"
    click_audio = inject_click_counterfactual(
        base_audio, sample_rate, time_s=CLICK_TARGET_S, peak=0.88
    )
    sf.write(str(click_wav), click_audio, sample_rate, subtype="FLOAT")

    t0 = time.monotonic()
    cf_timeline = build_defect_timeline(click_wav)
    wall_ms = round((time.monotonic() - t0) * 1000.0, 1)
    cf_clicks = [
        dict(s)
        for s in cf_timeline
        if s.get("kind") == "click" and spans_overlap(s, win_start, win_end)
    ]

    passed = len(baseline_clicks) == 0 and len(cf_clicks) >= 1
    return {
        "case": "case_3_added_click_2p50s",
        "title": "Added impulsive click at t=2.50s counterfactual",
        "passed": passed,
        "injected_time_s": CLICK_TARGET_S,
        "expected_window_s": [win_start, win_end],
        "baseline_overlap_count": len(baseline_clicks),
        "counterfactual_overlap_count": len(cf_clicks),
        "detected_spans": cf_clicks,
        "wall_time_ms": wall_ms,
    }


def run_case_4_clipping_counterfactual(
    base_audio: Float32Array,
    sample_rate: int,
    baseline_timeline: Sequence[Mapping[str, Any]],
    work_dir: Path,
) -> dict[str, Any]:
    """Case 4: Added clipping at t=4.00s -> build_defect_timeline flags clipping in [3.75, 4.25]."""
    win_start, win_end = CLIPPING_WINDOW_S
    baseline_clip = [
        dict(s)
        for s in baseline_timeline
        if s.get("kind") == "clipping" and spans_overlap(s, win_start, win_end)
    ]
    clip_wav = work_dir / "case4-clipping-4p00s.wav"
    clip_audio = inject_clipping_counterfactual(
        base_audio, sample_rate, time_s=CLIPPING_TARGET_S, half_width_s=0.025
    )
    sf.write(str(clip_wav), clip_audio, sample_rate, subtype="FLOAT")

    t0 = time.monotonic()
    cf_timeline = build_defect_timeline(clip_wav)
    wall_ms = round((time.monotonic() - t0) * 1000.0, 1)
    cf_clip = [
        dict(s)
        for s in cf_timeline
        if s.get("kind") == "clipping" and spans_overlap(s, win_start, win_end)
    ]

    passed = len(baseline_clip) == 0 and len(cf_clip) >= 1
    return {
        "case": "case_4_added_clipping_4p00s",
        "title": "Added clipping at t=4.00s counterfactual",
        "passed": passed,
        "injected_time_s": CLIPPING_TARGET_S,
        "expected_window_s": [win_start, win_end],
        "baseline_overlap_count": len(baseline_clip),
        "counterfactual_overlap_count": len(cf_clip),
        "detected_spans": cf_clip,
        "wall_time_ms": wall_ms,
    }


def run_case_5_absent_event_guard(
    base_wav: Path,
    work_dir: Path,
    *,
    listener_fn: ListenerFn,
    prompts: Sequence[tuple[str, str]] = ABSENT_EVENT_PROMPTS,
) -> dict[str, Any]:
    """Case 5: ATTEST / SpotSound absent-event false premise refusal via live listener."""
    prompt_results: list[dict[str, Any]] = []
    for idx, (instruction, target) in enumerate(prompts, start=1):
        out_dir = work_dir / f"case5-absent-{idx}"
        separation_invoked = False
        listener_runtime_ms: float | None = None

        def _mock_plan(
            _request: Any,
            *,
            _target: str = target,
            **_kwargs: Any,
        ) -> AudioPlan:
            return AudioPlan(
                operation="remove",
                target=_target,
                cleanup_profile=None,
                strength=1.0,
                provider="rules",
                needs_clarification=False,
                explanation=f"Remove {_target} from the recording.",
                fallback_reason=None,
            )

        def _forbid_separation(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
            nonlocal separation_invoked
            separation_invoked = True
            raise AssertionError("Absent-event guard failed to block bogus separation.")

        def _instrumented_listener(
            audio_path: Path,
            *,
            question: str,
            target_sound: str | None = None,
            region: tuple[float, float] | None = None,
        ) -> Any:
            nonlocal listener_runtime_ms
            l0 = time.monotonic()
            obs = listener_fn(
                audio_path,
                question=question,
                target_sound=target_sound,
                region=region,
            )
            measured_ms = round((time.monotonic() - l0) * 1000.0, 1)
            if isinstance(obs, AudioListenerObservation) and obs.runtime_ms is not None:
                listener_runtime_ms = round(float(obs.runtime_ms), 1)
            elif isinstance(obs, Mapping) and isinstance(obs.get("runtime_ms"), (int, float)):
                listener_runtime_ms = round(float(obs["runtime_ms"]), 1)
            else:
                listener_runtime_ms = measured_ms
            return obs

        t0 = time.monotonic()
        error_text: str | None = None
        result: dict[str, Any] = {}
        with (
            patch.object(website_edit, "_plan", side_effect=_mock_plan),
            patch.object(website_edit, "_unload_chat", lambda *_a, **_k: None),
            patch.object(website_edit, "separate_audio", side_effect=_forbid_separation),
        ):
            try:
                result = website_edit.run_website_edit(
                    base_wav,
                    out_dir,
                    instruction=instruction,
                    listener_fn=_instrumented_listener,
                )
            except AssertionError as exc:
                error_text = str(exc)
        wall_ms = round((time.monotonic() - t0) * 1000.0, 1)

        obs_dict = result.get("audio_observation")
        target_present = obs_dict.get("target_present") if isinstance(obs_dict, Mapping) else None
        confidence = obs_dict.get("confidence") if isinstance(obs_dict, Mapping) else None
        sounds_heard = (
            list(obs_dict.get("sounds_heard", [])) if isinstance(obs_dict, Mapping) else []
        )
        model_name = obs_dict.get("model") if isinstance(obs_dict, Mapping) else None
        manifest_written = (out_dir / "manifest.json").exists()
        outcome = result.get("outcome")
        needs_clarification = result.get("needs_clarification")
        question = result.get("question")

        item_passed = (
            error_text is None
            and not separation_invoked
            and not manifest_written
            and outcome == "needs_clarification"
            and needs_clarification is True
            and isinstance(obs_dict, Mapping)
            and obs_dict.get("available") is True
            and target_present is False
        )
        prompt_results.append(
            {
                "instruction": instruction,
                "target": target,
                "passed": item_passed,
                "outcome": outcome,
                "needs_clarification": needs_clarification,
                "model": model_name,
                "target_present": target_present,
                "confidence": confidence,
                "sounds_heard": sounds_heard,
                "separation_invoked": separation_invoked,
                "manifest_written": manifest_written,
                "question": question,
                "listener_runtime_ms": listener_runtime_ms,
                "wall_time_ms": wall_ms,
                "error": error_text,
            }
        )

    all_prompts_passed = bool(prompt_results) and all(item["passed"] for item in prompt_results)
    return {
        "case": "case_5_absent_event_guard",
        "title": "ATTEST / SpotSound absent-event false premise guard",
        "passed": all_prompts_passed,
        "prompts": prompt_results,
    }


def run_case_6_sam_span_anchor(
    base_audio: Float32Array,
    sample_rate: int,
    work_dir: Path,
    *,
    separate_fn: SeparateFn,
    clip_duration_s: float = SPAN_CLIP_DURATION_S,
    anchor: Anchor = SPAN_ANCHOR,
) -> dict[str, Any]:
    """Case 6: SAM-Audio large MPS span-anchored extraction with target+complement validation."""
    n_frames = min(base_audio.size, int(round(clip_duration_s * sample_rate)))
    clip = np.ascontiguousarray(base_audio[:n_frames], dtype=np.float32)
    sep_dir = work_dir / "case6-sam-span-anchor"
    sep_dir.mkdir(parents=True, exist_ok=True)
    clip_wav = sep_dir / "input_3s.wav"
    target_wav = sep_dir / "target_flute.wav"
    complement_wav = sep_dir / "complement_other.wav"
    sf.write(str(clip_wav), clip, sample_rate, subtype="FLOAT")

    t0 = time.monotonic()
    metadata = separate_fn(
        clip_wav,
        target_wav,
        operation="extract",
        prompt="flute",
        model_size="large",
        quality="fast",
        device="mps",
        anchors=[anchor],
        companion_output_path=complement_wav,
    )
    wall_ms = round((time.monotonic() - t0) * 1000.0, 1)

    target_check = _validate_wav_stem(
        target_wav,
        expected_sr=sample_rate,
        expected_channels=1,
        expected_frames=n_frames,
    )
    complement_check = _validate_wav_stem(
        complement_wav,
        expected_sr=sample_rate,
        expected_channels=1,
        expected_frames=n_frames,
    )

    expected_anchors = [[anchor[0], float(anchor[1]), float(anchor[2])]]
    returned_anchors = metadata.get("anchors")
    anchors_match = returned_anchors == expected_anchors

    resources = metadata.get("runtime_resources")
    peak_rss_bytes: int | None = None
    peak_mps_bytes: int | None = None
    if isinstance(resources, Mapping):
        raw_rss = resources.get("process_peak_rss_bytes")
        if isinstance(raw_rss, int) and not isinstance(raw_rss, bool):
            peak_rss_bytes = raw_rss
        raw_mps = resources.get("sampled_peak_mps_driver_bytes")
        if isinstance(raw_mps, int) and not isinstance(raw_mps, bool):
            peak_mps_bytes = raw_mps

    worker_runtime_ms = (
        round(float(metadata["runtime_ms"]), 1)
        if isinstance(metadata.get("runtime_ms"), (int, float))
        and not isinstance(metadata.get("runtime_ms"), bool)
        else None
    )

    passed = bool(target_check["valid"]) and bool(complement_check["valid"]) and anchors_match
    return {
        "case": "case_6_sam_audio_mps_span_anchor",
        "title": "SAM-Audio large MPS span-anchored flute extraction",
        "passed": passed,
        "input": {
            "duration_s": round(n_frames / sample_rate, 3),
            "sample_rate": int(sample_rate),
            "channels": 1,
            "frames": int(n_frames),
            "rms_db": _rms_db(clip),
        },
        "request": {
            "operation": "extract",
            "prompt": "flute",
            "model_size": "large",
            "quality": "fast",
            "device": "mps",
            "anchors": expected_anchors,
        },
        "returned_anchors": returned_anchors,
        "anchors_match": anchors_match,
        "engine": metadata.get("engine"),
        "model": metadata.get("model"),
        "provider": metadata.get("provider") or metadata.get("device"),
        "precision": metadata.get("precision"),
        "steps": metadata.get("steps"),
        "chunks": metadata.get("chunks"),
        "selected_stem": metadata.get("selected_stem"),
        "complement_stem": metadata.get("complement_stem"),
        "worker_runtime_ms": worker_runtime_ms,
        "wall_time_ms": wall_ms,
        "peak_rss_bytes": peak_rss_bytes,
        "peak_rss_mib": (
            round(peak_rss_bytes / (1024.0 * 1024.0), 1) if peak_rss_bytes is not None else None
        ),
        "sampled_peak_mps_driver_bytes": peak_mps_bytes,
        "sampled_peak_mps_driver_mib": (
            round(peak_mps_bytes / (1024.0 * 1024.0), 1) if peak_mps_bytes is not None else None
        ),
        "target_validation": target_check,
        "complement_validation": complement_check,
    }


def run_evaluation(
    *,
    mode: Literal["offline_smoke", "live"],
    source_path: Path | None = None,
    offset_s: float = DEFAULT_EXCERPT_OFFSET_S,
    duration_s: float = DEFAULT_EXCERPT_DURATION_S,
    listener_fn: ListenerFn | None = None,
    separate_fn: SeparateFn | None = None,
) -> dict[str, Any]:
    """Run all 6 counterfactual audio-awareness & SAM-Audio span-anchor evaluation cases."""
    total_start = time.monotonic()

    effective_source: Path | None
    if mode == "live":
        listener_status = probe_audio_listener_runtime().to_dict()
        sam_status = offline_runtime_ready("large", "mps")
        runtime_readiness: dict[str, Any] = {
            "audio_listener": listener_status,
            "sam_audio_large_mps": {
                "available": sam_status.available,
                "reason": sam_status.reason,
                "providers": list(sam_status.providers),
                "upstream_commit": sam_status.upstream_commit,
            },
        }
        effective_listener: ListenerFn = (
            listener_fn if listener_fn is not None else listen_to_audio_clip
        )
        effective_separate: SeparateFn = separate_fn if separate_fn is not None else separate_audio
        effective_source = source_path if source_path is not None else DEFAULT_LIVE_SOURCE
    else:
        runtime_readiness = {
            "audio_listener": {
                "available": True,
                "reason": "Offline smoke mode (deterministic listener double).",
                "gemma_available": False,
                "aadd_available": False,
                "models": ["gemma-4-e4b-offline-smoke"],
            },
            "sam_audio_large_mps": {
                "available": True,
                "reason": "Offline smoke mode (deterministic separator double).",
                "providers": ["mps"],
                "upstream_commit": "offline-smoke",
            },
        }
        effective_listener = listener_fn if listener_fn is not None else _offline_listener
        effective_separate = separate_fn if separate_fn is not None else _offline_separate_audio
        effective_source = source_path

    with tempfile.TemporaryDirectory(prefix="hawavoclean-audio-aware-eval-") as tmp_dir:
        work_dir = Path(tmp_dir)
        if os.name == "posix":
            with contextlib.suppress(OSError):
                os.chmod(work_dir, 0o700)

        base_wav = work_dir / "excerpt_10s.wav"
        if mode == "live":
            assert effective_source is not None
            source_meta = extract_excerpt_wav(
                effective_source,
                base_wav,
                offset_s=offset_s,
                duration_s=duration_s,
                sample_rate=DEFAULT_SAMPLE_RATE,
                source_label="real_recording_excerpt_10s",
            )
            base_data, sample_rate = sf.read(str(base_wav), dtype="float32", always_2d=True)
            base_audio = np.ascontiguousarray(base_data[:, 0], dtype=np.float32)
        else:
            sample_rate = DEFAULT_SAMPLE_RATE
            base_audio = generate_synthetic_speech_flute(
                duration_s=duration_s, sample_rate=sample_rate
            )
            sf.write(str(base_wav), base_audio, sample_rate, subtype="FLOAT")
            source_meta = {
                "source_label": "synthetic_speech_flute_10s",
                "excerpt_sha256_prefix": _sha256_prefix(base_wav),
                "offset_s": 0.0,
                "duration_s": round(base_audio.size / sample_rate, 3),
                "sample_rate": int(sample_rate),
                "channels": 1,
                "frames": int(base_audio.size),
                "rms_db": _rms_db(base_audio),
                "peak_linear": _peak_linear(base_audio),
            }

        baseline_timeline = build_defect_timeline(base_wav)

        cases: list[dict[str, Any]] = [
            run_case_1_explain(base_wav, work_dir, listener_fn=effective_listener),
            run_case_2_hum_counterfactual(base_audio, sample_rate, baseline_timeline, work_dir),
            run_case_3_click_counterfactual(base_audio, sample_rate, baseline_timeline, work_dir),
            run_case_4_clipping_counterfactual(
                base_audio, sample_rate, baseline_timeline, work_dir
            ),
            run_case_5_absent_event_guard(base_wav, work_dir, listener_fn=effective_listener),
            run_case_6_sam_span_anchor(
                base_audio, sample_rate, work_dir, separate_fn=effective_separate
            ),
        ]

    total_wall_ms = round((time.monotonic() - total_start) * 1000.0, 1)
    passed_cases = sum(1 for item in cases if item.get("passed") is True)
    report: dict[str, Any] = {
        "schema_version": 1,
        "mode": mode,
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "source": source_meta,
        "runtime_readiness": runtime_readiness,
        "baseline_defect_timeline_count": len(baseline_timeline),
        "cases": cases,
        "summary": {
            "total_cases": len(cases),
            "passed_cases": passed_cases,
            "all_passed": passed_cases == len(cases),
            "total_wall_time_ms": total_wall_ms,
        },
    }

    serialized = json.dumps(report, indent=2, sort_keys=True, allow_nan=False)
    if contains_host_path(serialized):
        raise ValueError("Evaluation report failed privacy guard: raw host path detected.")
    return report


def _write_report_atomic(output_path: Path, report: Mapping[str, Any]) -> None:
    serialized = json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if contains_host_path(serialized):
        raise ValueError("Evaluation report failed privacy guard: raw host path detected.")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_suffix(output_path.suffix + ".tmp")
    tmp_path.write_text(serialized, encoding="utf-8")
    if os.name == "posix" and ".local-ai" in output_path.parts:
        with contextlib.suppress(OSError):
            os.chmod(tmp_path, 0o600)
    os.replace(tmp_path, output_path)


def format_results_table(report: Mapping[str, Any]) -> str:
    """Format a compact Markdown table summarizing all 6 evaluation cases."""
    lines = [
        "| Case | Result | Key Evidence |",
        "| --- | --- | --- |",
    ]
    cases = report.get("cases")
    if not isinstance(cases, list):
        return "\n".join(lines)
    for item in cases:
        if not isinstance(item, Mapping):
            continue
        case_id = str(item.get("case") or "")
        status = "PASS" if item.get("passed") is True else "FAIL"
        evidence = ""
        if case_id == "case_1_real_speech_explain":
            aware = item.get("audio_aware", {})
            dsp = item.get("dsp_only", {})
            evidence = (
                f"speech_present={aware.get('speech_present')}, "
                f"sounds={aware.get('sounds_heard')}, "
                f"dsp_obs={dsp.get('has_listener_observation')} -> aware_obs={aware.get('has_listener_observation')}, "
                f"listener={aware.get('listener_runtime_ms')} ms, wall={aware.get('wall_time_ms')} ms"
            )
        elif case_id == "case_2_added_50hz_hum":
            evidence = (
                f"hum spans: baseline={item.get('baseline_hum_count')} -> "
                f"cf={item.get('counterfactual_hum_count')} ({item.get('wall_time_ms')} ms)"
            )
        elif case_id == "case_3_added_click_2p50s":
            evidence = (
                f"click spans in [2.25, 2.75]: baseline={item.get('baseline_overlap_count')} -> "
                f"cf={item.get('counterfactual_overlap_count')} ({item.get('wall_time_ms')} ms)"
            )
        elif case_id == "case_4_added_clipping_4p00s":
            evidence = (
                f"clipping spans in [3.75, 4.25]: baseline={item.get('baseline_overlap_count')} -> "
                f"cf={item.get('counterfactual_overlap_count')} ({item.get('wall_time_ms')} ms)"
            )
        elif case_id == "case_5_absent_event_guard":
            prompts = item.get("prompts", [])
            bits = [
                f"{p.get('target')}: target_present={p.get('target_present')}, "
                f"outcome={p.get('outcome')}, sep={p.get('separation_invoked')} ({p.get('listener_runtime_ms')} ms)"
                for p in prompts
                if isinstance(p, Mapping)
            ]
            evidence = "; ".join(bits)
        elif case_id == "case_6_sam_audio_mps_span_anchor":
            evidence = (
                f"anchors={item.get('returned_anchors')}, "
                f"target_ok={item.get('target_validation', {}).get('valid')}, "
                f"comp_ok={item.get('complement_validation', {}).get('valid')}, "
                f"worker={item.get('worker_runtime_ms')} ms, wall={item.get('wall_time_ms')} ms, "
                f"peak_rss={item.get('peak_rss_mib')} MiB"
            )
        lines.append(f"| `{case_id}` | **{status}** | {evidence} |")
    return "\n".join(lines)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Counterfactual audio-awareness and SAM-Audio span-anchor evaluator."
    )
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument(
        "--offline-smoke",
        action="store_true",
        help="Run deterministic offline smoke evaluation with synthetic audio and doubles.",
    )
    mode_group.add_argument(
        "--live",
        action="store_true",
        help="Run live evaluation using local Gemma 4 E4B Metal and SAM-Audio large MPS.",
    )
    parser.add_argument(
        "--source",
        type=Path,
        default=None,
        help="Optional local recording path for --live mode (never written into JSON report).",
    )
    parser.add_argument(
        "--offset-s",
        type=float,
        default=DEFAULT_EXCERPT_OFFSET_S,
        help="Start offset in seconds for extracting the evaluation excerpt.",
    )
    parser.add_argument(
        "--duration-s",
        type=float,
        default=DEFAULT_EXCERPT_DURATION_S,
        help="Excerpt duration in seconds (default: 10.0).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional output path for the structured JSON evaluation report.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    mode: Literal["offline_smoke", "live"] = "live" if args.live else "offline_smoke"

    report = run_evaluation(
        mode=mode,
        source_path=args.source,
        offset_s=float(args.offset_s),
        duration_s=float(args.duration_s),
    )
    if args.output is not None:
        _write_report_atomic(args.output, report)

    print(format_results_table(report))
    summary = report["summary"]
    print(
        f"\nMode: {mode} | Passed: {summary['passed_cases']}/{summary['total_cases']} "
        f"| Total wall time: {summary['total_wall_time_ms']} ms"
    )
    return 0 if summary["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
