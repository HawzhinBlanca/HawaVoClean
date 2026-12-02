"""Offline-only local multimodal audio listener and deterministic defect timeline.

Provides:
- Deterministic windowed DSP defect detection (clipping, click, hum, hiss,
  level_drop, noise_burst) over native-rate audio with optional verified AADD
  model spans.
- Fast stat/receipt runtime probing against ``.local-ai/audio-listener-runtime.json``
  with zero weight loading and zero network access.
- Bounded, supervised local audio listening via ``llama-mtmd-cli`` (Gemma 4 E4B)
  under :class:`ProcessSupervisor` with strict JSON parsing and path redaction.
"""

from __future__ import annotations

import contextlib
import json
import logging
import math
import os
import re
import shutil
import stat
import subprocess
import tempfile
import threading
import time
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Literal, cast

import numpy as np
import soundfile as sf

from hawavoclean.audio.resample import resample_audio
from hawavoclean.process_supervisor import ProcessSupervisor

_logger = logging.getLogger(__name__)

RECEIPT_FILENAME = "audio-listener-runtime.json"
RECEIPT_VERSION = 1
_MAX_RECEIPT_BYTES = 65_536
_MAX_STDOUT_BYTES = 128 * 1024
_MAX_STDERR_BYTES = 64 * 1024
_MAX_SUMMARY_CHARS = 240
_MAX_OBSERVATION_SUMMARY_CHARS = 500
_MAX_SOUNDS_HEARD = 12
_MAX_SOUND_LABEL_CHARS = 64
_MAX_CLIP_HARD_S = 30.0
_MIN_CLIP_S = 0.05
_LISTENER_SAMPLE_RATE = 16_000
_DEFAULT_LOCAL_ROOT = Path(__file__).resolve().parents[2] / ".local-ai"

GEMMA_MODEL_ID = "gemma-4-e4b"
GEMMA_REPO = "ggml-org/gemma-4-E4B-it-GGUF"
GEMMA_REVISION = "8903cb408c7df39cde2ed15fac397e6d7be92951"
GEMMA_MODEL_FILENAME = "gemma-4-E4B-it-Q4_0.gguf"
GEMMA_MODEL_BYTES = 4_590_807_392
GEMMA_MODEL_SHA256 = "a555b900214b477d8880e7832e0b8925e139b0159640036b09fe472b6f2097f2"
GEMMA_MMPROJ_FILENAME = "mmproj-gemma-4-E4B-it-Q8_0.gguf"
GEMMA_MMPROJ_BYTES = 559_874_848
GEMMA_MMPROJ_SHA256 = "9257f21a0f5358204b4a612cff83fad2e56412f4f607f0049331ce60c0cf9d34"
GEMMA_MODEL_RELPATH = f"gemma-4-e4b/{GEMMA_MODEL_FILENAME}"
GEMMA_MMPROJ_RELPATH = f"gemma-4-e4b/{GEMMA_MMPROJ_FILENAME}"

AADD_MODEL_ID = "aadd-v3.1"
AADD_REPO = "gertelrina/aadd"
AADD_REVISION = "30a8ebfb1aa5e4bb8a9bb4362bfe3b77eb27fe80"
AADD_FILENAME = "aadd_v3_1_whisper_small_frames.pt"
AADD_BYTES = 177_314_186
AADD_SHA256 = "2c16784eed10b47f6b071373d0420245470b017bbc2b3e59b2c27ae73568348b"
AADD_RELPATH = f"aadd/{AADD_FILENAME}"

_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_HOST_PATH_RE = re.compile(
    r"(?:file://[^\s\"'<>|,;)\]]+"
    r"|/(?:Users|home|private|tmp|var|opt|etc|Volumes|Library|System|usr|Applications|root)"
    r"(?:/[^\s\"'<>|,;)\]]*)+"
    r"|[A-Za-z]:\\[^\s\"'<>|,;)\]]+)",
)
_SECRET_TOKEN_RE = re.compile(
    r"\b(?:sk-proj-[A-Za-z0-9_-]{8,}|hf_[A-Za-z0-9]{8,}|ghp_[A-Za-z0-9]{8,})\b"
)
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x1f\x7f]+")
_FENCED_JSON_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL | re.IGNORECASE)


def _sanitize_text(value: str, *, max_len: int = _MAX_SUMMARY_CHARS) -> str:
    """Remove control characters, redact host paths and tokens, and cap length."""
    cleaned = _CONTROL_CHARS_RE.sub(" ", value).strip()
    cleaned = _HOST_PATH_RE.sub("[redacted-path]", cleaned)
    cleaned = _SECRET_TOKEN_RE.sub("[redacted-token]", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if len(cleaned) > max_len:
        cleaned = cleaned[: max(0, max_len - 1)].rstrip() + "…"
    return cleaned


def _safe_float(value: float, *, ndigits: int = 3, default: float = 0.0) -> float:
    if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value):
        return default
    return round(float(value), ndigits)


def _clamp_confidence(value: float) -> float:
    if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value):
        return 0.0
    return round(min(1.0, max(0.0, float(value))), 3)


@dataclass(frozen=True)
class DefectSpan:
    """One time-localized acoustic defect span on the native recording timeline."""

    kind: str
    start_s: float
    end_s: float
    severity: Literal["info", "warning"]
    status: Literal["measured", "estimated", "model_detected"]
    method: str
    confidence: float
    summary: str

    def to_dict(self) -> dict[str, Any]:
        start = max(0.0, _safe_float(self.start_s))
        end = max(start, _safe_float(self.end_s))
        return {
            "kind": _sanitize_text(self.kind, max_len=40),
            "start_s": start,
            "end_s": end,
            "severity": self.severity,
            "status": self.status,
            "method": _sanitize_text(self.method, max_len=64),
            "confidence": _clamp_confidence(self.confidence),
            "summary": _sanitize_text(self.summary, max_len=_MAX_SUMMARY_CHARS),
        }


@dataclass(frozen=True)
class AudioListenerObservation:
    """Structured observation returned by the bounded local audio listener."""

    available: bool
    model: str | None
    clip_start_s: float
    clip_end_s: float
    summary: str
    sounds_heard: tuple[str, ...]
    speech_present: bool | None
    target_queried: str | None
    target_present: bool | None
    confidence: float | None
    status: Literal["model_heard", "unavailable", "error"]
    runtime_ms: float | None = None
    reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        start = max(0.0, _safe_float(self.clip_start_s))
        end = max(start, _safe_float(self.clip_end_s))
        sounds = [
            item
            for item in (
                _sanitize_text(sound, max_len=_MAX_SOUND_LABEL_CHARS)
                for sound in self.sounds_heard[:_MAX_SOUNDS_HEARD]
            )
            if item
        ]
        confidence = None if self.confidence is None else _clamp_confidence(self.confidence)
        runtime_ms = (
            None if self.runtime_ms is None else max(0.0, _safe_float(self.runtime_ms, ndigits=1))
        )
        return {
            "available": bool(self.available),
            "model": None if self.model is None else _sanitize_text(self.model, max_len=80),
            "clip_start_s": start,
            "clip_end_s": end,
            "summary": _sanitize_text(self.summary, max_len=_MAX_OBSERVATION_SUMMARY_CHARS),
            "sounds_heard": sounds,
            "speech_present": self.speech_present,
            "target_queried": None
            if self.target_queried is None
            else _sanitize_text(self.target_queried, max_len=120),
            "target_present": self.target_present,
            "confidence": confidence,
            "status": self.status,
            "runtime_ms": runtime_ms,
            "reason": None
            if self.reason is None
            else _sanitize_text(self.reason, max_len=_MAX_SUMMARY_CHARS),
        }


@dataclass(frozen=True)
class ListenerRuntimeStatus:
    """Fast stat-only readiness report for local audio-listener models."""

    available: bool
    reason: str
    gemma_available: bool = False
    aadd_available: bool = False
    models: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "available": bool(self.available),
            "reason": _sanitize_text(self.reason, max_len=_MAX_SUMMARY_CHARS),
            "gemma_available": bool(self.gemma_available),
            "aadd_available": bool(self.aadd_available),
            "models": list(self.models),
        }


@dataclass(frozen=True)
class _VerifiedRuntimeAssets:
    status: ListenerRuntimeStatus
    gemma_model_path: Path | None = None
    gemma_mmproj_path: Path | None = None
    llama_cli_path: Path | None = None
    aadd_checkpoint_path: Path | None = None


def _resolve_local_root(local_root: Path | None) -> Path:
    return _DEFAULT_LOCAL_ROOT if local_root is None else Path(local_root)


def _resolve_llama_mtmd_cli(hint: str | None = None) -> Path | None:
    """Find an executable ``llama-mtmd-cli`` binary without running it."""
    candidates: list[Path] = []
    if hint:
        hint_path = Path(hint)
        if hint_path.is_absolute() and hint_path.name == "llama-mtmd-cli":
            candidates.append(hint_path)
    which_hit = shutil.which("llama-mtmd-cli")
    if which_hit:
        candidates.append(Path(which_hit))
    candidates.extend(
        [
            Path("/opt/homebrew/bin/llama-mtmd-cli"),
            Path("/usr/local/bin/llama-mtmd-cli"),
        ]
    )
    seen: set[Path] = set()
    for candidate in candidates:
        if candidate in seen:
            continue
        seen.add(candidate)
        try:
            if candidate.name != "llama-mtmd-cli":
                continue
            if candidate.is_file() and os.access(candidate, os.X_OK):
                return candidate
        except OSError:
            continue
    return None


def _is_safe_relpath(relpath: str, expected_relpath: str) -> bool:
    if relpath != expected_relpath:
        return False
    path = Path(relpath)
    return not path.is_absolute() and ".." not in path.parts


def _verify_pinned_model_file(
    models_root: Path,
    record: Any,
    *,
    expected_relpath: str,
    expected_filename: str,
    expected_sha256: str,
) -> Path:
    if not isinstance(record, Mapping):
        raise ValueError("Invalid asset record in audio listener receipt.")
    relpath = record.get("relpath")
    filename = record.get("filename")
    expected_bytes = record.get("bytes")
    expected_mtime_ns = record.get("verified_mtime_ns")
    sha256 = record.get("sha256")
    if (
        not isinstance(relpath, str)
        or not _is_safe_relpath(relpath, expected_relpath)
        or filename != expected_filename
        or not isinstance(expected_bytes, int)
        or isinstance(expected_bytes, bool)
        or expected_bytes <= 0
        or not isinstance(expected_mtime_ns, int)
        or isinstance(expected_mtime_ns, bool)
        or not isinstance(sha256, str)
        or not _HEX64_RE.fullmatch(sha256)
    ):
        raise ValueError("Malformed pinned asset metadata in receipt.")
    if sha256 != expected_sha256:
        raise ValueError("Model artifact digest does not match pinned source.")

    if models_root.is_symlink() or not models_root.is_dir():
        raise ValueError("Local models directory is missing or invalid.")

    # Reject symlinks along every path component under models_root.
    current = models_root
    for part in Path(relpath).parts:
        current = current / part
        if current.is_symlink():
            raise ValueError("Symlinked model artifact rejected.")

    resolved_root = models_root.resolve()
    resolved_file = current.resolve()
    if not resolved_file.is_relative_to(resolved_root):
        raise ValueError("Model artifact escapes local models directory.")

    st = os.lstat(current)
    if not stat.S_ISREG(st.st_mode):
        raise ValueError("Model artifact is not a regular file.")
    if st.st_size != expected_bytes or st.st_mtime_ns != expected_mtime_ns:
        raise ValueError("Model artifact failed size or mtime integrity check.")
    return current


def _load_receipt(local_root: Path) -> dict[str, Any]:
    receipt_path = local_root / RECEIPT_FILENAME
    try:
        st = os.lstat(receipt_path)
    except OSError as exc:
        raise ValueError("Audio listener runtime receipt is not installed.") from exc

    if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
        raise ValueError("Audio listener runtime receipt must be a regular non-symlink file.")
    if os.name == "posix" and (stat.S_IMODE(st.st_mode) & 0o077) != 0:
        raise ValueError("Audio listener runtime receipt has insecure file permissions.")
    if st.st_size <= 0 or st.st_size > _MAX_RECEIPT_BYTES:
        raise ValueError("Audio listener runtime receipt size is invalid.")

    with receipt_path.open("rb") as stream:
        raw = stream.read(_MAX_RECEIPT_BYTES + 1)
    if len(raw) > _MAX_RECEIPT_BYTES:
        raise ValueError("Audio listener runtime receipt exceeds size limit.")
    try:
        parsed = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("Audio listener runtime receipt is not valid JSON.") from exc
    if not isinstance(parsed, dict) or parsed.get("version") != RECEIPT_VERSION:
        raise ValueError("Audio listener runtime receipt version is unsupported.")
    return parsed


def _inspect_runtime_assets(*, local_root: Path | None = None) -> _VerifiedRuntimeAssets:
    root = _resolve_local_root(local_root)
    try:
        receipt = _load_receipt(root)
    except ValueError as exc:
        return _VerifiedRuntimeAssets(
            status=ListenerRuntimeStatus(
                available=False,
                reason=_sanitize_text(str(exc)),
            )
        )

    models_root = root / "models"
    gemma_model_path: Path | None = None
    gemma_mmproj_path: Path | None = None
    llama_cli_path: Path | None = None
    aadd_checkpoint_path: Path | None = None
    gemma_issue: str | None = None
    aadd_issue: str | None = None

    gemma_section = receipt.get("gemma_4_e4b")
    if gemma_section is not None:
        try:
            if not isinstance(gemma_section, Mapping):
                raise ValueError("Gemma 4 E4B receipt entry is malformed.")
            if (
                gemma_section.get("repo") != GEMMA_REPO
                or gemma_section.get("revision") != GEMMA_REVISION
            ):
                raise ValueError("Gemma 4 E4B receipt revision does not match pinned source.")
            gemma_model_path = _verify_pinned_model_file(
                models_root,
                gemma_section.get("model"),
                expected_relpath=GEMMA_MODEL_RELPATH,
                expected_filename=GEMMA_MODEL_FILENAME,
                expected_sha256=GEMMA_MODEL_SHA256,
            )
            gemma_mmproj_path = _verify_pinned_model_file(
                models_root,
                gemma_section.get("mmproj"),
                expected_relpath=GEMMA_MMPROJ_RELPATH,
                expected_filename=GEMMA_MMPROJ_FILENAME,
                expected_sha256=GEMMA_MMPROJ_SHA256,
            )
            cli_hint = receipt.get("llama_mtmd_cli")
            llama_cli_path = _resolve_llama_mtmd_cli(
                cli_hint if isinstance(cli_hint, str) else None
            )
            if llama_cli_path is None:
                raise ValueError("llama-mtmd-cli executable is not installed.")
        except ValueError as exc:
            gemma_model_path = None
            gemma_mmproj_path = None
            llama_cli_path = None
            gemma_issue = _sanitize_text(str(exc))

    aadd_section = receipt.get("aadd")
    if aadd_section is not None:
        try:
            if not isinstance(aadd_section, Mapping):
                raise ValueError("AADD receipt entry is malformed.")
            if (
                aadd_section.get("repo") != AADD_REPO
                or aadd_section.get("revision") != AADD_REVISION
            ):
                raise ValueError("AADD receipt revision does not match pinned source.")
            aadd_checkpoint_path = _verify_pinned_model_file(
                models_root,
                aadd_section.get("checkpoint"),
                expected_relpath=AADD_RELPATH,
                expected_filename=AADD_FILENAME,
                expected_sha256=AADD_SHA256,
            )
        except ValueError as exc:
            aadd_checkpoint_path = None
            aadd_issue = _sanitize_text(str(exc))

    gemma_available = (
        gemma_model_path is not None
        and gemma_mmproj_path is not None
        and llama_cli_path is not None
    )
    aadd_available = aadd_checkpoint_path is not None
    models: list[str] = []
    if gemma_available:
        models.append(GEMMA_MODEL_ID)
    if aadd_available:
        models.append(AADD_MODEL_ID)

    if gemma_available and aadd_available:
        reason = "Local audio listener (Gemma 4 E4B) and AADD detector are verified and ready."
    elif gemma_available:
        reason = "Local audio listener (Gemma 4 E4B) is verified and ready."
    elif gemma_issue is not None:
        reason = gemma_issue
    elif aadd_available:
        reason = "AADD detector is verified, but Gemma 4 E4B audio listener is not installed."
    elif aadd_issue is not None:
        reason = aadd_issue
    else:
        reason = "No verified audio listener models are configured in the receipt."

    return _VerifiedRuntimeAssets(
        status=ListenerRuntimeStatus(
            available=gemma_available,
            reason=_sanitize_text(reason),
            gemma_available=gemma_available,
            aadd_available=aadd_available,
            models=tuple(models),
        ),
        gemma_model_path=gemma_model_path,
        gemma_mmproj_path=gemma_mmproj_path,
        llama_cli_path=llama_cli_path,
        aadd_checkpoint_path=aadd_checkpoint_path,
    )


def probe_audio_listener_runtime(*, local_root: Path | None = None) -> ListenerRuntimeStatus:
    """Verify local audio listener receipt and model file metadata without loading weights."""
    return _inspect_runtime_assets(local_root=local_root).status


# ---------------------------------------------------------------------------
# Deterministic DSP defect timeline
# ---------------------------------------------------------------------------


def _merge_spans(spans: Sequence[DefectSpan], *, gap_s: float) -> list[DefectSpan]:
    if not spans:
        return []
    grouped: dict[tuple[str, str], list[DefectSpan]] = {}
    for span in spans:
        grouped.setdefault((span.kind, span.status), []).append(span)

    merged: list[DefectSpan] = []
    for group in grouped.values():
        ordered = sorted(group, key=lambda item: (item.start_s, item.end_s))
        current = ordered[0]
        for nxt in ordered[1:]:
            if nxt.start_s <= current.end_s + gap_s:
                severity: Literal["info", "warning"] = (
                    "warning"
                    if current.severity == "warning" or nxt.severity == "warning"
                    else "info"
                )
                confidence = max(current.confidence, nxt.confidence)
                summary = nxt.summary if nxt.confidence > current.confidence else current.summary
                current = DefectSpan(
                    kind=current.kind,
                    start_s=current.start_s,
                    end_s=max(current.end_s, nxt.end_s),
                    severity=severity,
                    status=current.status,
                    method=current.method,
                    confidence=confidence,
                    summary=summary,
                )
            else:
                merged.append(current)
                current = nxt
        merged.append(current)
    merged.sort(key=lambda item: (item.start_s, item.end_s, item.kind))
    return merged


def _spectral_flatness(power: np.ndarray[Any, np.dtype[np.float64]]) -> float:
    if power.size == 0:
        return 0.0
    clipped = np.maximum(power, 1e-24)
    arith = float(np.mean(clipped))
    if arith <= 1e-20:
        return 0.0
    geom = float(np.exp(np.mean(np.log(clipped))))
    return float(min(1.0, max(0.0, geom / arith)))


def _detect_clipping(
    audio_2d: np.ndarray[Any, np.dtype[np.float64]],
    sr: int,
    win_samples: int,
) -> list[DefectSpan]:
    spans: list[DefectSpan] = []
    n_samples = audio_2d.shape[0]
    peak_per_sample = np.max(np.abs(audio_2d), axis=1)
    for start in range(0, n_samples, win_samples):
        end = min(n_samples, start + win_samples)
        clipped = int(np.sum(peak_per_sample[start:end] >= 0.99))
        if clipped >= 1:
            conf = min(0.99, 0.85 + 0.14 * min(1.0, clipped / 10.0))
            spans.append(
                DefectSpan(
                    kind="clipping",
                    start_s=start / sr,
                    end_s=end / sr,
                    severity="warning",
                    status="measured",
                    method="dsp_peak_clipping",
                    confidence=conf,
                    summary=f"Digital clipping measured at >=0.99 full scale ({clipped} sample{'s' if clipped != 1 else ''}).",
                )
            )
    return spans


def _detect_clicks(
    audio_2d: np.ndarray[Any, np.dtype[np.float64]],
    sr: int,
    window_s: float,
) -> list[DefectSpan]:
    n_samples = audio_2d.shape[0]
    frame_len = max(8, int(round(sr * 0.002)))
    n_frames = n_samples // frame_len
    if n_frames < 12:
        return []

    peak_signal = np.max(np.abs(audio_2d[: n_frames * frame_len]), axis=1)
    diff_signal = np.empty_like(peak_signal)
    diff_signal[0] = 0.0
    diff_signal[1:] = np.abs(np.diff(peak_signal))

    frames_peak = peak_signal.reshape(n_frames, frame_len).max(axis=1)
    frames_diff = diff_signal.reshape(n_frames, frame_len).max(axis=1)

    guard = 4  # exclude +/- 8 ms around candidate
    flank_span = 25  # +/- 50 ms flank window
    raw_hits: list[tuple[int, float]] = []

    for idx in range(n_frames):
        val = float(frames_peak[idx])
        if val < 0.02:
            continue
        left_start = max(0, idx - flank_span)
        left_end = max(0, idx - guard)
        right_start = min(n_frames, idx + guard + 1)
        right_end = min(n_frames, idx + flank_span + 1)

        left_flank = frames_peak[left_start:left_end]
        right_flank = frames_peak[right_start:right_end]
        if left_flank.size == 0 and right_flank.size == 0:
            continue

        # Require the impulse to exceed BOTH available flanks so sustained speech
        # onsets/offsets are not misclassified as clicks.
        flank_levels: list[float] = []
        if left_flank.size > 0:
            flank_levels.append(float(np.median(left_flank)))
        if right_flank.size > 0:
            flank_levels.append(float(np.median(right_flank)))
        flank_ref = max(max(flank_levels), 1e-4)
        excess_db = 20.0 * math.log10(max(val, 1e-9) / flank_ref)

        diff_flanks: list[float] = []
        if left_flank.size > 0:
            diff_flanks.append(float(np.median(frames_diff[left_start:left_end])))
        if right_flank.size > 0:
            diff_flanks.append(float(np.median(frames_diff[right_start:right_end])))
        diff_ref = max(max(diff_flanks), 1e-4)
        diff_excess_db = 20.0 * math.log10(max(float(frames_diff[idx]), 1e-9) / diff_ref)

        if excess_db > 12.0 and diff_excess_db > 10.0:
            raw_hits.append((idx, excess_db))

    if not raw_hits:
        return []

    # Group contiguous hit frames and keep only genuinely short impulses (<= 24 ms).
    max_impulse_frames = max(3, int(round(0.024 / (frame_len / sr))))
    runs: list[list[tuple[int, float]]] = [[raw_hits[0]]]
    for hit in raw_hits[1:]:
        if hit[0] <= runs[-1][-1][0] + 2:
            runs[-1].append(hit)
        else:
            runs.append([hit])

    spans: list[DefectSpan] = []
    for run in runs:
        width_frames = run[-1][0] - run[0][0] + 1
        if width_frames > max_impulse_frames:
            continue
        peak_excess = max(item[1] for item in run)
        start_s = max(0.0, (run[0][0] * frame_len) / sr)
        end_s = min(n_samples / sr, ((run[-1][0] + 1) * frame_len) / sr)
        if end_s - start_s < 0.01:
            end_s = min(n_samples / sr, start_s + min(0.02, window_s))
        conf = min(0.96, 0.65 + (peak_excess - 12.0) / 30.0)
        spans.append(
            DefectSpan(
                kind="click",
                start_s=start_s,
                end_s=end_s,
                severity="warning",
                status="measured",
                method="dsp_impulsive_transient",
                confidence=conf,
                summary=f"Short impulsive click/pop measured (+{peak_excess:.1f} dB above surrounding audio).",
            )
        )
    return spans


def _detect_hum(
    mono: np.ndarray[Any, np.dtype[np.float64]],
    sr: int,
    win_samples: int,
) -> list[DefectSpan]:
    n_samples = mono.size
    if n_samples < int(sr * 0.25) or sr < 400:
        return []

    # Use a 1.0 s analysis window (when available) centered on each timeline hop
    # for ~1 Hz narrowband resolution around 50/60 Hz.
    analysis_len = min(n_samples, max(win_samples, int(round(sr * 1.0))))
    hann = np.hanning(analysis_len).astype(np.float64)
    hann_sum = float(np.sum(hann))
    if hann_sum <= 0.0:
        return []
    t_local = np.arange(analysis_len, dtype=np.float64) / sr

    offsets = (-6.0, -5.0, -4.0, -3.0, 3.0, 4.0, 5.0, 6.0)
    bases: dict[float, np.ndarray[Any, np.dtype[np.complex128]]] = {}
    flank_bases: dict[float, list[np.ndarray[Any, np.dtype[np.complex128]]]] = {}
    for hz in (50.0, 60.0):
        bases[hz] = np.asarray(hann * np.exp(-2j * np.pi * hz * t_local), dtype=np.complex128)
        flank_bases[hz] = [
            np.asarray(hann * np.exp(-2j * np.pi * (hz + offset) * t_local), dtype=np.complex128)
            for offset in offsets
        ]

    hits: list[tuple[int, float, float, float, float]] = []
    n_windows = math.ceil(n_samples / win_samples)
    for w_idx in range(n_windows):
        start = w_idx * win_samples
        end = min(n_samples, start + win_samples)
        center = (start + end) // 2
        a_start = max(0, min(n_samples - analysis_len, center - analysis_len // 2))
        chunk = mono[a_start : a_start + analysis_len]

        best_hz: float | None = None
        best_prom_db = 0.0
        for hz in (50.0, 60.0):
            tone_amp = float(2.0 * abs(np.dot(chunk, bases[hz])) / hann_sum)
            if tone_amp < 0.002:
                continue
            flank_amps = [
                float(2.0 * abs(np.dot(chunk, basis)) / hann_sum) for basis in flank_bases[hz]
            ]
            flank_med = max(float(np.median(flank_amps)), 1e-9)
            prom_db = 20.0 * math.log10(tone_amp / flank_med)
            if prom_db >= 10.0 and prom_db > best_prom_db:
                best_hz = hz
                best_prom_db = prom_db
        if best_hz is not None:
            hits.append((w_idx, start / sr, end / sr, best_hz, best_prom_db))

    if not hits:
        return []

    # Require sustained hum (>= 2 consecutive windows when clip has >= 2 windows).
    min_run = 2 if n_windows >= 2 else 1
    runs: list[list[tuple[int, float, float, float, float]]] = [[hits[0]]]
    for item in hits[1:]:
        if item[0] == runs[-1][-1][0] + 1 and item[3] == runs[-1][-1][3]:
            runs[-1].append(item)
        else:
            runs.append([item])

    spans: list[DefectSpan] = []
    for run in runs:
        if len(run) < min_run:
            continue
        hz = int(round(run[0][3]))
        prom_db = float(np.median([item[4] for item in run]))
        conf = min(0.97, 0.70 + (prom_db - 10.0) / 35.0)
        spans.append(
            DefectSpan(
                kind="hum",
                start_s=run[0][1],
                end_s=run[-1][2],
                severity="warning",
                status="measured",
                method="dsp_narrowband_mains_hum",
                confidence=conf,
                summary=f"Sustained {hz} Hz mains hum measured ({prom_db:.1f} dB tonal prominence).",
            )
        )
    return spans


def _analyze_spectral_windows(
    mono: np.ndarray[Any, np.dtype[np.float64]],
    sr: int,
    win_samples: int,
) -> list[dict[str, float]]:
    n_samples = mono.size
    n_windows = math.ceil(n_samples / win_samples)
    rows: list[dict[str, float]] = []
    for w_idx in range(n_windows):
        start = w_idx * win_samples
        end = min(n_samples, start + win_samples)
        chunk = mono[start:end]
        if chunk.size < 16:
            continue
        rms = float(np.sqrt(np.mean(chunk * chunk)))
        rms_db = 20.0 * math.log10(max(rms, 1e-12))

        window = np.hanning(chunk.size).astype(np.float64)
        win_norm = float(np.sum(window * window))
        spec = np.fft.rfft(chunk * window)
        power = (np.abs(spec) ** 2) / max(win_norm * chunk.size, 1e-12)
        # Account for single-sided spectrum (double interior bins).
        if power.size > 2:
            power[1:-1] *= 2.0
        freqs = np.fft.rfftfreq(chunk.size, d=1.0 / sr)

        total_power = float(np.sum(power))
        speech_mask = (freqs >= 100.0) & (freqs <= 4000.0)
        hf_hi = min(12_000.0, 0.48 * sr)
        hf_mask = (
            (freqs >= 5000.0) & (freqs <= hf_hi)
            if hf_hi > 5200.0
            else np.zeros_like(freqs, dtype=bool)
        )
        bb_hi = min(8000.0, 0.48 * sr)
        bb_mask = (freqs >= 200.0) & (freqs <= bb_hi)
        hi_mid_mask = (freqs >= 2200.0) & (freqs <= bb_hi)

        speech_power = float(np.sum(power[speech_mask])) if np.any(speech_mask) else 0.0
        hf_bins = power[hf_mask] if np.any(hf_mask) else np.empty(0, dtype=np.float64)
        hf_power = float(np.sum(hf_bins)) if hf_bins.size > 0 else 0.0
        hf_peak_share = float(np.max(hf_bins)) / max(hf_power, 1e-24) if hf_bins.size > 0 else 1.0
        hi_mid_power = float(np.sum(power[hi_mid_mask])) if np.any(hi_mid_mask) else 0.0

        speech_db = 10.0 * math.log10(max(speech_power, 1e-24))
        hf_db = 10.0 * math.log10(max(hf_power, 1e-24))
        hi_mid_db = 10.0 * math.log10(max(hi_mid_power, 1e-24))

        bb_flatness = _spectral_flatness(power[bb_mask]) if np.any(bb_mask) else 0.0
        speech_flatness = _spectral_flatness(power[speech_mask]) if np.any(speech_mask) else 0.0

        rows.append(
            {
                "idx": float(w_idx),
                "start_s": start / sr,
                "end_s": end / sr,
                "rms_db": rms_db,
                "speech_db": speech_db,
                "hf_db": hf_db,
                "hi_mid_db": hi_mid_db,
                "hf_ratio": hf_power / max(total_power, 1e-24),
                "speech_ratio": speech_power / max(total_power, 1e-24),
                "hf_peak_share": hf_peak_share,
                "bb_flatness": bb_flatness,
                "speech_flatness": speech_flatness,
            }
        )
    return rows


def _detect_hiss(rows: Sequence[dict[str, float]], sr: int) -> list[DefectSpan]:
    if not rows or sr < 12_000:
        return []
    speech_dbs = np.array([row["speech_db"] for row in rows], dtype=np.float64)
    active_speech = speech_dbs[speech_dbs >= -45.0]
    quiet_speech_cutoff = float(np.median(active_speech)) - 6.0 if active_speech.size > 0 else -30.0

    hits: list[dict[str, float]] = []
    for row in rows:
        is_quiet_speech = (
            row["speech_db"] <= quiet_speech_cutoff
            or row["speech_db"] < -35.0
            or row["hf_db"] >= row["speech_db"] - 2.0
        )
        if (
            is_quiet_speech
            and row["hf_db"] >= -52.0
            and row["hf_ratio"] >= 0.20
            and row["hf_peak_share"] <= 0.15
        ):
            hits.append(row)

    if not hits:
        return []

    min_run = 2 if len(rows) >= 2 else 1
    runs: list[list[dict[str, float]]] = [[hits[0]]]
    for item in hits[1:]:
        if int(item["idx"]) == int(runs[-1][-1]["idx"]) + 1:
            runs[-1].append(item)
        else:
            runs.append([item])

    spans: list[DefectSpan] = []
    for run in runs:
        if len(run) < min_run:
            continue
        med_hf_db = float(np.median([item["hf_db"] for item in run]))
        conf = min(0.95, 0.62 + max(0.0, med_hf_db + 52.0) / 35.0)
        spans.append(
            DefectSpan(
                kind="hiss",
                start_s=run[0]["start_s"],
                end_s=run[-1]["end_s"],
                severity="warning" if med_hf_db >= -42.0 else "info",
                status="measured",
                method="dsp_hf_floor_hiss",
                confidence=conf,
                summary=f"Elevated 5-12 kHz hiss floor measured during quiet passage ({med_hf_db:.1f} dBFS).",
            )
        )
    return spans


def _detect_level_drop(rows: Sequence[dict[str, float]]) -> list[DefectSpan]:
    if len(rows) < 4:
        return []
    # Active voiced/speech windows: above -52 dBFS, speech-band dominated, not pure broadband noise.
    active = [
        row
        for row in rows
        if row["rms_db"] >= -52.0 and row["speech_ratio"] >= 0.30 and row["speech_flatness"] <= 0.55
    ]
    if len(active) < 4:
        return []

    median_active_db = float(np.median([row["rms_db"] for row in active]))
    if median_active_db < -38.0:
        return []

    hits = [row for row in active if row["rms_db"] <= median_active_db - 10.0]
    if not hits:
        return []

    runs: list[list[dict[str, float]]] = [[hits[0]]]
    for item in hits[1:]:
        if int(item["idx"]) == int(runs[-1][-1]["idx"]) + 1:
            runs[-1].append(item)
        else:
            runs.append([item])

    spans: list[DefectSpan] = []
    for run in runs:
        if len(run) < 2:
            continue
        drop_db = median_active_db - float(np.median([item["rms_db"] for item in run]))
        conf = min(0.94, 0.65 + (drop_db - 10.0) / 25.0)
        spans.append(
            DefectSpan(
                kind="level_drop",
                start_s=run[0]["start_s"],
                end_s=run[-1]["end_s"],
                severity="warning",
                status="measured",
                method="dsp_active_rms_level_drop",
                confidence=conf,
                summary=f"Sustained active level drop measured (-{drop_db:.1f} dB relative to median active level).",
            )
        )
    return spans


def _detect_noise_burst(rows: Sequence[dict[str, float]]) -> list[DefectSpan]:
    if len(rows) < 4:
        return []
    hi_mid_dbs = np.array([row["hi_mid_db"] for row in rows], dtype=np.float64)
    rms_dbs = np.array([row["rms_db"] for row in rows], dtype=np.float64)
    baseline_hi_mid = max(-65.0, float(np.median(hi_mid_dbs)))
    baseline_rms = max(-65.0, float(np.median(rms_dbs)))

    hits: list[tuple[dict[str, float], float]] = []
    for row in rows:
        hi_mid_jump = row["hi_mid_db"] - baseline_hi_mid
        rms_jump = row["rms_db"] - baseline_rms
        jump_db = max(hi_mid_jump, rms_jump)
        if (
            row["rms_db"] >= -45.0
            and row["bb_flatness"] >= 0.30
            and hi_mid_jump >= 8.0
            and jump_db >= 8.0
        ):
            hits.append((row, jump_db))

    if not hits:
        return []
    # If more than 60% of the recording is elevated broadband noise, it is steady noise/hiss, not a burst.
    if len(hits) > int(0.60 * len(rows)):
        return []

    runs: list[list[tuple[dict[str, float], float]]] = [[hits[0]]]
    for item in hits[1:]:
        if int(item[0]["idx"]) == int(runs[-1][-1][0]["idx"]) + 1:
            runs[-1].append(item)
        else:
            runs.append([item])

    spans: list[DefectSpan] = []
    for run in runs:
        peak_jump = max(item[1] for item in run)
        conf = min(0.93, 0.62 + (peak_jump - 8.0) / 30.0)
        spans.append(
            DefectSpan(
                kind="noise_burst",
                start_s=run[0][0]["start_s"],
                end_s=run[-1][0]["end_s"],
                severity="warning",
                status="measured",
                method="dsp_broadband_noise_burst",
                confidence=conf,
                summary=f"Sudden broadband noise burst measured (+{peak_jump:.1f} dB above floor).",
            )
        )
    return spans


def _run_optional_aadd_spans(
    audio_path: Path,
    *,
    local_root: Path | None = None,
) -> list[DefectSpan]:
    """Optionally run local AADD detector if receipt is verified and runtime is installed.

    Always fails soft and never touches the network.
    """
    assets = _inspect_runtime_assets(local_root=local_root)
    if not assets.status.aadd_available or assets.aadd_checkpoint_path is None:
        return []
    try:
        # Optional local-only AADD runtime hook; never downloads anything.
        import importlib

        aadd_mod = importlib.import_module("aadd")
        infer_fn = getattr(aadd_mod, "detect_degradations", None)
        if not callable(infer_fn):
            return []
        raw_spans = infer_fn(str(audio_path), checkpoint_path=str(assets.aadd_checkpoint_path))
        if not isinstance(raw_spans, Sequence):
            return []
        out: list[DefectSpan] = []
        for item in raw_spans:
            if not isinstance(item, Mapping):
                continue
            kind = str(item.get("kind") or "degradation")
            start_s = float(item.get("start_s", 0.0))
            end_s = float(item.get("end_s", start_s))
            confidence = float(item.get("confidence", 0.5))
            if not (
                math.isfinite(start_s)
                and math.isfinite(end_s)
                and end_s > start_s
                and math.isfinite(confidence)
            ):
                continue
            summary = str(item.get("summary") or f"AADD detected {kind}.")
            out.append(
                DefectSpan(
                    kind=kind,
                    start_s=max(0.0, start_s),
                    end_s=end_s,
                    severity="warning" if confidence >= 0.6 else "info",
                    status="model_detected",
                    method="aadd_v3_1",
                    confidence=confidence,
                    summary=summary,
                )
            )
        return out
    except Exception as exc:
        _logger.debug("Optional AADD detection skipped (%s): %s", type(exc).__name__, exc)
        return []


@contextlib.contextmanager
def diagnostic_source(path: Path) -> Iterator[Path]:
    """Offer a bounded, seekable PCM source to both diagnostic passes."""
    from hawavoclean.audio.decode import iter_decode_audio
    from hawavoclean.audio.probe import probe_audio
    from hawavoclean.errors import HawaVoCleanError

    try:
        info = sf.info(path)
    except RuntimeError:
        info = None
    if info and info.format in {"WAV", "WAVEX", "AIFF", "RF64"}:
        if not 1 <= info.channels <= 2 or info.duration > 7200.1:
            raise ValueError("Choose mono or stereo audio up to two hours.")
        if info.samplerate <= 48000:
            yield path
            return
    with tempfile.TemporaryDirectory(prefix="hawa-diagnosis-") as scratch:
        dest = Path(scratch) / "source.wav"
        try:
            probe = probe_audio(
                path,
                max_sample_rate=384000,
                supported_sample_rates=[8000],
                max_channels=2,
                max_duration_s=7200.1,
                max_file_size_bytes=2_000_000_000,
            )
            sr = min(48000, probe.sample_rate)
            with sf.SoundFile(
                dest, "w", samplerate=sr, channels=probe.channels, subtype="FLOAT"
            ) as out:
                for block in iter_decode_audio(
                    probe,
                    target_sample_rate=sr,
                    max_decoded_samples=round(sr * 7200.1),
                    timeout_s=600,
                ):
                    out.write(block.data.T)
        except HawaVoCleanError as exc:
            raise ValueError("Recording could not be decoded for diagnosis.") from exc
        yield dest


def build_defect_timeline(
    audio_path: Path | str,
    *,
    window_s: float = 0.25,
    max_spans: int = 24,
    include_aadd: bool = False,
    hiss_only: bool = False,
    region: dict[str, float] | None = None,
) -> list[dict[str, Any]]:
    """Run deterministic windowed DSP defect analysis over native audio.

    Detects merged time-localized spans for ``clipping``, ``click``, ``hum``,
    ``hiss``, ``level_drop``, and ``noise_burst``. Never includes raw host
    paths in the returned span summaries.
    """
    if not math.isfinite(window_s) or window_s <= 0.0:
        raise ValueError("window_s must be finite and positive.")
    bounded_window_s = min(2.0, max(0.05, float(window_s)))
    capped_max = max(0, min(128, int(max_spans)))
    if capped_max == 0:
        return []

    path = Path(audio_path)
    raw_spans: list[DefectSpan] = []
    with diagnostic_source(path) as decoded, sf.SoundFile(decoded) as audio:
        sr = audio.samplerate
        win_samples = max(64, round(sr * bounded_window_s))
        offset, stop = 0, len(audio)
        if region is not None:
            offset = max(0, round(region["start_s"] * sr))
            stop = min(stop, round(region["end_s"] * sr))
            if stop <= offset:
                return []
            audio.seek(offset)
        for data in audio.blocks(
            blocksize=win_samples * 128, frames=stop - offset, dtype="float64", always_2d=True
        ):
            np.nan_to_num(data, copy=False, nan=0.0, posinf=1.0, neginf=-1.0)
            spans = [] if hiss_only else _detect_clipping(data, sr, win_samples)
            if not hiss_only:
                spans.extend(_detect_clicks(data, sr, bounded_window_s))
            for channel in data.T:
                rows = _analyze_spectral_windows(channel, sr, win_samples)
                spans.extend(_detect_hiss(rows, sr))
                if not hiss_only:
                    spans.extend(_detect_hum(channel, sr, win_samples))
                    spans.extend(_detect_level_drop(rows))
                    spans.extend(_detect_noise_burst(rows))
            raw_spans.extend(
                replace(item, start_s=item.start_s + offset / sr, end_s=item.end_s + offset / sr)
                for item in spans
            )
            offset += len(data)

    if include_aadd:
        for span in _run_optional_aadd_spans(path):
            if region is None or region["start_s"] <= span.start_s < span.end_s <= region["end_s"]:
                raw_spans.append(span)

    merged = _merge_spans(raw_spans, gap_s=bounded_window_s * 0.5)
    if len(merged) > capped_max:
        # Prioritize warnings and higher-confidence spans, then restore chronological order.
        prioritized = sorted(
            merged,
            key=lambda item: (
                0 if item.severity == "warning" else 1,
                -item.confidence,
                item.start_s,
            ),
        )[:capped_max]
        merged = sorted(prioritized, key=lambda item: (item.start_s, item.end_s, item.kind))

    return [span.to_dict() for span in merged]


# ---------------------------------------------------------------------------
# Bounded local multimodal audio listener (Gemma 4 E4B via llama-mtmd-cli)
# ---------------------------------------------------------------------------


def find_hiss_pause(path: Path, region: dict[str, float] | None = None) -> dict[str, float] | None:
    """Prefer one quiet sustained broadband span with no detected voice or prominent tone."""
    from hawavoclean.auto_voice import analyze_speech_activity

    with diagnostic_source(path) as decoded, sf.SoundFile(decoded) as audio:
        spans = build_defect_timeline(decoded, max_spans=128, hiss_only=True, region=region)
        hiss = sorted(
            (s for s in spans if s["kind"] == "hiss"),
            key=lambda s: s["end_s"] - s["start_s"],
            reverse=True,
        )
        sr = audio.samplerate
        for span in hiss[:6]:
            start = float(span["start_s"]) + 0.15
            end = min(float(span["end_s"]) - 0.15, start + 8)
            if end - start < 0.5:
                continue
            audio.seek(round(start * sr))
            data = audio.read(round((end - start) * sr), dtype="float32", always_2d=True)
            hop = max(1, sr // 20)
            frames = data[: len(data) // hop * hop].reshape(-1, hop, audio.channels)
            spectrum = abs(np.fft.rfft(frames * np.hanning(hop)[None, :, None], axis=1)) ** 2
            total = spectrum.sum(axis=1)
            if np.any(total <= 0) or np.any(spectrum.max(axis=1) > 0.07 * total):
                continue
            if np.any(np.mean(frames**2, axis=1) > 10 ** (-30 / 10)):
                continue
            speech = analyze_speech_activity(data.T, sr)
            if speech["available"] and all(
                c["high_activity_seconds"] == 0 for c in speech["channels"]
            ):
                return {"start_s": round(start, 3), "end_s": round(end, 3)}
    return None


def _select_clip_bounds(
    audio: sf.SoundFile,
    *,
    region: tuple[float, float] | None,
    max_clip_s: float,
    question: str,
) -> tuple[float, float]:
    sr = audio.samplerate
    duration = len(audio) / sr
    width = min(_MAX_CLIP_HARD_S, max(_MIN_CLIP_S, max_clip_s), duration)
    if region is not None:
        lo, hi = region
        if not math.isfinite(lo) or not math.isfinite(hi):
            raise ValueError("Invalid listening region.")
        lo, hi = max(0.0, lo), min(duration, hi)
        if hi <= lo:
            raise ValueError("The listening region is outside the recording.")
        width = min(width, hi - lo)
        start = (lo + hi - width) / 2
    elif duration <= width:
        start = 0.0
    else:
        hop = max(1, sr // 2)
        power = np.asarray(
            [
                np.mean(block**2, dtype=np.float64)
                for block in audio.blocks(blocksize=hop, dtype="float32", always_2d=True)
            ]
        )
        count = max(1, min(len(power), round(width * sr / hop)))
        sums = np.convolve(power, np.ones(count), mode="valid")
        start = int(np.argmax(sums)) * hop / sr
        # End-of-phrase decay and noise floors are audible beside active speech.
        if re.search(r"noise|hiss|echo|reverb|needs fixing|wrong|diagnos", question, re.I):
            db = 10 * np.log10(np.maximum(power, 1e-12))
            quiet = db[1:] > -85
            active = db[:-1] >= np.percentile(db, 60)
            contrast = np.where(quiet & active, db[:-1] - db[1:], 0)
            if contrast.size and contrast.max() > 6:
                start = (int(np.argmax(contrast)) + 1) * hop / sr - width / 2
    start = min(max(0.0, start), max(0.0, duration - width))
    return start, start + width


def _build_listener_json_schema(target_sound: str | None) -> str:
    """Return compact JSON Schema string passed to ``llama-mtmd-cli -j``."""
    target_schema: dict[str, Any] = (
        {"type": "boolean"} if target_sound else {"type": ["boolean", "null"]}
    )
    schema: dict[str, Any] = {
        "type": "object",
        "properties": {
            "speech_present": {"type": "boolean"},
            "sounds_heard": {
                "type": "array",
                "items": {"type": "string"},
                "maxItems": _MAX_SOUNDS_HEARD,
            },
            "target_present": target_schema,
            "confidence": {"type": "number"},
            "summary": {"type": "string"},
        },
        "required": [
            "speech_present",
            "sounds_heard",
            "target_present",
            "confidence",
            "summary",
        ],
        "additionalProperties": False,
    }
    return json.dumps(schema, separators=(",", ":"))


def _build_listener_prompt(question: str, target_sound: str | None) -> str:
    clean_question = _sanitize_text(question, max_len=300)
    clean_target = None if target_sound is None else _sanitize_text(target_sound, max_len=100)
    target_clause = (
        f'Check specifically whether "{clean_target}" is audible in this clip and set "target_present" to true or false.'
        if clean_target
        else 'Set "target_present" to null.'
    )
    return (
        "Listen carefully to the audio clip and answer concisely in STRICT JSON only "
        "(no markdown, no extra prose).\n"
        f"Question: {clean_question}\n"
        f"{target_clause}\n"
        "Return one JSON object with exact keys: "
        '"summary" (string, concise factual description of what is heard), '
        '"sounds_heard" (array of short lowercase sound labels), '
        '"speech_present" (boolean), '
        '"target_present" (boolean or null), '
        '"confidence" (number between 0.0 and 1.0).'
    )


def _extract_json_object(raw_stdout: str) -> dict[str, Any]:
    text = raw_stdout.strip()
    if not text:
        raise ValueError("Audio listener returned empty output.")

    candidates: list[str] = [text]
    fenced = _FENCED_JSON_RE.search(text)
    if fenced:
        candidates.insert(0, fenced.group(1).strip())
    first_brace = text.find("{")
    last_brace = text.rfind("}")
    if 0 <= first_brace < last_brace:
        candidates.append(text[first_brace : last_brace + 1])

    for candidate in candidates:
        try:
            parsed = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            return parsed
    raise ValueError("Audio listener returned malformed JSON output.")


def _parse_listener_payload(
    payload: Mapping[str, Any],
    *,
    target_queried: str | None,
    clip_start_s: float,
    clip_end_s: float,
    runtime_ms: float,
) -> AudioListenerObservation:
    raw_summary = payload.get("summary")
    if not isinstance(raw_summary, str) or not raw_summary.strip():
        raise ValueError("Audio listener JSON omitted a valid summary.")
    summary = _sanitize_text(raw_summary, max_len=_MAX_OBSERVATION_SUMMARY_CHARS)

    raw_sounds = payload.get("sounds_heard")
    if not isinstance(raw_sounds, list):
        raise ValueError("Audio listener JSON omitted a valid sounds_heard list.")
    sounds_list: list[str] = []
    seen_sounds: set[str] = set()
    for item in raw_sounds:
        if not isinstance(item, str):
            raise ValueError("Audio listener JSON contained non-string sound label.")
        clean_label = _sanitize_text(item.lower(), max_len=_MAX_SOUND_LABEL_CHARS)
        if clean_label and clean_label not in seen_sounds:
            seen_sounds.add(clean_label)
            sounds_list.append(clean_label)
            if len(sounds_list) >= _MAX_SOUNDS_HEARD:
                break

    raw_speech = payload.get("speech_present")
    if raw_speech is not None and not isinstance(raw_speech, bool):
        raise ValueError("Audio listener JSON contained invalid speech_present field.")

    raw_target_present = payload.get("target_present")
    if target_queried is not None:
        if not isinstance(raw_target_present, bool):
            raise ValueError(
                "Audio listener JSON omitted boolean target_present for queried target."
            )
        target_present: bool | None = raw_target_present
    else:
        if raw_target_present is not None and not isinstance(raw_target_present, bool):
            raise ValueError("Audio listener JSON contained invalid target_present field.")
        target_present = raw_target_present

    raw_confidence = payload.get("confidence")
    confidence: float | None = None
    if raw_confidence is not None:
        if (
            not isinstance(raw_confidence, (int, float))
            or isinstance(raw_confidence, bool)
            or not math.isfinite(float(raw_confidence))
        ):
            raise ValueError("Audio listener JSON contained invalid confidence value.")
        confidence = _clamp_confidence(float(raw_confidence))

    return AudioListenerObservation(
        available=True,
        model=GEMMA_MODEL_ID,
        clip_start_s=max(0.0, _safe_float(clip_start_s)),
        clip_end_s=max(0.0, _safe_float(clip_end_s)),
        summary=summary,
        sounds_heard=tuple(sounds_list),
        speech_present=raw_speech,
        target_queried=target_queried,
        target_present=target_present,
        confidence=confidence,
        status="model_heard",
        runtime_ms=max(0.0, _safe_float(runtime_ms, ndigits=1)),
        reason=None,
    )


def _offline_subprocess_env() -> dict[str, str]:
    env = {
        key: value
        for key, value in os.environ.items()
        if key
        not in {
            "HTTP_PROXY",
            "HTTPS_PROXY",
            "ALL_PROXY",
            "http_proxy",
            "https_proxy",
            "all_proxy",
            "HF_TOKEN",
            "HUGGING_FACE_HUB_TOKEN",
        }
    }
    env["HF_HUB_OFFLINE"] = "1"
    env["TRANSFORMERS_OFFLINE"] = "1"
    env["LLAMA_OFFLINE"] = "1"
    env["NO_PROXY"] = "*"
    return env


def _run_llama_mtmd(
    command: Sequence[str],
    *,
    timeout_s: float,
) -> tuple[int, str]:
    supervisor = ProcessSupervisor.spawn(
        command,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        shell=False,
        env=_offline_subprocess_env(),
    )
    process = cast(subprocess.Popen[bytes], supervisor.process)
    stdout_buf = bytearray()
    stderr_buf = bytearray()
    stdout_overflow = threading.Event()

    def _drain(stream: Any, buf: bytearray, limit: int, mark_overflow: bool) -> None:
        if stream is None:
            return
        try:
            while True:
                chunk = stream.read(4096)
                if not chunk:
                    return
                remaining = limit - len(buf)
                if remaining > 0:
                    buf.extend(chunk[:remaining])
                if len(chunk) > remaining and mark_overflow:
                    stdout_overflow.set()
                    return
        except OSError:
            return

    readers = [
        threading.Thread(
            target=_drain,
            args=(process.stdout, stdout_buf, _MAX_STDOUT_BYTES, True),
            daemon=True,
        ),
        threading.Thread(
            target=_drain,
            args=(process.stderr, stderr_buf, _MAX_STDERR_BYTES, False),
            daemon=True,
        ),
    ]
    for reader in readers:
        reader.start()

    deadline = time.monotonic() + timeout_s
    timed_out = False
    try:
        while process.poll() is None:
            if time.monotonic() >= deadline:
                timed_out = True
                supervisor.terminate_tree(grace_s=1.0)
                break
            if stdout_overflow.is_set():
                supervisor.terminate_tree(grace_s=0.5)
                raise ValueError("Audio listener stdout exceeded maximum bounded size.")
            time.sleep(0.02)
        for reader in readers:
            reader.join(timeout=1.0)
        if timed_out:
            raise TimeoutError("Audio listener timed out before producing a response.")
        if stdout_overflow.is_set():
            raise ValueError("Audio listener stdout exceeded maximum bounded size.")
        returncode = process.returncode if process.returncode is not None else -1
        return returncode, stdout_buf.decode("utf-8", errors="replace")
    finally:
        supervisor.close()
        for stream in (process.stdout, process.stderr):
            if stream is not None:
                with contextlib.suppress(OSError):
                    stream.close()


def _fail_observation(
    *,
    status: Literal["unavailable", "error"],
    reason: str,
    target_queried: str | None,
    clip_start_s: float = 0.0,
    clip_end_s: float = 0.0,
    started_at: float | None = None,
) -> AudioListenerObservation:
    elapsed_ms = (
        None if started_at is None else max(0.0, round((time.monotonic() - started_at) * 1000.0, 1))
    )
    return AudioListenerObservation(
        available=False,
        model=None,
        clip_start_s=max(0.0, _safe_float(clip_start_s)),
        clip_end_s=max(0.0, _safe_float(clip_end_s)),
        summary="",
        sounds_heard=(),
        speech_present=None,
        target_queried=target_queried,
        target_present=None,
        confidence=None,
        status=status,
        runtime_ms=elapsed_ms,
        reason=_sanitize_text(reason, max_len=_MAX_SUMMARY_CHARS),
    )


def listen_to_audio_clip(
    audio_path: Path | str,
    *,
    question: str,
    target_sound: str | None = None,
    region: tuple[float, float] | None = None,
    max_clip_s: float = 28.0,
    timeout_s: float = 60.0,
    local_root: Path | None = None,
) -> AudioListenerObservation:
    """Listen to a bounded <=28 s 16 kHz mono slice with local Gemma 4 E4B.

    Fails closed (``available=False``) with a sanitized reason whenever weights
    or CLI are unavailable, the receipt is invalid, execution times out, or the
    model output is malformed JSON. Never touches the network or leaks host paths.
    """
    started = time.monotonic()
    clean_target = (
        None if target_sound is None else (_sanitize_text(target_sound, max_len=120) or None)
    )

    if not isinstance(question, str) or not question.strip():
        return _fail_observation(
            status="error",
            reason="Audio listener requires a non-empty question.",
            target_queried=clean_target,
            started_at=started,
        )
    if not math.isfinite(max_clip_s) or max_clip_s <= 0.0:
        return _fail_observation(
            status="error",
            reason="Audio listener max_clip_s must be finite and positive.",
            target_queried=clean_target,
            started_at=started,
        )
    if not math.isfinite(timeout_s) or timeout_s <= 0.0:
        return _fail_observation(
            status="error",
            reason="Audio listener timeout_s must be finite and positive.",
            target_queried=clean_target,
            started_at=started,
        )

    assets = _inspect_runtime_assets(local_root=local_root)
    if (
        not assets.status.gemma_available
        or assets.gemma_model_path is None
        or assets.gemma_mmproj_path is None
        or assets.llama_cli_path is None
    ):
        return _fail_observation(
            status="unavailable",
            reason=assets.status.reason,
            target_queried=clean_target,
            started_at=started,
        )

    clip_start_s = 0.0
    clip_end_s = 0.0
    try:
        with diagnostic_source(Path(audio_path)) as decoded, sf.SoundFile(decoded) as audio:
            sr = audio.samplerate
            clip_start_s, clip_end_s = _select_clip_bounds(
                audio, region=region, max_clip_s=max_clip_s, question=question
            )
            start = round(clip_start_s * sr)
            audio.seek(start)
            excerpt = audio.read(round(clip_end_s * sr) - start, dtype="float32", always_2d=True)
        slice_mono = np.mean(excerpt, axis=1, dtype=np.float32)
        if excerpt.shape[1] == 2 and len(excerpt):
            powers = np.mean(excerpt**2, axis=0)
            if np.mean(slice_mono**2) < 0.1 * max(powers):
                slice_mono = excerpt[:, int(np.argmax(powers))]
        slice_mono = np.nan_to_num(slice_mono, nan=0.0, posinf=1.0, neginf=-1.0)
        if slice_mono.size == 0:
            return _fail_observation(
                status="error",
                reason="Selected audio region is empty.",
                target_queried=clean_target,
                clip_start_s=clip_start_s,
                clip_end_s=clip_end_s,
                started_at=started,
            )
        resampled = resample_audio(slice_mono, sr, _LISTENER_SAMPLE_RATE)
        resampled = np.clip(resampled, -1.0, 1.0).astype(np.float32)
    except ValueError as exc:
        return _fail_observation(
            status="error",
            reason=str(exc),
            target_queried=clean_target,
            clip_start_s=clip_start_s,
            clip_end_s=clip_end_s,
            started_at=started,
        )
    except (OSError, RuntimeError):
        return _fail_observation(
            status="error",
            reason="Input audio could not be read for listening.",
            target_queried=clean_target,
            clip_start_s=clip_start_s,
            clip_end_s=clip_end_s,
            started_at=started,
        )

    prompt = _build_listener_prompt(question, clean_target)
    json_schema = _build_listener_json_schema(clean_target)
    try:
        with tempfile.TemporaryDirectory(prefix="hawavoclean-listener-") as tmp_dir:
            tmp_path = Path(tmp_dir)
            if os.name == "posix":
                with contextlib.suppress(OSError):
                    os.chmod(tmp_path, 0o700)
            clip_wav = tmp_path / "clip.wav"
            sf.write(str(clip_wav), resampled, _LISTENER_SAMPLE_RATE, subtype="PCM_16")
            if os.name == "posix":
                with contextlib.suppress(OSError):
                    os.chmod(clip_wav, 0o600)

            command = [
                str(assets.llama_cli_path),
                "-m",
                str(assets.gemma_model_path),
                "--mmproj",
                str(assets.gemma_mmproj_path),
                "--audio",
                str(clip_wav),
                "--jinja",
                "-j",
                json_schema,
                "-p",
                prompt,
                "--temp",
                "0",
                "-n",
                "256",
                "--no-warmup",
                "-ngl",
                "99",
            ]
            returncode, raw_stdout = _run_llama_mtmd(command, timeout_s=timeout_s)
    except TimeoutError as exc:
        return _fail_observation(
            status="error",
            reason=str(exc),
            target_queried=clean_target,
            clip_start_s=clip_start_s,
            clip_end_s=clip_end_s,
            started_at=started,
        )
    except (OSError, ValueError) as exc:
        return _fail_observation(
            status="error",
            reason=f"Audio listener execution failed: {exc}",
            target_queried=clean_target,
            clip_start_s=clip_start_s,
            clip_end_s=clip_end_s,
            started_at=started,
        )

    if returncode != 0:
        return _fail_observation(
            status="error",
            reason=f"Audio listener exited with status {returncode}.",
            target_queried=clean_target,
            clip_start_s=clip_start_s,
            clip_end_s=clip_end_s,
            started_at=started,
        )

    try:
        payload = _extract_json_object(raw_stdout)
        elapsed_ms = max(0.0, (time.monotonic() - started) * 1000.0)
        return _parse_listener_payload(
            payload,
            target_queried=clean_target,
            clip_start_s=clip_start_s,
            clip_end_s=clip_end_s,
            runtime_ms=elapsed_ms,
        )
    except ValueError as exc:
        return _fail_observation(
            status="error",
            reason=str(exc),
            target_queried=clean_target,
            clip_start_s=clip_start_s,
            clip_end_s=clip_end_s,
            started_at=started,
        )


__all__ = [
    "AADD_BYTES",
    "AADD_FILENAME",
    "AADD_MODEL_ID",
    "AADD_RELPATH",
    "AADD_REPO",
    "AADD_REVISION",
    "AADD_SHA256",
    "AudioListenerObservation",
    "DefectSpan",
    "GEMMA_MMPROJ_BYTES",
    "GEMMA_MMPROJ_FILENAME",
    "GEMMA_MMPROJ_RELPATH",
    "GEMMA_MMPROJ_SHA256",
    "GEMMA_MODEL_BYTES",
    "GEMMA_MODEL_FILENAME",
    "GEMMA_MODEL_ID",
    "GEMMA_MODEL_RELPATH",
    "GEMMA_MODEL_SHA256",
    "GEMMA_REPO",
    "GEMMA_REVISION",
    "ListenerRuntimeStatus",
    "RECEIPT_FILENAME",
    "RECEIPT_VERSION",
    "build_defect_timeline",
    "listen_to_audio_clip",
    "probe_audio_listener_runtime",
]
