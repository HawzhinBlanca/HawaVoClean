"""Bounded Supabase prototype worker. No public engine endpoint or cloud inference."""

from __future__ import annotations

import argparse
import base64
import hashlib
import importlib
import json
import logging
import math
import os
import re
import signal
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import ExitStack, suppress
from pathlib import Path
from threading import Event, Lock
from typing import Any, cast
from urllib.parse import urlsplit
from uuid import UUID

import httpx
import numpy as np
import soundfile as sf

from hawavoclean.auto_clean import MAX_JOB_BYTES as MAX_JOB_BYTES
from hawavoclean.auto_clean import MAX_SCRATCH_BYTES as MAX_SCRATCH_BYTES

_logger = logging.getLogger(__name__)
_RPC_NAME_RE = re.compile(r"^[a-z][a-z0-9_]{0,63}$")
_UUID_RE = re.compile(
    r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$",
    re.IGNORECASE,
)

MAX_BYTES = 2_000_000_000
MAX_SECONDS = 7200
MAX_SEPARATION_SECONDS = 180
MIN_REGION_SECONDS = 0.05
TUS_THRESHOLD_BYTES = 6 * 1024 * 1024
TUS_CHUNK_BYTES = 6 * 1024 * 1024
WORKER_HEARTBEAT_SECONDS = 2.0
ALLOWED_CONTENT_TYPES = frozenset(
    {
        "audio/wav",
        "audio/x-wav",
        "audio/wave",
        "audio/mp4",
        "audio/x-m4a",
        "video/mp4",
        "audio/mpeg",
        "audio/mp3",
        "audio/flac",
        "audio/x-flac",
        "audio/ogg",
        "audio/opus",
        "audio/aac",
        "audio/x-aac",
        "audio/aiff",
        "audio/x-aiff",
        "audio/webm",
        "video/webm",
        "video/quicktime",
        "video/x-matroska",
        "application/octet-stream",
    }
)
MAX_REQUEST_BYTES = 65536
MAX_PREVIOUS_RESULT_BYTES = 32768
MAX_AUDIO_EVIDENCE_BYTES = 16384
MAX_DEFECT_TIMELINE_SPANS = 24
MAX_ANCHORS = 8
MAX_AUDIO_OBSERVATION_SOUNDS = 16
_SENSITIVE_TEXT_MARKERS = (
    "/Users/",
    "/private/",
    "/tmp/",
    "/var/",
    "/home/",
    "/Volumes/",
    "file://",
    "http://",
    "https://",
    "sk-proj-",
    "sk-ant-",
    "ghp_",
    "gho_",
    "ghu_",
    "ghs_",
    "ghr_",
    "github_pat_",
    "hf_",
    "Bearer ",
    "-----BEGIN ",
)
_SENSITIVE_TEXT_RE = re.compile(
    r"(?:"
    r"[A-Za-z]:\\"
    r"|\\\\[A-Za-z0-9._-]+\\"
    r"|(?:^|[\s'\"(])~/"
    r"|(?i:\bbearer\s+)"
    r"|\bsk-[A-Za-z0-9_-]{20,}"
    r"|\bAIza[A-Za-z0-9_-]{16,}"
    r"|\bxox[baprs]-[A-Za-z0-9-]{10,}"
    r"|\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}"
    r")"
)
MAX_GENERATED_BYTES = 2_000_000_000
MAX_WORKER_RSS_KIB = 8 * 1024 * 1024
MAX_AUTO_SECONDS = 3600
MAX_EDIT_SECONDS = 3600
MAX_EDIT_RSS_KIB = 30 * 1024 * 1024
EDIT_POLICY = "local-audio-edit-v1"
_SOURCE_ROOT = Path(__file__).resolve().parents[2]
_LOCAL_AI = _SOURCE_ROOT / ".local-ai"
_VALIDATION_PATH = _LOCAL_AI / "website-edit-validation.json"
_IMPLEMENTATION_FILES = (
    "src/hawavoclean/separation/runtime.py",
    "src/hawavoclean/separation/worker.py",
    "src/hawavoclean/website_edit.py",
    "src/hawavoclean/audio_listener.py",
    "src/hawavoclean/auto_clean.py",
    "src/hawavoclean/finishing/limiter.py",
    "src/hawavoclean/finishing/truepeak.py",
    "src/hawavoclean/pipeline.py",
    "src/hawavoclean/auto_strategy.py",
    "src/hawavoclean/auto_voice.py",
    "src/hawavoclean/finishing/web_dialogue.py",
    "src/hawavoclean/finishing/solo_repair.py",
    "src/hawavoclean/finishing/selective_repair.py",
    "src/hawavoclean/finishing/selective_scan.py",
    "src/hawavoclean/finishing/solo_speaker_check.py",
    "src/hawavoclean/auto_defects.py",
    ".local-ai/audioghost-ai/backend/workers/__init__.py",
    ".local-ai/audioghost-ai/backend/workers/compat.py",
    ".local-ai/audioghost-ai/backend/workers/sam_lite.py",
    ".local-ai/audioghost-ai/backend/workers/model_files.py",
)
EDIT_PHASES = frozenset(
    {"understanding", "loading", "separating", "cleaning", "checking", "publishing"}
)
AUTO_PHASES = frozenset(
    {"analyzing", "comparing", "processing", "balancing", "checking", "publishing"}
)


def command(source: Path, output: Path, instruction: str) -> tuple[list[str], str]:
    # Dependency-free local planner avoids loading an LLM alongside a render.
    os.environ["HAWAVOCLEAN_CHAT_PROVIDER"] = "rules"
    os.environ["OLLAMA_NO_CLOUD"] = "1"
    from hawavoclean.assistant import AudioPlanRequest, plan_audio

    # The general planner treats "keep voice" as extraction. In this bounded
    # cleanup grammar, an explicit "keep the voice natural" qualifier means
    # gentle cleanup, never a new separation operation. Match the whole request
    # so additional targets, regions and operations retain their normal checks.
    cleanup = re.fullmatch(
        r"\s*(?:please\s+)?(?P<verb>clean|reduce|remove)\s+(?:the\s+)?"
        r"(?:background\s+)?(?:noise|hiss)(?:\s+(?P<gentle>gently|lightly))?"
        r"(?P<natural>\s+(?:and\s+keep|while\s+keeping)\s+(?:the\s+)?voice\s+natural)?"
        r"[.!]?\s*",
        instruction,
        re.IGNORECASE,
    )
    if cleanup and (cleanup["verb"].lower() == "reduce" or cleanup["natural"]):
        instruction = (
            "Clean noise gently" if cleanup["gentle"] or cleanup["natural"] else "Clean noise"
        )
    plan = plan_audio(AudioPlanRequest(message=instruction, allow_cloud_text=False))
    if plan.operation != "clean" or plan.needs_clarification:
        raise ValueError(plan.explanation)
    if plan.cleanup_profile not in ("production", "studio") or any(
        getattr(plan, key) is not None
        for key in (
            "time_range",
            "hpf_enabled",
            "hpf_cutoff_hz",
            "pro_repair",
            "ambience_floor_db",
            "delivery_preset",
            "stereo_mode",
        )
    ):
        raise ValueError("This prototype supports basic noise cleanup and strength only.")
    return [
        sys.executable,
        "-m",
        "hawavoclean.cli",
        "process",
        str(source),
        "--output",
        str(output),
        "--mode",
        "natural",
        "--profile",
        plan.cleanup_profile,
        "--strength",
        str(plan.strength),
    ], plan.explanation


def validate_source(path: Path) -> None:
    if path.stat().st_size > MAX_BYTES:
        raise ValueError("Recording exceeds the 2 GB upload limit.")
    info = sf.info(path)
    if info.format != "WAV" or info.channels not in (1, 2) or not 8000 <= info.samplerate <= 48000:
        raise ValueError("Use a mono or stereo WAV recording at 8–48 kHz.")
    if not 0 < info.frames / info.samplerate <= MAX_SECONDS:
        raise ValueError("Use a recording up to two hours long.")


def _is_finite_number(value: object) -> bool:
    return type(value) in (int, float) and math.isfinite(cast(int | float, value))


def _sanitize_text(value: str, *, max_len: int) -> str:
    if any(marker in value for marker in _SENSITIVE_TEXT_MARKERS) or _SENSITIVE_TEXT_RE.search(
        value
    ):
        return "Private diagnostic omitted"
    return value[:max_len]


def _sanitize_defect_timeline(value: object) -> list[dict[str, Any]]:
    if not isinstance(value, list):
        return []
    spans: list[dict[str, Any]] = []
    for item in value:
        if len(spans) >= MAX_DEFECT_TIMELINE_SPANS:
            break
        if not isinstance(item, dict):
            continue
        raw_start, raw_end = item.get("start_s"), item.get("end_s")
        if not _is_finite_number(raw_start) or not _is_finite_number(raw_end):
            continue
        start_s = float(cast(int | float, raw_start))
        end_s = float(cast(int | float, raw_end))
        if not 0.0 <= start_s <= end_s <= float(MAX_SECONDS):
            continue
        span: dict[str, Any] = {
            "start_s": round(start_s, 4),
            "end_s": round(end_s, 4),
        }
        if "confidence" in item and item["confidence"] is not None:
            raw_conf = item["confidence"]
            if not _is_finite_number(raw_conf):
                continue
            conf = max(0.0, min(1.0, float(cast(int | float, raw_conf))))
            span["confidence"] = round(conf, 4)
        for text_key, limit in (
            ("kind", 64),
            ("severity", 32),
            ("status", 32),
            ("method", 64),
            ("label", 120),
            ("summary", 300),
        ):
            raw_text = item.get(text_key)
            if isinstance(raw_text, str):
                span[text_key] = _sanitize_text(raw_text, max_len=limit)
        spans.append(span)
    return spans


def _sanitize_audio_observation(value: object) -> dict[str, Any] | None:
    if not isinstance(value, dict):
        return None
    obs: dict[str, Any] = {}
    if isinstance(value.get("available"), bool):
        obs["available"] = value["available"]
    if "model" in value:
        raw_model = value["model"]
        if raw_model is None:
            obs["model"] = None
        elif isinstance(raw_model, str):
            obs["model"] = _sanitize_text(raw_model, max_len=120)
    raw_start, raw_end = value.get("clip_start_s"), value.get("clip_end_s")
    if _is_finite_number(raw_start) and _is_finite_number(raw_end):
        c_start = float(cast(int | float, raw_start))
        c_end = float(cast(int | float, raw_end))
        if 0.0 <= c_start <= c_end <= float(MAX_SECONDS):
            obs["clip_start_s"] = round(c_start, 4)
            obs["clip_end_s"] = round(c_end, 4)
    raw_summary = value.get("summary")
    if isinstance(raw_summary, str):
        obs["summary"] = _sanitize_text(raw_summary, max_len=500)
    raw_sounds = value.get("sounds_heard")
    if isinstance(raw_sounds, (list, tuple)):
        sounds: list[str] = []
        for item in raw_sounds:
            if len(sounds) >= MAX_AUDIO_OBSERVATION_SOUNDS:
                break
            if isinstance(item, str) and item.strip():
                sounds.append(_sanitize_text(item.strip(), max_len=80))
        obs["sounds_heard"] = sounds
    for bool_key in ("speech_present", "target_present"):
        if bool_key in value:
            raw_bool = value[bool_key]
            if raw_bool is None or isinstance(raw_bool, bool):
                obs[bool_key] = raw_bool
    if "target_queried" in value:
        raw_target = value["target_queried"]
        if raw_target is None:
            obs["target_queried"] = None
        elif isinstance(raw_target, str):
            obs["target_queried"] = _sanitize_text(raw_target, max_len=120)
    if "confidence" in value:
        raw_conf = value["confidence"]
        if raw_conf is None:
            obs["confidence"] = None
        elif _is_finite_number(raw_conf):
            obs["confidence"] = round(max(0.0, min(1.0, float(cast(int | float, raw_conf)))), 4)
    raw_status = value.get("status")
    if isinstance(raw_status, str):
        obs["status"] = _sanitize_text(raw_status, max_len=32)
    if "runtime_ms" in value:
        raw_ms = value["runtime_ms"]
        if raw_ms is None:
            obs["runtime_ms"] = None
        elif _is_finite_number(raw_ms) and float(cast(int | float, raw_ms)) >= 0.0:
            obs["runtime_ms"] = round(float(cast(int | float, raw_ms)), 2)
    if "reason" in value:
        raw_reason = value["reason"]
        if raw_reason is None:
            obs["reason"] = None
        elif isinstance(raw_reason, str):
            obs["reason"] = _sanitize_text(raw_reason, max_len=300)
    return obs or None


def _sanitize_anchors(value: object) -> list[list[object]]:
    if not isinstance(value, (list, tuple)):
        return []
    anchors: list[list[object]] = []
    for item in value:
        if len(anchors) >= MAX_ANCHORS:
            break
        if not isinstance(item, (list, tuple)) or len(item) != 3:
            continue
        token, raw_start, raw_end = item
        if not isinstance(token, str) or token not in ("+", "-"):
            continue
        if not _is_finite_number(raw_start) or not _is_finite_number(raw_end):
            continue
        start_s = float(cast(int | float, raw_start))
        end_s = float(cast(int | float, raw_end))
        if (
            not 0.0 <= start_s < end_s <= float(MAX_SECONDS)
            or round(end_s - start_s, 9) < MIN_REGION_SECONDS
        ):
            continue
        anchors.append([token, round(start_s, 4), round(end_s, 4)])
    return anchors


def sanitize_summary(summary: dict[str, Any]) -> dict[str, Any]:
    allowed = {
        "version",
        "outcome",
        "policyRevision",
        "policy_revision",
        "selectedCandidate",
        "declinedCandidates",
        "findings",
        "treatments",
        "reconstruction",
        "checks",
        "limitations",
        "listen_match",
        "metrics",
        "provenance",
        "selector_maturity",
        "reconstruction_applied",
        "policy",
        "selected_candidate",
        "declined_candidates",
        "measurements",
        "analysis",
        "runtime",
        "evidence_summary",
        "compared_windows",
        "parent_job_id",
        "revision",
        "defect_timeline",
        "audio_observation",
        "anchors",
    }

    def clean(value: object, depth: int = 0) -> object:
        if depth > 8:
            return "Details omitted"
        if isinstance(value, dict):
            cleaned_dict: dict[str, object] = {}
            for key, item in list(value.items())[:40]:
                key_str = str(key)[:80]
                if any(
                    word in key_str.lower()
                    for word in ("token", "password", "secret", "file_path", "traceback")
                ):
                    continue
                if key_str == "defect_timeline":
                    cleaned_dict[key_str] = _sanitize_defect_timeline(item)
                elif key_str == "audio_observation":
                    sanitized_obs = _sanitize_audio_observation(item)
                    if sanitized_obs is not None:
                        cleaned_dict[key_str] = sanitized_obs
                elif key_str == "anchors":
                    cleaned_dict[key_str] = _sanitize_anchors(item)
                else:
                    cleaned_dict[key_str] = clean(item, depth + 1)
            return cleaned_dict
        if isinstance(value, list):
            return [clean(item, depth + 1) for item in value[:30]]
        if isinstance(value, str):
            return _sanitize_text(value, max_len=1000)
        if isinstance(value, float) and not np.isfinite(value):
            return None
        return value if value is None or isinstance(value, (bool, int, float)) else str(value)[:120]

    result: dict[str, Any] = {}
    for key, value in summary.items():
        if key not in allowed:
            continue
        if key == "defect_timeline":
            result[key] = _sanitize_defect_timeline(value)
        elif key == "audio_observation":
            sanitized_obs = _sanitize_audio_observation(value)
            if sanitized_obs is not None:
                result[key] = sanitized_obs
        elif key == "anchors":
            result[key] = _sanitize_anchors(value)
        else:
            result[key] = clean(value)
    return result


def file_digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_bounded_json(path: Path, limit: int) -> dict[str, Any]:
    if path.is_symlink() or not path.is_file() or path.stat().st_size > limit:
        raise ValueError("Invalid bounded result metadata.")
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise ValueError("Invalid result metadata.")
    return value


def scratch_bytes(directory: Path) -> int:
    total = 0
    for path in directory.rglob("*"):
        if path.is_symlink():
            raise ValueError("Invalid processing artifact.")
        if path.is_file():
            total += path.stat().st_size
    return total


def _check_processing_resources(directory: Path, pid: int, rss_limit_kib: int, phase: str) -> None:
    scratch = scratch_bytes(directory)
    if scratch > MAX_SCRATCH_BYTES:
        _logger.warning("audio_scratch_limit phase=%s bytes=%d", phase, scratch)
        raise ValueError(
            "The private processor reached its temporary storage limit. Your original is preserved."
        )
    rss = process_tree_rss_kib(pid)
    if rss > rss_limit_kib:
        _logger.warning("audio_memory_limit phase=%s rss_kib=%d", phase, rss)
        raise ValueError(
            "The private processor reached its memory limit. Your original is preserved."
        )


def _paced_job_check(check: Callable[[], None], deadline: float) -> Callable[[], None]:
    """Check the deadline locally on every block and renew a shared lease at most every two seconds."""
    next_check = 0.0
    lock = Lock()

    def paced_check() -> None:
        nonlocal next_check
        with lock:
            now = time.monotonic()
            if now >= deadline:
                raise ValueError("Processing time limit reached. Your original is preserved.")
            if now >= next_check:
                check()
                next_check = time.monotonic() + WORKER_HEARTBEAT_SECONDS

    return paced_check


def _report_job_stage(kind: str, stage: str, started: float) -> float:
    now = time.monotonic()
    print(f"audio_job_stage kind={kind} stage={stage} seconds={now - started:.2f}", file=sys.stderr)
    return now


def process_tree_rss_kib(pid: int) -> int:
    result = subprocess.run(
        ["ps", "-axo", "pid=,ppid=,rss="], capture_output=True, text=True, timeout=3, check=True
    )
    rows = [
        tuple(map(int, line.split()))
        for line in result.stdout.splitlines()
        if len(line.split()) == 3
    ]
    selected = {pid}
    for _ in range(16):
        added = {child for child, parent, _ in rows if parent in selected}
        if added <= selected:
            break
        selected |= added
    return sum(rss for child, _, rss in rows if child in selected)


def _validate_rpc_name(name: str) -> str:
    if not isinstance(name, str) or not _RPC_NAME_RE.fullmatch(name):
        raise ValueError(f"Invalid RPC name: {name!r}")
    return name


def terminate_group(process: subprocess.Popen[bytes]) -> None:
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        with suppress(subprocess.TimeoutExpired):
            process.wait(timeout=5)
        return
    except OSError as exc:
        _logger.warning("SIGTERM to process group %s failed: %s", process.pid, exc)
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        _logger.warning(
            "Process group %s did not exit after SIGTERM; escalating to SIGKILL", process.pid
        )
    # Waiting for the leader alone does not reap a renderer descendant that
    # ignored TERM. The private session belongs exclusively to this job.
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    except OSError as exc:
        _logger.warning("SIGKILL to process group %s failed: %s", process.pid, exc)
    process.wait(timeout=5)


def verify_generated_audio(path: Path) -> dict[str, int]:
    if (
        path.is_symlink()
        or not path.is_file()
        or not 0 < path.stat().st_size <= MAX_GENERATED_BYTES
    ):
        raise ValueError("Result exceeds its allowed size.")
    info = sf.info(path)
    if (
        info.format != "WAV"
        or info.channels not in (1, 2)
        or not 8000 <= info.samplerate <= 48000
        or not 0 < info.frames <= MAX_SECONDS * info.samplerate
    ):
        raise ValueError("Invalid generated audio format.")
    with sf.SoundFile(path) as stream:
        for block in stream.blocks(blocksize=65536, dtype="float32", always_2d=True):
            if not np.isfinite(block).all():
                raise ValueError("Result contains invalid samples.")
    return {"sample_rate": info.samplerate, "frames": info.frames, "channels": info.channels}


def edit_implementation_sha256() -> str:
    """Bind sorted repository-relative names and their exact source SHA256s."""
    entries: dict[str, str] = {}
    for relative in sorted(_IMPLEMENTATION_FILES):
        path = _SOURCE_ROOT / relative
        if path.is_symlink() or not path.is_file() or path.stat().st_size > 1024 * 1024:
            raise ValueError("The local separation implementation is unavailable.")
        entries[relative] = file_digest(path)
    return hashlib.sha256(
        json.dumps(entries, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def edit_validation_fingerprint(profile: dict[str, Any]) -> dict[str, str]:
    """Small-file identity checks only; model tensors are not read here."""
    if profile.get("model_size") not in ("small", "base", "large") or profile.get("device") not in (
        "cpu",
        "mps",
    ):
        raise ValueError("Invalid private separation profile.")
    paths = {
        "profile_sha256": _LOCAL_AI / "website-edit-profile.json",
        "model_receipt_sha256": _LOCAL_AI / f"audioghost-models-{profile['model_size']}.json",
        "runtime_manifest_sha256": _LOCAL_AI / "audioghost-runtime.json",
    }
    for key, path in paths.items():
        value = load_bounded_json(path, 32768)
        if key == "profile_sha256" and value != profile:
            raise ValueError("The private separation profile changed.")
    return {
        **{key: file_digest(path) for key, path in paths.items()},
        "implementation_sha256": edit_implementation_sha256(),
    }


def read_validation_receipt(profile: dict[str, Any]) -> dict[str, Any]:
    """A local functional self-test is required in addition to installed files."""
    path = _VALIDATION_PATH
    if path.is_symlink() or not path.is_file() or path.stat().st_mode & 0o777 != 0o600:
        raise ValueError("The private separation self-test is unavailable.")
    value = load_bounded_json(path, 8192)
    bindings = edit_validation_fingerprint(profile)
    required = {
        "version",
        "passed",
        "cloud_ai",
        "provider",
        "sample_rate",
        "frames",
        "channels",
        *bindings,
    }
    optional = {"elapsed_seconds"}
    if (
        set(value).difference(required | optional)
        or not required.issubset(value)
        or type(value.get("version")) is not int
        or value.get("version") != 1
        or value.get("passed") is not True
        or value.get("cloud_ai") is not False
        or value.get("provider") != profile["device"]
        or any(value.get(key) != digest for key, digest in bindings.items())
        or any(type(value.get(key)) is not int for key in ("sample_rate", "frames", "channels"))
        or not 8000 <= value["sample_rate"] <= 48000
        or value["channels"] not in (1, 2)
        or not 0 < value["frames"] <= MAX_SECONDS * value["sample_rate"]
        or (
            "elapsed_seconds" in value
            and (
                type(value["elapsed_seconds"]) not in (float, int)
                or not math.isfinite(value["elapsed_seconds"])
                or not 0 < value["elapsed_seconds"] <= MAX_EDIT_SECONDS
            )
        )
    ):
        raise ValueError("The private separation self-test is missing or out of date.")
    return value


def _validation_probe_key(profile: dict[str, Any]) -> str:
    receipt = read_validation_receipt(profile)
    bindings = {
        key: receipt[key]
        for key in (
            "profile_sha256",
            "model_receipt_sha256",
            "runtime_manifest_sha256",
            "implementation_sha256",
        )
    }
    return hashlib.sha256(
        json.dumps(bindings, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def edit_runtime_capabilities() -> dict[str, Any]:
    """Check local installation and loopback tags without loading either model."""
    from hawavoclean.assistant import (
        _chat_runtime_config,
        _is_embedding_model,
        _model_is_installed,
        _pick_installed_chat_model,
        _probe_ollama_tags,
    )
    from hawavoclean.separation.runtime import offline_runtime_ready
    from hawavoclean.website_edit import _profile

    snapshot: dict[str, Any] = {
        "version": 1,
        "cloud_ai": False,
        "chat": {"available": False, "reason": "The local instruction assistant is unavailable."},
        "separation": {"available": False, "reason": "The local sound model is unavailable."},
    }
    try:
        configured, base = _chat_runtime_config()
        reachable, installed = _probe_ollama_tags(base, timeout_s=0.8)
        model = configured or _pick_installed_chat_model(installed)
        if (
            reachable
            and model
            and not _is_embedding_model(model)
            and _model_is_installed(model, installed)
        ):
            snapshot["chat"] = {
                "available": True,
                "reason": "Installed local instruction AI is ready.",
            }
    except (OSError, ValueError, RuntimeError):
        pass
    try:
        profile = _profile()
        status = offline_runtime_ready(profile["model_size"], profile["device"])
        if status.available:
            read_validation_receipt(profile)
        snapshot["separation"] = {
            "available": status.available,
            "reason": "Installed local sound separation is ready."
            if status.available
            else "The verified local sound model is not ready. Please contact the operator.",
        }
    except (OSError, ValueError):
        pass
    listener_cap: dict[str, Any] = {
        "available": False,
        "reason": "Optional local audio listener is unavailable.",
    }
    try:
        listener_mod = importlib.import_module("hawavoclean.audio_listener")
        probe_fn = getattr(listener_mod, "probe_audio_listener_runtime", None)
        if callable(probe_fn):
            listener_status = probe_fn()
            listener_cap = {
                "available": bool(getattr(listener_status, "available", False)),
                "reason": str(getattr(listener_status, "reason", ""))[:500]
                or "Optional local audio listener status unknown.",
                "gemma_available": bool(getattr(listener_status, "gemma_available", False)),
                "aadd_available": bool(getattr(listener_status, "aadd_available", False)),
            }
    except (ImportError, OSError, ValueError, RuntimeError):
        pass
    snapshot["audio_listener"] = listener_cap
    snapshot["span_separation"] = True
    return snapshot


def edit_request(options: object) -> dict[str, Any]:
    """Take text and bounded conversation only; client execution settings never pass."""
    if (
        not isinstance(options, dict)
        or type(options.get("version")) is not int
        or options.get("version") not in (1, 2)
        or options.get("mode") != "edit"
        or set(options).difference(
            {
                "version",
                "mode",
                "instruction",
                "history",
                "original_name",
                "content_type",
                "parent_job_id",
                "region",
            }
        )
        or len(json.dumps(options, allow_nan=False).encode()) > 8192
    ):
        raise ValueError("This local audio request is invalid.")
    instruction = options.get("instruction")
    if not isinstance(instruction, str) or not 1 <= len(instruction.strip()) <= 2000:
        raise ValueError("Describe one sound change using 1–2000 characters.")
    original, content_type = options.get("original_name"), options.get("content_type")
    if (
        not isinstance(original, str)
        or not 1 <= len(original) <= 255
        or "/" in original
        or "\\" in original
        or any(ord(char) < 32 or ord(char) == 127 for char in original)
        or content_type not in ALLOWED_CONTENT_TYPES
    ):
        raise ValueError("The original recording metadata is invalid.")
    request: dict[str, Any] = {"instruction": instruction.strip()}
    if "history" in options:
        history = options["history"]
        if not isinstance(history, list) or len(history) > 4:
            raise ValueError("Use at most four recent instruction messages.")
        for item in history:
            if (
                not isinstance(item, dict)
                or set(item) != {"role", "content"}
                or item.get("role") not in ("user", "assistant")
                or not isinstance(item.get("content"), str)
                or not 1 <= len(item["content"]) <= 1000
            ):
                raise ValueError("Recent instruction messages are invalid.")
        request["history"] = history
    if "parent_job_id" in options:
        parent_job_id = options["parent_job_id"]
        if not isinstance(parent_job_id, str) or _UUID_RE.fullmatch(parent_job_id) is None:
            raise ValueError("Parent job reference must be a valid UUID.")
        request["parent_job_id"] = str(UUID(parent_job_id))
    if "region" in options:
        region = options["region"]
        if not isinstance(region, dict) or set(region) != {"start_s", "end_s"}:
            raise ValueError("Edit region must specify start_s and end_s.")
        start_s, end_s = region["start_s"], region["end_s"]
        if (
            type(start_s) not in (int, float)
            or type(end_s) not in (int, float)
            or not math.isfinite(start_s)
            or not math.isfinite(end_s)
            or not 0.0 <= float(start_s) < float(end_s) <= float(MAX_SECONDS)
            or round(float(end_s) - float(start_s), 9) < MIN_REGION_SECONDS
        ):
            raise ValueError(
                f"Edit region must satisfy 0 <= start_s < end_s <= {MAX_SECONDS} with at least 0.05s duration."
            )
        request["region"] = {"start_s": float(start_s), "end_s": float(end_s)}
    return request


def _bounded_parent_context(
    parent_context: object, expected_parent_id: str
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Validate and sanitize worker-fetched parent summary for request.json forwarding."""
    if (
        not isinstance(parent_context, dict)
        or parent_context.get("parent_job_id") != expected_parent_id
        or not isinstance(parent_context.get("summary"), dict)
    ):
        raise ValueError("The referenced previous result is no longer available.")
    safe = sanitize_summary({"analysis": parent_context["summary"]})["analysis"]
    if not isinstance(safe, dict):
        raise ValueError("The referenced previous result is invalid.")
    previous_result = cast(dict[str, Any], safe)
    audio_evidence: dict[str, Any] | None = None
    raw_evidence = previous_result.get("evidence_summary")
    if isinstance(raw_evidence, dict):
        if len(json.dumps(raw_evidence, allow_nan=False).encode()) > MAX_AUDIO_EVIDENCE_BYTES:
            raise ValueError("The referenced audio evidence exceeds its context limit.")
        audio_evidence = raw_evidence
    if (
        len(json.dumps(previous_result, allow_nan=False).encode()) > MAX_PREVIOUS_RESULT_BYTES
        and "evidence_summary" in previous_result
    ):
        previous_result = {k: v for k, v in previous_result.items() if k != "evidence_summary"}
    if len(json.dumps(previous_result, allow_nan=False).encode()) > MAX_PREVIOUS_RESULT_BYTES:
        raise ValueError("The referenced previous result exceeds its context limit.")
    return previous_result, audio_evidence


def edit_clarification(summary: dict[str, Any], output: Path) -> dict[str, Any]:
    required = {
        "version",
        "policy_revision",
        "outcome",
        "needs_clarification",
        "question",
        "cloud_ai",
        "reconstruction_applied",
    }
    question = summary.get("question")
    if (
        set(summary) != required
        or type(summary.get("version")) is not int
        or summary.get("version") != 1
        or summary.get("policy_revision") != EDIT_POLICY
        or summary.get("outcome") != "needs_clarification"
        or summary.get("needs_clarification") is not True
        or summary.get("cloud_ai") is not False
        or summary.get("reconstruction_applied") is not False
        or not isinstance(question, str)
        or not 1 <= len(question) <= 700
        or not question.strip()
        or any(
            word in question for word in ("/Users/", "/private/", "/tmp/", "file://", "sk-proj-")
        )
        or any(
            path.name not in {"phase.json", "summary.json"}
            or path.is_symlink()
            or not path.is_file()
            for path in output.iterdir()
        )
    ):
        raise ValueError("The local assistant could not safely clarify that request.")
    return summary


def verify_edit_reference(source: Path, reference: Path, check: Callable[[], None]) -> None:
    """Independently compare canonical samples and the native source timeline."""
    from hawavoclean.audio.decode import iter_decode_audio
    from hawavoclean.audio.probe import probe_audio

    probe = probe_audio(
        source,
        max_sample_rate=384_000,
        supported_sample_rates=[8000, 384_000],
        max_file_size_bytes=MAX_BYTES,
        max_channels=2,
    )
    canonical_sr = 48000 if probe.sample_rate > 48000 else probe.sample_rate
    decode_kwargs: dict[str, Any] = {
        "timeout_s": 600,
        "no_progress_timeout_s": 30,
        "max_decoded_samples": canonical_sr * MAX_SECONDS,
    }
    if canonical_sr != probe.sample_rate:
        decode_kwargs["target_sample_rate"] = canonical_sr
    with sf.SoundFile(reference) as canonical:
        if (canonical.samplerate, canonical.channels) != (canonical_sr, probe.channels):
            raise ValueError("The canonical reference changed the source format.")
        subtype = canonical.subtype
        count = 0
        for chunk in iter_decode_audio(probe, **decode_kwargs):
            check()
            actual = canonical.read(chunk.samples, dtype="float32", always_2d=True).T
            if subtype == "FLOAT":
                if not np.array_equal(actual, chunk.data):
                    raise ValueError("The canonical reference changed the source audio.")
            else:
                atol = 1e-4 if subtype == "PCM_24" else 3e-4
                expected = np.clip(chunk.data, -1.0, 1.0)
                if actual.shape != expected.shape or not np.allclose(actual, expected, atol=atol):
                    raise ValueError("The canonical reference changed the source audio.")
            count += chunk.samples
        if count == 0 or canonical.tell() != canonical.frames:
            raise ValueError("The canonical reference changed the source timeline.")


def validate_edit_summary(
    summary: dict[str, Any], manifest: dict[str, Any], profile: dict[str, Any]
) -> dict[str, Any]:
    operation, outcome = summary.get("operation"), summary.get("outcome")
    target = summary.get("target")
    if (
        type(summary.get("version")) is not int
        or summary.get("version") != 1
        or summary.get("policy_revision") != EDIT_POLICY
        or summary.get("cloud_ai") is not False
        or summary.get("reconstruction_applied") is not False
        or operation not in ("clean", "extract", "remove", "explain")
        or operation != manifest.get("operation")
        or outcome != manifest.get("outcome")
        or (outcome == "explain") != (operation == "explain")
        or (outcome == "preserved_original" and operation != "clean")
        or (operation in ("clean", "explain") and ("target" not in summary or target is not None))
        or (
            operation not in ("clean", "explain")
            and (not isinstance(target, str) or not 1 <= len(target) <= 160 or not target.strip())
        )
    ):
        raise ValueError("The local result does not match this audio request.")
    if operation != "clean" and outcome == "processed":
        provenance = summary.get("provenance")
        if not isinstance(provenance, dict) or any(
            not isinstance(provenance.get(key), str)
            or re.fullmatch(r"[a-f0-9]{64}", provenance[key]) is None
            for key in ("model_sha256", "config_sha256", "text_encoder_sha256")
        ):
            raise ValueError("Verified local model identity is missing from this result.")
        if provenance.get("provider") not in ("cpu", "mps") or any(
            provenance.get(key) != profile[profile_key]
            for key, profile_key in (
                ("provider", "device"),
                ("model_size", "model_size"),
                ("quality", "quality"),
                ("seed", "seed"),
            )
        ):
            raise ValueError("The result used different settings from the private sound profile.")
        if provenance.get("operation") != operation:
            raise ValueError("The sound model returned a different operation.")
        expected = "target" if operation == "extract" else "residual"
        other = "residual" if operation == "extract" else "target"
        if (
            provenance.get("selected_stem") != expected
            or provenance.get("complement_stem") != other
        ):
            raise ValueError("The sound model returned different stem roles.")
        if "complement" in manifest and summary.get("complement_role") != other:
            raise ValueError("The other-sounds track has an inconsistent role.")
    # Reuse the established recursive diagnostic scrubber without dropping the
    # v3 operation/target/planner fields that the older summary allowlist lacks.
    safe = sanitize_summary({"analysis": summary})["analysis"]
    if not isinstance(safe, dict):
        raise ValueError("Invalid local audio summary.")
    safe_summary = cast(dict[str, Any], safe)
    if any(
        safe_summary.get(key) != summary.get(key)
        for key in (
            "version",
            "policy_revision",
            "outcome",
            "operation",
            "target",
            "cloud_ai",
            "reconstruction_applied",
        )
    ):
        raise ValueError("The result contains unsafe public metadata.")
    if len(json.dumps(safe_summary, allow_nan=False).encode()) > 65536:
        raise ValueError("Result summary exceeds its limit.")
    return safe_summary


def collect_edit_artifacts(
    directory: Path,
    source: Path,
    source_digest: str,
    prefix: str,
    profile: dict[str, Any],
    check: Callable[[], None],
) -> tuple[dict[str, Any], dict[str, Any], dict[str, dict[str, Any]]]:
    child = load_bounded_json(directory / "manifest.json", 8192)
    summary = load_bounded_json(directory / "summary.json", 65536)
    outcome, operation = child.get("outcome"), child.get("operation")
    if (
        type(child.get("version")) is not int
        or child.get("version") != 1
        or outcome not in ("processed", "preserved_original", "explain")
        or operation not in ("clean", "extract", "remove", "explain")
        or (outcome == "explain") != (operation == "explain")
        or (outcome == "preserved_original" and operation != "clean")
        or child.get("summary") != "summary.json"
        or child.get("reconstruction_applied") is not False
        or set(child).difference(
            {
                "version",
                "outcome",
                "operation",
                "reference",
                "result",
                "complement",
                "summary",
                "sample_rate",
                "frames",
                "channels",
                "reconstruction_applied",
            }
        )
    ):
        raise ValueError("Invalid local sound result manifest.")
    if outcome == "explain":
        if any(key in child for key in ("reference", "result", "complement")):
            raise ValueError("Read-only explanation cannot publish audio artifacts.")
        allowed_explain = {"phase.json", "manifest.json", "summary.json"}
        if any(
            path.name not in allowed_explain or path.is_symlink() or not path.is_file()
            for path in directory.iterdir()
        ):
            raise ValueError("The sound engine returned unexpected artifacts.")
        summary = validate_edit_summary(summary, child, profile)
        check()
        explain_audio: dict[str, int] | None = None
        if any(key in child for key in ("sample_rate", "frames", "channels")):
            if any(
                type(child.get(key)) is not int for key in ("sample_rate", "frames", "channels")
            ):
                raise ValueError("Invalid local sound result manifest.")
            sr, frames, channels = child["sample_rate"], child["frames"], child["channels"]
            if (
                not 8000 <= sr <= 48000
                or channels not in (1, 2)
                or not 0 < frames <= MAX_SECONDS * sr
            ):
                raise ValueError("Invalid local sound result manifest.")
            explain_audio = {"sample_rate": sr, "frames": frames, "channels": channels}
        total = source.stat().st_size + len(json.dumps(summary).encode())
        if total > MAX_JOB_BYTES or file_digest(source) != source_digest:
            raise ValueError("The final sound result failed its storage or source checks.")
        explain_manifest: dict[str, Any] = {
            "version": 1,
            "outcome": "explain",
            "operation": "explain",
            "reconstruction_applied": False,
            "source_sha256": source_digest,
        }
        if explain_audio is not None:
            explain_manifest["audio"] = explain_audio
        if (
            len(json.dumps(explain_manifest).encode()) > 8192
            or total + len(json.dumps(explain_manifest).encode()) > MAX_JOB_BYTES
        ):
            raise ValueError("The sound result exceeds its publication limit.")
        return summary, explain_manifest, {}
    if child.get("reference") != "reference.wav":
        raise ValueError("Invalid local sound result manifest.")
    result_name = "reference.wav" if outcome == "preserved_original" else "result.wav"
    if child.get("result") != result_name:
        raise ValueError("The result outcome does not match its artifacts.")
    if "complement" in child and (
        operation == "clean" or outcome != "processed" or child["complement"] != "complement.wav"
    ):
        raise ValueError("Unexpected other-sounds artifact.")
    names = list(
        dict.fromkeys(
            ["reference.wav", result_name] + (["complement.wav"] if "complement" in child else [])
        )
    )
    allowed = {*names, "phase.json", "manifest.json", "summary.json"}
    if any(
        path.name not in allowed or path.is_symlink() or not path.is_file()
        for path in directory.iterdir()
    ):
        raise ValueError("The sound engine returned unexpected artifacts.")
    summary = validate_edit_summary(summary, child, profile)
    audio: dict[str, int] | None = None
    artifacts: dict[str, dict[str, Any]] = {}
    total = source.stat().st_size + len(json.dumps(summary).encode())
    for name in names:
        check()
        path = directory / name
        info = verify_generated_audio(path)
        if audio is not None and info != audio:
            raise ValueError("The sound stems changed the native timeline.")
        audio = info
        total += path.stat().st_size
        artifacts[name] = {
            "path": f"{prefix}/{name}",
            "bytes": path.stat().st_size,
            "sha256": file_digest(path),
        }
        if outcome == "processed" and name != "reference.wav":
            from hawavoclean.auto_clean import _measure_file_streaming

            if (
                operation == "clean"
                and name == "result.wav"
                and summary.get("selectedCandidate") == "selective_reuse"
                and summary.get("requested_cleanup", {}).get("profile") == "selective_reuse"
            ):
                from hawavoclean.finishing.selective_repair import verify_selective_samples

                verify_selective_samples(
                    directory / "reference.wav", path, summary["voice_repair"]["regions"], check
                )
                continue
            measured = _measure_file_streaming(path, check=check, measure_loudness=False)
            peak = measured["true_peak_dbtp"]
            if peak is None or peak > -1.0 + 0.000001:
                raise ValueError("A sound stem exceeds its verified peak bound.")
    if (
        total > MAX_JOB_BYTES
        or any(type(child.get(key)) is not int for key in ("sample_rate", "frames", "channels"))
        or audio != {key: child.get(key) for key in ("sample_rate", "frames", "channels")}
        or file_digest(source) != source_digest
    ):
        raise ValueError("The final sound result failed its storage or source checks.")
    verify_edit_reference(source, directory / "reference.wav", check)
    manifest: dict[str, Any] = {
        "version": 1,
        "outcome": outcome,
        "operation": operation,
        "reference": artifacts["reference.wav"],
        "result": artifacts[result_name],
        "audio": audio,
        "reconstruction_applied": False,
        "source_sha256": source_digest,
    }
    if "complement.wav" in artifacts:
        manifest["complement"] = artifacts["complement.wav"]
    if (
        len(json.dumps(manifest).encode()) > 8192
        or total + len(json.dumps(manifest).encode()) > MAX_JOB_BYTES
    ):
        raise ValueError("The sound result exceeds its publication limit.")
    return summary, manifest, artifacts


def create_validation_receipt(
    source: Path,
    output_directory: Path,
    *,
    elapsed_seconds: float,
    destination: Path | None = None,
) -> dict[str, Any]:
    """Operator-only: record a controlled real wrapper pilot, never an HTTP result.

    This functional self-test does not qualify perceptual quality. The worker
    never calls this builder automatically or accepts a receipt from a client.
    """
    from hawavoclean.separation.runtime import offline_runtime_ready
    from hawavoclean.website_edit import _profile

    if (
        type(elapsed_seconds) not in (int, float)
        or not math.isfinite(elapsed_seconds)
        or not 0 < elapsed_seconds <= MAX_EDIT_SECONDS
    ):
        raise ValueError("Invalid measured self-test duration.")
    if source.is_symlink() or not source.is_file() or not 0 < source.stat().st_size <= MAX_BYTES:
        raise ValueError("Invalid self-test source recording.")
    profile = _profile()
    if not offline_runtime_ready(profile["model_size"], profile["device"]).available:
        raise ValueError("The verified local model installation is unavailable.")
    bindings = edit_validation_fingerprint(profile)
    summary, manifest, _artifacts = collect_edit_artifacts(
        output_directory, source, file_digest(source), "self-test", profile, lambda: None
    )
    if (
        manifest["outcome"] != "processed"
        or manifest["operation"] not in ("extract", "remove")
        or "complement" not in manifest
    ):
        raise ValueError("A successful two-stem sound-separation pilot is required.")
    installed = load_bounded_json(
        _LOCAL_AI / f"audioghost-models-{profile['model_size']}.json", 32768
    )
    records = installed.get("assets")
    if not isinstance(records, list):
        raise ValueError("The model installation receipt is invalid.")
    for key, repo, name in (
        (
            "model_sha256",
            f"audioghostai/sam-audio-{profile['model_size']}",
            "model.fp32.safetensors",
        ),
        ("config_sha256", f"audioghostai/sam-audio-{profile['model_size']}", "config.json"),
        ("text_encoder_sha256", "t5-base", "model.safetensors"),
    ):
        matches = [
            item
            for item in records
            if isinstance(item, dict) and item.get("repo") == repo and item.get("filename") == name
        ]
        if len(matches) != 1 or matches[0].get("sha256") != summary["provenance"].get(key):
            raise ValueError("The pilot did not use the installed model identities.")
    if edit_validation_fingerprint(profile) != bindings:
        raise ValueError("The private implementation changed during validation.")
    receipt: dict[str, Any] = {
        "version": 1,
        "passed": True,
        "cloud_ai": False,
        **bindings,
        "provider": summary["provenance"]["provider"],
        **manifest["audio"],
        "elapsed_seconds": elapsed_seconds,
    }
    target = _VALIDATION_PATH if destination is None else destination
    if target.is_symlink():
        raise ValueError("The self-test receipt cannot be a link.")
    target.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", prefix=".website-edit-validation-", dir=target.parent, delete=False
        ) as stream:
            temporary = Path(stream.name)
            json.dump(receipt, stream, sort_keys=True, allow_nan=False)
            stream.flush()
            os.fsync(stream.fileno())
            temporary.chmod(0o600)
        temporary.replace(target)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return receipt


class Worker:
    def __init__(self, url: str, key: str, worker_token: str) -> None:
        if not url.startswith("https://") or not url.endswith(".supabase.co"):
            raise ValueError("Use the exact HTTPS Supabase project origin.")
        self._capability_snapshot: dict[str, Any] | None = None
        self._capability_published_at = 0.0
        self._edit_capability_snapshot: dict[str, Any] | None = None
        self._edit_capability_published_at = 0.0
        self._edit_probe_fingerprint: str | None = None
        self._edit_probe_passed = False
        self._edit_job_active = False
        self.client = httpx.Client(
            base_url=url,
            timeout=30,
            follow_redirects=False,
            headers={
                "apikey": key,
                "Authorization": f"Bearer {key}",
                "x-hawa-audio-worker": worker_token,
                "x-hawa-audio-version": "3",
            },
        )

    def rpc(self, name: str, payload: dict[str, Any]) -> object:
        safe = _validate_rpc_name(name)
        r = self.client.post("/rest/v1/rpc/audio_prototype_" + safe, json=payload)
        r.raise_for_status()
        return r.json() if r.content else None

    def auto_rpc(self, name: str, payload: dict[str, Any]) -> object:
        safe = _validate_rpc_name(name)
        response = self.client.post("/rest/v1/rpc/audio_auto_" + safe, json=payload, timeout=5)
        response.raise_for_status()
        return response.json() if response.content else None

    def edit_rpc(self, name: str, payload: dict[str, Any]) -> object:
        safe = _validate_rpc_name(name)
        response = self.client.post("/rest/v1/rpc/audio_edit_" + safe, json=payload, timeout=5)
        response.raise_for_status()
        return response.json() if response.content else None

    def active(self, job: dict[str, Any], phase: str = "analyzing") -> bool:
        if job.get("request_version", 1) == 3:
            if phase == "analyzing":
                phase = "understanding"
            if (
                self._edit_capability_snapshot is not None
                and time.monotonic() - self._edit_capability_published_at >= 30
            ):
                self.publish_edit_capabilities()
            return (
                self.edit_rpc(
                    "heartbeat", {"job_id": job["id"], "attempt_id": job["attempt"], "phase": phase}
                )
                is True
            )
        if job.get("request_version", 1) == 2:
            if (
                self._capability_snapshot is not None
                and time.monotonic() - self._capability_published_at >= 30
            ):
                self.auto_rpc("publish_capabilities", {"snapshot": self._capability_snapshot})
                self._capability_published_at = time.monotonic()
            return (
                self.auto_rpc(
                    "heartbeat", {"job_id": job["id"], "attempt_id": job["attempt"], "phase": phase}
                )
                is True
            )
        return self.rpc("heartbeat", {"job_id": job["id"], "attempt_id": job["attempt"]}) is True

    def publish_capabilities(self) -> None:
        from hawavoclean.auto_clean import runtime_capabilities

        runtime = runtime_capabilities()
        snapshot: dict[str, Any] = {"version": 1, "cloud_ai": False}
        for kind in ("auto", "reconstruction"):
            capability = runtime[kind]
            snapshot[kind] = {
                "available": capability.get("available") is True,
                "reason": str(capability.get("reason", ""))[:500],
            }
        self.auto_rpc("publish_capabilities", {"snapshot": snapshot})
        self._capability_snapshot = snapshot
        self._capability_published_at = time.monotonic()

    def publish_edit_capabilities(self) -> None:
        # Refresh real readiness, rather than indefinitely extending a cached
        # healthy snapshot while an installation or local daemon has changed.
        snapshot = edit_runtime_capabilities()
        if snapshot["separation"]["available"]:
            try:
                from hawavoclean.separation.runtime import probe_audioghost_runtime
                from hawavoclean.website_edit import _profile

                profile = _profile()
                fingerprint = _validation_probe_key(profile)
                # A changed installation can be reported unavailable during
                # a render. Import/probe the isolated runtime only when idle.
                if fingerprint != self._edit_probe_fingerprint and not self._edit_job_active:
                    self._edit_probe_fingerprint = fingerprint
                    self._edit_probe_passed = False
                    status = probe_audioghost_runtime(profile["model_size"], profile["device"])
                    self._edit_probe_passed = (
                        status.available and profile["device"] in status.providers
                    )
                if fingerprint != self._edit_probe_fingerprint or not self._edit_probe_passed:
                    raise ValueError("The isolated sound runtime has not passed its startup probe.")
            except (OSError, ValueError, RuntimeError):
                snapshot["separation"] = {
                    "available": False,
                    "reason": "The local sound-separation self-test is unavailable. Please contact the operator.",
                }
        published: dict[str, Any] = {
            "version": snapshot["version"],
            "cloud_ai": snapshot["cloud_ai"],
            "chat": {
                "available": snapshot["chat"]["available"] is True,
                "reason": str(snapshot["chat"].get("reason", ""))[:500],
            },
            "separation": {
                "available": snapshot["separation"]["available"] is True,
                "reason": str(snapshot["separation"].get("reason", ""))[:500],
            },
        }
        if isinstance(snapshot.get("engine_revision"), str):
            published["engine_revision"] = snapshot["engine_revision"][:100]
        self.edit_rpc("publish_capabilities", {"snapshot": published})
        self._edit_capability_snapshot = published
        self._edit_capability_published_at = time.monotonic()

    def cleanup_expired(self) -> None:
        rows = self.auto_rpc("cleanup_candidates", {"limit_count": 32})
        if not isinstance(rows, list):
            return
        groups: dict[str, list[str]] = {}
        for row in rows:
            bucket, name = row.get("bucket_id"), row.get("name")
            if bucket not in ("audio-prototype", "audio-generated") or not isinstance(name, str):
                raise ValueError("Invalid cleanup artifact")
            parts = name.split("/")
            if len(parts) not in (3, 4) or parts[-1] not in (
                "input.wav",
                "output.wav",
                "reference.wav",
                "result.wav",
                "complement.wav",
            ):
                raise ValueError("Invalid cleanup path")
            for part in parts[:-1]:
                UUID(part)
            groups.setdefault(bucket, []).append(name)
        for bucket, names in groups.items():
            response = self.client.request(
                "DELETE", "/storage/v1/object/" + bucket, json={"prefixes": names}
            )
            response.raise_for_status()
        self.auto_rpc("purge_expired", {"limit_count": 32})

    def auto_command(
        self, source: Path, directory: Path, options: dict[str, Any], remaining: float
    ) -> list[str]:
        delivery = options.get("delivery", "natural")
        if delivery not in ("natural", "podcast"):
            raise ValueError("Choose Natural or Podcast delivery.")
        reconstruction = options.get("reconstruction", {})
        allow = reconstruction.get("allow") is True
        if allow and reconstruction.get("consent_version") != "voice-reconstruction-v1":
            raise ValueError("Reconstruction requires consent for this recording.")
        args = [
            sys.executable,
            "-m",
            "hawavoclean.auto_clean",
            "--source",
            str(source),
            "--output-directory",
            str(directory),
            "--delivery",
            delivery,
            "--timeout-seconds",
            str(max(1, int(remaining))),
        ]
        if options.get("mode") == "manual":
            if allow:
                raise ValueError(
                    "Reconstruction is available only through its explicit automatic option."
                )
            instruction = options.get("instruction")
            if not isinstance(instruction, str) or not 1 <= len(instruction.strip()) <= 2000:
                raise ValueError("Describe a supported cleanup request.")
            args += ["--manual-instruction", instruction]
        elif options.get("mode") != "auto":
            raise ValueError("Choose automatic or manual cleanup.")
        if allow:
            args.append("--allow-reconstruction")
        return args

    def edit_command(
        self, source: Path, directory: Path, request: Path, remaining: float
    ) -> list[str]:
        return [
            sys.executable,
            "-m",
            "hawavoclean.website_edit",
            "--source",
            str(source),
            "--output-directory",
            str(directory),
            "--request-file",
            str(request),
            "--timeout-seconds",
            str(max(1, int(remaining))),
        ]

    def _download_storage_object(
        self,
        url_path: str,
        destination: Path,
        deadline: float,
        heartbeat: Callable[[], None],
    ) -> int:
        stream_timeout = httpx.Timeout(connect=15.0, read=60.0, write=60.0, pool=15.0)
        last_beat = time.monotonic()
        with self.client.stream("GET", url_path, timeout=stream_timeout) as response:
            response.raise_for_status()
            size = 0
            with destination.open("xb") as original:
                for block in response.iter_bytes(65536):
                    size += len(block)
                    if size > MAX_BYTES or time.monotonic() >= deadline:
                        raise ValueError("Recording exceeds the upload or processing limit.")
                    original.write(block)
                    now = time.monotonic()
                    if now - last_beat >= 5.0:
                        heartbeat()
                        last_beat = now
        return size

    def _upload_storage_object(
        self,
        bucket: str,
        object_path: str,
        file_path: Path,
        deadline: float,
        heartbeat: Callable[[], None],
        *,
        content_type: str = "audio/wav",
    ) -> None:
        total_size = file_path.stat().st_size
        if total_size <= TUS_THRESHOLD_BYTES:
            heartbeat()
            with file_path.open("rb") as data:
                response = self.client.post(
                    f"/storage/v1/object/{bucket}/{object_path}",
                    content=data,
                    headers={"Content-Type": content_type},
                    timeout=min(30, max(1, deadline - time.monotonic())),
                )
                response.raise_for_status()
            return

        def _b64(val: str) -> str:
            return base64.b64encode(val.encode("utf-8")).decode("ascii")

        metadata = ",".join(
            [
                f"bucketName {_b64(bucket)}",
                f"objectName {_b64(object_path)}",
                f"contentType {_b64(content_type)}",
                f"cacheControl {_b64('3600')}",
            ]
        )
        heartbeat()
        create_timeout = httpx.Timeout(connect=15.0, read=60.0, write=60.0, pool=15.0)
        api_host = self.client.base_url.host
        project = re.fullmatch(r"([a-z0-9-]+)\.supabase\.co", api_host)
        direct_host = f"{project[1]}.storage.supabase.co" if project else api_host
        tus_endpoint = "/storage/v1/upload/resumable"
        upload_host = direct_host
        create_headers = {
            "Tus-Resumable": "1.0.0",
            "Upload-Length": str(total_size),
            "Upload-Metadata": metadata,
            "x-upsert": "false",
        }
        create_resp = self.client.post(
            f"https://{upload_host}{tus_endpoint}", headers=create_headers, timeout=create_timeout
        )
        # Retry only when the endpoint rejected creation without an upload URL.
        if (
            upload_host != api_host
            and create_resp.status_code in (404, 405, 421)
            and not create_resp.headers.get("Location")
        ):
            heartbeat()
            upload_host = api_host
            create_resp = self.client.post(
                tus_endpoint, headers=create_headers, timeout=create_timeout
            )
        create_resp.raise_for_status()
        location = create_resp.headers.get("Location") or create_resp.headers.get("location")
        if not location:
            raise RuntimeError("Resumable upload did not return a Location header.")
        parsed = urlsplit(location)
        if (parsed.scheme or parsed.netloc) and (
            parsed.scheme != "https" or parsed.netloc not in (api_host, upload_host)
        ):
            raise ValueError("Resumable upload returned an untrusted origin.")
        target_path = "/" + parsed.path.lstrip("/")
        if not target_path.startswith(tus_endpoint + "/") or parsed.fragment:
            raise ValueError("Resumable upload returned an untrusted path.")
        tus_target = f"https://{parsed.netloc or upload_host}{target_path}" + (
            f"?{parsed.query}" if parsed.query else ""
        )

        offset = 0
        with file_path.open("rb") as stream:
            while offset < total_size:
                if time.monotonic() >= deadline:
                    raise ValueError("Processing time limit reached. Your original is preserved.")
                heartbeat()
                stream.seek(offset)
                chunk = stream.read(TUS_CHUNK_BYTES)
                if not chunk:
                    raise RuntimeError("Result ended before the resumable upload was complete.")
                uploaded_chunk = False
                for attempt_idx in range(4):
                    try:
                        patch_resp = self.client.patch(
                            tus_target,
                            content=chunk,
                            headers={
                                "Tus-Resumable": "1.0.0",
                                "Upload-Offset": str(offset),
                                "Content-Type": "application/offset+octet-stream",
                            },
                            timeout=httpx.Timeout(
                                connect=15.0,
                                read=120.0,
                                write=120.0,
                                pool=15.0,
                            ),
                        )
                        patch_resp.raise_for_status()
                        next_offset_hdr = patch_resp.headers.get(
                            "Upload-Offset"
                        ) or patch_resp.headers.get("upload-offset")
                        next_offset = (
                            int(next_offset_hdr)
                            if next_offset_hdr is not None
                            else offset + len(chunk)
                        )
                        if next_offset != offset + len(chunk):
                            raise ValueError("Resumable upload returned an invalid offset.")
                        offset = next_offset
                        uploaded_chunk = True
                        break
                    except (httpx.HTTPError, ValueError) as error:
                        if attempt_idx == 3 or time.monotonic() >= deadline:
                            raise
                        time.sleep(min(8.0, float(1 << attempt_idx)))
                        heartbeat()
                        head_resp = self.client.head(
                            tus_target,
                            headers={"Tus-Resumable": "1.0.0"},
                            timeout=create_timeout,
                        )
                        if head_resp.is_success:
                            srv_off = head_resp.headers.get(
                                "Upload-Offset"
                            ) or head_resp.headers.get("upload-offset")
                            if srv_off is not None:
                                recovered_offset = int(srv_off)
                                if not offset <= recovered_offset <= offset + len(chunk):
                                    raise ValueError(
                                        "Resumable upload returned an invalid offset."
                                    ) from error
                                offset = recovered_offset
                                stream.seek(offset)
                                chunk = stream.read(TUS_CHUNK_BYTES)
                                if not chunk:
                                    uploaded_chunk = offset == total_size
                                    break
                if not uploaded_chunk:
                    raise RuntimeError("Resumable upload chunk failed.")

    def _publish_storage_artifacts(
        self,
        directory: Path,
        artifacts: dict[str, dict[str, Any]],
        deadline: float,
        check: Callable[[], None],
    ) -> None:
        heartbeat = _paced_job_check(check, deadline)
        stopped = Event()

        def verify_active() -> None:
            if stopped.is_set():
                raise ValueError("Another result upload could not be completed.")
            heartbeat()

        def upload(name: str, artifact: dict[str, Any]) -> None:
            self._upload_storage_object(
                "audio-generated", artifact["path"], directory / name, deadline, verify_active
            )

        if sum(artifact["bytes"] > TUS_THRESHOLD_BYTES for artifact in artifacts.values()) < 2:
            for name, artifact in artifacts.items():
                upload(name, artifact)
            return

        # Only independent objects run concurrently; chunks of each TUS upload stay ordered.
        with ThreadPoolExecutor(max_workers=2) as pool:
            pending = [pool.submit(upload, name, artifact) for name, artifact in artifacts.items()]
            try:
                for result in as_completed(pending):
                    result.result()
            finally:
                stopped.set()
                for result in pending:
                    result.cancel()

    def run_edit_job(self, job: dict[str, Any]) -> bool:
        owner, job_id, attempt = (str(UUID(job[key])) for key in ("owner_id", "id", "attempt"))
        prefix = f"{owner}/{job_id}"
        succeeded, clarification = False, False
        message = "Audio editing could not be completed. Your original is preserved."
        summary: dict[str, Any] = {}
        manifest: dict[str, Any] = {}
        process: subprocess.Popen[bytes] | None = None
        deadline = time.monotonic() + MAX_EDIT_SECONDS
        self._edit_job_active = True

        def check(phase: str = "checking") -> None:
            if time.monotonic() >= deadline:
                raise ValueError("Processing time limit reached. Your original is preserved.")
            if not self.active(job, phase):
                raise ValueError("Cancelled or access revoked.")

        try:
            from hawavoclean.website_edit import _profile

            if job.get("policy_revision") != EDIT_POLICY:
                raise ValueError("This local audio policy is unavailable.")
            request = edit_request(job.get("options"))
            if request.get("parent_job_id") == job_id:
                raise ValueError("Parent job reference cannot match the current job.")
            profile = _profile()
            read_validation_receipt(profile)
            with (
                tempfile.TemporaryDirectory(prefix="hawa-edit-") as scratch,
                ExitStack() as child_cleanup,
            ):
                directory = Path(scratch)
                source = directory / "input.wav"
                check("understanding")
                if request.get("parent_job_id") is not None:
                    parent_context = self.edit_rpc(
                        "parent_context",
                        {"p_job_id": job_id, "p_attempt_id": attempt},
                    )
                    previous_result, audio_evidence = _bounded_parent_context(
                        parent_context, request["parent_job_id"]
                    )
                    request["previous_result"] = previous_result
                    if audio_evidence is not None:
                        request["audio_evidence"] = audio_evidence
                    if len(json.dumps(request, allow_nan=False).encode()) > MAX_REQUEST_BYTES:
                        raise ValueError("The local audio request exceeds its context limit.")
                stage_started = time.monotonic()
                size = self._download_storage_object(
                    "/storage/v1/object/authenticated/audio-prototype/" + prefix + "/input.wav",
                    source,
                    deadline,
                    lambda: check("understanding"),
                )
                if size == 0:
                    raise ValueError("Choose a non-empty recording.")
                stage_started = _report_job_stage("edit", "input_transfer", stage_started)
                digest = file_digest(source)
                request_file = directory / "request.json"
                with os.fdopen(
                    os.open(request_file, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w"
                ) as private:
                    json.dump(request, private, allow_nan=False)
                output = directory / "result"
                output.mkdir(mode=0o700)
                env = {
                    key: value
                    for key, value in os.environ.items()
                    if key != "HAWA_AUDIO_WORKER_CONFIG"
                    and not key.startswith("GIT_CONFIG_")
                    and not any(
                        word in key.upper()
                        for word in ("KEY", "TOKEN", "SECRET", "PASSWORD", "SUPABASE")
                    )
                }
                env.update(
                    OLLAMA_NO_CLOUD="1",
                    HF_HUB_OFFLINE="1",
                    TRANSFORMERS_OFFLINE="1",
                    HAWAVOCLEAN_CHAT_PROVIDER="auto",
                    HAWAVOCLEAN_OLLAMA_KEEP_ALIVE="0",
                    HAWAVOCLEAN_WORK_DIR=str(directory / "work"),
                    HAWAVOCLEAN_STATE_DIR=str(directory / "state"),
                )
                process = subprocess.Popen(
                    self.edit_command(source, output, request_file, deadline - time.monotonic()),
                    env=env,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    start_new_session=True,
                    shell=False,
                )
                child_cleanup.callback(terminate_group, process)
                phase = "understanding"
                while process.poll() is None:
                    progress = output / "phase.json"
                    if (
                        progress.is_file()
                        and not progress.is_symlink()
                        and progress.stat().st_size <= 4096
                    ):
                        try:
                            proposed = json.loads(progress.read_text()).get("phase")
                            if proposed in EDIT_PHASES:
                                phase = proposed
                        except (OSError, ValueError, AttributeError, TypeError):
                            pass
                    check(phase)
                    _check_processing_resources(directory, process.pid, MAX_EDIT_RSS_KIB, phase)
                    time.sleep(0.5)
                stage_started = _report_job_stage("edit", "engine", stage_started)
                check("checking")
                if scratch_bytes(directory) > MAX_SCRATCH_BYTES:
                    raise ValueError("The sound processing scratch limit was reached.")
                if process.returncode == 2:
                    summary = edit_clarification(
                        load_bounded_json(output / "summary.json", 65536), output
                    )
                    clarification, message = True, summary["question"]
                elif process.returncode == 0:
                    summary, manifest, artifacts = collect_edit_artifacts(
                        output,
                        source,
                        digest,
                        f"{prefix}/{attempt}",
                        profile,
                        _paced_job_check(lambda: check("checking"), deadline),
                    )
                    if summary.get("parent_job_id") != request.get("parent_job_id"):
                        raise ValueError("Parent job reference does not match this request.")
                    stage_started = _report_job_stage("edit", "verification", stage_started)
                    self._publish_storage_artifacts(
                        output, artifacts, deadline, lambda: check("publishing")
                    )
                    check("publishing")
                    _report_job_stage("edit", "publication", stage_started)
                    succeeded = True
                    message = (
                        "Your recording explanation is ready."
                        if manifest["outcome"] == "explain"
                        else "Original preserved: the requested edit could not be completed safely."
                        if manifest["outcome"] == "preserved_original"
                        else "Your audio is ready. Listen and compare before downloading."
                    )
                else:
                    raise ValueError(
                        "The local sound edit could not be completed. Your original is preserved."
                    )
        except ValueError as exc:
            detail = str(exc)[:700]
            message = (
                detail
                if not any(
                    part in detail
                    for part in ("/Users/", "/private/", "/tmp/", "file://", "sk-proj-")
                )
                else "Audio editing could not be completed. Your original is preserved."
            )
        except Exception as exc:
            print(f"audio_edit_failed:{type(exc).__name__}", file=sys.stderr)
            message = "Audio editing was interrupted. Your original is preserved; please contact the operator."
        finally:
            if process is not None and process.poll() is None:
                terminate_group(process)
            self._edit_job_active = False
            self.edit_rpc(
                "finish",
                {
                    "job_id": job_id,
                    "attempt_id": attempt,
                    "succeeded": succeeded,
                    "safe_message": message,
                    "summary": summary if succeeded or clarification else {},
                    "manifest": manifest if succeeded else {},
                },
            )
        return True

    def run_auto_job(self, job: dict[str, Any]) -> bool:
        owner, job_id, attempt = (str(UUID(job[key])) for key in ("owner_id", "id", "attempt"))
        prefix = f"{owner}/{job_id}"
        summary: dict[str, Any]
        manifest: dict[str, Any]
        succeeded, message, summary, manifest = (
            False,
            "Processing failed. The original is preserved.",
            {},
            {},
        )
        process: subprocess.Popen[bytes] | None = None
        deadline = time.monotonic() + MAX_AUTO_SECONDS
        try:
            options = job.get("options")
            if not isinstance(options, dict) or options.get("version") != 1:
                raise ValueError("This audio request version is unavailable.")
            expected_policy = (
                "speech-preserve-v1" if options.get("mode") == "auto" else "manual-clean-v1"
            )
            if job.get("policy_revision") != expected_policy:
                raise ValueError("This audio policy is unavailable.")
            with (
                tempfile.TemporaryDirectory(prefix="hawa-web-") as scratch,
                ExitStack() as child_cleanup,
            ):
                directory = Path(scratch)
                source = directory / "input.wav"
                if not self.active(job):
                    raise ValueError("Cancelled or access revoked.")

                def _auto_check(phase_name: str = "analyzing") -> None:
                    if time.monotonic() >= deadline or not self.active(job, phase_name):
                        raise ValueError("Cancelled, expired, or processing time limit reached.")

                stage_started = time.monotonic()
                size = self._download_storage_object(
                    "/storage/v1/object/authenticated/audio-prototype/" + prefix + "/input.wav",
                    source,
                    deadline,
                    lambda: _auto_check("analyzing"),
                )
                if not size:
                    raise ValueError("Choose a non-empty recording.")
                stage_started = _report_job_stage("auto", "input_transfer", stage_started)
                output_directory = directory / "result"
                output_directory.mkdir()
                env = {
                    key: value
                    for key, value in os.environ.items()
                    if not key.startswith("GIT_CONFIG_")
                    and not any(
                        word in key.upper()
                        for word in ("KEY", "TOKEN", "SECRET", "PASSWORD", "SUPABASE")
                    )
                }
                env.update(
                    OLLAMA_NO_CLOUD="1",
                    HF_HUB_OFFLINE="1",
                    TRANSFORMERS_OFFLINE="1",
                    HAWAVOCLEAN_CHAT_PROVIDER="rules",
                    HAWAVOCLEAN_WORK_DIR=str(directory / "work"),
                    HAWAVOCLEAN_STATE_DIR=str(directory / "state"),
                )
                process = subprocess.Popen(
                    self.auto_command(
                        source, output_directory, options, deadline - time.monotonic()
                    ),
                    env=env,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    start_new_session=True,
                    shell=False,
                )
                # Reap the render before deleting its working files, including
                # cancellation and resource-limit exits from this scope.
                child_cleanup.callback(terminate_group, process)
                phase = "analyzing"
                while process.poll() is None:
                    if time.monotonic() >= deadline:
                        raise ValueError(
                            "Processing time limit reached. Your original is preserved."
                        )
                    progress = output_directory / "phase.json"
                    if (
                        progress.is_file()
                        and not progress.is_symlink()
                        and progress.stat().st_size <= 4096
                    ):
                        try:
                            proposed = json.loads(progress.read_text()).get("phase")
                            if proposed in AUTO_PHASES:
                                phase = proposed
                        except (ValueError, OSError):
                            pass
                    if not self.active(job, phase):
                        raise ValueError("Cancelled or access revoked.")
                    _check_processing_resources(directory, process.pid, MAX_WORKER_RSS_KIB, phase)
                    time.sleep(0.5)
                stage_started = _report_job_stage("auto", "engine", stage_started)
                if scratch_bytes(directory) > MAX_SCRATCH_BYTES:
                    raise ValueError("Processing scratch limit reached.")
                if process.returncode != 0:
                    raise ValueError(
                        "No safe automatic result could be completed. Your original is preserved; try a gentler manual request."
                    )
                child_manifest = load_bounded_json(output_directory / "manifest.json", 8192)
                summary = load_bounded_json(output_directory / "summary.json", 65536)
                if summary.get("policy_revision") != expected_policy:
                    raise ValueError("The result policy does not match this request.")
                outcome = child_manifest.get("outcome")
                if child_manifest.get("version") != 1 or outcome not in (
                    "processed",
                    "preserved_original",
                ):
                    raise ValueError("Invalid processing result.")
                applied = child_manifest.get("reconstruction_applied")
                if not isinstance(applied, bool) or (
                    applied and options.get("reconstruction", {}).get("allow") is not True
                ):
                    raise ValueError("Unexpected reconstruction result.")
                reference_name, result_name = (
                    child_manifest.get("reference"),
                    child_manifest.get("result"),
                )
                if reference_name != "reference.wav" or result_name not in (
                    "reference.wav",
                    "result.wav",
                ):
                    raise ValueError("Invalid result artifact.")
                if outcome == "preserved_original" and result_name != reference_name:
                    raise ValueError("Original preservation could not be verified.")
                if (outcome == "processed" and result_name == reference_name) or (
                    outcome == "preserved_original" and applied
                ):
                    raise ValueError("Result outcome does not match its artifacts.")
                audio_info = None
                artifacts: dict[str, dict[str, Any]] = {}
                total = size
                for name in dict.fromkeys((reference_name, result_name)):
                    path = output_directory / name
                    info = verify_generated_audio(path)
                    if audio_info is None:
                        audio_info = info
                    elif info != audio_info:
                        raise ValueError("Output timeline mismatch.")
                    total += path.stat().st_size
                    artifacts[name] = {
                        "path": f"{prefix}/{attempt}/{name}",
                        "bytes": path.stat().st_size,
                        "sha256": file_digest(path),
                    }
                if total > MAX_JOB_BYTES or audio_info != {
                    key: child_manifest.get(key) for key in ("sample_rate", "frames", "channels")
                }:
                    raise ValueError("Output manifest mismatch.")
                if outcome == "processed":
                    from hawavoclean.auto_clean import _measure_file_streaming

                    measured = _measure_file_streaming(
                        output_directory / result_name,
                        check=_paced_job_check(lambda: _auto_check("checking"), deadline),
                        measure_loudness=False,
                    )
                    peak = measured["true_peak_dbtp"]
                    if peak is None or peak > -1.0 + 0.000001:
                        raise ValueError("The final result exceeds its peak limit.")
                summary = sanitize_summary(summary)
                summary.update(version=1, outcome=outcome, reconstruction_applied=applied)
                if len(json.dumps(summary).encode()) > 65536:
                    raise ValueError("Result summary exceeds its limit.")
                manifest = {
                    "version": 1,
                    "outcome": outcome,
                    "reference": artifacts[reference_name],
                    "result": artifacts[result_name],
                    "audio": audio_info,
                    "reconstruction_applied": applied,
                    "source_sha256": file_digest(source),
                }
                stage_started = _report_job_stage("auto", "verification", stage_started)
                self._publish_storage_artifacts(
                    output_directory, artifacts, deadline, lambda: _auto_check("publishing")
                )
                if not self.active(job, "publishing"):
                    raise ValueError("Cancelled or access revoked.")
                _report_job_stage("auto", "publication", stage_started)
                succeeded = True
                message = (
                    "Original preserved: no safe improvement was established."
                    if outcome == "preserved_original"
                    else "Your recording is ready. Compare the result before downloading."
                )
        except ValueError as exc:
            message = str(exc)[:700]
        except Exception as exc:
            print(f"audio_auto_failed:{type(exc).__name__}", file=sys.stderr)
            message = "Processing interrupted. Your original is preserved; please retry or ask the operator to check this job."
        finally:
            if process is not None and process.poll() is None:
                terminate_group(process)
            self.auto_rpc(
                "finish",
                {
                    "job_id": job_id,
                    "attempt_id": attempt,
                    "succeeded": succeeded,
                    "safe_message": message,
                    "summary": summary if succeeded else {},
                    "manifest": manifest if succeeded else {},
                },
            )
        return True

    def run_one(self) -> bool:
        rows = cast(list[dict[str, Any]] | None, self.rpc("claim", {}))
        if not rows:
            return False
        job = rows[0]
        if job.get("request_version", 1) == 3:
            return self.run_edit_job(job)
        if job.get("request_version", 1) == 2:
            return self.run_auto_job(job)
        # Validate IDs before constructing any object route or filesystem reference.
        prefix = f"{UUID(job['owner_id'])}/{UUID(job['id'])}"
        UUID(job["attempt"])
        succeeded, message = False, "Processing failed. The original is preserved."
        process: subprocess.Popen[bytes] | None = None
        try:
            with tempfile.TemporaryDirectory(prefix="hawa-web-") as scratch:
                source, output = Path(scratch) / "input.wav", Path(scratch) / "output.wav"
                with self.client.stream(
                    "GET",
                    "/storage/v1/object/authenticated/audio-prototype/" + prefix + "/input.wav",
                ) as response:
                    response.raise_for_status()
                    size = 0
                    with source.open("wb") as f:
                        for block in response.iter_bytes(65536):
                            size += len(block)
                            if size > MAX_BYTES:
                                raise ValueError("Recording exceeds the 2 GB upload limit.")
                            f.write(block)
                validate_source(source)
                args, explanation = command(source, output, job["instruction"])
                env = {
                    k: v
                    for k, v in os.environ.items()
                    if not k.startswith("GIT_CONFIG_")
                    and not any(
                        s in k.upper() for s in ("KEY", "TOKEN", "SECRET", "PASSWORD", "SUPABASE")
                    )
                }
                env.update(
                    OLLAMA_NO_CLOUD="1",
                    HF_HUB_OFFLINE="1",
                    TRANSFORMERS_OFFLINE="1",
                    HAWAVOCLEAN_CHAT_PROVIDER="rules",
                    HAWAVOCLEAN_WORK_DIR=str(Path(scratch) / "work"),
                    HAWAVOCLEAN_STATE_DIR=str(Path(scratch) / "state"),
                )
                if not self.active(job):
                    raise ValueError("Cancelled or access revoked.")
                process = subprocess.Popen(
                    args,
                    env=env,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    shell=False,
                )
                deadline = time.monotonic() + 300
                while process.poll() is None:
                    if time.monotonic() > deadline or not self.active(job):
                        raise ValueError(
                            "Cancelled, access revoked, or processing time limit reached."
                        )
                    time.sleep(1)
                if process.returncode != 0 or not output.exists():
                    raise RuntimeError("Engine failed")
                subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "hawavoclean.cli",
                        "verify",
                        str(output),
                        "--report",
                        str(output.with_suffix(".hawavoclean.json")),
                    ],
                    env=env,
                    check=True,
                    timeout=30,
                    stdout=subprocess.DEVNULL,
                    shell=False,
                    stderr=subprocess.DEVNULL,
                )
                original_info, result_info = sf.info(source), sf.info(output)
                if (original_info.frames, original_info.samplerate, original_info.channels) != (
                    result_info.frames,
                    result_info.samplerate,
                    result_info.channels,
                ):
                    raise RuntimeError("Output timeline mismatch")
                if output.stat().st_size > MAX_BYTES:
                    raise ValueError("Result exceeds the prototype download limit.")
                if not self.active(job):
                    raise ValueError("Cancelled or access revoked.")
                # Immutable path; no upsert. Uncertain upload never triggers another render.
                with output.open("rb") as f:
                    r = self.client.post(
                        "/storage/v1/object/audio-prototype/" + prefix + "/output.wav",
                        content=f,
                        headers={"Content-Type": "audio/wav"},
                    )
                    r.raise_for_status()
                succeeded, message = True, explanation
        except ValueError as exc:
            message = str(exc)
        except Exception as exc:
            print(f"audio_job_failed:{type(exc).__name__}", file=sys.stderr)
            # Never copy raw HTTP/provider/filesystem errors into customer-visible state.
            message = "Processing interrupted. The original is preserved; ask the operator to check this job."
        finally:
            if process is not None and process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
            self.rpc(
                "finish",
                {
                    "job_id": job["id"],
                    "attempt_id": job["attempt"],
                    "succeeded": succeeded,
                    "safe_message": message,
                },
            )
        return True


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()
    config_path = Path(os.environ["HAWA_AUDIO_WORKER_CONFIG"])
    if config_path.stat().st_mode & 0o077:
        raise ValueError("Worker configuration must be private (mode 600).")
    config = json.loads(config_path.read_text())
    worker = Worker(config["url"], config["publishable_key"], config["worker_token"])
    next_maintenance = 0.0
    poll_backoff_s = 3.0
    last_net_log = 0.0
    while True:
        if time.monotonic() >= next_maintenance:
            try:
                worker.publish_capabilities()
                worker.cleanup_expired()
                worker.publish_edit_capabilities()
            except Exception as exc:
                now = time.monotonic()
                if now - last_net_log >= 30.0:
                    print(
                        f"audio_maintenance_unavailable:{type(exc).__name__}",
                        file=sys.stderr,
                        flush=True,
                    )
                    last_net_log = now
            next_maintenance = time.monotonic() + 30
        try:
            worker.run_one()
            poll_backoff_s = 3.0
        except (httpx.HTTPError, OSError) as exc:
            if args.once:
                raise
            now = time.monotonic()
            if now - last_net_log >= 30.0:
                print(
                    f"audio_worker_network_unavailable:{type(exc).__name__}",
                    file=sys.stderr,
                    flush=True,
                )
                last_net_log = now
            time.sleep(poll_backoff_s)
            poll_backoff_s = min(60.0, poll_backoff_s * 2.0)
            continue
        if args.once:
            return
        time.sleep(3)


if __name__ == "__main__":
    main()
