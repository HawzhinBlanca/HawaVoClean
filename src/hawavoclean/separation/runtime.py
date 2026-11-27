"""Supervised, offline-only hybrid sound separation runtime.

Routes vocal/music prompts to local MIT Mel-Band RoFormer (Apple Silicon MLX)
when cached locally, and routes open-vocabulary sound-effect prompts (or vocal
fallback when RoFormer is absent) to the isolated AudioGhost SAM-Audio runtime.

Large neural models never import into the HTTP broker. Requests travel over
stdin, not process arguments. Neither probing nor inference touches the network.
"""

from __future__ import annotations

import contextlib
import hashlib
import importlib
import json
import logging
import math
import os
import platform
import queue
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, cast

import numpy as np
import soundfile as sf

from hawavoclean.process_supervisor import ProcessSupervisor

_logger = logging.getLogger(__name__)

AUDIOGHOST_COMMIT = "e1691a32dc595871079894efb296d42bfb985400"
MAX_DURATION_S = 3600.0
MAX_FILE_SIZE_BYTES = 4 * 1024**3
WORKER_MAX_DURATION_S = 120.0
MAX_CHANNELS = 2
MAX_ANCHORS = 8
MIN_ANCHOR_DURATION_S = 0.05
Anchor = tuple[Literal["+", "-"], float, float]
PYTHON_ENV = "HAWAVOCLEAN_AUDIOGHOST_PYTHON"
ROOT_ENV = "HAWAVOCLEAN_AUDIOGHOST_ROOT"
_ENGINE_BLOBS = {
    "backend/workers/__init__.py": "e7e331b43ce901e5f2e7a5e3638930cfa8eefa8a",
    "backend/workers/compat.py": "98b2a5f82d303a45a9a5b0e2eac9ac076565f279",
    "backend/workers/sam_lite.py": "1ef69d2287ca569c16f4f9e117cd42928c65749c",
    "backend/workers/model_files.py": "47413e6ab6caa743750d8755aa373a2d6f22194a",
}
_SENTINEL = "HAWAVOCLEAN_SEPARATION_V1="
_WORKER_OUTPUT_LIMIT = 256 * 1024
_LOCAL_ROOT = Path(__file__).resolve().parents[3] / ".local-ai"
_DEFAULT_WORKER_ERRORS = {
    "missing_assets": "AudioGhost model or text-encoder files are not installed for offline use.",
    "provider_unavailable": "The requested local separation provider is unavailable.",
    "runtime_incompatible": "AudioGhost dependencies do not match the supported runtime.",
    "invalid_audio": "Sound separation requires valid mono/stereo audio up to two minutes per pass.",
    "out_of_memory": "Not enough memory for this separation model; try the Small model.",
}


class SeparationError(RuntimeError):
    """An unavailable, failed or invalid separation; never a successful bypass."""


class SeparationCancelledError(SeparationError):
    """The caller cancelled the supervised operation."""


@dataclass(frozen=True)
class RuntimeStatus:
    available: bool
    reason: str
    providers: tuple[str, ...] = ()
    upstream_commit: str = AUDIOGHOST_COMMIT


def offline_runtime_ready(model_size: str, device: str) -> RuntimeStatus:
    """Check the operator's verified installation without importing model code.

    Full digests are verified during installation and again by inference. The
    heartbeat compares file identity/stat with that receipt, rather than reading
    thirteen gigabytes every few seconds. This only describes installation; the
    measured provider profile is selected separately by the operator.
    """
    try:
        if model_size not in {"small", "base", "large"} or device not in {"cpu", "mps"}:
            raise ValueError("unsupported profile")
        _runtime_paths()
        values = _manifest_values()
        if not values["models_downloaded"]:
            raise ValueError("models not installed")
        ack_path = _LOCAL_ROOT / "sam-license-acceptance.json"
        receipt_path = _LOCAL_ROOT / f"audioghost-models-{model_size}.json"
        if ack_path.is_symlink() or receipt_path.is_symlink():
            raise ValueError("linked receipt")

        def bounded_json(path: Path, limit: int) -> dict[str, Any]:
            with path.open("rb") as stream:
                raw = stream.read(limit + 1)
            if len(raw) > limit:
                raise ValueError("oversized installation receipt")
            parsed = json.loads(raw)
            if not isinstance(parsed, dict):
                raise ValueError("invalid installation receipt")
            return parsed

        ack = bounded_json(ack_path, 8192)
        receipt = bounded_json(receipt_path, 32768)
        if (
            ack.get("accepted") is not True
            or ack.get("version") != "2025-11-19"
            or ack.get("license_sha256")
            != "4dea99bfaa016e21bc860d73f344236bd1e5c4977d1a9a8fd32f822b500ae1be"
            or receipt.get("version") != 1
            or receipt.get("model_size") != model_size
            or receipt.get("precision") != "fp32"
            or receipt.get("upstream_commit") != AUDIOGHOST_COMMIT
            or receipt.get("model_directory") != values.get("model_directory")
            or receipt.get("hf_cache") != values.get("hf_cache")
        ):
            raise ValueError("invalid installation receipt")
        required = {
            (f"audioghostai/sam-audio-{model_size}", "config.json"),
            (f"audioghostai/sam-audio-{model_size}", "model.fp32.safetensors"),
            ("audioghostai/sam-audio-shared", "audio_codec.safetensors"),
            ("t5-base", "config.json"),
            ("t5-base", "spiece.model"),
            ("t5-base", "tokenizer.json"),
            ("t5-base", "model.safetensors"),
        }
        records = receipt.get("assets")
        if not isinstance(records, list) or len(records) > 12:
            raise ValueError("invalid asset receipt")
        seen: set[tuple[str, str]] = set()
        roots = (Path(values["model_directory"]).resolve(), Path(values["hf_cache"]).resolve())
        for record in records:
            path = Path(record["path"])
            resolved = path.resolve()
            stat = path.stat()
            if (
                not path.is_absolute()
                or not resolved.is_absolute()
                or not resolved.is_file()
                or not any(resolved.is_relative_to(root) for root in roots)
                or stat.st_size != record["bytes"]
                or stat.st_mtime_ns != record["verified_mtime_ns"]
                or len(record["sha256"]) != 64
            ):
                raise ValueError("installed asset changed")
            seen.add((record["repo"], record["filename"]))
        if not required.issubset(seen):
            raise ValueError("missing asset receipt")
        refs = roots[1] / "models--t5-base/refs/main"
        if refs.read_text().strip() != "a9723ea7f1b39c1eae772870f3b547bf6ef7e6c1":
            raise ValueError("text encoder revision changed")
    except (OSError, ValueError, TypeError, KeyError, AttributeError, SeparationError) as exc:
        _logger.debug(
            "offline_runtime_ready(%s, %s) failed (%s): %s",
            model_size,
            device,
            type(exc).__name__,
            exc,
        )
        return RuntimeStatus(False, "The verified local sound-separation models are unavailable.")
    return RuntimeStatus(True, "Local sound separation is ready.", (device,))


def resolve_separation_device(device: str = "auto") -> Literal["cpu", "cuda", "mps"]:
    """Resolve ``"auto"`` to the best local accelerator (``mps`` -> ``cuda`` -> ``cpu``)."""
    if device not in {"auto", "cpu", "cuda", "mps"}:
        raise SeparationError("Choose a supported local separation provider.")
    if device != "auto":
        return cast(Literal["cpu", "cuda", "mps"], device)
    try:
        torch = importlib.import_module("torch")
    except ImportError:
        if sys.platform == "darwin" and platform.machine() == "arm64":
            return "mps"
        return "cpu"
    mps_backend = getattr(getattr(torch, "backends", None), "mps", None)
    if mps_backend is not None and bool(mps_backend.is_available()):
        return "mps"
    cuda_mod = getattr(torch, "cuda", None)
    if cuda_mod is not None and bool(cuda_mod.is_available()):
        return "cuda"
    return "cpu"


def _validate_options(
    prompt: str, operation: str, model_size: str, quality: str, seed: int, device: str
) -> None:
    if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > 512:
        raise SeparationError("Describe one sound using 1–512 characters.")
    if any(ord(char) < 32 for char in prompt):
        raise SeparationError("Sound descriptions cannot contain control characters.")
    if operation not in {"extract", "remove"}:
        raise SeparationError("Choose Extract or Remove.")
    if model_size not in {"small", "base", "large"} or quality not in {"fast", "balanced", "high"}:
        raise SeparationError("Unsupported separation model or quality.")
    if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed <= 2**31 - 1:
        raise SeparationError("The separation seed must be an integer from 0 to 2147483647.")
    if device not in {"auto", "cpu", "cuda", "mps"}:
        raise SeparationError("Choose a supported local separation provider.")


def _runtime_paths() -> tuple[Path, Path]:
    has_python, has_root = PYTHON_ENV in os.environ, ROOT_ENV in os.environ
    if has_python != has_root:
        raise SeparationError("Configure both AudioGhost runtime variables together, or omit both.")
    if has_python:
        python = Path(os.environ[PYTHON_ENV])
        root = Path(os.environ[ROOT_ENV])
    else:
        python, root = _manifest_paths()
    if not python.is_absolute() or not python.is_file() or not os.access(python, os.X_OK):
        raise SeparationError("AudioGhost is not installed: configure its separate Python runtime.")
    if not root.is_absolute() or not root.is_dir():
        raise SeparationError(
            "AudioGhost is not installed: configure its reviewed engine checkout."
        )
    for relative, expected in _ENGINE_BLOBS.items():
        try:
            payload = (root / relative).read_bytes()
        except OSError as exc:
            raise SeparationError("The AudioGhost engine installation is incomplete.") from exc
        digest = hashlib.sha1(b"blob " + str(len(payload)).encode() + b"\0" + payload).hexdigest()
        if digest != expected:
            raise SeparationError("AudioGhost engine files do not match the reviewed version.")
    return python, root


def _manifest_paths() -> tuple[Path, Path]:
    """Discover only this source checkout's installer-owned local manifest."""
    value = _manifest_values()
    return Path(value[PYTHON_ENV]), Path(value[ROOT_ENV])


def _manifest_values() -> dict[str, Any]:
    manifest = _LOCAL_ROOT / "audioghost-runtime.json"
    if not manifest.exists():
        raise SeparationError("AudioGhost is not installed: configure its separate Python runtime.")
    try:
        with manifest.open("rb") as file:
            raw = file.read(4097)
        if len(raw) > 4096:
            raise ValueError("manifest too large")
        value = json.loads(raw)
        expected_keys = {PYTHON_ENV, ROOT_ENV, "commit", "models_downloaded"}
        if (
            not isinstance(value, dict)
            or not expected_keys.issubset(value)
            or set(value).difference(
                expected_keys | {"ffmpeg_library_path", "model_directory", "hf_cache"}
            )
            or value["commit"] != AUDIOGHOST_COMMIT
            or not isinstance(value["models_downloaded"], bool)
            or not isinstance(value[PYTHON_ENV], str)
            or not isinstance(value[ROOT_ENV], str)
        ):
            raise ValueError("invalid manifest")
        python, root = Path(value[PYTHON_ENV]), Path(value[ROOT_ENV])
        if (
            python != _LOCAL_ROOT / "audioghost-env/bin/python"
            or root != _LOCAL_ROOT / "audioghost-ai"
        ):
            raise ValueError("unexpected runtime location")
        if "ffmpeg_library_path" in value:
            library = value["ffmpeg_library_path"]
            if (
                not isinstance(library, str)
                or not Path(library).is_absolute()
                or not Path(library).is_dir()
            ):
                raise ValueError("invalid shared-library directory")
        for key, expected in (
            ("model_directory", _LOCAL_ROOT / "audioghost-models"),
            ("hf_cache", _LOCAL_ROOT / "audioghost-hf/hub"),
        ):
            if key in value and (
                not isinstance(value[key], str)
                or Path(value[key]) != expected
                or not expected.is_dir()
            ):
                raise ValueError("unexpected model cache location")
    except (OSError, ValueError, TypeError) as exc:
        raise SeparationError("The local AudioGhost installation manifest is invalid.") from exc
    return value


def _worker_environment() -> dict[str, str]:
    environment = dict(os.environ)
    # Neither a processing request nor a readiness probe downloads anything.
    environment.update(
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        HF_DATASETS_OFFLINE="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        PYTHONNOUSERSITE="1",
        PYTHONDONTWRITEBYTECODE="1",
        TOKENIZERS_PARALLELISM="false",
        HAWAVOCLEAN_SEPARATION_PARENT_PID=str(os.getpid()),
    )
    # Environment-based auth is not needed for cached, offline inference.
    for key in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HUGGINGFACEHUB_API_TOKEN"):
        environment.pop(key, None)
    # The typed request selects the provider; an upstream environment override
    # must not silently run a different device and mislabel its provenance.
    environment.pop("AUDIOGHOST_DEVICE", None)
    library = environment.get("HAWAVOCLEAN_AUDIOGHOST_FFMPEG_LIB")
    if (
        library is None
        and PYTHON_ENV not in environment
        and ROOT_ENV not in environment
        and (_LOCAL_ROOT / "audioghost-runtime.json").exists()
    ):
        library = _manifest_values().get("ffmpeg_library_path")
    if library:
        if not Path(library).is_absolute() or not Path(library).is_dir():
            raise SeparationError("The configured AudioGhost FFmpeg library directory is invalid.")
        key = "DYLD_LIBRARY_PATH" if sys.platform == "darwin" else "LD_LIBRARY_PATH"
        if os.name == "nt":
            key = "PATH"
        environment[key] = library + (os.pathsep + environment[key] if environment.get(key) else "")
    if (
        PYTHON_ENV not in environment
        and ROOT_ENV not in environment
        and (_LOCAL_ROOT / "audioghost-runtime.json").exists()
    ):
        values = _manifest_values()
        if "model_directory" in values:
            environment["AUDIOGHOST_MODEL_DIR"] = str(values["model_directory"])
        if "hf_cache" in values:
            environment["HF_HUB_CACHE"] = str(values["hf_cache"])
            environment["HUGGINGFACE_HUB_CACHE"] = str(values["hf_cache"])
            environment["HF_HOME"] = str(Path(values["hf_cache"]).parent)
            # A parent application's legacy Transformers cache can override the
            # Hub location even in offline mode. The isolated installation owns
            # its cache; inherited aliases must not redirect the text encoder.
            for key in (
                "TRANSFORMERS_CACHE",
                "PYTORCH_TRANSFORMERS_CACHE",
                "PYTORCH_PRETRAINED_BERT_CACHE",
            ):
                environment.pop(key, None)
        environment["AUDIOGHOST_MODEL_ORG"] = "audioghostai"
    return environment


def _run_supervised_worker(
    python: Path,
    request: dict[str, Any],
    *,
    env: dict[str, str],
    timeout_s: float,
    progress: Callable[[float, str], None] | None = None,
    should_cancel: Callable[[], bool] | None = None,
    error_reasons: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Execute ``worker.py`` under ``ProcessSupervisor`` with bounded pipes."""
    if not math.isfinite(timeout_s) or timeout_s <= 0:
        raise SeparationError("The separation deadline must be finite and positive.")
    if should_cancel and should_cancel():
        raise SeparationCancelledError("Sound separation was cancelled.")
    worker = Path(__file__).with_name("worker.py")
    supervisor = ProcessSupervisor.spawn(
        [str(python), "-I", "-B", str(worker)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=env,
    )
    process = cast(subprocess.Popen[bytes], supervisor.process)
    assert process.stdin is not None and process.stdout is not None and process.stderr is not None
    events: queue.Queue[dict[str, Any]] = queue.Queue(maxsize=32)
    overflow = threading.Event()
    result: dict[str, Any] | None = None

    def drain(stream: Any, parse: bool) -> None:
        total = 0
        try:
            while True:
                line = stream.readline(8193)
                if not line:
                    return
                total += len(line)
                if len(line) > 8192 or total > _WORKER_OUTPUT_LIMIT:
                    overflow.set()
                    return
                if parse and line.startswith(_SENTINEL.encode()):
                    event = json.loads(line[len(_SENTINEL) :])
                    if not isinstance(event, dict):
                        overflow.set()
                        return
                    try:
                        events.put(event, timeout=0.5)
                    except queue.Full:
                        # Progress may be coalesced; terminal results must be delivered.
                        if event.get("kind") != "progress":
                            overflow.set()
                            return
        except (OSError, ValueError, json.JSONDecodeError):
            overflow.set()

    readers = [
        threading.Thread(target=drain, args=(process.stdout, True), daemon=True),
        threading.Thread(target=drain, args=(process.stderr, False), daemon=True),
    ]
    for reader in readers:
        reader.start()
    deadline = time.monotonic() + timeout_s
    reasons = _DEFAULT_WORKER_ERRORS if error_reasons is None else error_reasons
    try:
        process.stdin.write(json.dumps(request).encode() + b"\n")
        process.stdin.close()
        while process.poll() is None or not events.empty() or any(t.is_alive() for t in readers):
            if should_cancel and should_cancel():
                raise SeparationCancelledError("Sound separation was cancelled.")
            if time.monotonic() >= deadline:
                raise SeparationError("Sound separation exceeded its deadline.")
            if overflow.is_set():
                raise SeparationError(
                    "The separation worker returned an invalid or excessive response."
                )
            try:
                event = events.get(timeout=0.05)
            except queue.Empty:
                continue
            if event.get("kind") == "progress" and progress:
                value = event.get("fraction")
                message = event.get("message")
                if (
                    isinstance(value, (int, float))
                    and not isinstance(value, bool)
                    and math.isfinite(value)
                ):
                    progress(min(1.0, max(0.0, value)), str(message)[:160])
            elif event.get("kind") == "result":
                if result is not None:
                    raise SeparationError(
                        "The separation worker returned multiple final responses."
                    )
                result = event
        if overflow.is_set():
            raise SeparationError(
                "The separation worker returned an invalid or excessive response."
            )
        if process.returncode != 0 or not result or result.get("ok") is not True:
            code = result.get("code") if result else None
            raise SeparationError(
                reasons.get(str(code), "Sound separation failed; no result was published.")
            )
        metadata = result.get("metadata")
        if not isinstance(metadata, dict):
            raise SeparationError("The separation worker omitted its result metadata.")
        return metadata
    finally:
        supervisor.close()
        if process.poll() is None:
            with contextlib.suppress(subprocess.TimeoutExpired, OSError):
                process.wait(timeout=1.0)
        for stream in (process.stdin, process.stdout, process.stderr):
            with contextlib.suppress(OSError):
                stream.close()
        for reader in readers:
            reader.join(timeout=1)


def _run_worker(
    request: dict[str, Any],
    *,
    timeout_s: float,
    progress: Callable[[float, str], None] | None = None,
    should_cancel: Callable[[], bool] | None = None,
) -> dict[str, Any]:
    python, root = _runtime_paths()
    return _run_supervised_worker(
        python,
        {**request, "root": str(root)},
        env=_worker_environment(),
        timeout_s=timeout_s,
        progress=progress,
        should_cancel=should_cancel,
    )


def probe_audioghost_runtime(model_size: str = "small", device: str = "auto") -> RuntimeStatus:
    """Inspect pinned AudioGhost imports and cached SAM-Audio assets without loading weights."""
    try:
        _validate_options("speech", "extract", model_size, "high", 0, device)
        _runtime_paths()
        if not _cached_model_present(model_size):
            raise SeparationError("AudioGhost model files are not installed for offline use.")
        metadata = _run_worker(
            {"action": "probe", "model_size": model_size, "device": device}, timeout_s=45.0
        )
        if metadata.get("ready") is not True:
            raise SeparationError("AudioGhost model assets are not installed for offline use.")
        resolved = str(metadata.get("device") or resolve_separation_device(device))
        return RuntimeStatus(
            True,
            "Experimental local separation runtime and cached model assets are installed.",
            (resolved,),
        )
    except SeparationError as exc:
        return RuntimeStatus(False, str(exc))
    except OSError:
        return RuntimeStatus(False, "The separate AudioGhost runtime could not be started.")


def _combine_runtime_statuses(
    roformer_status: RuntimeStatus, audioghost_status: RuntimeStatus
) -> RuntimeStatus:
    if roformer_status.available and audioghost_status.available:
        providers = tuple(dict.fromkeys((*roformer_status.providers, *audioghost_status.providers)))
        return RuntimeStatus(
            True,
            "Hybrid separation ready: MLX Mel-Band RoFormer (vocal/music) and "
            "AudioGhost SAM-Audio (open-prompt SFX).",
            providers,
        )
    if roformer_status.available:
        return RuntimeStatus(
            True,
            "Vocal/music separation ready via MLX RoFormer; "
            "install SAM-Audio weights for open-prompt SFX.",
            roformer_status.providers,
        )
    return audioghost_status


def probe_runtime(
    model_size: str = "small",
    device: str = "auto",
    *,
    prompt: str | None = None,
    operation: Literal["extract", "remove"] | None = None,
) -> RuntimeStatus:
    """Inspect hybrid separation readiness truthfully without loading model weights.

    When ``prompt`` and ``operation`` are provided, validates that a runtime
    capable of handling that prompt scope is ready (RoFormer or AudioGhost for
    vocal/music prompts; AudioGhost for open-vocabulary SFX).
    """
    from hawavoclean.separation import roformer

    try:
        _validate_options(
            prompt if prompt is not None else "speech",
            operation if operation is not None else "extract",
            model_size,
            "high",
            0,
            device,
        )
    except SeparationError as exc:
        return RuntimeStatus(False, str(exc))

    roformer_status = (
        roformer.probe_roformer_runtime()
        if device != "cuda"
        else RuntimeStatus(False, "MLX Mel-Band RoFormer does not use CUDA.")
    )

    if prompt is not None and operation is not None:
        target_stem = roformer.classify_vocal_music_prompt(prompt, operation)
        if target_stem is not None and roformer_status.available:
            return roformer_status
        ag_status = probe_audioghost_runtime(model_size, device)
        if ag_status.available:
            return ag_status
        if target_stem is None and roformer_status.available:
            return RuntimeStatus(
                False,
                "Open-prompt SFX separation requires AudioGhost SAM-Audio weights "
                "(MLX RoFormer is installed for vocal/music prompts only).",
            )
        return ag_status

    ag_status = probe_audioghost_runtime(model_size, device)
    return _combine_runtime_statuses(roformer_status, ag_status)


def probe_separation_capabilities(device: str = "auto") -> RuntimeStatus:
    """Probe both MLX RoFormer and AudioGhost across all SAM-Audio model sizes."""
    from hawavoclean.separation import roformer

    try:
        resolve_separation_device(device)
    except SeparationError as exc:
        return RuntimeStatus(False, str(exc))

    roformer_status = (
        roformer.probe_roformer_runtime()
        if device != "cuda"
        else RuntimeStatus(False, "MLX Mel-Band RoFormer does not use CUDA.")
    )
    ag_status = probe_audioghost_runtime(model_size="large", device=device)
    if not ag_status.available:
        for size in ("base", "small"):
            candidate = probe_audioghost_runtime(model_size=size, device=device)
            if candidate.available:
                ag_status = candidate
                break
    return _combine_runtime_statuses(roformer_status, ag_status)


probe_any_separation_runtime = probe_separation_capabilities


def _cached_model_present(model_size: str) -> bool:
    """Fast absence-only check; a positive result is still verified by the child."""
    local_models = os.environ.get("AUDIOGHOST_MODEL_DIR")
    if (
        local_models is None
        and (_LOCAL_ROOT / "audioghost-runtime.json").exists()
        and PYTHON_ENV not in os.environ
        and ROOT_ENV not in os.environ
    ):
        values = _manifest_values()
        local_models = values.get("model_directory")
    if local_models:
        root = Path(local_models)
        if all(
            path.is_file() and not path.is_symlink()
            for path in (
                root / f"sam-audio-{model_size}/config.json",
                root / f"sam-audio-{model_size}/model.fp32.safetensors",
                root / "sam-audio-shared/audio_codec.safetensors",
            )
        ):
            return True
    configured = os.environ.get("HF_HUB_CACHE") or os.environ.get("HUGGINGFACE_HUB_CACHE")
    if configured:
        cache = Path(configured)
    else:
        home = os.environ.get("HF_HOME")
        if home:
            cache = Path(home) / "hub"
        else:
            base = Path(os.environ.get("XDG_CACHE_HOME", str(Path.home() / ".cache")))
            cache = base / "huggingface/hub"
    snapshots = cache / f"models--facebook--sam-audio-{model_size}" / "snapshots"
    return any(
        (config.parent / "checkpoint.pt").is_file() for config in snapshots.glob("*/config.json")
    )


def validate_audio_file(path: Path | str, *, max_duration_s: float | None = None) -> sf.SoundFile:
    """Validate a bounded WAV header before allocating decoded samples."""
    limit = MAX_DURATION_S if max_duration_s is None else max_duration_s
    try:
        audio = sf.SoundFile(str(path))
    except (OSError, RuntimeError) as exc:
        raise SeparationError("Sound separation requires a decoded WAV file.") from exc
    if (
        audio.format not in {"WAV", "WAVEX", "RF64"}
        or not 1 <= audio.channels <= MAX_CHANNELS
        or not 8000 <= audio.samplerate <= 192000
        or audio.frames < 1
        or audio.frames / audio.samplerate > limit
    ):
        audio.close()
        limit_label = (
            f"{int(limit // 60)} minutes"
            if limit >= 60.0 and limit % 60.0 == 0
            else f"{limit:g} seconds"
        )
        raise SeparationError(
            f"Sound separation supports mono/stereo WAV files up to {limit_label}."
        )
    return audio


def _validate_output_stem(
    candidate: Path, expected: tuple[int, int, int], *, max_duration_s: float
) -> None:
    """Independently verify exact timeline, channel count, finiteness, and peak <= 10."""
    if candidate.is_symlink() or not candidate.is_file():
        raise SeparationError("The separated stem is not a regular audio artifact.")
    with validate_audio_file(candidate, max_duration_s=max_duration_s) as audio:
        if (audio.samplerate, audio.channels, audio.frames) != expected:
            raise SeparationError(
                "The separated stem does not preserve the source timeline and channels."
            )
        for block in audio.blocks(blocksize=65536, dtype="float32", always_2d=True):
            if not np.isfinite(block).all() or float(np.max(np.abs(block))) > 10:
                raise SeparationError("The separated stem contains invalid sample values.")


def _validate_anchors(
    anchors: Sequence[Anchor] | None, *, duration_s: float
) -> list[list[Any]] | None:
    """Validate optional SAM-Audio temporal span anchors strictly against source duration."""
    if anchors is None:
        return None
    if isinstance(anchors, (str, bytes)) or not isinstance(anchors, Sequence):
        raise SeparationError("Separation anchors must be a sequence of (token, start_s, end_s).")
    items = list(anchors)
    if not items:
        return None
    if len(items) > MAX_ANCHORS:
        raise SeparationError(f"Provide at most {MAX_ANCHORS} separation time anchors.")
    normalized: list[list[Any]] = []
    for item in items:
        if not isinstance(item, (tuple, list)) or len(item) != 3:
            raise SeparationError("Each separation anchor must be (token, start_s, end_s).")
        token, raw_start, raw_end = item
        if not isinstance(token, str) or token not in {"+", "-"}:
            raise SeparationError("Separation anchor tokens must be '+' or '-'.")
        if (
            isinstance(raw_start, bool)
            or isinstance(raw_end, bool)
            or not isinstance(raw_start, (int, float))
            or not isinstance(raw_end, (int, float))
        ):
            raise SeparationError("Separation anchor timestamps must be finite numbers.")
        start_s, end_s = float(raw_start), float(raw_end)
        if not (math.isfinite(start_s) and math.isfinite(end_s)):
            raise SeparationError("Separation anchor timestamps must be finite numbers.")
        if start_s < 0.0 or end_s <= start_s or end_s > duration_s:
            raise SeparationError(
                "Separation anchors must satisfy 0.0 <= start_s < end_s <= duration_s."
            )
        if (end_s - start_s) < MIN_ANCHOR_DURATION_S - 1e-9:
            raise SeparationError(
                f"Each separation anchor must span at least {MIN_ANCHOR_DURATION_S:g} seconds."
            )
        normalized.append([token, start_s, end_s])
    return normalized


def separate_audio(
    input_path: Path | str,
    output_path: Path | str,
    *,
    prompt: str,
    operation: Literal["extract", "remove"],
    model_size: str = "small",
    quality: str = "high",
    seed: int = 0,
    device: str = "auto",
    progress: Callable[[float, str], None] | None = None,
    should_cancel: Callable[[], bool] | None = None,
    timeout_s: float = 1800.0,
    companion_output_path: Path | str | None = None,
    engine: Literal["auto", "sam"] = "auto",
    anchors: Sequence[tuple[Literal["+", "-"], float, float]] | None = None,
) -> dict[str, Any]:
    """Write one validated selected stem; refuse overwrite and silent fallback.

    Routes clear vocal/music prompts to local MIT Mel-Band RoFormer (MLX) when
    available, and routes open-vocabulary SFX (or vocal fallback when RoFormer
    is not installed, or any request with temporal ``anchors``) to AudioGhost
    SAM-Audio. Input is decoded WAV up to ``WORKER_MAX_DURATION_S`` per pass
    (longer clips stream via ``audio_edit``).
    """
    from hawavoclean.separation import roformer

    _validate_options(prompt, operation, model_size, quality, seed, device)
    if engine not in {"auto", "sam"}:
        raise SeparationError("Choose a supported separation engine.")
    source, target = Path(input_path).resolve(), Path(output_path).absolute()
    companion = (
        Path(companion_output_path).absolute() if companion_output_path is not None else None
    )
    if source == target.resolve() or target.exists() or target.is_symlink():
        raise SeparationError(
            "Choose a new output file; sound separation never replaces an existing file."
        )
    if companion is not None and (
        companion.resolve() in (source, target.resolve())
        or companion.exists()
        or companion.is_symlink()
    ):
        raise SeparationError("Choose distinct new files for the separated sounds.")
    with validate_audio_file(source, max_duration_s=WORKER_MAX_DURATION_S) as audio:
        expected = (audio.samplerate, audio.channels, audio.frames)
        duration_s = audio.frames / audio.samplerate
    validated_anchors = _validate_anchors(anchors, duration_s=duration_s)

    target_stem = roformer.classify_vocal_music_prompt(prompt, operation)
    if (
        engine == "auto"
        and companion is None
        and not validated_anchors
        and target_stem is not None
        and device != "cuda"
        and roformer.probe_roformer_runtime().available
    ):
        return roformer.separate_roformer(
            source,
            target,
            prompt=prompt,
            operation=operation,
            quality=quality,
            seed=seed,
            progress=progress,
            should_cancel=should_cancel,
            timeout_s=timeout_s,
        )

    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix=".hawavoclean-separation-", dir=target.parent
    ) as temporary:
        candidate = Path(temporary) / "selected.wav"
        other_candidate = Path(temporary) / "complement.wav"
        metadata = _run_worker(
            {
                "action": "separate",
                "input": str(source),
                "output": str(candidate),
                "prompt": prompt.strip(),
                "operation": operation,
                "model_size": model_size,
                "quality": quality,
                "seed": seed,
                "device": device,
                **({"complement_output": str(other_candidate)} if companion is not None else {}),
                **({"anchors": validated_anchors} if validated_anchors is not None else {}),
            },
            timeout_s=timeout_s,
            progress=progress,
            should_cancel=should_cancel,
        )
        _validate_output_stem(candidate, expected, max_duration_s=WORKER_MAX_DURATION_S)
        if companion is not None:
            _validate_output_stem(other_candidate, expected, max_duration_s=WORKER_MAX_DURATION_S)
        if should_cancel and should_cancel():
            raise SeparationCancelledError("Sound separation was cancelled.")
        # Exclusive linking prevents a concurrent writer from being overwritten.
        try:
            os.link(candidate, target)
            if companion is not None:
                companion.parent.mkdir(parents=True, exist_ok=True)
                try:
                    os.link(other_candidate, companion)
                except OSError:
                    # Best-effort pair rollback, checking identity first. Callers
                    # needing a publication boundary use a private output folder
                    # and publish its manifest only after both links succeed.
                    if (
                        target.is_file()
                        and not target.is_symlink()
                        and target.stat().st_ino == candidate.stat().st_ino
                    ):
                        target.unlink()
                    raise
        except FileExistsError as exc:
            raise SeparationError("The separation output already exists.") from exc
    resolved_provider = str(metadata.get("device") or resolve_separation_device(device))
    return {
        **metadata,
        "engine": "audioghost-sam-audio-lite",
        "upstream_commit": AUDIOGHOST_COMMIT,
        "operation": operation,
        "prompt": prompt.strip(),
        "model_size": model_size,
        "quality": quality,
        "seed": seed,
        "provider": resolved_provider,
        "sample_rate": expected[0],
        "channels": expected[1],
        "samples": expected[2],
        "qualification": "experimental_unqualified",
        **({"anchors": validated_anchors} if validated_anchors is not None else {}),
    }
