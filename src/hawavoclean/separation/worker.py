"""Standalone bridge executed by an isolated separation Python interpreter.

Keep this file compatible with Python 3.11+ and independent of hawavoclean's
installed modules. No model downloads are allowed in this process.
"""

from __future__ import annotations

import contextlib
import hashlib
import importlib
import importlib.metadata
import json
import math
import os
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

SENTINEL = "HAWAVOCLEAN_SEPARATION_V1="
SAM_AUDIO_COMMIT = "bb4c6999d2677c7402360e426afc01ddfad6dce0"
WORKER_MAX_DURATION_S = 120.0
MAX_ANCHORS = 8
MIN_ANCHOR_DURATION_S = 0.05
ROFORMER_SAMPLE_RATE = 44100
_ROFORMER_OVERLAP = {"fast": 2, "balanced": 4, "high": 8}
_PUBLIC_WEIGHT_SHA256 = {
    "small": "7f099bfbd9ddd8dcdc45e15c3d881fc3990a663212600f0370b05b934a34c951",
    "base": "8d1b035f8463d5a7d1755d8137aba3475244788ab5d515861b77fbb5e232f70e",
    "large": "839c3ab9b9bdaa0b5403d8e87072748c7fce17774f1b0e3c8cf58503ccb8d914",
}
_PUBLIC_CONFIG_SHA256 = {
    "small": "50a67c841676043afdd3af6484ef6a1b47e300e36ee24eb3e07c31da8216f47b",
    "base": "b99a0ee6296edaeb8d355d41d365b33faa94b40af00b2c34d643a43617b10fb2",
    "large": "b768c3b04e107a7afb3865d9126c6159d4b604b4d3279f99446f4f50b9f2c26d",
}
_TEXT_ASSET_SHA256 = {
    "config.json": "46dd7cb62d29c81fb551e0ef1ea274c24a46ba441eeb948897706252933df033",
    "spiece.model": "d60acb128cf7b7f2536e8f38a5b18a05535c9e14c7a355904270e15b0945ea86",
    "tokenizer.json": "d2acde0d8d71dd30a711834b07781b9c89feaac33fd332f60507699282740066",
}


def emit(value: dict[str, Any]) -> None:
    print(SENTINEL + json.dumps(value, allow_nan=False), file=sys.__stdout__, flush=True)


def cached_assets(repo_id: str) -> tuple[Path, Path, Path]:
    try_to_load_from_cache = importlib.import_module("huggingface_hub").try_to_load_from_cache

    def cached(repo: str, filename: str) -> Path | None:
        path = try_to_load_from_cache(repo, filename)
        return Path(path) if isinstance(path, str) and Path(path).is_file() else None

    config: Path | None
    checkpoint: Path | None
    if repo_id.startswith("audioghostai/"):
        model_files = importlib.import_module("workers.model_files")
        files = model_files.weight_files(repo_id, "fp32")
        paths = [model_files.cached(repo, filename) for repo, filename in files]
        if not all(path and Path(path).is_file() for path in paths):
            raise FileNotFoundError("missing_assets")
        config, checkpoint = Path(paths[0]), Path(paths[1])
    else:
        config, checkpoint = cached(repo_id, "config.json"), cached(repo_id, "checkpoint.pt")
    if not config or not checkpoint:
        raise FileNotFoundError("missing_assets")
    raw = json.loads(config.read_text())
    text_name = (raw.get("text_encoder") or {}).get("name", "t5-base")
    text_weights = cached(text_name, "model.safetensors") or cached(text_name, "pytorch_model.bin")
    if not text_weights or not cached(text_name, "config.json"):
        raise FileNotFoundError("missing_assets")
    # Tokenizer construction checks the actual cached tokenizer files, not
    # merely a cache directory's existence. It does not load model weights.
    AutoTokenizer = importlib.import_module("transformers").AutoTokenizer
    AutoTokenizer.from_pretrained(text_name, local_files_only=True)
    return config, checkpoint, text_weights


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _normalize_request_anchors(
    raw_anchors: Any, *, duration_s: float
) -> list[tuple[str, float, float]] | None:
    if raw_anchors is None:
        return None
    if not isinstance(raw_anchors, list) or len(raw_anchors) > MAX_ANCHORS:
        raise RuntimeError("invalid_audio")
    if not raw_anchors:
        return None
    normalized: list[tuple[str, float, float]] = []
    for item in raw_anchors:
        if not isinstance(item, (list, tuple)) or len(item) != 3:
            raise RuntimeError("invalid_audio")
        token, raw_start, raw_end = item
        if not isinstance(token, str) or token not in {"+", "-"}:
            raise RuntimeError("invalid_audio")
        if (
            isinstance(raw_start, bool)
            or isinstance(raw_end, bool)
            or not isinstance(raw_start, (int, float))
            or not isinstance(raw_end, (int, float))
        ):
            raise RuntimeError("invalid_audio")
        start_s, end_s = float(raw_start), float(raw_end)
        if (
            not math.isfinite(start_s)
            or not math.isfinite(end_s)
            or start_s < 0.0
            or end_s <= start_s
            or end_s > duration_s
            or (end_s - start_s) < MIN_ANCHOR_DURATION_S - 1e-9
        ):
            raise RuntimeError("invalid_audio")
        normalized.append((token, start_s, end_s))
    return normalized


def _resolve_torch_device(requested: str, torch: Any) -> str:
    if requested == "auto":
        if torch.backends.mps.is_available():
            return "mps"
        if torch.cuda.is_available():
            return "cuda"
        return "cpu"
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("provider_unavailable")
    if requested == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("provider_unavailable")
    if requested not in {"cpu", "cuda", "mps"}:
        raise RuntimeError("provider_unavailable")
    return requested


def run(request: dict[str, Any]) -> dict[str, Any]:
    import numpy as np
    import soundfile as sf
    import torch
    from scipy.signal import resample_poly

    if (
        importlib.metadata.version("torch").split("+")[0] != "2.9.0"
        or importlib.metadata.version("torchaudio").split("+")[0] != "2.9.0"
        or int(np.__version__.split(".")[0]) >= 2
    ):
        raise RuntimeError("runtime_incompatible")
    sam_distribution = importlib.metadata.distribution("sam-audio")
    direct_url = json.loads(sam_distribution.read_text("direct_url.json") or "{}")
    if direct_url.get("vcs_info", {}).get("commit_id") != SAM_AUDIO_COMMIT:
        raise RuntimeError("runtime_incompatible")
    sys.path.insert(0, str(Path(request["root"]) / "backend"))
    sam_lite = importlib.import_module("workers.sam_lite")
    # Verify the upstream runtime's used imports in this interpreter.
    importlib.import_module("sam_audio")

    device = _resolve_torch_device(str(request["device"]), torch)
    repo_id = sam_lite.model_repo_id(request["model_size"])
    config, checkpoint, text_weights = cached_assets(repo_id)
    if request["action"] == "probe":
        return {"ready": True, "model": repo_id, "device": device}

    # Bound this isolated process's GPU allocator as well as the parent-owned
    # RSS budget. PyTorch's default MPS high-water allowance can exceed the
    # physical memory of the website's shared Mac.
    mps_allocator_limit: int | None = None
    if device == "mps":
        recommended = int(torch.mps.recommended_max_memory())
        if recommended <= 0:
            raise RuntimeError("provider_unavailable")
        mps_allocator_limit = min(24 * 1024**3, int(recommended * 0.75))
        torch.mps.set_per_process_memory_fraction(float(mps_allocator_limit / recommended))

    # Validate public weights before deserializing or running them, and reuse the
    # actual digests in output provenance. A readiness heartbeat alone is not a
    # substitute for this check at inference time.
    asset_digests = {
        "model_sha256": sha256(checkpoint),
        "model_config_sha256": sha256(config),
        "text_encoder_sha256": sha256(text_weights),
    }
    codec_metadata: dict[str, Any] = {}
    if repo_id.startswith("audioghostai/"):
        model_files = importlib.import_module("workers.model_files")
        codec_path = model_files.cached(model_files.SHARED_REPO, "audio_codec.safetensors")
        if not codec_path:
            raise FileNotFoundError("missing_assets")
        codec_hash = sha256(Path(codec_path))
        digest_checks = (
            (
                "model_weights",
                asset_digests["model_sha256"],
                _PUBLIC_WEIGHT_SHA256[request["model_size"]],
            ),
            (
                "model_config",
                asset_digests["model_config_sha256"],
                _PUBLIC_CONFIG_SHA256[request["model_size"]],
            ),
            (
                "text_encoder",
                asset_digests["text_encoder_sha256"],
                "a90903540cc02cbeb7ff9f823f1a80eb778c7e22426a0e620b01c77a5ec8f5b4",
            ),
            (
                "audio_codec",
                codec_hash,
                "93929d357aadba28365a643cf5513dbb49e059a3045d7e8c0729108efd964a49",
            ),
        )
        for label, actual_hash, expected_hash in digest_checks:
            if actual_hash != expected_hash:
                sys.stderr.write(f"[separation.worker] asset digest mismatch: {label}\n")
                raise RuntimeError("runtime_incompatible")
        cache_lookup = importlib.import_module("huggingface_hub").try_to_load_from_cache
        for name, expected_hash in _TEXT_ASSET_SHA256.items():
            asset = cache_lookup("t5-base", name)
            if not isinstance(asset, str) or sha256(Path(asset)) != expected_hash:
                sys.stderr.write(f"[separation.worker] t5 asset digest mismatch: {name}\n")
                raise RuntimeError("runtime_incompatible")
        codec_metadata = {"audio_codec_sha256": codec_hash, "model_format": "safetensors"}

    with sf.SoundFile(request["input"]) as source:
        if (
            source.channels not in (1, 2)
            or source.frames < 1
            or source.frames / source.samplerate > WORKER_MAX_DURATION_S
            or not 8000 <= source.samplerate <= 192000
        ):
            raise RuntimeError("invalid_audio")
        source_sr, source_frames = source.samplerate, source.frames
        source_channels = source.channels
        audio = source.read(dtype="float32", always_2d=True).T
    if not np.isfinite(audio).all() or np.max(np.abs(audio)) > 10:
        raise RuntimeError("invalid_audio")
    anchors = _normalize_request_anchors(
        request.get("anchors"), duration_s=source_frames / source_sr
    )
    started = time.monotonic()
    emit(
        {"kind": "progress", "fraction": 0.0, "message": "Loading the local sound-separation model"}
    )
    lite = sam_lite.load_lite_model(
        repo_id, device=device, precision="fp32" if device in ("cpu", "mps") else "fp16"
    )
    if str(lite.device).split(":", 1)[0] != device:
        raise RuntimeError("provider_unavailable")
    memory: dict[str, int | float] = {"load_seconds": round(lite.load_seconds, 3)}
    if mps_allocator_limit is not None:
        memory["mps_allocator_limit_bytes"] = mps_allocator_limit

    def sample_memory() -> None:
        if device == "mps":
            allocated = int(torch.mps.driver_allocated_memory())
            memory["sampled_peak_mps_driver_bytes"] = max(
                int(memory.get("sampled_peak_mps_driver_bytes", 0)), allocated
            )
            memory["mps_recommended_max_bytes"] = int(torch.mps.recommended_max_memory())

    sample_memory()
    if source_sr != lite.sample_rate:
        divisor = math.gcd(source_sr, lite.sample_rate)
        audio = resample_poly(audio, lite.sample_rate // divisor, source_sr // divisor, axis=-1)
    expected_model_frames = round(source_frames * lite.sample_rate / source_sr)
    audio = np.asarray(audio[..., :expected_model_frames], dtype=np.float32)
    if audio.shape[-1] < expected_model_frames:
        audio = np.pad(audio, ((0, 0), (0, expected_model_frames - audio.shape[-1])))
    last_progress = [0.0]

    def progress(fraction: float, _message: str) -> None:
        sample_memory()
        now = time.monotonic()
        if now - last_progress[0] >= 0.25 or fraction >= 1:
            emit(
                {
                    "kind": "progress",
                    "fraction": float(fraction),
                    "message": "Separating the requested sound",
                }
            )
            last_progress[0] = now

    extracting = request["operation"] == "extract"
    companion_output = request.get("complement_output")
    result = sam_lite.separate(
        lite,
        torch.from_numpy(audio),
        request["prompt"],
        chunk_seconds=25.0,
        steps=sam_lite.QUALITY_STEPS[request["quality"]],
        seed=request["seed"],
        progress=progress,
        decode_target=extracting or companion_output is not None,
        decode_residual=not extracting or companion_output is not None,
        **({"anchors": anchors} if anchors is not None else {}),
    )
    sample_memory()
    if sys.platform != "win32":
        resource = importlib.import_module("resource")
        high_water = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        memory["process_peak_rss_bytes"] = (
            high_water if sys.platform == "darwin" else high_water * 1024
        )
    tensor = result.target if extracting else result.residual
    if tensor is None:
        raise RuntimeError("invalid_audio")

    def native_stem(value: Any) -> Any:
        if value is None:
            raise RuntimeError("invalid_audio")
        stem = value.detach().float().cpu().numpy()
        if stem.ndim != 2 or stem.shape != (source_channels, expected_model_frames):
            raise RuntimeError("invalid_audio")
        if lite.sample_rate != source_sr:
            divisor = math.gcd(source_sr, lite.sample_rate)
            stem = resample_poly(stem, source_sr // divisor, lite.sample_rate // divisor, axis=-1)
        stem = stem[..., :source_frames]
        if stem.shape[-1] < source_frames:
            stem = np.pad(stem, ((0, 0), (0, source_frames - stem.shape[-1])))
        if not np.isfinite(stem).all() or np.max(np.abs(stem)) > 10:
            raise RuntimeError("invalid_audio")
        return stem

    selected = native_stem(tensor)
    sf.write(request["output"], selected.T, source_sr, subtype="FLOAT")
    if companion_output is not None:
        companion = native_stem(result.residual if extracting else result.target)
        sf.write(companion_output, companion.T, source_sr, subtype="FLOAT")
    return {
        "model": repo_id,
        "device": device,
        "sam_audio_commit": SAM_AUDIO_COMMIT,
        "runtime_versions": {
            package: importlib.metadata.version(package)
            for package in (
                "torch",
                "torchaudio",
                "numpy",
                "scipy",
                "transformers",
                "huggingface_hub",
            )
        },
        "model_sample_rate": lite.sample_rate,
        **asset_digests,
        "selected_stem": "target" if extracting else "residual",
        **(
            {"complement_stem": "residual" if extracting else "target"}
            if companion_output is not None
            else {}
        ),
        **codec_metadata,
        "precision": lite.precision,
        "runtime_ms": round((time.monotonic() - started) * 1000, 3),
        "runtime_resources": memory,
        "steps": result.steps,
        "chunks": result.chunks,
        **({"anchors": [[tok, s, e] for tok, s, e in anchors]} if anchors is not None else {}),
    }


def run_roformer(request: dict[str, Any]) -> dict[str, Any]:
    """Run offline-only MIT Mel-Band RoFormer separation via mlx-audio-separator."""
    import numpy as np
    import soundfile as sf
    from scipy.signal import resample_poly

    mx = importlib.import_module("mlx.core")
    sep_core = importlib.import_module("mlx_audio_separator.core")
    importlib.import_module("mlx_audio_separator.separator.architectures.mdxc_separator")

    model_dir = Path(str(request["model_dir"]))
    model_filename = str(request["model_filename"])
    config_filename = str(request["config_filename"])
    model_path = model_dir / model_filename
    yaml_path = model_dir / config_filename
    if not model_path.is_file() or not yaml_path.is_file():
        raise FileNotFoundError("missing_assets")

    metal = getattr(mx, "metal", None)
    provider = "mlx" if (metal is not None and bool(metal.is_available())) else "cpu"
    if request["action"] == "probe":
        return {
            "ready": True,
            "model": model_filename,
            "device": provider,
            "provider": provider,
            "engine": "mlx-mel-band-roformer",
        }

    target_stem = str(request["target_stem"])
    if target_stem not in {"vocals", "instrumental"}:
        raise RuntimeError("invalid_audio")
    stem_label = "Vocals" if target_stem == "vocals" else "Instrumental"
    overlap = _ROFORMER_OVERLAP.get(str(request.get("quality", "high")), 4)

    with sf.SoundFile(request["input"]) as source:
        if (
            source.channels not in (1, 2)
            or source.frames < 1
            or source.frames / source.samplerate > WORKER_MAX_DURATION_S
            or not 8000 <= source.samplerate <= 192000
        ):
            raise RuntimeError("invalid_audio")
        source_sr, source_frames = source.samplerate, source.frames
        source_channels = source.channels
        audio = source.read(dtype="float32", always_2d=True).T
    if not np.isfinite(audio).all() or np.max(np.abs(audio)) > 10:
        raise RuntimeError("invalid_audio")

    started = time.monotonic()
    emit(
        {
            "kind": "progress",
            "fraction": 0.05,
            "message": "Loading local MLX Mel-Band RoFormer model",
        }
    )

    # Preserve levels for hot float signals (> 1.0) without clipping in separator.
    input_peak = float(np.max(np.abs(audio)))
    if input_peak == 0.0:
        sf.write(
            request["output"],
            np.zeros((source_frames, source_channels), dtype=np.float32),
            source_sr,
            subtype="FLOAT",
        )
        emit({"kind": "progress", "fraction": 1.0, "message": "Finished vocal/music separation"})
        silent_versions: dict[str, str] = {}
        for package in ("mlx", "mlx-audio-separator", "numpy", "scipy", "soundfile"):
            with contextlib.suppress(importlib.metadata.PackageNotFoundError):
                silent_versions[package] = importlib.metadata.version(package)
        return {
            "model": model_filename,
            "license": "MIT",
            "device": provider,
            "provider": provider,
            "runtime_versions": silent_versions,
            "model_sample_rate": ROFORMER_SAMPLE_RATE,
            "model_sha256": sha256(model_path),
            "model_config_sha256": sha256(yaml_path),
            "selected_stem": target_stem,
            "runtime_ms": round((time.monotonic() - started) * 1000, 3),
            "overlap": overlap,
        }
    headroom_scale = input_peak if input_peak > 1.0 else 1.0
    model_audio = audio / headroom_scale if headroom_scale > 1.0 else audio
    if source_channels == 1:
        model_audio = np.repeat(model_audio, 2, axis=0)
    if source_sr != ROFORMER_SAMPLE_RATE:
        divisor = math.gcd(source_sr, ROFORMER_SAMPLE_RATE)
        model_audio = resample_poly(
            model_audio, ROFORMER_SAMPLE_RATE // divisor, source_sr // divisor, axis=-1
        )
    expected_model_frames = max(1, round(source_frames * ROFORMER_SAMPLE_RATE / source_sr))
    model_audio = np.asarray(model_audio[..., :expected_model_frames], dtype=np.float32)
    if model_audio.shape[-1] < expected_model_frames:
        model_audio = np.pad(
            model_audio, ((0, 0), (0, expected_model_frames - model_audio.shape[-1]))
        )
    # RoFormer STFT uses reflect padding of n_fft // 2 = 1024 samples; pad
    # ultra-short clips cleanly and trim back to exact source length afterward.
    min_stft_frames = 4096
    if model_audio.shape[-1] < min_stft_frames:
        model_audio = np.pad(model_audio, ((0, 0), (0, min_stft_frames - model_audio.shape[-1])))

    out_parent = Path(str(request["output"])).parent
    with tempfile.TemporaryDirectory(prefix=".roformer-work-", dir=out_parent) as temp_dir:
        work_dir = Path(temp_dir)
        work_in = work_dir / "input.wav"
        work_out = work_dir / "out"
        work_out.mkdir()
        sf.write(work_in, model_audio.T, ROFORMER_SAMPLE_RATE, subtype="FLOAT")

        sep = sep_core.Separator(
            model_file_dir=str(model_dir),
            output_dir=str(work_out),
            output_format="WAV",
            normalization_threshold=1.0,
            amplification_threshold=0.0,
            output_single_stem=stem_label,
            sample_rate=ROFORMER_SAMPLE_RATE,
            mdxc_params={
                "segment_size": 256,
                "override_model_segment_size": False,
                "batch_size": 1,
                "overlap": overlap,
                "pitch_shift": 0,
            },
        )

        # Strictly block any network downloads inside the offline worker.
        def _offline_only_check(_url: str, output_path: str) -> None:
            if not os.path.isfile(output_path):
                raise FileNotFoundError("missing_assets")

        def _offline_model_files(filename: str) -> tuple[str, str, str, str, str]:
            if filename != model_filename or not model_path.is_file() or not yaml_path.is_file():
                raise FileNotFoundError("missing_assets")
            return (
                model_filename,
                "MDXC",
                "Mel-Band RoFormer (MIT)",
                str(model_path),
                str(yaml_path),
            )

        sep.download_file_if_not_exists = _offline_only_check
        sep.download_model_files = _offline_model_files
        sep.load_model(model_filename)
        emit(
            {
                "kind": "progress",
                "fraction": 0.25,
                "message": "Separating vocals and music with MLX RoFormer",
            }
        )
        emitted_files = sep.separate(str(work_in))
        if getattr(sep, "failed_files", None) or not emitted_files:
            raise RuntimeError("inference_failed")

        stem_file = Path(str(emitted_files[0]))
        if not stem_file.is_absolute():
            stem_file = work_out / stem_file
        if not stem_file.is_file():
            raise RuntimeError("inference_failed")

        separated, out_sr = sf.read(stem_file, dtype="float32", always_2d=True)

    selected = np.asarray(separated.T, dtype=np.float32)
    selected = selected[..., :expected_model_frames]
    if source_channels == 1 and selected.shape[0] == 2:
        selected = np.mean(selected, axis=0, keepdims=True, dtype=np.float32)
    elif selected.shape[0] != source_channels:
        raise RuntimeError("invalid_audio")

    if headroom_scale > 1.0:
        selected = selected * np.float32(headroom_scale)
    if out_sr != source_sr:
        divisor = math.gcd(source_sr, out_sr)
        selected = resample_poly(selected, source_sr // divisor, out_sr // divisor, axis=-1)
    selected = np.asarray(selected[..., :source_frames], dtype=np.float32)
    if selected.shape[-1] < source_frames:
        selected = np.pad(selected, ((0, 0), (0, source_frames - selected.shape[-1])))
    if not np.isfinite(selected).all() or np.max(np.abs(selected)) > 10:
        raise RuntimeError("invalid_audio")

    sf.write(request["output"], selected.T, source_sr, subtype="FLOAT")
    emit({"kind": "progress", "fraction": 1.0, "message": "Finished vocal/music separation"})

    versions: dict[str, str] = {}
    for package in ("mlx", "mlx-audio-separator", "numpy", "scipy", "soundfile"):
        with contextlib.suppress(importlib.metadata.PackageNotFoundError):
            versions[package] = importlib.metadata.version(package)
    return {
        "model": model_filename,
        "license": "MIT",
        "device": provider,
        "provider": provider,
        "runtime_versions": versions,
        "model_sample_rate": ROFORMER_SAMPLE_RATE,
        "model_sha256": sha256(model_path),
        "model_config_sha256": sha256(yaml_path),
        "selected_stem": target_stem,
        "runtime_ms": round((time.monotonic() - started) * 1000, 3),
        "overlap": overlap,
    }


def main() -> int:
    os.environ.update(
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        MLX_AUDIO_SEPARATOR_NO_LEGACY_CACHE="1",
    )
    # A killed parent cannot run its cleanup. Windows additionally has the
    # supervisor's kill-on-close Job Object boundary.
    stop_watchdog = threading.Event()
    watchdog_thread: threading.Thread | None = None
    if os.name == "posix":
        declared_parent = int(os.environ.get("HAWAVOCLEAN_SEPARATION_PARENT_PID", "0"))
        if declared_parent <= 1 or os.getppid() != declared_parent:
            return 130

        def watch_parent() -> None:
            while not stop_watchdog.wait(0.25):
                if os.getppid() != declared_parent:
                    os._exit(130)

        watchdog_thread = threading.Thread(
            target=watch_parent, name="separation-parent-watchdog", daemon=True
        )
        watchdog_thread.start()
    try:
        raw = sys.stdin.buffer.readline(16385)
        if len(raw) > 16384:
            raise ValueError("invalid_request")
        request = json.loads(raw)
        if not isinstance(request, dict):
            raise ValueError("invalid_request")
        # Third-party print output cannot impersonate structured responses.
        with contextlib.redirect_stdout(sys.stderr):
            metadata = (
                run_roformer(request) if request.get("engine") == "roformer" else run(request)
            )
        emit({"kind": "result", "ok": True, "metadata": metadata})
        return 0
    except Exception as error:
        code = str(error)
        if isinstance(error, (ImportError, importlib.metadata.PackageNotFoundError)):
            code = "runtime_incompatible"
        elif (
            isinstance(error, FileNotFoundError)
            or "offline" in code.lower()
            or "cached" in code.lower()
        ):
            code = "missing_assets"
        elif "out of memory" in code.lower():
            code = "out_of_memory"
        allowed = {
            "runtime_incompatible",
            "provider_unavailable",
            "missing_assets",
            "invalid_audio",
            "out_of_memory",
        }
        emit(
            {"kind": "result", "ok": False, "code": code if code in allowed else "inference_failed"}
        )
        return 2
    finally:
        stop_watchdog.set()
        if watchdog_thread is not None:
            watchdog_thread.join(timeout=1.0)


if __name__ == "__main__":
    raise SystemExit(main())
