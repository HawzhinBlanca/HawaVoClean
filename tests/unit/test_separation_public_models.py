"""Offline public-model and dual-stem boundaries; no model inference or downloads."""

from __future__ import annotations

import errno
import hashlib
import importlib
import importlib.metadata
import json
import os
import sys
import types
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Self

import numpy as np
import pytest
import soundfile as sf
from numpy.typing import NDArray

from hawavoclean.process_supervisor import ProcessSupervisor
from hawavoclean.separation import roformer, runtime, worker

T5_REVISION = "a9723ea7f1b39c1eae772870f3b547bf6ef7e6c1"
LICENSE_SHA256 = "4dea99bfaa016e21bc860d73f344236bd1e5c4977d1a9a8fd32f822b500ae1be"


@pytest.fixture(autouse=True)
def isolated_runtime(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(runtime, "_LOCAL_ROOT", tmp_path / "local-ai")
    monkeypatch.setattr(roformer, "_LOCAL_ROOT", tmp_path / "local-ai")
    for key in (runtime.PYTHON_ENV, runtime.ROOT_ENV, roformer.ROFORMER_PYTHON_ENV):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv(roformer.ROFORMER_MODEL_DIR_ENV, str(tmp_path / "no-roformer"))


@pytest.fixture
def source(tmp_path: Path) -> Path:
    path = tmp_path / "source.wav"
    sf.write(path, np.full((1441, 2), 0.2, dtype=np.float32), 48000, subtype="FLOAT")
    return path


def _write_stems(request: dict[str, Any], **_kwargs: Any) -> dict[str, Any]:
    data, rate = sf.read(request["input"], dtype="float32", always_2d=True)
    sf.write(request["output"], data * 0.25, rate, subtype="FLOAT")
    if "complement_output" in request:
        sf.write(request["complement_output"], data * 0.75, rate, subtype="FLOAT")
    return {"device": "cpu", "selected_stem": "target", "complement_stem": "residual"}


def test_forced_sam_never_probes_or_invokes_roformer(
    source: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[dict[str, Any]] = []

    def forbidden(*_args: Any, **_kwargs: Any) -> None:
        raise AssertionError("forced SAM must bypass RoFormer")

    def run(request: dict[str, Any], **kwargs: Any) -> dict[str, Any]:
        calls.append(request)
        return _write_stems(request, **kwargs)

    monkeypatch.setattr(roformer, "probe_roformer_runtime", forbidden)
    monkeypatch.setattr(roformer, "separate_roformer", forbidden)
    monkeypatch.setattr(runtime, "_run_worker", run)
    result = runtime.separate_audio(
        source, tmp_path / "selected.wav", prompt="speech", operation="extract", engine="sam"
    )
    assert len(calls) == 1
    assert result["engine"] == "audioghost-sam-audio-lite"


@pytest.mark.parametrize("operation", ["extract", "remove"])
def test_dual_stems_use_one_worker_pass_and_publish_native_files_exclusively(
    source: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    operation: Literal["extract", "remove"],
) -> None:
    selected, companion = tmp_path / "selected.wav", tmp_path / "other/companion.wav"
    calls: list[dict[str, Any]] = []
    links: list[tuple[Path, Path]] = []
    original = source.read_bytes()
    real_link = os.link

    def run(request: dict[str, Any], **kwargs: Any) -> dict[str, Any]:
        calls.append(request)
        assert not selected.exists() and not companion.exists()
        assert Path(request["output"]).parent == Path(request["complement_output"]).parent
        return _write_stems(request, **kwargs)

    def link(src: Path, dst: Path) -> None:
        links.append((src, dst))
        real_link(src, dst)

    monkeypatch.setattr(runtime, "_run_worker", run)
    monkeypatch.setattr(os, "link", link)
    result = runtime.separate_audio(
        source,
        selected,
        companion_output_path=companion,
        prompt="speech",
        operation=operation,
        device="cpu",
    )
    assert len(calls) == 1 and calls[0]["operation"] == operation
    assert [dst for _, dst in links] == [selected, companion]
    for path, expected_gain in ((selected, 0.25), (companion, 0.75)):
        info = sf.info(path)
        assert (info.samplerate, info.channels, info.frames, info.subtype) == (
            48000,
            2,
            1441,
            "FLOAT",
        )
        data, _ = sf.read(path, dtype="float32", always_2d=True)
        np.testing.assert_allclose(data, 0.2 * expected_gain)
    assert result["sample_rate"] == 48000 and result["channels"] == 2
    assert result["samples"] == 1441 and source.read_bytes() == original
    assert not list(tmp_path.glob(".hawavoclean-separation-*"))


@pytest.mark.parametrize("bad", ["rate", "channels", "frames", "nan", "inf", "peak", "missing"])
def test_invalid_companion_withholds_both_final_artifacts(
    source: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, bad: str
) -> None:
    selected, companion = tmp_path / "selected.wav", tmp_path / "companion.wav"
    linked: list[tuple[Path, Path]] = []

    def run(request: dict[str, Any], **kwargs: Any) -> dict[str, Any]:
        result = _write_stems(request, **kwargs)
        path = Path(request["complement_output"])
        data, rate = sf.read(path, dtype="float32", always_2d=True)
        if bad == "rate":
            rate = 44100
        elif bad == "channels":
            data = data[:, :1]
        elif bad == "frames":
            data = data[:-1]
        elif bad == "missing":
            path.unlink()
            return result
        else:
            data[0, 0] = {"nan": np.nan, "inf": np.inf, "peak": 10.01}[bad]
        sf.write(path, data, rate, subtype="FLOAT")
        return result

    def forbidden_link(src: Path, dst: Path) -> None:
        linked.append((src, dst))
        raise AssertionError("both stems must validate before any final publication")

    monkeypatch.setattr(runtime, "_run_worker", run)
    monkeypatch.setattr(os, "link", forbidden_link)
    with pytest.raises(runtime.SeparationError):
        runtime.separate_audio(
            source,
            selected,
            companion_output_path=companion,
            prompt="flute",
            operation="extract",
            engine="sam",
        )
    assert not linked and not selected.exists() and not companion.exists()
    assert not list(tmp_path.glob(".hawavoclean-separation-*"))


@pytest.mark.parametrize("collision", ["selected", "companion", "source", "same", "symlink"])
def test_preexisting_or_aliased_destinations_never_start_the_worker(
    source: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, collision: str
) -> None:
    selected, companion = tmp_path / "selected.wav", tmp_path / "companion.wav"
    if collision == "selected":
        selected.write_bytes(b"existing selected")
    elif collision == "companion":
        companion.write_bytes(b"existing companion")
    elif collision == "source":
        companion = source
    elif collision == "same":
        companion = selected
    else:
        companion.symlink_to(tmp_path / "absent.wav")
    original = source.read_bytes()

    def forbidden(*_args: Any, **_kwargs: Any) -> None:
        raise AssertionError("invalid destinations must be rejected before inference")

    monkeypatch.setattr(runtime, "_run_worker", forbidden)
    with pytest.raises(runtime.SeparationError):
        runtime.separate_audio(
            source,
            selected,
            companion_output_path=companion,
            prompt="flute",
            operation="extract",
            engine="sam",
        )
    assert source.read_bytes() == original
    if collision == "selected":
        assert selected.read_bytes() == b"existing selected"
    elif collision == "companion":
        assert companion.read_bytes() == b"existing companion"


@pytest.mark.parametrize("race", ["first-link", "second-link", "cross-device", "replacement"])
def test_publication_collision_rolls_back_only_its_own_link(
    source: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, race: str
) -> None:
    selected, companion = tmp_path / "selected.wav", tmp_path / "companion.wav"
    real_link = os.link

    def link(src: Path, dst: Path) -> None:
        if dst == selected:
            if race == "first-link":
                dst.write_bytes(b"competing selected")
            real_link(src, dst)
            return
        if race == "replacement":
            selected.unlink()
            selected.write_bytes(b"competing replacement")
        if race == "cross-device":
            raise OSError(errno.EXDEV, "different filesystem")
        dst.write_bytes(b"competing companion")
        real_link(src, dst)

    monkeypatch.setattr(runtime, "_run_worker", _write_stems)
    monkeypatch.setattr(os, "link", link)
    expected_error = OSError if race == "cross-device" else runtime.SeparationError
    with pytest.raises(expected_error):
        runtime.separate_audio(
            source,
            selected,
            companion_output_path=companion,
            prompt="flute",
            operation="extract",
            engine="sam",
        )
    if race == "first-link":
        assert selected.read_bytes() == b"competing selected" and not companion.exists()
    elif race == "replacement":
        assert selected.read_bytes() == b"competing replacement"
        assert companion.read_bytes() == b"competing companion"
    else:
        assert not selected.exists()
        if race == "second-link":
            assert companion.read_bytes() == b"competing companion"
        else:
            assert not companion.exists()
    assert not list(tmp_path.glob(".hawavoclean-separation-*"))


@dataclass
class PublicCache:
    paths: dict[tuple[str, str], Path]
    lookups: list[tuple[str, str]]
    tokenizers: list[tuple[str, bool]]


def _fixture_asset_hashes(cache: PublicCache) -> dict[Path, str]:
    return {
        cache.paths[
            ("audioghostai/sam-audio-large", "model.fp32.safetensors")
        ]: worker._PUBLIC_WEIGHT_SHA256["large"],
        cache.paths[
            ("t5-base", "model.safetensors")
        ]: "a90903540cc02cbeb7ff9f823f1a80eb778c7e22426a0e620b01c77a5ec8f5b4",
        cache.paths[
            ("audioghostai/sam-audio-shared", "audio_codec.safetensors")
        ]: "93929d357aadba28365a643cf5513dbb49e059a3045d7e8c0729108efd964a49",
        cache.paths[("audioghostai/sam-audio-large", "config.json")]: worker._PUBLIC_CONFIG_SHA256[
            "large"
        ],
        **{
            cache.paths[("t5-base", name)]: digest
            for name, digest in worker._TEXT_ASSET_SHA256.items()
        },
    }


@pytest.fixture
def public_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> PublicCache:
    repo, shared = "audioghostai/sam-audio-large", "audioghostai/sam-audio-shared"
    required = [
        (repo, "config.json"),
        (repo, "model.fp32.safetensors"),
        (shared, "audio_codec.safetensors"),
    ]
    paths: dict[tuple[str, str], Path] = {}
    for index, pair in enumerate(
        [
            *required,
            *[
                ("t5-base", name)
                for name in ("config.json", "spiece.model", "tokenizer.json", "model.safetensors")
            ],
        ]
    ):
        path = tmp_path / f"asset-{index}"
        path.write_text(
            json.dumps({"text_encoder": {"name": "t5-base"}}) if index == 0 else "cached"
        )
        paths[pair] = path
    lookups: list[tuple[str, str]] = []
    tokenizers: list[tuple[str, bool]] = []

    def cached(repo_id: str, filename: str) -> str | None:
        lookups.append((repo_id, filename))
        path = paths.get((repo_id, filename))
        return str(path) if path is not None else None

    def weight_files(repo_id: str, precision: str) -> list[tuple[str, str]]:
        assert repo_id == repo and precision == "fp32"
        return required

    class Tokenizer:
        @staticmethod
        def from_pretrained(name: str, *, local_files_only: bool) -> object:
            tokenizers.append((name, local_files_only))
            assert local_files_only is True
            return object()

    for name, values in (
        ("huggingface_hub", {"try_to_load_from_cache": cached}),
        (
            "workers.model_files",
            {"weight_files": weight_files, "cached": cached, "SHARED_REPO": shared},
        ),
        ("transformers", {"AutoTokenizer": Tokenizer}),
    ):
        module = types.ModuleType(name)
        for key, value in values.items():
            setattr(module, key, value)
        monkeypatch.setitem(sys.modules, name, module)
    return PublicCache(paths, lookups, tokenizers)


def test_public_cache_requires_config_checkpoint_codec_and_offline_text_encoder(
    public_cache: PublicCache,
) -> None:
    config, checkpoint, text = worker.cached_assets("audioghostai/sam-audio-large")
    assert (config, checkpoint, text) == tuple(
        public_cache.paths[pair]
        for pair in (
            ("audioghostai/sam-audio-large", "config.json"),
            ("audioghostai/sam-audio-large", "model.fp32.safetensors"),
            ("t5-base", "model.safetensors"),
        )
    )
    assert ("audioghostai/sam-audio-shared", "audio_codec.safetensors") in public_cache.lookups
    assert public_cache.tokenizers == [("t5-base", True)]


@pytest.mark.parametrize(
    "missing", ["config", "checkpoint", "codec", "text-config", "text-weights"]
)
def test_public_cache_fails_closed_when_any_required_file_is_missing(
    public_cache: PublicCache, missing: str
) -> None:
    pair = {
        "config": ("audioghostai/sam-audio-large", "config.json"),
        "checkpoint": ("audioghostai/sam-audio-large", "model.fp32.safetensors"),
        "codec": ("audioghostai/sam-audio-shared", "audio_codec.safetensors"),
        "text-config": ("t5-base", "config.json"),
        "text-weights": ("t5-base", "model.safetensors"),
    }[missing]
    public_cache.paths[pair].unlink()
    with pytest.raises(FileNotFoundError, match="missing_assets"):
        worker.cached_assets("audioghostai/sam-audio-large")
    assert public_cache.tokenizers == []


def test_public_cache_requires_actual_cached_tokenizer(
    public_cache: PublicCache, monkeypatch: pytest.MonkeyPatch
) -> None:
    del public_cache

    class MissingTokenizer:
        @staticmethod
        def from_pretrained(_name: str, *, local_files_only: bool) -> object:
            assert local_files_only
            raise OSError("tokenizer is not cached")

    monkeypatch.setattr(sys.modules["transformers"], "AutoTokenizer", MissingTokenizer)
    with pytest.raises(OSError, match="not cached"):
        worker.cached_assets("audioghostai/sam-audio-large")


@pytest.mark.parametrize("operation", ["extract", "remove"])
@pytest.mark.parametrize(
    "tamper", [None, "checkpoint", "text", "codec", "config", "text-config", "spiece", "tokenizer"]
)
def test_public_worker_decodes_both_stems_in_one_inference_at_the_native_timeline(
    source: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    public_cache: PublicCache,
    operation: Literal["extract", "remove"],
    tamper: str | None,
) -> None:
    import scipy.signal
    import torch

    _ = scipy.signal.resample_poly  # Import before the isolated runtime version stand-in.
    calls: list[tuple[bool, bool]] = []
    loads: list[tuple[str, str, str]] = []
    real_distribution = importlib.metadata.distribution
    distribution = types.SimpleNamespace(
        read_text=lambda _name: json.dumps({"vcs_info": {"commit_id": worker.SAM_AUDIO_COMMIT}})
    )
    monkeypatch.setattr(
        importlib.metadata,
        "version",
        lambda name: "2.9.0" if name in {"torch", "torchaudio"} else "1.0.0",
    )
    monkeypatch.setattr(
        importlib.metadata,
        "distribution",
        lambda name: distribution if name == "sam-audio" else real_distribution(name),
    )
    monkeypatch.setattr(np, "__version__", "1.26.4")
    monkeypatch.setattr(sys, "path", sys.path.copy())
    monkeypatch.setattr(worker, "emit", lambda _value: None)
    real_sha256 = worker.sha256
    model = public_cache.paths[("audioghostai/sam-audio-large", "model.fp32.safetensors")]
    text = public_cache.paths[("t5-base", "model.safetensors")]
    codec = public_cache.paths[("audioghostai/sam-audio-shared", "audio_codec.safetensors")]
    pinned = _fixture_asset_hashes(public_cache)
    if tamper:
        pinned[
            {
                "checkpoint": model,
                "text": text,
                "codec": codec,
                "config": public_cache.paths[("audioghostai/sam-audio-large", "config.json")],
                "text-config": public_cache.paths[("t5-base", "config.json")],
                "spiece": public_cache.paths[("t5-base", "spiece.model")],
                "tokenizer": public_cache.paths[("t5-base", "tokenizer.json")],
            }[tamper]
        ] = "0" * 64

    def verified_fixture_hash(path: Path) -> str:
        return pinned[path] if path in pinned else real_sha256(path)

    monkeypatch.setattr(worker, "sha256", verified_fixture_hash)

    def load(repo: str, *, device: str, precision: str) -> object:
        loads.append((repo, device, precision))
        return types.SimpleNamespace(
            sample_rate=16000, precision=precision, load_seconds=0.01, device=device
        )

    def separate(
        _lite: object,
        audio: torch.Tensor,
        _prompt: str,
        *,
        decode_target: bool,
        decode_residual: bool,
        **_kwargs: Any,
    ) -> object:
        calls.append((decode_target, decode_residual))
        return types.SimpleNamespace(target=audio * 0.25, residual=audio * 0.75, steps=16, chunks=1)

    lite = types.ModuleType("workers.sam_lite")
    for name, value in {
        "QUALITY_STEPS": {"high": 16},
        "model_repo_id": lambda _size: "audioghostai/sam-audio-large",
        "load_lite_model": load,
        "separate": separate,
    }.items():
        setattr(lite, name, value)
    monkeypatch.setitem(sys.modules, "workers.sam_lite", lite)
    monkeypatch.setitem(sys.modules, "sam_audio", types.ModuleType("sam_audio"))
    selected, companion = tmp_path / "selected.wav", tmp_path / "companion.wav"
    request: dict[str, Any] = {
        "action": "separate",
        "root": str(tmp_path),
        "input": str(source),
        "output": str(selected),
        "complement_output": str(companion),
        "prompt": "flute",
        "operation": operation,
        "model_size": "large",
        "quality": "high",
        "seed": 0,
        "device": "cpu",
    }
    if tamper:
        with pytest.raises(RuntimeError, match="runtime_incompatible"):
            worker.run(request)
        assert not calls and not loads and not selected.exists() and not companion.exists()
        return
    metadata = worker.run(request)
    assert calls == [(True, True)]
    assert loads == [("audioghostai/sam-audio-large", "cpu", "fp32")]
    assert metadata["selected_stem"] == ("target" if operation == "extract" else "residual")
    assert metadata["complement_stem"] == ("residual" if operation == "extract" else "target")
    assert metadata["model_format"] == "safetensors"
    assert len(metadata["audio_codec_sha256"]) == 64
    assert metadata["runtime_resources"]["load_seconds"] == 0.01
    for path in (selected, companion):
        info = sf.info(path)
        assert (info.samplerate, info.frames, info.channels) == (48000, 1441, 2)
        audio, _ = sf.read(path, dtype="float32", always_2d=True)
        assert np.isfinite(audio).all()


@pytest.mark.parametrize(
    ("recommended", "allocator_fails", "provider_mismatch"),
    [
        (8 * 1024**3, False, False),
        (64 * 1024**3, False, False),
        (0, False, False),
        (8 * 1024**3, True, False),
        (8 * 1024**3, False, True),
    ],
)
def test_mps_allocator_guard_precedes_loading_and_probe_never_loads_models(
    source: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    public_cache: PublicCache,
    recommended: int,
    allocator_fails: bool,
    provider_mismatch: bool,
) -> None:
    """Only NumPy arrays stand in for tensors; never call a real GPU API."""
    import scipy.signal

    _ = scipy.signal.resample_poly
    events: list[str] = []
    fractions: list[float] = []
    real_distribution = importlib.metadata.distribution
    distribution = types.SimpleNamespace(
        read_text=lambda _name: json.dumps({"vcs_info": {"commit_id": worker.SAM_AUDIO_COMMIT}})
    )
    monkeypatch.setattr(
        importlib.metadata,
        "version",
        lambda name: "2.9.0" if name in {"torch", "torchaudio"} else "1.0.0",
    )
    monkeypatch.setattr(
        importlib.metadata,
        "distribution",
        lambda name: distribution if name == "sam-audio" else real_distribution(name),
    )
    monkeypatch.setattr(np, "__version__", "1.26.4")
    monkeypatch.setattr(sys, "path", sys.path.copy())
    monkeypatch.setattr(worker, "emit", lambda _value: None)
    hashes = _fixture_asset_hashes(public_cache)
    real_sha256 = worker.sha256
    monkeypatch.setattr(
        worker, "sha256", lambda path: hashes[path] if path in hashes else real_sha256(path)
    )

    class ArrayTensor:
        def __init__(self, array: NDArray[np.float32]) -> None:
            self.array = array

        def detach(self) -> Self:
            return self

        def float(self) -> Self:
            return self

        def cpu(self) -> Self:
            return self

        def numpy(self) -> NDArray[np.float32]:
            return self.array

    def set_fraction(fraction: float) -> None:
        events.append("limit")
        fractions.append(fraction)
        if allocator_fails:
            raise RuntimeError("allocator guard failed")

    torch = types.ModuleType("torch")
    for name, value in {
        "backends": types.SimpleNamespace(mps=types.SimpleNamespace(is_available=lambda: True)),
        "cuda": types.SimpleNamespace(is_available=lambda: False),
        "mps": types.SimpleNamespace(
            recommended_max_memory=lambda: recommended,
            set_per_process_memory_fraction=set_fraction,
            driver_allocated_memory=lambda: 1024,
        ),
        "from_numpy": ArrayTensor,
    }.items():
        setattr(torch, name, value)
    monkeypatch.setitem(sys.modules, "torch", torch)

    def load(_repo: str, *, device: str, precision: str) -> object:
        assert events == ["limit"] and fractions
        assert device == "mps" and precision == "fp32"
        events.append("load")
        return types.SimpleNamespace(
            sample_rate=48000,
            precision=precision,
            load_seconds=0.01,
            device="cpu" if provider_mismatch else device,
        )

    def separate(_lite: object, audio: ArrayTensor, _prompt: str, **_kwargs: Any) -> object:
        events.append("infer")
        return types.SimpleNamespace(
            target=ArrayTensor(audio.array * np.float32(0.25)),
            residual=ArrayTensor(audio.array * np.float32(0.75)),
            steps=16,
            chunks=1,
        )

    lite = types.ModuleType("workers.sam_lite")
    for name, value in {
        "QUALITY_STEPS": {"high": 16},
        "model_repo_id": lambda _size: "audioghostai/sam-audio-large",
        "load_lite_model": load,
        "separate": separate,
    }.items():
        setattr(lite, name, value)
    monkeypatch.setitem(sys.modules, "workers.sam_lite", lite)
    monkeypatch.setitem(sys.modules, "sam_audio", types.ModuleType("sam_audio"))
    request: dict[str, Any] = {
        "action": "probe",
        "root": str(tmp_path),
        "model_size": "large",
        "device": "mps",
    }
    assert worker.run(request) == {
        "ready": True,
        "model": "audioghostai/sam-audio-large",
        "device": "mps",
    }
    assert not events and not fractions
    selected = tmp_path / "selected.wav"
    request.update(
        action="separate",
        input=str(source),
        output=str(selected),
        prompt="flute",
        operation="extract",
        quality="high",
        seed=0,
    )
    if recommended == 0 or allocator_fails:
        message = "provider_unavailable" if recommended == 0 else "allocator guard failed"
        with pytest.raises(RuntimeError, match=message):
            worker.run(request)
        assert "load" not in events and "infer" not in events and not selected.exists()
        return
    if provider_mismatch:
        with pytest.raises(RuntimeError, match="provider_unavailable"):
            worker.run(request)
        assert events == ["limit", "load"] and not selected.exists()
        return
    metadata = worker.run(request)
    assert events == ["limit", "load", "infer"]
    assert len(fractions) == 1
    assert 0 < fractions[0] <= 0.75
    assert 0 < fractions[0] * recommended <= 24 * 1024**3
    memory = metadata["runtime_resources"]
    assert memory["mps_allocator_limit_bytes"] == min(24 * 1024**3, int(recommended * 0.75))
    assert memory["sampled_peak_mps_driver_bytes"] == 1024
    assert metadata["device"] == "mps" and selected.is_file()


@dataclass
class Installation:
    root: Path
    receipt: dict[str, Any]

    def save(self) -> None:
        (self.root / "audioghost-models-large.json").write_text(json.dumps(self.receipt))


@pytest.fixture
def installation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Installation:
    root = tmp_path / "local-ai"
    model_root, cache = root / "audioghost-models", root / "audioghost-hf/hub"
    python, engine = root / "audioghost-env/bin/python", root / "audioghost-ai"
    python.parent.mkdir(parents=True)
    python.write_text("#!/bin/sh\nexit 0\n")
    python.chmod(0o755)
    blobs: dict[str, str] = {}
    for relative in runtime._ENGINE_BLOBS:
        path = engine / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = b"isolated engine boundary fixture\n"
        path.write_bytes(payload)
        blobs[relative] = hashlib.sha1(
            b"blob " + str(len(payload)).encode() + b"\0" + payload
        ).hexdigest()
    monkeypatch.setattr(runtime, "_ENGINE_BLOBS", blobs)
    assets: list[dict[str, Any]] = []
    model_repo, shared_repo = "audioghostai/sam-audio-large", "audioghostai/sam-audio-shared"
    for repo, filename in [
        (model_repo, "config.json"),
        (model_repo, "model.fp32.safetensors"),
        (shared_repo, "audio_codec.safetensors"),
        *[
            ("t5-base", name)
            for name in ("config.json", "spiece.model", "tokenizer.json", "model.safetensors")
        ],
    ]:
        path = (
            (cache / "models--t5-base/snapshots" / T5_REVISION / filename)
            if repo == "t5-base"
            else (model_root / repo.split("/")[-1] / filename)
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = f"isolated {repo} {filename}".encode()
        path.write_bytes(payload)
        stat = path.stat()
        assets.append(
            {
                "repo": repo,
                "filename": filename,
                "path": str(path),
                "bytes": stat.st_size,
                "verified_mtime_ns": stat.st_mtime_ns,
                "sha256": hashlib.sha256(payload).hexdigest(),
            }
        )
    refs = cache / "models--t5-base/refs/main"
    refs.parent.mkdir(parents=True)
    refs.write_text(T5_REVISION + "\n")
    (root / "audioghost-runtime.json").write_text(
        json.dumps(
            {
                runtime.PYTHON_ENV: str(python),
                runtime.ROOT_ENV: str(engine),
                "commit": runtime.AUDIOGHOST_COMMIT,
                "models_downloaded": True,
                "model_directory": str(model_root),
                "hf_cache": str(cache),
            }
        )
    )
    (root / "sam-license-acceptance.json").write_text(
        json.dumps({"accepted": True, "version": "2025-11-19", "license_sha256": LICENSE_SHA256})
    )
    installed = Installation(
        root,
        {
            "version": 1,
            "model_size": "large",
            "precision": "fp32",
            "upstream_commit": runtime.AUDIOGHOST_COMMIT,
            "model_directory": str(model_root),
            "hf_cache": str(cache),
            "assets": assets,
        },
    )
    installed.save()
    return installed


def test_readiness_uses_only_isolated_receipts_and_stat_without_heavy_imports_or_spawn(
    installation: Installation, monkeypatch: pytest.MonkeyPatch
) -> None:
    del installation

    def forbidden(*_args: Any, **_kwargs: Any) -> None:
        raise AssertionError("heartbeat must not import or start the model runtime")

    monkeypatch.setattr(importlib, "import_module", forbidden)
    monkeypatch.setattr(ProcessSupervisor, "spawn", forbidden)
    status = runtime.offline_runtime_ready("large", "cpu")
    assert status.available and status.providers == ("cpu",)
    assert runtime.offline_runtime_ready("large", "mps").providers == ("mps",)
    assert not runtime.offline_runtime_ready("large", "cuda").available
    assert not runtime.offline_runtime_ready("unknown", "cpu").available


def test_worker_drops_inherited_device_override_without_mutating_the_parent(
    installation: Installation, monkeypatch: pytest.MonkeyPatch
) -> None:
    del installation
    monkeypatch.setenv("AUDIOGHOST_DEVICE", "cuda")
    child = runtime._worker_environment()
    assert "AUDIOGHOST_DEVICE" not in child
    assert os.environ["AUDIOGHOST_DEVICE"] == "cuda"


@pytest.mark.parametrize(
    "tamper",
    [
        "license-denied",
        "license-version",
        "license-hash",
        "license-link",
        "receipt-version",
        "receipt-size",
        "precision",
        "commit",
        "model-directory",
        "hf-cache",
        "receipt-link",
        "missing-codec",
        "asset-size",
        "asset-mtime",
        "asset-hash",
        "asset-missing",
        "asset-outside-root",
        "asset-relative",
        "t5-revision",
        "t5-ref-missing",
        "engine",
        "manifest-downloads",
    ],
)
def test_readiness_fails_closed_when_receipts_license_paths_or_t5_revision_change(
    installation: Installation, tmp_path: Path, tamper: str
) -> None:
    root, receipt = installation.root, installation.receipt
    assert runtime.offline_runtime_ready("large", "cpu").available
    license_path, receipt_path = (
        root / "sam-license-acceptance.json",
        root / "audioghost-models-large.json",
    )
    if tamper.startswith("license-"):
        acceptance = json.loads(license_path.read_text())
        if tamper == "license-link":
            other = tmp_path / "acceptance.json"
            other.write_bytes(license_path.read_bytes())
            license_path.unlink()
            license_path.symlink_to(other)
        else:
            key, value = {
                "license-denied": ("accepted", False),
                "license-version": ("version", "other"),
                "license-hash": ("license_sha256", "0" * 64),
            }[tamper]
            acceptance[key] = value
            license_path.write_text(json.dumps(acceptance))
    elif tamper in {"receipt-version", "precision", "commit", "model-directory", "hf-cache"}:
        key, value = {
            "receipt-version": ("version", 2),
            "precision": ("precision", "fp16"),
            "commit": ("upstream_commit", "wrong"),
            "model-directory": ("model_directory", str(tmp_path)),
            "hf-cache": ("hf_cache", str(tmp_path)),
        }[tamper]
        receipt[key] = value
        installation.save()
    elif tamper == "receipt-size":
        receipt_path.write_text(json.dumps({**receipt, "padding": "x" * 32769}))
    elif tamper == "receipt-link":
        other = tmp_path / "receipt.json"
        other.write_bytes(receipt_path.read_bytes())
        receipt_path.unlink()
        receipt_path.symlink_to(other)
    elif tamper == "missing-codec":
        receipt["assets"] = [
            record
            for record in receipt["assets"]
            if record["filename"] != "audio_codec.safetensors"
        ]
        installation.save()
    elif tamper.startswith("asset-"):
        record = receipt["assets"][0]
        path = Path(record["path"])
        if tamper == "asset-size":
            path.write_bytes(b"changed")
        elif tamper == "asset-mtime":
            stat = path.stat()
            os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000))
        elif tamper == "asset-hash":
            record["sha256"] = "short"
        elif tamper == "asset-missing":
            path.unlink()
        elif tamper == "asset-outside-root":
            outside = tmp_path / "outside.bin"
            outside.write_bytes(path.read_bytes())
            stat = outside.stat()
            record.update(path=str(outside), bytes=stat.st_size, verified_mtime_ns=stat.st_mtime_ns)
        else:
            record["path"] = "relative/config.json"
        installation.save()
    elif tamper in {"t5-revision", "t5-ref-missing"}:
        refs = root / "audioghost-hf/hub/models--t5-base/refs/main"
        if tamper == "t5-revision":
            refs.write_text("another-revision")
        else:
            refs.unlink()
    elif tamper == "engine":
        (root / "audioghost-ai/backend/workers/sam_lite.py").write_text("changed")
    else:
        manifest_path = root / "audioghost-runtime.json"
        manifest = json.loads(manifest_path.read_text())
        manifest["models_downloaded"] = False
        manifest_path.write_text(json.dumps(manifest))
    status = runtime.offline_runtime_ready("large", "cpu")
    assert not status.available and status.providers == ()
    assert str(tmp_path) not in status.reason


def test_installer_owned_worker_overrides_inherited_hub_and_legacy_transformers_caches(
    installation: Installation, monkeypatch: pytest.MonkeyPatch
) -> None:
    inherited = {
        "HF_HOME": "/inherited/home",
        "HF_HUB_CACHE": "/inherited/hub",
        "HUGGINGFACE_HUB_CACHE": "/inherited/other-hub",
        "TRANSFORMERS_CACHE": "/inherited/transformers",
        "PYTORCH_TRANSFORMERS_CACHE": "/inherited/pytorch-transformers",
        "PYTORCH_PRETRAINED_BERT_CACHE": "/inherited/bert",
        "AUDIOGHOST_MODEL_DIR": "/inherited/models",
    }
    for key, value in inherited.items():
        monkeypatch.setenv(key, value)
    child = runtime._worker_environment()
    cache = installation.root / "audioghost-hf/hub"
    assert child["HF_HOME"] == str(cache.parent)
    assert child["HF_HUB_CACHE"] == child["HUGGINGFACE_HUB_CACHE"] == str(cache)
    assert child["AUDIOGHOST_MODEL_DIR"] == str(installation.root / "audioghost-models")
    assert child["AUDIOGHOST_MODEL_ORG"] == "audioghostai"
    assert child["HF_HUB_OFFLINE"] == child["TRANSFORMERS_OFFLINE"] == "1"
    for key in (
        "TRANSFORMERS_CACHE",
        "PYTORCH_TRANSFORMERS_CACHE",
        "PYTORCH_PRETRAINED_BERT_CACHE",
    ):
        assert key not in child
    # Constructing the isolated environment never rewrites the running app's
    # environment or requires importing Transformers/PyTorch.
    for key, value in inherited.items():
        assert os.environ[key] == value


@pytest.mark.parametrize("override", [runtime.PYTHON_ENV, runtime.ROOT_ENV])
def test_explicit_runtime_environment_preserves_its_operator_cache_override(
    installation: Installation, monkeypatch: pytest.MonkeyPatch, override: str
) -> None:
    del installation
    monkeypatch.setenv(override, "/operator/custom-runtime")
    monkeypatch.setenv("HF_HOME", "/operator/home")
    monkeypatch.setenv("HF_HUB_CACHE", "/operator/cache")
    monkeypatch.setenv("TRANSFORMERS_CACHE", "/operator/legacy")
    child = runtime._worker_environment()
    assert child["HF_HOME"] == "/operator/home"
    assert child["HF_HUB_CACHE"] == "/operator/cache"
    assert child["TRANSFORMERS_CACHE"] == "/operator/legacy"
    assert child["HF_HUB_OFFLINE"] == child["TRANSFORMERS_OFFLINE"] == "1"
