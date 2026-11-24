"""Pinned installer boundaries using tiny assets and no network or model imports."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import socket
import stat
import sys
import types
from dataclasses import dataclass, field
from pathlib import Path
from types import TracebackType
from typing import Any, Self

import pytest

MODEL_REPO = "audioghostai/sam-audio-large"
SHARED_REPO = "audioghostai/sam-audio-shared"
ASSETS = (
    (MODEL_REPO, "config.json"),
    (MODEL_REPO, "model.fp32.safetensors"),
    (SHARED_REPO, "audio_codec.safetensors"),
    ("t5-base", "config.json"),
    ("t5-base", "spiece.model"),
    ("t5-base", "tokenizer.json"),
    ("t5-base", "model.safetensors"),
)


@dataclass
class SetupFixture:
    module: types.ModuleType
    local: Path
    payloads: dict[tuple[str, str], bytes]
    downloads: list[dict[str, Any]] = field(default_factory=list)
    tensor_opens: list[Path] = field(default_factory=list)
    missing: set[tuple[str, str]] = field(default_factory=set)
    available_text: set[str] = field(
        default_factory=lambda: {name for repo, name in ASSETS if repo == "t5-base"}
    )
    empty_tensors: set[str] = field(default_factory=set)

    @property
    def runtime(self) -> Path:
        return self.local / "audioghost-runtime.json"

    @property
    def receipt(self) -> Path:
        return self.local / "audioghost-models-large.json"

    def accept_license(self, **changes: Any) -> None:
        (self.local / "sam-license-acceptance.json").write_text(
            json.dumps(
                {
                    "accepted": True,
                    "version": self.module.LICENSE_VERSION,
                    "license_sha256": self.module.LICENSE_SHA256,
                    **changes,
                }
            )
        )

    def asset_path(self, repo: str, filename: str) -> Path:
        if repo == "t5-base":
            return (
                self.local
                / "audioghost-hf/hub/models--t5-base/snapshots"
                / str(self.module.TEXT_REVISION)
                / filename
            )
        return self.local / "audioghost-models" / repo.split("/")[-1] / filename


@pytest.fixture
def setup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> SetupFixture:
    script = Path(__file__).resolve().parents[2] / "scripts/setup_audioghost_public_models.py"
    spec = importlib.util.spec_from_file_location("_audioghost_model_setup_test", script)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    local = tmp_path / "local-ai"
    local.mkdir()
    monkeypatch.setattr(module, "LOCAL", local)
    config = json.dumps({"text_encoder": {"name": "t5-base"}}).encode()
    config += b" " * (2251 - len(config))
    payloads = {
        (MODEL_REPO, "config.json"): config,
        (MODEL_REPO, "model.fp32.safetensors"): b"tiny pinned SAM tensors",
        (SHARED_REPO, "audio_codec.safetensors"): b"tiny pinned codec tensors",
        ("t5-base", "config.json"): b'{"model_type":"t5"}',
        ("t5-base", "spiece.model"): b"tiny pinned SentencePiece tokenizer",
        ("t5-base", "tokenizer.json"): b'{"model":{"type":"Unigram"}}',
        ("t5-base", "model.safetensors"): b"tiny pinned T5 tensors",
    }

    def digest(value: bytes) -> str:
        return hashlib.sha256(value).hexdigest()

    weight = payloads[(MODEL_REPO, "model.fp32.safetensors")]
    codec = payloads[(SHARED_REPO, "audio_codec.safetensors")]
    text = payloads[("t5-base", "model.safetensors")]
    monkeypatch.setattr(
        module, "MODELS", {"large": ("test-pinned-model-revision", len(weight), digest(weight))}
    )
    monkeypatch.setattr(module, "CONFIG_SHA256", {"large": digest(config)})
    monkeypatch.setattr(module, "CODEC_BYTES", len(codec))
    monkeypatch.setattr(module, "CODEC_SHA256", digest(codec))
    monkeypatch.setattr(module, "TEXT_BYTES", len(text))
    monkeypatch.setattr(module, "TEXT_SHA256", digest(text))
    monkeypatch.setattr(
        module,
        "TEXT_ASSETS",
        {
            name: (len(value), digest(value))
            for (repo, name), value in payloads.items()
            if repo == "t5-base"
        },
    )
    fixture = SetupFixture(module, local, payloads)

    def download(**arguments: Any) -> str:
        fixture.downloads.append(arguments)
        assert arguments["token"] is False
        pair = arguments["repo_id"], arguments["filename"]
        if pair in fixture.missing:
            raise FileNotFoundError("required pinned asset missing")
        path = fixture.asset_path(*pair)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(fixture.payloads[pair])
        return str(path)

    class Api:
        def __init__(self, *, token: bool) -> None:
            assert token is False

        def model_info(self, repo: str, *, revision: str) -> object:
            assert repo == "t5-base" and revision == module.TEXT_REVISION
            return types.SimpleNamespace(
                siblings=[types.SimpleNamespace(rfilename=name) for name in fixture.available_text]
            )

    class TensorFile:
        def __init__(self, path: Path) -> None:
            self.path = path

        def __enter__(self) -> Self:
            return self

        def __exit__(
            self,
            _kind: type[BaseException] | None,
            _error: BaseException | None,
            _trace: TracebackType | None,
        ) -> None:
            return None

        def keys(self) -> list[str]:
            return [] if self.path.name in fixture.empty_tensors else ["tiny_fixture_weight"]

    def safe_open(path: str, *, framework: str, device: str) -> TensorFile:
        assert framework == "pt" and device == "cpu"
        fixture.tensor_opens.append(Path(path))
        return TensorFile(Path(path))

    for name, values in (
        ("huggingface_hub", {"hf_hub_download": download, "HfApi": Api}),
        ("safetensors", {"safe_open": safe_open}),
    ):
        fake = types.ModuleType(name)
        for key, value in values.items():
            setattr(fake, key, value)
        monkeypatch.setitem(sys.modules, name, fake)

    def no_network(*_args: Any, **_kwargs: Any) -> None:
        raise AssertionError("installer tests must never connect to the network")

    monkeypatch.setattr(socket.socket, "connect", no_network)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    for key in ("HF_HUB_DISABLE_IMPLICIT_TOKEN", "HF_HUB_DISABLE_TELEMETRY", "HF_HUB_DISABLE_XET"):
        monkeypatch.setenv(key, "0")
    fixture.runtime.write_text(
        json.dumps(
            {
                "commit": module.UPSTREAM_COMMIT,
                "HAWAVOCLEAN_AUDIOGHOST_PYTHON": str(local / "audioghost-env/bin/python"),
                "HAWAVOCLEAN_AUDIOGHOST_ROOT": str(local / "audioghost-ai"),
                "models_downloaded": False,
                "operator_setting": "preserve",
            }
        )
    )
    return fixture


@pytest.mark.parametrize(
    "acceptance",
    [None, {"accepted": False}, {"version": "old-license"}, {"license_sha256": "0" * 64}],
)
def test_exact_owner_license_acceptance_is_required_before_imports_or_network(
    setup: SetupFixture, monkeypatch: pytest.MonkeyPatch, acceptance: dict[str, Any] | None
) -> None:
    if acceptance is not None:
        setup.accept_license(**acceptance)
    original = setup.runtime.read_bytes()

    def no_import(*_args: Any, **_kwargs: Any) -> None:
        raise AssertionError("license denial must precede dependency imports")

    with monkeypatch.context() as context:
        context.setattr(setup.module.importlib, "import_module", no_import)
        assert setup.module.download("large", activate=True) == 2
    assert not setup.downloads and not setup.tensor_opens and not setup.receipt.exists()
    assert setup.runtime.read_bytes() == original
    assert os.environ["HF_HUB_OFFLINE"] == "1" and os.environ["TRANSFORMERS_OFFLINE"] == "1"


@pytest.mark.parametrize(
    "pair", ASSETS, ids=[repo.split("/")[-1] + "/" + name for repo, name in ASSETS]
)
def test_each_pinned_asset_digest_is_required_before_activation(
    setup: SetupFixture, pair: tuple[str, str]
) -> None:
    setup.accept_license()
    original = setup.runtime.read_bytes()
    payload = setup.payloads[pair]
    setup.payloads[pair] = bytes([payload[0] ^ 1]) + payload[1:]
    with pytest.raises(ValueError, match="digest differs"):
        setup.module.download("large", activate=True)
    assert setup.runtime.read_bytes() == original
    assert not setup.receipt.exists() and not setup.runtime.with_suffix(".json.new").exists()


@pytest.mark.parametrize(
    "pair", ASSETS, ids=[repo.split("/")[-1] + "/" + name for repo, name in ASSETS]
)
def test_any_missing_pinned_asset_prevents_activation(
    setup: SetupFixture, pair: tuple[str, str]
) -> None:
    setup.accept_license()
    original = setup.runtime.read_bytes()
    setup.missing.add(pair)
    with pytest.raises(FileNotFoundError, match="required pinned asset missing"):
        setup.module.download("large", activate=True)
    assert setup.runtime.read_bytes() == original and not setup.receipt.exists()


def test_pinned_tokenizer_layout_must_include_all_required_files(setup: SetupFixture) -> None:
    setup.accept_license()
    original = setup.runtime.read_bytes()
    setup.available_text.remove("tokenizer.json")
    with pytest.raises(ValueError, match="text-encoder layout is incomplete"):
        setup.module.download("large", activate=True)
    assert not any(item["repo_id"] == "t5-base" for item in setup.downloads)
    assert setup.runtime.read_bytes() == original and not setup.receipt.exists()


def test_safetensor_container_must_have_weights_even_when_its_digest_is_pinned(
    setup: SetupFixture,
) -> None:
    setup.accept_license()
    original = setup.runtime.read_bytes()
    setup.empty_tensors.add("model.fp32.safetensors")
    with pytest.raises(ValueError, match="Empty model tensors"):
        setup.module.download("large", activate=True)
    assert setup.runtime.read_bytes() == original and not setup.receipt.exists()


def test_old_runtime_commit_cannot_activate_even_after_all_downloads_verify(
    setup: SetupFixture,
) -> None:
    setup.accept_license()
    runtime = json.loads(setup.runtime.read_text())
    runtime["commit"] = "previous-runtime"
    setup.runtime.write_text(json.dumps(runtime))
    original = setup.runtime.read_bytes()
    with pytest.raises(ValueError, match="reviewed runtime update"):
        setup.module.download("large", activate=True)
    assert setup.runtime.read_bytes() == original
    assert len(json.loads(setup.receipt.read_text())["assets"]) == 7
    assert not setup.runtime.with_suffix(".json.new").exists()


def test_all_seven_verified_assets_activate_atomically_with_private_receipt_and_alias(
    setup: SetupFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    setup.accept_license()
    original = setup.runtime.read_bytes()
    replacements: list[tuple[Path, Path]] = []
    real_replace = Path.replace

    def replace(path: Path, target: Path) -> Path:
        assert target == setup.runtime
        assert setup.runtime.read_bytes() == original
        assert stat.S_IMODE(path.stat().st_mode) == 0o600
        receipt = json.loads(setup.receipt.read_text())
        assert len(receipt["assets"]) == 7
        assert len(setup.tensor_opens) == 3
        replacements.append((path, target))
        return real_replace(path, target)

    monkeypatch.setattr(Path, "replace", replace)
    assert setup.module.download("large", activate=True) == 0
    runtime = json.loads(setup.runtime.read_text())
    assert runtime["models_downloaded"] is True and runtime["operator_setting"] == "preserve"
    assert runtime["model_directory"] == str(setup.local / "audioghost-models")
    assert runtime["hf_cache"] == str(setup.local / "audioghost-hf/hub")
    assert len(replacements) == 1 and not replacements[0][0].exists()
    assert stat.S_IMODE(setup.runtime.stat().st_mode) == 0o600
    assert stat.S_IMODE(setup.receipt.stat().st_mode) == 0o600
    receipt = json.loads(setup.receipt.read_text())
    assert (
        receipt["precision"] == "fp32"
        and receipt["upstream_commit"] == setup.module.UPSTREAM_COMMIT
    )
    assert receipt["license_sha256"] == setup.module.LICENSE_SHA256
    assert {(record["repo"], record["filename"]) for record in receipt["assets"]} == set(ASSETS)
    for record in receipt["assets"]:
        path = Path(record["path"])
        assert path.is_relative_to(setup.local)
        assert record["bytes"] == path.stat().st_size
        assert record["verified_mtime_ns"] == path.stat().st_mtime_ns
        assert record["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    alias = setup.local / "audioghost-hf/hub/models--t5-base/refs/main"
    assert alias.read_text() == setup.module.TEXT_REVISION
    assert len(setup.downloads) == 7
    for request in setup.downloads:
        assert request["token"] is False
        assert request["revision"] in {
            setup.module.MODELS["large"][0],
            setup.module.SHARED_REVISION,
            setup.module.TEXT_REVISION,
        }
    assert os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] == "1"


def test_verification_without_activation_preserves_the_runtime(setup: SetupFixture) -> None:
    setup.accept_license()
    original = setup.runtime.read_bytes()
    assert setup.module.download("large") == 0
    assert setup.runtime.read_bytes() == original
    assert len(json.loads(setup.receipt.read_text())["assets"]) == 7


def test_default_command_only_reports_a_plan_without_acceptance_or_downloads(
    setup: SetupFixture, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    original = setup.runtime.read_bytes()

    def forbidden(*_args: Any, **_kwargs: Any) -> None:
        raise AssertionError("default plan must not download or start another interpreter")

    monkeypatch.setattr(setup.module, "download", forbidden)
    monkeypatch.setattr(os, "execv", forbidden)
    monkeypatch.setattr(sys, "argv", ["setup_audioghost_public_models.py"])
    assert setup.module.main() == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["model_size"] == "large"
    assert plan["license_acceptance_required"] is True and plan["network_inference"] is False
    assert not setup.downloads and not setup.tensor_opens and not setup.receipt.exists()
    assert setup.runtime.read_bytes() == original
