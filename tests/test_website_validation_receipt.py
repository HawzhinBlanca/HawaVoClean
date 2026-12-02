"""Functional self-test receipts gate website availability, not audio quality."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pytest
import soundfile as sf

from hawavoclean import website_edit, website_worker
from hawavoclean.separation import runtime
from hawavoclean.website_worker import Worker, create_validation_receipt, read_validation_receipt

PROFILE: dict[str, Any] = {
    "version": 1,
    "model_size": "large",
    "quality": "high",
    "device": "cpu",
    "seed": 0,
}


def environment(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    local = tmp_path / ".local-ai"
    local.mkdir()
    monkeypatch.setattr(website_worker, "_SOURCE_ROOT", tmp_path)
    monkeypatch.setattr(website_worker, "_LOCAL_AI", local)
    monkeypatch.setattr(website_worker, "_VALIDATION_PATH", local / "website-edit-validation.json")
    monkeypatch.setattr(website_edit, "_PROFILE_PATH", local / "website-edit-profile.json")
    for relative in website_worker._IMPLEMENTATION_FILES:
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("reviewed source fixture: " + relative)
    (local / "website-edit-profile.json").write_text(json.dumps(PROFILE))
    (local / "audioghost-runtime.json").write_text('{"commit":"fixture"}')
    records = [
        {
            "repo": "audioghostai/sam-audio-large",
            "filename": "model.fp32.safetensors",
            "sha256": "a" * 64,
        },
        {"repo": "audioghostai/sam-audio-large", "filename": "config.json", "sha256": "b" * 64},
        {"repo": "t5-base", "filename": "model.safetensors", "sha256": "c" * 64},
    ]
    (local / "audioghost-models-large.json").write_text(json.dumps({"assets": records}))
    monkeypatch.setattr(
        runtime,
        "offline_runtime_ready",
        lambda _size, _device: runtime.RuntimeStatus(True, "fixture", ("cpu",)),
    )
    source = tmp_path / "source.wav"
    sf.write(source, 0.1 * np.sin(np.arange(8000) * 0.1), 8000, subtype="PCM_16")
    samples, rate = sf.read(source, dtype="float32", always_2d=True)
    output = tmp_path / "result"
    output.mkdir()
    sf.write(output / "reference.wav", samples, rate, subtype="FLOAT")
    sf.write(output / "result.wav", samples * 0.8, rate, subtype="PCM_24")
    sf.write(output / "complement.wav", samples * 0.2, rate, subtype="PCM_24")
    summary = {
        "version": 1,
        "policy_revision": website_worker.EDIT_POLICY,
        "outcome": "processed",
        "operation": "extract",
        "target": "flute",
        "complement_role": "residual",
        "cloud_ai": False,
        "reconstruction_applied": False,
        "provenance": {
            "provider": "cpu",
            "model_size": "large",
            "quality": "high",
            "seed": 0,
            "operation": "extract",
            "selected_stem": "target",
            "complement_stem": "residual",
            "model_sha256": "a" * 64,
            "config_sha256": "b" * 64,
            "text_encoder_sha256": "c" * 64,
        },
    }
    manifest = {
        "version": 1,
        "outcome": "processed",
        "operation": "extract",
        "reference": "reference.wav",
        "result": "result.wav",
        "complement": "complement.wav",
        "summary": "summary.json",
        "sample_rate": 8000,
        "frames": 8000,
        "channels": 1,
        "reconstruction_applied": False,
    }
    (output / "summary.json").write_text(json.dumps(summary))
    (output / "manifest.json").write_text(json.dumps(manifest))
    return source, output


def test_controlled_builder_checks_audio_and_writes_private_bound_receipt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source, output = environment(tmp_path, monkeypatch)
    receipt = create_validation_receipt(source, output, elapsed_seconds=14.2)
    path = website_worker._VALIDATION_PATH
    assert path.stat().st_mode & 0o077 == 0
    assert read_validation_receipt(PROFILE) == receipt
    assert receipt["passed"] is True and receipt["cloud_ai"] is False
    assert receipt["provider"] == "cpu"
    assert receipt["sample_rate"] == 8000 and receipt["frames"] == 8000 and receipt["channels"] == 1
    assert receipt["elapsed_seconds"] == 14.2
    assert all(
        len(receipt[key]) == 64
        for key in (
            "profile_sha256",
            "model_receipt_sha256",
            "runtime_manifest_sha256",
            "implementation_sha256",
        )
    )
    assert not list(path.parent.glob(".website-edit-validation-*"))


@pytest.mark.parametrize(
    "changed",
    [
        "profile",
        "models",
        "runtime",
        "implementation",
        "provider",
        "permissions",
        "linked",
        "cloud",
        "extra",
        "timeline",
    ],
)
def test_receipt_missing_changed_or_unsafe_fails_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, changed: str
) -> None:
    source, output = environment(tmp_path, monkeypatch)
    with pytest.raises(ValueError):
        read_validation_receipt(PROFILE)
    receipt = create_validation_receipt(source, output, elapsed_seconds=5)
    path = website_worker._VALIDATION_PATH
    if changed == "profile":
        (website_worker._LOCAL_AI / "website-edit-profile.json").write_text(
            json.dumps({**PROFILE, "seed": 1})
        )
    elif changed == "models":
        with (website_worker._LOCAL_AI / "audioghost-models-large.json").open("a") as stream:
            stream.write(" ")
    elif changed == "runtime":
        (website_worker._LOCAL_AI / "audioghost-runtime.json").write_text('{"commit":"different"}')
    elif changed == "implementation":
        (tmp_path / website_worker._IMPLEMENTATION_FILES[0]).write_text("different implementation")
    elif changed == "permissions":
        path.chmod(0o644)
    elif changed == "linked":
        moved = path.with_suffix(".saved")
        path.rename(moved)
        path.symlink_to(moved)
    else:
        if changed == "provider":
            receipt["provider"] = "mps"
        if changed == "cloud":
            receipt["cloud_ai"] = True
        if changed == "extra":
            receipt["quality_certified"] = True
        if changed == "timeline":
            receipt["frames"] = 8000 * (website_worker.MAX_SECONDS + 1)
        path.write_text(json.dumps(receipt))
    with pytest.raises(ValueError):
        read_validation_receipt(PROFILE)


@pytest.mark.parametrize("problem", ["clean", "identity", "cloud", "reference", "companion"])
def test_builder_refuses_uncompleted_or_mismatched_pilot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, problem: str
) -> None:
    source, output = environment(tmp_path, monkeypatch)
    summary = json.loads((output / "summary.json").read_text())
    manifest = json.loads((output / "manifest.json").read_text())
    if problem == "clean":
        summary.update(operation="clean", target=None)
        manifest["operation"] = "clean"
        del manifest["complement"]
        (output / "complement.wav").unlink()
    elif problem == "identity":
        summary["provenance"]["model_sha256"] = "d" * 64
    elif problem == "cloud":
        summary["cloud_ai"] = True
    elif problem == "reference":
        sf.write(output / "reference.wav", np.zeros(8000), 8000, subtype="FLOAT")
    elif problem == "companion":
        del manifest["complement"]
        (output / "complement.wav").unlink()
    (output / "summary.json").write_text(json.dumps(summary))
    (output / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError):
        create_validation_receipt(source, output, elapsed_seconds=5)
    assert not website_worker._VALIDATION_PATH.exists()


@pytest.mark.parametrize("available,provider", [(True, "cpu"), (False, "cpu"), (True, "mps")])
def test_publish_probes_once_and_never_probes_active_job(
    monkeypatch: pytest.MonkeyPatch, available: bool, provider: str
) -> None:
    fingerprint = ["first"]
    probes: list[tuple[str, str]] = []
    publications: list[dict[str, Any]] = []
    snapshot: dict[str, Any] = {
        "version": 1,
        "cloud_ai": False,
        "chat": {"available": True, "reason": "ready"},
        "separation": {"available": True, "reason": "ready"},
    }
    monkeypatch.setattr(
        website_worker, "edit_runtime_capabilities", lambda: copy.deepcopy(snapshot)
    )
    monkeypatch.setattr(website_edit, "_profile", lambda: dict(PROFILE))
    monkeypatch.setattr(website_worker, "_validation_probe_key", lambda _profile: fingerprint[0])

    def probe(size: str, device: str) -> runtime.RuntimeStatus:
        probes.append((size, device))
        return runtime.RuntimeStatus(available, "fixture", (provider,))

    def rpc(_name: str, payload: dict[str, Any]) -> object:
        publications.append(payload["snapshot"])
        return None

    monkeypatch.setattr(runtime, "probe_audioghost_runtime", probe)
    worker = Worker("https://prototype.supabase.co", "test-only", "test-worker")
    monkeypatch.setattr(worker, "edit_rpc", rpc)
    worker.publish_edit_capabilities()
    worker.publish_edit_capabilities()
    assert probes == [("large", "cpu")]
    assert publications[-1]["separation"]["available"] is (available and provider == "cpu")
    fingerprint[0] = "second"
    worker._edit_job_active = True
    worker.publish_edit_capabilities()
    assert len(probes) == 1 and publications[-1]["separation"]["available"] is False
    worker._edit_job_active = False
    worker.publish_edit_capabilities()
    assert len(probes) == 2
    worker.client.close()


def test_publish_does_not_probe_without_passed_self_test(monkeypatch: pytest.MonkeyPatch) -> None:
    snapshot: dict[str, Any] = {
        "version": 1,
        "cloud_ai": False,
        "chat": {"available": True, "reason": "ready"},
        "separation": {"available": False, "reason": "self-test missing"},
    }
    monkeypatch.setattr(
        website_worker, "edit_runtime_capabilities", lambda: copy.deepcopy(snapshot)
    )

    def no_probe(_size: str, _device: str) -> runtime.RuntimeStatus:
        raise AssertionError("An unvalidated installation must not be probed or advertised")

    monkeypatch.setattr(runtime, "probe_audioghost_runtime", no_probe)
    worker = Worker("https://prototype.supabase.co", "test-only", "test-worker")
    calls: list[dict[str, Any]] = []

    def rpc(_name: str, payload: dict[str, Any]) -> object:
        calls.append(payload)
        return None

    monkeypatch.setattr(worker, "edit_rpc", rpc)
    worker.publish_edit_capabilities()
    assert calls == [{"snapshot": snapshot}]
    worker.client.close()


@pytest.mark.parametrize("state", ["missing", "stale"])
def test_v3_job_requires_current_receipt_before_download(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, state: str
) -> None:
    source, output = environment(tmp_path, monkeypatch)
    if state == "stale":
        create_validation_receipt(source, output, elapsed_seconds=5)
        (tmp_path / website_worker._IMPLEMENTATION_FILES[0]).write_text("changed after self-test")
    paths: list[str] = []
    finishes: list[dict[str, Any]] = []

    def handle(request: httpx.Request) -> httpx.Response:
        paths.append(request.url.path)
        if request.url.path.endswith("audio_edit_finish"):
            finishes.append(json.loads(request.content))
            return httpx.Response(200, json=True)
        raise AssertionError("An unvalidated job must not download or start the engine")

    worker = Worker("https://prototype.supabase.co", "test-only", "test-worker")
    worker.client.close()
    worker.client = httpx.Client(
        base_url="https://prototype.supabase.co", transport=httpx.MockTransport(handle)
    )
    job: dict[str, Any] = {
        "id": "10000000-0000-0000-0000-000000000003",
        "owner_id": "00000000-0000-0000-0000-000000000001",
        "attempt": "20000000-0000-0000-0000-000000000003",
        "request_version": 3,
        "policy_revision": website_worker.EDIT_POLICY,
        "options": {
            "version": 1,
            "mode": "edit",
            "instruction": "Keep the flute",
            "original_name": "source.wav",
            "content_type": "audio/wav",
        },
    }
    assert worker.run_edit_job(job)
    assert paths == ["/rest/v1/rpc/audio_edit_finish"]
    assert (
        finishes[0]["succeeded"] is False
        and finishes[0]["summary"] == {}
        and finishes[0]["manifest"] == {}
    )
    assert not worker._edit_job_active
    worker.client.close()


def test_receipt_accepts_real_packaged_implementation_files(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import shutil

    repository = Path(__file__).resolve().parents[1]
    source, output = environment(tmp_path, monkeypatch)
    # Exercise the real packaged source sizes, not just tiny fake filenames.
    # Neural assets retain their pinned runtime verification; the source-only
    # receipt must stay compatible with its deliberately small-file bound.
    for relative in website_worker._IMPLEMENTATION_FILES:
        if relative.startswith("src/"):
            shutil.copyfile(repository / relative, tmp_path / relative)
    receipt = create_validation_receipt(source, output, elapsed_seconds=1.0)
    assert receipt["passed"] and read_validation_receipt(PROFILE)["passed"]
    path = tmp_path / "src/hawavoclean/auto_voice.py"
    path.write_bytes(path.read_bytes() + b"\n# changed source\n")
    with pytest.raises(ValueError, match="out of date"):
        read_validation_receipt(PROFILE)
