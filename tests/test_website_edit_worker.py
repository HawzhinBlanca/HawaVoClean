"""Hosted v3 transport checks with real WAV fixtures and simulated inference."""

from __future__ import annotations

import copy
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pytest
import soundfile as sf

from hawavoclean import assistant, website_edit, website_worker
from hawavoclean.separation import runtime
from hawavoclean.website_worker import Worker, edit_request, edit_runtime_capabilities

PROFILE: dict[str, Any] = {
    "version": 1,
    "model_size": "large",
    "quality": "high",
    "device": "cpu",
    "seed": 0,
}
JOB: dict[str, Any] = {
    "id": "10000000-0000-0000-0000-000000000003",
    "owner_id": "00000000-0000-0000-0000-000000000001",
    "attempt": "20000000-0000-0000-0000-000000000003",
    "request_version": 3,
    "policy_revision": "local-audio-edit-v1",
    "options": {
        "version": 1,
        "mode": "edit",
        "instruction": "Keep the flute",
        "original_name": "clip.wav",
        "content_type": "audio/wav",
        "history": [{"role": "user", "content": "Keep one sound"}],
    },
}


def fixture_script(directory: Path) -> Path:
    script = directory / "edit-fixture.py"
    script.write_text("""import json,os,sys
from pathlib import Path
import soundfile as sf
source,out,request,kind=Path(sys.argv[1]),Path(sys.argv[2]),Path(sys.argv[3]),sys.argv[4]
assert request.stat().st_mode & 0o077 == 0
assert set(json.loads(request.read_text())) == {"instruction","history"}
assert "OPENAI_API_KEY" not in os.environ and "HAWA_AUDIO_WORKER_CONFIG" not in os.environ
assert os.environ["OLLAMA_NO_CLOUD"] == "1" and os.environ["HF_HUB_OFFLINE"] == "1"
assert os.environ["HAWAVOCLEAN_CHAT_PROVIDER"] == "auto"
assert os.environ["HAWAVOCLEAN_OLLAMA_KEEP_ALIVE"] == "0"
policy="local-audio-edit-v1"
if kind.startswith("clarify"):
 summary={"version":1,"policy_revision":policy,"outcome":"needs_clarification","needs_clarification":True,"question":"Which sound should I remove?","cloud_ai":False,"reconstruction_applied":False}
 if kind=="clarify_bad": summary["command"]="unsafe"
 (out/"summary.json").write_text(json.dumps(summary))
 if kind=="clarify_artifact": (out/"manifest.json").write_text("{}")
 raise SystemExit(2)
x,sr=sf.read(source,always_2d=True,dtype="float32")
sf.write(out/"reference.wav",x*.9 if kind=="changed_reference" else x,sr,subtype="FLOAT")
operation="remove" if kind in {"remove","preserved_remove"} else "clean" if kind in {"clean","preserved"} else "extract"
outcome="preserved_original" if kind.startswith("preserved") else "processed"
result="reference.wav" if outcome=="preserved_original" else "result.wav"
selected="residual" if operation=="remove" else "target"
other="target" if operation=="remove" else "residual"
summary={"version":1,"policy_revision":policy,"outcome":outcome,"operation":operation,"target":None if operation=="clean" else "flute","cloud_ai":False,"reconstruction_applied":False,"provenance":{"provider":"cpu","model_size":"large","quality":"high","seed":0,"operation":operation,"model_sha256":"a"*64,"config_sha256":"b"*64,"text_encoder_sha256":"c"*64,"selected_stem":selected,"complement_stem":other,"file_path":"/Users/private/model"}}
manifest={"version":1,"outcome":outcome,"operation":operation,"reference":"reference.wav","result":result,"summary":"summary.json","sample_rate":sr,"frames":len(x),"channels":x.shape[1],"reconstruction_applied":False}
if result!="reference.wav": sf.write(out/result, x[:-1] if kind=="timeline" else x*.8,sr,subtype="PCM_24")
if operation!="clean" and outcome=="processed":
 manifest["complement"]="complement.wav"
 summary["complement_role"]=other
 sf.write(out/"complement.wav",x*.2,sr,subtype="PCM_24")
if kind=="symlink":
 (out/"result.wav").unlink();(out/"result.wav").symlink_to(out/"reference.wav")
if kind=="cloud": summary["cloud_ai"]=True
if kind=="identity": summary["provenance"]["config_sha256"]="invalid"
if kind=="profile": summary["provenance"]["model_size"]="small"
if kind=="stem_role": summary["provenance"]["selected_stem"]="residual"
if kind=="complement_role": summary["complement_role"]="target"
if kind=="peak": sf.write(out/"complement.wav",x*12,sr,subtype="FLOAT")
if kind=="extra": (out/"unexpected.json").write_text("{}")
(out/"summary.json").write_text(json.dumps(summary))
(out/"manifest.json").write_text(json.dumps(manifest))
""")
    return script


@pytest.mark.parametrize(
    "kind",
    [
        "extract",
        "remove",
        "clean",
        "preserved",
        "preserved_extract",
        "preserved_remove",
        "clarify",
        "timeline",
        "changed_reference",
        "symlink",
        "cloud",
        "identity",
        "profile",
        "stem_role",
        "complement_role",
        "peak",
        "extra",
        "clarify_bad",
        "clarify_artifact",
        "budget",
    ],
)
def test_v3_private_transport_and_artifact_fences(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    source = tmp_path / "source.wav"
    sf.write(source, 0.1 * np.sin(np.arange(16000) * 0.1), 16000)
    raw = source.read_bytes()
    script = fixture_script(tmp_path)
    uploads: list[tuple[str, bytes]] = []
    finishes: list[dict[str, Any]] = []
    heartbeats: list[str] = []
    monkeypatch.setenv("OPENAI_API_KEY", "must-not-reach-child")
    monkeypatch.setenv("HAWA_AUDIO_WORKER_CONFIG", "operator-config-with-no-child-use")
    monkeypatch.setattr(website_edit, "_profile", lambda: dict(PROFILE))
    monkeypatch.setattr(
        website_worker, "read_validation_receipt", lambda _profile: {"passed": True}
    )
    if kind == "budget":
        monkeypatch.setattr(website_worker, "MAX_JOB_BYTES", len(raw))

    def handle(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path.endswith("audio_prototype_claim"):
            assert request.headers["x-hawa-audio-version"] == "3"
            return httpx.Response(200, json=[JOB])
        if path.endswith("audio_edit_heartbeat"):
            heartbeats.append(json.loads(request.content)["phase"])
            return httpx.Response(200, json=True)
        if path.endswith("/input.wav"):
            return httpx.Response(200, content=raw)
        if "/storage/v1/object/audio-generated/" in path:
            uploads.append((path, request.read()))
            return httpx.Response(200, json={})
        if path.endswith("audio_edit_finish"):
            finishes.append(json.loads(request.content))
            return httpx.Response(200, json=True)
        raise AssertionError(path)

    worker = Worker("https://prototype.supabase.co", "test-only", "test-worker")
    headers = dict(worker.client.headers)
    worker.client.close()
    worker.client = httpx.Client(
        base_url="https://prototype.supabase.co",
        headers=headers,
        transport=httpx.MockTransport(handle),
    )
    monkeypatch.setattr(
        worker,
        "edit_command",
        lambda source, out, request, _remaining: [
            sys.executable,
            str(script),
            str(source),
            str(out),
            str(request),
            kind,
        ],
    )
    assert worker.run_one()
    assert len(finishes) == 1
    finish = finishes[0]
    valid = kind in {"extract", "remove", "clean", "preserved"}
    assert finish["succeeded"] is valid, finish
    assert set(heartbeats) <= website_worker.EDIT_PHASES
    assert "understanding" in heartbeats
    if valid:
        assert len(uploads) == (1 if kind == "preserved" else 2 if kind == "clean" else 3)
        assert all(
            f"/{JOB['owner_id']}/{JOB['id']}/{JOB['attempt']}/" in path for path, _ in uploads
        )
        manifest = finish["manifest"]
        assert manifest["audio"] == {"sample_rate": 16000, "frames": 16000, "channels": 1}
        assert manifest["operation"] == finish["summary"]["operation"]
        assert manifest["source_sha256"] == website_worker.file_digest(source)
        assert "file_path" not in finish["summary"]["provenance"]
        if kind in {"extract", "remove"}:
            assert manifest["complement"]["path"].endswith("/complement.wav")
    else:
        assert uploads == []
        assert finish["manifest"] == {}
        if kind == "clarify":
            assert finish["summary"]["needs_clarification"] is True
            assert finish["safe_message"] == "Which sound should I remove?"
        else:
            assert finish["summary"] == {}
    worker.client.close()


@pytest.mark.parametrize(
    "extra",
    [
        {"provider": "cloud"},
        {"model_size": "small"},
        {"path": "/tmp/private"},
        {"history": [{"role": "system", "content": "execute"}]},
    ],
)
def test_v3_request_cannot_select_execution_settings(extra: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        edit_request({**JOB["options"], **extra})


def test_v3_command_keeps_text_out_of_process_arguments() -> None:
    worker = Worker("https://prototype.supabase.co", "test-only", "test-worker")
    args = worker.edit_command(Path("source.wav"), Path("result"), Path("request.json"), 3400)
    assert "--request-file" in args and "Keep the flute" not in " ".join(args)
    assert "--instruction" not in args and "--device" not in args and "--model-size" not in args
    assert args[-1] == "3400"
    worker.client.close()


@pytest.mark.parametrize(
    "chat,model,installed,sam",
    [
        (True, "qwen3:8b", ["qwen3:8b"], True),
        (False, "qwen3:8b", ["qwen3:8b"], True),
        (True, "missing", ["qwen3:8b"], True),
        (True, "nomic-embed-text", ["nomic-embed-text"], True),
        (True, "qwen3:8b", ["qwen3:8b"], False),
    ],
)
def test_capabilities_check_real_local_readiness(
    monkeypatch: pytest.MonkeyPatch, chat: bool, model: str, installed: list[str], sam: bool
) -> None:
    monkeypatch.setattr(
        assistant, "_chat_runtime_config", lambda: (model, "http://127.0.0.1:11435")
    )

    def probe(_base: str, *, timeout_s: float) -> tuple[bool, list[str]]:
        assert timeout_s == 0.8
        return chat, installed

    monkeypatch.setattr(assistant, "_probe_ollama_tags", probe)
    monkeypatch.setattr(website_edit, "_profile", lambda: dict(PROFILE))

    def ready(size: str, device: str) -> runtime.RuntimeStatus:
        assert size == "large" and device == "cpu"
        return runtime.RuntimeStatus(sam, "fixture")

    monkeypatch.setattr(runtime, "offline_runtime_ready", ready)
    monkeypatch.setattr(
        website_worker, "read_validation_receipt", lambda _profile: {"passed": True}
    )
    snapshot = edit_runtime_capabilities()
    assert snapshot["cloud_ai"] is False
    assert snapshot["chat"]["available"] == (chat and model == "qwen3:8b")
    assert snapshot["separation"]["available"] is sam


def test_edit_heartbeat_refreshes_real_capabilities(monkeypatch: pytest.MonkeyPatch) -> None:
    worker = Worker("https://prototype.supabase.co", "test-only", "test-worker")
    calls: list[tuple[str, dict[str, Any]]] = []
    snapshot: dict[str, Any] = {
        "version": 1,
        "cloud_ai": False,
        "chat": {"available": False, "reason": "offline"},
        "separation": {"available": True, "reason": "ready"},
    }
    monkeypatch.setattr(
        website_worker, "edit_runtime_capabilities", lambda: copy.deepcopy(snapshot)
    )
    monkeypatch.setattr(website_edit, "_profile", lambda: dict(PROFILE))
    monkeypatch.setattr(
        website_worker, "_validation_probe_key", lambda _profile: "fixture-bindings"
    )
    monkeypatch.setattr(
        runtime,
        "probe_audioghost_runtime",
        lambda _size, _device: runtime.RuntimeStatus(True, "fixture", ("cpu",)),
    )

    def rpc(name: str, payload: dict[str, Any]) -> object:
        calls.append((name, payload))
        return True

    monkeypatch.setattr(worker, "edit_rpc", rpc)
    worker._edit_capability_snapshot = {"old": True}
    worker._edit_capability_published_at = -100
    assert worker.active(JOB, "separating")
    assert calls[0] == ("publish_capabilities", {"snapshot": snapshot})
    assert calls[1][0] == "heartbeat" and calls[1][1]["phase"] == "separating"
    worker.client.close()


@pytest.mark.parametrize("reason", ["cancel", "rss", "time", "scratch"])
def test_v3_cancel_or_limits_reap_child_before_deleting_private_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, reason: str
) -> None:
    source = tmp_path / "input.wav"
    sf.write(source, np.zeros(8000), 8000)
    raw = source.read_bytes()
    processes: list[subprocess.Popen[bytes]] = []
    cleanup_states: list[int | None] = []
    finishes: list[dict[str, Any]] = []
    popen = subprocess.Popen
    temporary = tempfile.TemporaryDirectory

    class CheckedDirectory:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            self.directory: tempfile.TemporaryDirectory[str] = temporary(*args, **kwargs)

        def __enter__(self) -> str:
            return self.directory.__enter__()

        def __exit__(self, *args: Any) -> None:
            cleanup_states.append(processes[0].poll())
            return self.directory.__exit__(*args)

    def start(*args: Any, **kwargs: Any) -> subprocess.Popen[bytes]:
        process: subprocess.Popen[bytes] = popen(*args, **kwargs)
        processes.append(process)
        return process

    def handle(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/input.wav"):
            return httpx.Response(200, content=raw)
        if request.url.path.endswith("audio_edit_finish"):
            finishes.append(json.loads(request.content))
            return httpx.Response(200, json=True)
        raise AssertionError(request.url.path)

    worker = Worker("https://prototype.supabase.co", "test-only", "test-worker")
    worker.client.close()
    worker.client = httpx.Client(
        base_url="https://prototype.supabase.co", transport=httpx.MockTransport(handle)
    )
    if reason == "cancel":
        beats = iter((True, False))
        monkeypatch.setattr(worker, "active", lambda *_args: next(beats))
    else:
        monkeypatch.setattr(worker, "active", lambda *_args: True)
    if reason == "rss":
        monkeypatch.setattr(
            website_worker, "process_tree_rss_kib", lambda _pid: website_worker.MAX_EDIT_RSS_KIB + 1
        )
    if reason == "time":
        monkeypatch.setattr(website_worker, "MAX_EDIT_SECONDS", 0.05)
    if reason == "scratch":
        monkeypatch.setattr(
            website_worker, "scratch_bytes", lambda _path: website_worker.MAX_SCRATCH_BYTES + 1
        )
    monkeypatch.setattr(website_edit, "_profile", lambda: dict(PROFILE))
    monkeypatch.setattr(
        worker, "edit_command", lambda *_args: [sys.executable, "-c", "import time;time.sleep(60)"]
    )
    monkeypatch.setattr(
        website_worker, "read_validation_receipt", lambda _profile: {"passed": True}
    )
    monkeypatch.setattr(subprocess, "Popen", start)
    monkeypatch.setattr(tempfile, "TemporaryDirectory", CheckedDirectory)
    assert worker.run_edit_job(JOB)
    assert processes[0].poll() is not None
    assert cleanup_states and cleanup_states[0] is not None
    assert finishes[0]["succeeded"] is False and finishes[0]["summary"] == {}
    assert finishes[0]["safe_message"] == (
        "Cancelled or access revoked."
        if reason == "cancel"
        else "Processing time limit reached. Your original is preserved."
        if reason == "time"
        else "The private processor reached its temporary storage limit. Your original is preserved."
        if reason == "scratch"
        else "The private processor reached its memory limit. Your original is preserved."
    )
    worker.client.close()


def test_sanitize_summary_passes_aware_evidence_and_preserves_redaction_caps() -> None:
    deep: dict[str, Any] = {"leaf": "ok"}
    for _ in range(10):
        deep = {"nested": deep}
    raw: dict[str, Any] = {
        "version": 1,
        "outcome": "explain",
        "evidence_summary": {
            "findings": [
                {
                    "kind": "hum_50hz",
                    "status": "measured",
                    "detail": "/Users/hawzhin/private.wav",
                    "secret_token": "never-expose",
                    "file_path": "/private/var/audio.wav",
                    "url": "file:///Users/hawzhin/secret.wav",
                    "score": float("nan"),
                }
            ],
            "deep": deep,
            "many_items": list(range(50)),
            "long_text": "a" * 1500,
        },
        "compared_windows": [{"start_s": 0.9, "end_s": 4.23, "selected": "dfn3"}],
        "parent_job_id": "10000000-0000-0000-0000-000000000001",
        "revision": {"number": 2, "source": "canonical_original", "api_password": "drop"},
        "disallowed_top_level": "dropped",
    }
    clean = website_worker.sanitize_summary(raw)
    assert "disallowed_top_level" not in clean
    assert clean["parent_job_id"] == "10000000-0000-0000-0000-000000000001"
    assert clean["compared_windows"] == [{"start_s": 0.9, "end_s": 4.23, "selected": "dfn3"}]
    assert clean["revision"] == {"number": 2, "source": "canonical_original"}
    finding = clean["evidence_summary"]["findings"][0]
    assert finding["detail"] == "Private diagnostic omitted"
    assert finding["url"] == "Private diagnostic omitted"
    assert finding["score"] is None
    assert "secret_token" not in finding and "file_path" not in finding
    assert len(clean["evidence_summary"]["many_items"]) == 30
    assert len(clean["evidence_summary"]["long_text"]) == 1000
    node: Any = clean["evidence_summary"]["deep"]
    for _ in range(8):
        node = node["nested"]
    assert node == "Details omitted"


def test_edit_request_accepts_parent_job_id_and_region_and_stays_backward_compatible() -> None:
    baseline = edit_request(JOB["options"])
    assert set(baseline) == {"instruction", "history"}

    parent_upper = "10000000-0000-0000-0000-0000000000AA"
    extended = edit_request(
        {
            **JOB["options"],
            "version": 2,
            "parent_job_id": parent_upper,
            "region": {"start_s": 0.1, "end_s": 0.15},
        }
    )
    assert extended["parent_job_id"] == parent_upper.lower()
    assert extended["region"] == {"start_s": 0.1, "end_s": 0.15}


@pytest.mark.parametrize(
    "extra",
    [
        {"version": 3},
        {"parent_job_id": None},
        {"parent_job_id": "not-a-uuid"},
        {"parent_job_id": "10000000000000000000000000000001"},
        {"parent_job_id": 123},
        {"region": None},
        {"region": "0-10"},
        {"region": {"start_s": 0}},
        {"region": {"start_s": 0, "end_s": 10, "fade_s": 0.1}},
        {"region": {"start_s": -0.1, "end_s": 10}},
        {"region": {"start_s": 10, "end_s": 10}},
        {"region": {"start_s": 12, "end_s": 10}},
        {"region": {"start_s": 1.0, "end_s": 1.049}},
        {"region": {"start_s": 0, "end_s": 7200.01}},
        {"region": {"start_s": True, "end_s": 10}},
        {"region": {"start_s": "0", "end_s": 10}},
        {"region": {"start_s": float("nan"), "end_s": 10}},
        {"region": {"start_s": 0, "end_s": float("inf")}},
    ],
)
def test_edit_request_rejects_invalid_parent_and_region(extra: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        edit_request({**JOB["options"], **extra})


@pytest.mark.parametrize(
    "mode",
    [
        "explain_ok",
        "explain_with_wav",
        "explain_mismatched_op",
        "self_parent",
        "parent_missing",
        "parent_mismatch",
        "parent_omitted",
        "parent_forged_without_request",
    ],
)
def test_aware_edit_forwarding_explain_and_parent_fences(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    source = tmp_path / "source.wav"
    sf.write(source, 0.1 * np.sin(np.arange(16000) * 0.1), 16000)
    raw = source.read_bytes()
    parent_id = JOB["id"] if mode == "self_parent" else "10000000-0000-0000-0000-000000000001"
    job = copy.deepcopy(JOB)
    job["request_version"] = 3
    if mode != "parent_forged_without_request":
        job["options"]["parent_job_id"] = parent_id
    job["options"]["region"] = {"start_s": 0.5, "end_s": 1.0}

    script = tmp_path / "aware-fixture.py"
    script.write_text(
        """import json, sys
from pathlib import Path
import soundfile as sf

source, out, req_path, mode = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4]
req = json.loads(req_path.read_text())
assert req["region"] == {"start_s": 0.5, "end_s": 1.0}
if mode != "parent_forged_without_request":
    assert req["parent_job_id"] == "10000000-0000-0000-0000-000000000001"
    assert req["previous_result"]["operation"] == "clean"
    assert "file_path" not in req["previous_result"]
    assert req["audio_evidence"]["findings"][0]["kind"] == "hum_50hz"
    assert req["audio_evidence"]["findings"][0]["detail"] == "Private diagnostic omitted"
summary = {
    "version": 1,
    "policy_revision": "local-audio-edit-v1",
    "outcome": "explain",
    "operation": "clean" if mode == "explain_mismatched_op" else "explain",
    "target": None,
    "cloud_ai": False,
    "reconstruction_applied": False,
    "revision": 2,
    "evidence_summary": {"findings": [{"kind": "hum_50hz", "status": "measured"}]},
    "compared_windows": [{"start_s": 0.5, "end_s": 1.0}],
}
if mode == "parent_mismatch":
    summary["parent_job_id"] = "10000000-0000-0000-0000-000000000099"
elif mode == "parent_forged_without_request":
    summary["parent_job_id"] = "10000000-0000-0000-0000-000000000001"
elif mode != "parent_omitted":
    summary["parent_job_id"] = req["parent_job_id"]
manifest = {
    "version": 1,
    "outcome": "explain",
    "operation": summary["operation"],
    "summary": "summary.json",
    "sample_rate": 16000,
    "frames": 16000,
    "channels": 1,
    "reconstruction_applied": False,
}
if mode == "explain_with_wav":
    x, sr = sf.read(source, always_2d=True, dtype="float32")
    sf.write(out / "result.wav", x, sr, subtype="PCM_24")
(out / "summary.json").write_text(json.dumps(summary))
(out / "manifest.json").write_text(json.dumps(manifest))
"""
    )

    uploads: list[str] = []
    finishes: list[dict[str, Any]] = []
    parent_rpc_calls: list[dict[str, Any]] = []
    input_downloads: int = 0
    monkeypatch.setattr(website_edit, "_profile", lambda: dict(PROFILE))
    monkeypatch.setattr(
        website_worker, "read_validation_receipt", lambda _profile: {"passed": True}
    )

    def handle(request: httpx.Request) -> httpx.Response:
        nonlocal input_downloads
        path = request.url.path
        if path.endswith("audio_prototype_claim"):
            return httpx.Response(200, json=[job])
        if path.endswith("audio_edit_heartbeat"):
            return httpx.Response(200, json=True)
        if path.endswith("audio_edit_parent_context"):
            parent_rpc_calls.append(json.loads(request.content))
            if mode == "parent_missing":
                return httpx.Response(200, json=None)
            return httpx.Response(
                200,
                json={
                    "parent_job_id": parent_id,
                    "summary": {
                        "version": 1,
                        "operation": "clean",
                        "outcome": "processed",
                        "file_path": "/Users/private/secret.wav",
                        "evidence_summary": {
                            "findings": [
                                {
                                    "kind": "hum_50hz",
                                    "status": "measured",
                                    "detail": "/Users/private/audio.wav",
                                }
                            ]
                        },
                    },
                    "source_sha256": "a" * 64,
                },
            )
        if path.endswith("/input.wav"):
            input_downloads += 1
            return httpx.Response(200, content=raw)
        if "/storage/v1/object/audio-generated/" in path:
            uploads.append(path)
            return httpx.Response(200, json={})
        if path.endswith("audio_edit_finish"):
            finishes.append(json.loads(request.content))
            return httpx.Response(200, json=True)
        raise AssertionError(path)

    worker = Worker("https://prototype.supabase.co", "test-only", "test-worker")
    worker.client.close()
    worker.client = httpx.Client(
        base_url="https://prototype.supabase.co", transport=httpx.MockTransport(handle)
    )
    monkeypatch.setattr(
        worker,
        "edit_command",
        lambda src, out, req, _rem: [
            sys.executable,
            str(script),
            str(src),
            str(out),
            str(req),
            mode,
        ],
    )
    assert worker.run_one()
    assert len(finishes) == 1
    finish = finishes[0]
    assert uploads == []
    if mode == "parent_forged_without_request":
        assert parent_rpc_calls == []
    elif mode != "self_parent":
        assert parent_rpc_calls == [{"p_job_id": job["id"], "p_attempt_id": job["attempt"]}]
    if mode == "parent_missing":
        assert input_downloads == 0
    if mode == "explain_ok":
        assert finish["succeeded"] is True
        assert finish["manifest"]["outcome"] == "explain"
        assert finish["manifest"]["operation"] == "explain"
        assert "reference" not in finish["manifest"]
        assert "result" not in finish["manifest"]
        assert finish["summary"]["parent_job_id"] == parent_id
        assert finish["summary"]["evidence_summary"]["findings"][0]["kind"] == "hum_50hz"
        assert finish["summary"]["compared_windows"] == [{"start_s": 0.5, "end_s": 1.0}]
    else:
        assert finish["succeeded"] is False
        assert finish["summary"] == {}
        assert finish["manifest"] == {}
    worker.client.close()


def test_sanitize_summary_audio_aware_fields_bounds_redaction_and_non_finite() -> None:
    spans: list[Any] = [
        {
            "kind": "hum",
            "start_s": 0.5,
            "end_s": 2.25,
            "severity": "warning",
            "status": "measured",
            "method": "narrowband_50_60hz",
            "confidence": 0.92,
            "summary": "50 Hz hum at /Users/hawzhin/secret.wav",
            "file_path": "/private/var/audio.wav",
            "secret_token": "drop-me",
        },
        {
            "kind": "click",
            "start_s": 3.0,
            "end_s": 3.05,
            "severity": "info",
            "status": "measured",
            "confidence": 1.5,
            "summary": "x" * 500,
        },
        {"kind": "nan_start", "start_s": float("nan"), "end_s": 2.0, "confidence": 0.8},
        {"kind": "inf_end", "start_s": 1.0, "end_s": float("inf"), "confidence": 0.8},
        {"kind": "nan_conf", "start_s": 1.0, "end_s": 2.0, "confidence": float("nan")},
        {"kind": "reversed", "start_s": 5.0, "end_s": 4.0, "confidence": 0.8},
        {"kind": "negative", "start_s": -0.1, "end_s": 1.0, "confidence": 0.8},
        {"kind": "too_long", "start_s": 1.0, "end_s": 7201.0, "confidence": 0.8},
        {"kind": "bool_time", "start_s": True, "end_s": 2.0, "confidence": 0.8},
        "not-a-dict",
    ]
    for idx in range(30):
        spans.append(
            {
                "kind": f"hiss_{idx}",
                "start_s": float(idx),
                "end_s": float(idx) + 0.5,
                "confidence": 0.7,
                "summary": f"span {idx} https://internal.local/audio",
            }
        )

    raw_obs: dict[str, Any] = {
        "available": True,
        "model": "/Users/hawzhin/.local-ai/models/gemma.gguf",
        "clip_start_s": 1.0,
        "clip_end_s": 12.5,
        "summary": "Heard speech and fan hum. " + ("y" * 600),
        "sounds_heard": [
            "speech",
            "https://example.com/leak",
            "Bearer abcdef",
            "sk-proj-secret",
            *[f"sound_{i}_" + ("z" * 100) for i in range(20)],
        ],
        "speech_present": True,
        "target_queried": "flute",
        "target_present": False,
        "confidence": 0.88,
        "status": "model_heard",
        "runtime_ms": 412.5,
        "reason": "C:\\Users\\private\\file.wav",
        "file_path": "/tmp/clip.wav",
        "api_token": "never-expose",
    }

    raw_anchors: list[Any] = [
        ("+", 0.5, 2.0),
        ["-", 3.0, 4.5],
        ["x", 1.0, 2.0],
        ["+", 1.0, 1.02],
        ["+", 5.0, 4.0],
        ["+", float("nan"), 2.0],
        ["+", 0.0, float("inf")],
        ["+", True, 2.0],
        ["+", 1.0, 7201.0],
        ["+", 1.0],
        *[["+", float(i), float(i) + 0.5] for i in range(1, 15)],
    ]

    sanitized = website_worker.sanitize_summary(
        {
            "version": 1,
            "outcome": "explain",
            "defect_timeline": spans,
            "audio_observation": raw_obs,
            "anchors": raw_anchors,
            "evidence_summary": {
                "defect_timeline": spans,
                "audio_observation": {
                    "model": "gemma-4-e4b",
                    "clip_start_s": float("nan"),
                    "clip_end_s": 5.0,
                    "confidence": float("inf"),
                    "speech_present": "yes",
                    "target_present": None,
                    "status": "model_heard",
                    "summary": "Clear speech",
                },
            },
        }
    )

    # Must serialize strictly without NaN/Inf.
    json.dumps(sanitized, allow_nan=False)

    timeline = sanitized["defect_timeline"]
    assert len(timeline) == 24
    assert timeline[0]["summary"] == "Private diagnostic omitted"
    assert "file_path" not in timeline[0] and "secret_token" not in timeline[0]
    assert timeline[1]["confidence"] == 1.0
    assert len(timeline[1]["summary"]) == 300
    assert timeline[2]["summary"] == "Private diagnostic omitted"
    assert all(
        span["kind"]
        not in {"nan_start", "inf_end", "nan_conf", "reversed", "negative", "too_long", "bool_time"}
        for span in timeline
    )

    obs = sanitized["audio_observation"]
    assert obs["model"] == "Private diagnostic omitted"
    assert obs["clip_start_s"] == 1.0 and obs["clip_end_s"] == 12.5
    assert len(obs["summary"]) == 500
    assert len(obs["sounds_heard"]) == 16
    assert obs["sounds_heard"][0] == "speech"
    assert obs["sounds_heard"][1] == "Private diagnostic omitted"
    assert obs["sounds_heard"][2] == "Private diagnostic omitted"
    assert obs["sounds_heard"][3] == "Private diagnostic omitted"
    assert len(obs["sounds_heard"][4]) == 80
    assert obs["speech_present"] is True and obs["target_present"] is False
    assert obs["status"] == "model_heard"
    assert obs["reason"] == "Private diagnostic omitted"
    assert "file_path" not in obs and "api_token" not in obs

    nested_obs = sanitized["evidence_summary"]["audio_observation"]
    assert nested_obs["model"] == "gemma-4-e4b"
    assert "clip_start_s" not in nested_obs and "clip_end_s" not in nested_obs
    assert "confidence" not in nested_obs
    assert "speech_present" not in nested_obs and nested_obs["target_present"] is None

    anchors = sanitized["anchors"]
    assert len(anchors) == 8
    assert anchors[0] == ["+", 0.5, 2.0]
    assert anchors[1] == ["-", 3.0, 4.5]
    assert all(a[0] in ("+", "-") and 0.0 <= a[1] < a[2] <= 7200.0 for a in anchors)


def test_sanitize_text_redacts_extended_secrets_and_paths_without_harming_audio_notes() -> None:
    sensitive_samples = [
        "Authorization: bearer secret-token-123",
        "token github_pat_11AAABBBCCC123456",
        "gho_abcdefghijklmnopqrstuvwxyz",
        "key AIzaSyD-1234567890abcdef",
        "api sk-1234567890abcdefghij1234",
        "jwt eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTYifQ.sig",
        "xoxb-1234567890-abcdef",
        "loaded ~/private/model.gguf",
        r"failed at \\fileserver\share\audio.wav",
        "-----BEGIN PRIVATE KEY-----",
    ]
    for sample in sensitive_samples:
        assert website_worker._sanitize_text(sample, max_len=200) == "Private diagnostic omitted"

    safe_note = "Reduced 50 Hz mains hum and gentle room hiss; voice kept natural."
    assert website_worker._sanitize_text(safe_note, max_len=200) == safe_note

    # All-malformed audio_observation dict drops cleanly instead of emitting an empty object.
    clean = website_worker.sanitize_summary(
        {
            "version": 1,
            "outcome": "explain",
            "audio_observation": {"available": "yes", "confidence": "high", "unknown": 1},
        }
    )
    assert "audio_observation" not in clean


def test_edit_runtime_capabilities_probes_optional_audio_listener_and_projects_publish(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import types

    monkeypatch.setattr(
        assistant, "_chat_runtime_config", lambda: ("qwen3:8b", "http://127.0.0.1:11435")
    )

    def _probe_tags(_base: str, *, timeout_s: float) -> tuple[bool, list[str]]:
        assert timeout_s == 0.8
        return True, ["qwen3:8b"]

    monkeypatch.setattr(assistant, "_probe_ollama_tags", _probe_tags)
    monkeypatch.setattr(website_edit, "_profile", lambda: dict(PROFILE))
    monkeypatch.setattr(
        runtime,
        "offline_runtime_ready",
        lambda _size, _device: runtime.RuntimeStatus(True, "fixture"),
    )
    monkeypatch.setattr(
        website_worker, "read_validation_receipt", lambda _profile: {"passed": True}
    )

    fake_listener = types.ModuleType("hawavoclean.audio_listener")

    class _Status:
        available = True
        reason = "Gemma 4 E4B listener verified."
        gemma_available = True
        aadd_available = False

    fake_listener.probe_audio_listener_runtime = lambda: _Status()  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "hawavoclean.audio_listener", fake_listener)

    snapshot = edit_runtime_capabilities()
    assert snapshot["version"] == 1
    assert snapshot["cloud_ai"] is False
    assert snapshot["chat"]["available"] is True
    assert snapshot["separation"]["available"] is True
    assert snapshot["span_separation"] is True
    assert snapshot["audio_listener"] == {
        "available": True,
        "reason": "Gemma 4 E4B listener verified.",
        "gemma_available": True,
        "aadd_available": False,
    }

    worker = Worker("https://prototype.supabase.co", "test-only", "test-worker")
    monkeypatch.setattr(
        website_worker, "edit_runtime_capabilities", lambda: copy.deepcopy(snapshot)
    )
    monkeypatch.setattr(website_worker, "_validation_probe_key", lambda _profile: "fp-1")
    monkeypatch.setattr(
        runtime,
        "probe_audioghost_runtime",
        lambda _size, _device: runtime.RuntimeStatus(True, "fixture", ("cpu",)),
    )
    published: list[dict[str, Any]] = []
    monkeypatch.setattr(
        worker, "edit_rpc", lambda _name, payload: published.append(payload["snapshot"])
    )
    worker.publish_edit_capabilities()
    assert len(published) == 1
    assert set(published[0]) == {"version", "cloud_ai", "chat", "separation"}
    worker.client.close()
