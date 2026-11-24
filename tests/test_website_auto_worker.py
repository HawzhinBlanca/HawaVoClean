import json
import os
import signal
import subprocess
import sys
import tempfile
import time
from contextlib import suppress
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pytest
import soundfile as sf

from hawavoclean.website_worker import (
    Worker,
    sanitize_summary,
    terminate_group,
    verify_generated_audio,
)

JOB: dict[str, Any] = {
    "id": "10000000-0000-0000-0000-000000000002",
    "owner_id": "00000000-0000-0000-0000-000000000001",
    "attempt": "20000000-0000-0000-0000-000000000002",
    "request_version": 2,
    "policy_revision": "speech-preserve-v1",
    "options": {
        "version": 1,
        "mode": "auto",
        "delivery": "natural",
        "reconstruction": {"allow": False, "consent_version": None},
    },
}


def fixture_script(directory: Path) -> Path:
    path = directory / "engine-fixture.py"
    path.write_text("""import json,os,sys
from pathlib import Path
import soundfile as sf
assert "OPENAI_API_KEY" not in os.environ
assert os.environ["OLLAMA_NO_CLOUD"] == "1"
source,out,kind = Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3]
x,sr=sf.read(source,always_2d=True,dtype="float32")
sf.write(out/"reference.wav",x,sr,subtype="FLOAT")
sf.write(out/"result.wav",x[:len(x)-1] if kind=="timeline" else x*.8,sr,subtype="PCM_24")
if kind=="symlink":
 (out/"result.wav").unlink();(out/"result.wav").symlink_to(out/"reference.wav")
manifest={"version":1,"outcome":"processed","reference":"reference.wav","result":"result.wav","sample_rate":sr,"frames":len(x),"channels":x.shape[1],"reconstruction_applied":kind=="reconstruction"}
(out/"manifest.json").write_text(json.dumps(manifest))
(out/"summary.json").write_text(json.dumps({"version":1,"policy_revision":"speech-preserve-v1","outcome":"processed","findings":[],"treatments":[],"listen_match":{"original_gain_db":-1.0,"result_gain_db":0.0},"provenance":{"file_path":"/Users/private/source"},"limitations":["Automatic selection is experimental."]}))
""")
    return path


@pytest.mark.parametrize("kind", ["valid", "timeline", "symlink", "reconstruction"])
def test_v2_worker_fences_artifacts_and_rechecks_child_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    source = tmp_path / "source.wav"
    sf.write(source, np.sin(np.arange(16000) * 0.1) * 0.1, 16000)
    raw = source.read_bytes()
    script = fixture_script(tmp_path)
    monkeypatch.setenv("OPENAI_API_KEY", "must-not-reach-child")
    uploads: list[tuple[str, bytes]] = []
    finishes: list[dict[str, Any]] = []

    def handle(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path.endswith("audio_prototype_claim"):
            return httpx.Response(200, json=[JOB])
        if path.endswith("audio_auto_heartbeat"):
            return httpx.Response(200, json=True)
        if path.endswith("/input.wav"):
            return httpx.Response(200, content=raw)
        if "/storage/v1/object/audio-generated/" in path:
            uploads.append((path, request.read()))
            return httpx.Response(200, json={})
        if path.endswith("audio_auto_finish"):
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
        "auto_command",
        lambda source, out, _options, _remaining: [
            sys.executable,
            str(script),
            str(source),
            str(out),
            kind,
        ],
    )
    assert worker.run_one()
    assert finishes[0]["succeeded"] == (kind == "valid")
    if kind == "valid":
        assert len(uploads) == 2
        for path, _ in uploads:
            assert f"/{JOB['owner_id']}/{JOB['id']}/{JOB['attempt']}/" in path
        manifest = finishes[0]["manifest"]
        assert manifest["audio"] == {"sample_rate": 16000, "frames": 16000, "channels": 1}
        assert len(manifest["source_sha256"]) == 64
        assert "file_path" not in finishes[0]["summary"]["provenance"]
    else:
        assert not uploads


def test_generated_file_limits_are_independent_of_report(tmp_path: Path) -> None:
    output = tmp_path / "result.wav"
    sf.write(output, np.array([0, np.nan, 0.1], dtype=np.float32), 8000, subtype="FLOAT")
    with pytest.raises(ValueError, match="invalid samples"):
        verify_generated_audio(output)
    output.unlink()
    with output.open("wb") as file:
        file.truncate(64 * 1024 * 1024 + 1)
    with pytest.raises(ValueError, match="allowed size"):
        verify_generated_audio(output)


def test_summary_removes_private_diagnostics() -> None:
    clean = sanitize_summary(
        {
            "findings": [{"summary": "/private/tmp/recording"}],
            "secret": "no",
            "listen_match": {"original_gain_db": float("nan")},
        }
    )
    assert "secret" not in clean
    assert clean["findings"][0]["summary"] == "Private diagnostic omitted"
    assert clean["listen_match"]["original_gain_db"] is None


def test_cancel_reaps_render_before_removing_its_scratch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "source.wav"
    sf.write(source, np.zeros(8000), 8000)
    raw = source.read_bytes()
    finishes: list[dict[str, Any]] = []
    processes: list[subprocess.Popen[bytes]] = []
    cleanup_states: list[int | None] = []
    original_popen = subprocess.Popen
    original_directory = tempfile.TemporaryDirectory

    class CheckedDirectory:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            self.directory: tempfile.TemporaryDirectory[str] = original_directory(*args, **kwargs)

        def __enter__(self) -> str:
            return self.directory.__enter__()

        def __exit__(self, *args: Any) -> None:
            cleanup_states.append(processes[0].poll())
            return self.directory.__exit__(*args)

    def popen(*args: Any, **kwargs: Any) -> subprocess.Popen[bytes]:
        process: subprocess.Popen[bytes] = original_popen(*args, **kwargs)
        processes.append(process)
        return process

    def handle(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/input.wav"):
            return httpx.Response(200, content=raw)
        if request.url.path.endswith("audio_auto_finish"):
            finishes.append(json.loads(request.content))
            return httpx.Response(200, json=True)
        raise AssertionError(request.url.path)

    worker = Worker("https://prototype.supabase.co", "test-only", "test-worker")
    worker.client.close()
    worker.client = httpx.Client(
        base_url="https://prototype.supabase.co", transport=httpx.MockTransport(handle)
    )
    heartbeats = iter((True, False))
    monkeypatch.setattr(worker, "active", lambda *_args: next(heartbeats))
    monkeypatch.setattr(
        worker,
        "auto_command",
        lambda *_args: [sys.executable, "-c", "import time; time.sleep(60)"],
    )
    monkeypatch.setattr(subprocess, "Popen", popen)
    monkeypatch.setattr(tempfile, "TemporaryDirectory", CheckedDirectory)

    assert worker.run_auto_job(JOB)
    assert len(cleanup_states) == 1 and cleanup_states[0] is not None
    assert processes[0].poll() is not None
    assert finishes[0]["succeeded"] is False
    assert finishes[0]["safe_message"] == "Cancelled or access revoked."


def test_terminate_group_stops_descendant_after_leader_exits(tmp_path: Path) -> None:
    ready = tmp_path / "child-ready"
    child = (
        "import os,signal,time; from pathlib import Path; "
        "signal.signal(signal.SIGTERM, signal.SIG_IGN); "
        f"Path({str(ready)!r}).write_text(str(os.getpid())); time.sleep(60)"
    )
    parent = (
        "import subprocess,sys,time; "
        f"subprocess.Popen([sys.executable, '-c', {child!r}]); time.sleep(60)"
    )
    process = subprocess.Popen([sys.executable, "-c", parent], start_new_session=True)
    try:
        deadline = time.monotonic() + 5
        while not ready.exists() and time.monotonic() < deadline:
            time.sleep(0.01)
        assert ready.exists()
        child_pid = int(ready.read_text())
        terminate_group(process)
        assert process.poll() is not None
        deadline = time.monotonic() + 3
        while True:
            status = subprocess.run(
                ["ps", "-o", "stat=", "-p", str(child_pid)],
                capture_output=True,
                text=True,
                check=False,
            ).stdout.strip()
            if not status or status.startswith("Z"):
                break
            assert time.monotonic() < deadline, "Renderer descendant survived cancellation"
            time.sleep(0.01)
    finally:
        with suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGKILL)
        process.wait(timeout=5)
