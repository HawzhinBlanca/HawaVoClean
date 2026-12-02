"""Offline unit tests for deterministic defect timeline, runtime probing, and local audio listener."""

from __future__ import annotations

import hashlib
import io
import json
import os
import stat
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import soundfile as sf

from hawavoclean import audio_listener
from hawavoclean.audio_listener import (
    AADD_FILENAME,
    AADD_RELPATH,
    AADD_REPO,
    AADD_REVISION,
    AADD_SHA256,
    GEMMA_MMPROJ_FILENAME,
    GEMMA_MMPROJ_RELPATH,
    GEMMA_MMPROJ_SHA256,
    GEMMA_MODEL_FILENAME,
    GEMMA_MODEL_RELPATH,
    GEMMA_MODEL_SHA256,
    GEMMA_REPO,
    GEMMA_REVISION,
    RECEIPT_FILENAME,
    RECEIPT_VERSION,
    AudioListenerObservation,
    DefectSpan,
    ListenerRuntimeStatus,
    build_defect_timeline,
    listen_to_audio_clip,
    probe_audio_listener_runtime,
)
from hawavoclean.process_supervisor import ProcessSupervisor
from scripts import setup_audio_listener_models


def _write_wav(path: Path, samples: np.ndarray[Any, Any], sr: int = 48_000) -> Path:
    sf.write(str(path), np.asarray(samples, dtype=np.float32), sr, subtype="FLOAT")
    return path


def _synthetic_speech(
    duration_s: float, sr: int = 48_000, amplitude: float = 0.25
) -> np.ndarray[Any, np.dtype[np.float32]]:
    """Generate a clean harmonic speech-like tone (F0=180 Hz + harmonics, zero clipping/hiss/hum)."""
    n = int(round(duration_s * sr))
    t = np.arange(n, dtype=np.float64) / sr
    signal = (
        0.55 * np.sin(2.0 * np.pi * 180.0 * t)
        + 0.28 * np.sin(2.0 * np.pi * 360.0 * t)
        + 0.12 * np.sin(2.0 * np.pi * 720.0 * t)
        + 0.05 * np.sin(2.0 * np.pi * 1260.0 * t)
    )
    # Gentle amplitude modulation like syllables (~3 Hz) staying within +/- 2 dB.
    env = 0.88 + 0.12 * np.sin(2.0 * np.pi * 3.0 * t)
    return (amplitude * env * signal).astype(np.float32)


def _create_fake_cli(directory: Path) -> Path:
    cli = directory / "llama-mtmd-cli"
    cli.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    cli.chmod(0o755)
    return cli


def _create_verified_local_root(
    tmp_path: Path,
    *,
    include_gemma: bool = True,
    include_aadd: bool = True,
    with_cli: bool = True,
) -> tuple[Path, Path | None]:
    local_root = tmp_path / ".local-ai"
    models_root = local_root / "models"
    gemma_dir = models_root / "gemma-4-e4b"
    aadd_dir = models_root / "aadd"
    gemma_dir.mkdir(parents=True, exist_ok=True)
    aadd_dir.mkdir(parents=True, exist_ok=True)

    gemma_entry: dict[str, Any] | None = None
    if include_gemma:
        model_path = gemma_dir / GEMMA_MODEL_FILENAME
        mmproj_path = gemma_dir / GEMMA_MMPROJ_FILENAME
        model_bytes = b"GGUF-model-payload-for-offline-test"
        mmproj_bytes = b"GGUF-mmproj-payload-for-offline-test"
        model_path.write_bytes(model_bytes)
        mmproj_path.write_bytes(mmproj_bytes)
        model_st = model_path.stat()
        mmproj_st = mmproj_path.stat()
        gemma_entry = {
            "repo": GEMMA_REPO,
            "revision": GEMMA_REVISION,
            "model": {
                "filename": GEMMA_MODEL_FILENAME,
                "relpath": GEMMA_MODEL_RELPATH,
                "bytes": model_st.st_size,
                "sha256": GEMMA_MODEL_SHA256,
                "verified_mtime_ns": model_st.st_mtime_ns,
            },
            "mmproj": {
                "filename": GEMMA_MMPROJ_FILENAME,
                "relpath": GEMMA_MMPROJ_RELPATH,
                "bytes": mmproj_st.st_size,
                "sha256": GEMMA_MMPROJ_SHA256,
                "verified_mtime_ns": mmproj_st.st_mtime_ns,
            },
        }

    aadd_entry: dict[str, Any] | None = None
    if include_aadd:
        aadd_path = aadd_dir / AADD_FILENAME
        aadd_bytes = b"AADD-checkpoint-payload-for-offline-test"
        aadd_path.write_bytes(aadd_bytes)
        aadd_st = aadd_path.stat()
        aadd_entry = {
            "repo": AADD_REPO,
            "revision": AADD_REVISION,
            "checkpoint": {
                "filename": AADD_FILENAME,
                "relpath": AADD_RELPATH,
                "bytes": aadd_st.st_size,
                "sha256": AADD_SHA256,
                "verified_mtime_ns": aadd_st.st_mtime_ns,
            },
        }

    cli_path = (
        _create_fake_cli(tmp_path / "bin" if (tmp_path / "bin").exists() else (tmp_path / "bin"))
        if with_cli
        else None
    )
    receipt = {
        "version": RECEIPT_VERSION,
        "verified_at": "2026-11-27T00:00:00+00:00",
        "llama_mtmd_cli": str(cli_path) if cli_path is not None else None,
        "gemma_4_e4b": gemma_entry,
        "aadd": aadd_entry,
    }
    receipt_path = local_root / RECEIPT_FILENAME
    receipt_path.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    receipt_path.chmod(0o600)
    return local_root, cli_path


def _setup_bin_and_local_root(
    tmp_path: Path,
    *,
    include_gemma: bool = True,
    include_aadd: bool = True,
    with_cli: bool = True,
) -> tuple[Path, Path | None]:
    (tmp_path / "bin").mkdir(parents=True, exist_ok=True)
    return _create_verified_local_root(
        tmp_path,
        include_gemma=include_gemma,
        include_aadd=include_aadd,
        with_cli=with_cli,
    )


class _FakePopen:
    """Minimal Popen double compatible with ProcessSupervisor in unit tests."""

    def __init__(
        self,
        *,
        stdout_bytes: bytes = b"",
        stderr_bytes: bytes = b"",
        returncode: int = 0,
        delay_s: float = 0.0,
        hang: bool = False,
    ) -> None:
        self.pid = 999999
        self.stdout = io.BytesIO(stdout_bytes)
        self.stderr = io.BytesIO(stderr_bytes)
        self.stdin = None
        self._returncode = returncode
        self._delay_s = delay_s
        self._hang = hang
        self._started = time.monotonic()
        self._killed = False
        self.returncode: int | None = None

    def poll(self) -> int | None:
        if self._killed:
            self.returncode = -9
            return self.returncode
        if self._hang:
            return None
        if time.monotonic() - self._started >= self._delay_s:
            self.returncode = self._returncode
            return self.returncode
        return None

    def kill(self) -> None:
        self._killed = True
        self.returncode = -9

    def terminate(self) -> None:
        self._killed = True
        self.returncode = -15

    def wait(self, timeout: float | None = None) -> int:
        _ = timeout
        if self.returncode is None:
            self.returncode = -9 if self._killed else self._returncode
        return self.returncode


class _FakeSupervisor:
    def __init__(self, process: _FakePopen) -> None:
        self.process = process
        self.terminated = False
        self.closed = False

    def terminate_tree(self, grace_s: float) -> None:
        _ = grace_s
        self.terminated = True
        self.process.kill()

    def close(self, *, kill_remaining: bool = True) -> None:
        _ = kill_remaining
        self.closed = True


# ---------------------------------------------------------------------------
# 1. Dataclass serialization & path redaction tests
# ---------------------------------------------------------------------------


def test_dataclasses_redact_host_paths_and_bound_fields() -> None:
    span = DefectSpan(
        kind="clipping",
        start_s=1.23456,
        end_s=2.34567,
        severity="warning",
        status="measured",
        method="dsp_peak_clipping",
        confidence=1.4,
        summary="Clipped in /Users/alice/secret/recording.wav and /tmp/foo.wav",
    )
    serialized = span.to_dict()
    assert serialized["confidence"] == 1.0
    assert "/Users/" not in serialized["summary"]
    assert "/tmp/" not in serialized["summary"]

    obs = AudioListenerObservation(
        available=True,
        model="gemma-4-e4b",
        clip_start_s=0.5,
        clip_end_s=5.5,
        summary="Heard flute from /private/var/folders/x/clip.wav",
        sounds_heard=("flute", "speech"),
        speech_present=True,
        target_queried="flute",
        target_present=True,
        confidence=0.92,
        status="model_heard",
        runtime_ms=123.45,
        reason=None,
    )
    obs_dict = obs.to_dict()
    assert obs_dict["sounds_heard"] == ["flute", "speech"]
    assert "/private/" not in obs_dict["summary"]
    assert obs_dict["status"] == "model_heard"


# ---------------------------------------------------------------------------
# 2. Deterministic DSP defect timeline tests
# ---------------------------------------------------------------------------


def test_defect_timeline_clean_recording_produces_no_false_positives(tmp_path: Path) -> None:
    sr = 48_000
    clean = _synthetic_speech(4.0, sr=sr, amplitude=0.25)
    wav = _write_wav(tmp_path / "clean.wav", clean, sr=sr)

    spans = build_defect_timeline(wav)
    assert spans == []


def test_defect_timeline_detects_clipping(tmp_path: Path) -> None:
    sr = 48_000
    audio = _synthetic_speech(3.0, sr=sr, amplitude=0.2)
    # Inject full-scale clipping from 1.0 s to 1.5 s.
    audio[int(1.0 * sr) : int(1.5 * sr)] = 1.0
    wav = _write_wav(tmp_path / "clipped.wav", audio, sr=sr)

    spans = build_defect_timeline(wav)
    clip_spans = [s for s in spans if s["kind"] == "clipping"]
    assert len(clip_spans) == 1
    assert clip_spans[0]["start_s"] <= 1.05
    assert clip_spans[0]["end_s"] >= 1.45
    assert clip_spans[0]["status"] == "measured"
    assert clip_spans[0]["severity"] == "warning"
    assert str(tmp_path) not in clip_spans[0]["summary"]


def test_defect_timeline_detects_click(tmp_path: Path) -> None:
    sr = 48_000
    audio = _synthetic_speech(3.0, sr=sr, amplitude=0.06)
    # Inject a sharp 1 ms impulsive click (+20 dB above speech flank) at 1.5 s.
    click_idx = int(1.5 * sr)
    audio[click_idx : click_idx + 24] = 0.85
    wav = _write_wav(tmp_path / "click.wav", audio, sr=sr)

    spans = build_defect_timeline(wav)
    click_spans = [s for s in spans if s["kind"] == "click"]
    assert len(click_spans) >= 1
    assert any(1.45 <= s["start_s"] <= 1.55 for s in click_spans)
    assert all(s["status"] == "measured" for s in click_spans)


def test_defect_timeline_detects_50hz_hum(tmp_path: Path) -> None:
    sr = 48_000
    duration_s = 4.0
    t = np.arange(int(duration_s * sr), dtype=np.float64) / sr
    audio = _synthetic_speech(duration_s, sr=sr, amplitude=0.15).astype(np.float64)
    # Add sustained 50 Hz mains hum between 0.5 s and 3.5 s.
    hum_mask = (t >= 0.5) & (t <= 3.5)
    audio[hum_mask] += 0.08 * np.sin(2.0 * np.pi * 50.0 * t[hum_mask])
    wav = _write_wav(tmp_path / "hum50.wav", audio, sr=sr)

    spans = build_defect_timeline(wav)
    hum_spans = [s for s in spans if s["kind"] == "hum"]
    assert len(hum_spans) >= 1
    assert "50 Hz" in hum_spans[0]["summary"]
    assert hum_spans[0]["end_s"] - hum_spans[0]["start_s"] >= 2.0


def test_defect_timeline_detects_hiss(tmp_path: Path) -> None:
    sr = 48_000
    rng = np.random.default_rng(42)
    duration_s = 4.0
    n = int(duration_s * sr)
    # First 2 s: clean speech; last 2 s: quiet pause with strong 6-11 kHz hiss.
    audio = np.zeros(n, dtype=np.float64)
    audio[: 2 * sr] = _synthetic_speech(2.0, sr=sr, amplitude=0.25)

    noise = rng.standard_normal(2 * sr)
    spec = np.fft.rfft(noise)
    freqs = np.fft.rfftfreq(noise.size, d=1.0 / sr)
    spec[(freqs < 5500.0) | (freqs > 11_000.0)] = 0.0
    hf_hiss = np.fft.irfft(spec, n=noise.size)
    hf_hiss = 0.05 * hf_hiss / max(float(np.std(hf_hiss)), 1e-9)
    audio[2 * sr :] = hf_hiss
    wav = _write_wav(tmp_path / "hiss.wav", audio, sr=sr)

    spans = build_defect_timeline(wav)
    hiss_spans = [s for s in spans if s["kind"] == "hiss"]
    assert len(hiss_spans) >= 1
    assert hiss_spans[0]["start_s"] >= 1.75
    assert hiss_spans[0]["end_s"] >= 3.5


def test_defect_timeline_detects_level_drop(tmp_path: Path) -> None:
    sr = 48_000
    audio = _synthetic_speech(5.0, sr=sr, amplitude=0.30)
    # Drop level by ~16 dB (factor 0.16) from 2.0 s to 3.5 s.
    audio[int(2.0 * sr) : int(3.5 * sr)] *= 0.16
    wav = _write_wav(tmp_path / "level_drop.wav", audio, sr=sr)

    spans = build_defect_timeline(wav)
    drop_spans = [s for s in spans if s["kind"] == "level_drop"]
    assert len(drop_spans) == 1
    assert 1.75 <= drop_spans[0]["start_s"] <= 2.25
    assert 3.25 <= drop_spans[0]["end_s"] <= 3.75


def test_defect_timeline_detects_noise_burst_and_respects_max_spans(tmp_path: Path) -> None:
    sr = 48_000
    rng = np.random.default_rng(7)
    audio = _synthetic_speech(4.0, sr=sr, amplitude=0.15)
    # Inject a 0.5 s broadband noise burst from 1.5 s to 2.0 s.
    burst = rng.standard_normal(int(0.5 * sr))
    burst = 0.20 * burst / max(float(np.std(burst)), 1e-9)
    audio[int(1.5 * sr) : int(2.0 * sr)] += burst.astype(np.float32)
    wav = _write_wav(tmp_path / "noise_burst.wav", audio, sr=sr)

    spans = build_defect_timeline(wav)
    burst_spans = [s for s in spans if s["kind"] == "noise_burst"]
    assert len(burst_spans) >= 1
    assert any(1.25 <= s["start_s"] <= 1.75 for s in burst_spans)

    # Verify max_spans cap and include_aadd fail-soft behavior.
    capped = build_defect_timeline(wav, max_spans=1, include_aadd=True)
    assert len(capped) <= 1


# ---------------------------------------------------------------------------
# 3. Receipt validation & symlink/tamper rejection tests
# ---------------------------------------------------------------------------


def test_probe_runtime_valid_receipt_and_partial_aadd(tmp_path: Path) -> None:
    local_root, _cli = _setup_bin_and_local_root(tmp_path, include_gemma=True, include_aadd=True)
    status = probe_audio_listener_runtime(local_root=local_root)
    assert isinstance(status, ListenerRuntimeStatus)
    assert status.available is True
    assert status.gemma_available is True
    assert status.aadd_available is True
    assert status.models == ("gemma-4-e4b", "aadd-v3.1")
    assert str(tmp_path) not in status.reason


def test_probe_runtime_rejects_missing_and_insecure_mode_receipt(tmp_path: Path) -> None:
    empty_root = tmp_path / "empty"
    missing = probe_audio_listener_runtime(local_root=empty_root)
    assert missing.available is False
    assert missing.gemma_available is False
    assert missing.aadd_available is False

    local_root, _ = _setup_bin_and_local_root(tmp_path / "perm")
    receipt = local_root / RECEIPT_FILENAME
    receipt.chmod(0o644)
    insecure = probe_audio_listener_runtime(local_root=local_root)
    assert insecure.available is False
    assert "permissions" in insecure.reason.lower()


def test_probe_runtime_rejects_symlink_receipt_and_symlink_model(tmp_path: Path) -> None:
    # 1. Symlinked receipt
    local_root, _ = _setup_bin_and_local_root(tmp_path / "sym_receipt")
    receipt = local_root / RECEIPT_FILENAME
    target = tmp_path / "real_receipt.json"
    receipt.rename(target)
    receipt.symlink_to(target)
    status = probe_audio_listener_runtime(local_root=local_root)
    assert status.available is False
    assert "symlink" in status.reason.lower()

    # 2. Symlinked model weight file
    local_root2, _ = _setup_bin_and_local_root(tmp_path / "sym_model")
    model_file = local_root2 / "models" / GEMMA_MODEL_RELPATH
    real_model = tmp_path / "real_model.gguf"
    model_file.rename(real_model)
    model_file.symlink_to(real_model)
    status2 = probe_audio_listener_runtime(local_root=local_root2)
    assert status2.available is False
    assert status2.gemma_available is False
    assert status2.aadd_available is True
    assert "symlink" in status2.reason.lower()


def test_probe_runtime_rejects_tampered_size_and_mtime(tmp_path: Path) -> None:
    local_root, _ = _setup_bin_and_local_root(tmp_path / "tamper")
    model_file = local_root / "models" / GEMMA_MODEL_RELPATH
    model_file.write_bytes(b"tampered-different-size-bytes!!")
    status = probe_audio_listener_runtime(local_root=local_root)
    assert status.available is False
    assert status.gemma_available is False
    assert "integrity" in status.reason.lower()

    # Mtime tamper with identical size
    local_root2, _ = _setup_bin_and_local_root(tmp_path / "mtime_tamper")
    model_file2 = local_root2 / "models" / GEMMA_MODEL_RELPATH
    st = model_file2.stat()
    os.utime(model_file2, ns=(st.st_atime_ns, st.st_mtime_ns + 5_000_000))
    status2 = probe_audio_listener_runtime(local_root=local_root2)
    assert status2.available is False
    assert status2.gemma_available is False


def test_probe_runtime_rejects_missing_llama_cli(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    local_root, _ = _setup_bin_and_local_root(tmp_path, with_cli=False)
    monkeypatch.setattr(audio_listener, "_resolve_llama_mtmd_cli", lambda _hint=None: None)
    status = probe_audio_listener_runtime(local_root=local_root)
    assert status.available is False
    assert status.gemma_available is False
    assert status.aadd_available is True
    assert "llama-mtmd-cli" in status.reason


# ---------------------------------------------------------------------------
# 4. listen_to_audio_clip mocked ProcessSupervisor tests
# ---------------------------------------------------------------------------


def test_listen_to_audio_clip_success_and_path_redaction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    local_root, cli_path = _setup_bin_and_local_root(tmp_path)
    wav = _write_wav(tmp_path / "sample.wav", _synthetic_speech(3.0), sr=48_000)

    captured_cmd: list[str] = []
    captured_shell: list[bool] = []
    captured_wav_sr: list[int] = []

    payload = json.dumps(
        {
            "summary": "Clear male speech with faint room tone in /Users/hawzhin/private/test.wav.",
            "sounds_heard": ["speech", "room tone", "speech"],
            "speech_present": True,
            "target_present": True,
            "confidence": 0.88,
        }
    ).encode("utf-8")
    fake_proc = _FakePopen(stdout_bytes=payload, returncode=0)
    fake_sup = _FakeSupervisor(fake_proc)

    def _fake_spawn(command: list[str], **kwargs: Any) -> _FakeSupervisor:
        captured_cmd.extend(command)
        captured_shell.append(bool(kwargs.get("shell", False)))
        audio_arg_idx = command.index("--audio") + 1
        info = sf.info(command[audio_arg_idx])
        captured_wav_sr.append(int(info.samplerate))
        assert info.channels == 1
        return fake_sup

    monkeypatch.setattr(ProcessSupervisor, "spawn", staticmethod(_fake_spawn))

    obs = listen_to_audio_clip(
        wav,
        question="What sounds are in this recording?",
        target_sound="speech",
        region=(0.5, 2.5),
        local_root=local_root,
    )
    assert obs.available is True
    assert obs.status == "model_heard"
    assert obs.model == "gemma-4-e4b"
    assert obs.clip_start_s == pytest.approx(0.5, abs=1e-3)
    assert obs.clip_end_s == pytest.approx(2.5, abs=1e-3)
    assert obs.speech_present is True
    assert obs.target_queried == "speech"
    assert obs.target_present is True
    assert obs.confidence == pytest.approx(0.88, abs=1e-3)
    assert obs.sounds_heard == ("speech", "room tone")
    assert "/Users/" not in obs.summary
    assert "[redacted-path]" in obs.summary
    assert captured_shell == [False]
    assert captured_wav_sr == [16_000]
    assert captured_cmd[0] == str(cli_path)
    assert "-m" in captured_cmd and "--mmproj" in captured_cmd and "--audio" in captured_cmd
    assert "--jinja" in captured_cmd
    assert "-j" in captured_cmd
    assert "--log-disable" not in captured_cmd
    schema_arg = json.loads(captured_cmd[captured_cmd.index("-j") + 1])
    assert set(schema_arg["required"]) == {
        "speech_present",
        "sounds_heard",
        "target_present",
        "confidence",
        "summary",
    }
    assert fake_sup.closed is True


def test_listen_to_audio_clip_absent_event(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    local_root, _ = _setup_bin_and_local_root(tmp_path)
    wav = _write_wav(tmp_path / "voice_only.wav", _synthetic_speech(2.0), sr=48_000)

    payload = json.dumps(
        {
            "summary": "Only spoken dialogue is audible; no flute is heard.",
            "sounds_heard": ["speech"],
            "speech_present": True,
            "target_present": False,
            "confidence": 0.91,
        }
    ).encode("utf-8")
    monkeypatch.setattr(
        ProcessSupervisor,
        "spawn",
        staticmethod(lambda _cmd, **_kw: _FakeSupervisor(_FakePopen(stdout_bytes=payload))),
    )

    obs = listen_to_audio_clip(
        wav,
        question="Is there a flute in this clip?",
        target_sound="flute",
        local_root=local_root,
    )
    assert obs.available is True
    assert obs.status == "model_heard"
    assert obs.target_queried == "flute"
    assert obs.target_present is False
    assert obs.confidence == pytest.approx(0.91, abs=1e-3)


def test_listen_to_audio_clip_malformed_json_fails_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    local_root, _ = _setup_bin_and_local_root(tmp_path)
    wav = _write_wav(tmp_path / "sample.wav", _synthetic_speech(2.0), sr=48_000)

    monkeypatch.setattr(
        ProcessSupervisor,
        "spawn",
        staticmethod(
            lambda _cmd, **_kw: _FakeSupervisor(
                _FakePopen(stdout_bytes=b"Not JSON at all /Users/hawzhin/secret")
            )
        ),
    )

    obs = listen_to_audio_clip(
        wav,
        question="Describe this clip.",
        local_root=local_root,
    )
    assert obs.available is False
    assert obs.status == "error"
    assert obs.reason is not None
    assert "malformed json" in obs.reason.lower()
    assert "/Users/" not in obs.reason


def test_listen_to_audio_clip_timeout_terminates_tree_and_fails_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    local_root, _ = _setup_bin_and_local_root(tmp_path)
    wav = _write_wav(tmp_path / "sample.wav", _synthetic_speech(2.0), sr=48_000)

    fake_sup = _FakeSupervisor(_FakePopen(hang=True))
    monkeypatch.setattr(
        ProcessSupervisor,
        "spawn",
        staticmethod(lambda _cmd, **_kw: fake_sup),
    )

    obs = listen_to_audio_clip(
        wav,
        question="Describe this clip.",
        timeout_s=0.08,
        local_root=local_root,
    )
    assert obs.available is False
    assert obs.status == "error"
    assert obs.reason is not None and "timed out" in obs.reason.lower()
    assert fake_sup.terminated is True
    assert fake_sup.closed is True


def test_listen_to_audio_clip_unavailable_without_receipt(tmp_path: Path) -> None:
    wav = _write_wav(tmp_path / "sample.wav", _synthetic_speech(1.5), sr=48_000)
    obs = listen_to_audio_clip(
        wav,
        question="What is in this audio?",
        local_root=tmp_path / "missing-local-ai",
    )
    assert obs.available is False
    assert obs.status == "unavailable"
    assert obs.reason is not None
    assert str(tmp_path) not in obs.reason


def test_listen_to_audio_clip_long_file_selects_bounded_high_activity_slice(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    local_root, _ = _setup_bin_and_local_root(tmp_path)
    sr = 16_000
    # 10 s clip: quiet first 4 s, loud speech at 5-8 s, max_clip_s=3.0 s.
    audio = np.zeros(10 * sr, dtype=np.float32)
    audio[5 * sr : 8 * sr] = _synthetic_speech(3.0, sr=sr, amplitude=0.4)
    wav = _write_wav(tmp_path / "long.wav", audio, sr=sr)

    payload = json.dumps(
        {
            "summary": "Spoken dialogue in the active section.",
            "sounds_heard": ["speech"],
            "speech_present": True,
            "target_present": None,
            "confidence": 0.85,
        }
    ).encode("utf-8")
    monkeypatch.setattr(
        ProcessSupervisor,
        "spawn",
        staticmethod(lambda _cmd, **_kw: _FakeSupervisor(_FakePopen(stdout_bytes=payload))),
    )

    obs = listen_to_audio_clip(
        wav,
        question="What happens during the loudest part?",
        max_clip_s=3.0,
        local_root=local_root,
    )
    assert obs.available is True
    assert obs.clip_end_s - obs.clip_start_s <= 3.01
    assert 4.5 <= obs.clip_start_s <= 5.5


# ---------------------------------------------------------------------------
# 5. setup_audio_listener_models.py --verify-only CLI tests
# ---------------------------------------------------------------------------


def test_setup_verify_only_writes_mode_0600_receipt_that_passes_probe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    local_root = tmp_path / ".local-ai"
    gemma_dir = local_root / "models" / "gemma-4-e4b"
    aadd_dir = local_root / "models" / "aadd"
    gemma_dir.mkdir(parents=True)
    aadd_dir.mkdir(parents=True)

    model_payload = b"fake-gemma-model-bytes"
    mmproj_payload = b"fake-gemma-mmproj-bytes"
    aadd_payload = b"fake-aadd-checkpoint-bytes"
    (gemma_dir / GEMMA_MODEL_FILENAME).write_bytes(model_payload)
    (gemma_dir / GEMMA_MMPROJ_FILENAME).write_bytes(mmproj_payload)
    (aadd_dir / AADD_FILENAME).write_bytes(aadd_payload)
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    cli = _create_fake_cli(bin_dir)

    # First verify that unpinned fake bytes fail closed against real pinned digests.
    rc_mismatch = setup_audio_listener_models.main(
        [
            "--verify-only",
            "--local-root",
            str(local_root),
            "--llama-mtmd-cli",
            str(cli),
        ]
    )
    assert rc_mismatch != 0
    assert not (local_root / RECEIPT_FILENAME).exists()

    # Now pin the test fixture digests and verify end-to-end receipt creation + probe.
    model_sha = hashlib.sha256(model_payload).hexdigest()
    mmproj_sha = hashlib.sha256(mmproj_payload).hexdigest()
    aadd_sha = hashlib.sha256(aadd_payload).hexdigest()
    patched_specs = (
        setup_audio_listener_models.PinnedAssetSpec(
            family="gemma_4_e4b",
            slot="model",
            repo=GEMMA_REPO,
            revision=GEMMA_REVISION,
            filename=GEMMA_MODEL_FILENAME,
            relpath=GEMMA_MODEL_RELPATH,
            max_bytes=1024,
            expected_bytes=len(model_payload),
            expected_sha256=model_sha,
        ),
        setup_audio_listener_models.PinnedAssetSpec(
            family="gemma_4_e4b",
            slot="mmproj",
            repo=GEMMA_REPO,
            revision=GEMMA_REVISION,
            filename=GEMMA_MMPROJ_FILENAME,
            relpath=GEMMA_MMPROJ_RELPATH,
            max_bytes=1024,
            expected_bytes=len(mmproj_payload),
            expected_sha256=mmproj_sha,
        ),
        setup_audio_listener_models.PinnedAssetSpec(
            family="aadd",
            slot="checkpoint",
            repo=AADD_REPO,
            revision=AADD_REVISION,
            filename=AADD_FILENAME,
            relpath=AADD_RELPATH,
            max_bytes=1024,
            expected_bytes=len(aadd_payload),
            expected_sha256=aadd_sha,
        ),
    )
    monkeypatch.setattr(setup_audio_listener_models, "PINNED_ASSETS", patched_specs)
    monkeypatch.setattr(audio_listener, "GEMMA_MODEL_SHA256", model_sha)
    monkeypatch.setattr(audio_listener, "GEMMA_MMPROJ_SHA256", mmproj_sha)
    monkeypatch.setattr(audio_listener, "AADD_SHA256", aadd_sha)

    rc = setup_audio_listener_models.main(
        [
            "--verify-only",
            "--local-root",
            str(local_root),
            "--llama-mtmd-cli",
            str(cli),
        ]
    )
    assert rc == 0

    receipt_path = local_root / RECEIPT_FILENAME
    assert receipt_path.is_file()
    if os.name == "posix":
        assert stat.S_IMODE(receipt_path.stat().st_mode) == 0o600

    status = probe_audio_listener_runtime(local_root=local_root)
    assert status.available is True
    assert status.gemma_available is True
    assert status.aadd_available is True
    assert status.models == ("gemma-4-e4b", "aadd-v3.1")


def test_probe_runtime_rejects_unpinned_sha256_in_receipt(tmp_path: Path) -> None:
    local_root, _ = _setup_bin_and_local_root(tmp_path)
    receipt_path = local_root / RECEIPT_FILENAME
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    receipt["gemma_4_e4b"]["model"]["sha256"] = "0" * 64
    receipt_path.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    receipt_path.chmod(0o600)

    status = probe_audio_listener_runtime(local_root=local_root)
    assert status.available is False
    assert status.gemma_available is False
    assert status.aadd_available is True
    assert "pinned" in status.reason.lower()


def test_setup_verify_only_rejects_symlinked_weights(tmp_path: Path) -> None:
    local_root = tmp_path / ".local-ai"
    aadd_dir = local_root / "models" / "aadd"
    aadd_dir.mkdir(parents=True)
    outside = tmp_path / "outside.pt"
    outside.write_bytes(b"outside-bytes")
    (aadd_dir / AADD_FILENAME).symlink_to(outside)

    rc = setup_audio_listener_models.main(["--verify-only", "--local-root", str(local_root)])
    assert rc != 0
    assert not (local_root / RECEIPT_FILENAME).exists()


def test_setup_download_url_validation_rejects_http_and_unapproved_hosts() -> None:
    setup_audio_listener_models._validate_download_url(
        f"https://huggingface.co/{GEMMA_REPO}/resolve/{GEMMA_REVISION}/{GEMMA_MODEL_FILENAME}"
    )
    with pytest.raises(ValueError, match="non-HTTPS"):
        setup_audio_listener_models._validate_download_url("http://huggingface.co/model.gguf")
    with pytest.raises(ValueError, match="unapproved host"):
        setup_audio_listener_models._validate_download_url("https://evil.example.com/model.gguf")


def test_defect_timeline_ignores_pure_hf_tone_as_hiss_and_detects_60hz_hum(tmp_path: Path) -> None:
    sr = 48_000
    t = np.arange(3 * sr, dtype=np.float64) / sr
    # Pure 7 kHz whistle is tonal, not broadband hiss.
    whistle = 0.08 * np.sin(2.0 * np.pi * 7000.0 * t)
    wav_tone = _write_wav(tmp_path / "tone7k.wav", whistle, sr=sr)
    tone_spans = build_defect_timeline(wav_tone)
    assert not any(s["kind"] == "hiss" for s in tone_spans)

    # 60 Hz mains hum is detected with 60 Hz label.
    hum60 = _synthetic_speech(3.0, sr=sr, amplitude=0.15).astype(np.float64) + 0.08 * np.sin(
        2.0 * np.pi * 60.0 * t
    )
    wav_hum60 = _write_wav(tmp_path / "hum60.wav", hum60, sr=sr)
    hum_spans = [s for s in build_defect_timeline(wav_hum60) if s["kind"] == "hum"]
    assert len(hum_spans) >= 1
    assert "60 Hz" in hum_spans[0]["summary"]


def test_listen_to_audio_clip_parses_fenced_json_and_handles_nonzero_exit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    local_root, _ = _setup_bin_and_local_root(tmp_path)
    wav = _write_wav(tmp_path / "sample.wav", _synthetic_speech(2.0), sr=48_000)

    fenced = (
        b"Here is the analysis:\n```json\n"
        + json.dumps(
            {
                "summary": "Brief spoken phrase.",
                "sounds_heard": ["speech"],
                "speech_present": True,
                "target_present": None,
                "confidence": 0.77,
            }
        ).encode("utf-8")
        + b"\n```\n"
    )
    monkeypatch.setattr(
        ProcessSupervisor,
        "spawn",
        staticmethod(lambda _cmd, **_kw: _FakeSupervisor(_FakePopen(stdout_bytes=fenced))),
    )
    obs = listen_to_audio_clip(wav, question="Summarize the clip.", local_root=local_root)
    assert obs.available is True
    assert obs.status == "model_heard"
    assert obs.summary == "Brief spoken phrase."

    monkeypatch.setattr(
        ProcessSupervisor,
        "spawn",
        staticmethod(
            lambda _cmd, **_kw: _FakeSupervisor(
                _FakePopen(stdout_bytes=b"", stderr_bytes=b"error /Users/secret", returncode=1)
            )
        ),
    )
    failed = listen_to_audio_clip(wav, question="Summarize the clip.", local_root=local_root)
    assert failed.available is False
    assert failed.status == "error"
    assert failed.reason is not None and "/Users/" not in failed.reason


def test_selected_hiss_passage_can_start_late_in_a_sustained_noise(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from hawavoclean import auto_voice

    sr = 24_000
    noise = np.random.default_rng(17).normal(0, 0.012, sr * 13)
    wav = _write_wav(tmp_path / "steady-hiss.wav", noise, sr=sr)
    silent = {"available": True, "channels": [{"high_activity_seconds": 0}]}
    monkeypatch.setattr(auto_voice, "analyze_speech_activity", lambda *_: silent)
    region = {"start_s": 10.0, "end_s": 12.0}
    result = audio_listener.find_hiss_pause(wav, region)
    assert result is not None
    assert 10 <= result["start_s"] < result["end_s"] <= 12
    monkeypatch.setattr(
        auto_voice,
        "analyze_speech_activity",
        lambda *_: {"available": True, "channels": [{"high_activity_seconds": 0.6}]},
    )
    assert audio_listener.find_hiss_pause(wav, region) is None
