"""Tests for 2 GB / 2-hour long-form web audio cleanup, hi-res decode, TUS upload, and separation cap."""

from __future__ import annotations

import json
import subprocess
from collections.abc import Callable
from pathlib import Path
from threading import Barrier
from types import SimpleNamespace

import httpx
import numpy as np
import pytest
import soundfile as sf

from hawavoclean import auto_clean, pipeline, website_edit, website_worker
from hawavoclean.finishing.truepeak import EDGE, true_peak_linear
from hawavoclean.paths import ffmpeg_bin_path


def _write_long_speech_wav(path: Path, *, sr: int, seconds: int, channels: int = 1) -> None:
    rng = np.random.default_rng(7)
    sec_frames = sr
    t = np.arange(sec_frames, dtype=np.float32) / sr
    voice = 0.14 * np.sin(2 * np.pi * 210 * t) + 0.07 * np.sin(2 * np.pi * 420 * t)
    noise = 0.015 * rng.normal(size=sec_frames).astype(np.float32)
    mono = (voice + noise).astype(np.float32)
    block = mono[:, np.newaxis] if channels == 1 else np.column_stack((mono, mono))
    with sf.SoundFile(
        path, mode="w", samplerate=sr, channels=channels, format="WAV", subtype="PCM_16"
    ) as handle:
        for _ in range(seconds):
            handle.write(block)


@pytest.mark.parametrize("chunk_frames", [EDGE // 2, 2 * EDGE, 262_144])
def test_streaming_peak_covers_every_chunk_boundary(tmp_path: Path, chunk_frames: int) -> None:
    path = tmp_path / "boundary-peak.wav"
    signal = np.zeros((2, max(8 * EDGE, 4 * chunk_frames) + 17), dtype=np.float32)
    signal[1, 2 * chunk_frames - 5 : 2 * chunk_frames - 2] = [0.89, 0.89, -0.89]
    signal[0, -1] = 0.25
    sf.write(path, signal.T, 44_100, subtype="FLOAT")

    expected = 20 * np.log10(true_peak_linear(signal))
    assert expected > -1.0
    full = auto_clean._measure_file_streaming(path, chunk_frames=chunk_frames)
    peak_only = auto_clean._measure_file_streaming(
        path, chunk_frames=chunk_frames, measure_loudness=False
    )
    assert full["true_peak_dbtp"] == pytest.approx(expected, abs=1e-6)
    assert peak_only == {"lufs": None, "true_peak_dbtp": full["true_peak_dbtp"]}


def test_peak_only_scan_preserves_quiet_clip_fallback_and_rejects_non_finite_samples(
    tmp_path: Path,
) -> None:
    path = tmp_path / "quiet.wav"
    samples = np.full(200, 1e-6, dtype=np.float32)
    sf.write(path, samples, 8000, subtype="FLOAT")
    full = auto_clean._measure_file_streaming(path)
    assert (
        auto_clean._measure_file_streaming(path, measure_loudness=False)["true_peak_dbtp"]
        == full["true_peak_dbtp"]
    )
    invalid = np.full(4000, np.nan, dtype=np.float32)
    sf.write(path, invalid, 8000, subtype="FLOAT")
    with pytest.raises(ValueError, match="invalid samples"):
        auto_clean._measure_file_streaming(path, measure_loudness=False)


def test_long_form_over_120s_streams_cleanly_in_auto_clean(tmp_path: Path) -> None:
    """Recordings > 120s run via the O(1)-RAM long-form streaming path with exact timeline fidelity."""
    source = tmp_path / "long_130s.wav"
    _write_long_speech_wav(source, sr=16_000, seconds=130, channels=1)

    out_dir = tmp_path / "out"
    manifest = auto_clean.run_auto_clean(
        source,
        out_dir,
        delivery="natural",
        manual_plan={"profile": "production", "strength": 0.6},
        timeout_s=300,
    )

    assert manifest["version"] == 1
    assert manifest["outcome"] == "processed"
    assert manifest["sample_rate"] == 16_000
    assert manifest["frames"] == 130 * 16_000
    assert manifest["channels"] == 1
    assert manifest["reference"] == "reference.wav"
    assert manifest["result"] == "result.wav"

    summary = json.loads((out_dir / "summary.json").read_text())
    assert summary["analysis"]["streaming_long_form"] is True
    assert summary["selectedCandidate"] == "production"

    ref_info = website_worker.verify_generated_audio(out_dir / "reference.wav")
    res_info = website_worker.verify_generated_audio(out_dir / "result.wav")
    assert ref_info == res_info == {"sample_rate": 16_000, "frames": 130 * 16_000, "channels": 1}
    website_worker.verify_edit_reference(source, out_dir / "reference.wav", lambda: None)

    measured = auto_clean._measure_file_streaming(out_dir / "result.wav")
    assert measured["true_peak_dbtp"] is not None
    assert measured["true_peak_dbtp"] <= -1.0 + 1e-6


def test_streaming_render_rejects_projected_deadline_overrun(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Two 20-second blocks took four seconds. At that rate the 100-second
    # file cannot finish within the eight-second render budget.
    timestamps = iter((0.0, 0.0, 2.0, 4.0))
    monkeypatch.setattr(pipeline, "time", SimpleNamespace(monotonic=lambda: next(timestamps)))
    source = np.ones((1, 1000), dtype=np.float32)
    destination = np.memmap(
        tmp_path / "render.f32", dtype=np.float32, mode="w+", shape=source.shape
    )
    engine = SimpleNamespace(render_route_audio=lambda _, audio, *_a, **_kw: (audio, None))

    result = pipeline._render_smart_safe_streaming(
        engine=engine,
        route_name="studio_pro",
        source_2d=source,
        source_sr=10,
        target_sr=10,
        dst=destination,
        stereo_mode=None,
        speaker_id=None,
        allow_research_restore=False,
        render_deadline=8.0,
    )

    assert result == pipeline._STREAM_RENDER_BUDGET_EXCEEDED
    assert np.all(destination[:, :390] == 1.0)
    assert np.count_nonzero(destination[:, 390:]) == 0


def test_hires_96khz_and_flac_inputs_are_accepted(tmp_path: Path) -> None:
    """96 kHz WAV resamples cleanly to 48 kHz and FLAC inputs decode without error."""
    hires = tmp_path / "hires_96k.wav"
    t = np.arange(96_000 * 3, dtype=np.float32) / 96_000
    sf.write(hires, 0.12 * np.sin(2 * np.pi * 240 * t), 96_000, subtype="PCM_24")

    out_hires = tmp_path / "out_hires"
    manifest = auto_clean.run_auto_clean(
        hires,
        out_hires,
        delivery="natural",
        manual_plan={"profile": "production", "strength": 0.5},
        timeout_s=120,
    )
    assert manifest["sample_rate"] == 48_000
    assert manifest["frames"] == 48_000 * 3
    website_worker.verify_edit_reference(hires, out_hires / "reference.wav", lambda: None)

    ffmpeg = ffmpeg_bin_path()
    if ffmpeg:
        flac_src = tmp_path / "clip.flac"
        wav_src = tmp_path / "clip_src.wav"
        t48 = np.arange(48_000 * 2, dtype=np.float32) / 48_000
        sf.write(wav_src, 0.12 * np.sin(2 * np.pi * 220 * t48), 48_000, subtype="PCM_16")
        subprocess.run(
            [ffmpeg, "-v", "error", "-y", "-i", str(wav_src), "-c:a", "flac", str(flac_src)],
            check=True,
        )
        out_flac = tmp_path / "out_flac"
        flac_manifest = auto_clean.run_auto_clean(
            flac_src,
            out_flac,
            delivery="natural",
            manual_plan={"profile": "production", "strength": 0.5},
            timeout_s=120,
        )
        assert flac_manifest["sample_rate"] == 48_000
        assert flac_manifest["frames"] == 48_000 * 2


def test_long_form_separation_returns_clear_clarification_without_loading_sam(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Asking for SAM-Audio separation on a > 3 minute clip returns clean guidance instead of OOM."""
    source = tmp_path / "over_3min.wav"
    _write_long_speech_wav(source, sr=8_000, seconds=185, channels=1)

    called_separate = False

    def _forbidden_separate(*_args: object, **_kwargs: object) -> dict[str, object]:
        nonlocal called_separate
        called_separate = True
        raise AssertionError("separate_audio must not run on >3min clips")

    monkeypatch.setattr(website_edit, "separate_audio", _forbidden_separate)
    monkeypatch.setattr(
        website_edit,
        "_profile",
        lambda: {"model_size": "large", "device": "mps", "quality": "high", "seed": 0},
    )
    monkeypatch.setattr(website_edit, "_unload_chat", lambda _check: None)
    monkeypatch.setattr(
        website_edit,
        "resolve_plan",
        lambda *_a, **_kw: website_edit.EditPlan(
            operation="extract",
            target="flute",
            cleanup_profile=None,
            strength=1.0,
            provider="rules",
            explanation="Keep flute.",
            fallback_reason=None,
        ),
    )

    out_dir = tmp_path / "sep_out"
    result = website_edit.run_website_edit(
        source,
        out_dir,
        instruction="Keep only the flute",
        timeout_s=60,
    )
    assert called_separate is False
    assert result["outcome"] == "needs_clarification"
    assert result["needs_clarification"] is True
    assert "3 minutes" in result["question"]
    assert "2 hours" in result["question"]


def test_worker_tus_resumable_upload_chunks_recovers_and_rejects_untrusted_origin(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Files > TUS_THRESHOLD_BYTES stream via TUS POST+PATCH, recover after 503 via HEAD, and block hostile origins."""
    monkeypatch.setattr(website_worker, "TUS_THRESHOLD_BYTES", 1024)
    monkeypatch.setattr(website_worker, "TUS_CHUNK_BYTES", 1024)

    payload = bytes(range(256)) * 12  # 3072 bytes = 3 TUS chunks
    artifact = tmp_path / "result.wav"
    artifact.write_bytes(payload)

    received = bytearray()
    injected_503 = False
    heartbeats = 0

    def handle(request: httpx.Request) -> httpx.Response:
        nonlocal injected_503
        if request.method == "POST" and request.url.path == "/storage/v1/upload/resumable":
            assert request.url.host == "prototype.storage.supabase.co"
            assert request.headers["Tus-Resumable"] == "1.0.0"
            assert request.headers["Upload-Length"] == str(len(payload))
            assert request.headers["x-upsert"] == "false"
            return httpx.Response(
                201,
                headers={
                    "Location": "https://prototype.supabase.co/storage/v1/upload/resumable/tus-1"
                },
            )
        if request.method == "PATCH" and request.url.path == "/storage/v1/upload/resumable/tus-1":
            offset = int(request.headers["Upload-Offset"])
            assert offset == len(received)
            if offset == 1024 and not injected_503:
                injected_503 = True
                return httpx.Response(503)
            chunk = request.read()
            received.extend(chunk)
            return httpx.Response(204, headers={"Upload-Offset": str(len(received))})
        if request.method == "HEAD" and request.url.path == "/storage/v1/upload/resumable/tus-1":
            return httpx.Response(200, headers={"Upload-Offset": str(len(received))})
        raise AssertionError(f"Unexpected request: {request.method} {request.url}")

    worker = website_worker.Worker("https://prototype.supabase.co", "test-only", "worker-secret")
    worker.client.close()
    worker.client = httpx.Client(
        base_url="https://prototype.supabase.co",
        transport=httpx.MockTransport(handle),
    )

    def _beat() -> None:
        nonlocal heartbeats
        heartbeats += 1

    worker._upload_storage_object(
        "audio-generated", "u/j/a/result.wav", artifact, deadline=1e18, heartbeat=_beat
    )
    assert bytes(received) == payload
    assert injected_503 is True
    assert heartbeats >= 4

    # Hostile redirect origin in TUS Location must fail closed without sending chunks.
    def hostile_handle(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(201, headers={"Location": "https://evil.example/upload/1"})

    worker.client.close()
    worker.client = httpx.Client(
        base_url="https://prototype.supabase.co",
        transport=httpx.MockTransport(hostile_handle),
    )
    with pytest.raises(ValueError, match="untrusted origin"):
        worker._upload_storage_object(
            "audio-generated", "u/j/a/result.wav", artifact, deadline=1e18, heartbeat=_beat
        )


def test_publication_sends_independent_large_wavs_together(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    both_started = Barrier(2, timeout=3)
    finished: list[str] = []
    heartbeats: list[bool] = []
    artifacts = {
        name: {"path": f"u/j/a/{name}", "bytes": 10_000_000}
        for name in ("reference.wav", "result.wav")
    }

    def upload(
        _bucket: str, _key: str, path: Path, _deadline: float, check: Callable[[], None]
    ) -> None:
        check()
        both_started.wait()
        check()
        finished.append(path.name)

    worker = website_worker.Worker("https://prototype.supabase.co", "test-only", "worker-secret")
    with worker.client:
        monkeypatch.setattr(worker, "_upload_storage_object", upload)
        worker._publish_storage_artifacts(
            tmp_path, artifacts, 1e18, lambda: heartbeats.append(True)
        )
    assert sorted(finished) == sorted(artifacts)
    assert heartbeats == [True]


def test_verification_heartbeat_is_paced_but_local_deadline_is_always_checked(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = iter((1.0, 1.0, 1.1, 2.9, 3.1, 3.1, 4.0))
    monkeypatch.setattr(website_worker, "time", SimpleNamespace(monotonic=lambda: next(clock)))
    heartbeats: list[bool] = []
    guard = website_worker._paced_job_check(lambda: heartbeats.append(True), 4.0)

    for _ in range(4):
        guard()

    assert len(heartbeats) == 2
    with pytest.raises(ValueError, match="Processing time limit reached"):
        guard()


@pytest.mark.parametrize(
    ("seconds", "channels", "source_bytes", "expected"),
    [
        (5554, 2, 196_836_478, "PCM_24"),
        (6600, 2, 2_000_000_000, "PCM_16"),
        (7200, 2, 2_000_000_000, "PCM_16"),
        (7200, 1, 2_000_000_000, "PCM_24"),
    ],
)
def test_long_web_job_reserves_room_for_both_downloads(
    seconds: int, channels: int, source_bytes: int, expected: str
) -> None:
    frames = seconds * 48_000
    budget = auto_clean._long_form_artifact_budget(source_bytes)
    subtype = auto_clean._choose_long_form_wav_subtype(frames, channels, budget)
    assert subtype == expected
    wav_bytes = frames * channels * (3 if subtype == "PCM_24" else 2) + 4096
    assert wav_bytes <= auto_clean.MAX_ARTIFACT_BYTES
    assert source_bytes + wav_bytes * 2 + 65536 + 8192 <= website_worker.MAX_JOB_BYTES
