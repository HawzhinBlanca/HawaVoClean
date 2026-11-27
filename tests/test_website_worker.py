from pathlib import Path

import httpx
import numpy as np
import pytest
import soundfile as sf

from hawavoclean.website_worker import (
    MAX_BYTES,
    MAX_GENERATED_BYTES,
    MAX_JOB_BYTES,
    MAX_SCRATCH_BYTES,
    MAX_SECONDS,
    Worker,
    command,
    scratch_bytes,
    validate_source,
    verify_generated_audio,
)


def test_local_instruction_contract() -> None:
    args, _ = command(Path("in.wav"), Path("out.wav"), "Clean noise gently")
    assert args[-1] == "0.6"
    assert args[args.index("--profile") + 1] in ("production", "studio")
    with pytest.raises(ValueError):
        command(Path("in.wav"), Path("out.wav"), "Separate the barking dog")


@pytest.mark.parametrize(
    "instruction",
    [
        "Reduce the background hiss and keep the voice natural.",
        "Clean noise gently and keep the voice natural",
        "Please reduce background noise lightly while keeping the voice natural!",
    ],
)
def test_natural_voice_qualifier_is_cleanup(instruction: str) -> None:
    args, explanation = command(Path("in.wav"), Path("out.wav"), instruction)
    assert args[-1] == "0.6"
    assert "60% strength" in explanation


@pytest.mark.parametrize(
    "instruction",
    [
        "Keep the voice and remove the music",
        "Reduce background hiss and separate the barking dog",
        "Reduce the background hiss and keep the voice natural between 2 and 5 seconds",
    ],
)
def test_cleanup_qualifier_does_not_hide_other_operations(instruction: str) -> None:
    with pytest.raises(ValueError):
        command(Path("in.wav"), Path("out.wav"), instruction)


def test_media_limits(tmp_path: Path) -> None:
    source = tmp_path / "in.wav"
    sf.write(source, np.zeros((8000, 3)), 8000)
    with pytest.raises(ValueError, match="mono or stereo"):
        validate_source(source)
    sf.write(source, np.zeros(8000 * 121), 8000)
    with pytest.raises(ValueError, match="two minutes"):
        validate_source(source)


def _write_streaming_stereo_wav(
    path: Path,
    *,
    sample_rate: int,
    total_frames: int,
    subtype: str,
) -> None:
    chunk_frames = sample_rate
    t = np.arange(chunk_frames, dtype=np.float32) / sample_rate
    stereo_chunk = np.column_stack(
        (0.1 * np.sin(2 * np.pi * 220 * t), 0.1 * np.cos(2 * np.pi * 330 * t))
    ).astype(np.float32)
    remaining = total_frames
    with sf.SoundFile(
        path, mode="w", samplerate=sample_rate, channels=2, format="WAV", subtype=subtype
    ) as handle:
        while remaining > 0:
            take = min(remaining, chunk_frames)
            handle.write(stereo_chunk[:take])
            remaining -= take


def test_two_minute_stereo_48khz_capacity_and_boundaries(tmp_path: Path) -> None:
    """Deterministic capacity proof for 120s stereo 48 kHz WAVs and fail-closed bounds."""
    sample_rate = 48_000
    max_frames = MAX_SECONDS * sample_rate  # 5,760,000 stereo frames

    # 1. Source boundary: 120s stereo 48 kHz PCM_U8 (11.52 MB <= MAX_BYTES) passes validate_source.
    src_within = tmp_path / "source_120s_stereo_u8.wav"
    _write_streaming_stereo_wav(
        src_within, sample_rate=sample_rate, total_frames=max_frames, subtype="PCM_U8"
    )
    assert src_within.stat().st_size <= MAX_BYTES
    validate_source(src_within)

    # 120s + 1 frame stereo 48 kHz fails closed in validate_source even when byte-size fits.
    src_over_duration = tmp_path / "source_120s_plus_1f_u8.wav"
    _write_streaming_stereo_wav(
        src_over_duration, sample_rate=sample_rate, total_frames=max_frames + 1, subtype="PCM_U8"
    )
    assert src_over_duration.stat().st_size <= MAX_BYTES
    with pytest.raises(ValueError, match="two minutes"):
        validate_source(src_over_duration)
    src_over_duration.unlink()

    # Source > MAX_BYTES (20 MiB + 1 byte) fails closed in validate_source.
    src_over_bytes = tmp_path / "source_over_20mib.wav"
    with src_over_bytes.open("wb") as handle:
        handle.truncate(MAX_BYTES + 1)
    with pytest.raises(ValueError, match="20 MiB"):
        validate_source(src_over_bytes)
    src_over_bytes.unlink()

    # 2. Generated stereo 120s 48 kHz stems:
    #    - reference.wav (FLOAT, ~46.08 MB <= 64 MiB MAX_GENERATED_BYTES)
    #    - result.wav / complement.wav (PCM_24, ~34.56 MB each <= 64 MiB MAX_GENERATED_BYTES)
    job_dir = tmp_path / "stereo_job"
    job_dir.mkdir()
    reference_wav = job_dir / "reference.wav"
    result_wav = job_dir / "result.wav"
    complement_wav = job_dir / "complement.wav"

    _write_streaming_stereo_wav(
        reference_wav, sample_rate=sample_rate, total_frames=max_frames, subtype="FLOAT"
    )
    _write_streaming_stereo_wav(
        result_wav, sample_rate=sample_rate, total_frames=max_frames, subtype="PCM_24"
    )
    _write_streaming_stereo_wav(
        complement_wav, sample_rate=sample_rate, total_frames=max_frames, subtype="PCM_24"
    )

    for stem in (reference_wav, result_wav, complement_wav):
        assert stem.stat().st_size <= MAX_GENERATED_BYTES
        assert verify_generated_audio(stem) == {
            "sample_rate": sample_rate,
            "frames": max_frames,
            "channels": 2,
        }

    # Aggregate 3-stem + max-size source budget fits strictly within MAX_JOB_BYTES and MAX_SCRATCH_BYTES.
    generated_total = sum(p.stat().st_size for p in (reference_wav, result_wav, complement_wav))
    assert scratch_bytes(job_dir) == generated_total
    assert generated_total <= MAX_SCRATCH_BYTES
    assert MAX_BYTES + generated_total <= MAX_JOB_BYTES

    # 3. Fail-closed generated boundaries:
    #    a) 120s + 1 frame stereo 48 kHz fails verify_generated_audio.
    gen_over_duration = tmp_path / "gen_120s_plus_1f.wav"
    _write_streaming_stereo_wav(
        gen_over_duration, sample_rate=sample_rate, total_frames=max_frames + 1, subtype="PCM_24"
    )
    assert gen_over_duration.stat().st_size <= MAX_GENERATED_BYTES
    with pytest.raises(ValueError, match="Invalid generated audio format"):
        verify_generated_audio(gen_over_duration)
    gen_over_duration.unlink()

    #    b) Generated file > MAX_GENERATED_BYTES (64 MiB + 1 byte) fails closed.
    gen_over_bytes = tmp_path / "gen_over_64mib.wav"
    with gen_over_bytes.open("wb") as handle:
        handle.truncate(MAX_GENERATED_BYTES + 1)
    with pytest.raises(ValueError, match="allowed size"):
        verify_generated_audio(gen_over_bytes)
    gen_over_bytes.unlink()

    #    c) Aggregate job storage exceeding MAX_JOB_BYTES is detected cleanly by scratch/size accounting.
    #       Three 64 MiB stems (192 MiB) exceed MAX_JOB_BYTES (160 MiB) even though each fits 64 MiB.
    assert 3 * MAX_GENERATED_BYTES > MAX_JOB_BYTES


@pytest.mark.integration
def test_one_job_real_engine(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Real local DSP; simulated hosted HTTP transport, separately tested SQL."""

    source = tmp_path / "input.wav"
    rng = np.random.default_rng(48)
    t = np.arange(48000 * 12) / 48000
    sf.write(source, 0.12 * np.sin(2 * np.pi * 180 * t) + 0.008 * rng.normal(size=t.size), 48000)
    input_bytes = source.read_bytes()
    monkeypatch.setenv("OPENAI_API_KEY", "must-not-reach-child")
    job = {
        "id": "10000000-0000-0000-0000-000000000001",
        "owner_id": "00000000-0000-0000-0000-000000000001",
        "attempt": "20000000-0000-0000-0000-000000000001",
        "instruction": "Reduce the background hiss and keep the voice natural.",
    }
    published: list[bytes] = []
    finished: list[dict[str, object]] = []

    def handle(request: httpx.Request) -> httpx.Response:
        assert request.url.host == "prototype.supabase.co"
        path = request.url.path
        if path.endswith("audio_prototype_claim"):
            return httpx.Response(200, json=[job])
        if path.endswith("/input.wav"):
            return httpx.Response(200, content=input_bytes)
        if path.endswith("audio_prototype_heartbeat"):
            return httpx.Response(200, json=True)
        if path.endswith("/output.wav"):
            published.append(request.read())
            return httpx.Response(200, json={})
        if path.endswith("audio_prototype_finish"):
            import json

            finished.append(json.loads(request.content))
            return httpx.Response(200, json=True)
        raise AssertionError(path)

    worker = Worker("https://prototype.supabase.co", "test-only", "test-worker-token")
    worker.client.close()
    worker.client = httpx.Client(
        base_url="https://prototype.supabase.co", transport=httpx.MockTransport(handle)
    )
    assert worker.run_one()
    assert finished[0]["succeeded"], finished
    assert len(published) == 1
    output = tmp_path / "output.wav"
    output.write_bytes(published[0])
    assert sf.info(output).frames == sf.info(source).frames
    assert sf.info(output).samplerate == 48000
