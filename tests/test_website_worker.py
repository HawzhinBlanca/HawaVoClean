from pathlib import Path

import httpx
import numpy as np
import pytest
import soundfile as sf

from hawavoclean.website_worker import Worker, command, validate_source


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
