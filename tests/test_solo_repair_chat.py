from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from hawavoclean import website_edit as edit
from hawavoclean.finishing.solo_speaker_check import one_speaker


@pytest.mark.parametrize(
    "instruction",
    ["Use RE-USE", "Repair this solo voice", "Repair my damaged solo voice using RE-USE"],
)
def test_explicit_solo_request(instruction: str) -> None:
    assert edit.resolve_plan(instruction).cleanup_profile == "reuse"


def test_explicit_range_and_conflict() -> None:
    text = "Use RE-USE from 0:02 to 0:05"
    assert edit.resolve_plan(text).time_range == {"start_s": 2, "end_s": 5}
    with pytest.raises(edit.NeedsClarification):
        edit.resolve_plan(text, time_range={"start_s": 3, "end_s": 5})


@pytest.mark.parametrize(
    "text", ["don't use RE-USE", "use RE-USE on both speakers", "what is RE-USE?"]
)
def test_other_mentions_cannot_enable_repair(text: str) -> None:
    with pytest.raises(edit.NeedsClarification):
        edit.resolve_plan(text)


@pytest.mark.parametrize(
    "classes,expected",
    [
        ([0] * 60, False),
        ([0] * 5 + [1] * 40, True),
        ([1] * 30 + [2] * 20, False),
        ([3] * 40 + [6] * 10, False),
    ],
)
def test_speaker_check(classes: list[int], expected: bool) -> None:
    assert one_speaker(np.eye(7)[classes]) == expected


def test_long_untargeted_request_clarifies_without_result(tmp_path: Path) -> None:
    src = tmp_path / "audio.wav"
    sf.write(src, np.zeros(180000), 16000)
    out = tmp_path / "output"
    result = edit.run_website_edit(src, out, instruction="Use RE-USE")
    assert result["outcome"] == "needs_clarification" and not result["cloud_ai"]
    assert sorted(p.name for p in out.iterdir()) == ["phase.json", "summary.json"]


@pytest.mark.parametrize("gpu_result", ["ok", "error", "truncated", "silence"])
def test_repair_device_and_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, gpu_result: str
) -> None:
    from collections.abc import Callable

    from hawavoclean.finishing import solo_repair as repair

    devices = []
    wet = tmp_path / "wet.wav"
    samples = np.full(16000, 0.25, dtype="float32")

    def render(args: list[str], _check: Callable[[], None]) -> int:
        dev = args[args.index("--device") + 1]
        devices.append(dev)
        assert not wet.exists()
        case = gpu_result if dev == "gpu" else "ok"
        if case == "error":
            wet.write_bytes(b"partial")
            return 1
        data = (
            samples
            if case == "ok"
            else samples[:200]
            if case == "truncated"
            else np.zeros_like(samples)
        )
        sf.write(wet, data, 16000, subtype="FLOAT")
        return 0

    monkeypatch.setattr(repair, "_run", render)
    out, device = repair._render_phrase(tmp_path / "in.wav", wet, 16000, 16000, lambda: None)
    assert devices == (["gpu"] if gpu_result == "ok" else ["gpu", "cpu"])
    assert device == devices[-1] and np.array_equal(out, samples)


def test_cancelled_repair_does_not_retry_cpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from collections.abc import Callable

    from hawavoclean.finishing import solo_repair as repair

    def cancel(args: list[str], _check: Callable[[], None]) -> int:
        assert args[args.index("--device") + 1] == "gpu"
        raise TimeoutError("cancelled")

    monkeypatch.setattr(repair, "_run", cancel)
    with pytest.raises(TimeoutError, match="cancelled"):
        repair._render_phrase(tmp_path / "in.wav", tmp_path / "wet.wav", 16000, 16000, lambda: None)


def test_selective_requires_explicit_full_recording_request() -> None:
    text = "Use selective RE-USE on the full recording. Repair only damaged solo speech and keep the second voice natural"
    assert edit.resolve_plan(text).cleanup_profile == "selective_reuse"
    assert edit.resolve_plan("Use selective RE-USE").provider == "selective_repair_rules"
    for other in ("Don't use selective RE-USE", "Use selective RE-USE on both speakers"):
        with pytest.raises(edit.NeedsClarification):
            edit.resolve_plan(other)
    with pytest.raises(edit.NeedsClarification):
        edit.resolve_plan(text, time_range={"start_s": 1, "end_s": 6})


def test_selective_output_verifies_protected_pcm(tmp_path: Path) -> None:
    from hawavoclean.finishing.selective_repair import verify_selective_samples

    rate = 16000
    original = np.zeros(rate * 3, dtype=np.float32)
    original[:rate] = 0.99
    result = original.copy()
    result[rate : 2 * rate] = 0.04
    reference, repaired = tmp_path / "reference.wav", tmp_path / "result.wav"
    sf.write(reference, original, rate)
    sf.write(repaired, result, rate)
    regions = [{"lo": rate, "hi": 2 * rate}]
    verify_selective_samples(reference, repaired, regions, lambda: None)
    result[2 * rate + 3] = 0.01
    sf.write(repaired, result, rate)
    with pytest.raises(ValueError, match="outside"):
        verify_selective_samples(reference, repaired, regions, lambda: None)
