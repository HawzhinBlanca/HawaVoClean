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
