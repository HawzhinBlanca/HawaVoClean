from __future__ import annotations

import json
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest
import soundfile as sf

from hawavoclean import auto_clean as auto
from hawavoclean.auto_strategy import (
    aggregate_window_evidence,
    prefer_denoiser_comparison,
    select_comparison_windows,
    verification_windows,
)
from hawavoclean.hashing import hash_file
from hawavoclean.smart_safe.analyzer import StreamingAcousticReport


def score(mos: float, *, color: float = 4.0) -> dict[str, Any]:
    return {
        "mos": mos,
        "noisiness": mos,
        "discontinuity": 4.0,
        "coloration": color,
        "backend": "nisqa_v2",
        "calibrated": True,
    }


def evidence(mos: float, *, color: float = 4.0) -> dict[str, Any]:
    return {
        "passed": True,
        "reason": "checked",
        "quality": score(mos, color=color),
        "baseline_quality": score(3.0),
    }


@pytest.mark.parametrize("seconds", [0.25, 3, 10, 10.1, 45, 120])
def test_comparisons_cover_chronological_thirds_with_bounded_native_samples(seconds: float) -> None:
    sr = 8000
    length = round(seconds * sr)
    t = np.arange(length) / sr
    x = np.asarray(0.1 * np.sin(2 * np.pi * 180 * t), np.float32)
    # Identical choices for anti-phase stereo: never analyze a cancelling mono sum.
    mono = select_comparison_windows(x[None, :], sr)
    stereo = select_comparison_windows(np.stack([x, -x]), sr)
    assert mono == stereo
    assert sum(end - start for start, end in mono) <= 10 * sr
    assert all(0 <= start < end <= length for start, end in mono)
    if seconds <= 10:
        assert mono == [(0, length)]
    else:
        assert len(mono) == 3
        boundaries = np.linspace(0, length, 4, dtype=int)
        assert all(boundaries[i] <= a < b <= boundaries[i + 1] for i, (a, b) in enumerate(mono))


@pytest.mark.parametrize("axis", ["mos", "coloration", "discontinuity", "noisiness"])
def test_a_bad_passage_cannot_be_hidden_by_better_average_scores(axis: str) -> None:
    windows = [evidence(4.5), evidence(4.5), evidence(4.5)]
    windows[-1]["quality"][axis] = windows[-1]["baseline_quality"][axis] - 0.25
    aggregate = aggregate_window_evidence(windows)
    assert aggregate["quality"]["mos"] > 3.0
    assert auto._candidate_value(aggregate) is None


def test_missing_or_failed_window_does_not_become_a_good_average() -> None:
    changes: list[dict[str, Any]] = [{"passed": False}, {"quality": None}]
    for change in changes:
        windows = [evidence(4.5), {**evidence(4.5), **change}]
        assert auto._candidate_value(aggregate_window_evidence(windows)) is None
    assert auto._candidate_value(aggregate_window_evidence([evidence(3.04)])) is None


def test_second_trial_uses_source_noise_evidence_without_authorizing_delivery() -> None:
    noisy = aggregate_window_evidence([evidence(3.02)])
    assert prefer_denoiser_comparison(noisy)
    assert auto._candidate_value(noisy) is None
    clean = evidence(4.5)
    clean["baseline_quality"]["noisiness"] = 4.5
    assert not prefer_denoiser_comparison(aggregate_window_evidence([clean]))
    assert not prefer_denoiser_comparison({"windows": [{"baseline_quality": None}]})


@pytest.mark.parametrize("late_regression", [False, True])
def test_whole_job_rechecks_real_final_windows_before_publish(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, late_regression: bool
) -> None:
    sr = 8000
    t = np.arange(sr * 30) / sr
    x = np.asarray(
        0.1 * (1 + 0.5 * np.sin(2 * np.pi * t)) * np.sin(2 * np.pi * 180 * t), np.float32
    )
    source = tmp_path / "source.wav"
    sf.write(source, x, sr, subtype="FLOAT")
    monkeypatch.setattr(auto, "_eligible", lambda *_: (True, ""))
    monkeypatch.setattr(auto, "_shortlist", lambda *_: ["studio"])
    preview_indices = []

    def render(
        src: Path,
        output: Path,
        plan_path: Path,
        route: str,
        gains_path: Path,
        *,
        preview: bool,
        **kwargs: Any,
    ) -> dict[str, Any]:
        plan = json.loads(plan_path.read_text())
        assert route == "studio"
        data, rate = auto._read(src)
        assert np.load(gains_path).shape == data.shape
        if preview:
            index = kwargs["preview_index"]
            preview_indices.append(index)
            bounds = plan["comparison_windows"][index]
            assert np.array_equal(
                data[0], x[bounds["preview_context_start"] : bounds["preview_context_end"]]
            )
        sf.write(output, 0.99 * data.T, rate, subtype="PCM_24")
        result = {**evidence(4.5), "provenance": {}, "output_sha256": hash_file(output)}
        if not preview:
            result["final_windows"] = [
                {**evidence(4.5), "score_start": w["score_start"], "score_end": w["score_end"]}
                for w in plan["verification_windows"]
            ]
            if late_regression:
                result["final_windows"][-1]["quality"]["coloration"] = 3.5
        return result

    monkeypatch.setattr(auto, "_run_candidate", render)
    manifest = auto.run_auto_clean(source, tmp_path / "output")
    summary = json.loads((tmp_path / "output/summary.json").read_text())
    assert preview_indices == [0, 1, 2]
    assert manifest["outcome"] == ("preserved_original" if late_regression else "processed")
    assert len(summary["analysis"]["comparison_windows"]) == 3
    if late_regression:
        assert "improvement did not hold" in summary["declinedCandidates"][0]["reason"]
    else:
        assert summary["selectedCandidate"] == "studio"


def test_weak_echo_proxy_must_not_exclude_speech_denoising() -> None:
    from types import SimpleNamespace

    reports = [
        SimpleNamespace(
            reverberation_risk=SimpleNamespace(value=0.74),
            noise_risk=SimpleNamespace(value=0.03),
            bandwidth_shape="fullband",
        )
    ]
    assert auto._shortlist(cast(list[StreamingAcousticReport], reports), {}) == [
        "studio",
        "dereverb",
    ]


@pytest.mark.parametrize("seconds", [1, 12, 13, 25, 94.613, 120])
def test_final_verification_leaves_no_unchecked_gap_or_tiny_tail(seconds: float) -> None:
    sr = 8000
    length = round(seconds * sr)
    windows = verification_windows(length, sr)
    assert windows[0][0] == 0 and windows[-1][1] == length
    assert all(windows[i][1] == windows[i + 1][0] for i in range(len(windows) - 1))
    if seconds >= 3:
        assert all(b - a >= 3 * sr for a, b in windows)
    else:
        assert len(windows) == 1


def test_studio_preview_replays_exact_native_source_unit_context(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from types import SimpleNamespace

    from hawavoclean import natural_contract
    from hawavoclean.config import load_config
    from hawavoclean.enhancement import factory
    from hawavoclean.enhancement.protocol import EnhancementResult, EnhancerMetadata
    from hawavoclean.paths import profile_config_path

    sr = 44100
    rng = np.random.default_rng(91)
    audio = np.asarray(rng.normal(0, 0.01, (1, 40 * sr)), np.float32)
    calls = []

    class ContextSensitiveCore:
        metadata = EnhancerMetadata("studio-test", "1", "fixture", 48000, False)

        def enhance(self, waveform: np.ndarray, sample_rate: int) -> EnhancementResult:
            calls.append(len(waveform))
            result = np.asarray(0.8 * waveform + float(np.mean(waveform)), np.float32)
            return EnhancementResult(result, sample_rate, 1, len(waveform), len(result))

    cfg = load_config(profile_config_path("studio"), is_production=False, activate=False)
    monkeypatch.setattr(
        natural_contract,
        "load_natural_route_contract",
        lambda _: SimpleNamespace(
            config=cfg, provider="cpu", core_lock_sha256="fixture", manifest_sha256="fixture"
        ),
    )
    monkeypatch.setattr(
        factory, "resolve_core", lambda _: SimpleNamespace(enhancer_class=ContextSensitiveCore)
    )
    plan = {
        "studio_units": [
            [
                {
                    "start_sample": 0,
                    "end_sample": 20 * sr,
                    "context_start_sample": 0,
                    "context_end_sample": 21 * sr,
                    "is_speech": True,
                },
                {
                    "start_sample": 20 * sr,
                    "end_sample": 40 * sr,
                    "context_start_sample": 19 * sr,
                    "context_end_sample": 40 * sr,
                    "is_speech": True,
                },
            ]
        ]
    }
    full, proof = auto._core(audio, sr, "studio", plan)
    preview, _ = auto._core(audio[:, 19 * sr :], sr, "studio", {**plan, "render_origin": 19 * sr})
    assert full.shape == audio.shape and len(calls) == 3
    assert np.array_equal(full[:, 22 * sr : 25 * sr], preview[:, 3 * sr : 6 * sr])
    assert proof["rendering"]["method"] == "contextual_speech_units"
    no_speech = {
        "studio_units": [[{**unit, "is_speech": False} for unit in plan["studio_units"][0]]]
    }
    with pytest.raises(ValueError, match="not applied"):
        auto._core(audio, sr, "studio", no_speech)
    assert len(calls) == 3


@pytest.mark.parametrize("axis", ["mos", "coloration", "discontinuity", "noisiness"])
def test_finishing_has_a_separate_purpose_but_keeps_local_quality_regression_guards(
    axis: str,
) -> None:
    windows = [evidence(3.0), evidence(3.0)]
    assert auto._finishing_safe(aggregate_window_evidence(windows))
    assert auto._candidate_value(aggregate_window_evidence(windows)) is None
    windows[-1]["quality"][axis] -= 0.3
    assert not auto._finishing_safe(aggregate_window_evidence(windows))


def test_finishing_fallback_is_actually_changed_and_rechecked(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sr = 8000
    t = np.arange(sr * 24) / sr
    x = np.asarray(0.1 * np.sin(2 * np.pi * 180 * t), np.float32)
    x[8 * sr : 16 * sr] *= 0.2
    source = tmp_path / "source.wav"
    sf.write(source, x, sr, subtype="FLOAT")
    monkeypatch.setattr(auto, "_eligible", lambda *_: (True, ""))
    monkeypatch.setattr(auto, "_shortlist", lambda *_: ["production", "studio"])
    from hawavoclean import auto_voice

    monkeypatch.setattr(
        auto_voice,
        "analyze_speech_activity",
        lambda *_: {
            "available": True,
            "channels": [{"window_seconds": 0.4, "active_windows": [True] * 60}],
        },
    )
    full_routes = []

    def render(
        src: Path,
        output: Path,
        plan_path: Path,
        route: str,
        gains_path: Path,
        *,
        preview: bool,
        **_kwargs: Any,
    ) -> dict[str, Any]:
        plan = json.loads(plan_path.read_text())
        assert plan["level_rider"]
        if route != "delivery":
            return evidence(3.0)  # neither denoiser adds useful benefit
        data, rate = auto._read(src)
        result, finishing = auto._finish(data, rate, plan, np.load(gains_path), preview=preview)
        sf.write(output, result.T, rate, subtype="PCM_24")
        proof = {
            **evidence(3.0),
            "provenance": {},
            "finishing": finishing,
            "output_sha256": hash_file(output),
        }
        if not preview:
            full_routes.append(route)
            proof["final_windows"] = [
                {**evidence(3.0), "score_start": w["score_start"], "score_end": w["score_end"]}
                for w in plan["verification_windows"]
            ]
        return proof

    monkeypatch.setattr(auto, "_run_candidate", render)
    manifest = auto.run_auto_clean(source, tmp_path / "out")
    summary = json.loads((tmp_path / "out/summary.json").read_text())
    assert manifest["outcome"] == "processed"
    assert full_routes == ["delivery"] and summary["selectedCandidate"] == "delivery"
    assert summary["finishing"]["changed"]
    assert summary["reconstruction"]["applied"] is False


def test_leveling_uses_speech_variation_rather_than_noise_or_pauses() -> None:
    from hawavoclean.auto_strategy import plan_speech_leveling

    sr = 8000
    t = np.arange(sr * 24) / sr
    x = np.asarray(0.1 * np.sin(2 * np.pi * 180 * t), np.float32)
    active = [i < 20 or i >= 40 for i in range(60)]
    x[8 * sr : 16 * sr] *= 0.01  # non-speech low background
    activity = {"window_seconds": 0.4, "active_windows": active}
    gains, info = plan_speech_leveling(x, sr, activity)
    assert not info["needed"] and np.all(gains == 1)
    x[8 * sr : 16 * sr] *= 20  # now a known quiet speech region
    activity["active_windows"] = [True] * 60
    gains, info = plan_speech_leveling(x, sr, activity)
    assert info["needed"] and info["speech_spread_db"] > 13
    assert np.min(gains) >= 10 ** (-3 / 20) - 1e-6
    assert np.max(gains) <= 10 ** (2 / 20) + 1e-6
    assert np.mean(gains[9 * sr : 15 * sr]) > np.mean(gains[sr : 7 * sr])
    fallback, info = plan_speech_leveling(x, sr, None)
    assert not info["needed"] and np.all(fallback == 1)


def test_stereo_riding_shares_a_curve_and_cannot_shift_channel_balance() -> None:
    from hawavoclean.auto_strategy import plan_linked_speech_leveling

    sr = 8000
    t = np.arange(sr * 24) / sr
    x = np.asarray(0.1 * np.sin(2 * np.pi * 180 * t), np.float32)
    x[8 * sr : 16 * sr] *= 0.2
    stereo = np.stack([x, 0.3 * x])
    channel = {"window_seconds": 0.4, "active_windows": [True] * 60}
    gain, info = plan_linked_speech_leveling(
        stereo, sr, {"available": True, "channels": [channel] * 2}
    )
    assert info[0]["needed"] and info[0]["linked_channels"] == 2
    assert np.array_equal(gain[0], gain[1])
    result = stereo * gain
    assert np.allclose(result[1], 0.3 * result[0], atol=1e-8)
    fallback, info = plan_linked_speech_leveling(stereo, sr, {"available": False, "channels": []})
    assert not info[0]["needed"] and np.all(fallback == 1)
    assert not auto._finishing_safe({"passed": True, "windows": []})


def test_ceiling_passage_improvement_accepts_mixed_clean_and_noisy_without_passing_clean_control() -> (
    None
):
    from hawavoclean.auto_strategy import denoiser_showed_noise_benefit

    # Mixed recording (like April 1): 1 already-clean passage (4.79) + 2 degraded passages
    # that genuinely improve with zero regression across all 3 passages (mean dMOS ~0.087).
    mixed = [
        {
            "passed": True,
            "reason": "checked",
            "quality": {**score(3.994), "noisiness": 3.790},
            "baseline_quality": {**score(3.854), "noisiness": 3.651},
        },
        {
            "passed": True,
            "reason": "checked",
            "quality": {**score(4.820), "noisiness": 4.530},
            "baseline_quality": {**score(4.795), "noisiness": 4.494},
        },
        {
            "passed": True,
            "reason": "checked",
            "quality": {**score(2.174), "noisiness": 3.456},
            "baseline_quality": {**score(2.077), "noisiness": 3.435},
        },
    ]
    assert auto._candidate_value(aggregate_window_evidence(mixed)) is not None

    # Clean control (all baseline MOS > 4.2, noisiness > 4.0, tiny +0.039 mean drift) stays rejected.
    clean_control = [
        {
            "passed": True,
            "reason": "checked",
            "quality": {**score(4.671), "noisiness": 4.479},
            "baseline_quality": {**score(4.654), "noisiness": 4.465},
        },
        {
            "passed": True,
            "reason": "checked",
            "quality": {**score(4.344), "noisiness": 4.367},
            "baseline_quality": {**score(4.289), "noisiness": 4.321},
        },
        {
            "passed": True,
            "reason": "checked",
            "quality": {**score(4.583), "noisiness": 4.130},
            "baseline_quality": {**score(4.539), "noisiness": 4.040},
        },
    ]
    assert auto._candidate_value(aggregate_window_evidence(clean_control)) is None
    assert not denoiser_showed_noise_benefit(aggregate_window_evidence(clean_control))
    assert denoiser_showed_noise_benefit(
        aggregate_window_evidence(
            [
                {
                    "passed": True,
                    "reason": "checked",
                    "quality": {**score(3.4), "noisiness": 3.2},
                    "baseline_quality": {**score(3.0), "noisiness": 3.0},
                }
            ]
        )
    )


def test_dereverb_stays_eligible_when_first_denoiser_shows_no_noise_benefit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sr = 8000
    t = np.arange(sr * 12) / sr
    x = np.asarray(0.1 * np.sin(2 * np.pi * 180 * t), np.float32)
    source = tmp_path / "echo.wav"
    sf.write(source, x, sr, subtype="FLOAT")
    monkeypatch.setattr(auto, "_eligible", lambda *_: (True, ""))
    monkeypatch.setattr(auto, "_shortlist", lambda *_: ["studio", "dereverb"])
    tried_routes: list[str] = []

    def render(
        src: Path,
        output: Path,
        _plan_path: Path,
        route: str,
        _gains: Path,
        *,
        preview: bool,
        **_kwargs: Any,
    ) -> dict[str, Any]:
        if preview and (not tried_routes or tried_routes[-1] != route):
            tried_routes.append(route)
        data, rate = auto._read(src)
        sf.write(output, data.T * 0.9, rate, subtype="PCM_24")
        # Baseline noisiness < 3.8 (so prefer_denoiser_comparison is True),
        # but studio fails to improve noisiness -> dereverb must still be tried.
        return {
            "passed": True,
            "reason": "checked",
            "quality": {**score(3.02), "noisiness": 3.02},
            "baseline_quality": {**score(3.0), "noisiness": 3.0},
            "output_sha256": hash_file(output),
            "provenance": {},
        }

    monkeypatch.setattr(auto, "_run_candidate", render)
    manifest = auto.run_auto_clean(source, tmp_path / "out")
    summary = json.loads((tmp_path / "out" / "summary.json").read_text())
    assert manifest["outcome"] == "preserved_original"
    assert tried_routes == ["studio", "dereverb"]
    assert summary["treatments"][0]["name"] == "Original kept unchanged"
    skipped_kinds = {t["kind"] for t in summary["treatments"] if t["status"] == "skipped"}
    assert {"studio", "dereverb"}.issubset(skipped_kinds)
    assert [d["name"] for d in summary["declinedCandidates"]] == [
        "Speech noise reduction",
        "Room echo reduction",
    ]
