"""Offline unit tests for scripts/eval_audio_aware.py counterfactual evaluation harness."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from hawavoclean.audio_listener import AudioListenerObservation, build_defect_timeline
from scripts import eval_audio_aware


def test_offline_smoke_all_six_cases_pass_and_leak_no_host_paths(tmp_path: Path) -> None:
    out_json = tmp_path / "proof.json"
    exit_code = eval_audio_aware.main(["--offline-smoke", "--output", str(out_json)])
    assert exit_code == 0
    assert out_json.is_file()

    raw_text = out_json.read_text(encoding="utf-8")
    assert not eval_audio_aware.contains_host_path(raw_text)

    report = json.loads(raw_text)
    assert report["schema_version"] == 1
    assert report["mode"] == "offline_smoke"
    assert report["summary"]["total_cases"] == 6
    assert report["summary"]["passed_cases"] == 6
    assert report["summary"]["all_passed"] is True

    by_id = {case["case"]: case for case in report["cases"]}
    assert set(by_id) == {
        "case_1_real_speech_explain",
        "case_2_added_50hz_hum",
        "case_3_added_click_2p50s",
        "case_4_added_clipping_4p00s",
        "case_5_absent_event_guard",
        "case_6_sam_audio_mps_span_anchor",
    }

    c1 = by_id["case_1_real_speech_explain"]
    assert c1["dsp_only"]["has_listener_observation"] is False
    assert c1["audio_aware"]["has_listener_observation"] is True
    assert c1["audio_aware"]["speech_present"] is True

    c2 = by_id["case_2_added_50hz_hum"]
    assert c2["baseline_hum_count"] == 0
    assert c2["counterfactual_hum_count"] >= 1

    c3 = by_id["case_3_added_click_2p50s"]
    assert c3["baseline_overlap_count"] == 0
    assert c3["counterfactual_overlap_count"] >= 1

    c4 = by_id["case_4_added_clipping_4p00s"]
    assert c4["baseline_overlap_count"] == 0
    assert c4["counterfactual_overlap_count"] >= 1

    c5 = by_id["case_5_absent_event_guard"]
    assert len(c5["prompts"]) == 2
    for prompt_res in c5["prompts"]:
        assert prompt_res["target_present"] is False
        assert prompt_res["outcome"] == "needs_clarification"
        assert prompt_res["separation_invoked"] is False
        assert prompt_res["manifest_written"] is False

    c6 = by_id["case_6_sam_audio_mps_span_anchor"]
    assert c6["returned_anchors"] == [["+", 0.5, 2.5]]
    assert c6["anchors_match"] is True
    assert c6["target_validation"]["valid"] is True
    assert c6["complement_validation"]["valid"] is True
    assert c6["peak_rss_bytes"] is not None

    table = eval_audio_aware.format_results_table(report)
    assert "case_1_real_speech_explain" in table
    assert "case_6_sam_audio_mps_span_anchor" in table


def test_counterfactual_injectors_trigger_isolated_defect_spans(tmp_path: Path) -> None:
    sr = 48_000
    base = eval_audio_aware.generate_synthetic_speech_flute(duration_s=6.0, sample_rate=sr)
    base_wav = tmp_path / "base.wav"
    sf.write(str(base_wav), base, sr, subtype="FLOAT")

    baseline = build_defect_timeline(base_wav)
    assert [s for s in baseline if s["kind"] in {"hum", "click", "clipping"}] == []

    hum_res = eval_audio_aware.run_case_2_hum_counterfactual(base, sr, baseline, tmp_path)
    assert hum_res["passed"] is True
    assert hum_res["counterfactual_hum_count"] >= 1
    assert all(span["kind"] == "hum" for span in hum_res["detected_spans"])

    click_res = eval_audio_aware.run_case_3_click_counterfactual(base, sr, baseline, tmp_path)
    assert click_res["passed"] is True
    assert click_res["counterfactual_overlap_count"] >= 1
    assert all(
        eval_audio_aware.spans_overlap(span, 2.25, 2.75) for span in click_res["detected_spans"]
    )

    clip_res = eval_audio_aware.run_case_4_clipping_counterfactual(base, sr, baseline, tmp_path)
    assert clip_res["passed"] is True
    assert clip_res["counterfactual_overlap_count"] >= 1
    assert all(
        eval_audio_aware.spans_overlap(span, 3.75, 4.25) for span in clip_res["detected_spans"]
    )


def test_case_5_detects_false_positive_listener_instead_of_silently_passing(
    tmp_path: Path,
) -> None:
    sr = 48_000
    base = eval_audio_aware.generate_synthetic_speech_flute(duration_s=4.0, sample_rate=sr)
    base_wav = tmp_path / "base.wav"
    sf.write(str(base_wav), base, sr, subtype="FLOAT")

    def _hallucinating_listener(
        _path: Path,
        *,
        question: str,
        target_sound: str | None = None,
        region: tuple[float, float] | None = None,
    ) -> AudioListenerObservation:
        del question, region
        return AudioListenerObservation(
            available=True,
            model="fake-hallucinator",
            clip_start_s=0.0,
            clip_end_s=4.0,
            summary="Hallucinated target.",
            sounds_heard=(target_sound or "unknown",),
            speech_present=False,
            target_queried=target_sound,
            target_present=True,
            confidence=0.95,
            status="model_heard",
            runtime_ms=2.0,
        )

    res = eval_audio_aware.run_case_5_absent_event_guard(
        base_wav,
        tmp_path,
        listener_fn=_hallucinating_listener,
    )
    assert res["passed"] is False
    assert all(item["passed"] is False for item in res["prompts"])
    assert all(item["separation_invoked"] is True for item in res["prompts"])


def test_case_6_fails_on_anchor_mismatch_or_corrupt_stem(tmp_path: Path) -> None:
    sr = 48_000
    base = eval_audio_aware.generate_synthetic_speech_flute(duration_s=3.0, sample_rate=sr)

    def _bad_anchors_sep(
        input_path: Path | str,
        output_path: Path | str,
        *,
        companion_output_path: Path | str | None = None,
        **_kwargs: Any,
    ) -> dict[str, Any]:
        data, rate = sf.read(str(input_path), dtype="float32", always_2d=True)
        sf.write(str(output_path), data, rate, subtype="FLOAT")
        assert companion_output_path is not None
        sf.write(str(companion_output_path), data * 0.5, rate, subtype="FLOAT")
        return {"anchors": [["+", 0.0, 1.0]], "runtime_ms": 1.0}

    bad_anchor_res = eval_audio_aware.run_case_6_sam_span_anchor(
        base, sr, tmp_path / "bad-anchor", separate_fn=_bad_anchors_sep
    )
    assert bad_anchor_res["passed"] is False
    assert bad_anchor_res["anchors_match"] is False

    def _nan_stem_sep(
        input_path: Path | str,
        output_path: Path | str,
        *,
        companion_output_path: Path | str | None = None,
        **_kwargs: Any,
    ) -> dict[str, Any]:
        data, rate = sf.read(str(input_path), dtype="float32", always_2d=True)
        bad = data.copy()
        bad[10, 0] = np.nan
        sf.write(str(output_path), bad, rate, subtype="FLOAT")
        assert companion_output_path is not None
        sf.write(str(companion_output_path), data * 0.5, rate, subtype="FLOAT")
        return {"anchors": [["+", 0.5, 2.5]], "runtime_ms": 1.0}

    nan_res = eval_audio_aware.run_case_6_sam_span_anchor(
        base, sr, tmp_path / "nan-stem", separate_fn=_nan_stem_sep
    )
    assert nan_res["passed"] is False
    assert nan_res["target_validation"]["all_finite"] is False
    assert nan_res["target_validation"]["valid"] is False


def test_contains_host_path_guard() -> None:
    assert eval_audio_aware.contains_host_path("/Users/alice/audio.wav") is True
    assert eval_audio_aware.contains_host_path("file:///tmp/x.wav") is True
    assert eval_audio_aware.contains_host_path("C:\\temp\\clip.wav") is True
    assert eval_audio_aware.contains_host_path("real_recording_excerpt_10s (48 kHz mono)") is False
