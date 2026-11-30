from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest
import soundfile as sf
from numpy.typing import NDArray

from hawavoclean import auto_clean as auto
from hawavoclean.hashing import hash_file


def source_wav(
    tmp_path: Path, *, sr: int = 44100, stereo: bool = False, seconds: float = 1, peak: float = 0.94
) -> tuple[Path, NDArray[np.float32]]:
    t = np.arange(round(sr * seconds)) / sr
    tone = np.asarray(peak * np.sin(2 * np.pi * 180 * t), np.float32)
    audio = np.stack([tone, -tone]) if stereo else tone.reshape(1, -1)
    path = tmp_path / "source.wav"
    sf.write(path, audio.T, sr, subtype="FLOAT")
    return path, audio


def quality(mos: float) -> dict[str, Any]:
    return {
        "mos": mos,
        "noisiness": mos,
        "discontinuity": 4.0,
        "coloration": 4.0,
        "backend": "nisqa_v2",
        "calibrated": True,
    }


@pytest.mark.parametrize("sr", [8000, 44100, 48000])
def test_noop_exact_canonical_identity_and_native_timeline(tmp_path: Path, sr: int) -> None:
    source, original = source_wav(tmp_path, sr=sr, stereo=True)
    digest = hash_file(source)
    manifest = auto.run_auto_clean(source, tmp_path / "out")
    result, actual_sr = sf.read(
        tmp_path / "out" / manifest["reference"], dtype="float32", always_2d=True
    )
    assert actual_sr == sr
    assert np.array_equal(result.T, original)
    assert manifest["outcome"] == "preserved_original"
    assert manifest["frames"] == original.shape[-1]
    assert manifest["channels"] == 2
    assert hash_file(source) == digest
    summary = json.loads((tmp_path / "out" / "summary.json").read_text())
    assert not summary["reconstruction"]["applied"]
    assert summary["listen_match"] == {"original_gain_db": 0.0, "result_gain_db": 0.0}
    assert summary["checks"]["finalEncodedOutputVerified"]


def test_aac_decodes_once_into_counted_reference(tmp_path: Path) -> None:
    source, _ = source_wav(tmp_path, sr=48000)
    from hawavoclean.paths import ffmpeg_bin_path

    ffmpeg = ffmpeg_bin_path()
    if not ffmpeg:
        pytest.skip("FFmpeg unavailable")
    compressed = tmp_path / "source.m4a.mp4"
    subprocess.run(
        [ffmpeg, "-v", "error", "-i", str(source), "-c:a", "aac", str(compressed)], check=True
    )
    independent = tmp_path / "independent.wav"
    subprocess.run(
        [ffmpeg, "-v", "error", "-i", str(compressed), "-c:a", "pcm_f32le", str(independent)],
        check=True,
    )
    expected, sr = sf.read(independent, dtype="float32", always_2d=True)
    manifest = auto.run_auto_clean(compressed, tmp_path / "out")
    actual, actual_sr = sf.read(tmp_path / "out" / "reference.wav", dtype="float32", always_2d=True)
    assert sr == actual_sr == 48000
    assert manifest["frames"] == len(expected) == len(actual)
    assert np.array_equal(actual, expected)


def test_reconstruction_default_and_tampered_consent_fail_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source, _ = source_wav(tmp_path)
    original_core = auto._core
    monkeypatch.setattr(
        auto, "_core", lambda *_: pytest.fail("No model may run for short uncertain source")
    )
    manifest = auto.run_auto_clean(source, tmp_path / "out", allow_reconstruction=False)
    assert not manifest["reconstruction_applied"]
    with pytest.raises(ValueError, match="Invalid automatic"):
        auto.run_auto_clean(source, tmp_path / "invalid", allow_reconstruction=cast(bool, 1))
    with pytest.raises(ValueError, match="permission"):
        original_core(
            np.ones((1, 100), np.float32), 48000, "restore_source", {"allow_reconstruction": False}
        )


def test_final_failed_candidate_is_reverified_as_original(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source, original = source_wav(tmp_path, seconds=2)
    monkeypatch.setattr(auto, "_eligible", lambda *_: (True, ""))
    monkeypatch.setattr(auto, "_shortlist", lambda *_: ["production", "studio"])
    calls: list[tuple[str, bool, str]] = []

    def render(
        src: Path, out: Path, plan: Path, route: str, _gains: Path, *, preview: bool, **_kwargs: Any
    ) -> dict[str, Any]:
        calls.append((route, preview, json.loads(plan.read_text())["plan_sha256"]))
        data, sr = auto._read(src)
        sf.write(out, data.T, sr, subtype="PCM_24")
        return {
            "passed": preview,
            "reason": "failed final guard" if not preview else "preview checked",
            "quality": quality(4.0) if preview else None,
            "baseline_quality": quality(3.0),
            "output_sha256": hash_file(out),
            "provenance": {},
            "measurements": {},
        }

    monkeypatch.setattr(auto, "_run_candidate", render)
    manifest = auto.run_auto_clean(source, tmp_path / "out")
    assert manifest["outcome"] == "preserved_original"
    actual, _ = auto._read(tmp_path / "out" / "reference.wav")
    assert np.array_equal(actual, original)
    assert len([x for x in calls if x[1]]) == 2
    assert len([x for x in calls if not x[1]]) == 2
    assert len({x[2] for x in calls}) == 1
    summary = json.loads((tmp_path / "out" / "summary.json").read_text())
    assert all(
        item["reason"] == "Full recording rejected: failed final guard"
        for item in summary["declinedCandidates"]
    )


def test_broker_rejects_passed_flag_with_mutated_timeline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source, original = source_wav(tmp_path, seconds=2)
    monkeypatch.setattr(auto, "_eligible", lambda *_: (True, ""))
    monkeypatch.setattr(auto, "_shortlist", lambda *_: ["production"])

    def render(
        src: Path,
        out: Path,
        _plan: Path,
        _route: str,
        _gains: Path,
        *,
        preview: bool,
        **_kwargs: Any,
    ) -> dict[str, Any]:
        audio, sr = auto._read(src)
        if not preview:
            audio = audio[:, :-1]
        sf.write(out, audio.T * 0.5, sr, subtype="PCM_24")
        return {
            "passed": True,
            "reason": "passed",
            "quality": quality(4.0),
            "baseline_quality": quality(3.0),
            "output_sha256": hash_file(out),
            "provenance": {},
            "measurements": {},
        }

    monkeypatch.setattr(auto, "_run_candidate", render)
    manifest = auto.run_auto_clean(source, tmp_path / "out")
    assert manifest["outcome"] == "preserved_original"
    actual, _ = auto._read(tmp_path / "out" / "reference.wav")
    assert np.array_equal(actual, original)


def test_input_duration_and_existing_artifacts_are_rejected(tmp_path: Path) -> None:
    source = tmp_path / "over_2h.wav"
    chunk = np.zeros(8000, dtype=np.float32)
    with sf.SoundFile(source, mode="w", samplerate=8000, channels=1, subtype="PCM_U8") as handle:
        for _ in range(auto.MAX_SECONDS + 1):
            handle.write(chunk)
    from hawavoclean.errors import InvalidUserInputError

    with pytest.raises((InvalidUserInputError, ValueError)):
        auto.run_auto_clean(source, tmp_path / "out")
    short, _ = source_wav(tmp_path, sr=8000)
    occupied = tmp_path / "occupied"
    occupied.mkdir()
    (occupied / "reference.wav").write_bytes(b"old")
    with pytest.raises(ValueError, match="new and empty"):
        auto.run_auto_clean(short, occupied)


def test_manual_is_limited_and_cannot_enable_reconstruction(tmp_path: Path) -> None:
    source, _ = source_wav(tmp_path)
    assert auto._manual_plan("Reduce the background hiss and keep the voice natural.") == {
        "profile": "production",
        "strength": 0.6,
    }
    with pytest.raises(ValueError):
        auto._manual_plan("Separate the barking dog")
    with pytest.raises(ValueError):
        auto.run_auto_clean(
            source,
            tmp_path / "out",
            manual_instruction="Clean noise gently",
            allow_reconstruction=True,
        )


def test_listen_match_attenuates_only_and_handles_silence() -> None:
    assert auto._listening_match({"lufs": -30}, {"lufs": -10}) == {
        "original_gain_db": 0,
        "result_gain_db": -20,
    }
    assert auto._listening_match({"lufs": None}, {"lufs": -10}) == {
        "original_gain_db": 0,
        "result_gain_db": 0,
    }


@pytest.mark.parametrize("delivery,static_gain", [("natural", 0.0), ("podcast", 6.0)])
def test_preview_and_full_finish_replay_one_frozen_gain_plan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, delivery: str, static_gain: float
) -> None:
    from types import SimpleNamespace

    sr = 44100
    _, data = source_wav(tmp_path, sr=sr, seconds=2, peak=0.1)
    gains = np.linspace(0.8, 1.2, data.shape[-1], dtype=np.float32).reshape(1, -1)
    plan = {
        "delivery": delivery,
        "static_gain_db": static_gain,
        "source_lufs": -36,
        "channel_stages": [{"dc": 0, "hum": 0, "clicks": False, "deess": False}],
    }
    # Isolate fixed-plan parity from the limiter's finite context at file edges.
    monkeypatch.setattr(
        auto,
        "apply_lookahead_limiter",
        lambda audio, *_args, **_kwargs: SimpleNamespace(
            limited_waveform=audio, max_gain_reduction_db=0.0
        ),
    )
    full, full_actions = auto._finish(data, sr, plan, gains)
    preview, preview_actions = auto._finish(
        data[:, sr // 2 : sr], sr, plan, gains[:, sr // 2 : sr], preview=True
    )
    assert np.array_equal(preview, full[:, sr // 2 : sr])
    assert np.allclose(full, data * gains * np.float32(10 ** (static_gain / 20)))
    assert full_actions["static_gain_db"] == preview_actions["static_gain_db"] == static_gain


def test_finish_refuses_excessive_limiting(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace

    _, data = source_wav(tmp_path, peak=0.1)
    plan = {"channel_stages": [{"dc": 0, "hum": 0, "clicks": False, "deess": False}]}
    monkeypatch.setattr(
        auto,
        "apply_lookahead_limiter",
        lambda audio, *_args, **_kwargs: SimpleNamespace(
            limited_waveform=audio, max_gain_reduction_db=3.01
        ),
    )
    with pytest.raises(ValueError, match="3 dB budget"):
        auto._finish(data, 44100, plan, np.ones_like(data))


def test_source_transient_repair_is_preflighted_without_weakening_guard() -> None:
    from hawavoclean.restoration.highband_events import HighBandEventDetector

    sr = 48000
    t = np.arange(sr) / sr
    original = np.asarray(0.02 * np.sin(2 * np.pi * 180 * t), np.float32)
    original[sr // 2] += 0.5
    frozen = original.copy()
    trial = auto._preflight_click_repairs(original, sr, 8000)
    assert trial["detected"] > 0 and trial["positions"] == []
    assert "unchanged" in trial["reason"]
    assert np.array_equal(original, frozen)
    plan = {
        "channel_stages": [
            {
                "dc": 0,
                "hum": 0,
                "clicks": False,
                "click_positions": trial["positions"],
                "deess": False,
            }
        ]
    }
    final, actions = auto._finish(
        original.reshape(1, -1), sr, plan, np.ones((1, len(original)), np.float32)
    )
    assert actions["clicks"] == 0
    assert np.array_equal(final[0], original)
    assert HighBandEventDetector(sr).evaluate(original, final[0]).passes_event_check


def test_final_encoded_analysis_undoes_only_bounded_gain_and_keeps_injected_transient(
    tmp_path: Path,
) -> None:
    from hawavoclean.restoration.highband_events import HighBandEventDetector

    sr = 48000
    t = np.arange(sr * 3) / sr
    reference = np.asarray(0.1 * np.sin(2 * np.pi * 180 * t), np.float32).reshape(1, -1)
    reference[0, sr] += 0.8
    rider = np.linspace(0.8, 1.15, reference.shape[-1], dtype=np.float32).reshape(1, -1)
    analysis_gain = np.ones_like(reference)
    plan = {
        "static_gain_db": 2.0,
        "channel_stages": [{"dc": 0, "hum": 0, "clicks": False, "deess": False}],
    }
    rendered, actions = auto._finish(reference, sr, plan, rider, gain_output=analysis_gain)
    path = tmp_path / "encoded.wav"
    auto._wav(path, rendered, sr, "PCM_24")
    encoded, actual_sr = auto._read(path)
    normalized = auto._analysis_copy(encoded, analysis_gain, reference.shape)
    assert actual_sr == sr and actions["limiter_max_gr_db"] <= 3
    encoded_peak = auto._measure(encoded, sr)["true_peak_dbtp"]
    assert encoded_peak is not None and encoded_peak <= -1
    assert np.max(np.abs(normalized - reference)) < 1e-6
    detector = HighBandEventDetector(sr)
    assert detector.evaluate(reference[0], normalized[0]).passes_event_check
    passed, reason = auto._guard(reference, normalized, sr, "production")
    assert passed, reason
    # Corrupt the ACTUAL encoded artifact after finishing; do not recompute the
    # trusted envelope from its samples. Its peak remains below the ceiling.
    mutated = encoded.copy()
    mutated[0, sr * 2 + 133] += 0.4
    mutated_peak = auto._measure(mutated, sr)["true_peak_dbtp"]
    assert mutated_peak is not None and mutated_peak <= -1
    mutated_analysis = auto._analysis_copy(mutated, analysis_gain, reference.shape)
    assert not detector.evaluate(reference[0], mutated_analysis[0]).passes_event_check
    assert not auto._guard(reference, mutated_analysis, sr, "production")[0]
    for invalid in (
        analysis_gain[:, :-1],
        np.zeros_like(analysis_gain),
        np.full_like(analysis_gain, np.nan),
    ):
        with pytest.raises(ValueError):
            auto._analysis_copy(encoded, invalid, reference.shape)


@pytest.mark.parametrize("missing", ["ffmpeg", "ffprobe", "both", "not_executable"])
def test_capabilities_fail_closed_when_decoder_tools_are_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, missing: str
) -> None:
    from hawavoclean import natural_contract, paths
    from hawavoclean.restoration import neural_bwe

    binary = tmp_path / "local-decoder"
    binary.write_text("local executable fixture")
    binary.chmod(0o600 if missing == "not_executable" else 0o700)
    monkeypatch.setattr(
        paths, "ffmpeg_bin_path", lambda: None if missing in ("ffmpeg", "both") else str(binary)
    )
    monkeypatch.setattr(
        paths, "ffprobe_bin_path", lambda: None if missing in ("ffprobe", "both") else str(binary)
    )
    monkeypatch.setattr(
        natural_contract,
        "load_natural_route_contract",
        lambda *_args, **_kwargs: pytest.fail(
            "Decoder dependency failure must precede model readiness"
        ),
    )
    monkeypatch.setattr(
        neural_bwe,
        "probe_neural_bwe_runtime",
        lambda: pytest.fail("Decoder dependency failure must precede reconstruction readiness"),
    )
    result = auto.runtime_capabilities()
    assert not result["auto"]["available"] and not result["reconstruction"]["available"]
    assert not result["cloud_ai"]
    assert "decoding tools" in result["auto"]["reason"]
    assert str(tmp_path) not in json.dumps(result)


def test_capabilities_accept_valid_resolved_executables_without_running_them(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from hawavoclean import natural_contract, paths
    from hawavoclean.restoration import neural_bwe

    binary = tmp_path / "local-decoder"
    # Not a runnable program: readiness only checks installed executable
    # resolution and must not launch it or construct an enhancement model.
    binary.write_text("local executable fixture")
    binary.chmod(0o700)
    monkeypatch.setattr(paths, "ffmpeg_bin_path", lambda: str(binary))
    monkeypatch.setattr(paths, "ffprobe_bin_path", lambda: str(binary))
    calls: list[tuple[tuple[Any, ...], dict[str, Any]]] = []
    monkeypatch.setattr(
        natural_contract,
        "load_natural_route_contract",
        lambda *args, **kwargs: calls.append((args, kwargs)),
    )
    monkeypatch.setattr(
        neural_bwe,
        "probe_neural_bwe_runtime",
        lambda: (True, "Local optional reconstruction weights verified."),
    )
    result = auto.runtime_capabilities()
    assert result["auto"]["available"] and result["reconstruction"]["available"]
    assert calls == [(("production",), {"activate_runtime_config": False})]
    assert not result["cloud_ai"]


@pytest.mark.integration
def test_real_production_core_final_encoded_checks(tmp_path: Path) -> None:
    sr = 48000
    rng = np.random.default_rng(25)
    t = np.arange(sr * 3) / sr
    envelope = 0.15 + 0.85 * np.sin(np.pi * t / 0.6) ** 2
    data = np.asarray(
        0.10 * envelope * (np.sin(2 * np.pi * 180 * t) + 0.3 * np.sin(2 * np.pi * 360 * t))
        + 0.001 * rng.normal(size=len(t)),
        np.float32,
    ).reshape(1, -1)
    source = tmp_path / "canonical.wav"
    sf.write(source, data.T, sr, subtype="FLOAT")
    plan = {
        "version": 1,
        "delivery": "natural",
        "source_lufs": auto._measure(data, sr)["lufs"],
        "channel_stages": [{"dc": 0, "hum": 0, "clicks": False, "deess": False}],
        "cutoff_hz": 8000,
        "allow_reconstruction": False,
        "strength": 0.6,
    }
    auto._json(tmp_path / "plan.json", plan)
    np.save(tmp_path / "gains.npy", np.ones_like(data))
    import time

    auto._run_candidate(
        source,
        tmp_path / "result.wav",
        tmp_path / "plan.json",
        "production",
        tmp_path / "gains.npy",
        preview=False,
        deadline=time.monotonic() + 30,
        check_cancel=lambda: None,
    )
    evidence = json.loads((tmp_path / "result.json").read_text())
    final, actual_sr = auto._read(tmp_path / "result.wav")
    assert evidence["passed"], evidence
    assert actual_sr == sr and final.shape == data.shape
    assert evidence["output_sha256"] == hash_file(tmp_path / "result.wav")
    assert evidence["provenance"]["core_id"] == "wiener-dd-48k-v1"
    assert evidence["measurements"]["true_peak_dbtp"] <= -1
    assert not np.array_equal(data, final)


@pytest.mark.parametrize(
    "bad_range",
    [
        {"start_s": -0.1, "end_s": 1.0},
        {"start_s": 1.0, "end_s": 1.0},
        {"start_s": 2.0, "end_s": 1.0},
        {"start_s": 0.0, "end_s": 7200.1},
        {"start_s": 1.0, "end_s": 1.02},
        {"start_s": True, "end_s": 1.0},
        {"start_s": 0.0, "end_s": float("nan")},
        {"start_s": 0.0, "end_s": float("inf")},
        {"start_s": 0.0},
        {"start_s": 0.0, "end_s": 1.0, "extra": 2.0},
    ],
)
def test_validated_time_range_rejects_invalid_bounds(bad_range: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match="time range"):
        auto._validated_time_range(bad_range)


def test_validated_time_range_accepts_none_and_valid_span() -> None:
    assert auto._validated_time_range(None) is None
    assert auto._validated_time_range({"start_s": 0, "end_s": 2.5}) == {
        "start_s": 0.0,
        "end_s": 2.5,
    }


@pytest.mark.parametrize("channels", [1, 2])
def test_splice_region_preserves_exterior_and_crossfades_smoothly(channels: int) -> None:
    sr = 8000
    total = sr * 2
    original = np.ones((channels, total), dtype=np.float32) * 0.25
    processed = np.ones((channels, sr), dtype=np.float32) * 0.75
    start, end = sr // 2, sr // 2 + sr
    spliced = auto._splice_region(
        original, processed, start_sample=start, end_sample=end, sr=sr, fade_ms=20.0
    )
    assert spliced.shape == original.shape
    assert np.array_equal(spliced[:, :start], original[:, :start])
    assert np.array_equal(spliced[:, end:], original[:, end:])
    fade_samples = round(sr * 20.0 / 1000.0)
    assert np.allclose(spliced[:, start + fade_samples : end - fade_samples], 0.75, atol=1e-6)
    # Verify smooth monotonic cosine ramp without boundary step discontinuity
    assert np.max(np.abs(np.diff(spliced[0]))) < 0.01
    # Edge cases: region flush with file start/end omits fade on outer edge
    edge_start = auto._splice_region(
        original, processed, start_sample=0, end_sample=sr, sr=sr, fade_ms=20.0
    )
    assert np.allclose(edge_start[:, 0], 0.75, atol=1e-6)
    edge_end = auto._splice_region(
        original, processed, start_sample=sr, end_sample=total, sr=sr, fade_ms=20.0
    )
    assert np.allclose(edge_end[:, -1], 0.75, atol=1e-6)
    with pytest.raises(ValueError, match="Regional splice"):
        auto._splice_region(original, processed[:, :-1], start_sample=start, end_sample=end, sr=sr)


def test_run_auto_clean_regional_splice_preserves_native_exterior_and_records_region(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sr = 8000
    source, original = source_wav(tmp_path, sr=sr, stereo=False, seconds=2.0, peak=0.4)
    monkeypatch.setattr(auto, "_eligible", lambda *_: (True, ""))
    monkeypatch.setattr(auto, "_shortlist", lambda *_: ["production"])

    def render(
        src: Path,
        output: Path,
        plan_path: Path,
        _route: str,
        _gains: Path,
        *,
        preview: bool,
        **_kwargs: Any,
    ) -> dict[str, Any]:
        plan = json.loads(plan_path.read_text())
        data, rate = auto._read(src)
        sf.write(output, (data * 0.7).T, rate, subtype="PCM_24")
        result: dict[str, Any] = {
            "passed": True,
            "reason": "checked",
            "quality": quality(4.4),
            "baseline_quality": quality(3.0),
            "output_sha256": hash_file(output),
            "provenance": {"core_id": "fixture"},
            "measurements": auto._measure(data * 0.7, rate),
        }
        if not preview:
            result["final_windows"] = [
                {
                    "passed": True,
                    "reason": "checked",
                    "quality": quality(4.4),
                    "baseline_quality": quality(3.0),
                    "score_start": w["score_start"],
                    "score_end": w["score_end"],
                }
                for w in plan["verification_windows"]
            ]
        return result

    monkeypatch.setattr(auto, "_run_candidate", render)
    out = tmp_path / "regional"
    manifest = auto.run_auto_clean(source, out, time_range={"start_s": 0.5, "end_s": 1.5})
    assert manifest["outcome"] == "processed"
    assert manifest["frames"] == original.shape[-1]
    assert manifest["sample_rate"] == sr
    delivered, delivered_sr = auto._read(out / "result.wav")
    assert delivered_sr == sr and delivered.shape == original.shape
    # Exterior samples remain unchanged (within PCM_24 precision)
    assert np.max(np.abs(delivered[:, : sr // 2] - original[:, : sr // 2])) < 1e-6
    assert np.max(np.abs(delivered[:, 3 * sr // 2 :] - original[:, 3 * sr // 2 :])) < 1e-6
    # Interior of the edited region reflects processed candidate (0.7x)
    assert (
        np.max(
            np.abs(delivered[:, sr - 1000 : sr + 1000] - 0.7 * original[:, sr - 1000 : sr + 1000])
        )
        < 1e-5
    )
    summary = json.loads((out / "summary.json").read_text())
    assert summary["time_range"] == {"start_s": 0.5, "end_s": 1.5}
    assert summary["analysis"]["edit_region"]["start_sample"] == sr // 2
    assert summary["analysis"]["edit_region"]["end_sample"] == 3 * sr // 2

    with pytest.raises(ValueError, match="exceeds recording duration"):
        auto.run_auto_clean(
            source, tmp_path / "too_long", time_range={"start_s": 1.0, "end_s": 5.0}
        )


def test_run_auto_clean_regional_splice_rejects_full_output_above_true_peak_ceiling(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sr = 8000
    # Untouched exterior peaks at ~-0.18 dBTP (> -1.0 + 1e-6 dBTP ceiling)
    source, original = source_wav(tmp_path, sr=sr, stereo=False, seconds=2.0, peak=0.98)
    monkeypatch.setattr(auto, "_eligible", lambda *_: (True, ""))
    monkeypatch.setattr(auto, "_shortlist", lambda *_: ["production"])

    def render(
        src: Path,
        output: Path,
        plan_path: Path,
        _route: str,
        _gains: Path,
        *,
        preview: bool,
        **_kwargs: Any,
    ) -> dict[str, Any]:
        plan = json.loads(plan_path.read_text())
        data, rate = auto._read(src)
        attenuated = data * 0.7  # Full candidate itself is well below -1.0 dBTP
        sf.write(output, attenuated.T, rate, subtype="PCM_24")
        result: dict[str, Any] = {
            "passed": True,
            "reason": "checked",
            "quality": quality(4.4),
            "baseline_quality": quality(3.0),
            "output_sha256": hash_file(output),
            "provenance": {"core_id": "fixture"},
            "measurements": auto._measure(attenuated, rate),
        }
        if not preview:
            result["final_windows"] = [
                {
                    "passed": True,
                    "reason": "checked",
                    "quality": quality(4.4),
                    "baseline_quality": quality(3.0),
                    "score_start": w["score_start"],
                    "score_end": w["score_end"],
                }
                for w in plan["verification_windows"]
            ]
        return result

    monkeypatch.setattr(auto, "_run_candidate", render)
    out = tmp_path / "hot-exterior"
    manifest = auto.run_auto_clean(source, out, time_range={"start_s": 0.5, "end_s": 1.5})
    assert manifest["outcome"] == "preserved_original"
    assert manifest["result"] == "reference.wav"
    assert not (out / "result.wav").exists()
    recovered, _ = auto._read(out / "reference.wav")
    assert np.array_equal(recovered, original)
    summary = json.loads((out / "summary.json").read_text())
    assert (
        "spliced regional output failed verification" in summary["declinedCandidates"][0]["reason"]
    )
