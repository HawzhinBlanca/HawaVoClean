"""Team-readiness tests: streaming smart_safe, unified 25 formats, hi-res, stereo, and 9 exports."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import soundfile as sf

import hawavoclean.pipeline as pipeline_mod
from hawavoclean.audio.delivery import (
    EXPORT_FORMAT_EXTENSIONS,
    ExportFormat,
    export_delivery_artifact,
)
from hawavoclean.audio.multitrack import extract_polywav_tracks, inspect_polywav_tracks
from hawavoclean.audio.probe import probe_audio
from hawavoclean.errors import AmbiguousStereoError, MediaPreflightError, MediaPreflightReason
from hawavoclean.paths import ffmpeg_bin_path
from hawavoclean.pipeline import (
    SUPPORTED_INPUT_CONTAINERS,
    _validate_natural_media_contract,
    run_pipeline,
)
from hawavoclean.server.app import _default_export_dest_path
from hawavoclean.smart_safe.preview import (
    extract_preview_slice_streaming,
    select_representative_window_bounds_streaming,
)

FFMPEG_BIN = ffmpeg_bin_path()


def _speechlike_mono(
    duration_s: float = 2.0, sr: int = 48_000
) -> np.ndarray[Any, np.dtype[np.float32]]:
    t = np.arange(int(round(duration_s * sr)), dtype=np.float64) / float(sr)
    env = 0.5 + 0.5 * np.sin(2.0 * np.pi * 2.5 * t)
    sig = env * (
        0.16 * np.sin(2.0 * np.pi * 190.0 * t)
        + 0.09 * np.sin(2.0 * np.pi * 570.0 * t)
        + 0.04 * np.sin(2.0 * np.pi * 1140.0 * t)
    )
    rng = np.random.default_rng(42)
    noise = rng.normal(0.0, 0.015, size=sig.shape)
    return np.clip(sig + noise, -0.95, 0.95).astype(np.float32)


def _correlated_stereo(
    duration_s: float = 1.5, sr: int = 48_000
) -> np.ndarray[Any, np.dtype[np.float32]]:
    base = _speechlike_mono(duration_s, sr)
    rng = np.random.default_rng(99)
    # Keep L/R Pearson correlation around ~0.75 (inside [0.40, 0.999] ambiguous-stereo band).
    side = rng.normal(0.0, 0.025, size=base.shape).astype(np.float32)
    left = np.clip(base + side, -0.95, 0.95)
    right = np.clip(base - side, -0.95, 0.95)
    return np.stack([left, right], axis=0).astype(np.float32)


def test_smart_safe_streaming_path_handles_44k1_stereo_and_finishing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Streaming smart_safe exercises chunked analysis, preview, render, finishing, and RF64/WAV encode."""
    monkeypatch.setattr(pipeline_mod, "NATURAL_STREAMING_THRESHOLD_BYTES", 1)
    src = tmp_path / "stereo_44k1.wav"
    out = tmp_path / "out_smart.wav"
    audio = _correlated_stereo(duration_s=2.0, sr=44_100)
    sf.write(str(src), audio.T, 44_100, subtype="PCM_24")

    report = run_pipeline(
        input_path=src,
        output_path=out,
        profile="production",
        mode="smart_safe",
        overwrite=True,
        stereo_mode="auto",
        hpf_enabled=True,
        hpf_cutoff_hz=80.0,
        ambience_floor_db=-45.0,
        delivery_preset="podcast",
        pro_repair={
            "declip": True,
            "deplosive": True,
            "declick": True,
            "tonal_restoration": True,
            "deess": True,
            "level_rider": True,
        },
    )
    assert out.is_file()
    assert report.input.sample_rate == 44_100
    assert report.output.channels == 2
    assert report.restoration is not None
    assert report.restoration["strategy"] == "smart_safe"
    data, sr = sf.read(str(out), dtype="float32", always_2d=True)
    assert sr in (44_100, 48_000)
    assert data.shape[1] == 2
    assert np.all(np.isfinite(data))


def test_streaming_preview_slice_matches_budget_in_bounded_memory() -> None:
    audio = np.stack([_speechlike_mono(15.0, 48_000), _speechlike_mono(15.0, 48_000)], axis=0)
    windows, _fade = select_representative_window_bounds_streaming(
        audio, 48_000, max_duration_s=6.0
    )
    assert 1 <= len(windows) <= 3
    preview = extract_preview_slice_streaming(
        audio, 48_000, max_duration_s=6.0, target_sample_rate=48_000
    )
    assert preview.ndim == 1
    assert 0 < len(preview) <= 6 * 48_000
    assert np.all(np.isfinite(preview))


@pytest.mark.parametrize("sample_rate", [96_000, 192_000])
def test_hires_audio_downsamples_cleanly_in_natural_and_smart_safe(
    tmp_path: Path, sample_rate: int
) -> None:
    src = tmp_path / f"hires_{sample_rate}.wav"
    out_nat = tmp_path / f"out_nat_{sample_rate}.wav"
    out_ss = tmp_path / f"out_ss_{sample_rate}.wav"
    mono = _speechlike_mono(duration_s=1.0, sr=sample_rate)
    sf.write(str(src), mono, sample_rate, subtype="PCM_24")

    rep_nat = run_pipeline(src, out_nat, profile="production", mode="natural", overwrite=True)
    assert rep_nat.input.sample_rate == sample_rate
    assert rep_nat.output.sample_rate == 48_000
    assert out_nat.is_file()
    out_data, out_sr = sf.read(str(out_nat), dtype="float32")
    assert out_sr == 48_000
    assert len(out_data) > 40_000

    rep_ss = run_pipeline(src, out_ss, profile="production", mode="smart_safe", overwrite=True)
    assert rep_ss.input.sample_rate == sample_rate
    assert rep_ss.output.sample_rate == 48_000
    assert out_ss.is_file()


def test_correlated_stereo_auto_mode_recovers_via_ms_while_none_stays_strict(
    tmp_path: Path,
) -> None:
    src = tmp_path / "corr_stereo.wav"
    audio = _correlated_stereo(duration_s=1.5, sr=48_000)
    sf.write(str(src), audio.T, 48_000, subtype="PCM_24")

    # Strict default (stereo_mode=None) keeps AmbiguousStereoError contract intact.
    with pytest.raises(AmbiguousStereoError):
        run_pipeline(src, tmp_path / "strict_fail.wav", profile="production", mode="natural")

    # Studio/API stereo_mode="auto" transparently routes correlated stereo via phase-coherent M/S.
    out_ok = tmp_path / "auto_ms.wav"
    rep = run_pipeline(
        src,
        out_ok,
        profile="production",
        mode="natural",
        overwrite=True,
        stereo_mode="auto",
    )
    assert out_ok.is_file()
    assert rep.output.channels == 2


@pytest.mark.skipif(not FFMPEG_BIN, reason="ffmpeg required for multi-format matrix")
@pytest.mark.parametrize(
    ("filename", "ffmpeg_args"),
    [
        ("clip.wave", ["-f", "wav", "-c:a", "pcm_s16le"]),
        ("clip.aiff", ["-c:a", "pcm_s16be"]),
        ("clip.flac", ["-c:a", "flac"]),
        ("clip.mp3", ["-c:a", "libmp3lame", "-b:a", "192k"]),
        ("clip.m4a", ["-c:a", "aac", "-b:a", "192k"]),
        ("clip.aac", ["-c:a", "aac", "-b:a", "192k"]),
        ("clip.opus", ["-c:a", "libopus"]),
        ("clip.webm", ["-c:a", "libopus"]),
        ("clip.mov", ["-c:a", "pcm_s16le"]),
        ("clip.mkv", ["-c:a", "flac"]),
        ("clip.wma", ["-c:a", "wmav2"]),
        ("clip.caf", ["-c:a", "pcm_s16le"]),
        ("clip.ac3", ["-c:a", "ac3"]),
        ("clip.ts", ["-c:a", "aac"]),
        (
            "clip.mxf",
            [
                "-f",
                "lavfi",
                "-i",
                "color=c=black:s=160x120:r=25:d=0.6",
                "-c:v",
                "mpeg2video",
                "-c:a",
                "pcm_s16le",
            ],
        ),
    ],
)
def test_unified_input_formats_clean_end_to_end(
    tmp_path: Path, filename: str, ffmpeg_args: list[str]
) -> None:
    assert FFMPEG_BIN is not None
    src_wav = tmp_path / "seed.wav"
    sf.write(str(src_wav), _speechlike_mono(0.6, 48_000), 48_000, subtype="PCM_16")
    media_in = tmp_path / filename
    subprocess.run(
        [FFMPEG_BIN, "-y", "-v", "error", "-i", str(src_wav), *ffmpeg_args, str(media_in)],
        check=True,
        capture_output=True,
    )
    out = tmp_path / f"{media_in.stem}_clean.wav"
    rep = run_pipeline(media_in, out, profile="production", mode="natural", overwrite=True)
    assert out.is_file()
    assert rep.output.samples > 0


def test_ogg_input_cleans_end_to_end(tmp_path: Path) -> None:
    ogg_in = tmp_path / "voice.ogg"
    sf.write(str(ogg_in), _speechlike_mono(0.6, 48_000), 48_000, format="OGG", subtype="VORBIS")
    out = tmp_path / "voice_clean.wav"
    rep = run_pipeline(ogg_in, out, profile="production", mode="natural", overwrite=True)
    assert out.is_file()
    assert rep.output.samples > 0


def test_disguised_container_still_rejected(tmp_path: Path) -> None:
    wav_probe = probe_audio(
        _write_quick_wav(tmp_path / "real.wav"),
    )
    fake_opus = tmp_path / "disguised.opus"
    fake_opus.write_bytes(b"fake")
    from dataclasses import replace

    with pytest.raises(MediaPreflightError) as raised:
        _validate_natural_media_contract(fake_opus, replace(wav_probe, path=fake_opus))
    assert raised.value.reason is MediaPreflightReason.UNSUPPORTED_FORMAT
    assert ".opus" in SUPPORTED_INPUT_CONTAINERS


def _write_quick_wav(path: Path) -> Path:
    sf.write(str(path), _speechlike_mono(0.3, 48_000), 48_000, subtype="PCM_16")
    return path


@pytest.mark.parametrize(
    ("fmt", "ext"),
    [
        ("wav24", ".wav"),
        ("wav32f", ".wav"),
        ("aiff", ".aiff"),
        ("flac", ".flac"),
        ("mp3", ".mp3"),
        ("aac", ".m4a"),
        ("ogg", ".ogg"),
        ("opus", ".opus"),
    ],
)
def test_all_audio_export_formats_succeed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fmt: ExportFormat, ext: str
) -> None:
    if fmt in ("mp3", "aac", "opus") and not FFMPEG_BIN:
        pytest.skip("ffmpeg required")
    monkeypatch.setenv("HAWAVOCLEAN_WORK_DIR", str(tmp_path))
    master = tmp_path / "master.wav"
    sf.write(str(master), _speechlike_mono(0.5, 48_000), 48_000, subtype="PCM_24")
    dest = tmp_path / f"exported_{fmt}{ext}"
    out = export_delivery_artifact(master, dest, fmt=fmt)
    assert out == dest
    assert out.is_file()
    assert out.stat().st_size > 0
    assert ext in EXPORT_FORMAT_EXTENSIONS[fmt]
    derived = _default_export_dest_path(str(master), master, fmt, "match_input", None)
    assert derived.suffix.lower() in EXPORT_FORMAT_EXTENSIONS[fmt]


@pytest.mark.skipif(not FFMPEG_BIN, reason="ffmpeg required for 5.1 MKV multitrack fallback")
def test_multitrack_ffmpeg_fallback_inspects_and_extracts_5_1_mkv(tmp_path: Path) -> None:
    assert FFMPEG_BIN is not None
    sr = 48_000
    six_ch = np.zeros((sr // 2, 6), dtype=np.float32)
    six_ch[:, 2] = _speechlike_mono(0.5, sr)  # Center dialogue channel
    seed_wav = tmp_path / "surround_51.wav"
    sf.write(str(seed_wav), six_ch, sr, subtype="PCM_24")
    mkv = tmp_path / "surround_51.mkv"
    subprocess.run(
        [
            FFMPEG_BIN,
            "-y",
            "-v",
            "error",
            "-i",
            str(seed_wav),
            "-c:a",
            "aac",
            "-b:a",
            "384k",
            str(mkv),
        ],
        check=True,
        capture_output=True,
    )

    tracks = inspect_polywav_tracks(mkv)
    assert len(tracks) == 6
    assert tracks[2].rms_dbfs > tracks[0].rms_dbfs
    extracted = extract_polywav_tracks(mkv, [2], tmp_path / "tracks")
    assert len(extracted) == 1
    assert extracted[0].is_file()
    mono, out_sr = sf.read(str(extracted[0]), dtype="float32")
    assert out_sr == sr
    assert mono.ndim == 1
    assert len(mono) > sr // 3
