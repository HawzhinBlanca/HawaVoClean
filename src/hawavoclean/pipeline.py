"""Master processing pipeline: decode, segment, enhance, guard, finish, master, publish.

Every run recomputes every unit — there is no resume cache, so the audit
report always describes the run that produced it. The scratch workspace is
removed on success and survives only a genuine crash, for forensics.
"""

import hashlib
import math
import os
import platform
import time
from collections import Counter
from dataclasses import replace
from pathlib import Path
from typing import Any, cast

import numpy as np
import scipy
import soundfile

from hawavoclean import __version__
from hawavoclean.alignment.delay import estimate_gcc_phat_delay
from hawavoclean.assembly.stitch import assemble_channel_timeline, assemble_channel_timeline_into
from hawavoclean.assembly.validate import validate_assembled_timeline
from hawavoclean.audio.channels import (
    classify_channels,
    classify_channels_bounded,
    handle_channel_layout,
)
from hawavoclean.audio.decode import decode_audio, decode_audio_to_memmap
from hawavoclean.audio.delivery import (
    DeliveryPreset,
    apply_delivery_loudness,
    apply_delivery_loudness_streaming,
)
from hawavoclean.audio.encode import encode_audio, encode_audio_streaming
from hawavoclean.audio.probe import probe_audio
from hawavoclean.audio.types import AudioBuffer, AudioProbeResult, ChannelMode
from hawavoclean.config import HawaVoCleanConfig
from hawavoclean.enhancement.factory import resolve_core
from hawavoclean.enhancement.validate import validate_enhancer_output
from hawavoclean.enhancement.worker import (
    POOL_SIZE_ENV,
    EnhancementRun,
    EnhancementWorkerPool,
    IsolatedEnhancementWorker,
    UnitEnhancement,
    WorkerSpec,
    acquire_pool,
    configured_worker_hint,
    release_pool,
)
from hawavoclean.errors import (
    AmbiguousStereoError,
    HawaVoCleanError,
    InvalidUserInputError,
    MediaPreflightError,
    MediaPreflightReason,
    PreflightError,
    PublicationError,
    WorkerCrashError,
)
from hawavoclean.finishing.detect import (
    SpeechTiltReport,
    aggregate_speech_tilt,
    measure_speech_tilt,
)
from hawavoclean.finishing.limiter import (
    apply_lookahead_limiter,
    apply_lookahead_limiter_to_memmap,
)
from hawavoclean.finishing.loudness import (
    compute_static_master_gain,
    measure_loudness_and_peaks,
    measure_loudness_and_peaks_streaming,
)
from hawavoclean.finishing.safe_finish import safe_finish_speech_unit
from hawavoclean.guard.protocol import SpectralProbe
from hawavoclean.guard.spectral_probe import SpectralSignatureProbe
from hawavoclean.guard.verdict import GuardVerdict
from hawavoclean.hashing import hash_bytes, hash_file, hash_numpy
from hawavoclean.job import JobWorkspace
from hawavoclean.journal import JournalEvent
from hawavoclean.logging import get_logger
from hawavoclean.natural_contract import load_core_lock, load_natural_route_contract
from hawavoclean.paths import work_root
from hawavoclean.policy.continuity import (
    CONTINUITY_TAPER_ACTION,
    apply_continuity_taper,
    resolve_source_continuity,
)
from hawavoclean.policy.decision import UnitPolicyDecision, evaluate_unit_policy
from hawavoclean.progress import (
    PROGRESS_DECODE,
    PROGRESS_FINISH_ASSEMBLY,
    PROGRESS_FINISH_ENCODE,
    PROGRESS_FINISH_END,
    PROGRESS_FINISH_LIMITER,
    PROGRESS_FINISH_START,
    PROGRESS_PREFLIGHT,
    PROGRESS_PUBLISH,
    PROGRESS_SEGMENT,
    ProgressCallback,
    ProgressEvent,
    emit_progress,
    unit_progress,
)
from hawavoclean.provenance import deterministic_settings, runtime_versions
from hawavoclean.publication import public_output_path, publication_exists, publication_paths
from hawavoclean.release import REPORT_SCHEMA_VERSION
from hawavoclean.report.schema import (
    CoreMetadata,
    EnvironmentMetadata,
    GuardMetadata,
    HawaVoCleanReport,
    MediaStats,
    ReviewTimecode,
    UnitDecisionRecord,
    UnitSummary,
    current_build_metadata,
    current_release_metadata,
)
from hawavoclean.report.summary import generate_human_summary
from hawavoclean.report.writer import serialize_json_report
from hawavoclean.restoration import (
    BandwidthDetector,
    ProfileValidationError,
    RestorationConfig,
    RestorationGuard,
    RestorationPolicyManager,
    RestorationReport,
    RestorationSegmentCounts,
    SegmentRestorationDecision,
    load_speaker_profile,
)
from hawavoclean.runtime import active_device
from hawavoclean.segmentation.types import SpeechUnit
from hawavoclean.segmentation.utterances import build_speech_units
from hawavoclean.source_pin import PinnedSource

logger = get_logger("pipeline")

MAX_INPUT_FILE_BYTES = 8 * 1024**3
MAX_INPUT_DURATION_S = 6 * 60 * 60.0
MAX_INPUT_CHANNELS = 2
MAX_INGEST_SAMPLE_RATE = 384_000
UNIT_SLICE_DIR_ENV = "HAWAVOCLEAN_UNIT_SLICE_DIR"

# Every Natural job decodes through the independently bounded, disk-backed
# decoder. Above 64 MiB of *actual* decoded PCM, later file-length stages and
# mastering also switch to disk/streaming implementations. This is ~5.6
# minutes of 48 kHz stereo and keeps ordinary short DSP on its byte-pinned fast
# path without trusting container metadata to choose a memory-safe decoder.
# Tests may monkeypatch the threshold to exercise both downstream paths on one
# small fixture.
NATURAL_STREAMING_THRESHOLD_BYTES = 64 * 1024 * 1024
NATURAL_STREAMING_WORKER_BATCH_UNITS = 8
NATURAL_STREAMING_MAX_WORKERS = 2


def _natural_worker_limit(
    requested: int,
    *,
    streaming: bool,
    device: str = "cpu",
    explicit_override: bool = False,
) -> int:
    """Cap model concurrency for long streaming jobs and single-GPU neural cores."""
    limit = min(requested, NATURAL_STREAMING_MAX_WORKERS) if streaming else requested
    if device in {"mps", "cuda"} and not explicit_override:
        return 1
    return limit


def _create_audio_memmap(
    path: Path,
    channels: int,
    samples: int,
) -> np.memmap[Any, np.dtype[np.float32]]:
    """Create an exact-size planar float32 stage inside a job workspace."""
    if path.exists():
        raise PreflightError(f"Audio scratch stage already exists: {path}")
    byte_count = channels * samples * np.dtype(np.float32).itemsize
    with open(path, "xb") as handle:
        handle.truncate(byte_count)
        handle.flush()
        os.fsync(handle.fileno())
    return np.memmap(path, dtype=np.float32, mode="r+", shape=(channels, samples))


def _close_audio_memmaps(mappings: list[np.ndarray[Any, np.dtype[np.float32]]]) -> None:
    """Flush and close each unique numpy mapping before Windows cleanup."""
    seen: set[int] = set()
    for value in reversed(mappings):
        base: Any = value
        while getattr(base, "base", None) is not None and not isinstance(base, np.memmap):
            base = base.base
        if not isinstance(base, np.memmap) or id(base) in seen:
            continue
        seen.add(id(base))
        base.flush()
        cast(Any, base)._mmap.close()  # numpy exposes no public close API
    mappings.clear()


def _release_audio_memmap(
    mapping: np.memmap[Any, np.dtype[np.float32]],
    registry: list[np.ndarray[Any, np.dtype[np.float32]]],
) -> None:
    """Close and unlink a consumed scratch stage before the next stage grows."""
    filename = Path(str(mapping.filename))
    mapping.flush()
    cast(Any, mapping)._mmap.close()  # numpy exposes no public close API
    registry[:] = [candidate for candidate in registry if candidate is not mapping]
    filename.unlink(missing_ok=True)


_STREAM_STAGE_CHUNK_SAMPLES = 512 * 1024


def _apply_declip_streaming(
    src: np.ndarray[Any, np.dtype[np.float32]],
    sample_rate: int,
    dst: np.memmap[Any, np.dtype[np.float32]],
    *,
    chunk_samples: int = _STREAM_STAGE_CHUNK_SAMPLES,
) -> int:
    """Chunk-streamed pre-enhancement declip with overlap-discard so RAM stays bounded."""
    from hawavoclean.finishing.pro_repair import apply_declip

    channels, total = int(src.shape[0]), int(src.shape[1])
    overlap = 64
    total_clips = 0
    for start in range(0, total, chunk_samples):
        end = min(total, start + chunk_samples)
        lo = max(0, start - overlap)
        hi = min(total, end + overlap)
        chunk = np.ascontiguousarray(src[:, lo:hi], dtype=np.float32)
        repaired, clips = apply_declip(chunk, sample_rate)
        total_clips += clips
        dst[:, start:end] = repaired[:, start - lo : end - lo]
    dst.flush()
    _ = channels
    return total_clips


def _apply_hpf_streaming(
    src: np.ndarray[Any, np.dtype[np.float32]],
    sample_rate: int,
    cutoff_hz: float,
    dst: np.memmap[Any, np.dtype[np.float32]],
    *,
    chunk_samples: int = _STREAM_STAGE_CHUNK_SAMPLES,
) -> None:
    """Chunk-streamed zero-phase HPF with overlap-discard so multi-hour files stay O(1) RAM."""
    from hawavoclean.finishing.repair import remove_dc_subsonic

    channels, total = int(src.shape[0]), int(src.shape[1])
    overlap = min(8192, max(256, int(round(sample_rate * 0.15))))
    for start in range(0, total, chunk_samples):
        end = min(total, start + chunk_samples)
        lo = max(0, start - overlap)
        hi = min(total, end + overlap)
        for ch in range(channels):
            chunk = np.ascontiguousarray(src[ch, lo:hi], dtype=np.float32)
            filtered = remove_dc_subsonic(chunk, sample_rate, cutoff_hz=cutoff_hz)
            dst[ch, start:end] = filtered[start - lo : end - lo]
    dst.flush()


def _apply_pro_repair_streaming(
    src: np.ndarray[Any, np.dtype[np.float32]],
    sample_rate: int,
    options: Any,
    dst: np.memmap[Any, np.dtype[np.float32]],
    *,
    chunk_samples: int = _STREAM_STAGE_CHUNK_SAMPLES,
) -> list[str]:
    """Chunk-streamed surgical repair (deplosive/mouth_declick) with overlap-discard."""
    from hawavoclean.finishing.pro_repair import apply_pro_repair_chain

    total = int(src.shape[1])
    overlap = min(8192, max(512, int(round(sample_rate * 0.10))))
    seen_actions: list[str] = []
    for start in range(0, total, chunk_samples):
        end = min(total, start + chunk_samples)
        lo = max(0, start - overlap)
        hi = min(total, end + overlap)
        chunk = np.ascontiguousarray(src[:, lo:hi], dtype=np.float32)
        repaired, actions = apply_pro_repair_chain(chunk, sample_rate, options)
        for act in actions:
            if act not in seen_actions:
                seen_actions.append(act)
        dst[:, start:end] = repaired[:, start - lo : end - lo]
    dst.flush()
    return seen_actions


def _apply_room_tone_floor_streaming(
    orig: np.ndarray[Any, np.dtype[np.float32]],
    cleaned: np.ndarray[Any, np.dtype[np.float32]],
    sample_rate: int,
    target_floor_db: float,
    dst: np.memmap[Any, np.dtype[np.float32]],
    *,
    chunk_samples: int = _STREAM_STAGE_CHUNK_SAMPLES,
) -> None:
    """Chunk-streamed room-tone floor extraction + synthesis for multi-hour memmaps."""
    from hawavoclean.finishing.pro_repair import _extract_ambient_profile, _synthesize_room_tone

    channels, total = int(cleaned.shape[0]), int(cleaned.shape[1])
    if total < 64 or channels == 0:
        dst[:, :] = cleaned[:, :]
        dst.flush()
        return

    # Sample up to 30 seconds across start/middle/end to estimate ambient spectrum in O(1) RAM.
    sample_win = min(total, max(1024, sample_rate * 10))
    anchors = (
        [0]
        if total <= sample_win
        else sorted({0, max(0, (total - sample_win) // 2), max(0, total - sample_win)})
    )
    target_rms = float(10.0 ** (max(target_floor_db, -300.0) / 20.0))

    profiles: list[tuple[np.ndarray[Any, np.dtype[np.float64]], float] | None] = []
    for ch in range(channels):
        orig_seg = np.concatenate(
            [
                orig[ch, a : min(total, a + sample_win)].astype(np.float64, copy=False)
                for a in anchors
            ]
        )
        clean_seg = np.concatenate(
            [
                cleaned[ch, a : min(total, a + sample_win)].astype(np.float64, copy=False)
                for a in anchors
            ]
        )
        prof = _extract_ambient_profile(orig_seg, clean_seg, sample_rate)
        if prof is None:
            profiles.append(None)
            continue
        mag_profile, _ambient_rms, cleaned_floor_rms = prof
        if cleaned_floor_rms >= target_rms:
            profiles.append(None)
            continue
        fill_rms = math.sqrt(
            max(0.0, target_rms * target_rms - cleaned_floor_rms * cleaned_floor_rms)
        )
        profiles.append((mag_profile, fill_rms) if fill_rms > 1e-8 else None)

    for start in range(0, total, chunk_samples):
        end = min(total, start + chunk_samples)
        n = end - start
        for ch in range(channels):
            blk = cleaned[ch, start:end].astype(np.float64, copy=True)
            ch_prof = profiles[ch]
            if ch_prof is not None:
                mag_profile, fill_rms = ch_prof
                bed = _synthesize_room_tone(
                    mag_profile, n, fill_rms, f"hawavoclean:rt:ch_{ch}:{start}"
                )
                blk += bed
            dst[ch, start:end] = np.ascontiguousarray(blk, dtype=np.float32)
    dst.flush()


def _stream_wav_into_memmap(
    wav_path: Path,
    dst: np.memmap[Any, np.dtype[np.float32]],
    *,
    chunk_samples: int = _STREAM_STAGE_CHUNK_SAMPLES,
) -> None:
    """Stream-copy a WAV file into a planar float32 memmap in bounded RAM."""
    offset = 0
    total = int(dst.shape[1])
    with soundfile.SoundFile(str(wav_path), mode="r") as reader:
        while offset < total:
            block = reader.read(
                frames=min(chunk_samples, total - offset), dtype="float32", always_2d=True
            )
            if block.size == 0:
                break
            n = int(block.shape[0])
            dst[:, offset : offset + n] = block.T
            offset += n
    dst.flush()


def _apply_tonal_restoration_streaming(
    src: np.ndarray[Any, np.dtype[np.float32]],
    sample_rate: int,
    max_tonal_gain_db: float,
    dst: np.memmap[Any, np.dtype[np.float32]],
    *,
    chunk_samples: int = _STREAM_STAGE_CHUNK_SAMPLES,
) -> bool:
    """Measure tilt on bounded sampled windows and apply chunked tonal restoration."""
    from hawavoclean.finishing.detect import (
        TILT_MAX_BRILLIANCE_LIFT_DB,
        TILT_MAX_LOW_CUT_DB,
        TILT_MAX_LOW_LIFT_DB,
        TILT_MAX_PRESENCE_LIFT_DB,
        aggregate_speech_tilt,
        measure_speech_tilt,
    )
    from hawavoclean.finishing.eq import apply_tonal_restoration, solve_tonal_gains
    from hawavoclean.runtime import evict_memmap_pages

    channels, total = int(src.shape[0]), int(src.shape[1])
    sample_win = min(total, max(1024, sample_rate * 10))
    anchors = (
        [0]
        if total <= sample_win
        else sorted({0, max(0, (total - sample_win) // 2), max(0, total - sample_win)})
    )
    tilts = [
        measure_speech_tilt(
            np.concatenate(
                [
                    np.ascontiguousarray(src[ch, a : min(total, a + sample_win)], dtype=np.float32)
                    for a in anchors
                ]
            ),
            sample_rate,
        )
        for ch in range(channels)
    ]
    agg_tilt = aggregate_speech_tilt(tilts)
    if not (agg_tilt.measured and agg_tilt.is_correction):
        return False

    cap = float(max_tonal_gain_db)
    low_g, pres_g, bril_g = solve_tonal_gains(
        sample_rate,
        agg_tilt.low_shelf_db,
        agg_tilt.presence_db,
        agg_tilt.brilliance_db,
        max_low_cut_db=min(TILT_MAX_LOW_CUT_DB, cap),
        max_low_lift_db=min(TILT_MAX_LOW_LIFT_DB, cap),
        max_presence_db=min(TILT_MAX_PRESENCE_LIFT_DB, cap),
        max_brilliance_db=min(TILT_MAX_BRILLIANCE_LIFT_DB, cap),
    )
    overlap = min(8192, max(512, int(round(sample_rate * 0.15))))
    for start in range(0, total, chunk_samples):
        end = min(total, start + chunk_samples)
        lo = max(0, start - overlap)
        hi = min(total, end + overlap)
        for ch in range(channels):
            chunk = np.ascontiguousarray(src[ch, lo:hi], dtype=np.float32)
            filtered = apply_tonal_restoration(
                chunk, sample_rate, low_g, pres_g, bril_g, max_abs_gain_db=cap
            )
            dst[ch, start:end] = filtered[start - lo : end - lo]
        evict_memmap_pages(src, start, end)
        evict_memmap_pages(dst, start, end)
    dst.flush()
    return True


def _apply_deess_streaming(
    src: np.ndarray[Any, np.dtype[np.float32]],
    sample_rate: int,
    max_reduction_db: float,
    dst: np.memmap[Any, np.dtype[np.float32]],
    *,
    chunk_samples: int = _STREAM_STAGE_CHUNK_SAMPLES,
) -> None:
    """Chunk-streamed split-band de-esser with overlap-discard."""
    from hawavoclean.finishing.deess import apply_split_band_deesser
    from hawavoclean.runtime import evict_memmap_pages

    channels, total = int(src.shape[0]), int(src.shape[1])
    overlap = min(8192, max(512, int(round(sample_rate * 0.10))))
    for start in range(0, total, chunk_samples):
        end = min(total, start + chunk_samples)
        lo = max(0, start - overlap)
        hi = min(total, end + overlap)
        for ch in range(channels):
            chunk = np.ascontiguousarray(src[ch, lo:hi], dtype=np.float32)
            deessed, _ = apply_split_band_deesser(
                chunk, sample_rate, max_reduction_db=max_reduction_db
            )
            dst[ch, start:end] = deessed[start - lo : end - lo]
        evict_memmap_pages(src, start, end)
        evict_memmap_pages(dst, start, end)
    dst.flush()


def _apply_level_rider_streaming(
    src: np.ndarray[Any, np.dtype[np.float32]],
    sample_rate: int,
    max_gain_reduction_db: float,
    dst: np.memmap[Any, np.dtype[np.float32]],
    *,
    chunk_samples: int = _STREAM_STAGE_CHUNK_SAMPLES,
) -> None:
    """Chunk-streamed dialogue leveler with overlap-discard."""
    from hawavoclean.finishing.dynamics import apply_dialogue_leveler
    from hawavoclean.runtime import evict_memmap_pages

    channels, total = int(src.shape[0]), int(src.shape[1])
    overlap = min(24000, max(1024, int(round(sample_rate * 0.50))))
    for start in range(0, total, chunk_samples):
        end = min(total, start + chunk_samples)
        lo = max(0, start - overlap)
        hi = min(total, end + overlap)
        for ch in range(channels):
            chunk = np.ascontiguousarray(src[ch, lo:hi], dtype=np.float32)
            leveled, _ = apply_dialogue_leveler(
                chunk, sample_rate, max_gain_reduction_db=max_gain_reduction_db
            )
            dst[ch, start:end] = leveled[start - lo : end - lo]
        evict_memmap_pages(src, start, end)
        evict_memmap_pages(dst, start, end)
    dst.flush()


def _scan_audio_safety_streaming(
    data: np.ndarray[Any, np.dtype[np.float32]],
    *,
    max_peak: float = 1.05,
    chunk_samples: int = _STREAM_STAGE_CHUNK_SAMPLES,
) -> tuple[bool, str]:
    """Verify non-emptiness, finiteness, and peak ceiling over a full memmap in O(1) RAM."""
    from hawavoclean.runtime import evict_memmap_pages

    total = int(data.shape[-1])
    if data.size == 0 or total == 0:
        return False, "master audio is empty"
    peak = 0.0
    for start in range(0, total, chunk_samples):
        end = min(total, start + chunk_samples)
        blk = data[:, start:end] if data.ndim == 2 else data[start:end]
        if not np.all(np.isfinite(blk)):
            return False, "NaN or Inf detected in master audio"
        blk_peak = float(np.max(np.abs(blk)))
        if blk_peak > peak:
            peak = blk_peak
        evict_memmap_pages(data, start, end)
    if peak > max_peak:
        return False, f"clipping detected: peak {peak:.3f} > {max_peak}"
    return True, "full-file safety scan passed"


_SMART_SAFE_STREAM_CHUNK_S = 20.0
_SMART_SAFE_STREAM_OVERLAP_S = 1.0
_STREAM_RENDER_BUDGET_EXCEEDED = "Full-length render exceeds the measured processing budget."


def _render_smart_safe_streaming(
    *,
    engine: Any,
    route_name: Any,
    source_2d: np.ndarray[Any, np.dtype[np.float32]],
    source_sr: int,
    target_sr: int,
    dst: np.memmap[Any, np.dtype[np.float32]],
    stereo_mode: str | None,
    speaker_id: str | None,
    allow_research_restore: bool,
    on_progress: ProgressCallback | None = None,
    render_deadline: float | None = None,
) -> str | None:
    """Stream-render a Smart Safe route into a planar target_sr memmap with overlap-add."""
    from hawavoclean.audio.multitrack import decode_mid_side, denoise_side_channel, encode_mid_side
    from hawavoclean.audio.resample import resample_audio
    from hawavoclean.runtime import evict_memmap_pages

    channels, src_total = int(source_2d.shape[0]), int(source_2d.shape[1])
    dst_total = int(dst.shape[1])
    chunk_len = max(int(round(_SMART_SAFE_STREAM_CHUNK_S * target_sr)), 1)
    overlap = min(int(round(_SMART_SAFE_STREAM_OVERLAP_S * target_sr)), chunk_len // 4)
    hop = max(chunk_len - overlap, 1)
    src_pad = max(64, int(round(0.05 * source_sr))) if source_sr != target_sr else 0

    def _slice_at_target_sr(dst_start: int, dst_end: int) -> np.ndarray[Any, np.dtype[np.float32]]:
        want = dst_end - dst_start
        if source_sr == target_sr:
            return np.ascontiguousarray(source_2d[:, dst_start:dst_end], dtype=np.float32)
        ratio = source_sr / float(target_sr)
        src_start = int(math.floor(dst_start * ratio))
        src_end = int(math.ceil(dst_end * ratio))
        lo = max(0, src_start - src_pad)
        hi = min(src_total, src_end + src_pad)
        raw_blk = np.ascontiguousarray(source_2d[:, lo:hi], dtype=np.float32)
        expected_total_out = max(1, int(round((hi - lo) * target_sr / float(source_sr))))
        res = resample_audio(raw_blk, source_sr, target_sr, target_samples=expected_total_out)
        trim_lo = int(round((src_start - lo) * target_sr / float(source_sr)))
        sliced = res[:, trim_lo : trim_lo + want]
        if sliced.shape[1] < want:
            padded = np.zeros((channels, want), dtype=np.float32)
            padded[:, : sliced.shape[1]] = sliced
            return padded
        return np.ascontiguousarray(sliced[:, :want], dtype=np.float32)

    def _render_block(
        blk_2d: np.ndarray[Any, np.dtype[np.float32]],
    ) -> tuple[np.ndarray[Any, np.dtype[np.float32]], str | None]:
        want = int(blk_2d.shape[1])
        if stereo_mode == "true_stereo_ms" and blk_2d.shape[0] == 2:
            mid_in, side_in = encode_mid_side(blk_2d[0], blk_2d[1])
            mid_out, err = engine.render_route_audio(
                route_name,
                mid_in,
                target_sr,
                speaker_profile_id=speaker_id,
                allow_research_restore=allow_research_restore,
            )
            side_out = denoise_side_channel(side_in, target_sr)
            n_target = min(len(mid_out), len(side_out))
            l_out, r_out = decode_mid_side(mid_out[:n_target], side_out[:n_target])
            out_2d = np.ascontiguousarray(np.vstack((l_out, r_out)), dtype=np.float32)
        elif stereo_mode == "dual_mono_same" and blk_2d.shape[0] == 2:
            mono_in = np.ascontiguousarray(0.5 * (blk_2d[0] + blk_2d[1]), dtype=np.float32)
            mono_out, err = engine.render_route_audio(
                route_name,
                mono_in,
                target_sr,
                speaker_profile_id=speaker_id,
                allow_research_restore=allow_research_restore,
            )
            out_2d = np.ascontiguousarray(np.vstack((mono_out, mono_out)), dtype=np.float32)
        else:
            rendered, err = engine.render_route_audio(
                route_name,
                blk_2d,
                target_sr,
                speaker_profile_id=speaker_id,
                allow_research_restore=allow_research_restore,
            )
            out_2d = rendered if rendered.ndim == 2 else rendered.reshape(1, -1)
            out_2d = np.ascontiguousarray(out_2d, dtype=np.float32)

        if out_2d.shape[1] != want:
            fitted = np.zeros((channels, want), dtype=np.float32)
            n_copy = min(want, int(out_2d.shape[1]))
            fitted[:, :n_copy] = out_2d[:, :n_copy]
            out_2d = fitted
        return out_2d, err

    covered = 0
    pos = 0
    chunk_idx = 0
    render_started = time.monotonic()
    while pos < dst_total:
        if render_deadline is not None:
            now = time.monotonic()
            if now >= render_deadline:
                return _STREAM_RENDER_BUDGET_EXCEEDED
            if chunk_idx >= 2:
                estimated_completion = render_started + (now - render_started) * dst_total / covered
                if estimated_completion > render_deadline:
                    return _STREAM_RENDER_BUDGET_EXCEEDED
        stop = min(pos + chunk_len, dst_total)
        blk_in = _slice_at_target_sr(pos, stop)
        blk_out, err = _render_block(blk_in)
        if err is not None:
            return err

        fade = max(0, min(covered - pos, stop - pos)) if chunk_idx > 0 else 0
        if fade > 0:
            t = np.linspace(0.0, np.pi, fade, endpoint=True, dtype=np.float32)
            fade_in = (0.5 * (1.0 - np.cos(t))).astype(np.float32)
            fade_out = (1.0 - fade_in).astype(np.float32)
            existing = np.asarray(dst[:, pos : pos + fade], dtype=np.float32)
            dst[:, pos : pos + fade] = existing * fade_out + blk_out[:, :fade] * fade_in
            if stop - pos > fade:
                dst[:, pos + fade : stop] = blk_out[:, fade:]
        else:
            dst[:, pos:stop] = blk_out

        evict_memmap_pages(dst, pos, stop)
        if source_sr == target_sr:
            evict_memmap_pages(source_2d, pos, stop)
        covered = stop
        chunk_idx += 1
        if on_progress is not None:
            frac = min(1.0, covered / float(max(dst_total, 1)))
            emit_progress(
                on_progress,
                ProgressEvent(
                    "enhance",
                    round(0.70 + 0.14 * frac, 3),
                    f"Rendering full master ({route_name}, {int(frac * 100)}%)",
                ),
            )
        if stop >= dst_total:
            break
        pos += hop

    dst.flush()
    return None


# Validate both the user-facing extension and the probed container. This
# refuses renamed or polyglot media instead of passing an ambiguous source to
# a decoder chosen by suffix. MP4 intentionally allows a video stream: only
# the selected audio stream is decoded later.
SUPPORTED_INPUT_CONTAINERS: dict[str, frozenset[str]] = {
    ".wav": frozenset({"wav", "wavex"}),
    ".wave": frozenset({"wav", "wavex"}),
    ".aif": frozenset({"aiff"}),
    ".aiff": frozenset({"aiff"}),
    ".aifc": frozenset({"aiff"}),
    ".flac": frozenset({"flac"}),
    ".mp3": frozenset({"mp3", "mpeg"}),
    ".m4a": frozenset({"mov", "mp4", "m4a", "3gp", "3g2", "mj2"}),
    ".mp4": frozenset({"mov", "mp4", "m4a", "3gp", "3g2", "mj2"}),
    ".mov": frozenset({"mov", "mp4", "m4a", "3gp", "3g2", "mj2"}),
    ".m4b": frozenset({"mov", "mp4", "m4a", "3gp", "3g2", "mj2"}),
    ".m4v": frozenset({"mov", "mp4", "m4a", "3gp", "3g2", "mj2"}),
    ".3gp": frozenset({"mov", "mp4", "m4a", "3gp", "3g2", "mj2"}),
    ".aac": frozenset({"aac"}),
    ".ogg": frozenset({"ogg"}),
    ".oga": frozenset({"ogg"}),
    ".opus": frozenset({"ogg"}),
    ".webm": frozenset({"matroska", "webm"}),
    ".mkv": frozenset({"matroska", "webm"}),
    ".mka": frozenset({"matroska", "webm"}),
    ".mxf": frozenset({"mxf"}),
    ".wma": frozenset({"asf"}),
    ".caf": frozenset({"caf"}),
    ".ac3": frozenset({"ac3"}),
    ".ts": frozenset({"mpegts"}),
}

FINAL_DECISION_BY_VERDICT: dict[GuardVerdict, str] = {
    GuardVerdict.UNVERIFIED: "original_unverified",
    GuardVerdict.ERROR: "original_error",
    GuardVerdict.REVERT: "original_reverted",
}


def _source_identity(path: Path) -> tuple[int, int, int, int]:
    """Cheap identity used to detect ordinary source mutation during probe."""
    try:
        value = path.stat()
    except OSError as exc:
        raise MediaPreflightError(
            MediaPreflightReason.NOT_FOUND,
            f"Input audio file does not exist or cannot be read: {path}",
        ) from exc
    return (int(value.st_dev), int(value.st_ino), int(value.st_size), int(value.st_mtime_ns))


def _validate_natural_media_contract(path: Path, media: AudioProbeResult) -> None:
    """Validate the formats and metadata the production Natural path supports."""
    if media.path.resolve() != path.resolve():
        raise MediaPreflightError(
            MediaPreflightReason.SOURCE_CHANGED,
            "Probe result belongs to a different source file.",
        )
    if len(media.sha256) != 64 or any(char not in "0123456789abcdef" for char in media.sha256):
        raise MediaPreflightError(
            MediaPreflightReason.MALFORMED_METADATA,
            "Probe result does not contain a lowercase SHA-256 source identity.",
        )
    suffix = path.suffix.lower()
    allowed_containers = SUPPORTED_INPUT_CONTAINERS.get(suffix)
    if allowed_containers is None:
        supported = ", ".join(sorted(SUPPORTED_INPUT_CONTAINERS))
        raise MediaPreflightError(
            MediaPreflightReason.UNSUPPORTED_FORMAT,
            f"Unsupported input extension {suffix or '<none>'!r}. Supported extensions: {supported}.",
        )

    format_tokens = frozenset(
        token.strip().lower() for token in media.format_name.split(",") if token.strip()
    )
    if not format_tokens or format_tokens.isdisjoint(allowed_containers):
        raise MediaPreflightError(
            MediaPreflightReason.UNSUPPORTED_FORMAT,
            f"Input {path.name!r} claims {suffix} but probes as {media.format_name!r}; "
            "renamed or unsupported containers are refused.",
        )
    if media.channels not in (1, 2):
        raise MediaPreflightError(
            MediaPreflightReason.UNSUPPORTED_CHANNEL_LAYOUT,
            f"Input has {media.channels} channels; only mono and stereo are supported.",
        )
    if not math.isfinite(media.duration_s) or media.duration_s <= 0.0:
        raise MediaPreflightError(
            MediaPreflightReason.MALFORMED_METADATA,
            f"Input duration must be a positive finite value, got {media.duration_s!r}.",
        )
    if media.duration_s > MAX_INPUT_DURATION_S:
        raise MediaPreflightError(
            MediaPreflightReason.DURATION_LIMIT,
            f"Input duration is {media.duration_s:.3f}s; the maximum is six hours.",
        )
    if media.samples <= 0 or media.sample_rate <= 0:
        raise MediaPreflightError(
            MediaPreflightReason.MALFORMED_METADATA,
            "Input sample count and sample rate must both be positive.",
        )
    if media.samples > int(MAX_INPUT_DURATION_S * media.sample_rate):
        raise MediaPreflightError(
            MediaPreflightReason.DURATION_LIMIT,
            "Input sample count exceeds six hours at the declared sample rate.",
        )
    if media.bit_depth is not None and not 1 <= media.bit_depth <= 64:
        raise MediaPreflightError(
            MediaPreflightReason.MALFORMED_METADATA,
            f"Input bit depth is outside the supported metadata range: {media.bit_depth!r}.",
        )
    if media.audio_stream_index < 0 or media.audio_stream_index > 1024:
        raise MediaPreflightError(
            MediaPreflightReason.RESOURCE_BOMB,
            f"Audio stream index is outside the supported range: {media.audio_stream_index!r}.",
        )


def _preflight_destination(in_path: Path, out_path: Path, overwrite: bool) -> None:
    """Refuse destinations that would destroy the source or cannot be written,
    BEFORE decoding a single sample.

    - output == input (or a report sidecar == input) would overwrite the
      source: the one thing this tool promises never to do.
    - an existing destination without --overwrite is refused here, not after
      minutes of processing.
    - an unwritable destination directory is refused here, cleanly.
    """
    # The published master is a RIFF/WAVE stream, so the name has to say so.
    # ``-o take.mp3`` used to succeed: the file was WAVE, ``file`` reported
    # "WAVE audio, Microsoft PCM, 24 bit", and every consumer that trusts the
    # extension -- players, DAWs, an ffmpeg step keyed on suffix -- would have
    # been handed a mislabelled file. The server already refuses this with
    # "output_path must end in .wav"; the two surfaces now agree.
    if out_path.suffix.lower() != ".wav":
        raise PublicationError(
            f"Output must be a .wav file, got {out_path.name!r}. "
            "The published master is RIFF/WAVE audio and the name has to match."
        )
    # An existing directory here otherwise surfaced as "Incomplete legacy
    # output triplet cannot be migrated safely", which describes the
    # publisher's internal state rather than what the caller did.
    if out_path.is_dir():
        raise PublicationError(
            f"Output path is a directory: {out_path}. Give the path of the .wav to write."
        )

    sidecars = publication_paths(out_path).public
    for candidate in sidecars:
        if candidate == in_path:
            raise PublicationError(
                f"Refusing to write output over the input: {in_path}. "
                "Choose a different output path."
            )
    if not overwrite and publication_exists(out_path):
        raise PublicationError(
            f"Destination output file already exists and overwrite=False: {out_path} "
            "(pass --overwrite to replace it)"
        )
    try:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        probe_file = out_path.parent / f".hawavoclean-writable-{os.getpid()}"
        probe_file.write_bytes(b"")
        probe_file.unlink()
    except OSError as e:
        raise PublicationError(
            f"Destination directory is not writable: {out_path.parent} ({e})"
        ) from e


def _load_core_lock(core_id: str) -> tuple[dict[str, Any], str]:
    """Compatibility wrapper around the shared model-cold route contract."""

    return load_core_lock(core_id)


def run_pipeline(
    input_path: Path | str,
    output_path: Path | str,
    config: HawaVoCleanConfig | None = None,
    config_path: Path | str | None = None,
    profile: str = "production",
    overwrite: bool = False,
    probe_override: SpectralProbe | None = None,
    on_progress: ProgressCallback | None = None,
    mode: str = "natural",
    speaker_id: str | None = None,
    cutoff: str = "auto",
    cutoff_hz: float | None = None,
    profiles_dir: str | Path = "profiles",
    clean_only: bool = False,
    original_input_path: Path | str | None = None,
    allow_research_restore: bool = False,
    ambience_floor_db: float | None = None,
    delivery_preset: DeliveryPreset | None = None,
    pro_repair: dict[str, bool] | None = None,
    stereo_mode: str | None = None,
    hpf_enabled: bool | None = None,
    hpf_cutoff_hz: float | None = None,
    *,
    smart_safe_render_deadline: float | None = None,
) -> HawaVoCleanReport:
    """Execute the complete end-to-end HawaVoClean pipeline.

    ``on_progress`` (optional) receives a :class:`ProgressEvent` at every
    stage boundary; exceptions it raises are logged and ignored.
    """
    raw_in_path = Path(input_path).resolve()
    in_path = (
        Path(original_input_path).resolve() if original_input_path is not None else raw_in_path
    )
    out_path = public_output_path(output_path)

    if mode not in ("natural", "restore", "smart_safe"):
        raise InvalidUserInputError(
            f"Unknown processing mode: '{mode}' (expected natural|restore|smart_safe)"
        )
    if mode == "restore" and not speaker_id:
        raise InvalidUserInputError("Restore mode requires an explicit --speaker-id <ID>")
    if mode == "restore" and speaker_id:
        # Fail on a bad speaker id NOW, not at step 10.5. The profile used to
        # be looked up only when restoration ran, which is after decode,
        # segmentation and the enhancement of every unit -- so a typo in
        # --speaker-id cost the user the entire enhancement pass before
        # admitting the id was never going to resolve.
        if speaker_id not in ("source", "none"):
            try:
                load_speaker_profile(speaker_id, profiles_root=profiles_dir)
            except ProfileValidationError as exc:
                raise InvalidUserInputError(str(exc)) from exc

        # R2.1: Quarantine current Restore behind an unmistakable research boundary.
        # Production profiles follow capability status (blocked) and reject unqualified
        # loose checkpoints/profiles unless research evaluation is explicitly enabled.
        allow_research = (
            allow_research_restore or os.environ.get("HAWAVOCLEAN_ALLOW_RESEARCH_RESTORE") == "1"
        )
        if profile != "development" and not allow_research:
            raise InvalidUserInputError(
                f"Production restoration capability is BLOCKED for profile '{profile}': No qualified signed "
                f"Sorani Restore pack is installed. Loose research checkpoints and profiles are quarantined "
                f"behind research boundaries and cannot enter a production job or report (pass "
                f"allow_research_restore=True or use profile='development' for research evaluation)."
            )
    if cutoff not in ("auto", "manual"):
        raise InvalidUserInputError(f"Unknown cutoff mode: '{cutoff}' (expected auto|manual)")
    if stereo_mode is not None and stereo_mode not in (
        "auto",
        "dual_mono_same",
        "split_speakers",
        "true_stereo_ms",
    ):
        raise InvalidUserInputError(
            f"Unknown stereo_mode: '{stereo_mode}' "
            "(expected auto|dual_mono_same|split_speakers|true_stereo_ms)"
        )
    if hpf_cutoff_hz is not None and (
        isinstance(hpf_cutoff_hz, bool)
        or not math.isfinite(hpf_cutoff_hz)
        or not 20.0 <= float(hpf_cutoff_hz) <= 250.0
    ):
        raise InvalidUserInputError(
            f"hpf_cutoff_hz must be a finite number between 20.0 and 250.0 Hz, got {hpf_cutoff_hz!r}"
        )
    if cutoff == "manual" and cutoff_hz is None:
        raise InvalidUserInputError("--cutoff manual requires an explicit --cutoff-hz <Hz>")
    # An explicit frequency *is* manual selection. Deriving the mode here keeps
    # the report's cutoff_mode truthful whichever way the caller spelled it,
    # instead of recording "auto" over an operator-asserted boundary.
    cutoff = "manual" if cutoff_hz is not None else "auto"

    logger.info(
        f"Starting HawaVoClean pipeline on {in_path} -> {out_path} [profile={profile}, mode={mode}]"
    )
    _preflight_destination(in_path, out_path, overwrite)

    # 1. Configuration, calibration, and core provenance preflight
    contract = load_natural_route_contract(
        profile,
        config=config,
        config_path=config_path,
    )
    config = contract.config
    calib_data = contract.calibration
    active_guard_cfg = contract.active_guard
    core_lock = contract.core_lock
    core_lock_sha256 = contract.core_lock_sha256

    # 2. Pin, then probe. The user-facing pathname is never reopened by a
    # parser or decoder after validation: one safely opened regular file is
    # copied through a bounded buffer into private scratch, hashed as copied,
    # frozen, and used by ffprobe/FFmpeg/soundfile for the rest of the job.
    # Replacing or rewriting the original path after this point cannot mix
    # report identity from one file with decoded samples from another.
    pinned = PinnedSource.create(
        raw_in_path,
        staging_root=work_root(),
        max_file_size_bytes=MAX_INPUT_FILE_BYTES,
    )
    workspace: JobWorkspace | None = None
    try:
        ingest_max_sample_rate = (
            max(config.input.max_sample_rate, MAX_INGEST_SAMPLE_RATE)
            if config.input.max_sample_rate >= 48_000
            else config.input.max_sample_rate
        )
        media = probe_audio(
            pinned.path,
            max_sample_rate=ingest_max_sample_rate,
            max_file_size_bytes=MAX_INPUT_FILE_BYTES,
            max_duration_s=MAX_INPUT_DURATION_S,
            max_channels=MAX_INPUT_CHANNELS,
        )
        _validate_natural_media_contract(pinned.path, media)
        pinned.verify()
        if media.sha256 != pinned.sha256:
            raise MediaPreflightError(
                MediaPreflightReason.SOURCE_CHANGED,
                "Pinned source bytes changed while media metadata was being probed.",
            )
        logger.info(
            f"Probed media: {media.sample_rate}Hz, {media.channels}ch, "
            f"{media.samples:,} samples ({media.duration_s:.2f}s)"
        )

        # 3. Workspace and journal. Moving the frozen snapshot under the job
        # preserves the exact validated input on an unexpected crash; normal
        # success and known failures remove it with the rest of scratch.
        workspace = JobWorkspace(
            input_path=in_path,
            input_sha256=media.sha256,
            config=config,
            core_id=config.enhancement.core_id,
            guard_id=active_guard_cfg.guard_id,
            tool_version=__version__,
            # Restore-only inputs belong in the job identity: without them a
            # natural master and a reconstruction of the same file shared an id,
            # as did two reconstructions from two different speaker profiles.
            restore_context=(
                f"{mode}:{speaker_id}:{cutoff}:{cutoff_hz}" if mode == "restore" else None
            ),
        )
        media = replace(media, path=pinned.adopt(workspace.root))
        workspace.journal.append(
            JournalEvent.JOB_STARTED, {"input": str(in_path), "job_id": workspace.job_id}
        )
        effective_working_samples = (
            int(math.ceil(media.duration_s * config.input.max_sample_rate))
            if media.sample_rate > config.input.max_sample_rate
            else media.samples
        )
        workspace.check_disk_space(
            effective_working_samples * media.channels * 12, destination=out_path.parent
        )
        workspace.journal.append(JournalEvent.PREFLIGHT_PASSED)
        emit_progress(
            on_progress,
            ProgressEvent("preflight", PROGRESS_PREFLIGHT, "Preflight checks passed"),
        )

        return _run_after_preflight(
            config,
            active_guard_cfg,
            calib_data,
            contract.calibration_sha256,
            core_lock,
            core_lock_sha256,
            media,
            workspace,
            in_path,
            out_path,
            overwrite,
            probe_override,
            on_progress,
            mode=mode,
            speaker_id=speaker_id,
            cutoff=cutoff,
            cutoff_hz=cutoff_hz,
            profiles_dir=profiles_dir,
            clean_only=clean_only,
            allow_research_restore=allow_research_restore,
            ambience_floor_db=ambience_floor_db,
            delivery_preset=delivery_preset,
            pro_repair=pro_repair,
            stereo_mode=stereo_mode,
            hpf_enabled=hpf_enabled,
            hpf_cutoff_hz=hpf_cutoff_hz,
            smart_safe_render_deadline=smart_safe_render_deadline,
        )
    except HawaVoCleanError:
        # Known, reported failures (bad input, refused destination, ...) must
        # not leak a scratch workspace; a genuine crash keeps it for forensics.
        if workspace is not None:
            _close_audio_memmaps(
                cast(
                    list[np.ndarray[Any, np.dtype[np.float32]]],
                    workspace.pipeline_disk_mappings,
                )
            )
            workspace.cleanup()
        raise
    except BaseException:
        # A genuine crash keeps the scratch files for forensics, but mapped
        # handles still have to close (especially on Windows, where an open
        # mapping pins the file and can block later recovery/cleanup).
        if workspace is not None:
            _close_audio_memmaps(
                cast(
                    list[np.ndarray[Any, np.dtype[np.float32]]],
                    workspace.pipeline_disk_mappings,
                )
            )
        raise
    finally:
        pinned.cleanup_unadopted()


#: Restoration segment length. Long enough that Guard R's F0, harmonic and
#: linguistic layers see real speech context; short enough that one bad moment
#: costs only its own segment and that per-layer analysis stays bounded however
#: long the recording is.
_RESTORE_SEGMENT_S = 10.0
#: Overlap cross-faded between neighbouring segments, so two segments that
#: reach different verdicts meet without a click.
_RESTORE_SEGMENT_OVERLAP_S = 0.25
_RESTORE_SEGMENT_HOP_S = _RESTORE_SEGMENT_S - _RESTORE_SEGMENT_OVERLAP_S


def _restore_in_segments(
    *,
    natural_audio: "np.ndarray[Any, np.dtype[np.float32]]",
    sample_rate: int,
    bandwidth_est: Any,
    speaker_profile: Any,
    policy: RestorationPolicyManager,
    base_seed: int,
) -> tuple[
    "np.ndarray[Any, np.dtype[np.float32]]",
    list[SegmentRestorationDecision],
    list[int],
    int,
]:
    """Run the restoration policy over overlapping segments and stitch them.

    The bandwidth estimate is deliberately shared: a band limit is a property of
    the recording, not of a moment inside it, so re-detecting per segment would
    let a quiet passage invent a different cutoff and hand the model licence to
    overwrite content the rest of the file proves is real.

    Each segment is seeded from ``(base_seed, index)``, so the result depends on
    the job and the position in the file and not on how the work was divided.
    """
    n_samples = natural_audio.shape[-1]
    seg_len = max(int(sample_rate * _RESTORE_SEGMENT_S), 1)
    overlap = min(int(sample_rate * _RESTORE_SEGMENT_OVERLAP_S), seg_len // 2)
    hop = max(seg_len - overlap, 1)

    starts: list[int] = []
    pos = 0
    while True:
        starts.append(pos)
        if pos + seg_len >= n_samples:
            break
        pos += hop

    out = np.zeros_like(natural_audio)
    records: list[SegmentRestorationDecision] = []
    covered = 0
    for index, start in enumerate(starts):
        stop = min(start + seg_len, n_samples)
        segment = natural_audio[..., start:stop]
        restored, decision = policy.process_segment(
            natural_audio=segment,
            sample_rate=sample_rate,
            bandwidth_est=bandwidth_est,
            speaker_profile=speaker_profile,
            segment_seed=(base_seed + 7919 * index) % (2**63 - 1),
        )
        records.append(decision)
        restored = np.asarray(restored, dtype=np.float32)

        fade = max(0, min(covered - start, stop - start)) if index > 0 else 0
        if fade > 0:
            ramp = np.linspace(0.0, 1.0, fade, endpoint=False, dtype=np.float32)
            out[..., start : start + fade] *= 1.0 - ramp
            out[..., start : start + fade] += restored[..., :fade] * ramp
            out[..., start + fade : stop] = restored[..., fade:]
        else:
            out[..., start:stop] = restored
        covered = stop

    return out, records, starts, seg_len


def _run_after_preflight(
    config: HawaVoCleanConfig,
    active_guard_cfg: Any,
    calib_data: dict[str, Any],
    calibration_sha256: str,
    core_lock: dict[str, Any],
    core_lock_sha256: str,
    media: AudioProbeResult,
    workspace: JobWorkspace,
    in_path: Path,
    out_path: Path,
    overwrite: bool,
    probe_override: SpectralProbe | None,
    on_progress: ProgressCallback | None = None,
    mode: str = "natural",
    speaker_id: str | None = None,
    cutoff: str = "auto",
    cutoff_hz: float | None = None,
    profiles_dir: str | Path = "profiles",
    clean_only: bool = False,
    allow_research_restore: bool = False,
    ambience_floor_db: float | None = None,
    delivery_preset: DeliveryPreset | None = None,
    pro_repair: dict[str, bool] | None = None,
    stereo_mode: str | None = None,
    hpf_enabled: bool | None = None,
    hpf_cutoff_hz: float | None = None,
    *,
    smart_safe_render_deadline: float | None = None,
) -> HawaVoCleanReport:
    """Everything after preflight; split out so the caller can scope cleanup."""
    # Probe metadata is not trusted to choose the decoder: a damaged container
    # can report a tiny duration and expand to hours of PCM. Every Natural job
    # therefore uses the streamed decoder's independent sample ceiling. The
    # exact decoded length below chooses whether the remaining stages also
    # need their disk-backed implementations.
    disk_backed_decode = mode in ("natural", "smart_safe")
    streaming_natural = False
    disk_mappings: list[np.ndarray[Any, np.dtype[np.float32]]] = []
    workspace.pipeline_disk_mappings = disk_mappings
    decode_target_sr: int | None = (
        config.input.max_sample_rate if media.sample_rate > config.input.max_sample_rate else None
    )
    if decode_target_sr is not None:
        logger.info(
            f"Downsampling hi-res input {media.sample_rate} Hz -> {decode_target_sr} Hz during decode"
        )

    # 4. Decode and classify channels
    decode_kwargs: dict[str, Any] = {"timeout_s": config.runtime.worker_timeout_s}
    if decode_target_sr is not None:
        decode_kwargs["target_sample_rate"] = decode_target_sr
    if disk_backed_decode:
        audio_buf = decode_audio_to_memmap(
            media,
            workspace.root / "decoded-planar.f32",
            **decode_kwargs,
        )
        disk_mappings.append(audio_buf.data)
    else:
        audio_buf = decode_audio(media, **decode_kwargs)
    if decode_target_sr is None and media.samples != audio_buf.samples:
        # Sync with the exact decoded stream length if the container estimate differed
        media = replace(media, duration_s=audio_buf.duration_s, samples=audio_buf.samples)
    decoded_bytes = audio_buf.samples * audio_buf.channels * np.dtype(np.float32).itemsize
    if mode == "smart_safe":
        streaming_smart_safe = (
            disk_backed_decode and decoded_bytes >= NATURAL_STREAMING_THRESHOLD_BYTES
        )
        return _run_smart_safe(
            audio_buf=audio_buf,
            workspace=workspace,
            in_path=in_path,
            out_path=out_path,
            config=config,
            active_guard_cfg=active_guard_cfg,
            calib_data=calib_data,
            calibration_sha256=calibration_sha256,
            core_lock=core_lock,
            core_lock_sha256=core_lock_sha256,
            media=media,
            overwrite=overwrite,
            speaker_id=speaker_id,
            profiles_dir=profiles_dir,
            allow_research_restore=allow_research_restore,
            on_progress=on_progress,
            clean_only=clean_only,
            ambience_floor_db=ambience_floor_db,
            delivery_preset=delivery_preset,
            pro_repair=pro_repair,
            stereo_mode=stereo_mode,
            hpf_enabled=hpf_enabled,
            hpf_cutoff_hz=hpf_cutoff_hz,
            streaming=streaming_smart_safe,
            disk_mappings=disk_mappings,
            render_deadline=smart_safe_render_deadline,
        )

    streaming_natural = disk_backed_decode and decoded_bytes >= NATURAL_STREAMING_THRESHOLD_BYTES
    if streaming_natural:
        # Decoded PCM already occupies one file-length stage. One additional
        # stage coexists in the current pipeline; reserve two from the actual
        # length for DSP/encode transients and publication headroom, rather
        # than trusting the container estimate used by initial preflight. The
        # destination receives at most an ordinary PCM WAV plus reports.
        workspace.check_disk_space(decoded_bytes * 2)
        workspace.check_disk_space(decoded_bytes, destination=out_path.parent)
    # The report's ``input`` block describes the file the user handed us, so
    # its loudness has to be measured here, on the decoded source. It used to
    # be taken from the pre-master buffer, which is the audio AFTER three
    # enhancement cores and reassembly -- so a reader comparing input against
    # output LUFS to see what mastering did was reading enhancement into the
    # baseline, and every other field beside it (path, sha256, sample_rate)
    # genuinely described the source.
    source_loudness = (
        measure_loudness_and_peaks_streaming(audio_buf.data, audio_buf.sample_rate)
        if streaming_natural
        else measure_loudness_and_peaks(audio_buf.data, audio_buf.sample_rate)
    )

    # 4.25. Opt-in pre-enhancement de-clip and explicit user HPF.
    # De-clip MUST run right after decode, before HPF or neural STFT destroys
    # flat-top clipped plateaus. Both stages are strictly no-ops when unrequested,
    # preserving 100% bit-identity on default runs.
    working_buf = audio_buf
    pre_stage_memmaps: list[np.memmap[Any, np.dtype[np.float32]]] = []
    want_pre_declip = bool(pro_repair and pro_repair.get("declip"))
    want_pre_hpf = hpf_enabled is not False and (hpf_cutoff_hz is not None or hpf_enabled is True)
    if want_pre_declip:
        if streaming_natural:
            declip_stage = _create_audio_memmap(
                workspace.root / "pre-declip.f32",
                working_buf.channels,
                working_buf.samples,
            )
            disk_mappings.append(declip_stage)
            pre_stage_memmaps.append(declip_stage)
            clips_repaired = _apply_declip_streaming(
                working_buf.data, working_buf.sample_rate, declip_stage
            )
            working_buf = AudioBuffer(data=declip_stage, sample_rate=working_buf.sample_rate)
        else:
            from hawavoclean.finishing.pro_repair import apply_declip

            declipped, clips_repaired = apply_declip(working_buf.data, working_buf.sample_rate)
            working_buf = AudioBuffer(data=declipped, sample_rate=working_buf.sample_rate)
        if clips_repaired > 0:
            logger.info(f"Pre-enhancement de-clip repaired {clips_repaired} clipped plateau(s)")

    if want_pre_hpf:
        eff_hpf_hz = float(hpf_cutoff_hz) if hpf_cutoff_hz is not None else 80.0
        if streaming_natural:
            hpf_stage = _create_audio_memmap(
                workspace.root / "pre-hpf.f32",
                working_buf.channels,
                working_buf.samples,
            )
            disk_mappings.append(hpf_stage)
            pre_stage_memmaps.append(hpf_stage)
            _apply_hpf_streaming(working_buf.data, working_buf.sample_rate, eff_hpf_hz, hpf_stage)
            working_buf = AudioBuffer(data=hpf_stage, sample_rate=working_buf.sample_rate)
        else:
            from hawavoclean.finishing.repair import remove_dc_subsonic

            hpf_channels = [
                remove_dc_subsonic(
                    working_buf.data[ch], working_buf.sample_rate, cutoff_hz=eff_hpf_hz
                )
                for ch in range(working_buf.channels)
            ]
            working_buf = AudioBuffer(
                data=np.ascontiguousarray(np.stack(hpf_channels, axis=0), dtype=np.float32),
                sample_rate=working_buf.sample_rate,
            )
        logger.info(f"Pre-enhancement HPF applied at {eff_hpf_hz:g} Hz")

    ms_side_channel: np.ndarray[Any, np.dtype[np.float32]] | None = None
    ms_mid_stage: np.memmap[Any, np.dtype[np.float32]] | None = None
    ms_side_stage: np.memmap[Any, np.dtype[np.float32]] | None = None
    use_true_stereo_ms = stereo_mode == "true_stereo_ms" and working_buf.channels == 2
    classified_channel_mode: ChannelMode | None = None
    if not use_true_stereo_ms and stereo_mode == "auto" and working_buf.channels == 2:
        try:
            classified_channel_mode = (
                classify_channels_bounded(working_buf, declared_mode="auto")
                if streaming_natural
                else classify_channels(working_buf, declared_mode="auto")
            )
        except AmbiguousStereoError:
            use_true_stereo_ms = True
            logger.info(
                "Auto stereo mode detected correlated stereo; switching to phase-coherent "
                "true_stereo_ms Mid/Side processing"
            )

    if use_true_stereo_ms:
        from hawavoclean.audio.multitrack import encode_mid_side

        if streaming_natural:
            ms_mid_stage = _create_audio_memmap(
                workspace.root / "ms-mid.f32", 1, working_buf.samples
            )
            ms_side_stage = _create_audio_memmap(
                workspace.root / "ms-side.f32", 1, working_buf.samples
            )
            disk_mappings.extend([ms_mid_stage, ms_side_stage])
            for start in range(0, working_buf.samples, _STREAM_STAGE_CHUNK_SAMPLES):
                end = min(working_buf.samples, start + _STREAM_STAGE_CHUNK_SAMPLES)
                m_blk, s_blk = encode_mid_side(
                    working_buf.data[0, start:end], working_buf.data[1, start:end]
                )
                ms_mid_stage[0, start:end] = m_blk
                ms_side_stage[0, start:end] = s_blk
            ms_mid_stage.flush()
            ms_side_stage.flush()
            mid_ch: np.ndarray[Any, np.dtype[np.float32]] = ms_mid_stage[0]
            side_ch: np.ndarray[Any, np.dtype[np.float32]] = ms_side_stage[0]
        else:
            mid_ch, side_ch = encode_mid_side(working_buf.data[0], working_buf.data[1])
        channel_mode = ChannelMode.DUAL_MONO_SAME
        working_buf.channel_mode = channel_mode
        audio_buf.channel_mode = channel_mode
        channels_to_process = [mid_ch]
        duplicate_to_stereo = False
        ms_side_channel = side_ch
        logger.info("Channel classification: true_stereo_ms (Mid/Side phase-coherent processing)")
        workspace.journal.append(JournalEvent.AUDIO_DECODED, {"channel_mode": "true_stereo_ms"})
        emit_progress(
            on_progress,
            ProgressEvent(
                "decode",
                PROGRESS_DECODE,
                f"Decoded {audio_buf.duration_s:.1f} s @ {audio_buf.sample_rate / 1000.0:g} kHz, "
                f"{audio_buf.channels} ch (Mid/Side)",
            ),
        )
    else:
        effective_channel_mode = (
            stereo_mode
            if stereo_mode in ("dual_mono_same", "split_speakers") and working_buf.channels == 2
            else config.input.channel_mode
        )
        channel_mode = (
            classified_channel_mode
            if classified_channel_mode is not None
            else (
                classify_channels_bounded(working_buf, declared_mode=effective_channel_mode)
                if streaming_natural
                else classify_channels(working_buf, declared_mode=effective_channel_mode)
            )
        )
        working_buf.channel_mode = channel_mode
        audio_buf.channel_mode = channel_mode
        logger.info(f"Channel classification: {channel_mode}")
        workspace.journal.append(JournalEvent.AUDIO_DECODED, {"channel_mode": str(channel_mode)})
        emit_progress(
            on_progress,
            ProgressEvent(
                "decode",
                PROGRESS_DECODE,
                f"Decoded {audio_buf.duration_s:.1f} s @ {audio_buf.sample_rate / 1000.0:g} kHz, "
                f"{audio_buf.channels} ch",
            ),
        )

        channels_to_process, duplicate_to_stereo = handle_channel_layout(working_buf, channel_mode)
    processing_channel_count = len(channels_to_process)

    # 5. Segmentation
    all_units: list[SpeechUnit] = []
    unit_id_offset = 0
    for ch_idx, ch_wave in enumerate(channels_to_process):
        ch_units = build_speech_units(
            channel_waveform=ch_wave,
            sample_rate=audio_buf.sample_rate,
            channel_id=ch_idx,
            config=config.segmentation,
            start_unit_id=unit_id_offset,
            retain_speech_mask=not streaming_natural,
        )
        all_units.extend(ch_units)
        unit_id_offset += len(ch_units)

    logger.info(
        f"Generated {len(all_units)} speech units across "
        f"{len(channels_to_process)} processing channel(s)."
    )
    workspace.journal.append(JournalEvent.SEGMENTATION_COMPLETE, {"units_count": len(all_units)})
    emit_progress(
        on_progress,
        ProgressEvent(
            "segment",
            PROGRESS_SEGMENT,
            f"{len(all_units)} unit{'' if len(all_units) == 1 else 's'}",
        ),
    )
    units_total = len(all_units)

    # Dispatch every speech unit's context window at once. These are numpy
    # views into the decoded channel, so building the list copies nothing; the
    # copy happens per request, in the worker's own send, exactly as before.
    speech_slot: dict[int, int] = {}
    context_items: list[tuple[np.ndarray[Any, np.dtype[np.float32]], int]] = []
    for idx, u in enumerate(all_units):
        if not u.is_speech:
            continue
        speech_slot[idx] = len(context_items)
        ctx = channels_to_process[u.channel_id][u.context_start_sample : u.context_end_sample]
        context_items.append((ctx, audio_buf.sample_rate))

    probe: SpectralProbe = probe_override or SpectralSignatureProbe(
        probe_id=active_guard_cfg.probe_id,
        target_sr=16000,
    )

    # 6. Models: isolated worker pool (or in-process core) and the fidelity probe
    #
    # Speech units are independent by construction, so the pool enhances
    # several at once. Nothing downstream can tell: candidates come back
    # indexed by unit, the strength ladder is a local blend of the candidate
    # (policy/strength.py) rather than another core call, and both shipped
    # cores are stateless across calls — verified by running the same unit
    # first, second and alone and hashing the output (tests/unit/
    # test_enhancement_pool.py::test_core_is_stateless_across_calls).
    core_registration = resolve_core(config.enhancement.core_id)
    pool: EnhancementWorkerPool | None = None
    inline_enhancer: Any = None
    if config.runtime.isolated_worker:
        pool = acquire_pool(
            WorkerSpec(
                core_id=config.enhancement.core_id,
                sample_rate=config.enhancement.model_sample_rate,
                timeout_s=config.runtime.worker_timeout_s,
                enhancer_class=core_registration.enhancer_class,
                phase_coherent=config.enhancement.phase_coherent,
            ),
            max_size=_natural_worker_limit(
                configured_worker_hint(config.runtime.num_threads),
                streaming=streaming_natural,
                device=active_device() if core_registration.device_aware else "cpu",
                explicit_override=(
                    bool(os.environ.get(POOL_SIZE_ENV, "").strip())
                    or config.runtime.num_threads > 1
                ),
            ),
            prewarm=len(context_items),
            worker_factory=IsolatedEnhancementWorker,
        )
    else:
        inline_enhancer = core_registration.enhancer_class(
            core_id=config.enhancement.core_id,
            sample_rate=config.enhancement.model_sample_rate,
            phase_coherent=config.enhancement.phase_coherent,
        )

    # 7. Guard-A decisions for every unit (finishing comes after continuity)
    slice_dir_env = os.environ.get(UNIT_SLICE_DIR_ENV, "").strip()
    unit_slice_dir: Path | None = Path(slice_dir_env).resolve() if slice_dir_env else None
    slice_cache_truncated = False
    slice_bytes_written = 0
    if unit_slice_dir is not None and unit_slice_dir.is_dir():
        from hawavoclean.server.unit_restitch import (
            dir_slice_bytes,
            read_slice_truncated_marker,
        )

        slice_cache_truncated = read_slice_truncated_marker(unit_slice_dir) is not None
        slice_bytes_written = dir_slice_bytes(unit_slice_dir)
    decisions: list[UnitPolicyDecision] = []
    cand_hashes: list[str | None] = []
    unit_runtimes: list[float] = []
    orig_core_waveforms: list[np.ndarray[Any, np.dtype[np.float32]]] = []
    selected_stage: np.memmap[Any, np.dtype[np.float32]] | None = None
    if streaming_natural:
        selected_stage = _create_audio_memmap(
            workspace.root / "selected-units.f32",
            len(channels_to_process),
            audio_buf.samples,
        )
        disk_mappings.append(selected_stage)

    def persist_decision(unit: SpeechUnit, decision: UnitPolicyDecision) -> UnitPolicyDecision:
        if selected_stage is None:
            return decision
        destination = selected_stage[unit.channel_id, unit.start_sample : unit.end_sample]
        destination[:] = decision.selected_waveform
        decision.selected_waveform = destination
        return decision

    enh_run: EnhancementRun | None = None
    enh_batch_start = 0
    enh_batch_end = 0
    try:
        if pool is not None:
            enh_batch_end = (
                min(len(context_items), NATURAL_STREAMING_WORKER_BATCH_UNITS)
                if streaming_natural
                else len(context_items)
            )
            enh_run = pool.begin(context_items[:enh_batch_end])
    except BaseException:
        release_pool(pool)
        raise

    def enhancement_for(slot: int) -> UnitEnhancement:
        """Unit ``slot``'s candidate: from the pool, or computed here when the
        run is configured for an in-process core."""
        nonlocal enh_batch_end, enh_batch_start, enh_run
        if enh_run is not None:
            if slot >= enh_batch_end:
                enh_run.join()
                enh_batch_start = enh_batch_end
                enh_batch_end = min(
                    len(context_items),
                    enh_batch_start + NATURAL_STREAMING_WORKER_BATCH_UNITS,
                )
                assert pool is not None
                enh_run = pool.begin(context_items[enh_batch_start:enh_batch_end])
            return enh_run.result(slot - enh_batch_start)
        wave, rate = context_items[slot]
        t_enh = time.perf_counter()
        try:
            res = inline_enhancer.enhance(wave, rate)
            return UnitEnhancement(res, None, (time.perf_counter() - t_enh) * 1000.0)
        except Exception as e:
            return UnitEnhancement(None, e, (time.perf_counter() - t_enh) * 1000.0)

    try:
        for idx, u in enumerate(all_units):
            unit_no = idx + 1
            ch_wave = channels_to_process[u.channel_id]
            core_orig = ch_wave[u.start_sample : u.end_sample]
            orig_core_waveforms.append(core_orig)

            t_unit_start = time.perf_counter()

            if not u.is_speech:
                if unit_slice_dir is not None and not slice_cache_truncated:
                    try:
                        from hawavoclean.server.unit_restitch import save_unit_slice_to_dir

                        saved_slice = save_unit_slice_to_dir(
                            unit_slice_dir,
                            unit_id=u.unit_id,
                            original=core_orig,
                            candidate=None,
                            unit_meta={
                                "unit_id": u.unit_id,
                                "channel": u.channel_id,
                                "start_sample": u.start_sample,
                                "end_sample": u.end_sample,
                                "is_speech": False,
                                "forced_boundary": u.forced_boundary,
                                "sample_rate": audio_buf.sample_rate,
                                "channels": media.channels,
                                "duplicate_to_stereo": duplicate_to_stereo,
                            },
                            channel=u.channel_id,
                            side_original=(
                                ms_side_channel[u.start_sample : u.end_sample]
                                if ms_side_channel is not None and u.channel_id == 0
                                else None
                            ),
                            side_candidate=None,
                            current_job_bytes=slice_bytes_written,
                        )
                        if saved_slice is None:
                            slice_cache_truncated = True
                            logger.warning(
                                f"Unit slice cache budget exceeded at unit {u.unit_id}; "
                                "stopping further slice writes for this job"
                            )
                        else:
                            slice_bytes_written += int(saved_slice.stat().st_size)
                    except Exception as exc:
                        logger.warning(
                            f"Failed to cache non-speech slice for unit {u.unit_id}: {exc}"
                        )
                decisions.append(
                    persist_decision(
                        u,
                        UnitPolicyDecision(
                            selected_waveform=(
                                core_orig if streaming_natural else core_orig.copy()
                            ),
                            is_enhanced=False,
                            chosen_strength=0.0,
                            guard_verdict=GuardVerdict.NO_SPEECH,
                            decision_reason="Non-speech unit passthrough.",
                        ),
                    )
                )
                cand_hashes.append(None)
                unit_runtimes.append((time.perf_counter() - t_unit_start) * 1000.0)
                emit_progress(
                    on_progress,
                    ProgressEvent(
                        "guard",
                        unit_progress(unit_no, units_total, done=True),
                        f"Unit {unit_no}/{units_total}: NO_SPEECH",
                        unit_index=unit_no,
                        unit_total=units_total,
                    ),
                )
                continue

            emit_progress(
                on_progress,
                ProgressEvent(
                    "enhance",
                    unit_progress(unit_no, units_total, done=False),
                    f"Enhancing unit {unit_no}/{units_total}",
                    unit_index=unit_no,
                    unit_total=units_total,
                ),
            )
            # Blocks only if this unit is not enhanced yet; the pool carries
            # on with the later units while the guard below runs.
            enh = enhancement_for(speech_slot[idx])
            t_guard_start = time.perf_counter()

            enh_core: np.ndarray[Any, np.dtype[np.float32]] | None = None
            cand_sha256: str | None = None
            try:
                if enh.error is not None or enh.result is None:
                    raise enh.error or WorkerCrashError("no enhancement result")
                enh_res = enh.result
                left_ctx = u.left_context_samples
                core_len = u.core_length_samples
                enh_trimmed = enh_res.waveform[left_ctx : left_ctx + core_len]

                valid, reason = validate_enhancer_output(core_orig, enh_trimmed, is_speech=True)
                if valid:
                    delay_res = estimate_gcc_phat_delay(
                        core_orig,
                        enh_trimmed,
                        audio_buf.sample_rate,
                        max_delay_ms=config.alignment.max_delay_ms,
                    )
                    enh_core = delay_res.aligned_candidate
                    cand_sha256 = hash_bytes(enh_core.tobytes())
                else:
                    logger.warning(f"Unit {u.unit_id} output validation failed: {reason}")
            except Exception as e:
                logger.warning(f"Enhancement worker failed for unit {u.unit_id}: {e}")
                enh_core = None

            pol_dec, _ = evaluate_unit_policy(
                orig_core_waveform=core_orig,
                enh_core_waveform=enh_core,
                sample_rate=audio_buf.sample_rate,
                is_speech=True,
                probe=probe,
                guard_config=active_guard_cfg,
                policy_config=config.policy,
                phase_coherent=config.enhancement.phase_coherent,
            )
            decisions.append(persist_decision(u, pol_dec))
            cand_hashes.append(cand_sha256)
            if unit_slice_dir is not None and not slice_cache_truncated:
                try:
                    from hawavoclean.server.unit_restitch import save_unit_slice_to_dir

                    side_orig_slice: np.ndarray[Any, np.dtype[np.float32]] | None = None
                    side_cand_slice: np.ndarray[Any, np.dtype[np.float32]] | None = None
                    if ms_side_channel is not None and u.channel_id == 0:
                        from hawavoclean.audio.multitrack import denoise_side_channel

                        side_orig_slice = ms_side_channel[u.start_sample : u.end_sample]
                        side_cand_slice = denoise_side_channel(
                            side_orig_slice, audio_buf.sample_rate
                        )
                    saved_slice = save_unit_slice_to_dir(
                        unit_slice_dir,
                        unit_id=u.unit_id,
                        original=core_orig,
                        candidate=enh_core,
                        unit_meta={
                            "unit_id": u.unit_id,
                            "channel": u.channel_id,
                            "start_sample": u.start_sample,
                            "end_sample": u.end_sample,
                            "is_speech": True,
                            "forced_boundary": u.forced_boundary,
                            "sample_rate": audio_buf.sample_rate,
                            "channels": media.channels,
                            "duplicate_to_stereo": duplicate_to_stereo,
                        },
                        channel=u.channel_id,
                        side_original=side_orig_slice,
                        side_candidate=side_cand_slice,
                        current_job_bytes=slice_bytes_written,
                    )
                    if saved_slice is None:
                        slice_cache_truncated = True
                        logger.warning(
                            f"Unit slice cache budget exceeded at unit {u.unit_id}; "
                            "stopping further slice writes for this job"
                        )
                    else:
                        slice_bytes_written += int(saved_slice.stat().st_size)
                except Exception as exc:
                    logger.warning(f"Failed to cache speech slice for unit {u.unit_id}: {exc}")
            # Per-unit WORK, not per-unit wall clock: under a pool the two
            # stop being the same number, and the report is about the unit.
            unit_runtimes.append(enh.elapsed_ms + (time.perf_counter() - t_guard_start) * 1000.0)
            verdict_label = "ENHANCED" if pol_dec.is_enhanced else pol_dec.guard_verdict.name
            emit_progress(
                on_progress,
                ProgressEvent(
                    "guard",
                    unit_progress(unit_no, units_total, done=True),
                    f"Unit {unit_no}/{units_total}: {verdict_label}",
                    unit_index=unit_no,
                    unit_total=units_total,
                ),
            )

        # 8. Source continuity — BEFORE records are built and units finished,
        # so a continuity revert is what gets finished, recorded, and stitched.
        # The fades it plans are applied AFTER finishing instead: the seam a
        # listener hears is between the *finished* enhanced audio and the
        # original, so fading any earlier would leave the finishing EQ's own
        # step sitting at the joint.
        continuity_reverted_ids: set[int] = set()
        taper_in = [0] * len(all_units)
        taper_out = [0] * len(all_units)
        if config.policy.enforce_continuity:
            resolution = resolve_source_continuity(
                all_units, decisions, orig_core_waveforms, audio_buf.sample_rate
            )
            decisions = resolution.decisions
            continuity_reverted_ids = resolution.reverted_ids
            taper_in = resolution.fade_in_samples
            taper_out = resolution.fade_out_samples

        # A continuity revert creates a small in-memory original copy. Persist
        # it back into the same stage and rebind every decision to a bounded
        # view so no unit waveform survives in the heap until assembly.
        if selected_stage is not None:
            decisions = [persist_decision(unit, decisions[i]) for i, unit in enumerate(all_units)]

        # 9. Finishing (Guard B) on surviving enhanced units, then records
        emit_progress(
            on_progress,
            ProgressEvent("finish", PROGRESS_FINISH_START, "Finishing: EQ/limiter/loudness"),
        )
        unit_decision_records: list[UnitDecisionRecord] = []
        final_waveforms: list[np.ndarray[Any, np.dtype[np.float32]]] = []

        # Tonal balance is a property of the RECORDING, not of a 20 s block of
        # it. Measure every unit that will actually be finished, combine by
        # median, and hand the one answer to all of them — otherwise adjacent
        # units get different EQ and the tone pumps at every boundary (measured
        # at 2.8 dB of 3-6 kHz between two units of one file). Nothing is held
        # here but three floats per unit; the audio is not copied.
        effective_finishing = config.finishing
        if pro_repair is not None:
            finishing_updates: dict[str, Any] = {}
            if "deess" in pro_repair:
                finishing_updates["deess_band"] = bool(pro_repair["deess"])
            if "tonal_restoration" in pro_repair or "tonalRestoration" in pro_repair:
                finishing_updates["tonal_restoration"] = bool(
                    pro_repair.get("tonal_restoration", pro_repair.get("tonalRestoration"))
                )
            if "level_rider" in pro_repair or "levelRider" in pro_repair:
                finishing_updates["level_rider"] = bool(
                    pro_repair.get("level_rider", pro_repair.get("levelRider"))
                )
            if finishing_updates:
                effective_finishing = config.finishing.model_copy(update=finishing_updates)

        if unit_slice_dir is not None and not slice_cache_truncated:
            try:
                from hawavoclean.server.unit_restitch import save_job_restitch_meta

                save_job_restitch_meta(
                    unit_slice_dir,
                    {
                        "stereo_mode": stereo_mode,
                        "duplicate_to_stereo": duplicate_to_stereo,
                        "delivery_preset": delivery_preset,
                        "ambience_floor_db": ambience_floor_db,
                        "pro_repair": dict(pro_repair) if pro_repair is not None else None,
                        "hpf_enabled": hpf_enabled,
                        "hpf_cutoff_hz": hpf_cutoff_hz,
                        "finishing": effective_finishing.model_dump(mode="json"),
                        "loudness": config.loudness.model_dump(mode="json"),
                        "source_lufs": float(source_loudness.integrated_lufs),
                        "source_media_path": str(in_path),
                    },
                )
            except Exception as exc:
                logger.warning(f"Failed to persist unit restitch job metadata: {exc}")

        file_tilt: SpeechTiltReport | None = None
        if effective_finishing.enabled and effective_finishing.tonal_restoration:
            per_unit_tilts = [
                measure_speech_tilt(decisions[i].selected_waveform, audio_buf.sample_rate)
                for i, unit in enumerate(all_units)
                if unit.is_speech and decisions[i].is_enhanced
            ]
            if per_unit_tilts:
                file_tilt = aggregate_speech_tilt(per_unit_tilts)

        # If user explicitly disabled HPF or we already applied explicit pre-enhancement HPF,
        # tell safe_finish_speech_unit not to run a second/unwanted HPF; otherwise pass None
        # to preserve 100% bit-identity with default FinishingConfig.
        finish_hpf_flag: bool | None = False if (hpf_enabled is False or want_pre_hpf) else None

        for idx, u in enumerate(all_units):
            dec = decisions[idx]
            t_finish_start = time.perf_counter()

            final_wave = dec.selected_waveform
            finish_preset = "bypass"
            finish_actions: list[str] = []
            guard_b_verdict: GuardVerdict | None = None
            guard_b_scores: dict[str, Any] = {}

            if u.is_speech and dec.is_enhanced and effective_finishing.enabled:
                finish_res, _ = safe_finish_speech_unit(
                    pre_finish_waveform=dec.selected_waveform,
                    sample_rate=audio_buf.sample_rate,
                    is_speech=True,
                    probe=probe,
                    finishing_config=effective_finishing,
                    guard_config=active_guard_cfg,
                    tilt=file_tilt,
                    hpf_enabled=finish_hpf_flag,
                )
                final_wave = finish_res.finished_waveform
                finish_preset = finish_res.preset_applied
                finish_actions = finish_res.actions_taken
                guard_b_verdict = finish_res.guard_b_verdict
                guard_b_scores = finish_res.guard_b_scores

            if taper_in[idx] > 0 or taper_out[idx] > 0:
                final_wave = apply_continuity_taper(
                    final_wave, orig_core_waveforms[idx], taper_in[idx], taper_out[idx]
                )
                finish_actions = [
                    *finish_actions,
                    f"{CONTINUITY_TAPER_ACTION}(in={taper_in[idx]},out={taper_out[idx]})",
                ]

            if selected_stage is not None:
                # Continuity has consumed every Guard-A decision and file tilt
                # was measured above, so the selected stage can become the
                # finished stage in place. This removes one complete PCM copy
                # from the mapped working set without changing a sample.
                stored = selected_stage[u.channel_id, u.start_sample : u.end_sample]
                stored[:] = final_wave
                final_wave = stored
            final_waveforms.append(final_wave)
            workspace.journal.append(
                JournalEvent.UNIT_COMMITTED,
                {"unit_id": u.unit_id, "enhanced": dec.is_enhanced},
            )

            if not u.is_speech:
                final_cat = "original_no_speech"
            elif u.unit_id in continuity_reverted_ids:
                final_cat = "original_continuity"
            elif dec.is_enhanced:
                final_cat = "enhanced"
            else:
                final_cat = FINAL_DECISION_BY_VERDICT.get(dec.guard_verdict, "original_reverted")

            runtime_ms = unit_runtimes[idx] + (time.perf_counter() - t_finish_start) * 1000.0

            unit_decision_records.append(
                UnitDecisionRecord(
                    unit_id=u.unit_id,
                    channel=u.channel_id,
                    start_sample=u.start_sample,
                    end_sample=u.end_sample,
                    start_time_s=float(u.start_sample / audio_buf.sample_rate),
                    end_time_s=float(u.end_sample / audio_buf.sample_rate),
                    is_speech=u.is_speech,
                    input_sha256=u.input_sha256 or hash_numpy(orig_core_waveforms[idx]),
                    candidate_sha256=cand_hashes[idx],
                    output_sha256=hash_numpy(final_wave),
                    guard_a_verdict=dec.guard_verdict,
                    guard_a_scores=dec.guard_scores,
                    guard_b_verdict=guard_b_verdict,
                    guard_b_scores=guard_b_scores,
                    chosen_strength=dec.chosen_strength,
                    finish_preset_applied=finish_preset,
                    finish_actions=finish_actions,
                    final_decision=final_cat,
                    decision_reason=dec.decision_reason,
                    runtime_ms=runtime_ms,
                )
            )

    finally:
        if enh_run is not None:
            enh_run.join()
        # A cached pool (batch) stays warm; anything else is stopped here.
        release_pool(pool)
        if inline_enhancer is not None and hasattr(inline_enhancer, "close"):
            inline_enhancer.close()

    if streaming_natural:
        # Finished unit audio now lives in ``selected_stage``. Drop every
        # decision/decode view and reclaim the decoded source before assembly
        # allocates its file-length destination. The selected/finished stage
        # stays mapped until its unit views have been stitched.
        for decision in decisions:
            decision.selected_waveform = np.empty(0, dtype=np.float32)
        orig_core_waveforms.clear()
        context_items.clear()
        channels_to_process.clear()
        for pre_mm in pre_stage_memmaps:
            _release_audio_memmap(pre_mm, disk_mappings)
        pre_stage_memmaps.clear()
        if ms_mid_stage is not None:
            _release_audio_memmap(ms_mid_stage, disk_mappings)
            ms_mid_stage = None
        assert selected_stage is not None and isinstance(audio_buf.data, np.memmap)
        if ambience_floor_db is None:
            _release_audio_memmap(audio_buf.data, disk_mappings)

    # 10. Assembly
    emit_progress(
        on_progress,
        ProgressEvent("finish", PROGRESS_FINISH_ASSEMBLY, "Assembling timeline"),
    )
    assembled_data: np.ndarray[Any, np.dtype[np.float32]]
    if streaming_natural:
        assembled_data = _create_audio_memmap(
            workspace.root / "assembled-natural.f32", audio_buf.channels, audio_buf.samples
        )
        disk_mappings.append(assembled_data)
        for ch_idx in range(processing_channel_count):
            ch_pairs = [
                (u, final_waveforms[i]) for i, u in enumerate(all_units) if u.channel_id == ch_idx
            ]
            assemble_channel_timeline_into(
                assembled_data[ch_idx],
                units=[pair[0] for pair in ch_pairs],
                unit_waveforms=[pair[1] for pair in ch_pairs],
                total_samples=audio_buf.samples,
                sample_rate=audio_buf.sample_rate,
            )
        if ms_side_channel is not None:
            from hawavoclean.audio.multitrack import decode_mid_side, denoise_side_channel

            side_out_stage = _create_audio_memmap(
                workspace.root / "ms-side-out.f32", 1, audio_buf.samples
            )
            disk_mappings.append(side_out_stage)
            side_unit_waves: list[np.ndarray[Any, np.dtype[np.float32]]] = []
            ch0_units = [u for u in all_units if u.channel_id == 0]
            for i, u in enumerate(all_units):
                if u.channel_id != 0:
                    continue
                orig_s = np.ascontiguousarray(
                    ms_side_channel[u.start_sample : u.end_sample], dtype=np.float32
                )
                if decisions[i].is_enhanced:
                    denoised_s = denoise_side_channel(orig_s, audio_buf.sample_rate)
                    if taper_in[i] > 0 or taper_out[i] > 0:
                        denoised_s = apply_continuity_taper(
                            denoised_s, orig_s, taper_in[i], taper_out[i]
                        )
                    side_unit_waves.append(denoised_s)
                else:
                    side_unit_waves.append(orig_s)
            assemble_channel_timeline_into(
                side_out_stage[0],
                units=ch0_units,
                unit_waveforms=side_unit_waves,
                total_samples=audio_buf.samples,
                sample_rate=audio_buf.sample_rate,
            )
            side_unit_waves.clear()
            for start in range(0, audio_buf.samples, _STREAM_STAGE_CHUNK_SAMPLES):
                end = min(audio_buf.samples, start + _STREAM_STAGE_CHUNK_SAMPLES)
                left_blk, right_blk = decode_mid_side(
                    assembled_data[0, start:end], side_out_stage[0, start:end]
                )
                assembled_data[0, start:end] = left_blk
                assembled_data[1, start:end] = right_blk
            _release_audio_memmap(side_out_stage, disk_mappings)
            if ms_side_stage is not None:
                _release_audio_memmap(ms_side_stage, disk_mappings)
                ms_side_stage = None
        elif duplicate_to_stereo:
            for start in range(0, audio_buf.samples, _STREAM_STAGE_CHUNK_SAMPLES):
                end = min(audio_buf.samples, start + _STREAM_STAGE_CHUNK_SAMPLES)
                assembled_data[1, start:end] = assembled_data[0, start:end]
        assembled_data.flush()
    else:
        assembled_channels: list[np.ndarray[Any, np.dtype[np.float32]]] = []
        for ch_idx in range(len(channels_to_process)):
            ch_pairs = [
                (u, final_waveforms[i]) for i, u in enumerate(all_units) if u.channel_id == ch_idx
            ]
            ch_timeline = assemble_channel_timeline(
                units=[p[0] for p in ch_pairs],
                unit_waveforms=[p[1] for p in ch_pairs],
                total_samples=audio_buf.samples,
                sample_rate=audio_buf.sample_rate,
            )
            assembled_channels.append(ch_timeline)

        if ms_side_channel is not None and len(assembled_channels) == 1:
            from hawavoclean.audio.multitrack import decode_mid_side, denoise_side_channel

            side_unit_waves = []
            ch0_units = [u for u in all_units if u.channel_id == 0]
            for i, u in enumerate(all_units):
                if u.channel_id != 0:
                    continue
                orig_s = np.ascontiguousarray(
                    ms_side_channel[u.start_sample : u.end_sample], dtype=np.float32
                )
                if decisions[i].is_enhanced:
                    denoised_s = denoise_side_channel(orig_s, audio_buf.sample_rate)
                    if taper_in[i] > 0 or taper_out[i] > 0:
                        denoised_s = apply_continuity_taper(
                            denoised_s, orig_s, taper_in[i], taper_out[i]
                        )
                    side_unit_waves.append(denoised_s)
                else:
                    side_unit_waves.append(orig_s)
            side_timeline = assemble_channel_timeline(
                units=ch0_units,
                unit_waveforms=side_unit_waves,
                total_samples=audio_buf.samples,
                sample_rate=audio_buf.sample_rate,
            )
            left_out, right_out = decode_mid_side(assembled_channels[0], side_timeline)
            assembled_channels = [left_out, right_out]
        elif duplicate_to_stereo and len(assembled_channels) == 1:
            assembled_channels.append(assembled_channels[0].copy())
        assembled_data = np.stack(assembled_channels, axis=0)
    assembled_buffer = AudioBuffer(
        data=assembled_data,
        sample_rate=audio_buf.sample_rate,
        channel_mode=channel_mode,
    )

    validate_assembled_timeline(
        assembled_buffer=assembled_buffer,
        expected_channels=audio_buf.channels,
        expected_samples=audio_buf.samples,
        expected_sample_rate=audio_buf.sample_rate,
        units=all_units,
    )
    workspace.journal.append(JournalEvent.ASSEMBLY_COMPLETE)
    if streaming_natural:
        final_waveforms.clear()
        assert selected_stage is not None
        _release_audio_memmap(selected_stage, disk_mappings)

    # 10.5. Spectral Restoration Subsystem (HawaRestore-KD)
    restoration_report: dict[str, Any] | None = None
    if mode == "restore":
        # Imported here, not at module scope: HawaRestoreKD is a torch model,
        # torch is an optional extra, and a natural-mode-only install is
        # supported. At module scope this made every `import hawavoclean.cli`
        # require torch, so the published wheel could not print its own
        # version without the restore extra.
        from hawavoclean.restoration.hawarestore_kd import HawaRestoreKD

        assert speaker_id is not None
        speaker_profile = (
            None
            if speaker_id in ("source", "none")
            else load_speaker_profile(speaker_id, profiles_root=profiles_dir)
        )

        # Target sample rate for restored output is 48000 Hz
        target_sr = 48000
        current_data = assembled_buffer.data
        if assembled_buffer.sample_rate != target_sr:
            gcd = np.gcd(assembled_buffer.sample_rate, target_sr)
            down = assembled_buffer.sample_rate // gcd
            up = target_sr // gcd
            current_data = scipy.signal.resample_poly(current_data, up, down, axis=-1).astype(
                np.float32
            )

        # Detect bandwidth and effective cutoff
        bw_detector = BandwidthDetector(sample_rate=target_sr)
        bw_est = bw_detector.detect(current_data, override_cutoff_hz=cutoff_hz)

        # Run HawaRestore-KD and Guard R
        restorer = HawaRestoreKD(sample_rate=target_sr)
        guard_r = RestorationGuard(sample_rate=target_sr)
        rest_cfg = RestorationConfig(mode="explicit", enabled=True)
        policy_mgr = RestorationPolicyManager(config=rest_cfg, restorer=restorer, guard=guard_r)

        seed_val = int(hashlib.sha256(workspace.job_id.encode("utf-8")).hexdigest()[:8], 16)

        # Restore in segments, not as one file-length block. Handing the whole
        # recording to Guard R made every decision all-or-nothing: measured, a
        # single defective 50 ms window — 0.25% of a 20 s file — failed the
        # guard and discarded restoration for 100% of it. It also made
        # ``segments`` and ``review_timecodes`` dead fields that could only ever
        # read 1-and-zeros and empty, and it let each guard layer's analysis
        # grow with file length instead of staying bounded.
        #
        # Segments overlap and are cross-faded, so neighbours that reach
        # different verdicts meet without a click at the seam.
        restored_data, segment_records, seg_starts, seg_len = _restore_in_segments(
            natural_audio=current_data,
            sample_rate=target_sr,
            bandwidth_est=bw_est,
            speaker_profile=speaker_profile,
            policy=policy_mgr,
            base_seed=seed_val,
        )
        counts = Counter(record.action for record in segment_records)
        # The audit should carry the evidence of a refusal when one happened, so
        # prefer a segment the guard turned away over one it waved through.
        rest_dec = next(
            (r for r in segment_records if r.action in ("reverted", "error")),
            segment_records[0],
        )
        review_segments = [
            {
                "segment_index": index,
                "start_time_s": round(index * _RESTORE_SEGMENT_HOP_S, 3),
                "action": record.action,
                "verdict": record.guard_result.verdict if record.guard_result else "n/a",
                "reason": record.guard_result.reason if record.guard_result else "",
            }
            for index, record in enumerate(segment_records)
            if record.action in ("reverted", "error")
        ]

        assembled_buffer = AudioBuffer(
            data=restored_data,
            sample_rate=target_sr,
            channel_mode=channel_mode,
        )

    # 10.75. Opt-in post-enhancement surgical dialogue repair (deplosive/mouth declick)
    # and room-tone ambience floor. Note: declip already ran pre-enhancement before HPF/STFT.
    # Strictly skipped when unrequested so default production/studio runs stay bit-identical.
    has_surgical_repair = bool(
        pro_repair
        and (
            pro_repair.get("deplosive")
            or pro_repair.get("declick")
            or pro_repair.get("mouthDeclick")
            or pro_repair.get("mouth_declick")
        )
    )
    if has_surgical_repair and pro_repair is not None:
        from hawavoclean.finishing.pro_repair import ProRepairOptions, apply_pro_repair_chain

        repair_opts = ProRepairOptions(
            declip=False,
            deplosive=bool(pro_repair.get("deplosive", False)),
            declick=bool(
                pro_repair.get(
                    "declick",
                    pro_repair.get("mouthDeclick", pro_repair.get("mouth_declick", False)),
                )
            ),
            room_tone_floor=False,
        )
        if streaming_natural:
            repaired_stage = _create_audio_memmap(
                workspace.root / "repaired-natural.f32",
                assembled_buffer.channels,
                assembled_buffer.samples,
            )
            disk_mappings.append(repaired_stage)
            repair_actions = _apply_pro_repair_streaming(
                assembled_buffer.data,
                assembled_buffer.sample_rate,
                repair_opts,
                repaired_stage,
            )
            if isinstance(assembled_data, np.memmap):
                _release_audio_memmap(assembled_data, disk_mappings)
            assembled_data = repaired_stage
            repaired_data: np.ndarray[Any, np.dtype[np.float32]] = repaired_stage
        else:
            repaired_data, repair_actions = apply_pro_repair_chain(
                assembled_buffer.data,
                assembled_buffer.sample_rate,
                repair_opts,
            )
        if repair_actions:
            logger.info(f"Pro surgical repair applied: {', '.join(repair_actions)}")
        assembled_buffer = AudioBuffer(
            data=repaired_data,
            sample_rate=assembled_buffer.sample_rate,
            channel_mode=channel_mode,
        )

    if ambience_floor_db is not None:
        from hawavoclean.finishing.pro_repair import apply_room_tone_floor

        orig_for_floor = audio_buf.data
        if orig_for_floor.shape == assembled_buffer.data.shape:
            if streaming_natural:
                floored_stage = _create_audio_memmap(
                    workspace.root / "floored-natural.f32",
                    assembled_buffer.channels,
                    assembled_buffer.samples,
                )
                disk_mappings.append(floored_stage)
                _apply_room_tone_floor_streaming(
                    orig_for_floor,
                    assembled_buffer.data,
                    assembled_buffer.sample_rate,
                    float(ambience_floor_db),
                    floored_stage,
                )
                if isinstance(assembled_data, np.memmap):
                    _release_audio_memmap(assembled_data, disk_mappings)
                assembled_data = floored_stage
                floored_data: np.ndarray[Any, np.dtype[np.float32]] = floored_stage
            else:
                floored_data = apply_room_tone_floor(
                    orig_for_floor,
                    assembled_buffer.data,
                    assembled_buffer.sample_rate,
                    target_floor_db=float(ambience_floor_db),
                )
            assembled_buffer = AudioBuffer(
                data=floored_data,
                sample_rate=assembled_buffer.sample_rate,
                channel_mode=channel_mode,
            )
        if streaming_natural and isinstance(audio_buf.data, np.memmap):
            _release_audio_memmap(audio_buf.data, disk_mappings)

    # 11. Loudness normalization and true-peak limiting
    if delivery_preset is not None and mode == "natural":
        emit_progress(
            on_progress,
            ProgressEvent(
                "finish",
                PROGRESS_FINISH_LIMITER,
                f"Applying delivery preset ({delivery_preset})",
            ),
        )
        if streaming_natural:
            pre_delivery_wav = workspace.root / "pre-delivery.wav"
            delivered_wav = workspace.root / "delivered.wav"
            encode_audio_streaming(
                buffer=assembled_buffer,
                output_path=pre_delivery_wav,
                output_bit_depth="float32",
                dither=False,
                seed_context=workspace.job_id,
            )
            apply_delivery_loudness_streaming(
                pre_delivery_wav,
                delivered_wav,
                delivery_preset,
                input_lufs=source_loudness.integrated_lufs,
            )
            pre_delivery_wav.unlink(missing_ok=True)
            mastered_stage = _create_audio_memmap(
                workspace.root / "mastered-natural.f32",
                assembled_buffer.channels,
                assembled_buffer.samples,
            )
            disk_mappings.append(mastered_stage)
            _stream_wav_into_memmap(delivered_wav, mastered_stage)
            delivered_wav.unlink(missing_ok=True)
            final_mastered_data: np.ndarray[Any, np.dtype[np.float32]] = mastered_stage
        else:
            final_mastered_data, _delivery_metrics = apply_delivery_loudness(
                assembled_buffer.data,
                assembled_buffer.sample_rate,
                delivery_preset,
                input_lufs=source_loudness.integrated_lufs,
            )
    else:
        premaster_loudness = (
            measure_loudness_and_peaks_streaming(
                assembled_buffer.data, assembled_buffer.sample_rate
            )
            if streaming_natural
            else measure_loudness_and_peaks(assembled_buffer.data, assembled_buffer.sample_rate)
        )
        target_lufs = (
            config.loudness.target_lufs_stereo
            if media.channels > 1
            else config.loudness.target_lufs_mono
        )

        static_gain_db = compute_static_master_gain(
            measured_lufs=premaster_loudness.integrated_lufs,
            target_lufs=target_lufs,
            current_true_peak_dbtp=premaster_loudness.true_peak_dbtp,
            true_peak_ceiling_dbtp=config.loudness.true_peak_ceiling_dbtp,
            max_limiter_reduction_db=config.loudness.max_limiter_reduction_db,
        )

        gain_linear = 10.0 ** (static_gain_db / 20.0)
        emit_progress(
            on_progress,
            ProgressEvent("finish", PROGRESS_FINISH_LIMITER, "Applying lookahead limiter"),
        )
        if streaming_natural:

            def on_limiter_progress(fraction: float) -> None:
                pct = (
                    PROGRESS_FINISH_LIMITER
                    + fraction * (PROGRESS_FINISH_ENCODE - PROGRESS_FINISH_LIMITER) * 0.95
                )
                emit_progress(
                    on_progress,
                    ProgressEvent("finish", round(pct, 3), "Applying lookahead limiter"),
                )

            limited_res = apply_lookahead_limiter_to_memmap(
                waveform=assembled_buffer.data,
                sample_rate=assembled_buffer.sample_rate,
                output_path=workspace.root / "mastered-natural.f32",
                input_gain_linear=gain_linear,
                ceiling_dbtp=config.loudness.true_peak_ceiling_dbtp,
                on_progress=on_limiter_progress if on_progress is not None else None,
            )
            disk_mappings.append(limited_res.limited_waveform)
        else:
            gained_data = assembled_buffer.data * gain_linear
            limited_res = apply_lookahead_limiter(
                waveform=gained_data,
                sample_rate=assembled_buffer.sample_rate,
                ceiling_dbtp=config.loudness.true_peak_ceiling_dbtp,
            )
        if limited_res.max_gain_reduction_db > config.loudness.max_limiter_reduction_db:
            logger.warning(
                f"Limiter reduced peaks by {limited_res.max_gain_reduction_db:.2f} dB, "
                f"beyond the static-gain headroom budget of "
                f"{config.loudness.max_limiter_reduction_db:.2f} dB — transient-heavy material."
            )

        if mode == "restore":
            # Master the Natural reference identically for post-mastering verification
            nat_gained = current_data * gain_linear
            nat_limited_res = apply_lookahead_limiter(
                waveform=nat_gained,
                sample_rate=target_sr,
                ceiling_dbtp=config.loudness.true_peak_ceiling_dbtp,
            )
            mastered_natural = nat_limited_res.limited_waveform
            mastered_restored = limited_res.limited_waveform

            post_master_result = guard_r.verify_post_mastering(
                mastered_natural=mastered_natural,
                mastered_restored=mastered_restored,
                segment_records=segment_records,
                starts=seg_starts,
                seg_len=seg_len,
                cutoff_hz=float(bw_est.effective_cutoff_hz),
                transition_hz=500.0,
                tolerance_rms=1e-4,
                tolerance_stft=1e-3,
                tolerance_third_octave_db=0.25,
                canonical_embedding=speaker_profile.embedding_vector if speaker_profile else None,
                variance_vector=speaker_profile.variance_vector if speaker_profile else None,
            )

            if post_master_result.fallback_applied:
                logger.warning(
                    f"Post-mastering Guard R failed ({post_master_result.reason}) — "
                    "reverting to mastered Natural audio."
                )
                final_mastered_data = mastered_natural
                reconstructed_count = counts.get("restored", 0) + counts.get("reduced", 0)
                rep_segments = RestorationSegmentCounts(
                    restored=0,
                    reduced=0,
                    reverted=counts.get("reverted", 0) + reconstructed_count,
                    bypassed=counts.get("bypassed", 0),
                    errors=counts.get("error", 0),
                )
                for ev in post_master_result.segments_evidence:
                    if not ev.passes:
                        review_segments.append(
                            {
                                "segment_index": ev.segment_index,
                                "start_time_s": ev.start_time_s,
                                "action": "post_mastering_reverted",
                                "verdict": "FAIL",
                                "reason": ev.reason,
                            }
                        )
            else:
                final_mastered_data = mastered_restored
                rep_segments = RestorationSegmentCounts(
                    restored=counts.get("restored", 0),
                    reduced=counts.get("reduced", 0),
                    reverted=counts.get("reverted", 0),
                    bypassed=counts.get("bypassed", 0),
                    errors=counts.get("error", 0),
                )

            rest_rep = RestorationReport(
                mode="restore",
                speaker_id=speaker_id,
                profile_hash=speaker_profile.compute_hash() if speaker_profile else None,
                natural_output_hash=hash_bytes(assembled_data.tobytes()),
                bandwidth={**bw_est.to_dict(), "cutoff_mode": cutoff},
                restorer={
                    "name": "hawarestore-kd",
                    "commit": "26dc21c44e11f9f19e823f02b0d4641dd5ea5af2",
                    "weights_sha256": restorer.weights_sha256,
                    "checkpoint_path": str(restorer.checkpoint_path),
                    "device": restorer.device,
                    "seed_policy": "deterministic_job_id",
                    "solver": "midpoint",
                    "steps": 4,
                    "guidance_scale": 0.0,
                    "research_quarantine": True,
                    "production_qualified": False,
                },
                segments=rep_segments,
                guard_r=rest_dec.guard_result.to_dict() if rest_dec.guard_result else {},
                review_timecodes=review_segments,
                post_mastering_verification=post_master_result.to_dict(),
            )
            restoration_report = rest_rep.to_dict()
        else:
            final_mastered_data = limited_res.limited_waveform

    mastered_buffer = AudioBuffer(
        data=final_mastered_data,
        sample_rate=assembled_buffer.sample_rate,
        channel_mode=channel_mode,
    )
    if streaming_natural:
        assert isinstance(assembled_data, np.memmap)
        _release_audio_memmap(assembled_data, disk_mappings)

    final_loudness = (
        measure_loudness_and_peaks_streaming(mastered_buffer.data, mastered_buffer.sample_rate)
        if streaming_natural
        else measure_loudness_and_peaks(mastered_buffer.data, mastered_buffer.sample_rate)
    )
    workspace.journal.append(
        JournalEvent.FINAL_VALIDATION_PASSED,
        {"lufs": final_loudness.integrated_lufs, "dbtp": final_loudness.true_peak_dbtp},
    )

    # 12. Encode master into the workspace
    emit_progress(
        on_progress,
        ProgressEvent("finish", PROGRESS_FINISH_ENCODE, "Encoding master audio"),
    )
    tmp_out = workspace.root / "candidate-output.wav.tmp"
    if streaming_natural:
        encode_audio_streaming(
            buffer=mastered_buffer,
            output_path=tmp_out,
            output_bit_depth=config.input.output_bit_depth,
            dither=config.loudness.dither,
            seed_context=workspace.job_id,
        )
    else:
        encode_audio(
            buffer=mastered_buffer,
            output_path=tmp_out,
            output_bit_depth=config.input.output_bit_depth,
            dither=config.loudness.dither,
            seed_context=workspace.job_id,
        )

    emit_progress(
        on_progress,
        ProgressEvent(
            "finish",
            PROGRESS_FINISH_END,
            f"Mastered to {final_loudness.integrated_lufs:.1f} LUFS, "
            f"{final_loudness.true_peak_dbtp:.1f} dBTP",
        ),
    )

    # 13. Audit report
    enhanced_cnt = sum(1 for r in unit_decision_records if r.final_decision == "enhanced")
    continuity_cnt = sum(
        1 for r in unit_decision_records if r.final_decision == "original_continuity"
    )
    crossfaded_cnt = sum(
        1
        for r in unit_decision_records
        if any(a.startswith(CONTINUITY_TAPER_ACTION) for a in r.finish_actions)
    )
    reverted_cnt = sum(1 for r in unit_decision_records if r.final_decision == "original_reverted")
    unverified_cnt = sum(
        1 for r in unit_decision_records if r.final_decision == "original_unverified"
    )
    error_cnt = sum(1 for r in unit_decision_records if r.final_decision == "original_error")
    no_speech_cnt = sum(
        1 for r in unit_decision_records if r.final_decision == "original_no_speech"
    )
    finish_app_cnt = sum(
        1 for r in unit_decision_records if r.finish_preset_applied in ("gentle", "minimal")
    )
    finish_byp_cnt = sum(
        1 for r in unit_decision_records if r.finish_preset_applied == "bypass" and r.is_speech
    )

    review_timecodes: list[ReviewTimecode] = []
    for r in unit_decision_records:
        if r.guard_a_verdict in (GuardVerdict.REVERT, GuardVerdict.UNVERIFIED, GuardVerdict.ERROR):
            review_timecodes.append(
                ReviewTimecode(
                    unit_id=r.unit_id,
                    start_time_s=r.start_time_s,
                    end_time_s=r.end_time_s,
                    channel=r.channel,
                    verdict=r.guard_a_verdict,
                    reason=r.decision_reason,
                )
            )

    out_sha256 = hash_file(tmp_out)

    report = HawaVoCleanReport(
        schema_version=REPORT_SCHEMA_VERSION,
        release=current_release_metadata(),
        build=current_build_metadata(),
        job_id=workspace.job_id,
        config_hash=workspace.config_hash,
        input=MediaStats(
            path=str(in_path),
            sha256=media.sha256,
            sample_rate=media.sample_rate,
            channels=media.channels,
            samples=media.samples,
            duration_s=media.duration_s,
            integrated_lufs=source_loudness.integrated_lufs,
            true_peak_dbtp=source_loudness.true_peak_dbtp,
        ),
        output=MediaStats(
            path=str(out_path),
            sha256=out_sha256,
            sample_rate=mastered_buffer.sample_rate,
            channels=mastered_buffer.channels,
            samples=mastered_buffer.samples,
            duration_s=mastered_buffer.duration_s,
            integrated_lufs=final_loudness.integrated_lufs,
            true_peak_dbtp=final_loudness.true_peak_dbtp,
        ),
        core=CoreMetadata(
            id=config.enhancement.core_id,
            algorithm=str(core_lock["algorithm"]),
            params_hash=str(core_lock["params_hash"]),
            phase_coherent=config.enhancement.phase_coherent,
            lock_sha256=core_lock_sha256,
            weight_sha256={
                str(key): str(value)
                for key, value in dict(core_lock.get("weight_sha256", {})).items()
            },
        ),
        guard=GuardMetadata(
            id=active_guard_cfg.guard_id,
            probe_hash=probe.probe_hash,
            calibration_id=str(calib_data["calibration_id"]),
            calibration_sha256=calibration_sha256,
        ),
        environment=EnvironmentMetadata(
            platform=platform.platform(),
            os_version=platform.version(),
            python_version=platform.python_version(),
            numpy_version=np.__version__,
            scipy_version=scipy.__version__,
            soundfile_version=soundfile.__version__,
            cpu_model=platform.processor(),
            runtime_versions=runtime_versions(),
            deterministic_settings=deterministic_settings(config),
        ),
        summary=UnitSummary(
            units_total=len(all_units),
            enhanced=enhanced_cnt,
            reverted=reverted_cnt,
            unverified=unverified_cnt,
            error_passthrough=error_cnt,
            continuity_reverted=continuity_cnt,
            continuity_crossfaded=crossfaded_cnt,
            no_speech=no_speech_cnt,
            finish_applied=finish_app_cnt,
            finish_bypassed=finish_byp_cnt,
        ),
        review_timecodes=review_timecodes,
        units=unit_decision_records,
        restoration=restoration_report,
    )

    json_str = serialize_json_report(report)
    txt_str = generate_human_summary(report)

    # 14. Atomic publication, then workspace cleanup
    emit_progress(on_progress, ProgressEvent("publish", PROGRESS_PUBLISH, "Publishing master"))
    dest_audio, dest_json, dest_txt = workspace.publish_atomically(
        temp_audio_path=tmp_out,
        destination_audio_path=out_path,
        json_report_str=json_str,
        txt_summary_str=txt_str,
        overwrite=overwrite,
        clean_only=clean_only,
    )

    workspace.journal.append(
        JournalEvent.OUTPUT_PUBLISHED,
        {"audio": str(dest_audio), "json": str(dest_json), "txt": str(dest_txt)},
    )
    workspace.journal.append(JournalEvent.JOB_COMPLETE)
    _close_audio_memmaps(disk_mappings)
    workspace.cleanup()

    logger.info(f"Pipeline finished successfully! Published master to {dest_audio}")
    return report


def _run_smart_safe(
    audio_buf: AudioBuffer,
    workspace: JobWorkspace,
    in_path: Path,
    out_path: Path,
    config: HawaVoCleanConfig,
    active_guard_cfg: Any,
    calib_data: Any,
    calibration_sha256: str,
    core_lock: Any,
    core_lock_sha256: str,
    media: AudioProbeResult,
    overwrite: bool,
    speaker_id: str | None = None,
    profiles_dir: str | Path = "profiles",
    allow_research_restore: bool = False,
    on_progress: ProgressCallback | None = None,
    clean_only: bool = False,
    ambience_floor_db: float | None = None,
    delivery_preset: DeliveryPreset | None = None,
    pro_repair: dict[str, bool] | None = None,
    stereo_mode: str | None = None,
    hpf_enabled: bool | None = None,
    hpf_cutoff_hz: float | None = None,
    *,
    streaming: bool = False,
    disk_mappings: list[np.ndarray[Any, np.dtype[np.float32]]] | None = None,
    render_deadline: float | None = None,
) -> HawaVoCleanReport:
    from dataclasses import asdict

    from hawavoclean.audio.encode import encode_audio
    from hawavoclean.audio.multitrack import decode_mid_side, denoise_side_channel, encode_mid_side
    from hawavoclean.audio.resample import resample_audio
    from hawavoclean.audio.types import AudioBuffer, ChannelMode
    from hawavoclean.finishing.deess import apply_split_band_deesser
    from hawavoclean.finishing.detect import (
        TILT_MAX_BRILLIANCE_LIFT_DB,
        TILT_MAX_LOW_CUT_DB,
        TILT_MAX_LOW_LIFT_DB,
        TILT_MAX_PRESENCE_LIFT_DB,
        aggregate_speech_tilt,
        measure_speech_tilt,
    )
    from hawavoclean.finishing.dynamics import apply_dialogue_leveler
    from hawavoclean.finishing.eq import apply_tonal_restoration, solve_tonal_gains
    from hawavoclean.finishing.limiter import apply_lookahead_limiter
    from hawavoclean.finishing.pro_repair import (
        ProRepairOptions,
        apply_declip,
        apply_pro_repair_chain,
        apply_room_tone_floor,
    )
    from hawavoclean.finishing.repair import remove_dc_subsonic
    from hawavoclean.hashing import hash_file
    from hawavoclean.report.summary import generate_human_summary
    from hawavoclean.report.writer import serialize_json_report
    from hawavoclean.runtime import evict_memmap_pages
    from hawavoclean.smart_safe.analyzer import analyze_audio_stream
    from hawavoclean.smart_safe.decision import SmartSafeRanker, decide_smart_safe
    from hawavoclean.smart_safe.preview import (
        SmartSafePreviewEngine,
        abstain_to_least_intervention,
        extract_preview_slice_streaming,
        select_representative_window_bounds_streaming,
        verify_post_master_invariants,
    )

    mappings: list[np.ndarray[Any, np.dtype[np.float32]]] = (
        disk_mappings if disk_mappings is not None else []
    )
    orig_sr = int(audio_buf.sample_rate)
    repair_flags = pro_repair or {}
    want_pre_declip = bool(repair_flags.get("declip"))
    want_pre_hpf = hpf_enabled is not False and (hpf_cutoff_hz is not None or hpf_enabled is True)

    # Resolve effective stereo mode on 2-channel recordings (auto switches correlated stereo to M/S).
    effective_stereo_mode = stereo_mode
    if stereo_mode == "auto" and audio_buf.channels == 2:
        try:
            cls_mode = (
                classify_channels_bounded(audio_buf, declared_mode="auto")
                if streaming
                else classify_channels(audio_buf, declared_mode="auto")
            )
            if cls_mode == ChannelMode.DUAL_MONO_SAME:
                effective_stereo_mode = "dual_mono_same"
            elif cls_mode == ChannelMode.SPLIT_SPEAKERS:
                effective_stereo_mode = "split_speakers"
        except AmbiguousStereoError:
            effective_stereo_mode = "true_stereo_ms"
            logger.info(
                "Smart Safe auto stereo detected correlated stereo; using phase-coherent "
                "true_stereo_ms Mid/Side processing"
            )

    if streaming:
        emit_progress(
            on_progress, ProgressEvent("decode", 0.15, "Analyzing acoustic environment (streaming)")
        )
        decoded_bytes = audio_buf.samples * audio_buf.channels * np.dtype(np.float32).itemsize
        workspace.check_disk_space(decoded_bytes * 2)
        workspace.check_disk_space(decoded_bytes, destination=out_path.parent)

        orig_2d: np.ndarray[Any, np.dtype[np.float32]] = (
            audio_buf.data if audio_buf.data.ndim == 2 else audio_buf.data.reshape(1, -1)
        )
        source_loudness = measure_loudness_and_peaks_streaming(orig_2d, orig_sr)

        work_native: np.ndarray[Any, np.dtype[np.float32]] = orig_2d
        if want_pre_declip:
            declip_stage = _create_audio_memmap(
                workspace.root / "smart-pre-declip.f32",
                int(work_native.shape[0]),
                int(work_native.shape[1]),
            )
            mappings.append(declip_stage)
            _apply_declip_streaming(work_native, orig_sr, declip_stage)
            work_native = declip_stage

        if want_pre_hpf:
            eff_hpf_hz = float(hpf_cutoff_hz) if hpf_cutoff_hz is not None else 80.0
            hpf_stage = _create_audio_memmap(
                workspace.root / "smart-pre-hpf.f32",
                int(work_native.shape[0]),
                int(work_native.shape[1]),
            )
            mappings.append(hpf_stage)
            _apply_hpf_streaming(work_native, orig_sr, eff_hpf_hz, hpf_stage)
            if work_native is not orig_2d and isinstance(work_native, np.memmap):
                _release_audio_memmap(work_native, mappings)
            work_native = hpf_stage

        sr = 48000
        analysis_mode = audio_buf.channel_mode if work_native.shape[0] == 2 else ChannelMode.MONO

        def _iter_analysis_chunks_48k() -> Any:
            total_native = int(work_native.shape[1])
            for start in range(0, total_native, _STREAM_STAGE_CHUNK_SAMPLES):
                end = min(total_native, start + _STREAM_STAGE_CHUNK_SAMPLES)
                blk = np.ascontiguousarray(work_native[:, start:end], dtype=np.float32)
                if orig_sr != sr:
                    blk = resample_audio(blk, orig_sr, sr)
                evict_memmap_pages(work_native, start, end)
                yield AudioBuffer(data=blk, sample_rate=sr, channel_mode=analysis_mode)

        acoustic_rep = analyze_audio_stream(_iter_analysis_chunks_48k())
        evidence = acoustic_rep.decision_evidence(reconstruction_consent=allow_research_restore)

        emit_progress(
            on_progress,
            ProgressEvent("segment", 0.30, "Generating candidate previews inside engine"),
        )
        engine = SmartSafePreviewEngine(
            sample_rate=sr,
            allow_research_restore=allow_research_restore,
            include_studio_pro=True,
        )
        speaker_profile = None
        if speaker_id is not None:
            try:
                speaker_profile = load_speaker_profile(speaker_id, profiles_root=profiles_dir)
            except Exception:
                speaker_profile = None

        ref_preview = extract_preview_slice_streaming(
            work_native,
            orig_sr,
            max_duration_s=engine.max_preview_seconds,
            target_sample_rate=sr,
        )
        emit_progress(
            on_progress,
            ProgressEvent("guard", 0.50, "Evaluating hard guards and selecting route"),
        )
        decision, previews = engine.decide(
            ref_preview,
            sr,
            acoustic_evidence=evidence,
            restore_policy="auto" if allow_research_restore else "disabled",
            speaker_profile=speaker_profile,
            speaker_profile_id=speaker_id,
            ranker=None,
            require_qualified_ranker=False,
        )
        selected_route = decision.selected_route

        def _render_streaming_route(
            route_name: Any, stage_filename: str
        ) -> tuple[np.ndarray[Any, np.dtype[np.float32]], int, str | None]:
            if route_name == "preserve":
                return work_native, orig_sr, None
            dst_samples = (
                int(work_native.shape[1])
                if orig_sr == sr
                else max(1, int(round(int(work_native.shape[1]) * sr / float(orig_sr))))
            )
            stage = _create_audio_memmap(
                workspace.root / stage_filename,
                int(work_native.shape[0]),
                dst_samples,
            )
            mappings.append(stage)
            err = _render_smart_safe_streaming(
                engine=engine,
                route_name=route_name,
                source_2d=work_native,
                source_sr=orig_sr,
                target_sr=sr,
                dst=stage,
                stereo_mode=effective_stereo_mode,
                speaker_id=speaker_id,
                allow_research_restore=allow_research_restore,
                on_progress=on_progress,
                render_deadline=render_deadline,
            )
            return stage, sr, err

        emit_progress(
            on_progress,
            ProgressEvent("enhance", 0.70, f"Rendering full master ({selected_route})"),
        )
        master_audio, out_sr, stream_render_err = _render_streaming_route(
            selected_route, "smart-master.f32"
        )
        over_budget_route = None
        if stream_render_err == _STREAM_RENDER_BUDGET_EXCEEDED and selected_route != "production":
            over_budget_route = selected_route
            if isinstance(master_audio, np.memmap):
                _release_audio_memmap(master_audio, mappings)
            # Reuse measured previews and the same safety and improvement requirements.
            previews = {
                route: preview
                for route, preview in previews.items()
                if route in ("preserve", "production")
            }
            decision = decide_smart_safe(
                evidence,
                [preview.evidence for preview in previews.values()],
                restore_policy="disabled",
                speaker_profile_id=speaker_id,
                ranker=SmartSafeRanker(
                    version=decision.ranker_version,
                    artifact_sha256=decision.ranker_sha256,
                    signed=False,
                    qualified=False,
                ),
                require_qualified_ranker=False,
            )
            selected_route = decision.selected_route
            emit_progress(
                on_progress,
                ProgressEvent(
                    "enhance", 0.70, f"Rendering a faster safe option ({selected_route})"
                ),
            )
            master_audio, out_sr, stream_render_err = _render_streaming_route(
                selected_route, "smart-master-fallback.f32"
            )

        # 5. Streaming Post-Master Invariant Verification (full-file safety scan + matched windows)
        emit_progress(on_progress, ProgressEvent("guard", 0.85, "Verifying post-master invariants"))
        scan_ok, scan_reason = _scan_audio_safety_streaming(master_audio)
        if not scan_ok:
            passed, post_master_reason = False, scan_reason
        elif selected_route == "preserve":
            passed, post_master_reason = True, "all post-master invariants verified"
        else:
            win_bounds, _ = select_representative_window_bounds_streaming(
                work_native, orig_sr, max_duration_s=12.0
            )
            ref_segs: list[np.ndarray[Any, np.dtype[np.float32]]] = []
            cand_segs: list[np.ndarray[Any, np.dtype[np.float32]]] = []
            cand_total = int(master_audio.shape[1])
            for w_start, w_end in win_bounds:
                r_raw = np.mean(work_native[:, w_start:w_end], axis=0).astype(np.float32)
                if orig_sr != out_sr and r_raw.size > 0:
                    r_seg = resample_audio(r_raw, orig_sr, out_sr)
                else:
                    r_seg = np.ascontiguousarray(r_raw, dtype=np.float32)
                c_start = int(round(w_start * out_sr / float(orig_sr)))
                c_end = min(cand_total, c_start + len(r_seg))
                c_seg = np.mean(master_audio[:, c_start:c_end], axis=0).astype(np.float32)
                n_pair = min(len(r_seg), len(c_seg))
                if n_pair > 0:
                    ref_segs.append(r_seg[:n_pair])
                    cand_segs.append(c_seg[:n_pair])
            ref_for_verify = (
                np.concatenate(ref_segs).astype(np.float32, copy=False)
                if ref_segs
                else np.zeros(0, dtype=np.float32)
            )
            check_mono = (
                np.concatenate(cand_segs).astype(np.float32, copy=False)
                if cand_segs
                else np.zeros(0, dtype=np.float32)
            )
            stream_verify_kwargs: dict[str, Any] = {}
            if speaker_profile is not None:
                stream_verify_kwargs["speaker_profile"] = speaker_profile
            passed, post_master_reason = verify_post_master_invariants(
                check_mono,
                ref_for_verify,
                selected_route,
                out_sr,
                **stream_verify_kwargs,
            )
        post_master_abstained = (not passed) or (stream_render_err is not None)

        if post_master_abstained:
            if master_audio is not work_native and isinstance(master_audio, np.memmap):
                _release_audio_memmap(master_audio, mappings)
            selected_route = abstain_to_least_intervention(previews, failed_route=selected_route)
            master_audio, out_sr, _ = _render_streaming_route(
                selected_route, "smart-master-fallback.f32"
            )

        def _swap_streaming_stage(
            current: np.ndarray[Any, np.dtype[np.float32]],
            replacement: np.memmap[Any, np.dtype[np.float32]],
        ) -> np.ndarray[Any, np.dtype[np.float32]]:
            if (
                current is not orig_2d
                and current is not work_native
                and isinstance(current, np.memmap)
            ):
                _release_audio_memmap(current, mappings)
            return replacement

        # 5.5 Opt-in post-enhancement streaming pro_repair & finishing
        want_post_surgical = bool(
            repair_flags.get("deplosive")
            or repair_flags.get("declick")
            or repair_flags.get("mouthDeclick")
            or repair_flags.get("mouth_declick")
        )
        if want_post_surgical:
            repaired_stage = _create_audio_memmap(
                workspace.root / "smart-repaired.f32",
                int(master_audio.shape[0]),
                int(master_audio.shape[1]),
            )
            mappings.append(repaired_stage)
            _apply_pro_repair_streaming(
                master_audio,
                out_sr,
                ProRepairOptions(
                    declip=False,
                    deplosive=bool(repair_flags.get("deplosive", False)),
                    declick=bool(
                        repair_flags.get(
                            "declick",
                            repair_flags.get(
                                "mouthDeclick", repair_flags.get("mouth_declick", False)
                            ),
                        )
                    ),
                    room_tone_floor=False,
                ),
                repaired_stage,
            )
            master_audio = _swap_streaming_stage(master_audio, repaired_stage)

        if repair_flags.get("tonal_restoration") or repair_flags.get("tonalRestoration"):
            tonal_stage = _create_audio_memmap(
                workspace.root / "smart-tonal.f32",
                int(master_audio.shape[0]),
                int(master_audio.shape[1]),
            )
            mappings.append(tonal_stage)
            applied_tonal = _apply_tonal_restoration_streaming(
                master_audio,
                out_sr,
                float(config.finishing.max_tonal_gain_db),
                tonal_stage,
            )
            if applied_tonal:
                master_audio = _swap_streaming_stage(master_audio, tonal_stage)
            else:
                _release_audio_memmap(tonal_stage, mappings)

        if repair_flags.get("deess"):
            deess_stage = _create_audio_memmap(
                workspace.root / "smart-deess.f32",
                int(master_audio.shape[0]),
                int(master_audio.shape[1]),
            )
            mappings.append(deess_stage)
            _apply_deess_streaming(
                master_audio,
                out_sr,
                float(config.finishing.max_deess_gr_db),
                deess_stage,
            )
            master_audio = _swap_streaming_stage(master_audio, deess_stage)

        if repair_flags.get("level_rider") or repair_flags.get("levelRider"):
            level_stage = _create_audio_memmap(
                workspace.root / "smart-level.f32",
                int(master_audio.shape[0]),
                int(master_audio.shape[1]),
            )
            mappings.append(level_stage)
            _apply_level_rider_streaming(
                master_audio,
                out_sr,
                float(config.finishing.max_compression_gr_db),
                level_stage,
            )
            master_audio = _swap_streaming_stage(master_audio, level_stage)

        if ambience_floor_db is not None:
            orig_for_floor: np.ndarray[Any, np.dtype[np.float32]] = orig_2d
            orig_floor_temp: np.memmap[Any, np.dtype[np.float32]] | None = None
            if orig_sr != out_sr:
                orig_floor_temp = _create_audio_memmap(
                    workspace.root / "smart-orig-floor.f32",
                    int(master_audio.shape[0]),
                    int(master_audio.shape[1]),
                )
                mappings.append(orig_floor_temp)
                ratio = orig_sr / float(out_sr)
                dst_len = int(master_audio.shape[1])
                src_len = int(orig_2d.shape[1])
                for start in range(0, dst_len, _STREAM_STAGE_CHUNK_SAMPLES):
                    end = min(dst_len, start + _STREAM_STAGE_CHUNK_SAMPLES)
                    s_lo = max(0, int(math.floor(start * ratio)))
                    s_hi = min(src_len, max(s_lo + 1, int(math.ceil(end * ratio))))
                    blk = resample_audio(
                        np.ascontiguousarray(orig_2d[:, s_lo:s_hi], dtype=np.float32),
                        orig_sr,
                        out_sr,
                        target_samples=end - start,
                    )
                    orig_floor_temp[:, start:end] = blk[:, : end - start]
                orig_floor_temp.flush()
                orig_for_floor = orig_floor_temp
            if orig_for_floor.shape == master_audio.shape:
                floored_stage = _create_audio_memmap(
                    workspace.root / "smart-floored.f32",
                    int(master_audio.shape[0]),
                    int(master_audio.shape[1]),
                )
                mappings.append(floored_stage)
                _apply_room_tone_floor_streaming(
                    orig_for_floor,
                    master_audio,
                    out_sr,
                    float(ambience_floor_db),
                    floored_stage,
                )
                master_audio = _swap_streaming_stage(master_audio, floored_stage)
            if orig_floor_temp is not None:
                _release_audio_memmap(orig_floor_temp, mappings)

        # The original and analysis stages are only needed through the post
        # checks and room-tone repair. Release them before the limiter or a
        # delivery preset allocates another recording-sized stage.
        for mapping in mappings[:]:
            if isinstance(mapping, np.memmap) and not np.shares_memory(mapping, master_audio):
                _release_audio_memmap(mapping, mappings)

        # 6. Streaming Delivery Preset or Lookahead Limiter
        has_explicit_dsp = bool(
            any(repair_flags.values())
            or ambience_floor_db is not None
            or (hpf_enabled is not False and (hpf_cutoff_hz is not None or hpf_enabled is True))
        )
        channel_mode = audio_buf.channel_mode if master_audio.shape[0] == 2 else ChannelMode.MONO
        if delivery_preset is not None:
            pre_delivery_wav = workspace.root / "smart-pre-delivery.wav"
            delivered_wav = workspace.root / "smart-delivered.wav"
            encode_audio_streaming(
                buffer=AudioBuffer(
                    data=master_audio, sample_rate=out_sr, channel_mode=channel_mode
                ),
                output_path=pre_delivery_wav,
                output_bit_depth="float32",
                dither=False,
                seed_context=workspace.job_id,
            )
            apply_delivery_loudness_streaming(
                pre_delivery_wav,
                delivered_wav,
                delivery_preset,
                input_lufs=source_loudness.integrated_lufs,
            )
            pre_delivery_wav.unlink(missing_ok=True)
            delivered_stage = _create_audio_memmap(
                workspace.root / "smart-delivered.f32",
                int(master_audio.shape[0]),
                int(master_audio.shape[1]),
            )
            mappings.append(delivered_stage)
            _stream_wav_into_memmap(delivered_wav, delivered_stage)
            delivered_wav.unlink(missing_ok=True)
            master_final: np.ndarray[Any, np.dtype[np.float32]] = delivered_stage
        elif selected_route == "preserve" and not has_explicit_dsp:
            master_final = master_audio
        else:
            limited_res = apply_lookahead_limiter_to_memmap(
                waveform=master_audio,
                sample_rate=out_sr,
                output_path=workspace.root / "smart-limited.f32",
                ceiling_dbtp=config.loudness.true_peak_ceiling_dbtp,
            )
            mappings.append(limited_res.limited_waveform)
            master_final = limited_res.limited_waveform

        for mapping in mappings[:]:
            if isinstance(mapping, np.memmap) and not np.shares_memory(mapping, master_final):
                _release_audio_memmap(mapping, mappings)

        # 7. Streaming Loudness & Encode (RF64-capable for >4 GiB outputs)
        tmp_out = workspace.root / "master.wav"
        out_buf_data = master_final if master_final.ndim == 2 else master_final.reshape(1, -1)
        out_buffer = AudioBuffer(data=out_buf_data, sample_rate=out_sr, channel_mode=channel_mode)
        final_loudness = measure_loudness_and_peaks_streaming(out_buf_data, out_sr)
        encode_audio_streaming(
            buffer=out_buffer,
            output_path=tmp_out,
            output_bit_depth=config.input.output_bit_depth,
            dither=config.loudness.dither,
            seed_context=workspace.job_id,
        )

        decision_summary = {
            "strategy": "smart_safe",
            "selected_route": selected_route,
            "abstained": bool(decision.abstained or post_master_abstained),
            "post_master_verified": bool(not post_master_abstained),
            **(
                {"render_budget_fallback_from": over_budget_route}
                if over_budget_route is not None
                else {}
            ),
            **(
                {"post_master_failure_reason": stream_render_err or post_master_reason}
                if post_master_abstained
                else {}
            ),
            "confidence": decision.confidence,
            "perceptual_backend": engine.perceptual_backend,
            "decision_sha256": decision.decision_sha256,
            "acoustic_evidence": asdict(evidence),
            "candidates": [
                {
                    "route": c.route,
                    "eligible": c.eligible,
                    "safe": c.safe,
                    "reasons": list(c.reasons),
                    "rank_score": c.rank_score,
                    "confidence": c.prediction_confidence,
                    "evidence_sha256": c.evidence_sha256,
                }
                for c in decision.candidates
            ],
        }

        in_stats = MediaStats(
            path=str(in_path),
            sha256=media.sha256,
            samples=media.samples,
            channels=media.channels,
            sample_rate=media.sample_rate,
            duration_s=media.duration_s,
            integrated_lufs=source_loudness.integrated_lufs,
            true_peak_dbtp=source_loudness.true_peak_dbtp,
        )
        out_sha = hash_file(tmp_out)
        out_channels, out_samples = map(int, out_buf_data.shape)
        for mapping in mappings[:]:
            if isinstance(mapping, np.memmap):
                _release_audio_memmap(mapping, mappings)
        out_stats = MediaStats(
            path=str(out_path),
            sha256=out_sha,
            samples=out_samples,
            channels=out_channels,
            sample_rate=out_sr,
            duration_s=out_samples / float(out_sr),
            integrated_lufs=final_loudness.integrated_lufs,
            true_peak_dbtp=final_loudness.true_peak_dbtp,
        )

        report = HawaVoCleanReport(
            schema_version=REPORT_SCHEMA_VERSION,
            release=current_release_metadata(),
            build=current_build_metadata(),
            job_id=workspace.job_id,
            config_hash=workspace.config_hash,
            input=in_stats,
            output=out_stats,
            core=CoreMetadata(
                id=config.enhancement.core_id,
                algorithm="smart_safe_preview_engine",
                params_hash=decision.decision_sha256,
                phase_coherent=True,
                lock_sha256=core_lock_sha256,
                weight_sha256={
                    str(k): str(v) for k, v in dict(core_lock.get("weight_sha256", {})).items()
                }
                if isinstance(core_lock, dict)
                else {},
            ),
            guard=GuardMetadata(
                id=active_guard_cfg.guard_id,
                probe_hash="",
                calibration_id=str(calib_data["calibration_id"]),
                calibration_sha256=calibration_sha256,
            ),
            environment=EnvironmentMetadata(
                platform=platform.platform(),
                os_version=platform.version(),
                python_version=platform.python_version(),
                numpy_version=np.__version__,
                scipy_version=scipy.__version__,
                soundfile_version=soundfile.__version__,
                cpu_model=platform.processor(),
                runtime_versions=runtime_versions(),
                deterministic_settings=deterministic_settings(config),
            ),
            summary=UnitSummary(
                units_total=1,
                enhanced=1 if selected_route != "preserve" else 0,
                reverted=1 if selected_route == "preserve" else 0,
            ),
            restoration=decision_summary,
        )

        json_str = serialize_json_report(report)
        txt_str = generate_human_summary(report)

        emit_progress(on_progress, ProgressEvent("publish", PROGRESS_PUBLISH, "Publishing master"))
        dest_audio, dest_json, dest_txt = workspace.publish_atomically(
            temp_audio_path=tmp_out,
            destination_audio_path=out_path,
            json_report_str=json_str,
            txt_summary_str=txt_str,
            overwrite=overwrite,
            clean_only=clean_only,
        )

        workspace.journal.append(
            JournalEvent.OUTPUT_PUBLISHED,
            {"audio": str(dest_audio), "json": str(dest_json), "txt": str(dest_txt)},
        )
        workspace.journal.append(JournalEvent.JOB_COMPLETE)
        _close_audio_memmaps(mappings)
        workspace.cleanup()

        logger.info(
            f"Smart Safe streaming pipeline finished successfully! Published master to {dest_audio}"
        )
        return report

    emit_progress(on_progress, ProgressEvent("decode", 0.15, "Analyzing acoustic environment"))
    orig_raw = np.ascontiguousarray(audio_buf.data, dtype=np.float32)
    orig_2d = orig_raw if orig_raw.ndim == 2 else orig_raw.reshape(1, -1)
    source_loudness = measure_loudness_and_peaks(orig_2d, orig_sr)

    # Pre-enhancement de-clip and explicit HPF on native-rate working copy (no-op if unrequested)
    work_native = orig_2d.copy()
    if want_pre_declip:
        work_native, _ = apply_declip(work_native, orig_sr)
    if want_pre_hpf:
        eff_hpf_hz = float(hpf_cutoff_hz) if hpf_cutoff_hz is not None else 80.0
        work_native = np.ascontiguousarray(
            np.vstack(
                [
                    remove_dc_subsonic(work_native[ch], orig_sr, cutoff_hz=eff_hpf_hz)
                    for ch in range(work_native.shape[0])
                ]
            ),
            dtype=np.float32,
        )

    # Resample to 48 kHz only for SmartSafe acoustic analysis / neural candidate evaluation.
    if orig_sr != 48000:
        gcd = math.gcd(orig_sr, 48000)
        down = orig_sr // gcd
        up = 48000 // gcd
        raw_48k = scipy.signal.resample_poly(work_native, up, down, axis=-1).astype(np.float32)
        orig_48k = scipy.signal.resample_poly(orig_2d, up, down, axis=-1).astype(np.float32)
    else:
        raw_48k = work_native
        orig_48k = orig_2d
    sr = 48000

    mono_raw = np.mean(raw_48k, axis=0).astype(np.float32)

    # 1. Bounded Streaming Acoustic Analysis
    analysis_mode = audio_buf.channel_mode if raw_48k.shape[0] == 2 else ChannelMode.MONO
    input_chunk = AudioBuffer(
        data=raw_48k.astype(np.float32, copy=False),
        sample_rate=sr,
        channel_mode=analysis_mode,
    )
    acoustic_rep = analyze_audio_stream([input_chunk])
    evidence = acoustic_rep.decision_evidence(reconstruction_consent=allow_research_restore)

    # 2. Preview Generation and Decision inside engine
    emit_progress(
        on_progress,
        ProgressEvent("segment", 0.30, "Generating candidate previews inside engine"),
    )
    engine = SmartSafePreviewEngine(
        sample_rate=sr,
        allow_research_restore=allow_research_restore,
        include_studio_pro=True,
    )
    speaker_profile = None
    if speaker_id is not None:
        try:
            speaker_profile = load_speaker_profile(speaker_id, profiles_root=profiles_dir)
        except Exception:
            speaker_profile = None

    emit_progress(
        on_progress,
        ProgressEvent("guard", 0.50, "Evaluating hard guards and selecting route"),
    )
    decision, previews = engine.decide(
        mono_raw,
        sr,
        acoustic_evidence=evidence,
        restore_policy="auto" if allow_research_restore else "disabled",
        speaker_profile=speaker_profile,
        speaker_profile_id=speaker_id,
        ranker=None,
        require_qualified_ranker=False,
    )
    selected_route = decision.selected_route

    def _render_with_stereo_mode(
        route_name: Any,
        source_2d: np.ndarray[Any, np.dtype[np.float32]],
        sample_rate_hz: int,
    ) -> tuple[np.ndarray[Any, np.dtype[np.float32]], str | None]:
        if route_name == "preserve":
            return source_2d.copy(), None
        if effective_stereo_mode == "true_stereo_ms" and source_2d.shape[0] == 2:
            mid_in, side_in = encode_mid_side(source_2d[0], source_2d[1])
            mid_out, err = engine.render_route_audio(
                route_name,
                mid_in,
                sample_rate_hz,
                speaker_profile_id=speaker_id,
                allow_research_restore=allow_research_restore,
            )
            side_out = denoise_side_channel(side_in, sample_rate_hz)
            n_target = min(len(mid_out), len(side_out))
            l_out, r_out = decode_mid_side(mid_out[:n_target], side_out[:n_target])
            return np.ascontiguousarray(np.vstack((l_out, r_out)), dtype=np.float32), err
        if effective_stereo_mode == "dual_mono_same" and source_2d.shape[0] == 2:
            mono_in = np.ascontiguousarray(0.5 * (source_2d[0] + source_2d[1]), dtype=np.float32)
            mono_out, err = engine.render_route_audio(
                route_name,
                mono_in,
                sample_rate_hz,
                speaker_profile_id=speaker_id,
                allow_research_restore=allow_research_restore,
            )
            return np.ascontiguousarray(np.vstack((mono_out, mono_out)), dtype=np.float32), err
        rendered, err = engine.render_route_audio(
            route_name,
            source_2d,
            sample_rate_hz,
            speaker_profile_id=speaker_id,
            allow_research_restore=allow_research_restore,
        )
        rendered_2d = rendered if rendered.ndim == 2 else rendered.reshape(1, -1)
        return np.ascontiguousarray(rendered_2d, dtype=np.float32), err

    # 4. Full Master Render (avoid unnecessary 44.1 -> 48 kHz resampling on preserve!)
    emit_progress(
        on_progress,
        ProgressEvent("enhance", 0.70, f"Rendering full master ({selected_route})"),
    )
    if selected_route == "preserve":
        master_audio = work_native.copy()
        render_err: str | None = None
        out_sr = orig_sr
        orig_for_floor = orig_2d
    else:
        master_audio, render_err = _render_with_stereo_mode(selected_route, raw_48k, sr)
        out_sr = sr
        orig_for_floor = orig_48k

    # 5. Post-Master Invariant Verification
    emit_progress(on_progress, ProgressEvent("guard", 0.85, "Verifying post-master invariants"))
    check_mono = np.mean(master_audio, axis=0).astype(np.float32)
    ref_for_verify = (
        np.mean(work_native, axis=0).astype(np.float32) if out_sr == orig_sr else mono_raw
    )
    verify_kwargs: dict[str, Any] = {}
    if speaker_profile is not None:
        verify_kwargs["speaker_profile"] = speaker_profile
    passed, post_master_reason = verify_post_master_invariants(
        check_mono,
        ref_for_verify,
        selected_route,
        out_sr,
        **verify_kwargs,
    )
    post_master_abstained = (not passed) or (render_err is not None)

    if post_master_abstained:
        selected_route = abstain_to_least_intervention(previews, failed_route=selected_route)
        if selected_route == "preserve":
            master_audio = work_native.copy()
            out_sr = orig_sr
            orig_for_floor = orig_2d
        else:
            master_audio, _ = _render_with_stereo_mode(selected_route, raw_48k, sr)
            out_sr = sr
            orig_for_floor = orig_48k

    # 5.5 Opt-in post-enhancement pro_repair & ambience floor
    want_post_surgical = bool(
        repair_flags.get("deplosive")
        or repair_flags.get("declick")
        or repair_flags.get("mouthDeclick")
        or repair_flags.get("mouth_declick")
    )
    if want_post_surgical:
        master_audio, _ = apply_pro_repair_chain(
            master_audio,
            out_sr,
            ProRepairOptions(
                declip=False,
                deplosive=bool(repair_flags.get("deplosive", False)),
                declick=bool(
                    repair_flags.get(
                        "declick",
                        repair_flags.get("mouthDeclick", repair_flags.get("mouth_declick", False)),
                    )
                ),
                room_tone_floor=False,
            ),
        )
    if repair_flags.get("tonal_restoration") or repair_flags.get("tonalRestoration"):
        tilts = [
            measure_speech_tilt(master_audio[ch], out_sr) for ch in range(master_audio.shape[0])
        ]
        agg_tilt = aggregate_speech_tilt(tilts)
        if agg_tilt.measured and agg_tilt.is_correction:
            cap = float(config.finishing.max_tonal_gain_db)
            low_g, pres_g, bril_g = solve_tonal_gains(
                out_sr,
                agg_tilt.low_shelf_db,
                agg_tilt.presence_db,
                agg_tilt.brilliance_db,
                max_low_cut_db=min(TILT_MAX_LOW_CUT_DB, cap),
                max_low_lift_db=min(TILT_MAX_LOW_LIFT_DB, cap),
                max_presence_db=min(TILT_MAX_PRESENCE_LIFT_DB, cap),
                max_brilliance_db=min(TILT_MAX_BRILLIANCE_LIFT_DB, cap),
            )
            master_audio = np.ascontiguousarray(
                np.vstack(
                    [
                        apply_tonal_restoration(
                            master_audio[ch], out_sr, low_g, pres_g, bril_g, max_abs_gain_db=cap
                        )
                        for ch in range(master_audio.shape[0])
                    ]
                ),
                dtype=np.float32,
            )
    if repair_flags.get("deess"):
        master_audio = np.ascontiguousarray(
            np.vstack(
                [
                    apply_split_band_deesser(
                        master_audio[ch], out_sr, max_reduction_db=config.finishing.max_deess_gr_db
                    )[0]
                    for ch in range(master_audio.shape[0])
                ]
            ),
            dtype=np.float32,
        )
    if repair_flags.get("level_rider") or repair_flags.get("levelRider"):
        master_audio = np.ascontiguousarray(
            np.vstack(
                [
                    apply_dialogue_leveler(
                        master_audio[ch],
                        out_sr,
                        max_gain_reduction_db=config.finishing.max_compression_gr_db,
                    )[0]
                    for ch in range(master_audio.shape[0])
                ]
            ),
            dtype=np.float32,
        )
    if ambience_floor_db is not None and orig_for_floor.shape == master_audio.shape:
        master_audio = apply_room_tone_floor(
            orig_for_floor,
            master_audio,
            out_sr,
            target_floor_db=float(ambience_floor_db),
        )

    # 6. Delivery preset or True-Peak Limiting (bypass limiter on unmodified preserve)
    has_explicit_dsp = bool(
        any(repair_flags.values())
        or ambience_floor_db is not None
        or (hpf_enabled is not False and (hpf_cutoff_hz is not None or hpf_enabled is True))
    )
    if delivery_preset is not None:
        master_final, _ = apply_delivery_loudness(
            master_audio,
            out_sr,
            delivery_preset,
            input_lufs=source_loudness.integrated_lufs,
        )
    elif selected_route == "preserve" and not has_explicit_dsp:
        master_final = master_audio
    else:
        res = apply_lookahead_limiter(
            master_audio, out_sr, ceiling_dbtp=config.loudness.true_peak_ceiling_dbtp
        )
        master_final = res.limited_waveform

    # 7. Write temp audio with TPDF dither and populate loudness stats in report
    tmp_out = workspace.root / "master.wav"
    out_buf_data = master_final if master_final.ndim == 2 else master_final.reshape(1, -1)
    channel_mode = audio_buf.channel_mode if out_buf_data.shape[0] == 2 else ChannelMode.MONO
    out_buffer = AudioBuffer(data=out_buf_data, sample_rate=out_sr, channel_mode=channel_mode)
    final_loudness = measure_loudness_and_peaks(out_buf_data, out_sr)
    encode_audio(
        out_buffer,
        tmp_out,
        output_bit_depth=config.input.output_bit_depth,
        dither=config.loudness.dither,
        seed_context=workspace.job_id,
    )

    from dataclasses import asdict

    decision_summary = {
        "strategy": "smart_safe",
        "selected_route": selected_route,
        "abstained": bool(decision.abstained or post_master_abstained),
        "post_master_verified": bool(not post_master_abstained),
        **(
            {"post_master_failure_reason": render_err or post_master_reason}
            if post_master_abstained
            else {}
        ),
        "confidence": decision.confidence,
        "perceptual_backend": engine.perceptual_backend,
        "decision_sha256": decision.decision_sha256,
        "acoustic_evidence": asdict(evidence),
        "candidates": [
            {
                "route": c.route,
                "eligible": c.eligible,
                "safe": c.safe,
                "reasons": list(c.reasons),
                "rank_score": c.rank_score,
                "confidence": c.prediction_confidence,
                "evidence_sha256": c.evidence_sha256,
            }
            for c in decision.candidates
        ],
    }

    in_stats = MediaStats(
        path=str(in_path),
        sha256=media.sha256,
        samples=media.samples,
        channels=media.channels,
        sample_rate=media.sample_rate,
        duration_s=media.duration_s,
        integrated_lufs=source_loudness.integrated_lufs,
        true_peak_dbtp=source_loudness.true_peak_dbtp,
    )
    out_sha = hash_file(tmp_out)
    out_samples = out_buf_data.shape[-1]
    out_stats = MediaStats(
        path=str(out_path),
        sha256=out_sha,
        samples=out_samples,
        channels=out_buf_data.shape[0],
        sample_rate=out_sr,
        duration_s=out_samples / float(out_sr),
        integrated_lufs=final_loudness.integrated_lufs,
        true_peak_dbtp=final_loudness.true_peak_dbtp,
    )

    report = HawaVoCleanReport(
        schema_version=REPORT_SCHEMA_VERSION,
        release=current_release_metadata(),
        build=current_build_metadata(),
        job_id=workspace.job_id,
        config_hash=workspace.config_hash,
        input=in_stats,
        output=out_stats,
        core=CoreMetadata(
            id=config.enhancement.core_id,
            algorithm="smart_safe_preview_engine",
            params_hash=decision.decision_sha256,
            phase_coherent=True,
            lock_sha256=core_lock_sha256,
            weight_sha256={
                str(k): str(v) for k, v in dict(core_lock.get("weight_sha256", {})).items()
            }
            if isinstance(core_lock, dict)
            else {},
        ),
        guard=GuardMetadata(
            id=active_guard_cfg.guard_id,
            probe_hash="",
            calibration_id=str(calib_data["calibration_id"]),
            calibration_sha256=calibration_sha256,
        ),
        environment=EnvironmentMetadata(
            platform=platform.platform(),
            os_version=platform.version(),
            python_version=platform.python_version(),
            numpy_version=np.__version__,
            scipy_version=scipy.__version__,
            soundfile_version=soundfile.__version__,
            cpu_model=platform.processor(),
            runtime_versions=runtime_versions(),
            deterministic_settings=deterministic_settings(config),
        ),
        summary=UnitSummary(
            units_total=1,
            enhanced=1 if selected_route != "preserve" else 0,
            reverted=1 if selected_route == "preserve" else 0,
        ),
        restoration=decision_summary,
    )

    json_str = serialize_json_report(report)
    txt_str = generate_human_summary(report)

    emit_progress(on_progress, ProgressEvent("publish", PROGRESS_PUBLISH, "Publishing master"))
    dest_audio, dest_json, dest_txt = workspace.publish_atomically(
        temp_audio_path=tmp_out,
        destination_audio_path=out_path,
        json_report_str=json_str,
        txt_summary_str=txt_str,
        overwrite=overwrite,
        clean_only=clean_only,
    )

    workspace.journal.append(
        JournalEvent.OUTPUT_PUBLISHED,
        {"audio": str(dest_audio), "json": str(dest_json), "txt": str(dest_txt)},
    )
    workspace.journal.append(JournalEvent.JOB_COMPLETE)
    _close_audio_memmaps(mappings)
    workspace.cleanup()

    logger.info(f"Smart Safe pipeline finished successfully! Published master to {dest_audio}")
    return report
