"""Bounded offline speech-first automatic cleanup and final-output verification.

The router is experimental. It uses actual measured evidence and guarded,
level-matched candidates; it does not represent a listener-qualified ranker or
promise recovered words. Original encoded bytes are never modified.
"""

from __future__ import annotations

import argparse
import inspect
import json
import math
import os
import signal
import subprocess
import sys
import time
from collections import deque
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import asdict
from pathlib import Path
from typing import Any, cast

import numpy as np
import soundfile as sf

from hawavoclean.audio.decode import iter_decode_audio
from hawavoclean.audio.probe import probe_audio
from hawavoclean.audio.resample import resample_audio
from hawavoclean.audio.types import AudioBuffer
from hawavoclean.auto_strategy import (
    STRATEGY_REVISION,
    aggregate_window_evidence,
    denoiser_showed_noise_benefit,
    plan_linked_speech_leveling,
    prefer_denoiser_comparison,
    quality_regression,
    select_comparison_windows,
    verification_windows,
)
from hawavoclean.finishing.limiter import apply_lookahead_limiter
from hawavoclean.finishing.loudness import measure_loudness_and_peaks
from hawavoclean.hashing import hash_bytes, hash_file, hash_json_canonical
from hawavoclean.smart_safe.analyzer import StreamingAcousticReport, analyze_audio_stream
from hawavoclean.smart_safe.decision import Route

MAX_INPUT_BYTES = 2_000_000_000
MAX_ARTIFACT_BYTES = 2_000_000_000
MAX_JOB_BYTES = 5_000_000_000
LONG_FORM_METADATA_RESERVE_BYTES = 1024 * 1024
# At two hours of 48 kHz stereo, each float32 stage takes 2.76 GB.
# A pinned reference, overlapping DSP/codec stages and the input share this
# bounded disk allowance. The worker applies a separate process-tree RSS cap.
MAX_SCRATCH_BYTES = 16 * 1024 * 1024 * 1024
MAX_SECONDS = 7200
SHORT_FORM_MAX_SECONDS = 120
MAX_TIMEOUT_SECONDS = 3600
MAX_INGEST_SAMPLE_RATE = 384_000
POLICY = "speech-preserve-v1"
ROUTES = ("production", "studio", "studio_pro", "dereverb", "lowband")
CHECK_LIMITATION = (
    "Automatic acoustic and quality estimates are experimental. "
    "Technical checks do not prove every word or speaker trait was preserved."
)
TREATMENT_NAMES = {
    "studio": "Speech noise reduction",
    "studio_pro": "Deep speech noise reduction",
    "production": "Gentle noise reduction",
    "dereverb": "Room echo reduction",
    "lowband": "Low-band speech cleanup",
    "delivery": "Measured audio finishing",
    "restore_source": "Optional source reconstruction",
    "preserve": "Original kept unchanged",
}


def _offline() -> dict[str, str]:
    env = {
        key: value
        for key, value in os.environ.items()
        if not any(
            token in key.upper() for token in ("KEY", "TOKEN", "SECRET", "PASSWORD", "SUPABASE")
        )
    }
    env.update(
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        OLLAMA_NO_CLOUD="1",
        HAWAVOCLEAN_CHAT_PROVIDER="rules",
        PYTHONDONTWRITEBYTECODE="1",
    )
    return env


def _json(path: Path, data: Any) -> None:
    encoded = json.dumps(data, sort_keys=True, allow_nan=False).encode()
    if len(encoded) > 65536:
        raise ValueError("Automatic report exceeds its bounded size.")
    tmp = path.with_suffix(".tmp")
    with tmp.open("xb") as stream:
        stream.write(encoded)
    os.replace(tmp, path)


def _read(path: Path) -> tuple[np.ndarray, int]:
    audio, sr = sf.read(path, dtype="float32", always_2d=True)
    return np.ascontiguousarray(audio.T), int(sr)


def _valid(audio: np.ndarray, shape: tuple[int, ...]) -> bool:
    return bool(
        audio.shape == shape
        and audio.size
        and np.isfinite(audio).all()
        and float(np.max(np.abs(audio))) <= 10
    )


def _wav(path: Path, audio: np.ndarray, sr: int, subtype: str = "FLOAT") -> None:
    if path.exists() or path.is_symlink():
        raise ValueError("Automatic artifacts are immutable.")
    sf.write(path, audio.T, sr, subtype=subtype, format="WAV")
    if path.stat().st_size > MAX_ARTIFACT_BYTES:
        raise ValueError("Automatic artifact exceeds the delivery limit.")


def _measure(audio: np.ndarray, sr: int) -> dict[str, float | None]:
    measured = measure_loudness_and_peaks(audio, sr)
    lufs = float(measured.integrated_lufs)
    peak = float(measured.true_peak_dbtp)
    return {
        "lufs": lufs if math.isfinite(lufs) else None,
        "true_peak_dbtp": peak if math.isfinite(peak) else None,
    }


def _long_form_artifact_budget(source_bytes: int) -> int:
    # A successful cleanup publishes both the canonical reference and its
    # timeline-aligned result. Reserve room for both even before selection.
    return min(
        MAX_ARTIFACT_BYTES, (MAX_JOB_BYTES - source_bytes - LONG_FORM_METADATA_RESERVE_BYTES) // 2
    )


def _choose_long_form_wav_subtype(frames: int, channels: int, artifact_budget: int) -> str:
    """Keep 24-bit WAV when the reference and result can both be delivered."""
    pcm24_bytes = frames * channels * 3 + 4096
    return "PCM_24" if pcm24_bytes <= artifact_budget - 50_000_000 else "PCM_16"


def _measure_file_streaming(
    path: Path,
    *,
    check: Callable[[], None] | None = None,
    chunk_frames: int = 262_144,
    measure_loudness: bool = True,
) -> dict[str, float | None]:
    """Scan the entire file for true peaks, with optional integrated LUFS."""
    from hawavoclean.finishing.loudness import LOUDNESS_BLOCK_SIZE_S, StreamingLoudnessMeter
    from hawavoclean.finishing.truepeak import EDGE as TP_EDGE
    from hawavoclean.finishing.truepeak import oversampled_peak_linear_window

    with sf.SoundFile(path) as stream, ExitStack() as resources:
        sr = int(stream.samplerate)
        channels = int(stream.channels)
        total = int(stream.frames)
        if total <= 0 or channels <= 0 or sr <= 0:
            return {"lufs": None, "true_peak_dbtp": None}
        # Very short, quiet clips use the loudness meter's established sample-peak fallback.
        meter = (
            StreamingLoudnessMeter(sr, channels)
            if measure_loudness or total < sr * LOUDNESS_BLOCK_SIZE_S
            else None
        )
        # Peak windows are independent. Keep reads and loudness ordered and at
        # most two peak windows in flight, regardless of recording length.
        pool = (
            resources.enter_context(ThreadPoolExecutor(max_workers=2))
            if total > 2 * chunk_frames and channels <= 2 and (os.cpu_count() or 1) >= 4
            else None
        )
        pending: deque[Future[float]] = deque()
        max_tp = 0.0
        tail = np.empty((channels, 0), dtype=np.float32)
        deferred = 0
        pos = 0
        while pos < total:
            if check is not None:
                check()
            take = min(chunk_frames, total - pos)
            raw = stream.read(take, dtype="float32", always_2d=True).T
            if raw.shape[1] != take:
                raise ValueError("Audio ended before its declared sample count.")
            pos += take
            buf = np.concatenate((tail, raw), axis=1) if tail.shape[1] else raw
            # Include the previous block's deferred frames now that right context is available.
            core_start = tail.shape[1] - deferred
            core_end = buf.shape[1]
            eval_end = core_end if pos == total else max(core_start, core_end - TP_EDGE)
            if eval_end > core_start:
                if pool is None:
                    max_tp = max(
                        max_tp, oversampled_peak_linear_window(buf, 4, core_start, eval_end)
                    )
                else:
                    if len(pending) == 2:
                        max_tp = max(max_tp, pending.popleft().result())
                    pending.append(
                        pool.submit(oversampled_peak_linear_window, buf, 4, core_start, eval_end)
                    )
            if meter is not None:
                meter.push(raw)
            elif not np.isfinite(raw).all():
                raise ValueError("Audio contains invalid samples.")
            deferred = core_end - eval_end
            keep = min(buf.shape[1], 2 * TP_EDGE)
            tail = np.ascontiguousarray(buf[:, buf.shape[1] - keep :], dtype=np.float32)
        for block in pending:
            max_tp = max(max_tp, block.result())
        measured = meter.finish(max_tp) if meter is not None else None
        lufs = measured.integrated_lufs if measure_loudness and measured is not None else None
        peak = (
            measured.true_peak_dbtp
            if measured is not None
            else float(20.0 * np.log10(max_tp + 1e-9))
        )
        return {
            "lufs": lufs if lufs is not None and math.isfinite(lufs) else None,
            "true_peak_dbtp": peak if math.isfinite(peak) else None,
        }


def _stream_copy_or_resample_wav(
    src_path: Path,
    dst_path: Path,
    *,
    target_sr: int,
    target_frames: int,
    channels: int,
    subtype: str,
    gain_linear: float = 1.0,
    check: Callable[[], None] | None = None,
) -> None:
    """Copy or resample a WAV to exact (target_sr, target_frames, channels) in O(1) RAM."""
    if dst_path.exists() or dst_path.is_symlink():
        raise ValueError("Automatic artifacts are immutable.")
    src_info = sf.info(src_path)
    if src_info.channels != channels:
        raise ValueError("Long-form candidate changed channel layout.")
    if src_info.samplerate == target_sr and src_info.frames == target_frames:
        with (
            sf.SoundFile(src_path) as reader,
            sf.SoundFile(
                dst_path,
                mode="w",
                samplerate=target_sr,
                channels=channels,
                format="WAV",
                subtype=subtype,
            ) as writer,
        ):
            for block in reader.blocks(blocksize=131_072, dtype="float32", always_2d=True):
                if check is not None:
                    check()
                if not np.isfinite(block).all():
                    raise ValueError("Long-form output contains invalid samples.")
                if gain_linear != 1.0:
                    block = np.asarray(block * np.float32(gain_linear), dtype=np.float32)
                writer.write(block)
    else:
        # Streaming overlapped polyphase resample to match reference timeline exactly.
        ratio = src_info.samplerate / float(target_sr)
        chunk_out = 262_144
        pad_src = max(64, int(round(0.05 * src_info.samplerate)))
        written = 0
        with (
            sf.SoundFile(src_path) as reader,
            sf.SoundFile(
                dst_path,
                mode="w",
                samplerate=target_sr,
                channels=channels,
                format="WAV",
                subtype=subtype,
            ) as writer,
        ):
            while written < target_frames:
                if check is not None:
                    check()
                want = min(chunk_out, target_frames - written)
                src_start = int(math.floor(written * ratio))
                src_end = int(math.ceil((written + want) * ratio))
                lo = max(0, src_start - pad_src)
                hi = min(src_info.frames, src_end + pad_src)
                reader.seek(lo)
                raw = reader.read(max(1, hi - lo), dtype="float32", always_2d=True).T
                expected_out = max(
                    1, int(round((hi - lo) * target_sr / float(src_info.samplerate)))
                )
                res = resample_audio(raw, src_info.samplerate, target_sr, expected_out)
                lead = int(round((src_start - lo) * target_sr / float(src_info.samplerate)))
                piece = res[:, lead : lead + want]
                if piece.shape[1] < want:
                    piece = np.pad(piece, ((0, 0), (0, want - piece.shape[1])), mode="edge")
                if not np.isfinite(piece).all():
                    raise ValueError("Resampled long-form output contains invalid samples.")
                if gain_linear != 1.0:
                    piece = np.asarray(piece * np.float32(gain_linear), dtype=np.float32)
                writer.write(piece.T)
                written += want
    if dst_path.stat().st_size > MAX_ARTIFACT_BYTES:
        raise ValueError("Automatic artifact exceeds the delivery limit.")


def _stream_splice_region_wav(
    reference_path: Path,
    region_processed_path: Path,
    dst_path: Path,
    *,
    start_sample: int,
    end_sample: int,
    pad_left: int,
    sr: int,
    channels: int,
    subtype: str,
    fade_ms: float = 20.0,
    check: Callable[[], None] | None = None,
) -> None:
    """Splice a cleaned regional WAV back into a long reference WAV in O(1) RAM."""
    if dst_path.exists() or dst_path.is_symlink():
        raise ValueError("Automatic artifacts are immutable.")
    ref_info = sf.info(reference_path)
    total = int(ref_info.frames)
    region_len = end_sample - start_sample
    fade_samples = min(round(sr * fade_ms / 1000.0), region_len // 4) if fade_ms > 0 else 0
    block_size = 131_072
    with (
        sf.SoundFile(reference_path) as ref_f,
        sf.SoundFile(region_processed_path) as reg_f,
        sf.SoundFile(
            dst_path,
            mode="w",
            samplerate=sr,
            channels=channels,
            format="WAV",
            subtype=subtype,
        ) as out_f,
    ):
        # 1. Copy untouched prefix [0, start_sample)
        rem = start_sample
        while rem > 0:
            if check is not None:
                check()
            blk = ref_f.read(min(block_size, rem), dtype="float32", always_2d=True)
            out_f.write(blk)
            rem -= len(blk)
        # 2. Blend region [start_sample, end_sample) with cosine crossfades at boundaries
        reg_f.seek(pad_left)
        pos = 0
        while pos < region_len:
            if check is not None:
                check()
            take = min(block_size, region_len - pos)
            orig_blk = ref_f.read(take, dtype="float32", always_2d=True).astype(np.float64)
            proc_blk = reg_f.read(take, dtype="float32", always_2d=True).astype(np.float64)
            if proc_blk.shape != orig_blk.shape or not np.isfinite(proc_blk).all():
                raise ValueError("Regional output timeline mismatch.")
            idx = np.arange(pos, pos + take, dtype=np.float64)
            alpha = np.ones(take, dtype=np.float64)
            if fade_samples > 0 and start_sample > 0:
                mask_in = idx < fade_samples
                if np.any(mask_in):
                    t_in = (idx[mask_in] + 1.0) / (fade_samples + 1.0)
                    alpha[mask_in] = 0.5 * (1.0 - np.cos(np.pi * t_in))
            if fade_samples > 0 and end_sample < total:
                dist_end = region_len - 1.0 - idx
                mask_out = dist_end < fade_samples
                if np.any(mask_out):
                    t_out = (fade_samples - dist_end[mask_out]) / (fade_samples + 1.0)
                    alpha[mask_out] = np.minimum(
                        alpha[mask_out], 0.5 * (1.0 + np.cos(np.pi * t_out))
                    )
            blended = (1.0 - alpha[:, np.newaxis]) * orig_blk + alpha[:, np.newaxis] * proc_blk
            out_f.write(blended.astype(np.float32))
            pos += take
        # 3. Copy untouched suffix [end_sample, total)
        rem = total - end_sample
        while rem > 0:
            if check is not None:
                check()
            blk = ref_f.read(min(block_size, rem), dtype="float32", always_2d=True)
            if len(blk) == 0:
                break
            out_f.write(blk)
            rem -= len(blk)
    if dst_path.stat().st_size > MAX_ARTIFACT_BYTES:
        raise ValueError("Automatic artifact exceeds the delivery limit.")


def _listening_match(
    original: dict[str, float | None], result: dict[str, float | None]
) -> dict[str, float]:
    a, b = original.get("lufs"), result.get("lufs")
    if a is None or b is None or min(a, b) < -69:
        return {"original_gain_db": 0.0, "result_gain_db": 0.0}
    target = min(a, b)
    return {
        "original_gain_db": max(-30.0, min(0.0, target - a)),
        "result_gain_db": max(-30.0, min(0.0, target - b)),
    }


def _matched(candidate: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Analysis-only RMS match. Actual output gain is verified separately."""
    ref_rms = float(np.sqrt(np.mean(reference.astype(np.float64) ** 2)))
    cand_rms = float(np.sqrt(np.mean(candidate.astype(np.float64) ** 2)))
    if ref_rms < 1e-8 or cand_rms < 1e-8:
        return candidate.copy()
    return np.asarray(candidate * min(4.0, max(0.25, ref_rms / cand_rms)), dtype=np.float32)


def _guard(
    reference: np.ndarray, candidate: np.ndarray, sr: int, route: str, cutoff: float = 8000.0
) -> tuple[bool, str]:
    if not _valid(candidate, reference.shape):
        return False, "Invalid samples or changed channel/timeline structure."
    if route == "preserve":
        return True, "Structure and finite samples checked."
    from hawavoclean.smart_safe.preview import verify_post_master_invariants

    # Each channel is checked independently; averaging anti-phase/split mics is unsafe.
    for ref, cand in zip(reference, candidate, strict=True):
        ref48 = resample_audio(ref, sr, 48000)
        cand48 = resample_audio(_matched(cand, ref), sr, 48000, len(ref48))
        passed, reason = verify_post_master_invariants(
            cand48,
            ref48,
            cast(Route, "production" if route == "delivery" else route),
            48000,
            cutoff_hz=cutoff,
            max_peak=1.5,
        )
        if not passed:
            return False, reason
    return True, "Per-channel final artifact/content-risk checks passed."


def _quality(audio: np.ndarray, sr: int) -> dict[str, Any]:
    from hawavoclean.guard.perceptual_mos import PerceptualQualityScorer

    scorer = PerceptualQualityScorer(backend="auto")
    scores = [
        asdict(scorer.score(channel, sr))
        for channel in audio
        if float(np.sqrt(np.mean(channel.astype(np.float64) ** 2))) > 1e-7
    ]
    if not scores:
        return {
            "backend": "silence",
            "mos": 1.0,
            "noisiness": 1.0,
            "discontinuity": 1.0,
            "coloration": 1.0,
            "calibrated": False,
        }
    return {
        key: scores[0][key]
        if key in ("backend", "calibrated")
        else float(np.mean([entry[key] for entry in scores]))
        for key in ("backend", "mos", "noisiness", "discontinuity", "coloration", "calibrated")
    }


def _core(
    audio: np.ndarray, sr: int, route: str, plan: dict[str, Any]
) -> tuple[np.ndarray, dict[str, Any]]:
    if route == "delivery":
        return audio.copy(), {"core_id": None, "provider": "cpu", "algorithm": "bounded_delivery"}
    if route == "restore_source":
        if not plan.get("allow_reconstruction"):
            raise ValueError("Reconstruction permission is required.")
        from hawavoclean.restoration.neural_bwe import NeuralBWERestorer

        restoration = NeuralBWERestorer(device="auto").render(
            audio, sr, effective_cutoff_hz=plan["cutoff_hz"], strengths=[0.5]
        )
        candidate = next((item for item in restoration.candidates if item.strength > 0), None)
        if not restoration.success or candidate is None:
            raise ValueError("Guarded source reconstruction is unavailable or refused.")
        restored = resample_audio(candidate.audio, 48000, sr, audio.shape[-1])
        from hawavoclean.restoration.neural_bwe import LAVASR_V2_WEIGHTS_SHA256

        return restored, {
            "core_id": "lavasr-v2-48k",
            "provider": restoration.provider,
            "weights_sha256": LAVASR_V2_WEIGHTS_SHA256,
            "algorithm": "experimental_source_bandwidth_extension",
        }
    from hawavoclean.enhancement.factory import resolve_core
    from hawavoclean.natural_contract import load_natural_route_contract

    contract = load_natural_route_contract(route)
    registration = resolve_core(contract.config.enhancement.core_id)
    kwargs: dict[str, Any] = {}
    if "device" in inspect.signature(registration.enhancer_class).parameters:
        kwargs["device"] = contract.provider
    enhancer = registration.enhancer_class(**kwargs)
    working = audio if route == "studio" else resample_audio(audio, sr, 48000)
    channels = []
    unit_count = 0
    for channel_index, channel in enumerate(working):
        if route == "studio":
            # The owner-preferred native Studio route uses contextual speech
            # units. Feeding a whole take through DFN3 at once changes its
            # recurrent adaptation and is not the same rendering strategy.
            rendered = channel.copy()
            units = plan["studio_units"][channel_index]
            origin = int(plan.get("render_origin", 0))
            for unit in units:
                if not unit["is_speech"]:
                    continue
                context_start = unit["context_start_sample"] - origin
                context_end = unit["context_end_sample"] - origin
                # Preview inputs contain the complete original context of
                # every source unit that contributes to their scored passage.
                # Partial neighboring units lie outside that scored passage.
                if context_start < 0 or context_end > len(channel):
                    continue
                context = channel[context_start:context_end]
                model_input = resample_audio(context, sr, 48000)
                enhanced = enhancer.enhance(model_input, 48000)
                if enhanced.sample_rate != 48000 or enhanced.waveform.shape != model_input.shape:
                    raise ValueError("Speech core changed the contextual source timeline.")
                native = resample_audio(enhanced.waveform, 48000, sr, len(context))
                start = unit["start_sample"] - unit["context_start_sample"]
                rendered[unit["start_sample"] - origin : unit["end_sample"] - origin] = native[
                    start : start + unit["end_sample"] - unit["start_sample"]
                ]
                unit_count += 1
            channels.append(rendered)
        else:
            enhanced = enhancer.enhance(channel, 48000)
            if enhanced.sample_rate != 48000 or enhanced.waveform.shape != channel.shape:
                raise ValueError("Enhancement core changed the source timeline.")
            channels.append(enhanced.waveform)
    if route == "studio" and unit_count == 0:
        raise ValueError("No reliable speech unit was rendered; neural cleanup was not applied.")
    result = np.stack(channels)
    if not np.isfinite(result).all():
        raise ValueError("Enhancement returned invalid samples.")
    if route != "studio":
        result = resample_audio(result, 48000, sr, audio.shape[-1])
    if route == "production":
        # The phase-coherent Wiener route permits conservative source blending.
        strength = float(plan.get("strength", 0.6))
        result = strength * result + (1 - strength) * audio
    return np.asarray(result, dtype=np.float32), {
        **asdict(enhancer.metadata),
        "provider": contract.provider,
        "lock_sha256": contract.core_lock_sha256,
        "contract_sha256": contract.manifest_sha256,
        "config_sha256": contract.config.compute_hash(),
        "rendering": {
            "method": "contextual_speech_units" if route == "studio" else "native_core",
            "speech_units": unit_count if route == "studio" else None,
            "context_seconds": contract.config.segmentation.context_duration_s
            if route == "studio"
            else None,
        },
    }


def _finish(
    audio: np.ndarray,
    sr: int,
    plan: dict[str, Any],
    gains: np.ndarray,
    *,
    preview: bool = False,
    gain_output: np.ndarray | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    current = audio.astype(np.float32, copy=True)
    from hawavoclean.auto_defects import subtract_mains_lines
    from hawavoclean.finishing.repair import remove_electrical_hum

    actions: dict[str, Any] = {"dc": False, "hum": False, "clicks": 0, "deess": False}
    for i, stage in enumerate(plan["channel_stages"]):
        if stage["dc"]:
            current[i] -= float(stage["dc"])
            actions["dc"] = True
        if stage["hum"]:
            current[i] = remove_electrical_hum(current[i], sr, hum_freq_hz=stage["hum"])
            actions["hum"] = True
        offset = plan.get("preview_context_start", 0) if preview else 0
        if stage.get("hum_lines"):
            current[i] = subtract_mains_lines(
                current[i], sr, stage["hum_lines"], start_sample=offset
            )
            actions["hum"] = True
        for position in stage.get("click_positions", []):
            index = position - offset
            if 2 <= index < current.shape[-1] - 2:
                current[i, index] = 0.5 * (current[i, index - 1] + current[i, index + 1])
                actions["clicks"] += 1
        # De-essing remains a disclosed skip until a source-derived fixed
        # envelope can be replayed identically; do not retune it on previews.
    if (
        gains.shape != audio.shape
        or not np.isfinite(gains).all()
        or np.min(gains) < 10 ** (-3 / 20) - 1e-6
        or np.max(gains) > 10 ** (2 / 20) + 1e-6
    ):
        raise ValueError("Source-derived rider exceeds its fixed gain bounds.")
    current *= gains
    # This gain is frozen from the FULL original before any preview. Natural
    # uses unity; Podcast aims at the declared mono/stereo target within the
    # same bounded gain/headroom policy. Never normalize each excerpt anew.
    gain_db = float(plan.get("static_gain_db", 0.0))
    if not math.isfinite(gain_db) or not -6.0 <= gain_db <= 6.0:
        raise ValueError("Static delivery gain exceeds its fixed bounds.")
    current *= np.float32(10 ** (gain_db / 20))
    limited = apply_lookahead_limiter(current, sr, ceiling_dbtp=-1.05)
    if limited.max_gain_reduction_db > 3.0:
        raise ValueError("Required limiting exceeds the conservative 3 dB budget.")
    actions.update(
        static_gain_db=gain_db,
        limiter_max_gr_db=limited.max_gain_reduction_db,
        changed=not np.array_equal(limited.limited_waveform, audio),
    )
    if gain_output is not None:
        if gain_output.shape != audio.shape:
            raise ValueError("Analysis gain envelope changed the source timeline or channels.")
        envelope = limited.gain_envelope
        if envelope.size == 0 and limited.max_gain_reduction_db == 0:
            envelope = np.ones(audio.shape[-1], dtype=np.float32)
        if (
            envelope.shape != (audio.shape[-1],)
            or not np.isfinite(envelope).all()
            or np.min(envelope) < 10 ** (-3 / 20) - 1e-6
            or np.max(envelope) > 1.000001
        ):
            raise ValueError("Limiter did not provide its exact bounded positive gain envelope.")
        gain_output[...] = gains * np.float32(10 ** (gain_db / 20)) * envelope[np.newaxis, :]
        actions.update(
            analysis_gain_min=float(np.min(gain_output)),
            analysis_gain_max=float(np.max(gain_output)),
            analysis_gain_sha256=hash_bytes(gain_output.tobytes()),
        )
    return np.asarray(limited.limited_waveform, dtype=np.float32), actions


def _analysis_copy(
    final: np.ndarray, gains: np.ndarray, source_shape: tuple[int, ...]
) -> np.ndarray:
    """Undo ONLY recorded bounded positive rider/static/limiter gain for guards.

    Model output, repair, filters, encoder changes and added transients remain
    present. Physical checks and quality scoring still use the actual delivery.
    """
    if (
        not _valid(final, source_shape)
        or gains.shape != source_shape
        or not np.isfinite(gains).all()
    ):
        raise ValueError("Final encoded samples and analysis gains must retain source structure.")
    if np.min(gains) < 10 ** (-12.001 / 20) or np.max(gains) > 10 ** (8.001 / 20):
        raise ValueError("Recorded analysis gains exceed the combined finishing bounds.")
    return np.asarray(final / gains, dtype=np.float32)


_MAX_PLAN_JSON_BYTES = 8 * 1024 * 1024


def _read_bounded_json(path: Path, *, max_bytes: int = _MAX_PLAN_JSON_BYTES) -> dict[str, Any]:
    """Read and validate a regular, non-symlink JSON object with a strict byte ceiling."""
    if path.is_symlink() or not path.is_file():
        raise ValueError("Candidate metadata file is missing or linked.")
    with path.open("rb") as stream:
        raw = stream.read(max_bytes + 1)
    if len(raw) > max_bytes:
        raise ValueError("Candidate metadata file exceeds allowed size.")
    try:
        parsed = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("Candidate metadata file contains invalid JSON.") from exc
    if not isinstance(parsed, dict):
        raise ValueError("Candidate metadata file must contain a JSON object.")
    return parsed


def _child(
    source: Path,
    output: Path,
    plan_path: Path,
    route: str,
    gains_path: Path,
    *,
    preview: bool,
    preview_index: int = 0,
) -> None:
    started = time.monotonic()
    audio, sr = _read(source)
    plan = _read_bounded_json(plan_path)
    window = plan
    if preview and "comparison_windows" in plan:
        if not 0 <= preview_index < len(plan["comparison_windows"]):
            raise ValueError("Unknown immutable comparison window.")
        window = plan["comparison_windows"][preview_index]
    gains = np.load(gains_path, allow_pickle=False)
    if gains.shape != audio.shape:
        raise ValueError("Fixed gain plan does not match source timeline.")
    source_digest = hash_bytes(audio.tobytes())
    rider_digest = hash_bytes(gains.tobytes())
    for key, actual in (
        ("preview_pcm_sha256" if preview else "source_pcm_sha256", source_digest),
        ("preview_rider_sha256" if preview else "source_rider_sha256", rider_digest),
    ):
        expected = window.get(key) if preview else plan.get(key)
        if expected is not None and expected != actual:
            raise ValueError("Candidate input changed after its immutable plan was frozen.")
    if plan.get("sample_rate", sr) != sr or len(plan["channel_stages"]) != audio.shape[0]:
        raise ValueError("Candidate input changed the source sample rate or channel layout.")
    if not preview:
        _json(output.parent / "phase.json", {"phase": "processing"})
    rendered, provenance = _core(
        audio,
        sr,
        route,
        {**plan, "render_origin": window.get("preview_context_start", 0) if preview else 0},
    )
    core_finished = time.monotonic()
    if not preview:
        _json(output.parent / "phase.json", {"phase": "balancing"})
    analysis_gains = np.ones_like(audio)
    rendered, finishing = _finish(
        rendered,
        sr,
        {**plan, "preview_context_start": window.get("preview_context_start", 0)},
        gains,
        preview=preview,
        gain_output=analysis_gains,
    )
    finishing_finished = time.monotonic()
    _wav(output, rendered, sr, "FLOAT" if preview else "PCM_24")
    # Critically: read the final encoded samples, then verify against this source.
    final, final_sr = _read(output)
    if not preview:
        _json(output.parent / "phase.json", {"phase": "checking"})
    analysis_final = _analysis_copy(final, analysis_gains, audio.shape)
    guard_audio, guard_final = audio, analysis_final
    if preview:
        start = window.get("preview_score_start", 0)
        end = window.get("preview_score_end", audio.shape[-1])
        guard_audio, guard_final = audio[:, start:end], analysis_final[:, start:end]
    passed, reason = _guard(guard_audio, guard_final, final_sr, route, plan["cutoff_hz"])
    physical = _measure(final, final_sr)
    peak = physical["true_peak_dbtp"]
    if final_sr != sr:
        passed, reason = False, "Encoded result changed the source sample rate."
    elif peak is None or peak > -1.0 + 0.01:
        passed, reason = False, "Encoded result failed the physical true-peak ceiling."
    verification_finished = time.monotonic()
    # The model receives real neighbouring context; exclude warm-up/tail from
    # ranking rather than splice unrelated audio through the model state.
    scored_audio, scored_final = audio, final
    if preview:
        start = window.get("preview_score_start", 0)
        end = window.get("preview_score_end", audio.shape[-1])
        scored_audio, scored_final = audio[:, start:end], final[:, start:end]
    candidate_quality = (
        _quality(_matched(scored_final, scored_audio), sr) if preview and passed else None
    )
    baseline_quality = _quality(scored_audio, sr) if preview else None
    final_windows = []
    if not preview and passed:
        for bounds in plan.get("verification_windows", []):
            start, end = bounds["score_start"], bounds["score_end"]
            before, after = audio[:, start:end], final[:, start:end]
            local_pass, local_reason = _guard(
                before, analysis_final[:, start:end], sr, route, plan["cutoff_hz"]
            )
            final_windows.append(
                {
                    "score_start": start,
                    "score_end": end,
                    "passed": local_pass,
                    "reason": local_reason,
                    "quality": _quality(_matched(after, before), sr) if local_pass else None,
                    "baseline_quality": _quality(before, sr),
                }
            )
        if final_windows and not all(item["passed"] for item in final_windows):
            passed, reason = False, "A full-output comparison window failed technical checks."
    _json(
        output.with_suffix(".json"),
        {
            "passed": passed,
            "reason": reason,
            "provenance": provenance,
            "finishing": finishing,
            "measurements": physical,
            "quality": candidate_quality,
            "baseline_quality": baseline_quality,
            "final_windows": final_windows,
            "output_sha256": hash_file(output),
            "input_pcm_sha256": source_digest,
            "source_rider_sha256": rider_digest,
            "timings": {
                "load_and_core_seconds": core_finished - started,
                "finishing_seconds": finishing_finished - core_finished,
                "verification_seconds": verification_finished - finishing_finished,
                "quality_seconds": time.monotonic() - verification_finished,
            },
        },
    )


def _run_candidate(
    source: Path,
    output: Path,
    plan: Path,
    route: str,
    gains: Path,
    *,
    preview: bool,
    deadline: float,
    check_cancel: Callable[[], None],
    preview_index: int = 0,
) -> dict[str, Any]:
    command = [
        sys.executable,
        "-m",
        "hawavoclean.auto_clean",
        "--render-candidate",
        route,
        "--source",
        str(source),
        "--candidate-output",
        str(output),
        "--candidate-plan",
        str(plan),
        "--candidate-gains",
        str(gains),
    ]
    if preview:
        command.extend(["--preview", "--preview-index", str(preview_index)])
    process = subprocess.Popen(
        command,
        env=_offline(),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        shell=False,
    )
    try:
        while process.poll() is None:
            check_cancel()
            if time.monotonic() > deadline:
                raise TimeoutError("Automatic candidate exceeded the whole-job deadline.")
            time.sleep(0.1)
        if process.returncode != 0 or not output.is_file() or output.is_symlink():
            raise RuntimeError("Automatic candidate could not be rendered safely.")
        result = _read_bounded_json(output.with_suffix(".json"))
        if result.get("output_sha256") != hash_file(output):
            raise ValueError("Automatic candidate evidence does not match the encoded output.")
        return result
    finally:
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


def _eligible(
    reports: list[StreamingAcousticReport],
    audio: np.ndarray,
    voice_activity: dict[str, Any] | None = None,
) -> tuple[bool, str]:
    if not reports or not all(report.valid for report in reports):
        return False, "Not enough reliable speech evidence; original preserved."
    if float(np.max(np.abs(audio))) < 1e-5:
        return False, "Silent recording; original preserved."
    neural_support = (
        isinstance(voice_activity, dict)
        and voice_activity.get("available") is True
        and len(voice_activity.get("channels", [])) == len(reports)
        and all(c.get("supports_speech") is True for c in voice_activity["channels"])
    )
    if (
        any(report.speech_dominance.conservative < 0.60 for report in reports)
        and not neural_support
    ):
        return False, "Speech is uncertain; music and background were preserved."
    if any(
        report.music_risk.conservative > 0.30
        or report.crosstalk_risk.conservative > 0.55
        or report.uncertainty > 0.65
        for report in reports
    ):
        return False, "Music, overlapping sound or uncertain content was preserved."
    if audio.shape[0] == 2:
        a, b = audio
        denom = float(np.linalg.norm(a) * np.linalg.norm(b))
        coherence = float(np.dot(a, b) / denom) if denom > 1e-8 else 0
        if coherence < 0.3:
            return False, "Separate or uncertain stereo channels were preserved."
    return True, ""


def _finishing_needed(plan: dict[str, Any]) -> bool:
    """A fixed source-derived correction has a purpose independent of denoising."""
    return bool(
        plan.get("level_rider")
        or plan.get("static_gain_db", 0) != 0
        or any(
            stage.get("dc")
            or stage.get("hum")
            or stage.get("hum_lines")
            or stage.get("click_positions")
            for stage in plan.get("channel_stages", [])
        )
    )


def _finishing_safe(evidence: dict[str, Any]) -> bool:
    """Finishing need not increase MOS, but may not hide a local regression."""
    windows = evidence.get("windows", [evidence])
    return (
        bool(evidence.get("passed"))
        and bool(windows)
        and all(
            item.get("passed")
            and item.get("quality")
            and item.get("baseline_quality")
            and not quality_regression(item["quality"], item["baseline_quality"])
            for item in windows
        )
    )


def _shortlist(reports: list[StreamingAcousticReport], plan: dict[str, Any]) -> list[str]:
    """Two non-generative alternatives at most; never construct every model."""
    reverb = max(item.reverberation_risk.value for item in reports)
    noise = max(item.noise_risk.value for item in reports)
    lowband = all(item.bandwidth_shape == "steep_lowpass" for item in reports)
    if lowband:
        return ["lowband", "production"]
    if reverb > 0.50:
        # A slow energy decay is weak evidence, not a diagnosis. Compare
        # genuine speech denoising too; it must not be excluded by this proxy.
        return ["studio", "dereverb"]
    if noise > 0.45:
        return ["studio", "studio_pro"]
    if noise > 0.15 or any(
        any(item[key] for key in ("hum", "clicks", "dc")) for item in plan["channel_stages"]
    ):
        return ["production", "studio"]
    if plan["level_rider"] or plan["delivery"] == "podcast":
        return ["delivery"]
    return []


def _candidate_value(evidence: dict[str, Any]) -> float | None:
    if not evidence.get("passed") or not evidence.get("quality"):
        return None
    after, before = evidence["quality"], evidence["baseline_quality"]
    windows = evidence.get("windows", [evidence])
    if any(
        not item.get("passed")
        or not item.get("quality")
        or not item.get("baseline_quality")
        or quality_regression(item["quality"], item["baseline_quality"])
        for item in windows
    ):
        return None
    if after["backend"] not in ("nisqa_v2", "dnsmos") or before["backend"] != after["backend"]:
        return None
    if (
        after["discontinuity"] < before["discontinuity"] - 0.12
        or after["coloration"] < before["coloration"] - 0.12
    ):
        return None
    improvement = after["mos"] - before["mos"]
    noise_gain = after["noisiness"] - before["noisiness"]
    useful = max(noise_gain, improvement)
    window_deltas = [
        (
            float(item["quality"]["mos"]) - float(item["baseline_quality"]["mos"]),
            float(item["quality"]["noisiness"]) - float(item["baseline_quality"]["noisiness"]),
            float(item["baseline_quality"]["mos"]),
            float(item["baseline_quality"]["noisiness"]),
        )
        for item in windows
    ]
    strong_noisy_passage = any(
        (base_mos < 4.0 or base_noise < 3.8) and (d_mos >= 0.10 or d_noise >= 0.15)
        for d_mos, d_noise, base_mos, base_noise in window_deltas
    ) and all(d_mos >= -0.02 for d_mos, _, _, _ in window_deltas)
    whole_clip_clear = improvement >= 0.07 and useful >= 0.09
    ceiling_passage_clear = strong_noisy_passage and improvement >= 0.05 and useful >= 0.07
    if not (whole_clip_clear or ceiling_passage_clear):
        return None
    # Multiple dimensions and hard checks precede this conservative preference.
    return float(improvement + 0.15 * noise_gain)


def _preflight_click_repairs(channel: np.ndarray, sr: int, cutoff_hz: float) -> dict[str, Any]:
    """Freeze only source-derived repairs that pass the unchanged artifact limits.

    A large slope is also a normal speech transient. The interpolator's trial
    is tested around every affected position before any model is selected;
    rejection skips this optional stage rather than changing a final guard.
    """
    from hawavoclean.finishing.repair import repair_transient_clicks
    from hawavoclean.restoration.highband_events import HighBandEventDetector

    repaired, _ = repair_transient_clicks(channel)
    positions = np.flatnonzero(repaired != channel).tolist()
    if not positions:
        return {"positions": [], "detected": 0, "reason": "No isolated click required repair."}
    if len(positions) > 16:
        return {
            "positions": [],
            "detected": len(positions),
            "reason": "Click repair skipped: too many uncertain transient candidates.",
        }
    context = round(sr * 0.25)
    margin = round(sr * 0.025)
    detector = HighBandEventDetector(sample_rate=48000)
    for position in positions:
        if position < margin or position >= len(channel) - margin:
            return {
                "positions": [],
                "detected": len(positions),
                "reason": "Click repair skipped: a boundary transient lacks verification context.",
            }
        start, end = max(0, position - context), min(len(channel), position + context)
        original48 = resample_audio(channel[start:end], sr, 48000)
        repaired48 = resample_audio(repaired[start:end], sr, 48000, len(original48))
        evidence = detector.evaluate(
            original48, _matched(repaired48, original48), cutoff_hz=cutoff_hz
        )
        if not evidence.passes_event_check:
            return {
                "positions": [],
                "detected": len(positions),
                "reason": "Click repair skipped: its source-derived trial failed the unchanged transient/artifact checks.",
            }
    return {
        "positions": positions,
        "detected": len(positions),
        "reason": "Source-derived click repairs passed bounded neighbourhood artifact checks.",
    }


def _validated_time_range(
    value: dict[str, Any] | None, *, max_seconds: float = MAX_SECONDS
) -> dict[str, float] | None:
    """Validate an explicit bounded regional cleanup span in seconds."""
    if value is None:
        return None
    if not isinstance(value, dict) or set(value) != {"start_s", "end_s"}:
        raise ValueError("Invalid cleanup time range.")
    start_s, end_s = value.get("start_s"), value.get("end_s")
    if (
        isinstance(start_s, bool)
        or isinstance(end_s, bool)
        or not isinstance(start_s, (int, float))
        or not isinstance(end_s, (int, float))
        or not math.isfinite(start_s)
        or not math.isfinite(end_s)
    ):
        raise ValueError("Invalid cleanup time range.")
    start_f, end_f = float(start_s), float(end_s)
    if not (0.0 <= start_f < end_f <= max_seconds) or (end_f - start_f) < 0.05:
        raise ValueError("Invalid cleanup time range.")
    return {"start_s": start_f, "end_s": end_f}


def _splice_region(
    original: np.ndarray,
    processed_region: np.ndarray,
    *,
    start_sample: int,
    end_sample: int,
    sr: int,
    fade_ms: float = 20.0,
) -> np.ndarray:
    """Splice a processed region back into the native original with smooth cosine crossfades."""
    if (
        original.ndim != 2
        or processed_region.ndim != 2
        or original.shape[0] != processed_region.shape[0]
        or not (0 <= start_sample < end_sample <= original.shape[-1])
        or processed_region.shape[-1] != end_sample - start_sample
        or sr <= 0
        or isinstance(fade_ms, bool)
        or not math.isfinite(fade_ms)
        or fade_ms < 0
    ):
        raise ValueError("Regional splice parameters do not match the native timeline.")
    if not (np.isfinite(original).all() and np.isfinite(processed_region).all()):
        raise ValueError("Regional splice inputs contain invalid samples.")
    region_len = end_sample - start_sample
    fade_samples = min(round(sr * fade_ms / 1000.0), region_len // 4) if fade_ms > 0 else 0
    alpha = np.ones(region_len, dtype=np.float64)
    if fade_samples > 0 and start_sample > 0:
        t_in = np.arange(1, fade_samples + 1, dtype=np.float64) / (fade_samples + 1)
        alpha[:fade_samples] = 0.5 * (1.0 - np.cos(np.pi * t_in))
    if fade_samples > 0 and end_sample < original.shape[-1]:
        t_out = np.arange(1, fade_samples + 1, dtype=np.float64) / (fade_samples + 1)
        alpha[-fade_samples:] = 0.5 * (1.0 + np.cos(np.pi * t_out))
    result = original.astype(np.float32, copy=True)
    orig_slice = original[:, start_sample:end_sample].astype(np.float64)
    proc_slice = processed_region.astype(np.float64)
    blended = (1.0 - alpha[np.newaxis, :]) * orig_slice + alpha[np.newaxis, :] * proc_slice
    result[:, start_sample:end_sample] = blended.astype(np.float32)
    return np.ascontiguousarray(result, dtype=np.float32)


def _run_long_form_auto_clean(
    *,
    source: Path,
    probe: Any,
    output_directory: Path,
    delivery: str,
    allow_reconstruction: bool,
    manual: dict[str, Any] | None,
    region: dict[str, float] | None,
    dialogue: str | None = None,
    solo_repair: bool = False,
    selective_repair: bool = False,
    deadline: float,
    check: Callable[[], None],
    phase: Callable[[str], None],
) -> dict[str, Any]:
    """O(1)-RAM streaming cleanup path for recordings > 120s (up to 2 hours) or > 48 kHz."""
    import shutil
    import tempfile

    from hawavoclean.audio.delivery import DeliveryPreset
    from hawavoclean.config import load_config
    from hawavoclean.errors import AmbiguousStereoError
    from hawavoclean.paths import profile_config_path
    from hawavoclean.pipeline import run_pipeline

    out_sr = 48000 if probe.sample_rate > 48000 else int(probe.sample_rate)
    channels = int(probe.channels)
    source_digest = str(probe.sha256)
    estimated_frames = max(1, int(math.ceil(max(0.0, float(probe.duration_s)) * out_sr)))
    artifact_budget = _long_form_artifact_budget(source.stat().st_size)
    wav_subtype = _choose_long_form_wav_subtype(estimated_frames, channels, artifact_budget)

    reference_path = output_directory / "reference.wav"
    total_frames = 0
    decode_timeout = min(600.0, max(30.0, deadline - time.monotonic()))
    decode_kwargs: dict[str, Any] = {
        "timeout_s": decode_timeout,
        "no_progress_timeout_s": 30.0,
        "max_decoded_samples": out_sr * MAX_SECONDS,
    }
    if out_sr != probe.sample_rate:
        decode_kwargs["target_sample_rate"] = out_sr

    with sf.SoundFile(
        reference_path,
        mode="w",
        samplerate=out_sr,
        channels=channels,
        format="WAV",
        subtype=wav_subtype,
    ) as writer:
        for chunk in iter_decode_audio(probe, **decode_kwargs):
            check()
            data = chunk.data
            if (
                data.ndim != 2
                or data.shape[0] != channels
                or not np.isfinite(data).all()
                or (data.size and float(np.max(np.abs(data))) > 10.0)
            ):
                raise ValueError("Recording contains invalid decoded audio samples.")
            total_frames += int(data.shape[1])
            if total_frames > out_sr * MAX_SECONDS:
                raise ValueError("Choose valid mono/stereo audio up to two hours.")
            writer.write(data.T)

    if total_frames <= 0:
        raise ValueError("Recording contains no decoded audio.")
    if reference_path.stat().st_size > artifact_budget:
        # Correct an underreported duration using the actual decoded data.
        if wav_subtype != "PCM_16":
            wav_subtype = "PCM_16"
            compact_ref = output_directory / "reference-compact.wav"
            _stream_copy_or_resample_wav(
                reference_path,
                compact_ref,
                target_sr=out_sr,
                target_frames=total_frames,
                channels=channels,
                subtype="PCM_16",
                check=check,
            )
            os.replace(compact_ref, reference_path)
        if reference_path.stat().st_size > artifact_budget:
            raise ValueError("Automatic artifacts exceed the recording’s delivery budget.")

    region_samples: tuple[int, int] | None = None
    if region is not None:
        duration_s = total_frames / float(out_sr)
        if region["start_s"] >= duration_s or region["end_s"] > duration_s + 0.05:
            raise ValueError("Requested cleanup time range exceeds recording duration.")
        r_start = max(0, min(total_frames, round(region["start_s"] * out_sr)))
        r_end = max(0, min(total_frames, round(region["end_s"] * out_sr)))
        if r_end - r_start < max(1, round(out_sr * 0.05)):
            raise ValueError("Requested cleanup time range is too short for this recording.")
        region_samples = (r_start, r_end)

    source_measure = _measure_file_streaming(reference_path, check=check)
    check()

    if selective_repair:
        from hawavoclean.finishing.selective_repair import finish_selective

        phase("processing")
        return finish_selective(reference_path, source_digest, check, source_measure)

    if solo_repair:
        from hawavoclean.finishing.solo_repair import finish_solo_repair

        phase("processing")
        return finish_solo_repair(
            reference_path, region_samples, source_digest, check, source_measure
        )

    if dialogue is not None:
        from hawavoclean.finishing.web_dialogue import finish_dialogue

        return finish_dialogue(
            reference_path, dialogue, source_digest, check, phase, source_measure
        )

    delivery_preset: DeliveryPreset | None = "podcast" if delivery == "podcast" else None
    selected = "preserve"
    preserve_reason = ""
    provenance: dict[str, Any] = {
        "core_id": None,
        "provider": "none",
        "algorithm": "unchanged_source",
    }
    finishing: dict[str, Any] = {}
    final_measure = source_measure
    result_path = reference_path
    declined: list[dict[str, Any]] = []
    decision_sha = hash_file(reference_path)

    def _on_progress(event: Any) -> None:
        check()
        stage = str(getattr(event, "stage", "")).lower()
        if stage in ("probe", "decode", "analyze", "smart_safe"):
            phase("analyzing")
        elif stage in ("enhance", "render", "process"):
            phase("processing")
        elif stage in ("finish", "master", "loudness"):
            phase("balancing")
        elif stage in ("guard", "verify", "publish"):
            phase("checking")

    phase("processing")
    with tempfile.TemporaryDirectory(prefix=".longform-", dir=output_directory) as work_tmp:
        work_dir = Path(work_tmp)
        pipeline_input = reference_path
        pad_left = 0
        if region_samples is not None:
            r_start, r_end = region_samples
            pad = min(out_sr, max(1024, out_sr // 2))
            slice_lo = max(0, r_start - pad)
            slice_hi = min(total_frames, r_end + pad)
            pad_left = r_start - slice_lo
            slice_path = work_dir / "region-in.wav"
            with (
                sf.SoundFile(reference_path) as ref_f,
                sf.SoundFile(
                    slice_path,
                    mode="w",
                    samplerate=out_sr,
                    channels=channels,
                    format="WAV",
                    subtype="FLOAT",
                ) as slice_f,
            ):
                ref_f.seek(slice_lo)
                rem = slice_hi - slice_lo
                while rem > 0:
                    check()
                    blk = ref_f.read(min(65536, rem), dtype="float32", always_2d=True)
                    if len(blk) == 0:
                        break
                    slice_f.write(blk)
                    rem -= len(blk)
            pipeline_input = slice_path

        candidate_out = work_dir / "candidate.wav"
        pipeline_mode = "natural" if manual is not None else "smart_safe"
        profile_name = str(manual["profile"]) if manual is not None else "production"
        cfg = None
        if manual is not None:
            cfg = load_config(
                profile_config_path(profile_name), is_production=False, activate=False
            )
            if profile_name == "production":
                cfg = cfg.model_copy(
                    update={
                        "enhancement": cfg.enhancement.model_copy(
                            update={"strength": float(manual["strength"])}
                        )
                    }
                )

        report = None
        try:
            # Leave part of the job budget for full-file guards, WAV encoding and delivery.
            now = time.monotonic()
            report = run_pipeline(
                pipeline_input,
                candidate_out,
                config=cfg,
                profile=profile_name,
                overwrite=True,
                on_progress=_on_progress,
                mode=pipeline_mode,
                clean_only=True,
                allow_research_restore=False,
                delivery_preset=delivery_preset,
                stereo_mode="auto",
                smart_safe_render_deadline=now + 0.85 * (deadline - now),
            )
        except AmbiguousStereoError:
            if manual is None:
                preserve_reason = "Separate or uncertain stereo channels were preserved."
            else:
                report = run_pipeline(
                    pipeline_input,
                    candidate_out,
                    config=cfg,
                    profile=profile_name,
                    overwrite=True,
                    on_progress=_on_progress,
                    mode=pipeline_mode,
                    clean_only=True,
                    allow_research_restore=False,
                    delivery_preset=delivery_preset,
                    stereo_mode="split_speakers",
                )

        if report is not None and candidate_out.is_file():
            restoration = report.restoration if isinstance(report.restoration, dict) else {}
            if manual is None:
                chosen_route = str(restoration.get("selected_route", "preserve"))
                abstained = bool(restoration.get("abstained", chosen_route == "preserve"))
                slower_route = restoration.get("render_budget_fallback_from")
                if isinstance(slower_route, str):
                    declined.append(
                        {
                            "candidate": slower_route,
                            "name": TREATMENT_NAMES.get(slower_route, slower_route),
                            "reason": "The processor measured that this treatment would take too long.",
                        }
                    )
                if isinstance(restoration.get("decision_sha256"), str):
                    decision_sha = str(restoration["decision_sha256"])
                raw_cands = restoration.get("candidates", [])
                if isinstance(raw_cands, list):
                    for item in raw_cands:
                        if len(declined) >= 6:
                            break
                        if isinstance(item, dict) and item.get("route") not in (
                            chosen_route,
                            slower_route,
                        ):
                            reasons = item.get("reasons") or []
                            declined.append(
                                {
                                    "candidate": str(item.get("route", "")),
                                    "name": TREATMENT_NAMES.get(
                                        str(item.get("route", "")), str(item.get("route", ""))
                                    ),
                                    "reason": "; ".join(str(r) for r in reasons[:2])
                                    or "Not selected by streaming long-form safety checks.",
                                }
                            )
                if abstained or chosen_route == "preserve":
                    preserve_reason = str(
                        restoration.get("post_master_failure_reason")
                        or "No sufficiently clear, guarded automatic improvement was established; original preserved."
                    )
                    selected = "preserve"
                else:
                    selected = chosen_route if chosen_route in TREATMENT_NAMES else "studio"
            else:
                selected = profile_name

            if selected != "preserve":
                phase("checking")
                cand_measure = _measure_file_streaming(
                    candidate_out, check=check, measure_loudness=False
                )
                cand_peak = cand_measure["true_peak_dbtp"]
                gain_linear = 1.0
                if cand_peak is not None and cand_peak > -1.05:
                    gain_linear = float(10.0 ** ((-1.10 - cand_peak) / 20.0))
                target_out = output_directory / "result.wav"
                if region_samples is not None:
                    r_start, r_end = region_samples
                    expected_slice_frames = int(sf.info(pipeline_input).frames)
                    aligned_slice = work_dir / "region-aligned.wav"
                    _stream_copy_or_resample_wav(
                        candidate_out,
                        aligned_slice,
                        target_sr=out_sr,
                        target_frames=expected_slice_frames,
                        channels=channels,
                        subtype="FLOAT",
                        gain_linear=gain_linear,
                        check=check,
                    )
                    _stream_splice_region_wav(
                        reference_path,
                        aligned_slice,
                        target_out,
                        start_sample=r_start,
                        end_sample=r_end,
                        pad_left=pad_left,
                        sr=out_sr,
                        channels=channels,
                        subtype=wav_subtype,
                        check=check,
                    )
                else:
                    _stream_copy_or_resample_wav(
                        candidate_out,
                        target_out,
                        target_sr=out_sr,
                        target_frames=total_frames,
                        channels=channels,
                        subtype=wav_subtype,
                        gain_linear=gain_linear,
                        check=check,
                    )
                candidate_out.unlink()
                final_measure = _measure_file_streaming(target_out, check=check)
                final_peak = final_measure["true_peak_dbtp"]
                if final_peak is not None and final_peak > -1.0 + 1e-6:
                    # One conservative attenuation pass if quantization/resampling nudged peak.
                    attenuated = output_directory / "result-safe.wav"
                    extra_gain = float(10.0 ** ((-1.15 - final_peak) / 20.0))
                    _stream_copy_or_resample_wav(
                        target_out,
                        attenuated,
                        target_sr=out_sr,
                        target_frames=total_frames,
                        channels=channels,
                        subtype=wav_subtype,
                        gain_linear=extra_gain,
                        check=check,
                    )
                    os.replace(attenuated, target_out)
                    final_measure = _measure_file_streaming(target_out, check=check)
                    final_peak = final_measure["true_peak_dbtp"]
                if final_peak is None or final_peak > -1.0 + 1e-6:
                    target_out.unlink(missing_ok=True)
                    selected = "preserve"
                    final_measure = source_measure
                    preserve_reason = (
                        "Final long-form output exceeded peak bounds; original preserved."
                    )
                else:
                    result_path = target_out
                    provenance = {
                        "core_id": report.core.id,
                        "provider": "cpu",
                        "algorithm": report.core.algorithm,
                        "lock_sha256": report.core.lock_sha256,
                        "rendering": {"method": "streaming_long_form"},
                    }
                    finishing = {
                        "changed": True,
                        "delivery_preset": delivery_preset or "match_input",
                        "streaming_long_form": True,
                    }
        shutil.rmtree(work_dir, ignore_errors=True)

    phase("checking")
    outcome = "preserved_original" if selected == "preserve" else "processed"
    if selected == "preserve" and not preserve_reason:
        preserve_reason = (
            "The requested cleanup or delivery did not pass final checks; original preserved."
            if manual
            else "No sufficiently clear, guarded automatic improvement was established; original preserved."
        )
    treatments: list[dict[str, Any]] = (
        [
            {
                "kind": selected,
                "name": TREATMENT_NAMES.get(selected, selected),
                "status": "applied",
                "reason": (
                    "Applied across the full recording using streaming long-form processing."
                    if manual
                    else "Chosen from measured acoustic evidence and verified across the full recording."
                ),
            }
        ]
        if selected != "preserve"
        else [
            {
                "kind": "preserve",
                "name": TREATMENT_NAMES["preserve"],
                "status": "applied",
                "reason": preserve_reason,
            }
        ]
    )
    for item in declined:
        treatments.append(
            {
                "kind": item["candidate"],
                "name": item["name"],
                "status": "skipped",
                "reason": item["reason"],
            }
        )
    limitations = [
        CHECK_LIMITATION,
        "Long recordings use O(1)-memory streaming verification across the full timeline.",
    ]
    reconstruction_reason = (
        "Optional source reconstruction is unavailable for long-form streaming recordings."
        if allow_reconstruction
        else "Reconstruction is off."
    )
    summary: dict[str, Any] = {
        "version": 1,
        "policyRevision": "manual-clean-v1" if manual else POLICY,
        "policy_revision": "manual-clean-v1" if manual else POLICY,
        "qualification": "experimental",
        "sourceDigest": source_digest,
        "selector_maturity": "experimental",
        "analysis": {
            "strategy_revision": STRATEGY_REVISION,
            "streaming_long_form": True,
            "full_recording_checked": selected != "preserve",
            "selection_basis": "O(1)-memory streaming acoustic analysis and safety checks.",
        },
        "canonicalDigest": hash_file(reference_path),
        "mode": "manual" if manual else "auto",
        "outcome": outcome,
        "selectedOutcome": outcome,
        "selectedCandidate": selected,
        "message": (
            preserve_reason
            if selected == "preserve"
            else "Cleaned and checked your recording with streaming long-form processing. Listen before exporting."
        ),
        "declinedCandidates": declined,
        "findings": [
            {
                "kind": "streaming",
                "evidence": "measured",
                "summary": f"Processed {round(total_frames / float(out_sr), 1)}s recording at {out_sr} Hz using streaming O(1)-memory mode.",
            }
        ],
        "treatments": treatments,
        "provenance": provenance,
        "finishing": finishing,
        "reconstruction": {
            "allowed": allow_reconstruction,
            "applied": False,
            "reason": reconstruction_reason,
        },
        "checks": {
            "validAudio": True,
            "timelineMatch": True,
            "withinOutputBounds": True,
            "finalEncodedOutputVerified": True,
            "originalIdentityVerified": selected == "preserve",
        },
        "measurements": {"original": source_measure, "result": final_measure},
        "listen_match": _listening_match(source_measure, final_measure),
        "limitations": limitations,
        "planDigest": decision_sha,
    }
    summary["metrics"] = summary["measurements"]
    if region_samples is not None:
        r_start, r_end = region_samples
        region_meta = {
            "start_s": round(r_start / out_sr, 4),
            "end_s": round(r_end / out_sr, 4),
        }
        summary["time_range"] = region_meta
        summary["analysis"]["edit_region"] = {
            **region_meta,
            "start_sample": r_start,
            "end_sample": r_end,
            "crossfade_ms": 20.0,
        }
    if hash_file(source) != source_digest:
        raise ValueError("The original recording changed during processing.")
    _json(output_directory / "summary.json", summary)
    manifest = {
        "version": 1,
        "outcome": outcome,
        "reference": "reference.wav",
        "result": result_path.name,
        "summary": "summary.json",
        "sample_rate": out_sr,
        "frames": total_frames,
        "channels": channels,
        "reconstruction_applied": False,
    }
    _json(output_directory / "manifest.json", manifest)
    for path in output_directory.iterdir():
        if (
            path.name
            not in {
                "reference.wav",
                result_path.name,
                "summary.json",
                "manifest.json",
                "phase.json",
            }
            and path.is_file()
        ):
            path.unlink()
    check()
    return manifest


def run_auto_clean(
    source: Path,
    output_directory: Path,
    *,
    delivery: str = "natural",
    dialogue: str | None = None,
    solo_repair: bool = False,
    selective_repair: bool = False,
    allow_reconstruction: bool = False,
    timeout_s: float = 300,
    check_cancel: Callable[[], None] | None = None,
    manual_instruction: str | None = None,
    manual_plan: dict[str, Any] | None = None,
    time_range: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if (
        delivery not in ("natural", "podcast")
        or type(allow_reconstruction) is not bool
        or not 0 < timeout_s <= MAX_TIMEOUT_SECONDS
    ):
        raise ValueError("Invalid automatic cleanup options.")
    if manual_instruction is not None and manual_plan is not None:
        raise ValueError("Choose one manual cleanup plan source.")
    if dialogue is not None and (
        dialogue not in {"level", "compress", "both"}
        or time_range
        or manual_instruction
        or manual_plan
        or allow_reconstruction
    ):
        raise ValueError("Invalid dialogue dynamics request.")
    region = _validated_time_range(time_range)
    manual = (
        _validated_manual_plan(manual_plan)
        if manual_plan is not None
        else _manual_plan(manual_instruction)
        if manual_instruction is not None
        else None
    )
    if manual is not None and allow_reconstruction:
        raise ValueError("Manual cleanup does not enable reconstruction.")
    if source.is_symlink() or not source.is_file():
        raise ValueError("Recording must be a regular owned file.")
    if source.stat().st_size > MAX_INPUT_BYTES:
        raise ValueError("Choose a recording up to 2 GB.")
    if output_directory.is_symlink():
        raise ValueError("Output directory must not be a link.")
    output_directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    if any(output_directory.iterdir()):
        raise ValueError("Automatic output directory must be new and empty.")
    deadline = time.monotonic() + timeout_s

    def check() -> None:
        if check_cancel:
            check_cancel()
        if time.monotonic() > deadline:
            raise TimeoutError("Automatic cleanup exceeded its whole-job budget.")
        if (
            sum(p.stat().st_size for p in output_directory.rglob("*") if p.is_file())
            > MAX_SCRATCH_BYTES
        ):
            raise ValueError("Automatic cleanup exceeded its scratch budget.")

    def phase(name: str) -> None:
        check()
        _json(output_directory / "phase.json", {"phase": name})

    phase("analyzing")
    probe = probe_audio(
        source,
        max_sample_rate=MAX_INGEST_SAMPLE_RATE,
        supported_sample_rates=[8000, MAX_INGEST_SAMPLE_RATE],
        max_file_size_bytes=MAX_INPUT_BYTES,
        max_channels=2,
    )
    _single_audio_stream(source)
    source_digest = probe.sha256
    use_long_form = (
        probe.duration_s > SHORT_FORM_MAX_SECONDS
        or probe.sample_rate > 48000
        or source.stat().st_size > 48 * 1024 * 1024
    )
    if solo_repair:
        from hawavoclean.finishing.solo_repair import SELECT_PHRASE, SoloRepairUnavailable

        if manual is not None or dialogue is not None or allow_reconstruction:
            raise ValueError("Local solo repair must be requested as a separate edit.")
        length = region["end_s"] - region["start_s"] if region else probe.duration_s
        if length < 0.99 or length > 10.05:
            raise SoloRepairUnavailable(SELECT_PHRASE)
    if selective_repair and (region or manual or dialogue or solo_repair or allow_reconstruction):
        raise ValueError("Selective RE-USE requires a separate full-recording request.")
    if use_long_form or dialogue is not None or solo_repair or selective_repair:
        return _run_long_form_auto_clean(
            source=source,
            probe=probe,
            dialogue=dialogue,
            solo_repair=solo_repair,
            selective_repair=selective_repair,
            output_directory=output_directory,
            delivery=delivery,
            allow_reconstruction=allow_reconstruction,
            manual=manual,
            region=region,
            deadline=deadline,
            check=check,
            phase=phase,
        )
    chunks = []
    decoded_frames = 0
    overflowed_short = False
    for chunk in iter_decode_audio(
        probe,
        timeout_s=min(60, timeout_s),
        no_progress_timeout_s=15,
        max_decoded_samples=probe.sample_rate * MAX_SECONDS,
    ):
        check()
        decoded_frames += int(chunk.data.shape[-1])
        if decoded_frames > probe.sample_rate * SHORT_FORM_MAX_SECONDS:
            overflowed_short = True
            break
        chunks.append(chunk.data)
    if overflowed_short:
        del chunks
        return _run_long_form_auto_clean(
            source=source,
            probe=probe,
            output_directory=output_directory,
            delivery=delivery,
            allow_reconstruction=allow_reconstruction,
            manual=manual,
            region=region,
            deadline=deadline,
            check=check,
            phase=phase,
        )
    if not chunks:
        raise ValueError("Recording contains no decoded audio.")
    audio = np.ascontiguousarray(np.concatenate(chunks, axis=-1), dtype=np.float32)
    del chunks
    sr = probe.sample_rate
    if not _valid(audio, audio.shape) or not 0 < audio.shape[-1] <= sr * MAX_SECONDS:
        raise ValueError("Choose valid mono/stereo audio up to two hours.")
    region_samples: tuple[int, int] | None = None
    if region is not None:
        duration_s = audio.shape[-1] / sr
        if region["start_s"] >= duration_s or region["end_s"] > duration_s + 0.05:
            raise ValueError("Requested cleanup time range exceeds recording duration.")
        r_start = max(0, min(audio.shape[-1], round(region["start_s"] * sr)))
        r_end = max(0, min(audio.shape[-1], round(region["end_s"] * sr)))
        if r_end - r_start < max(1, round(sr * 0.05)):
            raise ValueError("Requested cleanup time range is too short for this recording.")
        region_samples = (r_start, r_end)
    reference_path = output_directory / "reference.wav"
    _wav(reference_path, audio, sr)
    reference, actual_sr = _read(reference_path)
    if actual_sr != sr or not np.array_equal(reference, audio):
        raise ValueError("Canonical reference does not match decoded source.")
    reports = [analyze_audio_stream([AudioBuffer(channel, sr)]) for channel in audio]
    from hawavoclean.auto_voice import analyze_speech_activity

    voice_activity = analyze_speech_activity(audio, sr) if all(r.valid for r in reports) else None
    check()
    source_measure = _measure(audio, sr)
    from hawavoclean.auto_defects import analyze_mains_lines
    from hawavoclean.finishing.detect import detect_defects

    stages = []
    gains, level_decisions = plan_linked_speech_leveling(audio, sr, voice_activity)
    for i, channel in enumerate(audio):
        defects = detect_defects(channel, sr)
        hum_evidence = analyze_mains_lines(channel, sr)
        click_plan = _preflight_click_repairs(channel, sr, reports[i].estimated_cutoff_hz or 8000)
        stages.append(
            {
                "level_evidence": level_decisions[i],
                "dc": defects.dc_level if defects.has_dc_offset else 0,
                "hum": 0,
                "hum_lines": hum_evidence["lines"],
                "hum_evidence": hum_evidence,
                "clicks": bool(click_plan["positions"]),
                "click_positions": click_plan["positions"],
                "click_candidates": click_plan["detected"],
                "click_reason": click_plan["reason"],
                "deess": defects.has_harsh_sibilance,
            }
        )
    # Freeze delivery gain from whole-source evidence, allowing no more than
    # 6 dB static adjustment and retaining room for at most 2.5 dB limiting.
    static_gain_db = 0.0
    if delivery == "podcast" and source_measure["lufs"] is not None:
        source_lufs = source_measure["lufs"]
        source_peak = source_measure["true_peak_dbtp"]
        if source_lufs > -69 and source_peak is not None:
            target = -19.0 if audio.shape[0] == 1 else -16.0
            static_gain_db = float(
                np.clip(min(target - source_lufs, -1.05 - source_peak + 2.5), -6, 6)
            )
    plan: dict[str, Any] = {
        "version": 1,
        "policy": POLICY,
        "delivery": delivery,
        "channel_stages": stages,
        "source_lufs": source_measure["lufs"],
        "sample_rate": sr,
        "source_pcm_sha256": hash_bytes(audio.tobytes()),
        "source_rider_sha256": hash_bytes(gains.tobytes()),
        "static_gain_db": static_gain_db,
        "level_rider": bool(np.any(gains != 1)),
        "allow_reconstruction": allow_reconstruction,
        "cutoff_hz": min((r.estimated_cutoff_hz or 8000) for r in reports),
    }
    if manual:
        plan["strength"] = manual["strength"]
    from hawavoclean.config import load_config
    from hawavoclean.paths import profile_config_path
    from hawavoclean.segmentation.utterances import build_speech_units

    segmentation = load_config(
        profile_config_path("studio"), is_production=False, activate=False
    ).segmentation
    studio_units = [
        [
            {
                key: getattr(unit, key)
                for key in (
                    "start_sample",
                    "end_sample",
                    "context_start_sample",
                    "context_end_sample",
                    "is_speech",
                )
            }
            for unit in build_speech_units(
                channel, sr, index, segmentation, retain_speech_mask=False
            )
        ]
        for index, channel in enumerate(audio)
    ]
    plan.update(
        studio_units=studio_units,
        segmentation_sha256=hash_json_canonical(segmentation.model_dump()),
    )
    comparison_windows = []
    for score_start, score_end in select_comparison_windows(audio, sr):
        context_start = max(0, score_start - sr // 2)
        context_end = min(audio.shape[-1], score_end + sr // 2)
        for units in studio_units:
            for unit in units:
                if (
                    unit["is_speech"]
                    and unit["start_sample"] < score_end
                    and unit["end_sample"] > score_start
                ):
                    context_start = min(context_start, unit["context_start_sample"])
                    context_end = max(context_end, unit["context_end_sample"])
        comparison_windows.append(
            {
                "score_start": score_start,
                "score_end": score_end,
                "preview_context_start": context_start,
                "preview_context_end": context_end,
                "preview_score_start": score_start - context_start,
                "preview_score_end": score_end - context_start,
                "preview_pcm_sha256": hash_bytes(audio[:, context_start:context_end].tobytes()),
                "preview_rider_sha256": hash_bytes(gains[:, context_start:context_end].tobytes()),
            }
        )
    plan.update(
        strategy_revision=STRATEGY_REVISION,
        comparison_windows=comparison_windows,
        verification_windows=[
            {"score_start": start, "score_end": end}
            for start, end in verification_windows(audio.shape[-1], sr)
        ],
    )
    plan["plan_sha256"] = hash_json_canonical(plan)
    plan_path, gains_path = output_directory / "plan.json", output_directory / "gains.npy"
    _json(plan_path, plan)
    np.save(gains_path, gains, allow_pickle=False)
    eligible, preserve_reason = _eligible(reports, audio, voice_activity)
    routes = ([manual["profile"]] if manual else _shortlist(reports, plan)) if eligible else []
    reconstruction_reason = "Reconstruction is off."
    if allow_reconstruction:
        if (
            eligible
            and sr >= 32000
            and all(
                r.bandwidth_shape == "steep_lowpass"
                and r.band_limited_confidence.conservative > 0.65
                for r in reports
            )
        ):
            from hawavoclean.restoration.neural_bwe import probe_neural_bwe_runtime

            ready, _ = probe_neural_bwe_runtime()
            if ready:
                routes = routes[:1] + ["restore_source"]
                reconstruction_reason = "Optional source reconstruction was compared separately."
            else:
                reconstruction_reason = "Optional source reconstruction is unavailable."
        else:
            reconstruction_reason = (
                "Reconstruction was not needed or safe for this recording and source rate."
            )
    # Finishing is a bounded DSP alternative, not a third neural model.
    # Do not make useful measured leveling depend on a denoiser winning.
    if eligible and not manual and _finishing_needed(plan) and "delivery" not in routes:
        routes.append("delivery")
    candidates: list[dict[str, Any]] = []
    selected = "preserve"
    provenance: dict[str, Any] = {
        "core_id": None,
        "provider": "none",
        "algorithm": "unchanged_source",
    }
    finishing: dict[str, Any] = {}
    final_measure = source_measure
    result_path = reference_path
    if routes:
        phase("comparing")
        preview_sources = []
        for index, window in enumerate(comparison_windows):
            start, end = window["preview_context_start"], window["preview_context_end"]
            preview_source = output_directory / f"preview-{index}.wav"
            preview_gain_path = output_directory / f"preview-gains-{index}.npy"
            _wav(preview_source, audio[:, start:end], sr)
            np.save(preview_gain_path, gains[:, start:end], allow_pickle=False)
            preview_sources.append((preview_source, preview_gain_path))
        ranked = []
        for route in routes:
            check()
            selection_reason = "Shortlisted from the source acoustic evidence."
            if (
                route == "dereverb"
                and candidates
                and prefer_denoiser_comparison(candidates[0].get("evidence", {}))
                and (
                    candidates[0].get("accepted")
                    or denoiser_showed_noise_benefit(candidates[0].get("evidence", {}))
                )
            ):
                route = "studio_pro"
                selection_reason = (
                    "Source noise predictions and initial denoising gain justified comparing "
                    "two speech denoisers; the low-confidence echo proxy did not exclude that comparison."
                )
            try:
                route_deadline = min(
                    deadline - 25,
                    time.monotonic() + max(5, (deadline - time.monotonic() - 40) / len(routes)),
                )
                window_evidence = []
                for index, (preview_source, preview_gain_path) in enumerate(preview_sources):
                    check()
                    item = _run_candidate(
                        preview_source,
                        output_directory / f"preview-{route}-{index}.wav",
                        plan_path,
                        route,
                        preview_gain_path,
                        preview=True,
                        preview_index=index,
                        deadline=route_deadline,
                        check_cancel=check,
                    )
                    item.update(
                        score_start=comparison_windows[index]["score_start"],
                        score_end=comparison_windows[index]["score_end"],
                    )
                    window_evidence.append(item)
                    if not item["passed"]:
                        break
                evidence = aggregate_window_evidence(window_evidence)
                value = _candidate_value(evidence)
                if manual and evidence["passed"]:
                    value = 0.02
                if route == "delivery":
                    # Source-derived corrections have their own purpose, while
                    # preserving every per-passage quality regression limit.
                    value = 0.01 if _finishing_needed(plan) and _finishing_safe(evidence) else None
                candidates.append(
                    {
                        "candidate": route,
                        "reason": evidence["reason"]
                        if not evidence["passed"]
                        else (
                            "Preview met the experimental preference and technical checks."
                            if value is not None
                            else "No clear multi-axis quality improvement was measured."
                        ),
                        "accepted": value is not None,
                        "evidence": evidence,
                        "selection_reason": selection_reason,
                    }
                )
                if value is not None:
                    ranked.append((value, route))
            except (RuntimeError, ValueError, TimeoutError) as exc:
                candidates.append(
                    {"candidate": route, "reason": type(exc).__name__, "accepted": False}
                )
        for _, route in sorted(ranked, reverse=True):
            phase("processing")
            entry = next(item for item in candidates if item["candidate"] == route)
            try:
                destination = output_directory / f"final-{route}.wav"
                evidence = _run_candidate(
                    reference_path,
                    destination,
                    plan_path,
                    route,
                    gains_path,
                    preview=False,
                    deadline=deadline - 8,
                    check_cancel=check,
                )
                entry["final_evidence"] = evidence
                phase("checking")
                if not evidence["passed"]:
                    entry["reason"] = "Full recording rejected: " + evidence["reason"]
                    continue
                full_windows = evidence.get("final_windows", [])
                expected_bounds = [
                    (w["score_start"], w["score_end"]) for w in plan["verification_windows"]
                ]
                actual_bounds = [(w.get("score_start"), w.get("score_end")) for w in full_windows]
                if actual_bounds != expected_bounds:
                    entry["reason"] = (
                        "Full recording rejected: chronological quality checks are missing."
                    )
                    continue
                if route == "delivery" and (
                    evidence.get("finishing", {}).get("changed") is not True
                    or not _finishing_safe(aggregate_window_evidence(full_windows))
                ):
                    entry["reason"] = (
                        "Full recording rejected: finishing did not establish a safe measured change."
                    )
                    continue
                if not manual and route != "delivery":
                    full_preference = aggregate_window_evidence(full_windows)
                    if _candidate_value(full_preference) is None:
                        entry["reason"] = (
                            "Full recording rejected: improvement did not hold across the checked passages."
                        )
                        continue
                # Re-open/recheck exact final bytes and dimensions in the broker as well.
                final_audio, final_sr = _read(destination)
                physical = _measure(final_audio, final_sr)
                if (
                    final_sr != sr
                    or not _valid(final_audio, audio.shape)
                    or physical["true_peak_dbtp"] is None
                    or physical["true_peak_dbtp"] > -0.99
                ):
                    entry["reason"] = (
                        "Full recording rejected: final structure, samples or peaks changed."
                    )
                    continue
                before_lufs, after_lufs = source_measure["lufs"], physical["lufs"]
                if before_lufs is not None and after_lufs is not None and before_lufs > -65:
                    difference = after_lufs - before_lufs - static_gain_db
                    if not -6.0 <= difference <= 4.0:
                        entry["reason"] = (
                            "Full recording rejected: source-relative loudness exceeded the budget."
                        )
                        continue
                if evidence["output_sha256"] != hash_file(destination):
                    entry["reason"] = (
                        "Full recording rejected: encoded output no longer matched its evidence."
                    )
                    continue
                if region_samples is not None:
                    r_start, r_end = region_samples
                    spliced = _splice_region(
                        audio,
                        final_audio[:, r_start:r_end],
                        start_sample=r_start,
                        end_sample=r_end,
                        sr=sr,
                    )
                    spliced_path = output_directory / f"spliced-{route}.wav"
                    _wav(spliced_path, spliced, sr, "PCM_24")
                    spliced_encoded, spliced_sr = _read(spliced_path)
                    physical = _measure(spliced_encoded, spliced_sr)
                    spliced_peak = physical["true_peak_dbtp"]
                    if (
                        spliced_sr != sr
                        or not _valid(spliced_encoded, audio.shape)
                        or spliced_peak is None
                        or spliced_peak > -1.0 + 1e-6
                    ):
                        spliced_path.unlink(missing_ok=True)
                        entry["reason"] = (
                            "Full recording rejected: spliced regional output failed verification."
                        )
                        continue
                    result_path = output_directory / "result.wav"
                    os.replace(spliced_path, result_path)
                    destination.unlink(missing_ok=True)
                else:
                    result_path = output_directory / "result.wav"
                    os.replace(destination, result_path)
                selected, provenance, final_measure = route, evidence["provenance"], physical
                finishing = evidence.get("finishing", {})
                break
            except (RuntimeError, ValueError, TimeoutError) as exc:
                entry["reason"] = "Full recording could not be verified: " + type(exc).__name__
                continue
    phase("checking")
    if selected == "preserve":
        # A fallback has its OWN identity/structure check. It is not normalized
        # to satisfy the processed-master peak ceiling.
        recovered, recovered_sr = _read(reference_path)
        if recovered_sr != sr or not np.array_equal(recovered, audio):
            raise ValueError("Original preservation could not be verified.")
        preserve_reason = preserve_reason or (
            "The requested cleanup or delivery did not pass final checks; original preserved."
            if manual
            else "No sufficiently clear, guarded automatic improvement was established; original preserved."
        )
    reconstruction_applied = selected == "restore_source"
    outcome = "preserved_original" if selected == "preserve" else "processed"
    treatments = (
        [
            {
                "kind": selected,
                "name": TREATMENT_NAMES[selected],
                "status": "applied",
                "reason": (
                    "Applied after checking the requested treatment across the recording."
                    if manual
                    else "Chosen by comparing real passages, then checked again in the final recording."
                ),
            }
        ]
        if selected != "preserve"
        else [
            {
                "kind": "preserve",
                "name": TREATMENT_NAMES["preserve"],
                "status": "applied",
                "reason": preserve_reason,
            }
        ]
    )
    if selected != "preserve" and plan["level_rider"]:
        treatments.append(
            {
                "kind": "level",
                "name": "Voice level balancing",
                "status": "applied",
                "reason": "Bounded source-derived speech gain riding.",
            }
        )
    for kind, reason in (
        ("dc", "Measured DC offset corrected."),
        ("hum", "Measured stationary mains hum reduced using its fixed source estimate."),
        ("clicks", "Detected isolated transient clicks repaired."),
    ):
        if finishing.get(kind):
            treatments.append({"kind": kind, "status": "applied", "reason": reason})
    if any(item["deess"] for item in stages):
        treatments.append(
            {
                "kind": "deess",
                "status": "skipped",
                "reason": "Automatic de-essing awaits a qualified fixed preview/full-file envelope.",
            }
        )
    for reason in sorted(
        {item["click_reason"] for item in stages if item["click_candidates"] and not item["clicks"]}
    ):
        treatments.append({"kind": "clicks", "status": "skipped", "reason": reason})
    limitations = [
        CHECK_LIMITATION,
        "Bounded chronological comparisons can miss conditions between the checked passages.",
    ]
    if selected != "preserve" and delivery == "podcast":
        treatments.append(
            {
                "kind": "delivery",
                "status": "applied",
                "reason": "Podcast level adjustment used fixed gain and bounded peak limiting.",
            }
        )
        target = -19.0 if audio.shape[0] == 1 else -16.0
        final_lufs = final_measure["lufs"]
        finishing["target_lufs"] = target
        finishing["target_constrained"] = final_lufs is None or abs(final_lufs - target) > 1.0
        if finishing["target_constrained"]:
            limitations.append(
                "The Podcast loudness target was not fully reached within the conservative gain and peak limits."
            )
    findings = [
        {
            "kind": "clipping",
            "evidence": "measured",
            "summary": "Clipping detected."
            if any(r.clipping_fraction > 0 for r in reports)
            else "No clipped samples measured.",
        }
    ]
    if any(r.reverberation_risk.value > 0.5 for r in reports):
        findings.append(
            {
                "kind": "echo",
                "evidence": "heuristic",
                "summary": "Possible room echo was considered; the estimate is uncertain.",
            }
        )
    if any(r.noise_risk.value > 0.15 for r in reports):
        findings.append(
            {
                "kind": "noise",
                "evidence": "heuristic",
                "summary": "Possible background noise was considered.",
            }
        )
    compared = [entry["candidate"] for entry in candidates]
    if compared:
        findings.append(
            {
                "kind": "comparison",
                "evidence": "measured",
                "summary": (
                    f"Compared {len(compared)} treatment{'s' if len(compared) != 1 else ''} "
                    f"across {len(comparison_windows)} real passage{'s' if len(comparison_windows) != 1 else ''}."
                ),
            }
        )
    for entry in candidates:
        candidate = entry["candidate"]
        if candidate == selected:
            continue
        if selected != "preserve" and entry["accepted"] and not entry.get("final_evidence"):
            entry["reason"] = "Not selected because another treatment scored higher."
        treatments.append(
            {
                "kind": candidate,
                "name": TREATMENT_NAMES.get(candidate, candidate),
                "status": "skipped",
                "reason": (
                    "The separate echo treatment did not show a sufficiently clear, checked benefit."
                    if candidate == "dereverb"
                    and entry["reason"] == "No clear multi-axis quality improvement was measured."
                    else entry["reason"]
                ),
            }
        )
    summary = {
        "version": 1,
        "policyRevision": "manual-clean-v1" if manual else POLICY,
        "policy_revision": "manual-clean-v1" if manual else POLICY,
        "qualification": "experimental",
        "sourceDigest": source_digest,
        "selector_maturity": "experimental",
        "analysis": {
            "strategy_revision": STRATEGY_REVISION,
            "speech_activity": (
                {
                    **voice_activity,
                    "channels": [
                        {
                            **{
                                key: value for key, value in item.items() if key != "active_windows"
                            },
                            "measured_window_count": len(item.get("active_windows", [])),
                            "active_window_count": sum(item.get("active_windows", [])),
                        }
                        for item in voice_activity.get("channels", [])
                    ],
                }
                if voice_activity
                else None
            ),
            "level_decisions": [stage["level_evidence"] for stage in stages],
            "hum_decisions": [stage["hum_evidence"] for stage in stages],
            "comparison_windows": [
                {"start_seconds": w["score_start"] / sr, "end_seconds": w["score_end"] / sr}
                for w in comparison_windows
            ],
            "full_recording_checked": selected != "preserve",
            "selection_basis": "Speech-preserving treatment comparisons with per-passage regression checks.",
        },
        "canonicalDigest": hash_file(reference_path),
        "mode": "manual" if manual else "auto",
        "outcome": outcome,
        "selectedOutcome": outcome,
        "selectedCandidate": selected,
        "message": preserve_reason
        if selected == "preserve"
        else "Compared suitable treatments and checked the final result. Listen before exporting.",
        "declinedCandidates": [
            {
                "candidate": entry["candidate"],
                "name": TREATMENT_NAMES.get(entry["candidate"], entry["candidate"]),
                "reason": entry["reason"],
            }
            for entry in candidates
            if entry["candidate"] != selected
        ],
        "findings": findings,
        "treatments": treatments,
        "provenance": provenance,
        "finishing": finishing,
        "reconstruction": {
            "allowed": allow_reconstruction,
            "applied": reconstruction_applied,
            "reason": "Optional experimental source reconstruction applied."
            if reconstruction_applied
            else reconstruction_reason,
        },
        "checks": {
            "validAudio": True,
            "timelineMatch": True,
            "withinOutputBounds": True,
            "finalEncodedOutputVerified": True,
            "originalIdentityVerified": selected == "preserve",
        },
        "measurements": {"original": source_measure, "result": final_measure},
        "listen_match": _listening_match(source_measure, final_measure),
        "limitations": limitations,
        "planDigest": plan["plan_sha256"],
        "decisionEvidence": [
            {
                "candidate": entry["candidate"],
                "selection_reason": entry.get("selection_reason"),
                "accepted": entry["accepted"],
                "scorer": entry.get("evidence", {}).get("quality", {}).get("backend")
                if entry.get("evidence", {}).get("quality")
                else None,
                "technical_checks_passed": bool(entry.get("evidence", {}).get("passed")),
                "provenance": entry.get("evidence", {}).get("provenance"),
                "timings": entry.get("evidence", {}).get("timings"),
                "artifact_sha256": entry.get("evidence", {}).get("output_sha256"),
                "window_checks": [
                    {
                        key: w.get(key)
                        for key in (
                            "score_start",
                            "score_end",
                            "passed",
                            "reason",
                            "quality",
                            "baseline_quality",
                            "output_sha256",
                            "provenance",
                        )
                    }
                    for w in entry.get("evidence", {}).get("windows", [])
                ],
                "full_render": {
                    "technical_checks_passed": bool(entry["final_evidence"].get("passed")),
                    "provenance": entry["final_evidence"].get("provenance"),
                    "timings": entry["final_evidence"].get("timings"),
                    "artifact_sha256": entry["final_evidence"].get("output_sha256"),
                    "window_checks": entry["final_evidence"].get("final_windows", []),
                }
                if entry.get("final_evidence")
                else None,
            }
            for entry in candidates
        ],
    }
    summary["metrics"] = summary["measurements"]
    if region_samples is not None:
        r_start, r_end = region_samples
        region_meta = {
            "start_s": round(r_start / sr, 4),
            "end_s": round(r_end / sr, 4),
        }
        summary["time_range"] = region_meta
        summary["analysis"]["edit_region"] = {
            **region_meta,
            "start_sample": r_start,
            "end_sample": r_end,
            "crossfade_ms": 20.0,
        }
    if hash_file(source) != source_digest:
        raise ValueError("The original recording changed during processing.")
    _json(output_directory / "summary.json", summary)
    manifest = {
        "version": 1,
        "outcome": outcome,
        "reference": "reference.wav",
        "result": result_path.name,
        "summary": "summary.json",
        "sample_rate": sr,
        "frames": audio.shape[-1],
        "channels": audio.shape[0],
        "reconstruction_applied": reconstruction_applied,
    }
    _json(output_directory / "manifest.json", manifest)
    # Intermediates are never published. Keep only the bounded user artifacts/evidence.
    for path in output_directory.iterdir():
        if (
            path.name
            not in {
                "reference.wav",
                result_path.name,
                "summary.json",
                "manifest.json",
                "phase.json",
            }
            and path.is_file()
        ):
            path.unlink()
    check()
    return manifest


def runtime_capabilities() -> dict[str, Any]:
    """Model-cold readiness; no downloads, model construction or cloud probe."""
    from hawavoclean.paths import ffmpeg_bin_path, ffprobe_bin_path

    try:
        tools = (ffmpeg_bin_path(), ffprobe_bin_path())
        dependencies_ready = all(
            binary is not None and Path(binary).is_file() and os.access(binary, os.X_OK)
            for binary in tools
        )
    except Exception:
        dependencies_ready = False
    if not dependencies_ready:
        reason = "Audio decoding tools are unavailable in the private worker."
        return {
            "version": 1,
            "policy": POLICY,
            "auto": {"available": False, "reason": reason, "maturity": "experimental"},
            "reconstruction": {"available": False, "reason": reason, "maturity": "experimental"},
            "cloud_ai": False,
        }

    from hawavoclean.natural_contract import load_natural_route_contract
    from hawavoclean.restoration.neural_bwe import probe_neural_bwe_runtime

    try:
        load_natural_route_contract("production", activate_runtime_config=False)
        available, reason = (
            True,
            "Private measured cleanup is available; automatic choices remain experimental.",
        )
    except Exception:
        available, reason = False, "The private cleanup runtime is unavailable."
    try:
        reconstruction_available, reconstruction_reason = probe_neural_bwe_runtime()
    except Exception:
        reconstruction_available, reconstruction_reason = (
            False,
            "Optional source reconstruction is unavailable.",
        )
    return {
        "version": 1,
        "policy": POLICY,
        "auto": {"available": available, "reason": reason, "maturity": "experimental"},
        "reconstruction": {
            "available": bool(reconstruction_available),
            "reason": str(reconstruction_reason),
            "maturity": "experimental",
        },
        "cloud_ai": False,
    }


_MANUAL_CLEANUP_PROFILES = ("production", "studio", "studio_pro", "dereverb")


def _validated_manual_plan(value: dict[str, Any]) -> dict[str, Any]:
    """Accept only the already-resolved website cleanup contract, without reparsing text."""
    profile = value.get("profile") if isinstance(value, dict) else None
    if (
        not isinstance(value, dict)
        or set(value) != {"profile", "strength"}
        or profile not in _MANUAL_CLEANUP_PROFILES
        or isinstance(value.get("strength"), bool)
        or not isinstance(value.get("strength"), (int, float))
        or not math.isfinite(value["strength"])
        or not 0.1 <= value["strength"] <= 1.0
        or (profile != "production" and value["strength"] != 1)
    ):
        raise ValueError("Invalid resolved manual cleanup plan.")
    return {"profile": profile, "strength": float(value["strength"])}


def _manual_plan(instruction: str) -> dict[str, Any]:
    if not isinstance(instruction, str) or not 1 <= len(instruction.strip()) <= 2000:
        raise ValueError("Use a cleanup instruction between 1 and 2000 characters.")
    import re

    from hawavoclean.assistant import AudioPlanRequest, plan_audio

    normalized = re.fullmatch(
        r"\s*(?:please\s+)?(?P<verb>clean|reduce|remove)\s+(?:the\s+)?"
        r"(?:background\s+)?(?:noise|hiss)(?:\s+(?P<gentle>gently|lightly))?"
        r"(?P<natural>\s+(?:and\s+keep|while\s+keeping)\s+(?:the\s+)?voice\s+natural)?"
        r"[.!]?\s*",
        instruction,
        re.IGNORECASE,
    )
    if normalized and (normalized["verb"].lower() == "reduce" or normalized["natural"]):
        instruction = (
            "Clean noise gently" if normalized["gentle"] or normalized["natural"] else "Clean noise"
        )
    os.environ["HAWAVOCLEAN_CHAT_PROVIDER"] = "rules"
    plan = plan_audio(AudioPlanRequest(message=instruction, allow_cloud_text=False))
    if (
        plan.operation != "clean"
        or plan.needs_clarification
        or plan.cleanup_profile not in _MANUAL_CLEANUP_PROFILES
    ):
        raise ValueError("Manual mode supports guarded speech cleanup profiles and strength only.")
    if any(
        getattr(plan, key) is not None
        for key in (
            "time_range",
            "hpf_enabled",
            "hpf_cutoff_hz",
            "pro_repair",
            "ambience_floor_db",
            "delivery_preset",
            "stereo_mode",
        )
    ):
        raise ValueError("This manual request needs unsupported processing options.")
    if plan.cleanup_profile != "production" and plan.strength != 1:
        raise ValueError(
            "Neural cleanup runs at its guarded strength; choose gentle Production for strength control."
        )
    return {"profile": plan.cleanup_profile, "strength": plan.strength}


def _single_audio_stream(source: Path) -> None:
    from hawavoclean.paths import ffprobe_bin_path

    ffprobe = ffprobe_bin_path()
    if not ffprobe:
        if sf.info(source).format not in ("WAV", "WAVEX"):
            raise ValueError("Audio container probing is unavailable.")
        return
    response = subprocess.run(
        [
            ffprobe,
            "-v",
            "error",
            "-select_streams",
            "a",
            "-show_entries",
            "stream=index",
            "-of",
            "csv=p=0",
            str(source),
        ],
        capture_output=True,
        text=True,
        timeout=10,
        check=True,
    )
    if len(response.stdout.splitlines()) != 1:
        raise ValueError("Choose a recording with exactly one audio stream.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output-directory", type=Path)
    parser.add_argument("--delivery", choices=["natural", "podcast"], default="natural")
    parser.add_argument("--allow-reconstruction", action="store_true")
    parser.add_argument("--manual-instruction")
    parser.add_argument("--timeout-seconds", type=float, default=300)
    parser.add_argument("--render-candidate", choices=[*ROUTES, "restore_source", "delivery"])
    parser.add_argument("--candidate-output", type=Path)
    parser.add_argument("--candidate-plan", type=Path)
    parser.add_argument("--candidate-gains", type=Path)
    parser.add_argument("--preview", action="store_true")
    parser.add_argument("--preview-index", type=int, default=0)
    args = parser.parse_args()
    os.environ.update(
        {
            key: value
            for key, value in _offline().items()
            if key
            in (
                "HF_HUB_OFFLINE",
                "TRANSFORMERS_OFFLINE",
                "OLLAMA_NO_CLOUD",
                "HAWAVOCLEAN_CHAT_PROVIDER",
            )
        }
    )

    def terminate(_signal: int, _frame: Any) -> None:
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, terminate)
    if args.render_candidate:
        if not all((args.candidate_output, args.candidate_plan, args.candidate_gains)):
            parser.error("Candidate artifacts and plan are required.")
        _child(
            args.source,
            args.candidate_output,
            args.candidate_plan,
            args.render_candidate,
            args.candidate_gains,
            preview=args.preview,
            preview_index=args.preview_index,
        )
    else:
        if args.output_directory is None:
            parser.error("--output-directory is required.")
        run_auto_clean(
            args.source,
            args.output_directory,
            delivery=args.delivery,
            allow_reconstruction=args.allow_reconstruction,
            manual_instruction=args.manual_instruction,
            timeout_s=args.timeout_seconds,
        )


if __name__ == "__main__":
    main()
