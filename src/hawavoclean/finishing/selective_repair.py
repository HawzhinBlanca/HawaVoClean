"""Render verified damaged turns of the opening speaker into a private copy."""

from __future__ import annotations

import json
import math
import shutil
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

import numpy as np
import soundfile as sf
from scipy.signal import correlate, correlation_lags, resample_poly

from hawavoclean.finishing.solo_repair import (
    ASSETS,
    CHECKSUMS,
    LOCAL,
    SoloRepairUnavailable,
    _render_phrase,
    _run,
)
from hawavoclean.hashing import hash_file
from hawavoclean.paths import ffmpeg_bin_path

Array = np.ndarray[Any, Any]
Check = Callable[[], None]
SPEAKER_HASH = "98daf9bcf1c8abf3db374fec4c27a5eda7c58705bb3f180d057b085a72a88bb5"


def resample(samples: Array, rate: int, target: int) -> Array:
    divisor = math.gcd(rate, target)
    return np.asarray(resample_poly(samples, target // divisor, rate // divisor), dtype="float32")


def analyze(mode: str, folder: Path, check: Check, *paths: Path) -> dict[str, Any]:
    args = [
        str(LOCAL / "bench-env/bin/python"),
        "-I",
        str(Path(__file__).with_name("selective_scan.py")),
        mode,
        str(ASSETS),
        str(folder),
        *map(str, paths),
    ]
    if _run(args, check):
        raise SoloRepairUnavailable("Local selective voice analysis is unavailable. Try Auto.")
    return cast(dict[str, Any], json.loads((folder / f"{mode}.json").read_text()))


def candidate(
    audio: Array, rate: int, scores: list[float], folder: Path, check: Check
) -> tuple[Array, str] | None:
    from hawavoclean.auto_clean import _measure

    mid = audio.mean(1)
    model_input = resample(mid, rate, 48000)
    clip = folder / "input.wav"
    sf.write(clip, model_input, 48000, subtype="FLOAT")
    y, device = _render_phrase(clip, folder / "model.wav", 48000, len(model_input), check)
    y = resample(y, 48000, rate)[: len(mid)]
    dry = _measure(mid[None], rate)
    wet = _measure(y[None], rate)
    before, after, ceiling = dry["lufs"], wet["lufs"], wet["true_peak_dbtp"]
    if before is None or after is None or ceiling is None:
        return None
    y *= 10 ** (min(before - after, -1.5 - ceiling, 12) / 20)
    lag_limit = int(rate * 0.02)
    lags = correlation_lags(len(y), len(mid))
    around = np.flatnonzero(abs(lags) <= lag_limit)
    lag = int(lags[around[np.argmax(correlate(y, mid, method="fft")[around])]])
    if lag > 0:
        y = np.pad(y[lag:], (0, lag))
    elif lag < 0:
        y = np.pad(y[:lag], (-lag, 0))
    fade = int(0.12 * rate)
    weight = np.ones(len(y), dtype="float32")
    weight[:fade] = np.sin(np.linspace(0, np.pi / 2, fade)) ** 2
    weight[-fade:] = weight[:fade][::-1]
    result = audio + weight[:, None] * (y - mid)[:, None]
    repaired = result.mean(1)
    level = _measure(repaired[None], rate)["lufs"]
    peak = _measure(result.T, rate)["true_peak_dbtp"]
    if level is None or peak is None or peak > -1.05 or abs(level - before) > 0.45:
        return None
    block = max(1, round(rate * 0.02))

    def envelope(z: Array) -> Array:
        return np.asarray(
            np.sqrt(np.mean(z[: len(z) // block * block].reshape(-1, block) ** 2, axis=1))
        )

    if not np.corrcoef(envelope(mid), envelope(repaired))[0, 1] > 0.90:
        return None
    sf.write(folder / "candidate.wav", result, rate, subtype="PCM_24")
    for name, x in (("dry16", mid), ("wet16", repaired)):
        sf.write(folder / f"{name}.wav", resample(x, rate, 16000), 16000, subtype="FLOAT")
    judged = analyze("judge", folder, check)
    quality = judged["scores"]
    if not (
        judged["identity"] > 0.75
        and quality[1] >= scores[1] + 0.2
        and quality[0] >= scores[0] - 0.05
        and quality[2] >= scores[2] - 0.2
        and quality[3] >= scores[3] - 0.2
    ):
        return None
    return result, device


def verify_selective_samples(
    reference: Path, result: Path, spans: list[dict[str, Any]], check: Check
) -> None:
    """Accept inherited peaks only in unchanged PCM. Check every edited span and both edges."""
    from hawavoclean.auto_clean import _measure

    if not isinstance(spans, list) or not 1 <= len(spans) <= 30:
        raise ValueError("Invalid selective repair intervals.")
    with sf.SoundFile(reference) as dry, sf.SoundFile(result) as wet:
        if (dry.frames, dry.channels, dry.samplerate, dry.subtype) != (
            wet.frames,
            wet.channels,
            wet.samplerate,
            wet.subtype,
        ):
            raise ValueError("Selective repair changed the audio format.")
        end = 0

        def unchanged(frames: int) -> None:
            while frames:
                check()
                count = min(frames, 131072)
                if not np.array_equal(
                    dry.read(count, dtype="int32"), wet.read(count, dtype="int32")
                ):
                    raise ValueError("Selective repair changed audio outside a verified phrase.")
                frames -= count

        for span in spans:
            lo, hi = span["lo"], span["hi"]
            if (
                type(lo) is not int
                or type(hi) is not int
                or not end <= lo < hi <= dry.frames
                or not dry.samplerate <= hi - lo <= 8 * dry.samplerate
            ):
                raise ValueError("Invalid selective repair interval.")
            unchanged(lo - end)
            dry.seek(hi)
            section = wet.read(hi - lo, dtype="float32", always_2d=True)
            peak = _measure(section.T, dry.samplerate)["true_peak_dbtp"]
            if peak is None or peak > -1:
                raise ValueError("Repaired phrase exceeded its peak limit.")
            end = hi
        unchanged(dry.frames - end)


def finish_selective(
    reference: Path, digest: str, check: Check, original: dict[str, float | None]
) -> dict[str, Any]:
    from hawavoclean.auto_clean import _json, _listening_match, _measure_file_streaming

    for name, sha in {**CHECKSUMS, "campplus.onnx": SPEAKER_HASH}.items():
        if not (ASSETS / name).is_file() or hash_file(ASSETS / name) != sha:
            raise SoloRepairUnavailable(
                "The verified local selective repair models are unavailable."
            )
    out = reference.parent
    result = out / "result.wav"
    spans: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(dir=out) as temporary, sf.SoundFile(reference) as reader:
        scratch = Path(temporary)
        rate = reader.samplerate
        decoder = ffmpeg_bin_path()
        if decoder is None:
            raise SoloRepairUnavailable("The local audio decoder is unavailable.")
        if _run(
            [
                decoder,
                "-nostdin",
                "-loglevel",
                "error",
                "-i",
                str(reference),
                "-ac",
                "1",
                "-ar",
                "16000",
                "-c:a",
                "pcm_f32le",
                str(scratch / "analysis.wav"),
            ],
            check,
        ):
            raise SoloRepairUnavailable("Local speaker analysis could not read this recording.")
        report = analyze("scan", scratch, check, reference)
        for row in report["regions"]:
            check()
            lo, hi = row["lo"], row["hi"]
            reader.seek(lo)
            audio = reader.read(hi - lo, dtype="float32", always_2d=True)
            accepted = candidate(audio, rate, row["scores"], scratch, check)
            if accepted is None:
                continue
            samples, device = accepted
            if not spans:
                shutil.copyfile(reference, result)
            with sf.SoundFile(result, "r+") as writer:
                writer.seek(lo)
                writer.write(samples)
            spans.append({"lo": lo, "hi": hi, "device": device})
        info = {"sample_rate": rate, "channels": reader.channels, "frames": reader.frames}
    measurements = _measure_file_streaming(result, check=check) if spans else original
    outcome = "processed" if spans else "preserved_original"
    message = report.get(
        "reason", "No damaged solo phrase passed the speaker and quality checks. Original kept."
    )
    if spans:
        times = ", ".join(
            f"{int(s['lo'] / rate) // 60}:{(s['lo'] / rate) % 60:05.2f}" for s in spans[:8]
        )
        noun = "phrase" if len(spans) == 1 else "phrases"
        message = f"Repaired {len(spans)} solo {noun} of the opening voice. Listen at {times}."
    _json(
        out / "summary.json",
        {
            "version": 1,
            "outcome": outcome,
            "sourceDigest": digest,
            "selectedCandidate": "selective_reuse" if spans else "preserve",
            "message": message,
            "treatments": [
                {
                    "kind": "reuse",
                    "name": message,
                    "status": "applied" if spans else "skipped",
                    "reason": "Selective local voice repair",
                }
            ],
            "voice_repair": {
                "model": "NVIDIA RE-USE",
                "model_sha256": CHECKSUMS["model.gguf"],
                "regions": spans,
            },
            "measurements": {"original": original, "result": measurements},
            "listen_match": _listening_match(original, measurements),
            "reconstruction": {"allowed": False, "applied": False},
        },
    )
    manifest = dict(
        version=1,
        outcome=outcome,
        reference=reference.name,
        result=result.name if spans else reference.name,
        summary="summary.json",
        reconstruction_applied=False,
        **info,
    )
    _json(out / "manifest.json", manifest)
    return manifest
