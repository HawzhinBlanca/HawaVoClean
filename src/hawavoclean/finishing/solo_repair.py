"""Explicit local neural repair of a verified solo phrase on the source timeline."""

from __future__ import annotations

import subprocess
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from hawavoclean.hashing import hash_file

LOCAL = Path(__file__).resolve().parents[3] / ".local-ai"
ASSETS = LOCAL / "models/solo-repair"
CHECKSUMS = {
    "speech": "a42f083867d137fce5ef84b69244d6ead1595bc20cce2f790a10c3a3f9391e79",
    "libspeech.4.dylib": "9b96ad74c27f418fbf8995fe37ada75024acef4bccc590872bb399f5330e7674",
    "model.gguf": "827faf209c6988b9cfd07b08ee7f212a7b2eeb7870a25380df671d55338b3879",
    "segmentation.onnx": "057ee564753071c0b09b5b611648b50ac188d50846bff5f01e9f7bbf1591ea25",
}
SELECT_PHRASE = "Select 1 to 10 seconds containing one damaged speaking voice, then ask for RE-USE voice repair."


class SoloRepairUnavailable(ValueError):
    """Actionable response when the requested passage cannot be safely repaired."""


def _run(args: list[str], check: Callable[[], None]) -> int:
    from hawavoclean.auto_clean import _offline

    with subprocess.Popen(
        args,
        env=_offline(),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    ) as process:
        try:
            while True:
                check()
                try:
                    return process.wait(timeout=0.25)
                except subprocess.TimeoutExpired:
                    continue
        finally:
            if process.poll() is None:
                process.kill()
                process.wait()


def _render_phrase(
    clip: Path, wet: Path, rate: int, frames: int, check: Callable[[], None]
) -> tuple[np.ndarray, str]:
    """Prefer Metal. Retry once on CPU if the device fails or returns unusable audio."""
    for device in ("gpu", "cpu"):
        check()
        # A failed device may have left a partial WAV in this private scratch directory.
        wet.unlink(missing_ok=True)
        status = _run(
            [
                str(ASSETS / "speech"),
                "enhance",
                str(ASSETS / "model.gguf"),
                str(clip),
                "-o",
                str(wet),
                "--device",
                device,
                "--chunk-size-in-seconds",
                "10",
            ],
            check,
        )
        if status:
            continue
        try:
            with sf.SoundFile(wet) as wav:
                if (wav.samplerate, wav.channels, wav.frames) != (rate, 1, frames):
                    continue
                audio = wav.read(dtype="float32")
        except (OSError, sf.SoundFileError):
            continue
        if audio.shape == (frames,) and np.isfinite(audio).all() and np.any(audio):
            return audio, device
    raise SoloRepairUnavailable(
        "Local RE-USE did not finish this repair. Try Auto or a shorter solo phrase."
    )


def finish_solo_repair(
    reference: Path,
    bounds: tuple[int, int] | None,
    digest: str,
    check: Callable[[], None],
    original: dict[str, float | None],
) -> dict[str, Any]:
    from hawavoclean.auto_clean import (
        _json,
        _listening_match,
        _measure,
        _measure_file_streaming,
        _stream_splice_region_wav,
    )

    with sf.SoundFile(reference) as reader:
        rate, channels, frames, subtype = (
            reader.samplerate,
            reader.channels,
            reader.frames,
            reader.subtype,
        )
        start, end = bounds or (0, frames)
        if not rate <= end - start <= 10 * rate:
            raise SoloRepairUnavailable(SELECT_PHRASE)
        reader.seek(start)
        phrase = reader.read(end - start, dtype="float32", always_2d=True)
    if channels == 2 and not np.array_equal(phrase[:, 0], phrase[:, 1]):
        raise SoloRepairUnavailable(
            "This repair needs a mono or dual-mono voice passage. Use Auto to keep this stereo recording intact."
        )
    python = LOCAL / "bench-env/bin/python"
    if not python.is_file() or any(
        not (ASSETS / name).is_file() or hash_file(ASSETS / name) != sha
        for name, sha in CHECKSUMS.items()
    ):
        raise SoloRepairUnavailable(
            "The verified local voice repair model is unavailable. Auto cleanup is available."
        )
    out = reference.parent
    with tempfile.TemporaryDirectory(dir=out) as scratch:
        clip = Path(scratch) / "phrase.wav"
        wet = Path(scratch) / "repaired.wav"
        sf.write(clip, phrase[:, 0], rate, subtype="FLOAT")
        guard = _run(
            [
                str(python),
                "-I",
                str(Path(__file__).with_name("solo_speaker_check.py")),
                str(ASSETS / "segmentation.onnx"),
                str(clip),
            ],
            check,
        )
        if guard == 2:
            raise SoloRepairUnavailable(
                "I could not verify a solo voice here. Select a shorter phrase with one clear speaker or use Auto."
            )
        if guard:
            raise SoloRepairUnavailable(
                "The local speaker check is unavailable. Auto cleanup is available."
            )
        y, device = _render_phrase(clip, wet, rate, len(phrase), check)
        measured = _measure(y[None], rate)
        peak, level = measured["true_peak_dbtp"], measured["lufs"]
        before = _measure(phrase[:, 0][None], rate)["lufs"]
        if peak is None or level is None or before is None:
            raise SoloRepairUnavailable(
                "The selected recording has too little measurable voice for repair."
            )
        gain_db = min(before - level, -1.2 - peak, 12.0)
        y *= np.float32(10 ** (gain_db / 20))
        sf.write(wet, np.repeat(y[:, None], channels, axis=1), rate, subtype="FLOAT")
        result = out / "result.wav"
        _stream_splice_region_wav(
            reference,
            wet,
            result,
            start_sample=start,
            end_sample=end,
            pad_left=0,
            sr=rate,
            channels=channels,
            subtype=subtype,
            check=check,
        )
        final = _measure_file_streaming(result, check=check)
        if final["true_peak_dbtp"] is None or final["true_peak_dbtp"] > -1.0:
            raise SoloRepairUnavailable(
                "The recording exceeds the delivery peak limit outside or at the edge of this repair. Export just the solo phrase and try again."
            )
    summary = {
        "version": 1,
        "outcome": "processed",
        "sourceDigest": digest,
        "selectedCandidate": "reuse",
        "message": "Repaired the selected solo speech with local NVIDIA RE-USE. Listen against the original.",
        "treatments": [
            {
                "kind": "reuse",
                "name": "Local RE-USE voice repair",
                "status": "applied",
                "reason": "One speaking voice detected. Compare the repaired phrase with the original.",
            }
        ],
        "voice_repair": {
            "model": "NVIDIA NemotronLabs RE-USE",
            "model_sha256": CHECKSUMS["model.gguf"],
            "device": device,
            "solo_check": "passed",
            "start_s": start / rate,
            "end_s": end / rate,
        },
        "measurements": {"original": original, "result": final},
        "listen_match": _listening_match(original, final),
        "reconstruction": {"allowed": False, "applied": False},
    }
    _json(out / "summary.json", summary)
    manifest = {
        "version": 1,
        "outcome": "processed",
        "reference": reference.name,
        "result": result.name,
        "summary": "summary.json",
        "sample_rate": rate,
        "channels": channels,
        "frames": frames,
        "reconstruction_applied": False,
    }
    _json(out / "manifest.json", manifest)
    return manifest
