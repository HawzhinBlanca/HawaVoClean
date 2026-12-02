"""Private CPU analyzer for explicit opening-speaker repair. All models are local."""

from __future__ import annotations

import json
import sys
from collections.abc import Iterator
from importlib import import_module
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch
from scipy.ndimage import binary_closing, label

# This isolated interpreter contains the verified scoring runtime.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from hawavoclean.guard.nisqa_arch import score_nisqa_v2

RATE = 16000
WINDOW = 10 * RATE
HOP = 270
FIRST_CENTER = 495
MAX_REPAIRS = 30
Array = np.ndarray[Any, Any]


class SpeechModels:
    def __init__(self, assets: Path) -> None:
        ort = import_module("onnxruntime")
        self.fbank = import_module("torchaudio.compliance.kaldi").fbank
        ort.disable_telemetry_events()
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        torch.set_num_threads(1)
        self.segment = ort.InferenceSession(
            str(assets / "segmentation.onnx"), options, providers=["CPUExecutionProvider"]
        )
        self.embed = ort.InferenceSession(
            str(assets / "campplus.onnx"), options, providers=["CPUExecutionProvider"]
        )

    def labels(self, samples: Array) -> Array:
        padded = np.pad(samples, (0, WINDOW - len(samples)))
        scores = self.segment.run(None, {"input_values": padded[None, None]})[0][0]
        return np.asarray(scores[: max(0, (len(samples) - 991) // HOP + 1)].argmax(1))

    def voice(self, samples: Array) -> Array:
        bank = self.fbank(
            torch.from_numpy(samples.copy())[None],
            num_mel_bins=80,
            sample_frequency=RATE,
            dither=0,
            window_type="hamming",
            use_energy=False,
        )
        feature = (bank - bank.mean(0)).numpy()[None]
        vector = self.embed.run(None, {"x": feature})[0].reshape(-1)
        return np.asarray(vector / max(np.linalg.norm(vector), 1e-12))


def runs(labels: Array, speaker: int, gap: int) -> Iterator[tuple[int, int]]:
    groups, count = label(binary_closing(labels == speaker, np.ones(gap)))
    for number in range(1, count + 1):
        positions = np.flatnonzero(groups == number)
        first, last = positions[0], positions[-1]
        region = labels[first : last + 1]
        if np.all((region == 0) | (region == speaker)):
            yield first, last


def speaker_references(reader: sf.SoundFile, models: SpeechModels) -> tuple[Array, Array] | None:
    # Anchor the first sustained voice and a distinct later one. Require repeated,
    # non-overlapping observations of each before permitting any changes.
    groups: list[list[tuple[int, int, Array]]] = [[], []]
    for pos in range(0, min(len(reader) - WINDOW + 1, 180 * RATE), 5 * RATE):
        reader.seek(pos)
        audio = reader.read(WINDOW, dtype="float32")
        labels = models.labels(audio)
        intervals = sorted(
            (a, b) for sp in (1, 2, 3) for a, b in runs(labels, sp, 9) if b - a >= 120
        )
        for first, last in intervals:
            lo, hi = FIRST_CENTER + first * HOP, FIRST_CENTER + last * HOP
            vector = models.voice(audio[lo:hi])
            if not groups[0] or vector @ groups[0][0][2] >= 0.68:
                group = groups[0]
            elif max(vector @ row[2] for row in groups[0]) < 0.40:
                group = groups[1]
            else:
                continue
            if group and (pos + lo < group[-1][1] or vector @ group[0][2] < 0.64):
                continue
            group.append((pos + lo, pos + hi, vector))
        if all(len(g) >= 2 for g in groups):
            centroid = np.mean([r[2] for r in groups[0]], axis=0)
            return centroid / np.linalg.norm(centroid), np.stack([r[2] for r in groups[1]])
    return None


def qualified_ranges(
    reader: sf.SoundFile, models: SpeechModels, target: Array, protected: Array
) -> Iterator[tuple[float, float]]:
    last_end = 0
    for pos in range(0, len(reader), 6 * RATE):
        reader.seek(pos)
        audio = reader.read(WINDOW, dtype="float32")
        if len(audio) < 2 * RATE:
            break
        labels = models.labels(audio)
        indices = np.arange(len(labels))
        centers = indices * HOP + FIRST_CENTER
        power = np.convolve(audio.astype("float64") ** 2, np.ones(320) / 320, "same")[centers]
        db = 10 * np.log10(np.maximum(power, 1e-12))
        for sp in (1, 2, 3):
            for a, b in runs(labels, sp, 19):
                if b - a < 110 or np.count_nonzero(labels[a : b + 1] == sp) < 85:
                    continue
                if (
                    a < 10
                    or b + 11 >= len(labels)
                    or labels[a - 10 : a].any()
                    or labels[b + 1 : b + 11].any()
                ):
                    continue
                lo, hi = centers[a] - 2160, centers[b] + 2160
                if pos + lo < last_end or not 2 * RATE <= hi - lo <= 8 * RATE:
                    continue
                silence = (labels == 0) & (indices >= a - 30) & (indices <= b + 30)
                if silence.sum() < 18 or np.percentile(db[silence], 35) < -56:
                    continue
                phrase = audio[lo:hi]
                isolated = models.labels(phrase)
                counts = np.bincount(isolated, minlength=7)
                if counts[1:].sum() != counts[1:4].max() or counts[1:4].max() < 80:
                    continue
                vectors = np.stack([models.voice(s) for s in [phrase, *np.array_split(phrase, 2)]])
                matches = vectors @ target
                margins = matches - (vectors @ protected.T).max(axis=1)
                if (
                    matches[0] < 0.55
                    or margins[0] < 0.19
                    or matches[1:].min() < 0.42
                    or margins[1:].min() < 0.1
                ):
                    continue
                last_end = pos + hi
                yield (pos + lo) / RATE, (pos + hi) / RATE


def scan(models: SpeechModels, analysis: Path, source: str) -> dict[str, Any]:
    regions = []
    with sf.SoundFile(analysis) as reader, sf.SoundFile(source) as original:
        anchors = speaker_references(reader, models)
        if anchors is None:
            return {
                "reason": "Could not confidently distinguish two voices near the beginning.",
                "regions": [],
            }
        for start, end in qualified_ranges(reader, models, *anchors):
            lo, hi = round(start * original.samplerate), round(end * original.samplerate)
            original.seek(lo)
            audio = original.read(hi - lo, dtype="float32", always_2d=True)
            mid = audio.mean(1)
            if np.sum((audio[:, 0] - mid) ** 2) > 0.004 * np.sum(mid**2):
                continue
            scores = score_nisqa_v2(mid, original.samplerate)
            if scores[1] < 3.55:
                regions.append({"lo": lo, "hi": hi, "scores": scores})
                if len(regions) > MAX_REPAIRS:
                    return {
                        "reason": "Too many possible repairs to verify in one job. Select a shorter recording.",
                        "regions": [],
                    }
    return {"regions": regions}


def main() -> None:
    action, assets, scratch = sys.argv[1:4]
    folder = Path(scratch)
    models = SpeechModels(Path(assets))
    if action == "scan":
        result = scan(models, folder / "analysis.wav", sys.argv[4])
    elif action == "judge":
        dry, rate = sf.read(folder / "dry16.wav", dtype="float32")
        wet, wet_rate = sf.read(folder / "wet16.wav", dtype="float32")
        assert rate == wet_rate == RATE and dry.shape == wet.shape
        audio, native = sf.read(folder / "candidate.wav", dtype="float32", always_2d=True)
        result = {
            "identity": float(models.voice(dry) @ models.voice(wet)),
            "scores": score_nisqa_v2(audio.mean(1), native),
        }
    else:
        raise ValueError("Unknown analysis operation")
    (folder / f"{action}.json").write_text(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
