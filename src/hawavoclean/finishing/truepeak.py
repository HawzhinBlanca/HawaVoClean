"""Memory-bounded oversampled true-peak measurement.

Oversampling a whole file at 4x/8x in float64 costs tens of bytes per input
sample per copy; on long recordings that reached gigabytes. These helpers
process fixed-size chunks with overlap (so the polyphase filter's edge
transient never lands inside a kept region) and keep memory proportional to
the chunk, not the file.

The chunks are independent: every kept ("core") sample is computed with
``EDGE`` real samples of context on each side, against a polyphase FIR whose
half-length is ten input samples, so a core value is bit-for-bit the same
whatever chunk it lands in and wherever that chunk starts. That independence
is what lets the chunks run on a bounded thread pool — ``scipy``'s ``upfirdn``
releases the GIL, so the oversampling scales across cores, and each worker
writes a disjoint slice of the output. The result does not depend on the
chunk size, the worker count, or the machine: see
``tests/unit/test_truepeak_parallel.py``, which pins that invariance.
"""

import os
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import numpy as np
import scipy.signal

from hawavoclean.runtime import evict_memmap_pages

CHUNK = 1 << 20  # 1,048,576 samples per chunk (~22 s at 48 kHz)
EDGE = 4096  # overlap on each side; comfortably beyond resample_poly's FIR half-length
MIN_CHUNK = 1 << 16  # never split so fine that the EDGE overlap dominates the work
MAX_WORKERS = 8  # oversampling is memory-bandwidth bound; more threads stop paying
INFLIGHT_BYTES = 64 << 20  # ceiling on oversampled audio held across all workers


def _plan(channels: int, samples: int, factor: int) -> tuple[int, int]:
    """Choose (chunk_size, worker_count) under a fixed in-flight memory budget.

    Only performance depends on this: the envelope itself is invariant to the
    chunk size, so a machine with more cores computes the same numbers.
    """
    workers = max(1, min(MAX_WORKERS, os.cpu_count() or 1))
    per_sample = channels * factor * 4  # oversampled float32 bytes per input sample
    while workers > 1 and INFLIGHT_BYTES // (workers * per_sample) - 2 * EDGE < MIN_CHUNK:
        workers -= 1
    budget = INFLIGHT_BYTES // (workers * per_sample) - 2 * EDGE
    even_split = -(-samples // workers)
    chunk = max(MIN_CHUNK, min(CHUNK, budget, even_split))
    n_chunks = -(-samples // chunk)
    return chunk, max(1, min(workers, n_chunks))


def _core_envelope(
    waveform: np.ndarray[Any, np.dtype[np.float32]],
    factor: int,
    start: int,
    end: int,
    out: np.ndarray[Any, np.dtype[np.float32]],
) -> None:
    """Fill ``out[start:end]`` from one overlapped chunk. Touches no other index."""
    out[start:end] = oversampled_peak_envelope_window(waveform, factor, start, end)


def _oversampled_window(
    waveform: np.ndarray[Any, np.dtype[np.float32]],
    factor: int,
    start: int,
    end: int,
) -> np.ndarray[Any, np.dtype[np.float32]]:
    samples = waveform.shape[1]
    if not 0 <= start <= end <= samples:
        raise ValueError(f"Invalid true-peak window [{start}, {end}) for {samples} samples")
    if start == end:
        return np.empty((waveform.shape[0], 0), dtype=np.float32)
    lo = max(0, start - EDGE)
    hi = min(samples, end + EDGE)
    piece = waveform[:, lo:hi].astype(np.float32, copy=False)
    over = scipy.signal.resample_poly(piece, up=factor, down=1, axis=-1)
    core_lo = (start - lo) * factor
    return np.asarray(over[:, core_lo : core_lo + (end - start) * factor], dtype=np.float32)


def oversampled_peak_envelope_window(
    waveform: np.ndarray[Any, np.dtype[np.float32]],
    factor: int,
    start: int,
    end: int,
) -> np.ndarray[Any, np.dtype[np.float32]]:
    """Return the whole-file envelope for exactly ``[start, end)``, with real context."""
    core = _oversampled_window(waveform, factor, start, end)
    if start == end:
        return np.empty(0, dtype=np.float32)
    np.abs(core, out=core)
    return np.asarray(np.max(core, axis=0).reshape(-1, factor).max(axis=1), dtype=np.float32)


def oversampled_peak_linear_window(
    waveform: np.ndarray[Any, np.dtype[np.float32]],
    factor: int,
    start: int,
    end: int,
) -> float:
    """Reduce the same oversampled window directly when only its maximum is needed."""
    core = _oversampled_window(waveform, factor, start, end)
    np.abs(core, out=core)
    return float(np.max(core, initial=0.0))


def oversampled_peak_envelope(
    waveform: np.ndarray[Any, np.dtype[np.float32]],  # (channels, samples)
    factor: int,
) -> np.ndarray[Any, np.dtype[np.float32]]:
    """Per-sample max-abs over the `factor`x oversampled signal, across channels.

    Returns an array of length `samples`: for each original sample i, the
    maximum absolute oversampled value in its block [i*factor, (i+1)*factor).
    Computed chunk-wise in float32, on a bounded thread pool.
    """
    channels, samples = waveform.shape
    out = np.zeros(samples, dtype=np.float32)
    if samples == 0:
        return out
    chunk, workers = _plan(channels, samples, factor)
    bounds = [(s, min(samples, s + chunk)) for s in range(0, samples, chunk)]
    if workers <= 1 or len(bounds) <= 1:
        for start, end in bounds:
            _core_envelope(waveform, factor, start, end, out)
        return out

    def run(span: tuple[int, int]) -> None:
        _core_envelope(waveform, factor, span[0], span[1], out)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        # list() drains the iterator, so a worker exception is re-raised here
        # rather than being swallowed — the caller's fail-closed path sees it.
        list(pool.map(run, bounds))
    return out


def true_peak_linear(waveform: np.ndarray[Any, np.dtype[np.float32]], factor: int = 4) -> float:
    """Scalar oversampled true peak with no file-length envelope allocation."""
    channels, samples = waveform.shape
    if samples == 0:
        return 0.0
    chunk, workers = _plan(channels, samples, factor)
    bounds = [(s, min(samples, s + chunk)) for s in range(0, samples, chunk)]
    if workers <= 1 or len(bounds) <= 1:
        peak = 0.0
        for start, end in bounds:
            peak = max(peak, oversampled_peak_linear_window(waveform, factor, start, end))
            evict_memmap_pages(waveform, start, end)
        return peak

    def run(span: tuple[int, int]) -> float:
        val = oversampled_peak_linear_window(waveform, factor, span[0], span[1])
        evict_memmap_pages(waveform, span[0], span[1])
        return val

    with ThreadPoolExecutor(max_workers=workers) as pool:
        return max(pool.map(run, bounds), default=0.0)
