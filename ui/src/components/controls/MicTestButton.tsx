import { useCallback, useEffect, useReducer, useRef, useState } from 'react';
import { ingestFile } from '../../state/actions';
import { useI18n } from '../../state/i18n';
import { INITIAL_MIC_TEST_STATE, micTestReducer, type MicTestPhase } from '../../state/machines';
import { useReducedMotion } from '../../state/reducedMotion';
import { jobInFlight, useStore } from '../../state/store';
import '../../styles/meters-simple.css';

const RECORD_DURATION_S = 5;
const REDUCED_MOTION_LEVEL_INTERVAL_MS = 200;
const NORMAL_LEVEL_INTERVAL_MS = 33;

export const MIC_CAPTURE_PROCESSOR_NAME = 'hawavoclean-mic-capture';

/** Inline AudioWorklet processor source for lock-free PCM capture + live RMS/peak telemetry. */
export function buildMicWorkletModuleSource(): string {
  return `
class HawaMicCaptureProcessor extends AudioWorkletProcessor {
  process(inputs) {
    const input = inputs[0];
    if (input && input[0] && input[0].length > 0) {
      const ch = input[0];
      const pcm = new Float32Array(ch.length);
      let sumSq = 0;
      let peak = 0;
      for (let i = 0; i < ch.length; i++) {
        const s = ch[i];
        pcm[i] = s;
        sumSq += s * s;
        const a = s < 0 ? -s : s;
        if (a > peak) peak = a;
      }
      const rms = Math.sqrt(sumSq / ch.length);
      this.port.postMessage({ pcm, rms, peak }, [pcm.buffer]);
    }
    return true;
  }
}
registerProcessor('${MIC_CAPTURE_PROCESSOR_NAME}', HawaMicCaptureProcessor);
`;
}

/** Compute normalized RMS + peak amplitude from a mono Float32 PCM buffer. */
export function computePcmLevel(samples: Float32Array): { rms: number; peak: number; visual: number } {
  if (samples.length === 0) return { rms: 0, peak: 0, visual: 0 };
  let sumSq = 0;
  let peak = 0;
  for (let i = 0; i < samples.length; i++) {
    const raw = samples[i] ?? 0;
    const s = Number.isFinite(raw) ? raw : 0;
    sumSq += s * s;
    const a = s < 0 ? -s : s;
    if (a > peak) peak = a;
  }
  const rms = Math.sqrt(sumSq / samples.length);
  const visual = Math.min(1, Math.max(0.04, Math.max(rms * 3.8, peak * 0.9)));
  return { rms, peak, visual };
}

/** Encode mono Float32 PCM samples [-1, 1] into a valid 16-bit RIFF WAVE buffer. */
export function encodeWavPcm16(samples: Float32Array, sampleRate: number): ArrayBuffer {
  const safeRate = Math.max(8000, Math.min(48000, Math.round(sampleRate || 48000)));
  const numSamples = samples.length;
  const dataBytes = numSamples * 2;
  const buffer = new ArrayBuffer(44 + dataBytes);
  const view = new DataView(buffer);

  const writeStr = (offset: number, str: string): void => {
    for (let i = 0; i < str.length; i++) {
      view.setUint8(offset + i, str.charCodeAt(i));
    }
  };

  writeStr(0, 'RIFF');
  view.setUint32(4, 36 + dataBytes, true);
  writeStr(8, 'WAVE');
  writeStr(12, 'fmt ');
  view.setUint32(16, 16, true); // PCM fmt chunk size
  view.setUint16(20, 1, true); // PCM format
  view.setUint16(22, 1, true); // mono
  view.setUint32(24, safeRate, true);
  view.setUint32(28, safeRate * 2, true); // byte rate
  view.setUint16(32, 2, true); // block align
  view.setUint16(34, 16, true); // bits per sample
  writeStr(36, 'data');
  view.setUint32(40, dataBytes, true);

  let offset = 44;
  for (let i = 0; i < numSamples; i++) {
    const raw = samples[i] ?? 0;
    const clamped = Math.max(-1, Math.min(1, Number.isFinite(raw) ? raw : 0));
    view.setInt16(offset, clamped < 0 ? Math.round(clamped * 0x8000) : Math.round(clamped * 0x7fff), true);
    offset += 2;
  }

  return buffer;
}

function concatChunks(chunks: readonly Float32Array[]): Float32Array {
  let total = 0;
  for (const c of chunks) total += c.length;
  const out = new Float32Array(total);
  let pos = 0;
  for (const c of chunks) {
    out.set(c, pos);
    pos += c.length;
  }
  return out;
}

interface WorkletPayload {
  pcm?: Float32Array | ArrayBuffer;
  rms?: number;
  peak?: number;
}

type CaptureMode = 'idle' | 'worklet' | 'fallback';

export interface MicTestButtonProps {
  /** Optional override for ingesting the recorded WAV file (defaults to `ingestFile`). */
  onRecorded?: (file: File) => void | Promise<void>;
}

/**
 * 1-Click "Test with Mic (5s)" button for the Simple Studio welcome card.
 * Captures up to 5 seconds of live microphone PCM via a modern inline Blob
 * AudioWorkletNode (falling back to ScriptProcessorNode only in legacy/test
 * environments without audioWorklet), paints a live GPU-composited input level
 * meter during the countdown, encodes a 16-bit WAV file client-side, and hands
 * it straight to `ingestFile()` for instant testing.
 */
export function MicTestButton({ onRecorded }: MicTestButtonProps) {
  const { t, locale } = useI18n();
  const isCkb = locale === 'ckb';
  const reducedMotion = useReducedMotion();
  const engineReady = useStore((s) => s.engineStatus === 'ready');
  const busy = useStore((s) => jobInFlight(s.job) || s.analyzing || Boolean(s.upload));
  const pushToast = useStore((s) => s.pushToast);

  const [micState, dispatch] = useReducer(micTestReducer, INITIAL_MIC_TEST_STATE);
  const [captureMode, setCaptureMode] = useState<CaptureMode>('idle');
  const phaseRef = useRef<MicTestPhase>(micState.phase);
  phaseRef.current = micState.phase;
  const unmountedRef = useRef(false);

  const recording = micState.phase === 'recording';
  const requesting = micState.phase === 'requesting_permission';
  const encoding = micState.phase === 'encoding';
  const remainingS = micState.phase === 'recording' ? micState.remainingS : RECORD_DURATION_S;
  const notice = micState.phase === 'error' ? micState.notice : null;

  const chunksRef = useRef<Float32Array[]>([]);
  const sampleRateRef = useRef(48000);
  const streamRef = useRef<MediaStream | null>(null);
  const ctxRef = useRef<AudioContext | null>(null);
  const workletRef = useRef<AudioWorkletNode | null>(null);
  const procRef = useRef<ScriptProcessorNode | null>(null);
  const levelFillRef = useRef<HTMLSpanElement | null>(null);
  const lastLevelPaintRef = useRef<number>(0);
  const stopTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const tickTimerRef = useRef<ReturnType<typeof setInterval> | null>(null);

  const paintInputLevel = useCallback(
    (rms: number, peak: number) => {
      const fill = levelFillRef.current;
      if (!fill) return;
      const now = Date.now();
      const minGap = reducedMotion ? REDUCED_MOTION_LEVEL_INTERVAL_MS : NORMAL_LEVEL_INTERVAL_MS;
      if (now - lastLevelPaintRef.current < minGap) return;
      lastLevelPaintRef.current = now;
      const safeRms = Number.isFinite(rms) ? Math.max(0, rms) : 0;
      const safePeak = Number.isFinite(peak) ? Math.max(0, peak) : 0;
      const visual = Math.min(1, Math.max(0.04, Math.max(safeRms * 3.8, safePeak * 0.9)));
      fill.style.transform = `scaleX(${visual.toFixed(4)})`;
      fill.dataset.hot = safePeak >= 0.85 ? 'true' : 'false';
    },
    [reducedMotion],
  );

  const cleanupMedia = useCallback(() => {
    if (stopTimerRef.current !== null) {
      clearTimeout(stopTimerRef.current);
      stopTimerRef.current = null;
    }
    if (tickTimerRef.current !== null) {
      clearInterval(tickTimerRef.current);
      tickTimerRef.current = null;
    }
    if (workletRef.current) {
      try {
        workletRef.current.port.onmessage = null;
        workletRef.current.port.close?.();
      } catch {
        // ignore
      }
      try {
        workletRef.current.disconnect();
      } catch {
        // ignore
      }
      workletRef.current = null;
    }
    if (procRef.current) {
      procRef.current.onaudioprocess = null;
      try {
        procRef.current.disconnect();
      } catch {
        // ignore
      }
      procRef.current = null;
    }
    if (streamRef.current) {
      for (const track of streamRef.current.getTracks()) {
        try {
          track.stop();
        } catch {
          // ignore
        }
      }
      streamRef.current = null;
    }
    if (ctxRef.current) {
      const c = ctxRef.current;
      ctxRef.current = null;
      if (c.state !== 'closed') {
        void c.close().catch(() => undefined);
      }
    }
    if (levelFillRef.current) {
      levelFillRef.current.style.transform = 'scaleX(0.04)';
      levelFillRef.current.dataset.hot = 'false';
    }
    lastLevelPaintRef.current = 0;
  }, []);

  const finishRecording = useCallback(async () => {
    if (phaseRef.current !== 'recording') return;
    phaseRef.current = 'encoding';
    dispatch({ type: 'START_ENCODING' });
    const sr = sampleRateRef.current;
    const chunks = chunksRef.current;
    chunksRef.current = [];
    cleanupMedia();

    try {
      let pcm = concatChunks(chunks);
      if (pcm.length === 0) {
        // Ensure non-empty valid 0.5s silent WAV fallback if browser emitted no frames before early stop.
        pcm = new Float32Array(Math.round(sr * 0.5));
      }
      const wavBuf = encodeWavPcm16(pcm, sr);
      const file = new File([wavBuf], 'mic-test-5s.wav', { type: 'audio/wav' });
      if (onRecorded) {
        await onRecorded(file);
      } else {
        await ingestFile(file);
      }
      if (!unmountedRef.current) {
        phaseRef.current = 'idle';
        setCaptureMode('idle');
        dispatch({ type: 'COMPLETE' });
      }
    } catch {
      if (!unmountedRef.current) {
        phaseRef.current = 'error';
        setCaptureMode('idle');
        dispatch({ type: 'FAIL', notice: t.micUnavailable });
        pushToast(t.micUnavailable, 'err');
      }
    }
  }, [cleanupMedia, onRecorded, pushToast, t.micUnavailable]);

  useEffect(() => {
    unmountedRef.current = false;
    return () => {
      unmountedRef.current = true;
      phaseRef.current = 'idle';
      cleanupMedia();
    };
  }, [cleanupMedia]);

  const attachCaptureNode = async (
    ctx: AudioContext,
    source: MediaStreamAudioSourceNode,
    silentGain: GainNode,
  ): Promise<CaptureMode> => {
    const WorkletCtor =
      typeof window !== 'undefined' && typeof window.AudioWorkletNode === 'function'
        ? window.AudioWorkletNode
        : typeof globalThis !== 'undefined' &&
            typeof (globalThis as { AudioWorkletNode?: typeof AudioWorkletNode }).AudioWorkletNode ===
              'function'
          ? (globalThis as { AudioWorkletNode: typeof AudioWorkletNode }).AudioWorkletNode
          : undefined;

    const canWorklet = Boolean(
      ctx.audioWorklet &&
        typeof ctx.audioWorklet.addModule === 'function' &&
        WorkletCtor &&
        typeof Blob !== 'undefined' &&
        typeof URL !== 'undefined' &&
        typeof URL.createObjectURL === 'function',
    );

    if (canWorklet && WorkletCtor) {
      let blobUrl: string | null = null;
      try {
        const blob = new Blob([buildMicWorkletModuleSource()], { type: 'application/javascript' });
        blobUrl = URL.createObjectURL(blob);
        await ctx.audioWorklet.addModule(blobUrl);
        if (unmountedRef.current) return 'idle';
        const worklet = new WorkletCtor(ctx, MIC_CAPTURE_PROCESSOR_NAME, {
          numberOfInputs: 1,
          numberOfOutputs: 1,
          channelCount: 1,
        });
        worklet.port.onmessage = (ev: MessageEvent<WorkletPayload>) => {
          if (phaseRef.current !== 'recording') return;
          const data = ev.data;
          if (!data) return;
          const pcm =
            data.pcm instanceof Float32Array
              ? data.pcm
              : data.pcm instanceof ArrayBuffer
                ? new Float32Array(data.pcm)
                : null;
          if (pcm && pcm.length > 0) {
            chunksRef.current.push(pcm);
          }
          if (typeof data.rms === 'number' || typeof data.peak === 'number') {
            paintInputLevel(data.rms ?? 0, data.peak ?? 0);
          } else if (pcm && pcm.length > 0) {
            const lvl = computePcmLevel(pcm);
            paintInputLevel(lvl.rms, lvl.peak);
          }
        };
        source.connect(worklet);
        worklet.connect(silentGain);
        silentGain.connect(ctx.destination);
        workletRef.current = worklet;
        return 'worklet';
      } catch {
        // Fall through cleanly to legacy ScriptProcessorNode fallback
      } finally {
        if (blobUrl && typeof URL.revokeObjectURL === 'function') {
          try {
            URL.revokeObjectURL(blobUrl);
          } catch {
            // ignore
          }
        }
      }
    }

    // Legacy fallback ONLY when AudioWorklet is unavailable (e.g., happy-dom or old WebViews).
    if (typeof ctx.createScriptProcessor === 'function') {
      const proc = ctx.createScriptProcessor(4096, 1, 1);
      proc.onaudioprocess = (ev: AudioProcessingEvent) => {
        if (phaseRef.current !== 'recording') return;
        const ch = ev.inputBuffer.getChannelData(0);
        if (ch && ch.length > 0) {
          const copy = new Float32Array(ch);
          chunksRef.current.push(copy);
          const lvl = computePcmLevel(copy);
          paintInputLevel(lvl.rms, lvl.peak);
        }
      };
      source.connect(proc);
      proc.connect(silentGain);
      silentGain.connect(ctx.destination);
      procRef.current = proc;
      return 'fallback';
    }

    return 'fallback';
  };

  const handleClick = async (): Promise<void> => {
    if (phaseRef.current === 'recording') {
      void finishRecording();
      return;
    }
    if (phaseRef.current === 'requesting_permission' || phaseRef.current === 'encoding') {
      return;
    }
    if (!engineReady || busy) return;

    const mediaDevices = typeof navigator !== 'undefined' ? navigator.mediaDevices : undefined;
    if (!mediaDevices || typeof mediaDevices.getUserMedia !== 'function') {
      phaseRef.current = 'error';
      dispatch({ type: 'FAIL', notice: t.micUnavailable });
      pushToast(t.micUnavailable, 'err');
      return;
    }

    phaseRef.current = 'requesting_permission';
    dispatch({ type: 'REQUEST_PERMISSION' });

    let stream: MediaStream;
    try {
      stream = await mediaDevices.getUserMedia({ audio: true });
    } catch (e) {
      if (unmountedRef.current) return;
      const name = e instanceof Error ? e.name : '';
      const msg =
        name === 'NotAllowedError' || name === 'PermissionDeniedError'
          ? t.micDenied
          : t.micUnavailable;
      phaseRef.current = 'error';
      dispatch({ type: 'FAIL', notice: msg });
      pushToast(msg, 'err');
      return;
    }

    if (unmountedRef.current) {
      for (const track of stream.getTracks()) track.stop();
      return;
    }

    const AudioCtx = typeof window !== 'undefined' ? window.AudioContext : undefined;
    if (!AudioCtx) {
      for (const track of stream.getTracks()) track.stop();
      phaseRef.current = 'error';
      dispatch({ type: 'FAIL', notice: t.micUnavailable });
      pushToast(t.micUnavailable, 'err');
      return;
    }

    try {
      const ctx = new AudioCtx();
      sampleRateRef.current = ctx.sampleRate || 48000;
      chunksRef.current = [];
      streamRef.current = stream;
      ctxRef.current = ctx;

      if (ctx.state === 'suspended' && typeof ctx.resume === 'function') {
        await ctx.resume().catch(() => undefined);
      }

      const source = ctx.createMediaStreamSource(stream);
      const silentGain = ctx.createGain();
      silentGain.gain.value = 0;

      const mode = await attachCaptureNode(ctx, source, silentGain);
      if (unmountedRef.current) {
        cleanupMedia();
        return;
      }

      setCaptureMode(mode);
      phaseRef.current = 'recording';
      dispatch({ type: 'START_RECORDING', durationS: RECORD_DURATION_S });

      const startedAt = Date.now();
      tickTimerRef.current = setInterval(() => {
        const elapsed = Math.floor((Date.now() - startedAt) / 1000);
        dispatch({ type: 'TICK', remainingS: Math.max(1, RECORD_DURATION_S - elapsed) });
      }, 250);

      stopTimerRef.current = setTimeout(() => {
        void finishRecording();
      }, RECORD_DURATION_S * 1000);
    } catch {
      cleanupMedia();
      phaseRef.current = 'error';
      setCaptureMode('idle');
      dispatch({ type: 'FAIL', notice: t.micUnavailable });
      pushToast(t.micUnavailable, 'err');
    }
  };

  return (
    <div className="mic-test-wrap">
      <button
        type="button"
        className={`sw-mic-btn${recording ? ' recording' : ''}`}
        data-capture-mode={captureMode}
        data-reduced-motion={reducedMotion ? 'true' : 'false'}
        disabled={((!engineReady || busy) && !recording) || requesting || encoding}
        aria-pressed={recording}
        aria-busy={requesting || encoding || undefined}
        aria-label={
          recording
            ? `${t.micRecordingPrefix} ${remainingS}s — ${t.micStopEarly}`
            : requesting
              ? isCkb
                ? 'داواکردنی ڕێگەپێدانی مایکرۆفۆن…'
                : 'Requesting microphone permission…'
              : encoding
                ? isCkb
                  ? 'ئامادەکردنی تۆماری تاقیکردنەوە…'
                  : 'Preparing test recording…'
                : t.micTestBtn
        }
        onClick={() => void handleClick()}
        title={recording ? t.micStopEarly : t.micTestBtn}
      >
        <span className="sw-mic-dot" aria-hidden="true" />
        <span>
          {recording
            ? `${t.micRecordingPrefix} ${remainingS}s`
            : requesting || encoding
              ? '…'
              : t.micTestBtn}
        </span>
        {recording ? (
          <span className="sw-mic-meter" dir="ltr" aria-hidden="true">
            <span ref={levelFillRef} className="sw-mic-meter-fill" data-hot="false" />
          </span>
        ) : null}
      </button>
      {notice ? (
        <span className="sw-mic-notice" role="status">
          {notice}
        </span>
      ) : null}
    </div>
  );
}
