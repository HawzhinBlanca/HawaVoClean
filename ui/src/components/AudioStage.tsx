import { useCallback, useEffect, useId, useRef, useState, type CSSProperties } from 'react';
import { getPlayer } from '../audio/player';
import {
  MAX_FREQ_HZ,
  MIN_FREQ_HZ,
  SPECTRAL_SELECTION_EVENT,
  type SpectralSelection,
} from '../render/stftSpectrogram';
import { waveView } from '../render/viewWindow';
import { applySpectralBoxRepair, playSelection } from '../state/actions';
import { useI18n } from '../state/i18n';
import { jobInFlight, useStore } from '../state/store';
import '../styles/spectrum-pro.css';
import { FloatingPopover } from './controls/FloatingPopover';
import { SpectrogramDisplay } from './SpectrogramDisplay';
import { WaveformDisplay } from './WaveformDisplay';

function computeBandpassFromBox(box: SpectralSelection): { centerHz: number; q: number } {
  const fLow = Math.max(MIN_FREQ_HZ, box.fLowHz);
  const fHigh = Math.max(fLow + 1, box.fHighHz);
  const centerHz = Math.min(18000, Math.max(20, Math.sqrt(fLow * fHigh)));
  const bw = Math.max(10, fHigh - fLow);
  const q = Math.round(Math.min(12.0, Math.max(1.0, centerHz / bw)) * 10) / 10;
  return { centerHz, q };
}

function roundTime(v: number): string {
  return Number.isFinite(v) ? v.toFixed(2) : '0.00';
}

function roundHz(v: number): string {
  return Number.isFinite(v) ? String(Math.round(v)) : '0';
}

export function AudioStage() {
  const { t, locale } = useI18n();
  const isCkb = locale === 'ckb';
  const baseId = useId();

  const stageBlend = useStore((s) => s.stageBlend);
  const setStageBlend = useStore((s) => s.setStageBlend);
  const spectralSelection = useStore((s) => s.spectralSelection);
  const setSpectralSelection = useStore((s) => s.setSpectralSelection);
  const selectionRange = useStore((s) => s.selectionRange);
  const original = useStore((s) => s.original);
  const setAssistantDrawerOpen = useStore((s) => s.setAssistantDrawerOpen);
  const pushToast = useStore((s) => s.pushToast);
  const hasSource = useStore((s) => Boolean(s.source && s.original));
  const engineReady = useStore((s) => s.engineStatus === 'ready');
  const busy = useStore((s) => jobInFlight(s.job) || s.analyzing);

  const [repairing, setRepairing] = useState(false);
  const [numericEditorOpen, setNumericEditorOpen] = useState(false);
  const [auditioningBand, setAuditioningBand] = useState(false);
  const [rangeError, setRangeError] = useState<string | null>(null);

  const [draftStart, setDraftStart] = useState('0.00');
  const [draftEnd, setDraftEnd] = useState('2.00');
  const [draftLow, setDraftLow] = useState('300');
  const [draftHigh, setDraftHigh] = useState('2400');

  const startInputRef = useRef<HTMLInputElement | null>(null);
  const prevLoopRef = useRef<{ enabled: boolean; range: [number, number] | null } | null>(null);
  const auditionActiveRef = useRef(false);

  const clipDuration = Math.max(0.1, original?.duration_s ?? (waveView.duration > 0 ? waveView.duration : 10));
  const nyquistHz = Math.min(
    MAX_FREQ_HZ,
    Math.max(MIN_FREQ_HZ + 100, Math.round((original?.sample_rate ?? 48000) / 2)),
  );

  const blendPct = Math.round(stageBlend * 100);
  const canRepair = hasSource && engineReady && !busy && !repairing && Boolean(spectralSelection);
  const hasSelection = Boolean(selectionRange && selectionRange.end > selectionRange.start);

  const stopBandAudition = useCallback((pausePlayback = false): void => {
    const wasAuditioning = auditionActiveRef.current;
    auditionActiveRef.current = false;
    setAuditioningBand(false);
    if (!wasAuditioning) return;
    const player = getPlayer();
    player.setBandSolo?.(false);
    const prev = prevLoopRef.current;
    prevLoopRef.current = null;
    if (prev) {
      player.setLoopRange?.(prev.range);
      player.setLoopEnabled?.(prev.enabled);
    }
    if (pausePlayback) {
      player.pause?.();
    }
  }, []);

  // Always clean up band solo on unmount.
  useEffect(() => {
    return () => {
      stopBandAudition(false);
    };
  }, [stopBandAudition]);

  // Sync numeric drafts with spectralSelection changes and clean up audition if selection clears.
  useEffect(() => {
    if (!spectralSelection) {
      setNumericEditorOpen(false);
      setRangeError(null);
      if (auditionActiveRef.current) {
        stopBandAudition(true);
      }
      return;
    }
    setDraftStart(roundTime(spectralSelection.startS));
    setDraftEnd(roundTime(spectralSelection.endS));
    setDraftLow(roundHz(spectralSelection.fLowHz));
    setDraftHigh(roundHz(spectralSelection.fHighHz));
    setRangeError(null);

    if (auditionActiveRef.current) {
      const player = getPlayer();
      const { centerHz, q } = computeBandpassFromBox(spectralSelection);
      player.setBandSolo?.(true, centerHz, q);
      player.setLoopRange?.([spectralSelection.startS, spectralSelection.endS]);
    }
  }, [spectralSelection, stopBandAudition]);

  const publishSelection = (next: SpectralSelection | null): void => {
    setSpectralSelection(next);
    if (typeof window !== 'undefined') {
      window.dispatchEvent(
        new CustomEvent<SpectralSelection | null>(SPECTRAL_SELECTION_EVENT, {
          detail: next,
          bubbles: true,
        }),
      );
    }
  };

  const handleToggleAuditionBand = (): void => {
    if (!spectralSelection || !hasSource) return;
    if (auditionActiveRef.current) {
      stopBandAudition(true);
      return;
    }
    const player = getPlayer();
    const snap = typeof player.snapshot === 'function' ? player.snapshot() : null;
    prevLoopRef.current = {
      enabled: Boolean(snap?.loopEnabled),
      range: snap?.loopRange ? [snap.loopRange[0], snap.loopRange[1]] : null,
    };
    const { centerHz, q } = computeBandpassFromBox(spectralSelection);
    auditionActiveRef.current = true;
    setAuditioningBand(true);
    player.setBandSolo?.(true, centerHz, q);
    player.setLoopRange?.([spectralSelection.startS, spectralSelection.endS]);
    player.setLoopEnabled?.(true);
    player.seek?.(spectralSelection.startS);
    void player.play?.();
  };

  const handleClosePopover = useCallback((): void => {
    stopBandAudition(true);
    setNumericEditorOpen(false);
    setRangeError(null);
    publishSelection(null);
  }, [stopBandAudition]);

  const openNumericRangeEntry = (): void => {
    if (!hasSource) return;
    if (numericEditorOpen && spectralSelection) {
      setNumericEditorOpen(false);
      return;
    }
    if (!spectralSelection) {
      const startS = selectionRange && selectionRange.end > selectionRange.start ? selectionRange.start : 0;
      const endS =
        selectionRange && selectionRange.end > selectionRange.start
          ? selectionRange.end
          : Math.min(clipDuration, Math.max(0.25, Math.min(2.0, clipDuration)));
      const initialBox: SpectralSelection = {
        startS,
        endS: endS > startS ? endS : clipDuration,
        fLowHz: 300,
        fHighHz: Math.min(nyquistHz, 2400),
      };
      publishSelection(initialBox);
    }
    setNumericEditorOpen(true);
    window.setTimeout(() => {
      startInputRef.current?.focus();
    }, 0);
  };

  const applyDraftBox = (nextStart: string, nextEnd: string, nextLow: string, nextHigh: string): void => {
    const s = Number(nextStart);
    const e = Number(nextEnd);
    const lo = Number(nextLow);
    const hi = Number(nextHigh);
    if (!Number.isFinite(s) || !Number.isFinite(e) || !Number.isFinite(lo) || !Number.isFinite(hi)) {
      setRangeError(isCkb ? 'تکایە ژمارەی دروست بنووسە' : 'Enter valid numeric values');
      return;
    }
    const clampedS = Math.max(0, Math.min(clipDuration, s));
    const clampedE = Math.max(0, Math.min(clipDuration, e));
    const clampedLo = Math.max(MIN_FREQ_HZ, Math.min(nyquistHz, lo));
    const clampedHi = Math.max(MIN_FREQ_HZ, Math.min(nyquistHz, hi));

    if (!(clampedE > clampedS)) {
      setRangeError(isCkb ? 'کاتی کۆتایی دەبێت لە دەستپێک گەورەتر بێت' : 'End time must be greater than Start time');
      return;
    }
    if (!(clampedHi > clampedLo)) {
      setRangeError(isCkb ? 'فریکوێنسی بەرز دەبێت لە نزم گەورەتر بێت' : 'High frequency must be greater than Low frequency');
      return;
    }
    setRangeError(null);
    publishSelection({
      startS: clampedS,
      endS: clampedE,
      fLowHz: clampedLo,
      fHighHz: clampedHi,
    });
  };

  const zoomBy = (factor: number): void => {
    const v = waveView.view;
    const pivot = v.start + (v.end - v.start) / 2;
    waveView.zoomAt(pivot, factor);
  };

  const resetZoom = (): void => {
    const dur = waveView.duration;
    if (dur > 0) waveView.set(0, dur);
  };

  const zoomToSelection = (): void => {
    if (!selectionRange || selectionRange.end <= selectionRange.start) return;
    const pad = Math.max(0.15, (selectionRange.end - selectionRange.start) * 0.12);
    waveView.set(Math.max(0, selectionRange.start - pad), selectionRange.end + pad);
  };

  const handleQuickRepair = async (db: number): Promise<void> => {
    if (!canRepair || !spectralSelection) return;
    // Always release solo bandpass before committing so the engineer hears full-band cleaned result.
    stopBandAudition(false);
    setRepairing(true);
    try {
      const res = await applySpectralBoxRepair(db);
      if (res) {
        const lo = Math.round(res.fLowHz);
        const hi = Math.round(res.fHighHz);
        const atten = Math.round(res.attenuationDb);
        pushToast(
          isCkb
            ? `${lo}–${hi} Hz بە ڕێژەی ${atten} dB کەمکرایەوە`
            : `Attenuated ${lo}–${hi} Hz by ${atten} dB`,
          'ok',
        );
      }
    } finally {
      setRepairing(false);
    }
  };

  const blendMode = stageBlend >= 0.99 ? 'full' : stageBlend > 0 ? 'blend' : 'wave';
  // Smooth RX-12 continuous alpha crossfade on one shared full-height stage
  const waveOpacity = stageBlend >= 0.99 ? 0 : Math.max(0.16, 1 - stageBlend * 0.78);
  const specOpacity = stageBlend;
  const specInteractive = stageBlend >= 0.35;

  const stackStyle = {
    '--stage-blend': String(stageBlend),
    '--as-wave-opacity': String(waveOpacity),
    '--as-spec-opacity': String(specOpacity),
  } as CSSProperties;

  const startId = `${baseId}-start`;
  const endId = `${baseId}-end`;
  const lowId = `${baseId}-low`;
  const highId = `${baseId}-high`;

  return (
    <div
      className="as-stack"
      data-blended={blendMode}
      data-spec-active={specInteractive ? 'true' : 'false'}
      style={stackStyle}
    >
      {hasSource ? (
        <div
          className="audio-stage-bar"
          role="toolbar"
          aria-label={isCkb ? 'پیشاندانی سەکۆی دەنگ' : 'Audio stage view'}
        >
          <div className="as-blend-wrap">
            <span>{t.waveformLabel}</span>
            <input
              type="range"
              className="as-blend-slider"
              min={0}
              max={100}
              step={5}
              value={blendPct}
              aria-label={isCkb ? 'تێکەڵکردنی شەپۆلی دەنگ و سپێکترۆگرام' : 'Waveform to Spectrogram blend'}
              aria-valuetext={isCkb ? `${blendPct}% سپێکترۆگرام` : `${blendPct}% spectrogram`}
              onChange={(e) => setStageBlend(Number(e.target.value) / 100)}
            />
            <span>{t.spectrogramLabel}</span>
            <span className="mono as-blend-pct" dir="ltr">
              {blendPct}%
            </span>
          </div>
          <div className="as-zoom-tools" role="group" aria-label={isCkb ? 'کۆنترۆڵی گەورەکردن' : 'Timeline zoom controls'}>
            <button
              type="button"
              className="as-tool-btn"
              onClick={() => zoomBy(0.5)}
              aria-label={isCkb ? 'بچووککردنەوە' : 'Zoom out'}
              title={isCkb ? 'بچووککردنەوە' : 'Zoom out'}
            >
              −
            </button>
            <button
              type="button"
              className="as-tool-btn"
              onClick={() => zoomBy(2.0)}
              aria-label={isCkb ? 'گەورەکردن' : 'Zoom in'}
              title={isCkb ? 'گەورەکردن' : 'Zoom in'}
            >
              +
            </button>
            <button
              type="button"
              className="as-tool-btn"
              onClick={resetZoom}
              title={isCkb ? 'پیشاندانی هەموو تۆمار' : 'Reset zoom to full clip'}
            >
              {isCkb ? 'هەمووی' : 'Fit'}
            </button>
            <button
              type="button"
              className="as-tool-btn accent"
              data-testid="as-numeric-range-btn"
              aria-expanded={numericEditorOpen && Boolean(spectralSelection)}
              aria-controls="as-numeric-range-panel"
              onClick={openNumericRangeEntry}
              title={
                isCkb
                  ? 'دیاریکردنی سندوقی سپێکترۆگرام بە ژمارە (کیبۆرد)'
                  : 'Define or adjust 2D spectral box by keyboard numeric coordinates'
              }
            >
              {isCkb ? 'مەودای ژمارەیی' : 'Numeric Range'}
            </button>
            {hasSelection ? (
              <>
                <button
                  type="button"
                  className="as-tool-btn accent"
                  onClick={zoomToSelection}
                  title={isCkb ? 'گەورەکردنی بەشە هەڵبژێردراوەکە' : 'Zoom to selected region'}
                >
                  {isCkb ? 'بەش' : 'Zoom Sel'}
                </button>
                <button
                  type="button"
                  className="as-tool-btn accent"
                  onClick={() => playSelection(true)}
                  title={isCkb ? 'دووبارە لێدانی بەشە هەڵبژێردراوەکە' : 'Loop play selected region'}
                >
                  {isCkb ? 'دووبارەی بەش' : 'Loop Sel'}
                </button>
              </>
            ) : null}
          </div>
        </div>
      ) : null}

      <div className="as-stage-viewport">
        <div className="as-wave-layer">
          <WaveformDisplay />
        </div>

        {stageBlend > 0 && hasSource ? (
          <div className="as-spec-layer">
            <SpectrogramDisplay embedded onRequestHide={() => setStageBlend(0)} />
          </div>
        ) : null}

        <FloatingPopover
          id="as-spectral-repair-popover"
          open={Boolean(hasSource && spectralSelection)}
          onClose={handleClosePopover}
          ariaLabel={isCkb ? 'کردارەکانی چاککردنەوەی سندوقی سپێکترۆگرام' : 'Spectral box repair actions'}
          className="as-repair-popover"
        >
          {spectralSelection ? (
            <>
              <div className="as-repair-popover-row">
                <span className="mono as-repair-freq" dir="ltr">
                  {Math.round(spectralSelection.fLowHz)}–{Math.round(spectralSelection.fHighHz)} Hz
                </span>
                <button
                  type="button"
                  className="sr-btn as-audition-btn"
                  data-testid="as-audition-band-btn"
                  aria-pressed={auditioningBand}
                  disabled={!hasSource || repairing}
                  onClick={handleToggleAuditionBand}
                  title={
                    isCkb
                      ? 'گوێگرتنی دووبارە لەم باندە فریکوێنسییە پێش کەمکردنەوە'
                      : 'Loop this time range through a bandpass filter to hear the isolated noise before attenuating'
                  }
                >
                  <span className="as-audition-dot" aria-hidden="true" />
                  <span>{isCkb ? 'گوێگرتن لە باند' : 'Audition Band'}</span>
                </button>
                <button
                  type="button"
                  className="sr-btn sr-btn-primary"
                  disabled={!canRepair}
                  onClick={() => void handleQuickRepair(24)}
                >
                  {repairing ? t.attenuating : t.attenuate24}
                </button>
                <button
                  type="button"
                  className="sr-btn"
                  disabled={!canRepair}
                  onClick={() => void handleQuickRepair(12)}
                >
                  {t.attenuate12}
                </button>
                <button
                  type="button"
                  className="sr-btn"
                  aria-expanded={numericEditorOpen}
                  aria-controls="as-numeric-range-panel"
                  onClick={() => setNumericEditorOpen((prev) => !prev)}
                >
                  {isCkb ? 'مەودای ژمارەیی' : 'Numeric Range'}
                </button>
                <button
                  type="button"
                  className="sr-btn"
                  onClick={() => setAssistantDrawerOpen(true)}
                >
                  {t.askAi}
                </button>
                <button
                  type="button"
                  className="sr-btn"
                  onClick={handleClosePopover}
                >
                  {t.clear}
                </button>
              </div>

              {numericEditorOpen ? (
                <div
                  id="as-numeric-range-panel"
                  className="as-numeric-form"
                  role="group"
                  aria-label={isCkb ? 'پۆوتانەکانی سندوقی سپێکترۆگرام' : 'Spectral box numeric coordinates'}
                >
                  <div className="as-numeric-field">
                    <label htmlFor={startId} className="as-numeric-label">
                      {isCkb ? 'دەستپێک (چرکە)' : 'Start (s)'}
                    </label>
                    <input
                      ref={startInputRef}
                      id={startId}
                      type="number"
                      className="as-numeric-input"
                      dir="ltr"
                      min={0}
                      max={Number(clipDuration.toFixed(2))}
                      step={0.05}
                      value={draftStart}
                      onChange={(e) => {
                        const v = e.target.value;
                        setDraftStart(v);
                        applyDraftBox(v, draftEnd, draftLow, draftHigh);
                      }}
                    />
                  </div>
                  <div className="as-numeric-field">
                    <label htmlFor={endId} className="as-numeric-label">
                      {isCkb ? 'کۆتایی (چرکە)' : 'End (s)'}
                    </label>
                    <input
                      id={endId}
                      type="number"
                      className="as-numeric-input"
                      dir="ltr"
                      min={0}
                      max={Number(clipDuration.toFixed(2))}
                      step={0.05}
                      value={draftEnd}
                      onChange={(e) => {
                        const v = e.target.value;
                        setDraftEnd(v);
                        applyDraftBox(draftStart, v, draftLow, draftHigh);
                      }}
                    />
                  </div>
                  <div className="as-numeric-field">
                    <label htmlFor={lowId} className="as-numeric-label">
                      {isCkb ? 'نزم (Hz)' : 'Low (Hz)'}
                    </label>
                    <input
                      id={lowId}
                      type="number"
                      className="as-numeric-input"
                      dir="ltr"
                      min={MIN_FREQ_HZ}
                      max={nyquistHz}
                      step={10}
                      value={draftLow}
                      onChange={(e) => {
                        const v = e.target.value;
                        setDraftLow(v);
                        applyDraftBox(draftStart, draftEnd, v, draftHigh);
                      }}
                    />
                  </div>
                  <div className="as-numeric-field">
                    <label htmlFor={highId} className="as-numeric-label">
                      {isCkb ? 'بەرز (Hz)' : 'High (Hz)'}
                    </label>
                    <input
                      id={highId}
                      type="number"
                      className="as-numeric-input"
                      dir="ltr"
                      min={MIN_FREQ_HZ}
                      max={nyquistHz}
                      step={10}
                      value={draftHigh}
                      onChange={(e) => {
                        const v = e.target.value;
                        setDraftHigh(v);
                        applyDraftBox(draftStart, draftEnd, draftLow, v);
                      }}
                    />
                  </div>
                  {rangeError ? (
                    <div className="as-numeric-error" role="alert">
                      {rangeError}
                    </div>
                  ) : null}
                </div>
              ) : null}
            </>
          ) : null}
        </FloatingPopover>
      </div>
    </div>
  );
}
