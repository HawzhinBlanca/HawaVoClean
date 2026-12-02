import { useCallback, useEffect, useRef } from 'react';
import { getPlayer, type LiveMeterLevels } from '../audio/player';
import { useI18n } from '../state/i18n';
import { useReducedMotion } from '../state/reducedMotion';
import { useStore } from '../state/store';
import '../styles/meters-simple.css';

const SILENCE_FLOOR_DB = -70;
const BAR_MIN_DB = -60;
const BAR_MAX_DB = 0;
const CLIP_THRESHOLD_DB = -0.5;
const WARN_THRESHOLD_DB = -3.0;
const REDUCED_MOTION_INTERVAL_MS = 250;
const NORMAL_INTERVAL_MS = 50;

export interface LiveMeterProps {
  playing: boolean;
  /** Optional level reader override (primarily for tests). */
  readLevels?: () => LiveMeterLevels;
  /** Optional peak-hold reset callback (primarily for tests). */
  onResetPeak?: () => void;
}

function dbToScale(db: number): number {
  if (!Number.isFinite(db) || db <= BAR_MIN_DB) return 0;
  if (db >= BAR_MAX_DB) return 1;
  return (db - BAR_MIN_DB) / (BAR_MAX_DB - BAR_MIN_DB);
}

function formatDb(db: number): string {
  if (!Number.isFinite(db) || db <= SILENCE_FLOOR_DB + 0.5) return '--.-';
  return db.toFixed(1);
}

/**
 * Compact broadcast-style live K-weighted loudness (Momentary / Short-Term LUFS),
 * True Peak Hold, stereo phase correlation, and real-time Noise Reduction meter.
 * Updates all bar fills exclusively via GPU-composited transforms (scaleX / translateX)
 * and semantic data-* state attributes directly through DOM refs in rAF for zero
 * React re-renders and zero layout thrash during playback.
 */
export function LiveMeter({ playing, readLevels, onResetPeak }: LiveMeterProps) {
  const { locale } = useI18n();
  const isCkb = locale === 'ckb';
  const reducedMotion = useReducedMotion();
  const cleanedActive = useStore(
    (s) => s.abMode === 'cleaned' && (Boolean(s.cleanedPath) || s.previewActive),
  );
  const rafRef = useRef<number | null>(null);
  const lastUpdateRef = useRef<number>(0);
  const peakHoldRef = useRef<number>(SILENCE_FLOOR_DB);
  const lastNrVisibleRef = useRef<boolean | null>(null);
  const lastCorrVisibleRef = useRef<boolean | null>(null);

  const barMRef = useRef<HTMLDivElement | null>(null);
  const barSRef = useRef<HTMLDivElement | null>(null);
  const mValRef = useRef<HTMLSpanElement | null>(null);
  const sValRef = useRef<HTMLSpanElement | null>(null);
  const nrWrapRef = useRef<HTMLSpanElement | null>(null);
  const nrValRef = useRef<HTMLSpanElement | null>(null);
  const corrWrapRef = useRef<HTMLSpanElement | null>(null);
  const corrFillRef = useRef<HTMLSpanElement | null>(null);
  const corrValRef = useRef<HTMLSpanElement | null>(null);
  const peakBtnRef = useRef<HTMLButtonElement | null>(null);

  const sampleNow = useCallback((): LiveMeterLevels => {
    return readLevels ? readLevels() : getPlayer().getLiveMeterLevels();
  }, [readLevels]);

  const paintLevels = useCallback(
    (levels: LiveMeterLevels): void => {
      peakHoldRef.current = levels.truePeakHoldDbfs;
      const momentaryScale = dbToScale(levels.momentaryLufs);
      const shortTermScale = dbToScale(levels.shortTermLufs);
      const isClip = levels.truePeakHoldDbfs >= CLIP_THRESHOLD_DB;
      const isWarn = !isClip && levels.truePeakHoldDbfs >= WARN_THRESHOLD_DB;
      const mTone = isClip ? 'clip' : levels.momentaryLufs >= -12 ? 'warn' : 'ok';

      if (barMRef.current) {
        barMRef.current.style.transform = `scaleX(${momentaryScale.toFixed(4)})`;
        barMRef.current.dataset.tone = mTone;
      }
      if (barSRef.current) {
        barSRef.current.style.transform = `scaleX(${shortTermScale.toFixed(4)})`;
      }
      if (mValRef.current) {
        mValRef.current.textContent = formatDb(levels.momentaryLufs);
      }
      if (sValRef.current) {
        sValRef.current.textContent = formatDb(levels.shortTermLufs);
      }

      if (nrWrapRef.current && nrValRef.current) {
        const nr = levels.nrDb;
        const showNr =
          (cleanedActive || Boolean(readLevels)) &&
          typeof nr === 'number' &&
          Number.isFinite(nr) &&
          nr >= 0.2;
        if (lastNrVisibleRef.current !== showNr) {
          lastNrVisibleRef.current = showNr;
          nrWrapRef.current.dataset.visible = showNr ? 'true' : 'false';
          nrWrapRef.current.style.display = showNr ? 'inline-flex' : 'none';
        }
        if (showNr) {
          nrValRef.current.textContent = `\u2212${nr.toFixed(1)} dB`;
        }
      }

      if (corrWrapRef.current && corrFillRef.current && corrValRef.current) {
        const r = levels.stereoCorrelation;
        const hasCorr = typeof r === 'number' && Number.isFinite(r);
        if (lastCorrVisibleRef.current !== hasCorr) {
          lastCorrVisibleRef.current = hasCorr;
          corrWrapRef.current.dataset.visible = hasCorr ? 'true' : 'false';
          corrWrapRef.current.style.display = hasCorr ? 'inline-flex' : 'none';
        }
        if (hasCorr) {
          const clamped = Math.max(-1, Math.min(1, r));
          const isNeg = clamped < 0;
          const isLow = clamped >= 0 && clamped < 0.35;
          const tone = isNeg ? 'neg' : isLow ? 'warn' : 'ok';
          const mag = Math.abs(clamped) * 0.5;
          const translatePct = isNeg ? 50 - mag * 100 : 50;
          corrFillRef.current.style.transform = `translateX(${translatePct.toFixed(2)}%) scaleX(${mag.toFixed(4)})`;
          corrFillRef.current.dataset.tone = tone;
          corrWrapRef.current.dataset.tone = tone;
          corrValRef.current.textContent = `${clamped >= 0 ? '+' : ''}${clamped.toFixed(2)}`;
        }
      }

      const btn = peakBtnRef.current;
      if (btn) {
        const peakState = isClip ? 'clip' : isWarn ? 'warn' : 'ok';
        btn.className = `live-meter-peak${isClip ? ' clip' : isWarn ? ' warn' : ''}`;
        btn.dataset.state = peakState;
        const dbText = formatDb(levels.truePeakHoldDbfs);
        btn.textContent = isClip ? 'CLIP' : `${dbText} dB`;
        btn.setAttribute(
          'aria-label',
          isCkb
            ? `سفرکردنەوەی لوتکەی دەنگ، ئێستا ${isClip ? 'بڕاوە (CLIP)' : `${dbText} dBFS`}`
            : `Reset peak hold, currently ${isClip ? 'clipping' : `${dbText} dBFS`}`,
        );
      }
    },
    [cleanedActive, isCkb, readLevels],
  );

  useEffect(() => {
    if (!playing) {
      if (rafRef.current !== null) {
        window.cancelAnimationFrame(rafRef.current);
        rafRef.current = null;
      }
      // Drop live momentary bar to floor on stop while preserving latched peak hold.
      paintLevels({
        momentaryLufs: SILENCE_FLOOR_DB,
        shortTermLufs: SILENCE_FLOOR_DB,
        peakDbfs: SILENCE_FLOOR_DB,
        truePeakHoldDbfs: peakHoldRef.current,
        nrDb: null,
        stereoCorrelation: null,
      });
      return;
    }

    let cancelled = false;
    const intervalMs = reducedMotion ? REDUCED_MOTION_INTERVAL_MS : NORMAL_INTERVAL_MS;
    lastUpdateRef.current = 0;

    const tick = (ts: number): void => {
      rafRef.current = null;
      if (cancelled) return;
      if (lastUpdateRef.current === 0 || ts - lastUpdateRef.current >= intervalMs) {
        lastUpdateRef.current = ts;
        paintLevels(sampleNow());
      }
      if (!cancelled) {
        rafRef.current = window.requestAnimationFrame(tick);
      }
    };

    rafRef.current = window.requestAnimationFrame(tick);
    return () => {
      cancelled = true;
      if (rafRef.current !== null) {
        window.cancelAnimationFrame(rafRef.current);
        rafRef.current = null;
      }
    };
  }, [playing, reducedMotion, sampleNow, paintLevels]);

  const handleResetPeak = (): void => {
    if (onResetPeak) {
      onResetPeak();
    } else {
      getPlayer().resetPeakHold();
    }
    peakHoldRef.current = SILENCE_FLOOR_DB;
    const btn = peakBtnRef.current;
    if (btn) {
      btn.className = 'live-meter-peak';
      btn.dataset.state = 'ok';
      btn.textContent = '--.- dB';
      btn.setAttribute(
        'aria-label',
        isCkb
          ? 'سفرکردنەوەی لوتکەی دەنگ، ئێستا --.- dBFS'
          : 'Reset peak hold, currently --.- dBFS',
      );
    }
  };

  return (
    <div
      className="live-meter"
      role="group"
      aria-label={isCkb ? 'پێوەری بەرزی و لوتکەی دەنگی ڕاستەوخۆ' : 'Live loudness and peak meter'}
      data-reduced-motion={reducedMotion ? 'true' : 'false'}
    >
      <div className="live-meter-bars" dir="ltr" aria-hidden="true">
        <div ref={barMRef} className="live-meter-bar-m" data-tone="ok" />
        <div ref={barSRef} className="live-meter-bar-s" />
      </div>
      <span
        className="live-meter-readout"
        dir="ltr"
        title={
          isCkb
            ? 'پێوەری LUFS ی خولەکی (400 ms) و کورتخایەن (3 s) بە ستانداردی ITU-R BS.1770'
            : 'ITU-R BS.1770 K-weighted Momentary (400 ms) and Short-Term (3 s) LUFS'
        }
      >
        <span className="live-meter-axis">M</span> <span ref={mValRef}>--.-</span>{' '}
        <span className="live-meter-axis">S</span> <span ref={sValRef}>--.-</span>
      </span>
      <span
        ref={nrWrapRef}
        className="live-meter-nr"
        dir="ltr"
        data-visible="false"
        title={
          isCkb
            ? 'کەمکردنەوەی ژاوەژاوی ڕاستەوخۆ (dB لابراو بەراورد بە سەرەکی)'
            : 'Real-time noise reduction (dB removed compared to Original)'
        }
      >
        <span>NR</span>
        <span ref={nrValRef}>−0.0 dB</span>
      </span>
      <span
        ref={corrWrapRef}
        className="live-meter-corr"
        dir="ltr"
        data-visible="false"
        data-tone="ok"
        title={
          isCkb
            ? 'هاوئاهەنگی فەیزی ستێریۆ (−1 دژەفەیز · 0 فراوان · +1 هاوڕێکی مۆنۆ)'
            : 'Broadcast stereo phase correlation (−1 out-of-phase · 0 wide · +1 mono coherent)'
        }
      >
        <span className="live-meter-corr-glyph" aria-hidden="true">
          Φ
        </span>
        <span className="live-meter-corr-track" aria-hidden="true">
          <span className="live-meter-corr-center" />
          <span ref={corrFillRef} className="live-meter-corr-fill" data-tone="ok" />
        </span>
        <span ref={corrValRef}>+1.00</span>
      </span>
      <button
        ref={peakBtnRef}
        type="button"
        className="live-meter-peak"
        data-state="ok"
        dir="ltr"
        onClick={handleResetPeak}
        aria-label={
          isCkb
            ? 'سفرکردنەوەی لوتکەی دەنگ، ئێستا --.- dBFS'
            : 'Reset peak hold, currently --.- dBFS'
        }
        title={
          isCkb
            ? 'لوتکەی ڕاستەقینەی دەنگ (dBFS) — کرتە بکە بۆ سفرکردنەوە'
            : 'True peak hold (dBFS) — click to reset'
        }
      >
        --.- dB
      </button>
    </div>
  );
}
