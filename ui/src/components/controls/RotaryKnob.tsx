import {
  useEffect,
  useId,
  useRef,
  useState,
  type ChangeEvent,
  type KeyboardEvent as ReactKeyboardEvent,
  type MouseEvent as ReactMouseEvent,
  type PointerEvent as ReactPointerEvent,
  type WheelEvent as ReactWheelEvent,
} from 'react';
import { getPlayer } from '../../audio/player';
import { useI18n } from '../../state/i18n';
import { useReducedMotion } from '../../state/reducedMotion';
import '../../styles/spectrum-pro.css';

export type KnobAccent = 'cyan' | 'amber' | 'coral' | 'emerald';
export type KnobSize = 'hero' | 'md' | 'sm';

export interface RotaryKnobProps {
  label: string;
  value: number;
  min: number;
  max: number;
  step?: number;
  defaultValue?: number;
  onChange: (next: number) => void;
  formatValue?: (v: number) => string;
  subLabel?: string;
  hint?: string;
  accent?: KnobAccent;
  size?: KnobSize;
  disabled?: boolean;
  audioReactive?: boolean;
  playing?: boolean;
  ariaLabel?: string;
  readoutTestId?: string;
  inputId?: string;
}

const SIZE_PX: Record<KnobSize, number> = {
  hero: 122,
  md: 70,
  sm: 52,
};

const SWEEP_DEG = 270;
const START_DEG = -135;
const TICK_COUNT = 29;

function clamp(v: number, lo: number, hi: number): number {
  if (!Number.isFinite(v)) return lo;
  return Math.min(hi, Math.max(lo, v));
}

function quantize(v: number, min: number, max: number, step: number): number {
  const c = clamp(v, min, max);
  if (!(step > 0)) return c;
  const snapped = min + Math.round((c - min) / step) * step;
  const decimals = step < 1 ? Math.min(4, String(step).split('.')[1]?.length ?? 2) : 0;
  return clamp(Number(snapped.toFixed(decimals)), min, max);
}

/** Normalize Western, Arabic-Indic, and Eastern Arabic-Indic digits + minus signs. */
function normalizeDigits(raw: string): string {
  return raw
    .replace(/[−–—]/g, '-')
    .replace(/[٠-٩]/g, (ch) => String(ch.charCodeAt(0) - 0x0660))
    .replace(/[۰-۹]/g, (ch) => String(ch.charCodeAt(0) - 0x06f0))
    .replace(/[٫،]/g, '.');
}

/** Parse DAW-style numeric entry such as `85`, `85 Hz`, `72%`, `-36 dB`, `1.2 kHz`. */
export function parseKnobNumericInput(raw: string, max: number): number | null {
  const norm = normalizeDigits(raw).trim();
  if (!norm) return null;
  const match = norm.match(/([+-]?(?:\d+\.?\d*|\.\d+))\s*(khz|k\b)?/i);
  if (!match || !match[1]) return null;
  const base = Number(match[1]);
  if (!Number.isFinite(base)) return null;
  const isKilo = Boolean(match[2]) && max >= 500;
  return isKilo ? base * 1000 : base;
}

function polarToCartesian(cx: number, cy: number, r: number, degFromTop: number): { x: number; y: number } {
  const rad = ((degFromTop - 90) * Math.PI) / 180;
  return { x: cx + r * Math.cos(rad), y: cy + r * Math.sin(rad) };
}

function describeArc(cx: number, cy: number, r: number, startDeg: number, endDeg: number): string {
  const s = polarToCartesian(cx, cy, r, startDeg);
  const e = polarToCartesian(cx, cy, r, endDeg);
  const largeArc = Math.abs(endDeg - startDeg) > 180 ? 1 : 0;
  return `M ${s.x.toFixed(2)} ${s.y.toFixed(2)} A ${r.toFixed(2)} ${r.toFixed(2)} 0 ${largeArc} 1 ${e.x.toFixed(2)} ${e.y.toFixed(2)}`;
}

const PRECOMPUTED_TICKS = Array.from({ length: TICK_COUNT }, (_, i) => {
  const frac = i / (TICK_COUNT - 1);
  const deg = START_DEG + frac * SWEEP_DEG;
  const isMajor = i % 7 === 0;
  return { i, frac, deg, isMajor };
});

export function RotaryKnob({
  label,
  value,
  min,
  max,
  step = 1,
  defaultValue,
  onChange,
  formatValue,
  subLabel,
  hint,
  accent = 'cyan',
  size = 'md',
  disabled = false,
  audioReactive = false,
  playing = false,
  ariaLabel,
  readoutTestId,
  inputId,
}: RotaryKnobProps) {
  const { locale } = useI18n();
  const isCkb = locale === 'ckb';
  const autoId = useId();
  const id = inputId ?? autoId;
  const safeUid = autoId.replace(/[^a-zA-Z0-9_-]/g, '');
  const capGradId = `hawa-kcap-${safeUid}`;
  const rimGradId = `hawa-krim-${safeUid}`;
  const reduced = useReducedMotion() === true;

  const [dragging, setDragging] = useState(false);
  const [fineMode, setFineMode] = useState(false);
  const [editing, setEditing] = useState(false);
  const [draft, setDraft] = useState('');

  const dragRef = useRef<{ pointerId: number; startY: number; startVal: number } | null>(null);
  const altResetHandledRef = useRef(false);
  const cancelEditRef = useRef(false);
  const reactiveRef = useRef<SVGCircleElement | null>(null);
  const srInputRef = useRef<HTMLInputElement | null>(null);
  const inlineInputRef = useRef<HTMLInputElement | null>(null);

  const safeVal = clamp(value, min, max);
  const ratio = max > min ? (safeVal - min) / (max - min) : 0;
  const px = SIZE_PX[size];
  const vb = 120;
  const cx = 60;
  const cy = 60;
  const tickR0 = 51.5;
  const tickR1Major = 56.5;
  const tickR1Minor = 54.5;
  const trackR = 44;
  const capR = size === 'hero' ? 35 : 33;
  const strokeW = size === 'hero' ? 5.2 : 5.6;

  const trackPath = describeArc(cx, cy, trackR, START_DEG, START_DEG + SWEEP_DEG);
  const arcLen = (2 * Math.PI * trackR * SWEEP_DEG) / 360;
  const dashOffset = arcLen * (1 - ratio);
  const angleDeg = START_DEG + ratio * SWEEP_DEG;
  const tipPos = polarToCartesian(cx, cy, trackR, angleDeg);
  const notchInner = polarToCartesian(cx, cy, capR - 8, angleDeg);
  const notchOuter = polarToCartesian(cx, cy, capR - 2.5, angleDeg);

  const displayText = formatValue ? formatValue(safeVal) : String(safeVal);

  // Focus & select inline numeric editor as soon as it mounts.
  useEffect(() => {
    if (!editing) return;
    const el = inlineInputRef.current;
    if (el) {
      el.focus();
      el.select();
    }
  }, [editing]);

  // Cancel editing if knob becomes disabled.
  useEffect(() => {
    if (disabled && editing) {
      cancelEditRef.current = true;
      setEditing(false);
    }
  }, [disabled, editing]);

  // Live audio-reactive luminous halo driven directly on DOM (zero React re-renders per frame).
  useEffect(() => {
    const ring = reactiveRef.current;
    if (!audioReactive || !playing || reduced || !ring) {
      if (ring) {
        ring.style.opacity = '0';
        ring.style.transform = 'scale(1)';
      }
      return;
    }
    let analyser: AnalyserNode | null = getPlayer().getAnalyser();
    let buf: Float32Array<ArrayBuffer> | null = analyser
      ? new Float32Array(Math.min(analyser.fftSize || 1024, 2048))
      : null;
    let raf = 0;
    let smoothRms = 0;
    const tick = (): void => {
      if (!analyser) {
        analyser = getPlayer().getAnalyser();
        if (analyser) {
          buf = new Float32Array(Math.min(analyser.fftSize || 1024, 2048));
        }
      }
      if (analyser && buf && typeof analyser.getFloatTimeDomainData === 'function') {
        analyser.getFloatTimeDomainData(buf);
        let sum = 0;
        for (let i = 0; i < buf.length; i++) {
          const s = buf[i] ?? 0;
          sum += s * s;
        }
        const rms = Math.sqrt(sum / Math.max(1, buf.length));
        const level = Math.min(1, rms * 4.2);
        smoothRms = smoothRms * 0.75 + level * 0.25;
        ring.style.opacity = (0.18 + smoothRms * 0.62).toFixed(3);
        ring.style.transform = `scale(${(1 + smoothRms * 0.085).toFixed(3)})`;
      }
      raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
    return () => {
      cancelAnimationFrame(raf);
      ring.style.opacity = '0';
      ring.style.transform = 'scale(1)';
    };
  }, [audioReactive, playing, reduced]);

  const resetToDefault = (): void => {
    if (disabled || defaultValue === undefined) return;
    const reset = quantize(defaultValue, min, max, step);
    if (reset !== safeVal) onChange(reset);
  };

  const openInlineEditor = (): void => {
    if (disabled) return;
    dragRef.current = null;
    setDragging(false);
    setFineMode(false);
    cancelEditRef.current = false;
    setDraft(String(safeVal));
    setEditing(true);
  };

  const commitInlineEditor = (returnFocus = false): void => {
    if (cancelEditRef.current) {
      cancelEditRef.current = false;
      setEditing(false);
      return;
    }
    const parsed = parseKnobNumericInput(draft, max);
    if (parsed !== null) {
      const next = quantize(parsed, min, max, step);
      if (next !== safeVal) onChange(next);
    }
    setEditing(false);
    if (returnFocus) {
      srInputRef.current?.focus();
    }
  };

  const cancelInlineEditor = (): void => {
    cancelEditRef.current = true;
    setEditing(false);
    srInputRef.current?.focus();
  };

  const handlePointerDown = (e: ReactPointerEvent<HTMLDivElement>): void => {
    if (disabled || editing || e.button !== 0) return;
    if (e.altKey) {
      e.preventDefault();
      altResetHandledRef.current = true;
      resetToDefault();
      return;
    }
    altResetHandledRef.current = false;
    e.preventDefault();
    e.currentTarget.setPointerCapture?.(e.pointerId);
    dragRef.current = { pointerId: e.pointerId, startY: e.clientY, startVal: safeVal };
    setDragging(true);
    setFineMode(e.shiftKey);
  };

  const handleClick = (e: ReactMouseEvent<HTMLDivElement>): void => {
    if (disabled || editing) return;
    if (e.altKey) {
      e.preventDefault();
      if (altResetHandledRef.current) {
        altResetHandledRef.current = false;
        return;
      }
      resetToDefault();
    }
  };

  const handlePointerMove = (e: ReactPointerEvent<HTMLDivElement>): void => {
    const drag = dragRef.current;
    if (!drag || drag.pointerId !== e.pointerId || disabled) return;
    setFineMode(e.shiftKey);
    const dy = drag.startY - e.clientY;
    const sensitivityPx = e.shiftKey ? 1200 : 160;
    const next = quantize(drag.startVal + (dy / sensitivityPx) * (max - min), min, max, step);
    if (next !== safeVal) onChange(next);
  };

  const finishDrag = (e: ReactPointerEvent<HTMLDivElement>): void => {
    const drag = dragRef.current;
    if (!drag || drag.pointerId !== e.pointerId) return;
    dragRef.current = null;
    setDragging(false);
    setFineMode(false);
    try {
      e.currentTarget.releasePointerCapture?.(e.pointerId);
    } catch {
      // ignore if already released
    }
  };

  const handleWheel = (e: ReactWheelEvent<HTMLDivElement>): void => {
    if (disabled || editing) return;
    e.preventDefault();
    const dir = e.deltaY < 0 ? 1 : -1;
    const mult = e.shiftKey ? 1 : Math.max(1, Math.round((max - min) / (step * 25)));
    const next = quantize(safeVal + dir * step * mult, min, max, step);
    if (next !== safeVal) onChange(next);
  };

  const handleDoubleClick = (e: ReactMouseEvent<HTMLDivElement>): void => {
    if (disabled || editing) return;
    e.preventDefault();
    openInlineEditor();
  };

  const handleInputChange = (e: ChangeEvent<HTMLInputElement>): void => {
    if (disabled) return;
    const parsed = Number(e.target.value);
    if (!Number.isFinite(parsed)) return;
    onChange(quantize(parsed, min, max, step));
  };

  const handleRangeKeyDown = (e: ReactKeyboardEvent<HTMLInputElement>): void => {
    if (disabled) return;
    if ((e.key === 'Backspace' || e.key === 'Delete') && defaultValue !== undefined) {
      e.preventDefault();
      resetToDefault();
    } else if (e.key === 'Enter') {
      e.preventDefault();
      openInlineEditor();
    }
  };

  const handleInlineKeyDown = (e: ReactKeyboardEvent<HTMLInputElement>): void => {
    if (e.key === 'Enter') {
      e.preventDefault();
      e.stopPropagation();
      commitInlineEditor(true);
    } else if (e.key === 'Escape') {
      e.preventDefault();
      e.stopPropagation();
      cancelInlineEditor();
    }
  };

  const showTicks = size !== 'sm';
  const titleHint = isCkb
    ? defaultValue !== undefined
      ? `${label}: ${displayText} (ڕاکێشان سەر/خوار · Shift ورد · جووت-کرتە ژمارە بنووسە · Alt+کرتە گێڕانەوە)`
      : `${label}: ${displayText} (ڕاکێشان سەر/خوار · Shift ورد · جووت-کرتە ژمارە بنووسە)`
    : defaultValue !== undefined
      ? `${label}: ${displayText} (drag up/down · Shift for fine · double-click to type value · Option/Alt+click to reset)`
      : `${label}: ${displayText} (drag up/down · Shift for fine · double-click to type value)`;

  return (
    <div
      className="rotary-knob"
      data-size={size}
      data-disabled={disabled ? 'true' : 'false'}
    >
      {dragging ? (
        <div className="rk-drag-callout" aria-hidden="true">
          <span>{displayText}</span>
          {fineMode ? <span className="rk-fine-tag">{isCkb ? 'ورد' : 'FINE'}</span> : null}
        </div>
      ) : null}

      <div
        className="rk-dial-wrap"
        data-dragging={dragging ? 'true' : 'false'}
        data-editing={editing ? 'true' : 'false'}
        onPointerDown={handlePointerDown}
        onPointerMove={handlePointerMove}
        onPointerUp={finishDrag}
        onPointerCancel={finishDrag}
        onClick={handleClick}
        onWheel={handleWheel}
        onDoubleClick={handleDoubleClick}
        title={titleHint}
      >
        <svg
          className="rk-svg"
          width={px}
          height={px}
          viewBox={`0 0 ${vb} ${vb}`}
          aria-hidden="true"
        >
          <defs>
            <radialGradient id={capGradId} cx="46%" cy="28%" r="74%">
              <stop offset="0%" className="rk-cap-stop-hi" />
              <stop offset="48%" className="rk-cap-stop-mid" />
              <stop offset="100%" className="rk-cap-stop-lo" />
            </radialGradient>
            <linearGradient id={rimGradId} x1="0%" y1="0%" x2="0%" y2="100%">
              <stop offset="0%" className="rk-rim-stop-hi" />
              <stop offset="50%" className="rk-rim-stop-mid" />
              <stop offset="100%" className="rk-rim-stop-lo" />
            </linearGradient>
          </defs>

          {/* GPU-light crisp vector energy halo proportional to knob level (zero SVG blur filters) */}
          <circle
            className={`rk-halo accent-${accent}`}
            cx={cx}
            cy={cy}
            r={trackR + 2.5}
            strokeWidth={size === 'hero' ? 6 : 4}
            opacity={(0.12 + ratio * 0.32).toFixed(3)}
          />

          {/* Live audio-reactive outer activity halo */}
          {audioReactive ? (
            <circle
              ref={reactiveRef}
              className="rk-reactive-ring"
              cx={cx}
              cy={cy}
              r={57.5}
              strokeWidth={2}
            />
          ) : null}

          {/* 29 machined precision bezel tick marks */}
          {showTicks
            ? PRECOMPUTED_TICKS.map((t) => {
                const p0 = polarToCartesian(cx, cy, tickR0, t.deg);
                const p1 = polarToCartesian(cx, cy, t.isMajor ? tickR1Major : tickR1Minor, t.deg);
                const lit = t.frac <= ratio + 0.005;
                return (
                  <line
                    key={t.i}
                    className={`rk-tick${lit ? ` lit accent-${accent}` : ''}`}
                    x1={p0.x.toFixed(1)}
                    y1={p0.y.toFixed(1)}
                    x2={p1.x.toFixed(1)}
                    y2={p1.y.toFixed(1)}
                    strokeWidth={t.isMajor ? 1.6 : 1}
                    opacity={lit ? (t.isMajor ? 0.95 : 0.72) : 0.55}
                  />
                );
              })
            : null}

          {/* Recessed arc track + crisp active arc */}
          <path className="rk-track" d={trackPath} strokeWidth={strokeW} />
          <path
            className={`rk-arc accent-${accent}`}
            d={trackPath}
            strokeWidth={strokeW}
            strokeDasharray={arcLen.toFixed(2)}
            strokeDashoffset={dashOffset.toFixed(2)}
          />

          {/* Machined bevel outer ring + concave tactile cap */}
          <circle className="rk-bevel-ring" cx={cx} cy={cy} r={capR + 1.5} />
          <circle
            className="rk-cap rk-cap-surface"
            cx={cx}
            cy={cy}
            r={capR}
            fill={`url(#${capGradId})`}
            stroke={`url(#${rimGradId})`}
          />

          {/* Radial notch on hero cap rim + crisp vector halo bead on arc tip */}
          {size === 'hero' ? (
            <line
              className={`rk-notch accent-${accent}`}
              x1={notchInner.x.toFixed(1)}
              y1={notchInner.y.toFixed(1)}
              x2={notchOuter.x.toFixed(1)}
              y2={notchOuter.y.toFixed(1)}
            />
          ) : null}
          <circle
            className={`rk-tip-halo accent-${accent}`}
            cx={tipPos.x.toFixed(2)}
            cy={tipPos.y.toFixed(2)}
            r={size === 'hero' ? 6.2 : 5.2}
          />
          <circle
            className={`rk-tip-dot accent-${accent}`}
            cx={tipPos.x.toFixed(2)}
            cy={tipPos.y.toFixed(2)}
            r={size === 'hero' ? 4.2 : 3.5}
          />
        </svg>

        <div className="rk-center-val">
          {editing ? (
            <input
              ref={inlineInputRef}
              type="text"
              inputMode="decimal"
              dir="ltr"
              className="rk-inline-input"
              value={draft}
              aria-label={isCkb ? `نرخی ورد بۆ ${label}` : `Exact value for ${label}`}
              onChange={(e) => setDraft(e.target.value)}
              onKeyDown={handleInlineKeyDown}
              onBlur={() => commitInlineEditor(false)}
              onPointerDown={(e) => e.stopPropagation()}
              onClick={(e) => e.stopPropagation()}
              onDoubleClick={(e) => e.stopPropagation()}
              onWheel={(e) => e.stopPropagation()}
            />
          ) : (
            <>
              <span className="rk-val-num" data-testid={readoutTestId}>
                {displayText}
              </span>
              {subLabel ? <span className="rk-val-sub">{subLabel}</span> : null}
            </>
          )}
        </div>

        <input
          ref={srInputRef}
          id={id}
          type="range"
          className="rk-sr-input"
          min={min}
          max={max}
          step={step}
          value={safeVal}
          disabled={disabled}
          aria-label={ariaLabel ?? label}
          aria-valuetext={displayText}
          onChange={handleInputChange}
          onKeyDown={handleRangeKeyDown}
        />
      </div>

      <label htmlFor={id} className="rk-label">
        {label}
      </label>
      {hint ? <span className="rk-hint">{hint}</span> : null}
    </div>
  );
}
