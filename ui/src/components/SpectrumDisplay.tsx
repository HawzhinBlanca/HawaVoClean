import {
  useEffect,
  useLayoutEffect,
  useRef,
  useState,
  type CSSProperties,
  type KeyboardEvent as ReactKeyboardEvent,
  type MouseEvent as ReactMouseEvent,
  type PointerEvent as ReactPointerEvent,
  type WheelEvent as ReactWheelEvent,
} from 'react';
import { getPlayer } from '../audio/player';
import { SPECTRUM_PLOT_INSETS, SpectrumRenderer, type SpectrumTiltSlope } from '../render/spectrum';
import '../render/spectrum.css';
import '../styles/spectrum-pro.css';
import { updateRackSettings } from '../state/actions';
import { useI18n } from '../state/i18n';
import { scheduleLivePreview } from '../state/liveAudition';
import { HPF_MAX_HZ, HPF_MIN_HZ, type DeliveryPresetId } from '../state/presets';
import { useStore } from '../state/store';

const TILT_STEPS: readonly SpectrumTiltSlope[] = [0, 3, 4.5];
const SOLO_MIN_HZ = 60;
const SOLO_MAX_HZ = 12000;
const SOLO_DEFAULT_HZ = 1000;
const SOLO_MIN_Q = 1.0;
const SOLO_MAX_Q = 12.0;

type RepairBandId = 'deplosive' | 'tonal' | 'deess';
type RepairSettingKey = 'deplosive' | 'tonalRestoration' | 'deess';

interface RepairBandSpec {
  id: RepairBandId;
  settingKey: RepairSettingKey;
  className: string;
  minHz: number;
  maxHz: number;
  rangeLabel: string;
  defaultHz: number;
  stepHz: number;
  fineStepHz: number;
  defaultQ: number;
  en: string;
  ckb: string;
}

const REPAIR_BANDS: readonly RepairBandSpec[] = [
  {
    id: 'deplosive',
    settingKey: 'deplosive',
    className: 'band-deplosive',
    minHz: 20,
    maxHz: 160,
    rangeLabel: '20–160 Hz',
    defaultHz: 85,
    stepHz: 5,
    fineStepHz: 1,
    defaultQ: 2.5,
    en: 'De-Plosive',
    ckb: 'لابردنی تەقە',
  },
  {
    id: 'tonal',
    settingKey: 'tonalRestoration',
    className: 'band-tonal',
    minHz: 250,
    maxHz: 3500,
    rangeLabel: '250–3.5 kHz',
    defaultHz: 1000,
    stepHz: 50,
    fineStepHz: 10,
    defaultQ: 2.0,
    en: 'Tonal',
    ckb: 'تۆن',
  },
  {
    id: 'deess',
    settingKey: 'deess',
    className: 'band-deess',
    minHz: 4500,
    maxHz: 9000,
    rangeLabel: '4.5–9 kHz',
    defaultHz: 6500,
    stepHz: 100,
    fineStepHz: 25,
    defaultQ: 3.5,
    en: 'De-Ess',
    ckb: 'کەمکردنی س',
  },
];

function cssVars(vars: Record<string, string>): CSSProperties {
  return vars as CSSProperties;
}

function formatHzLabel(hz: number): string {
  return hz >= 1000 ? `${(hz / 1000).toFixed(2)} kHz` : `${Math.round(hz)} Hz`;
}

function evaluateDeliveryCompliance(
  preset: DeliveryPresetId,
  lufs: number | null,
  peak: number | null,
  channels: number,
  isCkb: boolean,
): { status: 'pass' | 'warn' | 'clip'; label: string; title: string } | null {
  if (preset === 'match_input' || lufs === null || !Number.isFinite(lufs)) return null;
  const targets: Record<
    Exclude<DeliveryPresetId, 'match_input'>,
    { lufs: number; ceiling: number; nameEn: string; nameCkb: string }
  > = {
    podcast: { lufs: channels <= 1 ? -19.0 : -16.0, ceiling: -1.0, nameEn: 'Podcast', nameCkb: 'پۆدکاست' },
    ebu_r128: { lufs: -23.0, ceiling: -1.0, nameEn: 'EBU R128', nameCkb: 'EBU R128' },
    atsc_a85: { lufs: -24.0, ceiling: -2.0, nameEn: 'ATSC A/85', nameCkb: 'ATSC A/85' },
    dialogue_gated: { lufs: -27.0, ceiling: -2.0, nameEn: 'Dialogue', nameCkb: 'گفتوگۆ' },
    streaming: { lufs: -14.0, ceiling: -1.0, nameEn: 'Streaming', nameCkb: 'پەخش' },
  };
  const spec = targets[preset];
  if (!spec) return null;
  const name = isCkb ? spec.nameCkb : spec.nameEn;
  const peakOver = peak !== null && Number.isFinite(peak) && peak > spec.ceiling + 0.15;
  if (peakOver) {
    return {
      status: 'clip',
      label: isCkb ? 'لوتکە' : 'PEAK',
      title: isCkb
        ? `${name}: لوتکەی ڕاستەقینە ${peak.toFixed(1)} dBTP لە سنووری ${spec.ceiling.toFixed(1)} dBTP تێپەڕیوە`
        : `${name}: true peak ${peak.toFixed(1)} dBTP exceeds ${spec.ceiling.toFixed(1)} dBTP ceiling`,
    };
  }
  const delta = Math.abs(lufs - spec.lufs);
  if (delta <= 1.5) {
    return {
      status: 'pass',
      label: isCkb ? `${name} باشە` : `${name} OK`,
      title: isCkb
        ? `گونجاوە لەگەڵ ${name} (${lufs.toFixed(1)} بەرامبەر ئامانجی ${spec.lufs.toFixed(1)} LUFS)`
        : `Compliant with ${name} (${lufs.toFixed(1)} vs ${spec.lufs.toFixed(1)} LUFS target)`,
    };
  }
  return {
    status: 'warn',
    label: `${lufs - spec.lufs > 0 ? '+' : ''}${(lufs - spec.lufs).toFixed(1)} LU`,
    title: isCkb
      ? `ئامانجی ${name} بریتییە لە ${spec.lufs.toFixed(1)} LUFS (ئێستا ${lufs.toFixed(1)} LUFS)`
      : `${name} target is ${spec.lufs.toFixed(1)} LUFS (currently ${lufs.toFixed(1)} LUFS)`,
  };
}

const FALLBACK_PLOT_INSETS = { left: 33, right: 9, top: 11, bottom: 17 } as const;

const NOTE_NAMES = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B'] as const;

export function hzToMusicalNote(hz: number): string {
  if (!Number.isFinite(hz) || hz <= 0) return '—';
  const midi = Math.round(69 + 12 * Math.log2(hz / 440));
  const note = NOTE_NAMES[((midi % 12) + 12) % 12] ?? 'A';
  const oct = Math.floor(midi / 12) - 1;
  return `${note}${oct}`;
}

const SPEC_F_MIN = 20;
const SPEC_F_MAX = 20000;
const SPEC_LOG_SPAN = Math.log2(SPEC_F_MAX / SPEC_F_MIN);

function hzToNormX(hz: number): number {
  const clamped = Math.min(SPEC_F_MAX, Math.max(SPEC_F_MIN, hz));
  return Math.log2(clamped / SPEC_F_MIN) / SPEC_LOG_SPAN;
}

function normXToHpfHz(normX: number): number {
  const f = SPEC_F_MIN * Math.pow(2, Math.min(1, Math.max(0, normX)) * SPEC_LOG_SPAN);
  return Math.min(HPF_MAX_HZ, Math.max(HPF_MIN_HZ, Math.round(f / 5) * 5));
}

function computeSoloGeometry(hz: number, q: number): { leftPct: number; widthPct: number } {
  const halfBw = hz / (2 * Math.max(1, q));
  const loPct = hzToNormX(Math.max(SPEC_F_MIN, hz - halfBw)) * 100;
  const hiPct = hzToNormX(Math.min(SPEC_F_MAX, hz + halfBw)) * 100;
  return {
    leftPct: loPct,
    widthPct: Math.max(1.8, hiPct - loPct),
  };
}

/** The canvas carries a handle to its renderer so perf probes and scripted
 *  browser checks can step the display without going through React. */
type SpectrumCanvas = HTMLCanvasElement & { __spectrum?: SpectrumRenderer };

function toF32(a: number[]): Float32Array {
  const out = new Float32Array(a.length);
  for (let i = 0; i < a.length; i++) out[i] = a[i] ?? 0;
  return out;
}

type LegendKind = 'orig' | 'clean' | 'removed' | 'live';

interface LegendItemProps {
  kind: LegendKind;
  label: string;
  on: boolean;
  deck?: 'original' | 'cleaned';
  hint: string;
  /** What "off" means for this series, when "not present" is too thin. */
  offHint?: string;
}

function LegendItem({ kind, label, on, deck, hint, offHint }: LegendItemProps) {
  const cls = `item ${kind} ${on ? 'on' : 'off'}${deck ? ` deck-${deck}` : ''}`;
  return (
    <span
      className={cls}
      role="listitem"
      aria-label={`${label}: ${on ? hint : (offHint ?? 'not present')}`}
    >
      <i className="sw" aria-hidden="true" />
      <span className="txt">{label}</span>
    </span>
  );
}

const PIANO_OCTAVES: readonly { label: string; hz: number }[] = [
  { label: 'C1', hz: 32.7 },
  { label: 'C2', hz: 65.41 },
  { label: 'C3', hz: 130.81 },
  { label: 'C4', hz: 261.63 },
  { label: 'C5', hz: 523.25 },
  { label: 'C6', hz: 1046.5 },
  { label: 'C7', hz: 2093.0 },
  { label: 'C8', hz: 4186.01 },
];

export interface SpectrumDisplayProps {
  /** Show the FabFilter-style piano keyboard pitch scale and inline telemetry pills. */
  wide?: boolean;
}

export function SpectrumDisplay({ wide = false }: SpectrumDisplayProps = {}) {
  const { locale } = useI18n();
  const isCkb = locale === 'ckb';
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const rendererRef = useRef<SpectrumRenderer | null>(null);
  const original = useStore((s) => s.original);
  const cleaned = useStore((s) => s.cleaned);
  const abMode = useStore((s) => s.abMode);
  const playing = useStore((s) => s.playing);
  const rackSettings = useStore((s) => s.rackSettings);

  const [removedCoverage, setRemovedCoverage] = useState(0);
  const [draggingHpf, setDraggingHpf] = useState(false);
  const [tiltSlope, setTiltSlope] = useState<SpectrumTiltSlope>(0);
  const [frozen, setFrozen] = useState(false);
  const [soloArmed, setSoloArmed] = useState(false);
  const [soloQ, setSoloQ] = useState(4.5);
  const [soloBand, setSoloBand] = useState<{
    hz: number;
    leftPct: number;
    widthPct: number;
    q: number;
  } | null>(null);
  const [activeSoloBandId, setActiveSoloBandId] = useState<RepairBandId | null>(null);
  const [bandCenters, setBandCenters] = useState<Record<RepairBandId, number>>({
    deplosive: 85,
    tonal: 1000,
    deess: 6500,
  });
  const lastSoloHzRef = useRef<number>(SOLO_DEFAULT_HZ);
  const soloPointerIdRef = useRef<number | null>(null);
  const [hoverInfo, setHoverInfo] = useState<{
    leftPct: number;
    topPct: number;
    hz: number;
    db: number;
    note: string;
  } | null>(null);
  const displayRef = useRef<HTMLDivElement | null>(null);
  const plotOverlayRef = useRef<HTMLDivElement | null>(null);
  const pianoRulerRef = useRef<HTMLDivElement | null>(null);
  const insets = SPECTRUM_PLOT_INSETS ?? FALLBACK_PLOT_INSETS;

  // Keep overlay and piano ruler pixel-aligned with SpectrumRenderer.plot insets
  // imperatively (zero JSX inline visual styles while preserving exact DOM geometry).
  useLayoutEffect(() => {
    const overlay = plotOverlayRef.current;
    if (overlay) {
      overlay.style.left = `${insets.left}px`;
      overlay.style.right = `${insets.right}px`;
      overlay.style.top = `${insets.top}px`;
      overlay.style.bottom = `${insets.bottom}px`;
    }
    const piano = pianoRulerRef.current;
    if (piano) {
      piano.style.marginLeft = `${insets.left}px`;
      piano.style.marginRight = `${insets.right}px`;
    }
  }, [insets.left, insets.right, insets.top, insets.bottom, wide]);

  useEffect(() => {
    const canvas = canvasRef.current as SpectrumCanvas | null;
    if (!canvas) return;
    const r = new SpectrumRenderer(canvas);
    rendererRef.current = r;
    canvas.__spectrum = r;
    return () => {
      r.dispose();
      delete canvas.__spectrum;
      rendererRef.current = null;
    };
  }, []);

  useEffect(() => {
    rendererRef.current?.setCurve(
      'original',
      original ? { freqs: toF32(original.spectrum.freqs_hz), db: toF32(original.spectrum.db) } : null,
    );
  }, [original]);

  useEffect(() => {
    rendererRef.current?.setCurve(
      'cleaned',
      cleaned ? { freqs: toF32(cleaned.spectrum.freqs_hz), db: toF32(cleaned.spectrum.db) } : null,
    );
  }, [cleaned]);

  useEffect(() => {
    setRemovedCoverage(rendererRef.current?.removedCoverage() ?? 0);
  }, [original, cleaned]);

  useEffect(() => {
    rendererRef.current?.setFocus(abMode);
  }, [abMode]);

  useEffect(() => {
    const player = getPlayer();
    rendererRef.current?.setLive(player.getAnalyser(), player.sampleRate, abMode, playing);
  }, [playing, abMode]);

  useEffect(() => {
    rendererRef.current?.setTiltDbPerOct?.(tiltSlope);
  }, [tiltSlope]);

  useEffect(() => {
    rendererRef.current?.setFrozen?.(frozen);
  }, [frozen]);

  // Always release real-time frequency band solo on unmount.
  useEffect(() => {
    return () => {
      getPlayer().setBandSolo?.(false);
    };
  }, []);

  // Release solo cleanly if clip is cleared.
  useEffect(() => {
    if (!original && (soloArmed || soloBand)) {
      soloPointerIdRef.current = null;
      setSoloArmed(false);
      setSoloBand(null);
      setActiveSoloBandId(null);
      getPlayer().setBandSolo?.(false);
    }
  }, [original, soloArmed, soloBand]);

  const both = original !== null && cleaned !== null;
  const hasRemoved = both && removedCoverage > 0;
  const removedPct = Math.round(removedCoverage * 100);
  const hpfEnabled = rackSettings.hpfEnabled !== false;
  const hpfHz = rackSettings.hpfCutoffHz;
  const hpfLeftPct = Math.min(100, Math.max(0, hzToNormX(hpfHz) * 100));

  // Smooth FabFilter-style 24 dB/oct HPF roll-off curve aligned with .spec-hpf-node (top: 32%)
  const hpfCurvePath = `M 0 100 C ${(hpfLeftPct * 0.42).toFixed(2)} 100, ${(hpfLeftPct * 0.78).toFixed(2)} 36, ${hpfLeftPct.toFixed(2)} 32 L 100 32`;
  const hpfFillPath = `${hpfCurvePath} L 100 100 Z`;

  const activeLufs = (cleaned ?? original)?.loudness.integrated_lufs ?? null;
  const activePeak = (cleaned ?? original)?.loudness.true_peak_dbtp ?? null;
  const activeNoise = (cleaned ?? original)?.noise_floor_db ?? null;
  const compliance =
    wide && cleaned
      ? evaluateDeliveryCompliance(
          rackSettings.deliveryPreset,
          activeLufs,
          activePeak,
          cleaned.channels ?? original?.channels ?? 1,
          isCkb,
        )
      : null;

  const engageSoloAtHz = (
    hz: number,
    qValue = soloQ,
    bandId: RepairBandId | null = null,
    clampKeyboardBounds = false,
  ): void => {
    if (!original) return;
    const minBound = clampKeyboardBounds ? SOLO_MIN_HZ : SPEC_F_MIN;
    const maxBound = clampKeyboardBounds ? SOLO_MAX_HZ : 18000;
    const clampedHz = Math.max(minBound, Math.min(maxBound, hz));
    const clampedQ = Math.round(Math.max(SOLO_MIN_Q, Math.min(SOLO_MAX_Q, qValue)) * 10) / 10;
    const geom = computeSoloGeometry(clampedHz, clampedQ);
    lastSoloHzRef.current = clampedHz;
    setSoloQ(clampedQ);
    setActiveSoloBandId(bandId);
    setSoloBand({
      hz: clampedHz,
      leftPct: geom.leftPct,
      widthPct: geom.widthPct,
      q: clampedQ,
    });
    getPlayer().setBandSolo?.(true, clampedHz, clampedQ);
  };

  const stopBandSolo = (): void => {
    soloPointerIdRef.current = null;
    setSoloBand(null);
    setActiveSoloBandId(null);
    getPlayer().setBandSolo?.(false);
  };

  const updateBandSoloAtClientX = (clientX: number, qValue = soloQ): void => {
    const plotRect = plotOverlayRef.current?.getBoundingClientRect();
    if (!plotRect || plotRect.width <= 0) return;
    const normX = Math.min(1, Math.max(0, (clientX - plotRect.left) / plotRect.width));
    const hz = SPEC_F_MIN * Math.pow(2, normX * SPEC_LOG_SPAN);
    engageSoloAtHz(hz, qValue, null, false);
  };

  const stepSoloFrequency = (direction: -1 | 1, fine = false): void => {
    if (!original) return;
    const curHz = soloBand?.hz ?? lastSoloHzRef.current;
    const factor = fine ? 1.03 : 1.15;
    const raw = direction > 0 ? curHz * factor : curHz / factor;
    const minDelta = fine ? 2 : 10;
    const candidate =
      direction > 0 ? Math.max(curHz + minDelta, raw) : Math.min(curHz - minDelta, raw);
    const nextHz = Math.round(Math.max(SOLO_MIN_HZ, Math.min(SOLO_MAX_HZ, candidate)));
    engageSoloAtHz(nextHz, soloQ, null, true);
  };

  const stepSoloQ = (direction: -1 | 1, fine = false): void => {
    if (!original) return;
    const delta = (fine ? 0.1 : 0.5) * direction;
    const nextQ = Math.round(Math.max(SOLO_MIN_Q, Math.min(SOLO_MAX_Q, soloQ + delta)) * 10) / 10;
    const curHz = soloBand?.hz ?? lastSoloHzRef.current;
    engageSoloAtHz(curHz, nextQ, activeSoloBandId, soloArmed && !activeSoloBandId);
  };

  const onSoloStepperKeyDown = (e: ReactKeyboardEvent<HTMLDivElement>): void => {
    if (!original) return;
    switch (e.key) {
      case 'ArrowRight':
        e.preventDefault();
        stepSoloFrequency(1, e.shiftKey);
        break;
      case 'ArrowLeft':
        e.preventDefault();
        stepSoloFrequency(-1, e.shiftKey);
        break;
      case 'ArrowUp':
        e.preventDefault();
        stepSoloQ(1, e.shiftKey);
        break;
      case 'ArrowDown':
        e.preventDefault();
        stepSoloQ(-1, e.shiftKey);
        break;
      case 'Home':
        e.preventDefault();
        engageSoloAtHz(SOLO_MIN_HZ, soloQ, null, true);
        break;
      case 'End':
        e.preventDefault();
        engageSoloAtHz(SOLO_MAX_HZ, soloQ, null, true);
        break;
      case 'Escape':
        e.preventDefault();
        setSoloArmed(false);
        stopBandSolo();
        break;
      default:
        break;
    }
  };

  const onDisplayPointerDown = (e: ReactPointerEvent<HTMLDivElement>): void => {
    if (e.button !== 0 || draggingHpf || !original) return;
    if (!soloArmed && !e.altKey) return;
    const target = e.target as HTMLElement | null;
    if (target?.closest('button')) return;
    e.preventDefault();
    soloPointerIdRef.current = e.pointerId;
    e.currentTarget.setPointerCapture?.(e.pointerId);
    updateBandSoloAtClientX(e.clientX, soloQ);
  };

  const onDisplayPointerUp = (e: ReactPointerEvent<HTMLDivElement>): void => {
    if (soloPointerIdRef.current !== e.pointerId) return;
    soloPointerIdRef.current = null;
    try {
      e.currentTarget.releasePointerCapture?.(e.pointerId);
    } catch {
      // ignore
    }
    // Keep solo active if the user armed persistent Solo mode; release momentary Alt-drag solo.
    if (!soloArmed) {
      stopBandSolo();
    }
  };

  const onDisplayWheel = (e: ReactWheelEvent<HTMLDivElement>): void => {
    if (!soloBand) return;
    e.preventDefault();
    const delta = e.deltaY < 0 ? 0.6 : -0.6;
    const nextQ = Math.round(Math.max(SOLO_MIN_Q, Math.min(SOLO_MAX_Q, soloQ + delta)) * 10) / 10;
    engageSoloAtHz(soloBand.hz, nextQ, activeSoloBandId, false);
  };

  const updateHpfFromPointer = (clientX: number): void => {
    const plotRect = plotOverlayRef.current?.getBoundingClientRect();
    let plotLeft = 0;
    let plotWidth = 0;
    if (plotRect && plotRect.width > 0) {
      plotLeft = plotRect.left;
      plotWidth = plotRect.width;
    } else {
      const dispRect = displayRef.current?.getBoundingClientRect();
      if (!dispRect || dispRect.width <= insets.left + insets.right) return;
      plotLeft = dispRect.left + insets.left;
      plotWidth = dispRect.width - insets.left - insets.right;
    }
    const normX = (clientX - plotLeft) / plotWidth;
    const nextHz = normXToHpfHz(normX);
    if (nextHz !== rackSettings.hpfCutoffHz || !hpfEnabled) {
      updateRackSettings({ ...rackSettings, hpfEnabled: true, hpfCutoffHz: nextHz });
      scheduleLivePreview();
    }
  };

  const onHpfPointerDown = (e: ReactPointerEvent<HTMLButtonElement>): void => {
    if (e.button !== 0) return;
    e.preventDefault();
    e.currentTarget.setPointerCapture?.(e.pointerId);
    setDraggingHpf(true);
    updateHpfFromPointer(e.clientX);
  };

  const onHpfPointerMove = (e: ReactPointerEvent<HTMLButtonElement>): void => {
    if (!draggingHpf) return;
    updateHpfFromPointer(e.clientX);
  };

  const onHpfPointerUp = (e: ReactPointerEvent<HTMLButtonElement>): void => {
    if (!draggingHpf) return;
    setDraggingHpf(false);
    try {
      e.currentTarget.releasePointerCapture?.(e.pointerId);
    } catch {
      // ignore
    }
  };

  const onPlotPointerMove = (e: ReactPointerEvent<HTMLDivElement>): void => {
    if (soloPointerIdRef.current === e.pointerId) {
      updateBandSoloAtClientX(e.clientX, soloQ);
    }
    const plotRect = plotOverlayRef.current?.getBoundingClientRect();
    if (!plotRect || plotRect.width <= 0 || plotRect.height <= 0) return;
    const normX = (e.clientX - plotRect.left) / plotRect.width;
    const normY = (e.clientY - plotRect.top) / plotRect.height;
    if (normX < 0 || normX > 1 || normY < 0 || normY > 1) {
      if (hoverInfo) setHoverInfo(null);
      return;
    }
    const hz = SPEC_F_MIN * Math.pow(2, normX * SPEC_LOG_SPAN);
    const db = -(normY * 96);
    setHoverInfo({
      leftPct: normX * 100,
      topPct: normY * 100,
      hz,
      db,
      note: hzToMusicalNote(hz),
    });
  };

  const onPlotDoubleClick = (e: ReactMouseEvent<HTMLDivElement>): void => {
    const target = e.target as HTMLElement | null;
    if (target?.closest('button')) return;
    const plotRect = plotOverlayRef.current?.getBoundingClientRect();
    if (!plotRect || plotRect.width <= 0) return;
    const normX = (e.clientX - plotRect.left) / plotRect.width;
    const rawHz = SPEC_F_MIN * Math.pow(2, Math.min(1, Math.max(0, normX)) * SPEC_LOG_SPAN);
    if (rawHz <= HPF_MAX_HZ + 40) {
      const snapped = normXToHpfHz(normX);
      updateRackSettings({ ...rackSettings, hpfEnabled: true, hpfCutoffHz: snapped });
      scheduleLivePreview();
    }
  };

  const toggleRepairBand = (band: RepairBandSpec): void => {
    const nextVal = !rackSettings[band.settingKey];
    updateRackSettings({ ...rackSettings, [band.settingKey]: nextVal });
    scheduleLivePreview();
  };

  const toggleBandSoloFor = (band: RepairBandSpec): void => {
    if (!original) return;
    if (activeSoloBandId === band.id && soloBand) {
      stopBandSolo();
      return;
    }
    engageSoloAtHz(bandCenters[band.id], band.defaultQ, band.id, false);
  };

  const sweepBandCenter = (band: RepairBandSpec, dir: -1 | 1, fine: boolean): void => {
    const step = fine ? band.fineStepHz : band.stepHz;
    const cur = bandCenters[band.id];
    const nextHz = Math.min(band.maxHz, Math.max(band.minHz, cur + dir * step));
    if (nextHz === cur) return;
    setBandCenters((prev) => ({ ...prev, [band.id]: nextHz }));
    if (activeSoloBandId === band.id && soloBand) {
      engageSoloAtHz(nextHz, soloQ, band.id, false);
    }
  };

  const activeSoloHz = soloBand?.hz ?? lastSoloHzRef.current;

  return (
    <>
      <div className="panel-head">
        <h2 className="panel-title">
          <span>{isCkb ? 'شەبەنگ' : 'Spectrum'}</span>
          <span className="sub">{isCkb ? '· تێکڕا' : '· LTAS'}</span>
        </h2>
        <div className="spec-head-tools">
          {wide && original ? (
            <div
              className="spec-inline-telemetry"
              aria-label={isCkb ? 'پێوانەی بەرزی دەنگ و ژاوەژاو' : 'Loudness and noise telemetry'}
            >
              <span className="sit-pill">
                <span className="sit-k">LUFS</span>
                <span className="sit-v mono" dir="ltr">
                  {activeLufs !== null && Number.isFinite(activeLufs) ? activeLufs.toFixed(1) : '—'}
                </span>
              </span>
              <span className="sit-pill">
                <span className="sit-k">{isCkb ? 'لوتکە' : 'PEAK'}</span>
                <span className="sit-v mono" dir="ltr">
                  {activePeak !== null && Number.isFinite(activePeak) ? `${activePeak.toFixed(1)} dBTP` : '—'}
                </span>
              </span>
              <span className="sit-pill">
                <span className="sit-k">{isCkb ? 'ژاوەژاو' : 'NOISE'}</span>
                <span className="sit-v mono" dir="ltr">
                  {activeNoise !== null && Number.isFinite(activeNoise) ? `${activeNoise.toFixed(1)} dB` : '—'}
                </span>
              </span>
              {compliance ? (
                <span
                  className={`sit-pill sit-compliance status-${compliance.status}`}
                  title={compliance.title}
                >
                  <span className="sit-v mono">{compliance.label}</span>
                </span>
              ) : null}
            </div>
          ) : null}
          <button
            type="button"
            className="spec-hpf-chip"
            aria-pressed={tiltSlope !== 0}
            onClick={() => {
              const idx = TILT_STEPS.indexOf(tiltSlope);
              setTiltSlope(TILT_STEPS[(idx + 1) % TILT_STEPS.length] ?? 0);
            }}
            title={
              isCkb
                ? 'لاری پیشاندانی شەبەنگ (0 / 3 / 4.5 dB/oct — ستانداردی FabFilter)'
                : 'Spectrum visual tilt around 1 kHz (0 flat / 3 pink / 4.5 dB/oct Pro-Q standard)'
            }
          >
            <span>{tiltSlope === 0 ? (isCkb ? 'تەخت' : 'Flat') : `${tiltSlope} dB/oct`}</span>
          </button>
          <button
            type="button"
            className="spec-hpf-chip"
            aria-pressed={frozen}
            disabled={!original}
            onClick={() => setFrozen((prev) => !prev)}
            title={
              isCkb
                ? 'بەستنی کێرڤی ڕاستەوخۆ بۆ پشکنینی وردی دەنگ'
                : 'Freeze live peak-hold spectrum trace for inspection'
            }
          >
            <span>{isCkb ? 'بەستن' : 'Freeze'}</span>
          </button>
          <button
            type="button"
            className="spec-hpf-chip"
            aria-pressed={soloArmed || Boolean(soloBand)}
            disabled={!original}
            onClick={() => {
              if (soloArmed || soloBand) {
                setSoloArmed(false);
                stopBandSolo();
              } else {
                setSoloArmed(true);
                engageSoloAtHz(lastSoloHzRef.current, soloQ, null, true);
              }
            }}
            title={
              isCkb
                ? 'تاقیکردنەوەی باندی فریکوێنسی بە کیبۆرد یان ڕاکێشان لەسەر شەبەنگ (Alt+ڕاکێشان)'
                : 'Band Solo audition: sweep frequencies by keyboard or drag on spectrum (or Alt+drag; wheel adjusts Q)'
            }
          >
            <span>{isCkb ? 'سۆلۆ' : 'Solo'}</span>
          </button>
          <button
            type="button"
            className="spec-hpf-chip"
            aria-pressed={hpfEnabled}
            onClick={() => {
              updateRackSettings({ ...rackSettings, hpfEnabled: !hpfEnabled });
              scheduleLivePreview();
            }}
            title={
              isCkb
                ? 'چالاککردن یان ناچالاککردنی فلتەری HPF — یان خاڵە شینەکە لەسەر شەبەنگ ڕابکێشە'
                : 'Toggle High-Pass rumble filter — or drag the cyan node on the spectrum'
            }
          >
            <span dir="ltr">
              HPF {hpfEnabled ? `${hpfHz} Hz · ${hzToMusicalNote(hpfHz)}` : isCkb ? 'ناچالاک' : 'Bypass'}
            </span>
          </button>
        </div>
      </div>

      <div className="spectrum-body">
        {soloArmed && original ? (
          <div
            className="spec-solo-stepper"
            role="group"
            aria-label={isCkb ? 'گەڕانی کیبۆردی سۆلۆی باند' : 'Keyboard Band Solo stepper'}
          >
            <div
              role="slider"
              tabIndex={0}
              className="spec-solo-sweep-slider"
              aria-label={
                isCkb
                  ? 'فریکوێنسی سۆلۆی باند — چەپ و ڕاست فریکوێنسی دەگۆڕن، سەر و خوار Q دەگۆڕن'
                  : 'Band solo frequency sweep — Left and Right sweep frequency, Up and Down adjust Q'
              }
              aria-valuemin={SOLO_MIN_HZ}
              aria-valuemax={SOLO_MAX_HZ}
              aria-valuenow={Math.round(activeSoloHz)}
              aria-valuetext={`${formatHzLabel(activeSoloHz)}, ${hzToMusicalNote(activeSoloHz)}, Q ${soloQ.toFixed(1)}`}
              onKeyDown={onSoloStepperKeyDown}
              dir="ltr"
            >
              <span>{isCkb ? 'سۆلۆ' : 'SOLO'}</span>
              <span>
                {formatHzLabel(activeSoloHz)} · {hzToMusicalNote(activeSoloHz)} · Q {soloQ.toFixed(1)}
              </span>
            </div>
            <div className="spec-solo-step-group" role="group" aria-label={isCkb ? 'هەنگاوەکانی فریکوێنسی' : 'Frequency step buttons'}>
              <button
                type="button"
                className="spec-solo-step-btn"
                onClick={() => stepSoloFrequency(-1, false)}
                aria-label={isCkb ? 'کەمکردنەوەی فریکوێنسی سۆلۆ' : 'Decrease solo frequency'}
              >
                − Hz
              </button>
              <button
                type="button"
                className="spec-solo-step-btn"
                onClick={() => stepSoloFrequency(1, false)}
                aria-label={isCkb ? 'زیادکردنی فریکوێنسی سۆلۆ' : 'Increase solo frequency'}
              >
                + Hz
              </button>
            </div>
            <div className="spec-solo-step-group" role="group" aria-label={isCkb ? 'هەنگاوەکانی Q' : 'Filter Q step buttons'}>
              <button
                type="button"
                className="spec-solo-step-btn"
                onClick={() => stepSoloQ(-1, false)}
                aria-label={isCkb ? 'کەمکردنەوەی Q' : 'Widen band (decrease Q)'}
              >
                − Q
              </button>
              <button
                type="button"
                className="spec-solo-step-btn"
                onClick={() => stepSoloQ(1, false)}
                aria-label={isCkb ? 'زیادکردنی Q' : 'Narrow band (increase Q)'}
              >
                + Q
              </button>
            </div>
            <span className="spec-solo-hint">
              {isCkb ? '←/→ فریکوێنسی · ↑/↓ Q · Shift ورد' : '←/→ Hz · ↑/↓ Q · Shift fine'}
            </span>
          </div>
        ) : null}

        <div
          ref={displayRef}
          className="display spectrum-display"
          data-solo-active={soloArmed || Boolean(soloBand) ? 'true' : 'false'}
          onPointerDown={onDisplayPointerDown}
          onPointerMove={onPlotPointerMove}
          onPointerUp={onDisplayPointerUp}
          onPointerCancel={onDisplayPointerUp}
          onPointerLeave={() => {
            setHoverInfo(null);
          }}
          onWheel={onDisplayWheel}
          onDoubleClick={onPlotDoubleClick}
        >
          <canvas
            ref={canvasRef}
            className="spectrum-canvas"
            role="img"
            aria-label={
              isCkb
                ? hasRemoved
                  ? `شەبەنگی تێکڕای درێژخایەن: سەرەکی و پاککراوە، وزەی لابراو لە ${removedPct}% بانددا`
                  : both
                    ? 'شەبەنگی تێکڕای درێژخایەن: سەرەکی و پاککراوە'
                    : original !== null
                      ? 'شەبەنگی تێکڕای درێژخایەنی تۆماری سەرەکی'
                      : 'شەبەنگی تێکڕای درێژخایەن: هیچ سیگناڵێک نییە'
                : hasRemoved
                  ? `Long-term average spectrum: original and cleaned, with the removed energy between them across ${removedPct}% of the band`
                  : both
                    ? 'Long-term average spectrum: original and cleaned. Nothing was removed — the cleaned curve does not sit below the original anywhere, so there is no band between them.'
                    : original !== null
                      ? 'Long-term average spectrum of the original clip'
                      : 'Long-term average spectrum: no signal yet'
            }
          />
          {/* Plot-exact inset overlay aligned 1:1 with SpectrumRenderer.plot */}
          <div ref={plotOverlayRef} className="spec-plot-overlay">
            {/* Interactive repair band zones (De-Plosive 20–160 Hz, Tonal 250–3500 Hz, De-Ess 4.5–9 kHz) */}
            {REPAIR_BANDS.map((band) => {
              const active = Boolean(rackSettings[band.settingKey]);
              const leftPct = hzToNormX(band.minHz) * 100;
              const widthPct = (hzToNormX(band.maxHz) - hzToNormX(band.minHz)) * 100;
              const bandStyle = {
                '--band-left': `${leftPct.toFixed(2)}%`,
                '--band-width': `${widthPct.toFixed(2)}%`,
              } as CSSProperties;
              return (
                <div
                  key={`zone-${band.id}`}
                  className={`spec-band-overlay ${band.className}`}
                  data-active={active ? 'true' : 'false'}
                  aria-hidden="true"
                  style={bandStyle}
                >
                  <span className="spec-band-range mono" dir="ltr">
                    {band.rangeLabel}
                  </span>
                </div>
              );
            })}

            {/* Smooth 24 dB/oct Butterworth-style HPF roll-off SVG curve */}
            {hpfEnabled ? (
              <svg
                className="spec-hpf-svg"
                viewBox="0 0 100 100"
                preserveAspectRatio="none"
                aria-hidden="true"
              >
                <defs>
                  <linearGradient id="hawa-hpf-grad" x1="0" y1="0" x2="1" y2="0">
                    <stop offset="0%" className="spec-hpf-stop-start" />
                    <stop offset={`${hpfLeftPct.toFixed(1)}%`} className="spec-hpf-stop-mid" />
                    <stop offset="100%" className="spec-hpf-stop-end" />
                  </linearGradient>
                </defs>
                <path d={hpfFillPath} fill="url(#hawa-hpf-grad)" />
                <path
                  d={hpfCurvePath}
                  className="spec-hpf-curve-stroke"
                  vectorEffect="non-scaling-stroke"
                />
              </svg>
            ) : null}

            {soloBand ? (
              <div
                className="spec-solo-band"
                aria-hidden="true"
                style={cssVars({
                  '--solo-left': `${soloBand.leftPct.toFixed(2)}%`,
                  '--solo-width': `${soloBand.widthPct.toFixed(2)}%`,
                })}
              >
                <span className="spec-solo-tag mono" dir="ltr">
                  {isCkb ? 'سۆلۆ' : 'SOLO'} {formatHzLabel(soloBand.hz)} · {hzToMusicalNote(soloBand.hz)} · Q{' '}
                  {soloBand.q.toFixed(1)}
                </span>
              </div>
            ) : null}

            {hoverInfo ? (
              <>
                <div
                  className="spec-hover-line"
                  aria-hidden="true"
                  style={cssVars({ '--hover-x': `${hoverInfo.leftPct.toFixed(2)}%` })}
                />
                <div
                  className="spec-hover-pill mono"
                  dir="ltr"
                  aria-hidden="true"
                  style={cssVars({
                    '--hover-pill-x': `${Math.min(82, Math.max(8, hoverInfo.leftPct)).toFixed(2)}%`,
                    '--hover-pill-y': `${Math.min(78, Math.max(10, hoverInfo.topPct)).toFixed(2)}%`,
                  })}
                >
                  {formatHzLabel(hoverInfo.hz)} · {hoverInfo.note} · {hoverInfo.db.toFixed(0)} dB
                </div>
              </>
            ) : null}

            {/* FabFilter-style direct-manipulation band nodes (toggle + Alt+click / Solo audition + keyboard sweep) */}
            {REPAIR_BANDS.map((band) => {
              const active = Boolean(rackSettings[band.settingKey]);
              const centerHz = bandCenters[band.id];
              const clampedNodePct = Math.min(88, Math.max(12, hzToNormX(centerHz) * 100));
              const bandLabel = isCkb ? band.ckb : band.en;
              const isBandSoloed = activeSoloBandId === band.id && Boolean(soloBand);
              const nodeGroupStyle = {
                '--band-node-x': `${clampedNodePct.toFixed(2)}%`,
              } as CSSProperties;
              return (
                <div
                  key={`node-${band.id}`}
                  className="spec-band-node-group"
                  style={nodeGroupStyle}
                >
                  <button
                    type="button"
                    className={`spec-band-node ${band.className}`}
                    data-band={band.id}
                    data-active={active ? 'true' : 'false'}
                    aria-pressed={active}
                    aria-label={
                      isCkb
                        ? `باندی ${bandLabel} (${formatHzLabel(centerHz)}): ${active ? 'چالاکە' : 'ناچالاکە'}. کرتە یان Enter بۆ گۆڕین، چەپ/ڕاست بۆ گەڕان، Alt+کرتە بۆ سۆلۆ.`
                        : `${bandLabel} band node (${formatHzLabel(centerHz)}): ${active ? 'active' : 'bypassed'}. Press Enter or Space to toggle, Left/Right arrows to sweep frequency, Alt+click to solo.`
                    }
                    title={
                      isCkb
                        ? `${bandLabel} (${formatHzLabel(centerHz)}) — کرتە بۆ گۆڕین · Alt+کرتە بۆ گوێگرتن · ←/→ گەڕان`
                        : `${bandLabel} (${formatHzLabel(centerHz)}) — click to toggle · Alt+click to audition · ←/→ sweep`
                    }
                    onClick={(e) => {
                      e.stopPropagation();
                      if (e.altKey) {
                        toggleBandSoloFor(band);
                        return;
                      }
                      toggleRepairBand(band);
                    }}
                    onKeyDown={(e) => {
                      if (e.key === 'ArrowRight') {
                        e.preventDefault();
                        sweepBandCenter(band, 1, e.shiftKey);
                      } else if (e.key === 'ArrowLeft') {
                        e.preventDefault();
                        sweepBandCenter(band, -1, e.shiftKey);
                      } else if (e.key === 'Enter' || e.key === ' ') {
                        e.preventDefault();
                        toggleRepairBand(band);
                      }
                    }}
                  >
                    <span className="spec-band-dot" aria-hidden="true" />
                    <span>{bandLabel}</span>
                  </button>
                  <button
                    type="button"
                    className="spec-band-solo-btn"
                    data-band-solo={band.id}
                    aria-pressed={isBandSoloed}
                    disabled={!original}
                    aria-label={
                      isCkb
                        ? `گوێگرتن لە باندی ${bandLabel} لە ${formatHzLabel(centerHz)}`
                        : `Audition ${bandLabel} band at ${formatHzLabel(centerHz)}`
                    }
                    title={
                      isCkb
                        ? `سۆلۆی ${bandLabel} (${formatHzLabel(centerHz)})`
                        : `Solo ${bandLabel} (${formatHzLabel(centerHz)})`
                    }
                    onClick={(e) => {
                      e.stopPropagation();
                      toggleBandSoloFor(band);
                    }}
                  >
                    {isCkb ? 'س' : 'S'}
                  </button>
                </div>
              );
            })}

            {/* Interactive HPF handle node (>= 28x28px target) */}
            <button
              type="button"
              className="spec-hpf-node"
              data-enabled={hpfEnabled ? 'true' : 'false'}
              aria-label={
                isCkb
                  ? `گرێی فلتەری بەرزی تێپەڕ (HPF): ${hpfEnabled ? `${hpfHz} Hz (${hzToMusicalNote(hpfHz)})` : 'ناچالاک'}. ڕاکێشە یان تیرەکان بەکاربێنە بۆ گۆڕین.`
                  : `High-pass rumble filter node: ${hpfEnabled ? `${hpfHz} Hz (${hzToMusicalNote(hpfHz)})` : 'bypassed'}. Drag horizontally or press arrow keys to adjust, Enter or Space to toggle.`
              }
              title={
                isCkb
                  ? hpfEnabled
                    ? `HPF ${hpfHz} Hz (${hzToMusicalNote(hpfHz)}) — ڕاکێشە یان جووت-کرتە بۆ ناچالاککردن`
                    : 'HPF ناچالاکە — جووت-کرتە بۆ چالاککردن'
                  : hpfEnabled
                    ? `HPF ${hpfHz} Hz (${hzToMusicalNote(hpfHz)}) — drag horizontally or double-click to bypass`
                    : 'HPF bypassed — double-click to enable'
              }
              style={cssVars({ '--hpf-x': `${hpfLeftPct.toFixed(2)}%` })}
              onPointerDown={onHpfPointerDown}
              onPointerMove={onHpfPointerMove}
              onPointerUp={onHpfPointerUp}
              onPointerCancel={onHpfPointerUp}
              onDoubleClick={() => {
                updateRackSettings({ ...rackSettings, hpfEnabled: !hpfEnabled });
                scheduleLivePreview();
              }}
              onKeyDown={(e) => {
                const step = e.shiftKey ? 1 : 5;
                if (e.key === 'ArrowRight' || e.key === 'ArrowUp') {
                  e.preventDefault();
                  updateRackSettings({
                    ...rackSettings,
                    hpfEnabled: true,
                    hpfCutoffHz: Math.min(HPF_MAX_HZ, hpfHz + step),
                  });
                  scheduleLivePreview();
                } else if (e.key === 'ArrowLeft' || e.key === 'ArrowDown') {
                  e.preventDefault();
                  updateRackSettings({
                    ...rackSettings,
                    hpfEnabled: true,
                    hpfCutoffHz: Math.max(HPF_MIN_HZ, hpfHz - step),
                  });
                  scheduleLivePreview();
                } else if (e.key === 'Enter' || e.key === ' ') {
                  e.preventDefault();
                  updateRackSettings({ ...rackSettings, hpfEnabled: !hpfEnabled });
                  scheduleLivePreview();
                }
              }}
            >
              <span className="spec-hpf-dot" aria-hidden="true" />
            </button>
          </div>
        </div>

        {wide ? (
          <div ref={pianoRulerRef} className="spec-piano-ruler" aria-hidden="true">
            {PIANO_OCTAVES.map((oct) => (
              <span
                key={oct.label}
                className="spec-piano-note"
                style={cssVars({ '--oct-x': `${(hzToNormX(oct.hz) * 100).toFixed(2)}%` })}
              >
                {oct.label}
              </span>
            ))}
          </div>
        ) : null}

        <div className="spec-legend" role="list" aria-label={isCkb ? 'کلیلی شەبەنگ' : 'Spectrum key'}>
          <LegendItem
            kind="orig"
            label={isCkb ? 'سەرەکی' : 'Original'}
            on={original !== null}
            hint={isCkb ? 'تێکڕای درێژخایەن' : 'long-term average'}
            offHint={isCkb ? 'بەردەست نییە' : 'not present'}
          />
          <LegendItem
            kind="clean"
            label={isCkb ? 'پاککراوە' : 'Cleaned'}
            on={cleaned !== null}
            hint={isCkb ? 'تێکڕای درێژخایەن' : 'long-term average'}
            offHint={isCkb ? 'بەردەست نییە' : 'not present'}
          />
          <LegendItem
            kind="removed"
            label={isCkb ? 'لابراو' : 'Removed'}
            on={hasRemoved}
            hint={
              isCkb
                ? `وزەی لابراو لە ${removedPct}% بانددا`
                : `energy taken out, original minus cleaned, across ${removedPct}% of the band`
            }
            offHint={
              both
                ? isCkb
                  ? 'هیچ وزەیەک لانەبراوە'
                  : 'nothing taken out — the cleaned curve does not sit below the original anywhere'
                : isCkb
                  ? 'بەردەست نییە'
                  : 'not present'
            }
          />
          <LegendItem
            kind="live"
            label={isCkb ? 'ڕاستەوخۆ' : 'Live'}
            on={playing}
            deck={abMode}
            hint={isCkb ? 'ئێستا لێدەدرێت' : 'playing now'}
            offHint={isCkb ? 'وەستاوە' : 'not present'}
          />
          <span className="meta" aria-hidden="true">
            1/12 oct
          </span>
        </div>
      </div>
    </>
  );
}
