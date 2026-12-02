import { useI18n } from '../state/i18n';
import { useStore } from '../state/store';

interface TileProps {
  label: string;
  unit: string;
  orig: number | null | undefined;
  clean: number | null | undefined;
  hasCleaned: boolean;
  /** 'lower' → a drop is good (noise floor); 'higher' → a rise is good; 'none' → neutral */
  better: 'lower' | 'higher' | 'none';
  digits?: number;
}

function fmt(v: number | null | undefined, digits: number): string {
  if (v === null || v === undefined || !Number.isFinite(v)) return '—';
  return v.toFixed(digits);
}

function Tile({ label, unit, orig, clean, hasCleaned, better, digits = 1 }: TileProps) {
  const { t } = useI18n();
  const hasOrig = orig !== null && orig !== undefined && Number.isFinite(orig);
  const hasClean = hasCleaned && clean !== null && clean !== undefined && Number.isFinite(clean);
  let delta: number | null = null;
  if (hasOrig && hasClean) delta = (clean as number) - (orig as number);
  let deltaCls = '';
  if (delta !== null && Math.abs(delta) >= 0.05 && better !== 'none') {
    const improved = better === 'lower' ? delta < 0 : delta > 0;
    deltaCls = improved ? ' good' : ' bad';
  }
  const deltaText =
    delta !== null ? `${delta > 0 ? '+' : delta < 0 ? '−' : '±'}${Math.abs(delta).toFixed(digits)}` : null;
  const dataState = hasClean ? 'ab' : hasOrig ? 'single' : 'empty';
  const say = hasClean
    ? `${label}: ${fmt(clean, digits)} ${unit}, ${t.mtSayFrom} ${fmt(orig, digits)} ${unit}, ${t.mtSayChange} ${deltaText ?? '—'} ${unit}`
    : hasOrig
      ? `${label}: ${fmt(orig, digits)} ${unit}, ${t.mtSayOriginalOnly}`
      : `${label}: ${t.mtSayNotMeasured}`;
  return (
    <div className="tile" data-state={dataState} role="group" aria-label={say}>
      <div className="k" aria-hidden="true">
        {label}
      </div>
      <div className="vals" aria-hidden="true">
        {hasClean ? (
          <span className="clean">{fmt(clean, digits)}</span>
        ) : hasOrig ? (
          <span className="single">{fmt(orig, digits)}</span>
        ) : (
          <span className="none">—</span>
        )}
        <span className="unit">{unit}</span>
      </div>
      <div className="sub" aria-hidden="true">
        {hasClean ? (
          <>
            <span className="orig" title={t.original}>
              {fmt(orig, digits)}
            </span>
            <span className="op" aria-hidden="true">
              Δ
            </span>
            <span className={`delta${deltaCls}`} title={t.mtChangeTitle}>
              {deltaText ?? '—'}
            </span>
          </>
        ) : hasOrig ? (
          <span className="tag">{t.mtOriginalTag}</span>
        ) : (
          <span className="skel" aria-hidden="true" />
        )}
      </div>
    </div>
  );
}

export function MetricsTiles() {
  const { t } = useI18n();
  const original = useStore((s) => s.original);
  const cleaned = useStore((s) => s.cleaned);
  const hasCleaned = Boolean(cleaned);
  return (
    <div className="metrics" role="group" aria-label={t.mtGroupAria}>
      <Tile
        label={t.mtIntegrated}
        unit="LUFS"
        orig={original?.loudness.integrated_lufs}
        clean={cleaned?.loudness.integrated_lufs}
        hasCleaned={hasCleaned}
        better="none"
      />
      <Tile
        label={t.mtTruePeak}
        unit="dBTP"
        orig={original?.loudness.true_peak_dbtp}
        clean={cleaned?.loudness.true_peak_dbtp}
        hasCleaned={hasCleaned}
        better="none"
      />
      <Tile
        label={t.mtNoiseFloor}
        unit="dB"
        orig={original?.noise_floor_db}
        clean={cleaned?.noise_floor_db}
        hasCleaned={hasCleaned}
        better="lower"
      />
    </div>
  );
}
