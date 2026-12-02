// Per-unit inspection (goal box B4). The verdict strip says *what* happened;
// this panel says *why* — guard verdicts with their scores, the strength the
// core settled on, what finishing did, and the decision reason. With nothing
// selected it stays useful: a designed summary of the run.

import { useMemo } from 'react';
import {
  classifyDecision,
  decisionLabel,
  type GuardScoreValue,
  type UnitDecisionRecord,
} from '../api/types';
import { formatTime } from '../render/ticks';
import {
  applyUnitOverride,
  loopSelectedUnit,
  redoAction,
  undoAction,
} from '../state/actions';
import { useI18n, type Locale, type TranslationCatalog } from '../state/i18n';
import {
  channelName,
  clearSelection,
  orderedUnits,
  reportChannels,
  selectedIndex,
  stepUnit,
} from '../state/selection';
import { useStore } from '../state/store';
import { IconCancel } from './Icons';
import { RestorationCard } from './RestorationCard';

type ScoreKind = 'ratio' | 'ms' | 'count';

/** Known guard scores, in reading order; anything else is appended as-is. */
const SCORE_META: Record<string, { labelKey: keyof TranslationCatalog; kind: ScoreKind }> = {
  envelope_correlation: { labelKey: 'uiScoreEnvelopeCorr', kind: 'ratio' },
  consonant_retention: { labelKey: 'uiScoreConsonantKeep', kind: 'ratio' },
  hf_preservation_ratio: { labelKey: 'uiScoreHfPreserved', kind: 'ratio' },
  spectral_hole_score: { labelKey: 'uiScoreSpectralHoles', kind: 'ratio' },
  musical_noise_score: { labelKey: 'uiScoreMusicalNoise', kind: 'ratio' },
  mean_js_div: { labelKey: 'uiScoreJsDivMean', kind: 'ratio' },
  peak_js_div: { labelKey: 'uiScoreJsDivPeak', kind: 'ratio' },
  timing_drift_ms: { labelKey: 'uiScoreTimingDrift', kind: 'ms' },
  anchor_drift_ms: { labelKey: 'uiScoreAnchorDrift', kind: 'ms' },
  high_conf_anchors: { labelKey: 'uiScoreAnchorsHighConf', kind: 'count' },
  deleted_anchors: { labelKey: 'uiScoreAnchorsDeleted', kind: 'count' },
  substituted_anchors: { labelKey: 'uiScoreAnchorsSwapped', kind: 'count' },
  clipping_samples: { labelKey: 'uiScoreClippedSamples', kind: 'count' },
};

const SCORE_ORDER = Object.keys(SCORE_META);

function prettify(key: string): string {
  const s = key.replace(/_/g, ' ');
  return s.charAt(0).toUpperCase() + s.slice(1);
}

function metaFor(key: string, value: GuardScoreValue, t: TranslationCatalog): { label: string; kind: ScoreKind } {
  const known = SCORE_META[key];
  if (known) return { label: t[known.labelKey], kind: known.kind };
  if (typeof value === 'number' && value >= 0 && value <= 1 && !Number.isInteger(value)) {
    return { label: prettify(key), kind: 'ratio' };
  }
  return { label: prettify(key), kind: 'count' };
}

function formatScore(value: GuardScoreValue, kind: ScoreKind, t: TranslationCatalog): string {
  if (typeof value === 'boolean') return value ? t.uiYes : t.uiNo;
  if (typeof value === 'string') return value;
  if (!Number.isFinite(value)) return '—';
  if (kind === 'ms') return `${value.toFixed(1)} ms`;
  if (kind === 'count') return Number.isInteger(value) ? String(value) : value.toFixed(1);
  return value.toFixed(3);
}

/** 0..1 scores get a bar; everything else keeps the column but stays empty. */
function barFraction(value: GuardScoreValue, kind: ScoreKind): number | null {
  if (kind !== 'ratio' || typeof value !== 'number' || !Number.isFinite(value)) return null;
  if (value < 0) return 0;
  return Math.min(1, value);
}

function verdictTone(verdict: string | null | undefined): 'pass' | 'fail' | 'none' {
  if (!verdict) return 'none';
  const v = verdict.toLowerCase();
  if (v.includes('pass')) return 'pass';
  if (v.includes('fail') || v.includes('revert') || v.includes('error')) return 'fail';
  return 'none';
}

function localizedVerdict(verdict: string | null | undefined, locale: Locale, t: TranslationCatalog): string {
  if (!verdict) return t.uiNotRun;
  if (locale === 'en') return verdict;
  const v = verdict.toLowerCase();
  if (v === 'pass' || v === 'passed') return t.uiVerdictPass;
  if (v === 'fail' || v === 'failed') return t.uiVerdictFail;
  if (v === 'warn' || v === 'warning') return t.uiVerdictWarn;
  if (v === 'inconclusive') return t.uiVerdictInconclusive;
  if (v === 'error') return t.uiVerdictError;
  return verdict;
}

function localizedDecision(decision: string, locale: Locale, t: TranslationCatalog): string {
  if (locale === 'en') return decisionLabel(decision);
  switch (decision) {
    case 'enhanced':
      return t.uiDecisionEnhanced;
    case 'original_reverted':
      return t.uiDecisionReverted;
    case 'original_continuity':
      return t.uiDecisionContinuity;
    case 'original_unverified':
      return t.uiDecisionUnverified;
    case 'original_error':
      return t.uiDecisionError;
    case 'original_no_speech':
      return t.uiDecisionNoSpeech;
    default:
      return decisionLabel(decision);
  }
}

interface ScoreTableProps {
  title: string;
  verdict: string | null | undefined;
  scores: Record<string, GuardScoreValue> | undefined;
}

function ScoreTable({ title, verdict, scores }: ScoreTableProps) {
  const { t, locale } = useI18n();
  const entries = useMemo(() => {
    if (!scores) return [];
    const keys = Object.keys(scores);
    const known = SCORE_ORDER.filter((k) => k in scores);
    const rest = keys.filter((k) => !(k in SCORE_META)).sort();
    return [...known, ...rest].map((k) => {
      const value = scores[k] as GuardScoreValue;
      const meta = metaFor(k, value, t);
      return { key: k, meta, value };
    });
  }, [scores, t]);

  const tone = verdictTone(verdict);
  return (
    <div className={`insp-guard tone-${tone}`}>
      <div className="insp-guard-head">
        <span className="caps">{title}</span>
        <span className={`insp-verdict tone-${tone}`}>{localizedVerdict(verdict, locale, t)}</span>
      </div>
      {entries.length ? (
        <div className="insp-scores" role="table" aria-label={`${title} ${t.uiScoresSuffix}`}>
          {entries.map(({ key, meta, value }) => {
            const frac = barFraction(value, meta.kind);
            return (
              <div className="insp-score" role="row" key={key}>
                {/* D1 · the label is the row's header, not another cell —
                    a screen reader reading down the value column then has
                    something to say each value *is*. */}
                <span className="k" role="rowheader" title={key}>
                  {meta.label}
                </span>
                <span className="bar" role="cell" aria-hidden="true">
                  {frac === null ? (
                    <i className="none" />
                  ) : (
                    <i className="fill" style={{ width: `${(frac * 100).toFixed(1)}%` }} />
                  )}
                </span>
                <span className="v mono" role="cell">
                  {formatScore(value, meta.kind, t)}
                </span>
              </div>
            );
          })}
        </div>
      ) : (
        <div className="insp-none">{t.uiNoScores}</div>
      )}
    </div>
  );
}

function Row({ k, v, title }: { k: string; v: string; title?: string }) {
  return (
    <div className="insp-row">
      <span className="k">{k}</span>
      <span className="v mono" title={title}>
        {v}
      </span>
    </div>
  );
}

function Summary() {
  const { t } = useI18n();
  const report = useStore((s) => s.report);
  const original = useStore((s) => s.original);
  const cleaned = useStore((s) => s.cleaned);
  const analyzing = useStore((s) => s.analyzing);
  const source = useStore((s) => s.source);

  const s = report?.summary;
  const total = s?.units_total ?? 0;
  const enhanced = s?.enhanced ?? 0;
  const reverted = (s?.reverted ?? 0) + (s?.continuity_reverted ?? 0) + (s?.unverified ?? 0);
  const errored = s?.error_passthrough ?? 0;
  const bypassed = s?.no_speech ?? 0;

  const inLufs = original?.loudness.integrated_lufs ?? report?.input.integrated_lufs ?? null;
  const outLufs = cleaned?.loudness.integrated_lufs ?? report?.output.integrated_lufs ?? null;
  const delta =
    typeof inLufs === 'number' && typeof outLufs === 'number' ? outLufs - inLufs : null;

  const hint = report
    ? t.uiHintSelectUnit
    : analyzing
      ? t.uiHintAnalyzing
      : source
        ? t.uiHintProcess
        : t.uiHintLoad;

  return (
    <div className="insp-empty">
      <div className="insp-empty-lead">
        <span className="caps">{t.uiRunSummary}</span>
        <span className="msg">{hint}</span>
        <span className="keys">
          <span className="chunk">
            <kbd>[</kbd>
            <kbd>]</kbd>
            <span>{t.uiStepUnits}</span>
          </span>
          <span className="chunk">
            <kbd>?</kbd>
            <span>{t.uiAllShortcuts}</span>
          </span>
        </span>
      </div>
      <div className="insp-stats">
        <div className="stat enhanced">
          <b className="mono">{report ? enhanced : '—'}</b>
          <span className="caps">{t.uiStatEnhanced}</span>
        </div>
        <div className="stat reverted">
          <b className="mono">{report ? reverted : '—'}</b>
          <span className="caps">{t.uiStatReverted}</span>
        </div>
        <div className="stat bypass">
          <b className="mono">{report ? bypassed : '—'}</b>
          <span className="caps">{t.uiStatBypassed}</span>
        </div>
        {report && errored > 0 ? (
          <div className="stat error">
            <b className="mono">{errored}</b>
            <span className="caps">{t.uiStatErrored}</span>
          </div>
        ) : null}
        <div className="stat units">
          <b className="mono">{report ? total : '—'}</b>
          <span className="caps">{t.units}</span>
        </div>
        <div className="stat lufs">
          <b className="mono">
            {delta === null
              ? '—'
              : `${delta > 0 ? '+' : delta < 0 ? '−' : '±'}${Math.abs(delta).toFixed(1)}`}
          </b>
          <span className="caps">{t.uiStatLufsDelta}</span>
        </div>
      </div>
      {report?.restoration ? <RestorationCard rest={report.restoration} /> : null}
    </div>
  );
}

function Detail({
  unit,
  index,
  total,
  channels,
}: {
  unit: UnitDecisionRecord;
  index: number;
  total: number;
  channels: number[];
}) {
  const { t, locale } = useI18n();
  const unitOverrides = useStore((s) => s.unitOverrides);
  const overrideUndo = useStore((s) => s.overrideUndo);
  const rackUndo = useStore((s) => s.rackUndo);

  const cls = classifyDecision(unit.final_decision);
  const multi = channels.length > 1;
  const name = channelName(unit.channel, channels);
  const dur = unit.end_time_s - unit.start_time_s;
  const strength = typeof unit.chosen_strength === 'number' ? unit.chosen_strength : null;
  const actions = unit.finish_actions ?? [];
  const activeOverride =
    unitOverrides[unit.unit_id] ??
    (unit.manual_override === 'force_original' || unit.manual_override === 'force_enhanced'
      ? unit.manual_override
      : 'auto');
  const canUndo = overrideUndo.canUndo || rackUndo.canUndo;
  const canRedo = overrideUndo.canRedo || rackUndo.canRedo;
  const hasHistory = canUndo || canRedo;

  return (
    <div className="insp-detail-wrap">
      <div className="insp-override-bar" role="group" aria-label={t.uiUnitActionsAria}>
        <button
          type="button"
          className="insp-action-btn"
          onClick={() => loopSelectedUnit(unit)}
          aria-label={`${t.uiLoopUnit} ${unit.unit_id}`}
          title={t.uiLoopUnitTitle}
        >
          {t.uiLoopUnit}
        </button>
        <button
          type="button"
          className={`insp-action-btn${activeOverride === 'force_original' ? ' on' : ''}`}
          aria-pressed={activeOverride === 'force_original'}
          aria-label={`${t.uiKeepOriginalAriaPrefix} ${unit.unit_id}`}
          title={t.uiKeepOriginalTitle}
          onClick={() => void applyUnitOverride(unit.unit_id, 'force_original')}
        >
          {t.uiKeepOriginal}
        </button>
        <button
          type="button"
          className={`insp-action-btn${activeOverride === 'force_enhanced' ? ' on' : ''}`}
          aria-pressed={activeOverride === 'force_enhanced'}
          aria-label={`${t.uiForceCleanedAriaPrefix} ${unit.unit_id}`}
          title={t.uiForceCleanedTitle}
          onClick={() => void applyUnitOverride(unit.unit_id, 'force_enhanced')}
        >
          {t.uiForceCleaned}
        </button>
        <button
          type="button"
          className={`insp-action-btn${activeOverride === 'auto' ? ' on' : ''}`}
          aria-pressed={activeOverride === 'auto'}
          aria-label={`${t.uiResetAutoAriaPrefix} ${unit.unit_id} ${t.uiResetAutoAriaSuffix}`}
          title={t.uiResetAutoTitle}
          onClick={() => void applyUnitOverride(unit.unit_id, 'auto')}
        >
          {t.uiResetAuto}
        </button>
        {hasHistory ? (
          <div className="insp-history-btns" role="group" aria-label={t.uiHistoryAria}>
            <button
              type="button"
              className="insp-action-btn"
              disabled={!canUndo}
              onClick={undoAction}
              aria-label={t.uiUndoAria}
              title={t.uiUndoTitle}
            >
              {t.undo}
            </button>
            <button
              type="button"
              className="insp-action-btn"
              disabled={!canRedo}
              onClick={redoAction}
              aria-label={t.uiRedoAria}
              title={t.uiRedoTitle}
            >
              {t.redo}
            </button>
          </div>
        ) : null}
      </div>
      <div className="insp-grid">
      <div className="insp-col insp-ident">
        <div className="insp-idhead">
          {multi ? (
            <span className={`insp-chan lane-${channels.indexOf(unit.channel)}`} title={name.long}>
              {name.short}
            </span>
          ) : null}
          <span className="uid mono">
            {t.uiUnitPrefix} {String(unit.unit_id).padStart(2, '0')}
            <span className="of"> · {index + 1}/{total}</span>
          </span>
          <span className={`pill ${cls}`}>{localizedDecision(unit.final_decision, locale, t)}</span>
        </div>
        <Row
          k={t.uiRowChannel}
          v={multi ? `${name.short} · ${name.long.replace(/ channel$/, '')}` : String(unit.channel)}
          title={`${t.uiChannelIndexPrefix} ${unit.channel}`}
        />
        <Row
          k={t.uiRowRange}
          v={`${formatTime(unit.start_time_s, true)} → ${formatTime(unit.end_time_s, true)}`}
          title={`${unit.start_time_s.toFixed(3)} s → ${unit.end_time_s.toFixed(3)} s`}
        />
        <Row k={t.uiRowDuration} v={`${dur.toFixed(2)} s`} title={`${unit.start_sample} → ${unit.end_sample} ${t.uiSamplesSuffix}`} />
        <Row k={t.uiRowSpeech} v={unit.is_speech ? t.uiYes : t.uiNo} />
        <Row
          k={t.uiRowRuntime}
          v={typeof unit.runtime_ms === 'number' ? `${Math.round(unit.runtime_ms)} ms` : '—'}
        />
        <div className="insp-row strength">
          <span className="k">{t.uiRowStrength}</span>
          <span className="strength-bar" aria-hidden="true">
            <i style={{ width: `${Math.max(0, Math.min(1, strength ?? 0)) * 100}%` }} />
          </span>
          <span className="v mono">{strength === null ? '—' : strength.toFixed(2)}</span>
        </div>
        <div className="insp-finish">
          <span className="caps">{t.uiRowFinishing}</span>
          <span className="preset">{unit.finish_preset_applied ?? t.uiNone}</span>
          <div className="chips">
            {actions.length ? (
              actions.map((a) => (
                <span className="chip" key={a} title={a}>
                  {a}
                </span>
              ))
            ) : (
              <span className="chip empty">{t.uiNoActions}</span>
            )}
          </div>
        </div>
        {unit.decision_reason ? (
          <div className="insp-reason">
            <span className="caps">{t.reason}</span>
            <p>{unit.decision_reason}</p>
          </div>
        ) : null}
      </div>
      <ScoreTable title={t.uiGuardA} verdict={unit.guard_a_verdict} scores={unit.guard_a_scores} />
      {unit.guard_b_verdict || unit.guard_b_scores ? (
        <ScoreTable title={t.uiGuardB} verdict={unit.guard_b_verdict} scores={unit.guard_b_scores} />
      ) : (
        <div className="insp-guard tone-none">
          <div className="insp-guard-head">
            <span className="caps">{t.uiGuardB}</span>
            <span className="insp-verdict tone-none">{t.uiNotRun}</span>
          </div>
          <div className="insp-none">
            {t.uiGuardBNotRunDesc}
          </div>
        </div>
      )}
      </div>
    </div>
  );
}

export function UnitInspector() {
  const { t } = useI18n();
  const selected = useStore((s) => s.selectedUnit);
  const report = useStore((s) => s.report);
  const setShortcutsOpen = useStore((s) => s.setShortcutsOpen);

  const ordered = useMemo(() => orderedUnits(), [report]);
  const channels = useMemo(() => reportChannels(report?.units ?? []), [report]);
  const index = selected ? selectedIndex(ordered) : -1;
  const canStep = ordered.length > 0;
  const selName = selected && channels.length > 1 ? channelName(selected.channel, channels) : null;

  return (
    <section
      className="panel inspector"
      aria-label={t.uiTitle}
      data-selected={selected ? 'true' : 'false'}
    >
      <div className="panel-head">
        <h2 className="panel-title">
          <span>{t.uiTitle}</span>
          {selected ? (
            <span className="sub">
              · {t.uiUnitOfPrefix} {index >= 0 ? index + 1 : '?'} {t.uiOf} {ordered.length}
              {selName ? ` · ${selName.short}` : ''}
            </span>
          ) : null}
        </h2>
        <div className="insp-tools">
          <button
            type="button"
            className="insp-step"
            onClick={() => stepUnit(-1)}
            disabled={!canStep}
            title={t.uiPrevUnitTitle}
            aria-label={t.uiPrevUnitAria}
          >
            [
          </button>
          <button
            type="button"
            className="insp-step"
            onClick={() => stepUnit(1)}
            disabled={!canStep}
            title={t.uiNextUnitTitle}
            aria-label={t.uiNextUnitAria}
          >
            ]
          </button>
          <button
            type="button"
            className="insp-clear"
            onClick={clearSelection}
            disabled={!selected}
            title={t.uiClearSelectionTitle}
            aria-label={t.uiClearSelectionAria}
          >
            <IconCancel size={12} />
          </button>
          <button
            type="button"
            className="insp-keys"
            onClick={() => setShortcutsOpen(true)}
            title={t.uiShortcutsTitle}
          >
            <span className="qm">?</span>
            <span className="lbl">{t.uiKeysBtn}</span>
          </button>
        </div>
      </div>
      <div className="insp-body" tabIndex={0} role="group" aria-label={t.uiDetailAria}>
        {selected ? (
          <Detail
            unit={selected}
            index={index >= 0 ? index : 0}
            total={ordered.length}
            channels={channels}
          />
        ) : (
          <Summary />
        )}
      </div>
    </section>
  );
}
