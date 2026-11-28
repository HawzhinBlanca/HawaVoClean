// B5 · the session's memory. Every run that reaches a terminal state is kept
// here with everything needed to put it back on screen — its report, its
// analyses, the paths of its artefacts — so re-selecting one is a state
// restore, not a re-run: nothing is decoded again.

import { selectRun } from '../state/actions';
import { useI18n, type Locale, type TranslationCatalog } from '../state/i18n';
import { unitNoun, unitsEnhanced } from '../state/plural';
import { HISTORY_LIMIT, useStore, type HistoryEntry } from '../state/store';
import { IconCancel, IconCheck, IconWarn } from './Icons';

function localizedHistoryProfile(profile: string, locale: Locale, t: TranslationCatalog): string {
  if (locale === 'en') {
    return profile === 'studio_pro'
      ? 'Studio Pro'
      : profile === 'dereverb'
        ? 'Dereverb'
        : profile;
  }
  switch (profile) {
    case 'studio_pro':
      return t.profileStudioPro;
    case 'dereverb':
      return t.profileDereverb;
    case 'studio':
      return t.profileStudio;
    case 'lowband':
      return t.profileLowband;
    case 'production':
      return t.profileProduction;
    default:
      return profile;
  }
}

function clockOf(at: number): string {
  const d = new Date(at);
  const p = (n: number): string => String(n).padStart(2, '0');
  return `${p(d.getHours())}:${p(d.getMinutes())}:${p(d.getSeconds())}`;
}

function fmtRuntime(ms: number | null): string {
  if (ms === null || !Number.isFinite(ms)) return '—';
  const s = ms / 1000;
  if (s < 60) return `${s.toFixed(1)} s`;
  const m = Math.floor(s / 60);
  return `${m}:${(s - m * 60).toFixed(0).padStart(2, '0')}`;
}

/** The LUFS move, signed, or an em-dash when either end is missing. */
function lufsDelta(e: HistoryEntry): string {
  if (e.lufsIn === null || e.lufsOut === null) return '—';
  const d = e.lufsOut - e.lufsIn;
  const sign = d > 0 ? '+' : d < 0 ? '−' : '±';
  return `${sign}${Math.abs(d).toFixed(1)}`;
}

function OutcomeMark({ outcome }: { outcome: HistoryEntry['outcome'] }) {
  if (outcome === 'done') return <IconCheck size={11} />;
  if (outcome === 'failed') return <IconWarn size={11} />;
  return <IconCancel size={11} />;
}

function Row({
  entry,
  current,
  blocked,
}: {
  entry: HistoryEntry;
  current: boolean;
  blocked: string | null;
}) {
  const { t, locale } = useI18n();
  const units =
    entry.enhanced !== null && entry.unitsTotal !== null
      ? `${entry.enhanced}/${entry.unitsTotal}`
      : '—';
  const separation = entry.report?.separation;
  const profileDisplay = localizedHistoryProfile(entry.profile, locale, t);
  const processingLabel = separation
    ? (separation.operation === 'extract' ? t.jhExtract : t.jhRemove)
    : entry.status?.mode === 'separate' ? t.jhSeparation : profileDisplay;

  const flag = entry.supersededBy
    ? t.jhSuperseded
    : entry.artifacts && !entry.artifacts.master
      ? (entry.artifacts.flag ?? t.jhFileGone)
      : null;
  const flagWhy = entry.supersededBy
    ? t.jhSupersededWhy
    : entry.artifacts?.reason
      ? `${entry.artifacts.reason} ${t.jhArtifactRetrySuffix}`
      : null;
  const unitSummarySpoken =
    entry.enhanced !== null && entry.unitsTotal !== null
      ? separation
        ? t.jhSeparatedListen
        : locale === 'en'
          ? unitsEnhanced(entry.enhanced, entry.unitsTotal)
          : `${entry.enhanced}/${entry.unitsTotal} ${t.aaDoneUnitsEnhanced}`
      : t.jhUnitsNotCounted;
  const say = [
    entry.inputName || t.jhClipFallback,
    current ? t.jhCurrentlyOnScreen : null,
    separation ? `${processingLabel} ${separation.prompt}` : processingLabel,
    entry.outcome === 'done'
      ? `${unitSummarySpoken}, ${t.jhLufsChange} ${lufsDelta(entry)}, ${t.jhTook} ${fmtRuntime(entry.durationMs)}`
      : entry.outcome === 'failed'
        ? `${t.bqFailedLower}: ${entry.error || t.jhUnknownError}`
        : t.bqCancelledLower,
    `${t.jhAtTime} ${clockOf(entry.at)}`,
    flagWhy,
    blocked ? t.jhUnavailableOffline : null,
  ]
    .filter(Boolean)
    .join(', ');
  return (
    <button
      type="button"
      className="hist-row"
      data-current={current ? 'true' : 'false'}
      data-outcome={entry.outcome}
      data-flag={flag ? 'true' : undefined}
      aria-label={say}
      aria-current={current ? 'true' : undefined}
      aria-disabled={blocked ? 'true' : undefined}
      onClick={() => {
        if (blocked) return;
        void selectRun(entry.jobId);
      }}
      title={
        blocked ??
        flagWhy ??
        (entry.outcome === 'failed' && entry.error
          ? `${entry.inputName} — ${entry.error}`
          : `${entry.inputName} → ${entry.outputPath || t.jhNoOutput}`)
      }
    >
      <span className="hist-rail" aria-hidden="true" />
      <span className="hist-line1">
        <span className="hist-mark" aria-hidden="true">
          <OutcomeMark outcome={entry.outcome} />
        </span>
        <span className="hist-name">{entry.inputName || t.jhClipFallback}</span>
        {current ? <span className="hist-now">{t.jhOnScreen}</span> : null}
        {flag ? <span className="hist-flag">{flag}</span> : null}
      </span>
      <span className="hist-line2">
        <span className="hist-profile">{processingLabel}</span>
        {entry.outcome === 'done' ? (
          <>
            <span className="hist-kv">
              <span className="hist-v mono">{separation ? t.jhStem : units}</span>
              <span className="hist-k">
                {separation
                  ? t.jhSelected
                  : locale === 'en'
                    ? unitNoun(entry.unitsTotal ?? 0)
                    : t.seUnitsLower}
              </span>
            </span>
            <span className="hist-kv">
              <span className="hist-v mono">{lufsDelta(entry)}</span>
              <span className="hist-k">{t.uiStatLufsDelta}</span>
            </span>
            <span className="hist-kv">
              <span className="hist-v mono">{fmtRuntime(entry.durationMs)}</span>
              <span className="hist-k">{t.jhTook}</span>
            </span>
          </>
        ) : (
          <span className="hist-why">
            {entry.outcome === 'failed' ? entry.error || t.bqFailedLower : t.bqCancelledLower}
          </span>
        )}
        <span className="hist-clock mono">{clockOf(entry.at)}</span>
      </span>
    </button>
  );
}

export function JobHistory() {
  const { t } = useI18n();
  const history = useStore((s) => s.history);
  const currentRunId = useStore((s) => s.currentRunId);
  const engineReady = useStore((s) => s.engineStatus === 'ready');
  const blocked = engineReady ? null : t.jhEngineOffline;

  return (
    <section
      className="panel history"
      aria-label={t.jhTitle}
      data-empty={history.length === 0 ? 'true' : 'false'}
    >
      <div className="panel-head">
        <h2 className="panel-title">
          <span>{t.jhTitle}</span>
          {history.length > 0 ? (
            <span className="sub">
              · {history.length} {t.uiOf} {HISTORY_LIMIT} {t.jhKeptSuffix}
            </span>
          ) : null}
        </h2>
      </div>
      <div className="hist-body">
        {history.length === 0 ? (
          <div className="hist-empty">
            <p className="msg">{t.jhEmptyMsg}</p>
            <p className="sub">{t.jhEmptySub}</p>
          </div>
        ) : (
          <ul
            className="hist-list"
            aria-label={`${history.length} ${history.length === 1 ? t.jhRunSingular : t.jhRunPlural}, ${t.jhNewestFirst}`}
          >
            {history.map((e) => (
              <li key={e.jobId}>
                <Row entry={e} current={e.jobId === currentRunId} blocked={blocked} />
              </li>
            ))}
          </ul>
        )}
      </div>
    </section>
  );
}
