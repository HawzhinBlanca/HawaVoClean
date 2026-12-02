// B6 · the engine is a separate process, and it can die. When it does, the
// only honest thing the screen can do is say so in words — a dark LED in the
// corner is a symptom, not a message — and then say the second, more important
// thing: that nothing was lost. Everything on screen is a local fact (the
// clip, its analysis, the report, the run list, the selection, the zoom), so
// the outage costs the user exactly the controls that need a live engine and
// nothing else.

import { useEffect, useState } from 'react';
import { retryEngineNow } from '../state/actions';
import { useI18n } from '../state/i18n';
import { deriveEnginePhase } from '../state/machines';
import { jobInFlight, useStore } from '../state/store';
import { IconWarn } from './Icons';

/** m:ss, or "a moment" for the first second of an outage. */
function fmtSince(ms: number, momentLabel: string, secondsShort: string): string {
  const s = Math.floor(ms / 1000);
  if (s < 1) return momentLabel;
  if (s < 60) return `${s} ${secondsShort}`;
  const m = Math.floor(s / 60);
  return `${m}:${String(s - m * 60).padStart(2, '0')}`;
}

/**
 * Ticks only while the banner is mounted — i.e. only while the engine is
 * actually gone — so a healthy session pays nothing for the countdown.
 */
function useTick(active: boolean): number {
  const [, setN] = useState(0);
  useEffect(() => {
    if (!active) return;
    const id = window.setInterval(() => setN((n) => (n + 1) % 1_000_000), 250);
    return () => window.clearInterval(id);
  }, [active]);
  return Date.now();
}

export function EngineBanner() {
  const { t } = useI18n();
  const engineStatus = useStore((s) => s.engineStatus);
  const engineVersion = useStore((s) => s.engineVersion);
  const engineOfflineSince = useStore((s) => s.engineOfflineSince);
  const engineNextProbeAt = useStore((s) => s.engineNextProbeAt);
  const engineProbing = useStore((s) => s.engineProbing);
  const job = useStore((s) => s.job);
  const source = useStore((s) => s.source);
  const report = useStore((s) => s.report);
  const history = useStore((s) => s.history);

  const engine = deriveEnginePhase({
    engineStatus,
    engineVersion,
    engineOfflineSince,
    engineNextProbeAt,
    engineProbing,
  });
  const down = engine.phase === 'offline_waiting' || engine.phase === 'offline_probing';
  const now = useTick(down);
  if (!down) return null;

  const { offlineSince, nextProbeAt } = engine;
  const probing = engine.phase === 'offline_probing';
  const inflight = jobInFlight(job);
  const wait = nextProbeAt === null ? 0 : Math.max(0, nextProbeAt - now);
  const nextIn = (wait / 1000).toFixed(1);

  const kept: string[] = [];
  if (source) kept.push(source.name);
  if (report) kept.push(t.ebItsReport);
  if (history.length > 0) {
    kept.push(`${history.length} ${history.length === 1 ? t.jhRunSingular : t.jhRunPlural}`);
  }

  return (
    <section className="panel offline-bar" aria-label={t.ebRegionAria}>
      <p className="sr-only" role="alert">
        {inflight ? t.ebAlertInflight : t.ebAlertIdle}
      </p>
      <span className="ob-glyph" aria-hidden="true">
        <IconWarn size={15} />
      </span>

      <div className="ob-copy">
        <h2 className="ob-title">
          {t.ebTitle}
          {offlineSince !== null ? (
            <span className="ob-age mono">
              {' '}· {fmtSince(now - offlineSince, t.ebMoment, t.ebSecondsShort)}
            </span>
          ) : null}
        </h2>
        <p className="ob-detail ob-long">
          {inflight
            ? t.ebLongInflight
            : kept.length > 0
              ? `${t.ebLongKeptPrefix}${kept.join(', ')}${kept.length === 1 ? t.ebLongKeptSingular : t.ebLongKeptPlural}`
              : t.ebLongEmpty}
        </p>
        <p className="ob-detail ob-short">
          {inflight ? t.ebShortInflight : t.ebShortIdle}
        </p>
      </div>

      <div className="ob-act">
        <span className={`ob-state${probing ? ' live' : ''}`}>
          {probing ? (
            t.ebReconnecting
          ) : (
            <>
              {t.ebRetryIn} <span className="mono">{nextIn}</span> {t.ebSecondsShort}
            </>
          )}
        </span>
        <button type="button" className="btn small ob-retry" onClick={retryEngineNow}>
          {t.ebRetryNow}
        </button>
      </div>
    </section>
  );
}
