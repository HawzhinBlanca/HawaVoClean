import { useEffect, useRef, useState } from 'react';
import { redoAction, undoAction } from '../state/actions';
import { useI18n } from '../state/i18n';
import { deriveEnginePhase, deriveWorkspacePhase } from '../state/machines';
import { useReducedMotion } from '../state/reducedMotion';
import { jobInFlight, useStore } from '../state/store';
import { Led, type LedState } from './Led';

const HOST_LABEL_EN: Record<string, string> = {
  resolve: 'RESOLVE',
  electron: 'DESKTOP',
  web: 'WEB',
};

const HOST_LABEL_CKB: Record<string, string> = {
  resolve: 'ڕیزۆڵڤ',
  electron: 'دێسکتۆپ',
  web: 'وێب',
};

/** Length of the readout cross-fade; must match `ix-txt-*` in interaction.css. */
const SWAP_MS = 240;

/**
 * Holds the previous reading for the length of the cross-fade so the two words
 * overlap instead of the slot going blank for a frame. Under reduced motion
 * there is no cross-fade, so nothing is held and the word simply changes.
 */
function useSwap(text: string, enabled: boolean): string | null {
  const [prev, setPrev] = useState<string | null>(null);
  const last = useRef(text);
  useEffect(() => {
    if (!enabled) setPrev(null);
  }, [enabled]);
  useEffect(() => {
    if (last.current === text) return;
    const before = last.current;
    last.current = text;
    if (!enabled) return;
    setPrev(before);
    const t = window.setTimeout(() => setPrev(null), SWAP_MS);
    return () => window.clearTimeout(t);
  }, [text, enabled]);
  return prev === text ? null : prev;
}

/** m:ss.d, the same shape the transport and the plate use. */
function fmtDur(sec: number): string {
  if (!Number.isFinite(sec) || sec < 0) return '—';
  const m = Math.floor(sec / 60);
  const r = sec - m * 60;
  return `${m}:${r.toFixed(1).padStart(4, '0')}`;
}

function signed(v: number, digits = 1): string {
  const s = v > 0 ? '+' : v < 0 ? '\u2212' : '\u00b1';
  return `${s}${Math.abs(v).toFixed(digits)}`;
}

function IconHistoryClock() {
  return (
    <svg
      width="13"
      height="13"
      viewBox="0 0 16 16"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.5"
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden="true"
      focusable="false"
    >
      <path d="M2.5 8a5.5 5.5 0 1 0 1.45-3.72" />
      <path d="M2.5 3.25v2.75h2.75" />
      <path d="M8 5.25v3l2 1.25" />
    </svg>
  );
}

function IconSparkle() {
  return (
    <svg
      width="12"
      height="12"
      viewBox="0 0 16 16"
      fill="currentColor"
      aria-hidden="true"
      focusable="false"
    >
      <path d="M8 1.25 9.65 6.35 14.75 8 9.65 9.65 8 14.75 6.35 9.65 1.25 8 6.35 6.35 8 1.25Z" />
    </svg>
  );
}

/**
 * B8 · master readout carried in the middle of the header chassis.
 */
function HeaderNow() {
  const source = useStore((s) => s.source);
  const original = useStore((s) => s.original);
  const cleaned = useStore((s) => s.cleaned);
  const cleanedPath = useStore((s) => s.cleanedPath);
  const analyzing = useStore((s) => s.analyzing);
  const upload = useStore((s) => s.upload);
  const job = useStore((s) => s.job);
  const report = useStore((s) => s.report);
  const { t, locale } = useI18n();
  const isCkb = locale === 'ckb';

  const phase = deriveWorkspacePhase({
    source,
    upload,
    analyzing,
    original,
    job,
    cleanedPath,
    report,
  });
  const status = job?.status ?? null;
  const state = status?.state ?? (job ? 'queued' : null);

  let tone = 'idle';
  let label = t.noClip;
  const facts: Array<{ k: string; v: string }> = [];

  if (phase === 'uploading' && upload) {
    tone = 'busy';
    label = t.uploading;
    facts.push({ k: t.clip, v: upload.name });
    facts.push({
      k: t.sent,
      v: `${Math.round((upload.total ? upload.loaded / upload.total : 0) * 100)}%`,
    });
  } else if (phase === 'analyzing') {
    tone = 'busy';
    label = t.analyzing;
    if (source) facts.push({ k: t.clip, v: source.name });
  } else if (phase === 'processing') {
    tone = 'busy';
    label = t.running;
    facts.push({ k: t.stage, v: status?.stage ?? 'working' });
    if (status?.unit) facts.push({ k: t.unit, v: `${status.unit.index} / ${status.unit.total}` });
    facts.push({ k: t.done, v: `${Math.round((status?.progress ?? 0) * 100)}%` });
  } else if (state === 'failed' || state === 'interrupted') {
    tone = 'fail';
    label = state === 'interrupted' ? (isCkb ? 'پچڕا' : 'Interrupted') : t.failed;
    facts.push({ k: t.reason, v: status?.error?.code ?? status?.message ?? 'unknown' });
  } else if (state === 'cancelled') {
    tone = 'idle';
    label = t.cancelled;
    if (source) facts.push({ k: t.clip, v: source.name });
  } else if (phase === 'reviewed' && report) {
    tone = 'done';
    label = t.done;
    const sum = report.summary;
    facts.push({ k: t.units, v: `${sum.enhanced ?? 0} / ${sum.units_total ?? 0}` });
    const li = original?.loudness.integrated_lufs;
    const lo = cleaned?.loudness.integrated_lufs;
    if (li !== null && li !== undefined && lo !== null && lo !== undefined) {
      facts.push({ k: t.lufs, v: signed(lo - li) });
    }
    const ni = original?.noise_floor_db;
    const no = cleaned?.noise_floor_db;
    if (ni !== null && ni !== undefined && no !== null && no !== undefined) {
      facts.push({ k: t.noise, v: `${signed(no - ni)} dB` });
    }
  } else if (phase === 'ready' && source && original) {
    tone = 'ready';
    label = t.armed;
    facts.push({ k: t.clip, v: source.name });
    facts.push({ k: t.length, v: fmtDur(original.duration_s) });
    facts.push({
      k: t.format,
      v: `${(original.sample_rate / 1000).toFixed(1)} kHz · ${original.channels === 1 ? t.mono : original.channels === 2 ? t.stereo : `${original.channels} ${t.channelsSuffix}`}`,
    });
  } else if (source) {
    tone = 'idle';
    label = t.noAnalysis;
    facts.push({ k: t.clip, v: source.name });
  }

  return (
    <div className="hdr-now" data-tone={tone}>
      <span className="hn-state">{label}</span>
      {facts.length > 0 ? (
        <span className="hn-facts">
          {facts.map((f) => (
            <span className="hn-kv" key={f.k}>
              <span className="hn-k">{f.k}</span>
              <span className="hn-v">{f.v}</span>
            </span>
          ))}
        </span>
      ) : null}
    </div>
  );
}

export function Header() {
  const host = useStore((s) => s.host);
  const engineStatus = useStore((s) => s.engineStatus);
  const engineVersion = useStore((s) => s.engineVersion);
  const engineOfflineSince = useStore((s) => s.engineOfflineSince);
  const engineNextProbeAt = useStore((s) => s.engineNextProbeAt);
  const engineProbing = useStore((s) => s.engineProbing);
  const source = useStore((s) => s.source);
  const upload = useStore((s) => s.upload);
  const original = useStore((s) => s.original);
  const cleanedPath = useStore((s) => s.cleanedPath);
  const report = useStore((s) => s.report);
  const job = useStore((s) => s.job);
  const analyzing = useStore((s) => s.analyzing);
  const workspaceMode = useStore((s) => s.workspaceMode);
  const setWorkspaceMode = useStore((s) => s.setWorkspaceMode);
  const assistantDrawerOpen = useStore((s) => s.assistantDrawerOpen);
  const setAssistantDrawerOpen = useStore((s) => s.setAssistantDrawerOpen);
  const modelsDrawerOpen = useStore((s) => s.modelsDrawerOpen);
  const setModelsDrawerOpen = useStore((s) => s.setModelsDrawerOpen);
  const historyDrawerOpen = useStore((s) => s.historyDrawerOpen);
  const setHistoryDrawerOpen = useStore((s) => s.setHistoryDrawerOpen);
  const rackUndo = useStore((s) => s.rackUndo);
  const overrideUndo = useStore((s) => s.overrideUndo);
  const spectralUndo = useStore((s) => s.spectralUndo);
  const running = useStore((s) => jobInFlight(s.job));
  const reduced = useReducedMotion() === true;
  const { locale, setLocale, t } = useI18n();
  const isCkb = locale === 'ckb';

  const canUndo =
    !running && (rackUndo.canUndo || overrideUndo.canUndo || spectralUndo.canUndo);
  const canRedo =
    !running && (rackUndo.canRedo || overrideUndo.canRedo || spectralUndo.canRedo);
  const editHistoryCount =
    Math.max(0, rackUndo.length - 1) +
    Math.max(0, overrideUndo.length - 1) +
    Math.max(0, spectralUndo.length - 1);

  const switchMode = (next: 'simple' | 'pro'): void => {
    if (next === workspaceMode) return;
    const doc = document as Document & { startViewTransition?: (cb: () => void) => void };
    if (!reduced && typeof doc.startViewTransition === 'function') {
      doc.startViewTransition(() => setWorkspaceMode(next));
    } else {
      setWorkspaceMode(next);
    }
  };

  const workspacePhase = deriveWorkspacePhase({
    source,
    upload,
    analyzing,
    original,
    job,
    cleanedPath,
    report,
  });
  const engine = deriveEnginePhase({
    engineStatus,
    engineVersion,
    engineOfflineSince,
    engineNextProbeAt,
    engineProbing,
  });
  const busy =
    workspacePhase === 'uploading' ||
    workspacePhase === 'analyzing' ||
    workspacePhase === 'processing';
  let led: LedState = 'off';
  let text = t.engineOffline;
  if (engine.phase === 'connecting') {
    led = 'busy';
    text = t.engineConnecting;
  } else if (engine.phase === 'ready') {
    led = busy ? 'busy' : 'ok';
    text = busy ? t.engineBusy : t.engineReady;
  } else {
    led = 'err';
    text = t.engineOffline;
  }

  const prev = useSwap(text, !reduced);

  return (
    <header className="panel header">
      <h1 className="wordmark">
        <span className="name">HAWAVOCLEAN</span>
        <span className="ver">v{__UI_VERSION__}</span>
      </h1>
      <div className="header-mid">
        <span className={`badge${host === 'resolve' ? ' accent' : ''}`}>
          {(isCkb ? HOST_LABEL_CKB[host] : HOST_LABEL_EN[host]) ?? (isCkb ? 'وێب' : 'WEB')}
        </span>
        <HeaderNow />
      </div>
      <div className="header-right">
        <div
          className="hdr-undo-group"
          role="group"
          aria-label={isCkb ? 'مێژووی دەستکاری' : 'History'}
        >
          <button
            type="button"
            className="hdr-undo-btn"
            disabled={!canUndo}
            onClick={undoAction}
            aria-label={`${t.undo} (Cmd+Z)`}
            title={`${t.undo} (⌘Z)`}
          >
            <span aria-hidden="true">↶</span>
          </button>
          <button
            type="button"
            className="hdr-undo-btn"
            disabled={!canRedo}
            onClick={redoAction}
            aria-label={`${t.redo} (Cmd+Shift+Z)`}
            title={`${t.redo} (⇧⌘Z)`}
          >
            <span aria-hidden="true">↷</span>
          </button>
          <button
            type="button"
            className={`hdr-undo-btn hdr-history-btn${historyDrawerOpen ? ' active' : ''}`}
            aria-expanded={historyDrawerOpen}
            aria-label={isCkb ? 'مێژووی دەستکاری' : 'Edit history'}
            title={isCkb ? 'کردنەوەی مێژووی دەستکاری' : 'Open edit history timeline'}
            onClick={() => setHistoryDrawerOpen(!historyDrawerOpen)}
          >
            <IconHistoryClock />
            {editHistoryCount > 0 ? (
              <span className="hdr-history-count mono" aria-hidden="true">
                {editHistoryCount}
              </span>
            ) : null}
          </button>
        </div>
        <div
          className="hdr-mode-group"
          role="group"
          aria-label={isCkb ? 'دۆخی کارکردن' : 'Workspace mode'}
        >
          <button
            type="button"
            className={`hdr-mode-btn${workspaceMode === 'simple' ? ' active' : ''}`}
            aria-pressed={workspaceMode === 'simple'}
            onClick={() => switchMode('simple')}
            title={t.modeSimpleTitle}
          >
            {t.modeSimple}
          </button>
          <button
            type="button"
            className={`hdr-mode-btn${workspaceMode === 'pro' ? ' active' : ''}`}
            aria-pressed={workspaceMode === 'pro'}
            onClick={() => switchMode('pro')}
            title={t.modeProTitle}
          >
            {t.modePro}
          </button>
        </div>
        <button
          type="button"
          className="hdr-ai-btn hdr-models-btn"
          aria-expanded={modelsDrawerOpen}
          aria-label={t.modelsLabel}
          title={t.modelsTitle}
          onClick={() => setModelsDrawerOpen(!modelsDrawerOpen)}
        >
          <span>{t.modelsLabel}</span>
        </button>
        <button
          type="button"
          className="hdr-ai-btn hdr-cmd-pill"
          aria-expanded={assistantDrawerOpen}
          aria-label={t.aiAssistant}
          title={t.aiAssistantTitle}
          onClick={() => setAssistantDrawerOpen(!assistantDrawerOpen)}
        >
          <span className="hdr-cmd-icon" aria-hidden="true">
            <IconSparkle />
          </span>
          <span className="hdr-cmd-label">{t.aiAssistant}</span>
          <span className="hdr-cmd-hint" aria-hidden="true">
            {isCkb ? 'بە چات داوا بکە…' : 'Ask AI…'}
          </span>
          <kbd className="hdr-ai-kbd" aria-hidden="true">
            ⌘K
          </kbd>
        </button>
        <button
          type="button"
          className="lang-toggle"
          onClick={() => setLocale(locale === 'en' ? 'ckb' : 'en')}
          aria-label={t.langToggleAria}
          title={t.langToggleAria}
          data-locale={locale}
        >
          {t.langToggleLabel}
        </button>
        <div className="engine" title={engineVersion ? `${text} · v${engineVersion}` : text}>
          <Led state={led} />
          <span className="txt">
            {prev ? (
              <span className="out" key={prev} aria-hidden="true">
                {prev}
              </span>
            ) : null}
            <span className="in" key={text}>
              {text}
            </span>
          </span>
          {engineVersion ? <span className="ver">v{engineVersion}</span> : null}
        </div>
      </div>
    </header>
  );
}
