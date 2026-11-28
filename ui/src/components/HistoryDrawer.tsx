import { useState } from 'react';
import {
  jumpToOverrideHistory,
  jumpToRackHistory,
  jumpToSpectralHistory,
  redoAction,
  undoAction,
} from '../state/actions';
import { useI18n } from '../state/i18n';
import { jobInFlight, useStore } from '../state/store';
import type { UndoHistoryEntry } from '../state/undoStack';

type HistoryDomain = 'all' | 'rack' | 'override' | 'spectral';

function formatClock(timestamp: number): string {
  if (!Number.isFinite(timestamp)) return '—';
  const d = new Date(timestamp);
  const hh = String(d.getHours()).padStart(2, '0');
  const mm = String(d.getMinutes()).padStart(2, '0');
  const ss = String(d.getSeconds()).padStart(2, '0');
  return `${hh}:${mm}:${ss}`;
}

function localizeEntryLabel(
  label: string | undefined,
  index: number,
  domain: 'rack' | 'override' | 'spectral',
  isCkb: boolean,
): string {
  if (!label) {
    if (index === 0) {
      if (domain === 'rack') return isCkb ? 'ڕێکخستنە سەرەتاییەکان' : 'Initial rack settings';
      if (domain === 'override') return isCkb ? 'بڕیارە سەرەتاییەکانی یەکەکان' : 'Initial unit decisions';
      return isCkb ? 'دەنگە سەرەکییەکە' : 'Initial audio';
    }
    return isCkb ? `هەنگاوی ${index}` : `Step ${index}`;
  }
  if (!isCkb) return label;
  if (label === 'Initial rack settings') return 'ڕێکخستنە سەرەتاییەکان';
  if (label === 'Initial unit decisions') return 'بڕیارە سەرەتاییەکانی یەکەکان';
  if (label === 'Initial audio') return 'دەنگە سەرەکییەکە';
  if (label === 'Pre-repair cleaned audio') return 'دەنگی پاککراوەی پێش چاککردن';
  if (label === 'Studio Rack update') return 'نوێکردنەوەی ستۆدیۆ ڕاک';
  return label;
}

interface TimelineSectionProps<T> {
  heading: string;
  domain: 'rack' | 'override' | 'spectral';
  entries: readonly UndoHistoryEntry<T>[];
  disabled: boolean;
  isCkb: boolean;
  onJump: (index: number) => void;
}

function TimelineSection<T>({
  heading,
  domain,
  entries,
  disabled,
  isCkb,
  onJump,
}: TimelineSectionProps<T>) {
  return (
    <section className="hd-section" aria-label={heading}>
      <div className="hd-section-head">
        <h3 className="hd-section-title">{heading}</h3>
        <span className="hd-section-count mono" dir="ltr">
          {entries.length}
        </span>
      </div>
      <ol className="hd-list">
        {entries.map((entry) => {
          const title = localizeEntryLabel(entry.label, entry.index, domain, isCkb);
          const stepNumber = entry.index + 1;
          return (
            <li
              key={`${domain}-${entry.index}`}
              className={`hd-item${entry.isCurrent ? ' current' : ''}${entry.isFuture ? ' future' : ''}`}
            >
              <button
                type="button"
                className="hd-step"
                disabled={disabled}
                aria-current={entry.isCurrent ? 'step' : undefined}
                onClick={() => onJump(entry.index)}
                title={
                  entry.isCurrent
                    ? isCkb
                      ? 'دۆخی ئێستا'
                      : 'Current active state'
                    : isCkb
                      ? `گەڕانەوە بۆ هەنگاوی ${stepNumber}`
                      : `Jump to step ${stepNumber}: ${title}`
                }
              >
                <span className="hd-rail" aria-hidden="true">
                  <span className="hd-dot" />
                </span>
                <span className="hd-copy">
                  <span className="hd-label">{title}</span>
                  {entry.detail ? <span className="hd-detail">{entry.detail}</span> : null}
                </span>
                <span className="hd-meta">
                  {entry.isCurrent ? (
                    <span className="hd-pill current">{isCkb ? 'ئێستا' : 'Current'}</span>
                  ) : entry.isFuture ? (
                    <span className="hd-pill future">{isCkb ? 'دووبارە' : 'Redo'}</span>
                  ) : (
                    <span className="hd-step-num mono" dir="ltr">
                      #{stepNumber}
                    </span>
                  )}
                  <time className="hd-time mono" dir="ltr">
                    {formatClock(entry.timestamp)}
                  </time>
                </span>
              </button>
            </li>
          );
        })}
      </ol>
    </section>
  );
}

export function HistoryDrawer() {
  const { locale, t } = useI18n();
  const isCkb = locale === 'ckb';
  const rackUndo = useStore((s) => s.rackUndo);
  const overrideUndo = useStore((s) => s.overrideUndo);
  const spectralUndo = useStore((s) => s.spectralUndo);
  const running = useStore((s) => jobInFlight(s.job));
  const report = useStore((s) => s.report);

  const [filter, setFilter] = useState<HistoryDomain>('all');

  const canUndo = !running && (rackUndo.canUndo || overrideUndo.canUndo || spectralUndo.canUndo);
  const canRedo = !running && (rackUndo.canRedo || overrideUndo.canRedo || spectralUndo.canRedo);

  const rackEntries = rackUndo.entries;
  const overrideEntries = overrideUndo.entries;
  const spectralEntries = spectralUndo.entries;

  const showOverrides = overrideEntries.length > 1 || Boolean(report);
  const showSpectral = spectralEntries.length > 1;
  const totalEdits =
    Math.max(0, rackEntries.length - 1) +
    Math.max(0, overrideEntries.length - 1) +
    Math.max(0, spectralEntries.length - 1);

  const activeFilter: HistoryDomain =
    (filter === 'override' && !showOverrides) || (filter === 'spectral' && !showSpectral)
      ? 'all'
      : filter;

  return (
    <div className="history-drawer">
      <div className="hd-toolbar">
        <div className="hd-actions" role="group" aria-label={isCkb ? 'گەڕانەوە و دووبارەکردنەوە' : 'Undo and redo actions'}>
          <button
            type="button"
            className="hd-action-btn"
            disabled={!canUndo}
            onClick={undoAction}
          >
            <span aria-hidden="true">↶</span>
            <span>{t.undo}</span>
          </button>
          <button
            type="button"
            className="hd-action-btn"
            disabled={!canRedo}
            onClick={redoAction}
          >
            <span aria-hidden="true">↷</span>
            <span>{t.redo}</span>
          </button>
        </div>
        <span className="hd-summary mono" dir="ltr">
          {isCkb ? `${totalEdits} گۆڕانکاری` : `${totalEdits} ${totalEdits === 1 ? 'edit' : 'edits'}`}
        </span>
      </div>

      {running ? (
        <p className="hd-notice" role="status" aria-live="polite">
          {isCkb
            ? 'مێژووی دەستکاری لە کاتی پاککردنەوەدا قوفڵ کراوە.'
            : 'History navigation is paused while processing is running.'}
        </p>
      ) : null}

      {showOverrides || showSpectral ? (
        <div className="hd-tabs" role="group" aria-label={isCkb ? 'پاڵاوتنی مێژوو' : 'History domain filter'}>
          <button
            type="button"
            className={`hd-tab${activeFilter === 'all' ? ' active' : ''}`}
            aria-pressed={activeFilter === 'all'}
            onClick={() => setFilter('all')}
          >
            {isCkb ? 'هەمووی' : 'All'}
          </button>
          <button
            type="button"
            className={`hd-tab${activeFilter === 'rack' ? ' active' : ''}`}
            aria-pressed={activeFilter === 'rack'}
            onClick={() => setFilter('rack')}
          >
            {isCkb ? 'ستۆدیۆ ڕاک' : 'Rack'}
          </button>
          {showOverrides ? (
            <button
              type="button"
              className={`hd-tab${activeFilter === 'override' ? ' active' : ''}`}
              aria-pressed={activeFilter === 'override'}
              onClick={() => setFilter('override')}
            >
              {isCkb ? 'یەکەکان' : 'Units'}
            </button>
          ) : null}
          {showSpectral ? (
            <button
              type="button"
              className={`hd-tab${activeFilter === 'spectral' ? ' active' : ''}`}
              aria-pressed={activeFilter === 'spectral'}
              onClick={() => setFilter('spectral')}
            >
              {isCkb ? 'سپێکترال' : 'Spectral'}
            </button>
          ) : null}
        </div>
      ) : null}

      <div className="hd-scroll">
        {activeFilter === 'all' || activeFilter === 'rack' ? (
          <TimelineSection
            heading={isCkb ? 'ستۆدیۆ ڕاک و پێشڕێکخستن' : 'Studio Rack & Presets'}
            domain="rack"
            entries={rackEntries}
            disabled={running}
            isCkb={isCkb}
            onJump={jumpToRackHistory}
          />
        ) : null}

        {showOverrides && (activeFilter === 'all' || activeFilter === 'override') ? (
          <TimelineSection
            heading={isCkb ? 'بڕیاری یەکەکان' : 'Unit Guard Overrides'}
            domain="override"
            entries={overrideEntries}
            disabled={running}
            isCkb={isCkb}
            onJump={jumpToOverrideHistory}
          />
        ) : null}

        {showSpectral && (activeFilter === 'all' || activeFilter === 'spectral') ? (
          <TimelineSection
            heading={isCkb ? 'چاککردنەوەی سپێکترال' : 'Spectral Repairs'}
            domain="spectral"
            entries={spectralEntries}
            disabled={running}
            isCkb={isCkb}
            onJump={jumpToSpectralHistory}
          />
        ) : null}

        {totalEdits === 0 ? (
          <p className="hd-empty">
            {isCkb
              ? 'هەر گۆڕانکارییەک لە کۆنتڕۆڵەکان، پێشڕێکخستن، یان یەکەکاندا بکەیت لێرەدا تۆمار دەکرێت بۆ گەڕانەوەی خێرا بە یەک کرتە.'
              : 'Adjust any dial, toggle, preset, or unit override to build a 1-click navigable edit timeline.'}
          </p>
        ) : null}
      </div>
    </div>
  );
}
