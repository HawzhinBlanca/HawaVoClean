import { useEffect, useRef } from 'react';
import { useI18n } from '../state/i18n';
import { useStore } from '../state/store';
import { IconCancel, IconWarn } from './Icons';
import { Led } from './Led';

/**
 * D1 · the bar is `position: fixed`, so it floats over the chassis — and
 * measured at 1440x900 it lands exactly on the second row of artefact buttons:
 * `elementFromPoint` at the centre of "Summary .txt" and "Copy summary"
 * returned the bar, not the buttons. That is the failure this codebase already
 * named for the offline banner ("an overlay can cover a control, and the
 * moment something has gone wrong is the moment the controls matter most") and
 * it also put the two labels at 1.07:1 against the bar's red.
 *
 * The bar's height depends on how far the engine's message wraps, so the strip
 * to keep clear cannot be a constant in the stylesheet. It is measured and
 * published as a custom property; `.main` gives back exactly that much
 * (interaction.css). Unmounting clears it, so a dismissed error costs nothing.
 */
function useReservedStrip(active: boolean): (el: HTMLDivElement | null) => void {
  const ro = useRef<ResizeObserver | null>(null);
  useEffect(
    () => () => {
      ro.current?.disconnect();
      document.documentElement.style.removeProperty('--errbar-h');
    },
    [],
  );
  return (el: HTMLDivElement | null): void => {
    ro.current?.disconnect();
    ro.current = null;
    if (!el || !active) {
      document.documentElement.style.removeProperty('--errbar-h');
      return;
    }
    const write = (): void => {
      document.documentElement.style.setProperty('--errbar-h', `${Math.ceil(el.offsetHeight)}px`);
    };
    write();
    ro.current = new ResizeObserver(write);
    ro.current.observe(el);
  };
}

export function Footer() {
  const { t } = useI18n();
  const statusLine = useStore((s) => s.statusLine);
  const error = useStore((s) => s.error);
  const errorLabel = useStore((s) => s.errorLabel);
  const setError = useStore((s) => s.setError);
  const job = useStore((s) => s.job);
  const engineStatus = useStore((s) => s.engineStatus);

  const reserve = useReservedStrip(Boolean(error));
  const led = error
    ? 'err'
    : job?.status && (job.status.state === 'running' || job.status.state === 'queued')
      ? 'busy'
      : engineStatus === 'ready'
        ? 'ok'
        : engineStatus === 'connecting'
          ? 'busy'
          : 'err';

  return (
    <>
      <footer className="panel footer">
        <Led state={led} />
        <span className="msg" title={statusLine}>
          {statusLine}
        </span>
        <span className="meta">
          {job
            ? `${t.footerJobPrefix} ${job.id.slice(0, 10)}${job.streamConnected ? ` · ${t.footerLive}` : ''}`
            : t.footerIdle}
        </span>
      </footer>
      {error ? (
        <div className="errbar" role="alert" ref={reserve}>
          <IconWarn />
          <span className="text" title={error}>
            <b>{errorLabel ?? t.footerErrorFallback}</b>
            {error}
          </span>
          <button className="dismiss" onClick={() => setError(null)} aria-label={t.footerDismissError}>
            <IconCancel size={14} />
          </button>
        </div>
      ) : null}
    </>
  );
}
