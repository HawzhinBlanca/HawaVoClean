import { useCallback, useEffect, useReducer, useRef, useState, type DragEvent } from 'react';
import type { TrackInfo } from '../api/types';
import { getBridge } from '../bridge';
import {
  ACCEPTED_EXTENSIONS,
  ACCEPTED_SHORTLIST,
  cancelAnalysis,
  channelWarning,
  cancelUpload,
  extractAndLoadTrack,
  ingestDataTransfer,
  ingestFiles,
  openFileDialog,
  rateWarning,
  sourceFailureLabel,
  useResolveClip,
} from '../state/actions';
import { useI18n, type TranslationCatalog } from '../state/i18n';
import { INITIAL_TRACK_PICKER_STATE, trackPickerReducer } from '../state/machines';
import { useStore, jobInFlight } from '../state/store';
import '../styles/studio-rack.css';
import { IconCancel, IconClip, IconDrop, IconFolder, IconWarn } from './Icons';

function localizedOrigin(origin: string, t: TranslationCatalog): string {
  switch (origin.toLowerCase()) {
    case 'file':
      return t.ssOriginFile;
    case 'upload':
      return t.ssOriginUpload;
    case 'resolve':
      return t.ssOriginResolve;
    default:
      return origin;
  }
}

function fmtDuration(s: number): string {
  const m = Math.floor(s / 60);
  const r = s - m * 60;
  return `${m}:${r.toFixed(1).padStart(4, '0')}`;
}

/** Bytes as a person reads them; two significant decimals below 10 units. */
function fmtBytes(n: number): string {
  if (!Number.isFinite(n) || n < 0) return '—';
  if (n < 1024) return `${n} B`;
  const units = ['KB', 'MB', 'GB', 'TB'];
  let v = n / 1024;
  let i = 0;
  while (v >= 1024 && i < units.length - 1) {
    v /= 1024;
    i += 1;
  }
  return `${v < 10 ? v.toFixed(1) : Math.round(v)} ${units[i]}`;
}

const ACCEPT_ATTR = ACCEPTED_EXTENSIONS.map((extension) => `.${extension}`).join(',');

/**
 * B2 · the transfer, while it is happening. An upload is the only thing in
 * this product that can take minutes with nothing to look at, so it gets a
 * real readout — bytes, percent, a determinate bar — and a real way out.
 */
function UploadProgress() {
  const { t } = useI18n();
  const upload = useStore((s) => s.upload);
  if (!upload) return null;
  const pct = upload.total > 0 ? Math.min(1, upload.loaded / upload.total) : 0;
  return (
    <div className="uploading" role="group" aria-label={`${t.ssUploadingPrefix} ${upload.name}`}>
      <div className="up-head">
        <span className="up-name" title={upload.name}>
          {upload.name}
        </span>
        <span className="up-pct mono">{Math.round(pct * 100)}%</span>
        <button
          type="button"
          className="up-cancel"
          onClick={cancelUpload}
          title={t.ssCancelUploadTitle}
          aria-label={t.ssCancelUploadAria}
        >
          <IconCancel size={11} />
        </button>
      </div>
      <div
        className="up-track"
        role="progressbar"
        aria-valuemin={0}
        aria-valuemax={100}
        aria-valuenow={Math.round(pct * 100)}
        aria-label={`${t.ssUploadingPrefix} ${upload.name}`}
      >
        <i style={{ transform: `scaleX(${pct})` }} />
      </div>
      <div className="up-foot">
        <span className="mono" dir="ltr">
          {fmtBytes(upload.loaded)} / {fmtBytes(upload.total)}
        </span>
        <span className="up-phase">
          {upload.phase === 'finishing' ? t.ssUploadFinishing : t.ssUploadRunning}
        </span>
      </div>
    </div>
  );
}

function AnalyzeProgress({ name }: { name: string }) {
  const { t } = useI18n();
  return (
    <div className="analyzing-row" role="group" aria-label={`${t.ssAnalyzingPrefix} ${name}`}>
      <span className="an-spin" aria-hidden="true" />
      <span className="an-copy">
        <span className="an-head">
          {t.ssAnalyzingPrefix} <b title={name}>{name}</b>
        </span>
        <span className="an-detail">{t.ssAnalyzeDetail}</span>
      </span>
      <button
        type="button"
        className="an-cancel"
        onClick={cancelAnalysis}
        title={t.ssCancelAnalyzeTitle}
        aria-label={t.ssCancelAnalyzeAria}
      >
        <IconCancel size={11} />
      </button>
    </div>
  );
}

function DropRejectionNote() {
  const { t } = useI18n();
  const rejection = useStore((s) => s.rejection);
  const setRejection = useStore((s) => s.setRejection);
  if (!rejection) return null;
  const info = rejection.kind === 'multi';
  return (
    <div className={`droprej${info ? ' info' : ''}`} role="status">
      <span className="dr-glyph" aria-hidden="true">
        {info ? <IconDrop size={12} /> : <IconWarn size={12} />}
      </span>
      <span className="dr-copy">
        <span className="dr-head">
          {info ? t.ssLoadedWord : t.ssCannotOpenWord} <b title={rejection.name}>{rejection.name}</b>
        </span>
        <span className="dr-detail">
          {rejection.detail}
          {rejection.kind === 'type' ? (
            <>
              {' '}
              {t.ssAcceptedLabel} <span className="dr-types">{ACCEPTED_SHORTLIST}</span>.
            </>
          ) : null}
        </span>
      </span>
      <button
        type="button"
        className="dr-dismiss"
        onClick={() => setRejection(null)}
        aria-label={t.bqDismissBtn}
      >
        <IconCancel size={11} />
      </button>
    </div>
  );
}

export function SourceStrip() {
  const { t, locale } = useI18n();
  const bridge = getBridge();
  const hasResolve = Boolean(bridge.resolve);
  const isWeb = bridge.host === 'web';
  const source = useStore((s) => s.source);
  const original = useStore((s) => s.original);
  const analyzing = useStore((s) => s.analyzing);
  const upload = useStore((s) => s.upload);
  const engineReady = useStore((s) => s.engineStatus === 'ready');
  // `jobInFlight`, not a hand-written state check: this also has to cover the
  // window between the engine accepting a job and its first status arriving,
  // where `status` is still null. Loading a clip in that window orphans the
  // run.
  const running = useStore((s) => jobInFlight(s.job));
  const engineOffline = useStore((s) => s.engineStatus === 'offline');
  const client = useStore((s) => s.client);
  // C5 · subscribing to `error` is what makes the clip-row failure chip
  // reactive: the classification behind `sourceFailureLabel()` is set on the
  // same beat as this string, so a change here is a change there.
  const error = useStore((s) => s.error);
  const [over, setOver] = useState(false);
  const [trackPicker, dispatchTrackPicker] = useReducer(
    trackPickerReducer,
    INITIAL_TRACK_PICKER_STATE,
  );
  const trackInspectSeq = useRef(0);
  const inputRef = useRef<HTMLInputElement | null>(null);
  const uploading = Boolean(upload);
  const disabled = !engineReady || running || uploading;
  const sourcePath = source?.path ?? null;

  const tracksOpen = trackPicker.phase !== 'closed';
  const tracksLoading = trackPicker.phase === 'loading';
  const tracksError = trackPicker.phase === 'error' ? trackPicker.message : null;
  const tracks =
    trackPicker.phase === 'ready' || trackPicker.phase === 'extracting'
      ? trackPicker.tracks
      : null;
  const extractingTrack = trackPicker.phase === 'extracting' ? trackPicker.trackIndex : null;

  useEffect(() => {
    trackInspectSeq.current += 1;
    dispatchTrackPicker({ type: 'RESET_SOURCE' });
  }, [sourcePath]);

  const handleToggleTracks = useCallback(async () => {
    if (!source || !original || original.channels <= 2) return;
    if (trackPicker.phase !== 'closed') {
      trackInspectSeq.current += 1;
      dispatchTrackPicker({ type: 'CLOSE' });
      return;
    }
    if (trackPicker.cachedTracks !== null) {
      dispatchTrackPicker({ type: 'OPEN_CACHED' });
      return;
    }
    if (!client || !engineReady || typeof client.inspectTracks !== 'function') {
      dispatchTrackPicker({
        type: 'LOAD_FAILED',
        message: t.ssTrackOfflineErr,
      });
      return;
    }
    const seq = ++trackInspectSeq.current;
    dispatchTrackPicker({ type: 'START_LOAD' });
    try {
      const res = await client.inspectTracks(source.path);
      if (trackInspectSeq.current === seq) {
        dispatchTrackPicker({ type: 'LOAD_SUCCESS', tracks: res.tracks });
      }
    } catch (e) {
      if (trackInspectSeq.current === seq) {
        dispatchTrackPicker({
          type: 'LOAD_FAILED',
          message: e instanceof Error ? e.message : t.ssTrackInspectErr,
        });
      }
    }
  }, [source, original, trackPicker, client, engineReady, t.ssTrackOfflineErr, t.ssTrackInspectErr]);

  const handleExtractTrack = useCallback(
    async (track: TrackInfo) => {
      if (!source || disabled || trackPicker.phase !== 'ready') return;
      dispatchTrackPicker({ type: 'START_EXTRACT', trackIndex: track.index });
      try {
        const extracted = await extractAndLoadTrack(source.path, track.index, track.name);
        dispatchTrackPicker({ type: extracted ? 'EXTRACT_SUCCESS' : 'EXTRACT_ABORTED' });
      } catch {
        dispatchTrackPicker({ type: 'EXTRACT_ABORTED' });
      }
    },
    [source, disabled, trackPicker.phase],
  );
  const why = engineOffline
    ? t.ssWhyOffline
    : !engineReady
      ? t.ssWhyConnecting
      : running
        ? t.ssWhyRunning
        : uploading
          ? t.ssWhyUploading
          : null;

  const onDrop = useCallback(
    (e: DragEvent) => {
      e.preventDefault();
      setOver(false);
      if (disabled) return;
      void ingestDataTransfer(e.dataTransfer);
    },
    [disabled],
  );

  const onDragOver = useCallback((e: DragEvent) => {
    e.preventDefault();
    e.dataTransfer.dropEffect = 'copy';
    setOver(true);
  }, []);

  const onDragLeave = useCallback((e: DragEvent) => {
    const to = e.relatedTarget as Node | null;
    if (to && e.currentTarget.contains(to)) return;
    setOver(false);
  }, []);

  const rateNote = original ? rateWarning(original.sample_rate) : null;
  const chanNote = original ? channelWarning(original.channels) : null;

  const onOpen = useCallback(() => {
    if (isWeb) inputRef.current?.click();
    else void openFileDialog();
  }, [isWeb]);

  const tracksChannelTag =
    locale === 'en'
      ? `${original?.channels ?? 0}${t.channelsSuffix}`
      : `${original?.channels ?? 0} ${t.channelsSuffix}`;

  return (
    <section
      className="panel source"
      aria-label={t.ssSectionAria}
      data-uploading={uploading ? 'true' : 'false'}
      onDragOver={onDragOver}
      onDragLeave={onDragLeave}
      onDrop={onDrop}
    >
      {hasResolve ? (
        <button
          className="btn"
          type="button"
          aria-disabled={disabled || undefined}
          title={why ?? t.ssResolveTitle}
          onClick={() => {
            if (!disabled) void useResolveClip();
          }}
        >
          <IconClip />
          <span>{t.ssResolveBtn}</span>
        </button>
      ) : (
        <span />
      )}
      <div className="source-open-btns">
        <button
          className="btn"
          type="button"
          aria-disabled={disabled || undefined}
          title={why ?? t.ssOpenFileTitle}
          onClick={() => {
            if (!disabled) onOpen();
          }}
        >
          <IconFolder />
          <span>{t.ssOpenFileBtn}</span>
        </button>
        <button
          className="btn btn-batch-pick"
          type="button"
          aria-disabled={disabled || undefined}
          title={why ?? t.ssBatchPickTitle}
          onClick={() => {
            if (!disabled) onOpen();
          }}
        >
          <span>{t.batchBtn}</span>
        </button>
      </div>
      {uploading ? (
        <UploadProgress />
      ) : analyzing && source ? (
        <AnalyzeProgress name={source.name} />
      ) : (
        <div className={`dropzone${over ? ' over' : ''}${disabled ? ' disabled' : ''}`}>
          <span className="glyph" aria-hidden="true">
            <IconDrop size={13} />
          </span>
          <span className="copy">
            <span className="hint">
              {over
                ? t.ssDropRelease
                : disabled
                  ? running
                    ? t.ssDropBusy
                    : uploading
                      ? t.ssDropUploading
                      : engineOffline
                        ? t.ssDropOffline
                        : t.ssDropWaiting
                  : t.ssDropPrompt}
            </span>
            <span className="types">
              {over
                ? t.ssDropStartsNow
                : engineOffline
                  ? t.ssDropOfflineSub
                  : isWeb
                    ? `${t.ssDropBrowse} · ${ACCEPTED_SHORTLIST}`
                    : ACCEPTED_SHORTLIST}
            </span>
          </span>
          {isWeb ? (
            <input
              ref={inputRef}
              type="file"
              multiple
              accept={ACCEPT_ATTR}
              disabled={disabled}
              aria-label={t.ssFileInputAria}
              title={t.ssFileInputTitle}
              onChange={(e) => {
                const picked = e.currentTarget.files ? Array.from(e.currentTarget.files) : [];
                if (picked.length > 0) void ingestFiles(picked);
                e.currentTarget.value = '';
              }}
            />
          ) : null}
        </div>
      )}
      <div className="clipinfo">
        {source ? (
          <>
            <span className="origin">{localizedOrigin(source.origin, t)}</span>
            <span className="name" title={source.path} dir="ltr">
              {source.name}
            </span>
            {original ? (
              <>
                <span className="kv">
                  <span className="k">{t.uiRowDuration}</span>
                  <span className="v" dir="ltr">{fmtDuration(original.duration_s)}</span>
                </span>
                <span className={`kv${rateNote ? ' warn' : ''}`} title={rateNote ?? undefined}>
                  <span className="k">{t.ssRateLabel}</span>
                  <span className="v" dir="ltr">
                    {(original.sample_rate / 1000).toFixed(1)} kHz
                    {rateNote ? <IconWarn size={10} /> : null}
                  </span>
                </span>
                <span className={`kv${chanNote ? ' warn' : ''}`} title={chanNote ?? undefined}>
                  <span className="k">{t.ssChannelsLabel}</span>
                  <span className="v">
                    {original.channels === 1
                      ? t.ssMonoCap
                      : original.channels === 2
                        ? t.ssStereoCap
                        : `${original.channels} ${t.channelsSuffix}`}
                    {chanNote ? <IconWarn size={10} /> : null}
                  </span>
                </span>
                {original.channels > 2 ? (
                  <button
                    type="button"
                    className="btn small poly-tracks-btn"
                    aria-expanded={tracksOpen}
                    aria-controls="poly-track-picker"
                    disabled={disabled || tracksLoading || extractingTrack !== null}
                    title={t.ssPolyTracksBtnTitle}
                    onClick={() => void handleToggleTracks()}
                  >
                    {tracksLoading ? t.ssInspecting : `${t.ssTracksLabel} (${tracksChannelTag})`}
                  </button>
                ) : null}
                {source.name.toLowerCase().endsWith('.mp4') ? (
                  <span
                    className="kv mp4-tag"
                    title={
                      original.has_video === false
                        ? t.ssMp4AudioOnlyTitle
                        : t.ssMp4IsolatedTitle
                    }
                  >
                    <span className="k">{t.ssContainerLabel}</span>
                    <span className="v">
                      {original.has_video === false ? t.ssMp4AudioOnlyVal : t.ssMp4IsolatedVal}
                    </span>
                  </span>
                ) : null}
              </>
            ) : analyzing ? (
              <span className="kv">
                <span className="k">{t.ssStatusLabel}</span>
                <span className="v">{t.ssAnalyzingLower}</span>
              </span>
            ) : (
              <span
                className="kv bad"
                title={error ?? t.ssNotAnalyzedTitle}
              >
                <span className="k">{t.ssStatusLabel}</span>
                <span className="v">
                  <IconWarn size={10} /> {sourceFailureLabel()}
                </span>
              </span>
            )}
          </>
        ) : (
          <span className="empty">{t.ssNoClipLoaded}</span>
        )}
      </div>
      {tracksOpen && source && original && original.channels > 2 ? (
        <div
          id="poly-track-picker"
          className="poly-track-picker"
          role="region"
          aria-label={t.ssPolyPickerAria}
        >
          <div className="ptp-head">
            <span className="ptp-title">
              {t.ssPolyPickerTitle} · <span className="mono">{tracksChannelTag}</span>
            </span>
            <button
              type="button"
              className="ptp-close"
              aria-label={t.ssCloseTrackSelector}
              onClick={() => {
                trackInspectSeq.current += 1;
                dispatchTrackPicker({ type: 'CLOSE' });
              }}
            >
              <IconCancel size={11} />
            </button>
          </div>
          {tracksLoading ? (
            <p className="ptp-hint" role="status">
              {t.ssInspectingTracks}
            </p>
          ) : tracksError ? (
            <p className="ptp-error" role="alert">
              {tracksError}
            </p>
          ) : tracks && tracks.length > 0 ? (
            <ul className="ptp-list">
              {tracks.map((track) => {
                const rmsText = Number.isFinite(track.rms_dbfs)
                  ? `${track.rms_dbfs.toFixed(1)} dB`
                  : '—';
                const speechPct = Math.round(
                  Math.max(0, Math.min(1, track.speech_activity_ratio)) * 100,
                );
                const busyThis = extractingTrack === track.index;
                return (
                  <li className="ptp-row" key={track.index}>
                    <span className="ptp-idx mono">#{track.index + 1}</span>
                    <span className="ptp-name" title={track.name}>
                      {track.name}
                      {track.likely_dialogue ? (
                        <span className="ptp-badge">{t.ssTrackDialogue}</span>
                      ) : null}
                    </span>
                    <span className="ptp-meta mono" dir="ltr">{rmsText} RMS</span>
                    <span className="ptp-meta mono">{speechPct}% {t.ssTrackSpeechWord}</span>
                    <button
                      type="button"
                      className="btn small ptp-load-btn"
                      disabled={disabled || extractingTrack !== null}
                      aria-label={`${t.ssExtractTrackAriaPrefix} ${track.index + 1}: ${track.name}`}
                      onClick={() => void handleExtractTrack(track)}
                    >
                      {busyThis ? t.ssLoading : t.ssLoadTrack}
                    </button>
                  </li>
                );
              })}
            </ul>
          ) : (
            <p className="ptp-hint">{t.ssNoTracksReported}</p>
          )}
        </div>
      ) : null}
      <DropRejectionNote />
    </section>
  );
}
