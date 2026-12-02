import { useCallback, useEffect, useReducer } from 'react';
import type { ModelStatusV1 } from '../api/types';
import { useI18n } from '../state/i18n';
import { INITIAL_MODEL_MANAGER_STATE, modelManagerReducer } from '../state/machines';
import { getState, useStore } from '../state/store';
import '../styles/meters-simple.css';

const USED_BY_LABEL_EN: Readonly<Record<string, string>> = Object.freeze({
  studio: 'Studio',
  lowband: 'Lowband',
  studio_pro: 'Studio Pro',
  dereverb: 'Dereverb',
  smart_safe: 'Smart Safe MOS',
  restore_source: 'Bandwidth Restoration',
  separate: 'Voice Separation',
});

const USED_BY_LABEL_CKB: Readonly<Record<string, string>> = Object.freeze({
  studio: 'ستۆدیۆ',
  lowband: 'باندی نزم',
  studio_pro: 'ستۆدیۆ پرۆ',
  dereverb: 'لابردنی دەنگدانەوە',
  smart_safe: 'پاراستنی زیرەک MOS',
  restore_source: 'گێڕانەوەی فریکوێنسی',
  separate: 'جیاکردنەوەی دەنگ',
});

function formatModelSize(model: ModelStatusV1): string {
  if (model.installed && model.size_bytes > 0) {
    const mb = model.size_bytes / (1024 * 1024);
    return mb >= 10 ? `${Math.round(mb)} MB` : `${mb.toFixed(1)} MB`;
  }
  const approx = model.approx_size_mb;
  return approx >= 10 ? `~${Math.round(approx)} MB` : `~${approx.toFixed(1)} MB`;
}

function formatUsedBy(usedBy: string[], isCkb: boolean): string {
  const map = isCkb ? USED_BY_LABEL_CKB : USED_BY_LABEL_EN;
  return usedBy.map((id) => map[id] ?? id).join(' · ');
}

/** Refresh engine v1 capabilities immediately after installing or verifying a model. */
export async function refreshCapabilities(): Promise<void> {
  const client = getState().client;
  if (!client || typeof client.capabilities !== 'function') return;
  try {
    const res = await client.capabilities();
    if (res && Array.isArray(res.capabilities)) {
      getState().setCapabilitiesV1(res.capabilities);
    }
  } catch {
    /* Non-fatal: periodic health probe will reconcile capabilities on reconnect */
  }
}

export function ModelManagerDrawer() {
  const { locale } = useI18n();
  const isCkb = locale === 'ckb';
  const client = useStore((s) => s.client);
  const engineStatus = useStore((s) => s.engineStatus);
  const setCapabilitiesV1 = useStore((s) => s.setCapabilitiesV1);
  const pushToast = useStore((s) => s.pushToast);

  const [machine, dispatch] = useReducer(modelManagerReducer, INITIAL_MODEL_MANAGER_STATE);
  const models = machine.models;
  const loading = machine.phase === 'loading';
  const loadError = machine.phase === 'error' ? machine.message : null;
  const installingId = machine.phase === 'installing' ? machine.modelId : null;
  const feedbackById = machine.feedbackById;

  const loadModels = useCallback(
    async (signal?: AbortSignal) => {
      if (!client || engineStatus !== 'ready') return;
      dispatch({ type: 'LOAD_START' });
      try {
        const res = await client.getModels(signal);
        if (!signal?.aborted) {
          dispatch({ type: 'LOAD_SUCCESS', models: res.models });
        }
      } catch (err) {
        if (!signal?.aborted) {
          dispatch({
            type: 'LOAD_FAILED',
            message:
              err instanceof Error
                ? err.message
                : isCkb
                  ? 'پشکنینی مۆدێلە دەمارییە ناوخۆییەکان سەرکەوتوو نەبوو.'
                  : 'Failed to inspect local neural models.',
          });
        }
      }
    },
    [client, engineStatus, isCkb],
  );

  useEffect(() => {
    if (!client || engineStatus !== 'ready') return;
    const ctrl = new AbortController();
    void loadModels(ctrl.signal);
    return () => ctrl.abort();
  }, [client, engineStatus, loadModels]);

  const handleInstall = async (model: ModelStatusV1): Promise<void> => {
    if (!client || installingId !== null) return;
    dispatch({ type: 'INSTALL_START', modelId: model.model_id });
    try {
      const res = await client.installModel(model.model_id);
      if (Array.isArray(res.capabilities) && res.capabilities.length > 0) {
        setCapabilitiesV1(res.capabilities);
      }
      await refreshCapabilities();
      const msg =
        res.result.message ||
        (isCkb
          ? `${model.display_name} داگیرا و بە پەنجەمۆری SHA-256 پشتڕاست کرایەوە.`
          : `${model.display_name} downloaded and SHA-256 verified.`);
      const updatedModels =
        Array.isArray(res.models) && res.models.length > 0 ? res.models : undefined;
      dispatch({
        type: 'INSTALL_SUCCESS',
        modelId: model.model_id,
        message: msg,
        ...(updatedModels ? { models: updatedModels } : {}),
      });
      if (!updatedModels) {
        await loadModels();
      }
      pushToast(msg, 'ok');
    } catch (err) {
      const msg =
        err instanceof Error
          ? err.message
          : isCkb
            ? `داگرتن و پشتڕاستکردنەوەی ${model.display_name} سەرکەوتوو نەبوو.`
            : `Failed to download and verify ${model.display_name}.`;
      dispatch({
        type: 'INSTALL_FAILED',
        modelId: model.model_id,
        message: msg,
      });
      pushToast(msg, 'err');
    }
  };

  const verifiedCount = models.filter((m) => m.installed && m.verified).length;

  return (
    <div className="mm-drawer">
      <div className="mm-header">
        <p className="mm-intro">
          {isCkb
            ? 'هەموو فایلێکی کێشی دەماری هەڵبژێردراو لە ڕێگەی HTTPS دادەگیرێت و پێش کارپێکردن بە پەنجەمۆری SHA-256 پشتڕاست دەکرێتەوە.'
            : 'Every optional neural weight file is downloaded over HTTPS and verified against its pinned SHA-256 digest before activation.'}
        </p>
        <button
          type="button"
          className="hdr-mode-btn mm-refresh-btn"
          disabled={loading || installingId !== null || engineStatus !== 'ready'}
          onClick={() => void loadModels()}
          aria-label={isCkb ? 'نوێکردنەوەی دۆخی مۆدێلە دەمارییەکان' : 'Refresh neural model status'}
        >
          {loading ? (isCkb ? 'پشکنین…' : 'Checking…') : isCkb ? 'نوێکردنەوە' : 'Refresh'}
        </button>
      </div>

      {engineStatus !== 'ready' ? (
        <p role="status" className="mm-notice">
          {isCkb
            ? 'چاوەڕێی پەیوەستبوونی بزوێنەری ناوخۆیی هاواڤۆکلین دەکات پێش پیشاندانی مۆدێلەکان.'
            : 'Waiting for the local HawaVoClean engine to connect before listing models.'}
        </p>
      ) : null}

      {loadError ? (
        <div role="alert" className="mm-error">
          {loadError}
        </div>
      ) : null}

      {models.length > 0 ? (
        <p role="status" aria-live="polite" className="mm-summary">
          {isCkb
            ? `${verifiedCount} لە ${models.length} مۆدێل دامەزراون و پشتڕاست کراونەتەوە`
            : `${verifiedCount} of ${models.length} models installed & verified`}
        </p>
      ) : null}

      <ul className="mm-list" aria-label={isCkb ? 'مۆدێلە دەمارییەکان' : 'Neural models'}>
        {models.map((model) => {
          const isReady = model.installed && model.verified;
          const isTampered = model.installed && !model.verified;
          const isInstalling = installingId === model.model_id;
          const feedback = feedbackById[model.model_id];

          const badgeText = isReady
            ? isCkb
              ? 'دامەزراوە · پشتڕاستکراو'
              : 'Installed · Verified'
            : isTampered
              ? isCkb
                ? 'ناگونجانی پەنجەمۆر'
                : 'Digest Mismatch'
              : model.downloadable
                ? isCkb
                  ? 'بەردەستە بۆ داگرتن'
                  : 'Available to Download'
                : isCkb
                  ? 'هاوپێچکراو'
                  : 'Bundled';

          const badgeTone = isReady ? 'ok' : isTampered ? 'err' : 'warn';

          return (
            <li key={model.model_id} data-model-id={model.model_id} className="mm-card">
              <div className="mm-card-head">
                <div className="mm-card-identity">
                  <h3 className="mm-card-title">{model.display_name}</h3>
                  <div className="mm-card-usedby">{formatUsedBy(model.used_by, isCkb)}</div>
                </div>
                <span className="badge mm-badge" data-tone={badgeTone}>
                  {badgeText}
                </span>
              </div>

              <p className="mm-card-desc">{model.description}</p>

              <div className="mm-card-foot">
                <span>
                  {isCkb
                    ? `مۆڵەت: ${model.license} · قەبارە: ${formatModelSize(model)}${model.bundled ? ' · هاوپێچکراو' : ''}`
                    : `License: ${model.license} · Size: ${formatModelSize(model)}${model.bundled ? ' · Bundled' : ''}`}
                </span>

                {model.downloadable && !isReady ? (
                  <button
                    type="button"
                    className="hdr-ai-btn mm-install-btn"
                    disabled={installingId !== null}
                    aria-busy={isInstalling}
                    onClick={() => void handleInstall(model)}
                  >
                    {isInstalling
                      ? isCkb
                        ? 'داگرتن و پشتڕاستکردنەوە…'
                        : 'Downloading & Verifying…'
                      : isTampered
                        ? isCkb
                          ? 'دووبارە داگرتن و پشتڕاستکردنەوە'
                          : 'Re-download & Verify'
                        : isCkb
                          ? 'داگرتن و پشتڕاستکردنەوە'
                          : 'Download & Verify'}
                  </button>
                ) : null}
              </div>

              {isInstalling ? (
                <div role="status" aria-live="polite" className="mm-installing">
                  {isCkb
                    ? 'داگرتن لە ڕێگەی HTTPS و پشتڕاستکردنەوەی پەنجەمۆری SHA-256…'
                    : 'Streaming over HTTPS and verifying SHA-256 digest…'}
                </div>
              ) : null}

              {feedback ? (
                <div
                  role={feedback.kind === 'err' ? 'alert' : 'status'}
                  aria-live={feedback.kind === 'err' ? 'assertive' : 'polite'}
                  className="mm-feedback"
                  data-kind={feedback.kind}
                >
                  {feedback.text}
                </div>
              ) : null}
            </li>
          );
        })}
      </ul>
    </div>
  );
}
