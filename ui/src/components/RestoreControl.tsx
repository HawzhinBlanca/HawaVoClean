import { useState } from 'react';
import type { JobMode } from '../api/types';
import { useI18n } from '../state/i18n';
import { getRouteBlockedReason, isRouteBlocked, jobInFlight, useStore } from '../state/store';
import { Segmented } from './Segmented';

export function RestoreControl() {
  const { t } = useI18n();
  const available = useStore((s) => s.restoreAvailable);
  const capabilities = useStore((s) => s.capabilities);
  const reconstructionConsent = useStore((s) => s.reconstructionConsent);
  const setReconstructionConsent = useStore((s) => s.setReconstructionConsent);
  const speakers = useStore((s) => s.speakers);
  const mode = useStore((s) => s.mode);
  const speakerId = useStore((s) => s.speakerId);
  const cutoffHz = useStore((s) => s.cutoffHz);
  const original = useStore((s) => s.original);
  const setMode = useStore((s) => s.setMode);
  const setSpeakerId = useStore((s) => s.setSpeakerId);
  const setCutoffHz = useStore((s) => s.setCutoffHz);
  const running = useStore((s) => jobInFlight(s.job));
  const [cutoffText, setCutoffText] = useState(cutoffHz === null ? '' : String(cutoffHz));
  if (!available) return null;

  const restoreCapId = speakerId ? 'restore_enrolled' : 'restore_source';
  const blocked = isRouteBlocked(capabilities, restoreCapId);
  const blockedReason = getRouteBlockedReason(capabilities, restoreCapId);

  const maxCutoffHz = original ? Math.floor(original.sample_rate / 2) - 1 : null;
  const rateKHz = original ? Math.round(original.sample_rate / 1000) : null;
  const inRange = (v: number): boolean =>
    Number.isFinite(v) && v > 0 && (maxCutoffHz === null || v <= maxCutoffHz);

  const typed = Number.parseFloat(cutoffText);
  const cutoffInvalid = cutoffText.trim() !== '' && cutoffHz === null;
  const outOfRange = cutoffText.trim() !== '' && Number.isFinite(typed) && !inRange(typed);
  const sub =
    mode === 'restore'
      ? blocked
        ? blockedReason ?? t.rcBlockedSub
        : outOfRange && maxCutoffHz !== null
          ? `${Math.round(typed)} Hz ${t.rcOutOfRangeMid} ${rateKHz} kHz ${t.rcOutOfRangeSuffix} ${maxCutoffHz} Hz)`
          : cutoffHz !== null
            ? `${t.rcManualCutoffPrefix} ${cutoffHz} Hz ${t.rcManualCutoffSuffix}`
            : t.rcAutoCutoffSub
      : t.rcNaturalDesc;

  return (
    <div className="restorectl">
      <div className="pc-row">
        <span className="caps">{t.rcModeLabel}</span>
        <Segmented<JobMode>
          ariaLabel={t.rcModeLabel}
          value={mode}
          disabled={running}
          disabledReason={t.rcModeDisabledReason}
          onChange={setMode}
          options={[
            {
              value: 'natural',
              label: t.rcModeNatural,
              description: t.rcNaturalDesc,
            },
            {
              value: 'restore',
              label: t.rcModeRestore,
              description: t.rcRestoreDesc,
            },
          ]}
        />
      </div>
      {mode === 'restore' ? (
        <>
          {blocked ? (
            <div className="rc-blocked-warning" role="alert">
              <span className="rc-badge blocked">{t.rcBlockedBadge}</span>
              <span className="rc-blocked-text">
                {blockedReason ?? t.rcBlockedFallback}
              </span>
            </div>
          ) : null}
          <div className="rc-fields">
            <label className="rc-field">
              <span className="caps">{t.rcSpeakerLabel}</span>
              <select
                value={speakerId ?? ''}
                disabled={running}
                onChange={(e) => setSpeakerId(e.target.value || null)}
              >
                {speakers.map((id) => (
                  <option key={id} value={id}>
                    {id}
                  </option>
                ))}
              </select>
            </label>
            <label className="rc-field">
              <span className="caps">{t.restRowCutoff}</span>
              <input
                type="number"
                inputMode="decimal"
                min={1}
                step="any"
                {...(maxCutoffHz !== null ? { max: maxCutoffHz } : {})}
                placeholder={t.rcCutoffAutoPlaceholder}
                value={cutoffText}
                disabled={running}
                aria-invalid={cutoffInvalid ? 'true' : undefined}
                title={t.rcCutoffTitle}
                onChange={(e) => {
                  const raw = e.target.value;
                  setCutoffText(raw);
                  const v = Number.parseFloat(raw);
                  setCutoffHz(inRange(v) ? v : null);
                }}
              />
              <span className="rc-unit">Hz</span>
            </label>
          </div>
          <label className="rc-consent">
            <input
              type="checkbox"
              checked={reconstructionConsent}
              disabled={running}
              onChange={(e) => setReconstructionConsent(e.target.checked)}
            />
            <span className="rc-consent-text">{t.rcConsentText}</span>
          </label>
        </>
      ) : null}
      <span className="pc-sub">{sub}</span>
    </div>
  );
}
