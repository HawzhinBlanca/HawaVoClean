import { useEffect, useId, useState } from 'react';
import { getPlayer } from '../audio/player';
import { previewRegion, updateRackSettings } from '../state/actions';
import { useI18n, type TranslationCatalog } from '../state/i18n';
import { scheduleLivePreview } from '../state/liveAudition';
import { jobInFlight, useStore } from '../state/store';
import '../styles/meters-simple.css';
import { NeuralHaloCanvas } from './controls/NeuralHaloCanvas';
import { PillToggle } from './controls/PillToggle';
import { RotaryKnob } from './controls/RotaryKnob';

const ROOM_STEPS: readonly { idx: number; db: number | null; labelKey: keyof TranslationCatalog }[] = [
  { idx: 0, db: null, labelKey: 'roomDry' },
  { idx: 1, db: -42, labelKey: 'roomSubtle' },
  { idx: 2, db: -36, labelKey: 'roomNatural' },
  { idx: 3, db: -30, labelKey: 'roomWarm' },
  { idx: 4, db: -24, labelKey: 'roomFull' },
];

function ambienceToStep(db: number | null): number {
  if (db === null) return 0;
  let best = 2;
  let minDiff = Infinity;
  for (const s of ROOM_STEPS) {
    if (s.db === null) continue;
    const d = Math.abs(s.db - db);
    if (d < minDiff) {
      minDiff = d;
      best = s.idx;
    }
  }
  return best;
}

function polishScoreFromRack(rack: {
  deplosive: boolean;
  mouthDeclick: boolean;
  deess: boolean;
  tonalRestoration: boolean;
  levelRider: boolean;
}): number {
  let count = 0;
  if (rack.levelRider) count += 25;
  if (rack.tonalRestoration) count += 25;
  if (rack.deess) count += 25;
  if (rack.deplosive || rack.mouthDeclick) count += 25;
  return count;
}

export function HeroMacroConsole() {
  const { t, locale } = useI18n();
  const isCkb = locale === 'ckb';
  const morePanelId = useId();
  const mixInputId = useId();
  const rackSettings = useStore((s) => s.rackSettings);
  const playing = useStore((s) => s.playing);
  const source = useStore((s) => s.source);
  const original = useStore((s) => s.original);
  const engineReady = useStore((s) => s.engineStatus === 'ready');
  const busy = useStore((s) => jobInFlight(s.job) || s.analyzing);
  const livePreviewEnabled = useStore((s) => s.livePreviewEnabled);
  const setLivePreviewEnabled = useStore((s) => s.setLivePreviewEnabled);
  const previewActive = useStore((s) => s.previewActive);
  const cleanedPath = useStore((s) => s.cleanedPath);
  const abMode = useStore((s) => s.abMode);

  const [mixPct, setMixPct] = useState(100);
  const [deltaMode, setDeltaMode] = useState(false);
  const [moreOpen, setMoreOpen] = useState(false);

  useEffect(() => {
    const unsub = getPlayer().subscribe((snap) => {
      const m = Math.round((snap.wetDryMix ?? 1) * 100);
      setMixPct((prev) => (prev === m ? prev : m));
      const d = Boolean(snap.deltaMode);
      setDeltaMode((prev) => (prev === d ? prev : d));
    });
    return unsub;
  }, []);

  const disabled = busy;
  const canAudition = engineReady && Boolean(source && original) && !busy;
  const hasCleanedAudio = Boolean(cleanedPath || previewActive);
  const hpfOn = rackSettings.hpfEnabled !== false;

  const strengthPct = Math.round(Math.min(1, Math.max(0.1, rackSettings.strength || 0.75)) * 100);
  const roomIdx = ambienceToStep(rackSettings.ambienceFloorDb);
  const polishPct = polishScoreFromRack(rackSettings);

  const activeRepairCount =
    Number(rackSettings.deplosive) +
    Number(rackSettings.mouthDeclick) +
    Number(rackSettings.deess) +
    Number(rackSettings.declip) +
    Number(hpfOn);

  const onCleanChange = (pct: number): void => {
    updateRackSettings({ ...rackSettings, strength: Math.round(pct) / 100 });
    scheduleLivePreview();
  };

  const onRoomChange = (idx: number): void => {
    const chosen = ROOM_STEPS[Math.min(ROOM_STEPS.length - 1, Math.max(0, Math.round(idx)))];
    if (!chosen) return;
    updateRackSettings({ ...rackSettings, ambienceFloorDb: chosen.db });
    scheduleLivePreview();
  };

  const onPolishChange = (pct: number): void => {
    updateRackSettings({
      ...rackSettings,
      levelRider: pct >= 25,
      tonalRestoration: pct >= 50,
      deess: pct >= 75,
      deplosive: pct >= 100,
    });
    scheduleLivePreview();
  };

  const onMixChange = (pct: number): void => {
    setMixPct(pct);
    const p = getPlayer();
    if (typeof p.setWetDryMix === 'function') {
      p.setWetDryMix(pct / 100);
    }
  };

  const toggleRackFlag = (
    patch: Partial<typeof rackSettings>,
  ): void => {
    if (disabled) return;
    updateRackSettings({ ...rackSettings, ...patch });
    scheduleLivePreview();
  };

  const moreLabel = isCkb ? 'ڕێکخستنی زیاتر' : 'More tuning';

  return (
    <section className="panel hero-console hc-calm" aria-label={t.quickControlsAria}>
      <NeuralHaloCanvas
        playing={playing}
        deck={abMode}
        deltaMode={deltaMode}
        strength={strengthPct / 100}
      />

      <div className="hc-triad">
        <div className="hc-dial-slot">
          <RotaryKnob
            label={t.naturalRoom}
            value={roomIdx}
            min={0}
            max={4}
            step={1}
            defaultValue={2}
            formatValue={(v) => {
              const step = ROOM_STEPS[Math.round(v)];
              return step ? t[step.labelKey] : t.roomNatural;
            }}
            hint={t.roomHint}
            accent="amber"
            size="md"
            disabled={disabled}
            onChange={onRoomChange}
          />
        </div>

        <div className="hc-center-slot">
          <RotaryKnob
            label={t.cleanAmount}
            subLabel={t.cleanSub}
            value={strengthPct}
            min={10}
            max={100}
            step={5}
            defaultValue={75}
            formatValue={(v) => `${Math.round(v)}%`}
            accent="cyan"
            size="hero"
            disabled={disabled}
            audioReactive
            playing={playing}
            onChange={onCleanChange}
          />
        </div>

        <div className="hc-dial-slot">
          <RotaryKnob
            label={t.voicePolish}
            value={polishPct}
            min={0}
            max={100}
            step={25}
            defaultValue={25}
            formatValue={(v) => (v === 0 ? t.polishOff : `${v}%`)}
            hint={t.polishHint}
            accent="emerald"
            size="md"
            disabled={disabled}
            onChange={onPolishChange}
          />
        </div>
      </div>

      <div className="hc-utility-bar">
        <PillToggle
          label={livePreviewEnabled ? t.autoPreviewOn : t.autoPreviewOff}
          pressed={livePreviewEnabled}
          onToggle={() => setLivePreviewEnabled(!livePreviewEnabled)}
          title={t.autoPreviewTitle}
        />
        {canAudition ? (
          <button
            type="button"
            className="hc-preview-pill"
            data-live={previewActive ? 'true' : 'false'}
            onClick={() => void previewRegion({ autoPlay: true })}
            title={t.audition8sTitle}
          >
            {previewActive ? t.livePreviewActive : t.audition8s}
          </button>
        ) : null}
        <button
          type="button"
          className="hc-more-toggle"
          aria-expanded={moreOpen}
          aria-controls={morePanelId}
          onClick={() => setMoreOpen((open) => !open)}
          title={
            isCkb
              ? 'پیشاندان یان شاردنەوەی چارەسەرە وردەکان و تێکەڵکردنی پاک و سەرەکی'
              : 'Show or hide surgical repair modules and Wet/Dry Mix'
          }
        >
          <span>{moreLabel}</span>
          {activeRepairCount > 0 ? (
            <span className="hc-more-count" aria-hidden="true">
              {activeRepairCount}
            </span>
          ) : null}
          <span className="hc-more-chevron" aria-hidden="true">
            ▾
          </span>
        </button>
      </div>

      <div
        id={morePanelId}
        className="hc-more-panel"
        role="region"
        aria-label={moreLabel}
        hidden={!moreOpen}
      >
        {moreOpen ? (
          <>
            <div
              className="hc-more-pills"
              role="group"
              aria-label={isCkb ? 'مۆدیولەکانی چاککردنەوەی دەنگ' : 'Voice repair modules'}
            >
              <PillToggle
                label={t.proDePlosive}
                pressed={rackSettings.deplosive}
                disabled={disabled}
                title={
                  isCkb
                    ? 'لابردنی تەقەی هەوای مایکرۆفۆن لە پیتە توندەکاندا'
                    : 'Soften low-end mic pops and plosive bursts'
                }
                onToggle={() => toggleRackFlag({ deplosive: !rackSettings.deplosive })}
              />
              <PillToggle
                label={t.deClick}
                pressed={rackSettings.mouthDeclick}
                disabled={disabled}
                title={
                  isCkb
                    ? 'لابردنی کرتەی لێو و ناودەم لە تۆمارەکەدا'
                    : 'Remove lip and mouth clicks'
                }
                onToggle={() => toggleRackFlag({ mouthDeclick: !rackSettings.mouthDeclick })}
              />
              <PillToggle
                label={t.proDeEss}
                pressed={rackSettings.deess}
                disabled={disabled}
                title={
                  isCkb
                    ? 'نەرمکردنی دەنگی تیژی پیتی س و ش'
                    : 'Tame harsh high-frequency sibilance'
                }
                onToggle={() => toggleRackFlag({ deess: !rackSettings.deess })}
              />
              <PillToggle
                label={t.deClip}
                pressed={rackSettings.declip}
                disabled={disabled}
                title={
                  isCkb
                    ? 'چاککردنەوەی لوتکە شێواو و تەقیوەکانی دەنگ'
                    : 'Fix distorted loud peaks'
                }
                onToggle={() => toggleRackFlag({ declip: !rackSettings.declip })}
              />
              <PillToggle
                label={`${t.proHpf} ${rackSettings.hpfCutoffHz} Hz`}
                pressed={hpfOn}
                disabled={disabled}
                title={
                  isCkb
                    ? `فلتەری بڕینی لەرینەوەی نزم لە خوار ${rackSettings.hpfCutoffHz} Hz`
                    : `High-pass rumble filter below ${rackSettings.hpfCutoffHz} Hz`
                }
                onToggle={() => toggleRackFlag({ hpfEnabled: !hpfOn })}
              />
            </div>

            <div className="hc-mix-control" data-disabled={!hasCleanedAudio ? 'true' : 'false'}>
              <label htmlFor={mixInputId} className="hc-mix-label">
                {t.wetDryMix}
              </label>
              <input
                id={mixInputId}
                type="range"
                className="hc-mix-range"
                min={0}
                max={100}
                step={5}
                value={mixPct}
                disabled={!hasCleanedAudio}
                onChange={(e) => onMixChange(Number(e.target.value))}
                aria-valuetext={isCkb ? `${mixPct}% پاککراوە` : `${mixPct}% cleaned`}
                title={
                  hasCleanedAudio
                    ? isCkb
                      ? `تێکەڵکردن: ${mixPct}% پاککراوە / ${100 - mixPct}% سەرەکی`
                      : `Wet/Dry mix: ${mixPct}% Cleaned / ${100 - mixPct}% Original`
                    : t.activeAfterClean
                }
              />
              <span className="hc-mix-val mono" dir="ltr" aria-hidden="true">
                {mixPct}%
              </span>
              <span className="hc-mix-hint">
                {hasCleanedAudio ? t.realTimeBlend : t.activeAfterClean}
              </span>
            </div>
          </>
        ) : null}
      </div>
    </section>
  );
}
