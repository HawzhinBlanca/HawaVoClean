import { useEffect, useId, useMemo, useRef, useState, type ChangeEvent, type FormEvent } from 'react';
import { previewRegion } from '../state/actions';
import { useI18n, type TranslationCatalog } from '../state/i18n';
import { useStore } from '../state/store';
import {
  AMBIENCE_FLOOR_OPTIONS,
  BUILTIN_PRESETS,
  DEFAULT_NAMING_TEMPLATE,
  HPF_MAX_HZ,
  HPF_MIN_HZ,
  deleteUserPreset,
  exportPresetJson,
  formatBatchOutputName,
  importPresetJson,
  loadUserPresets,
  saveUserPreset,
  validateNamingTemplate,
  type DeliveryPresetId,
  type ExportFormatId,
  type StereoModeId,
  type StudioRackSettings,
  type UserPreset,
} from '../state/presets';
import '../styles/studio-rack.css';
import { RotaryKnob } from './controls/RotaryKnob';

export interface StudioRackProps {
  settings: StudioRackSettings;
  onChange: (next: StudioRackSettings) => void;
  isVideoSource?: boolean | undefined;
  disabled?: boolean | undefined;
  presets?: readonly UserPreset[] | undefined;
  activePresetId?: string | null | undefined;
  onSelectPreset?: ((preset: UserPreset) => void) | undefined;
  onSavePreset?: ((name: string, settings: StudioRackSettings) => void) | undefined;
  onDeletePreset?: ((presetId: string) => void) | undefined;
  onImportPreset?: ((preset: UserPreset) => void) | undefined;
  onExportPreset?: ((json: string, preset: UserPreset) => void) | undefined;
  namingTemplate?: string | undefined;
  onNamingTemplateChange?: ((template: string) => void) | undefined;
  sampleFileName?: string | undefined;
  activeProfile?: string | undefined;
  canPreview?: boolean | undefined;
  onPreviewRegion?: (() => void | Promise<unknown>) | undefined;
  className?: string | undefined;
}

const DELIVERY_OPTIONS: readonly {
  id: DeliveryPresetId;
  labelKey: keyof TranslationCatalog;
  descKey: keyof TranslationCatalog;
}[] = [
  { id: 'match_input', labelKey: 'srDeliveryMatchLabel', descKey: 'srDeliveryMatchDesc' },
  { id: 'ebu_r128', labelKey: 'proDeliveryEbu', descKey: 'srDeliveryEbuDesc' },
  { id: 'atsc_a85', labelKey: 'srDeliveryAtscLabel', descKey: 'srDeliveryAtscDesc' },
  { id: 'podcast', labelKey: 'proDeliveryPodcast', descKey: 'srDeliveryPodcastDesc' },
  { id: 'streaming', labelKey: 'proDeliveryStream', descKey: 'srDeliveryStreamDesc' },
];

const EXPORT_FORMAT_OPTIONS: readonly {
  id: ExportFormatId;
  labelKey: keyof TranslationCatalog;
  videoOnly?: boolean;
}[] = [
  { id: 'wav24', labelKey: 'srFormatWav24' },
  { id: 'wav32f', labelKey: 'srFormatWav32f' },
  { id: 'aiff', labelKey: 'srFormatAiff' },
  { id: 'flac', labelKey: 'srFormatFlac' },
  { id: 'mp3', labelKey: 'srFormatMp3' },
  { id: 'aac', labelKey: 'srFormatAac' },
  { id: 'ogg', labelKey: 'srFormatOgg' },
  { id: 'opus', labelKey: 'srFormatOpus' },
  { id: 'video_mux', labelKey: 'srFormatMuxVideo', videoOnly: true },
];

const STEREO_MODE_OPTIONS: readonly { id: StereoModeId; labelKey: keyof TranslationCatalog }[] = [
  { id: 'auto', labelKey: 'proStereoAuto' },
  { id: 'dual_mono_same', labelKey: 'srStereoDualMono' },
  { id: 'split_speakers', labelKey: 'srStereoSplitSpeakers' },
  { id: 'true_stereo_ms', labelKey: 'srStereoTrueMs' },
];

type FinishingBooleanKey =
  | 'deplosive'
  | 'mouthDeclick'
  | 'declip'
  | 'deess'
  | 'tonalRestoration'
  | 'levelRider';

const FINISHING_TOGGLES: readonly {
  key: FinishingBooleanKey;
  labelKey: keyof TranslationCatalog;
  titleKey: keyof TranslationCatalog;
}[] = [
  { key: 'deplosive', labelKey: 'proDePlosive', titleKey: 'srTitleDePlosive' },
  { key: 'mouthDeclick', labelKey: 'deClick', titleKey: 'srTitleDeClick' },
  { key: 'declip', labelKey: 'deClip', titleKey: 'srTitleDeClip' },
  { key: 'deess', labelKey: 'proDeEss', titleKey: 'srTitleDeEss' },
  { key: 'tonalRestoration', labelKey: 'proTonal', titleKey: 'srTitleTonal' },
  { key: 'levelRider', labelKey: 'proLeveler', titleKey: 'srTitleLeveler' },
];

function formatAmbienceLabel(db: number | null, offLabel: string): string {
  return db === null ? offLabel : `${db} dB`;
}

export function StudioRack({
  settings,
  onChange,
  isVideoSource = false,
  disabled = false,
  presets: controlledPresets,
  activePresetId: controlledActivePresetId,
  onSelectPreset,
  onSavePreset,
  onDeletePreset,
  onImportPreset,
  onExportPreset,
  namingTemplate: controlledNamingTemplate,
  onNamingTemplateChange,
  sampleFileName = 'interview',
  activeProfile = 'studio_pro',
  canPreview: controlledCanPreview,
  onPreviewRegion,
  className,
}: StudioRackProps) {
  const { t } = useI18n();
  const uid = useId();
  const mountedRef = useRef(true);
  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
    };
  }, []);
  const storeEngineReady = useStore((s) => s.engineStatus === 'ready');
  const storeHasSource = useStore((s) => Boolean(s.source && s.original));
  const effectiveCanPreview =
    controlledCanPreview !== undefined
      ? controlledCanPreview
      : storeEngineReady && storeHasSource;
  const [previewing, setPreviewing] = useState(false);
  const [internalUserPresets, setInternalUserPresets] = useState<UserPreset[]>(() =>
    controlledPresets ? [] : loadUserPresets(),
  );
  const [internalActiveId, setInternalActiveId] = useState<string>('');
  const [panelMode, setPanelMode] = useState<'none' | 'save' | 'import' | 'export'>('none');
  const [saveName, setSaveName] = useState('');
  const [importText, setImportText] = useState('');
  const [exportedJson, setExportedJson] = useState('');
  const [feedback, setFeedback] = useState<{ kind: 'status' | 'error'; text: string } | null>(null);

  const allPresets = useMemo<readonly UserPreset[]>(() => {
    if (controlledPresets) return controlledPresets;
    return [...BUILTIN_PRESETS, ...internalUserPresets];
  }, [controlledPresets, internalUserPresets]);

  const builtinList = useMemo(() => allPresets.filter((p) => p.builtin), [allPresets]);
  const userList = useMemo(() => allPresets.filter((p) => !p.builtin), [allPresets]);

  const activePresetId =
    controlledActivePresetId !== undefined ? (controlledActivePresetId ?? '') : internalActiveId;
  const selectedPreset = useMemo(
    () => allPresets.find((p) => p.id === activePresetId) ?? null,
    [allPresets, activePresetId],
  );

  const safeStrength = Number.isFinite(settings.strength) ? settings.strength : 0.75;
  const strengthPct = Math.round(Math.min(1, Math.max(0.1, safeStrength)) * 100);
  const hpfActive = settings.hpfEnabled !== false;
  const effectiveNamingTemplate =
    controlledNamingTemplate ?? settings.namingTemplate ?? DEFAULT_NAMING_TEMPLATE;
  const namingCheck = validateNamingTemplate(effectiveNamingTemplate);

  const outputPreview = useMemo(() => {
    const presetSlug = selectedPreset
      ? selectedPreset.name.toLowerCase().replace(/[^a-z0-9]+/g, '_').replace(/^_|_$/g, '')
      : settings.deliveryPreset;
    return formatBatchOutputName(effectiveNamingTemplate, {
      name: sampleFileName,
      profile: activeProfile,
      preset: presetSlug || settings.deliveryPreset,
      exportFormat: settings.exportFormat,
    });
  }, [
    effectiveNamingTemplate,
    sampleFileName,
    activeProfile,
    selectedPreset,
    settings.deliveryPreset,
    settings.exportFormat,
  ]);

  const patchSettings = (partial: Partial<StudioRackSettings>): void => {
    if (disabled) return;
    onChange({ ...settings, ...partial });
  };

  const handlePresetSelect = (e: ChangeEvent<HTMLSelectElement>): void => {
    const id = e.target.value;
    if (!id) {
      setInternalActiveId('');
      return;
    }
    const found = allPresets.find((p) => p.id === id);
    if (!found) return;
    setInternalActiveId(found.id);
    setFeedback({ kind: 'status', text: `${t.srFeedbackLoadedPrefix} "${found.name}".` });
    if (onSelectPreset) {
      onSelectPreset(found);
    } else {
      onChange({ ...found.settings });
    }
  };

  const handleSaveSubmit = (e: FormEvent): void => {
    e.preventDefault();
    if (disabled) return;
    const trimmed = saveName.trim();
    if (!trimmed) {
      setFeedback({ kind: 'error', text: t.srFeedbackEnterName });
      return;
    }
    try {
      let persisted = true;
      if (onSavePreset) {
        onSavePreset(trimmed, settings);
      } else {
        const saved = saveUserPreset({ name: trimmed, settings });
        const reloaded = loadUserPresets();
        persisted = reloaded.some((p) => p.id === saved.id);
        setInternalUserPresets(
          persisted
            ? reloaded
            : [...internalUserPresets.filter((p) => p.id !== saved.id), saved],
        );
        setInternalActiveId(saved.id);
      }
      setSaveName('');
      setPanelMode('none');
      setFeedback({
        kind: 'status',
        text: persisted
          ? `${t.srFeedbackSavedPrefix} "${trimmed}".`
          : `${t.srFeedbackSavedPrefix} "${trimmed}" ${t.srFeedbackSessionSuffix}`,
      });
    } catch (err) {
      setFeedback({
        kind: 'error',
        text: err instanceof Error ? err.message : t.srFeedbackSaveErr,
      });
    }
  };

  const handleDeleteSelected = (): void => {
    if (disabled || !selectedPreset || selectedPreset.builtin) return;
    try {
      if (onDeletePreset) {
        onDeletePreset(selectedPreset.id);
      } else {
        deleteUserPreset(selectedPreset.id);
        const reloaded = loadUserPresets();
        setInternalUserPresets(
          reloaded.length > 0
            ? reloaded
            : internalUserPresets.filter((p) => p.id !== selectedPreset.id),
        );
        setInternalActiveId('');
      }
      setFeedback({ kind: 'status', text: `${t.srFeedbackDeletedPrefix} "${selectedPreset.name}".` });
    } catch (err) {
      setFeedback({
        kind: 'error',
        text: err instanceof Error ? err.message : t.srFeedbackDeleteErr,
      });
    }
  };

  const handleExportClick = (): void => {
    if (disabled) return;
    const snapshot: UserPreset = selectedPreset
      ? { ...selectedPreset, settings }
      : {
          id: 'user:studio-rack-export',
          name: 'Custom Studio Rack',
          builtin: false,
          createdAt: new Date().toISOString(),
          settings,
        };
    try {
      const json = exportPresetJson(snapshot);
      setExportedJson(json);
      setPanelMode('export');
      onExportPreset?.(json, snapshot);
      setFeedback({ kind: 'status', text: `${t.srFeedbackExportedPrefix} "${snapshot.name}" ${t.srFeedbackExportedSuffix}` });
    } catch (err) {
      setFeedback({
        kind: 'error',
        text: err instanceof Error ? err.message : t.srFeedbackExportErr,
      });
    }
  };

  const handleImportSubmit = (e: FormEvent): void => {
    e.preventDefault();
    if (disabled) return;
    const res = importPresetJson(importText);
    if (!res.ok) {
      setFeedback({ kind: 'error', text: res.error });
      return;
    }
    try {
      let persisted = true;
      if (onImportPreset) {
        onImportPreset(res.preset);
      } else {
        const saved = saveUserPreset({
          name: res.preset.name,
          ...(res.preset.description !== undefined ? { description: res.preset.description } : {}),
          settings: res.preset.settings,
        });
        const reloaded = loadUserPresets();
        persisted = reloaded.some((p) => p.id === saved.id);
        setInternalUserPresets(
          persisted
            ? reloaded
            : [...internalUserPresets.filter((p) => p.id !== saved.id), saved],
        );
        setInternalActiveId(saved.id);
      }
      onChange({ ...res.preset.settings });
      setImportText('');
      setPanelMode('none');
      setFeedback({
        kind: 'status',
        text: persisted
          ? `${t.srFeedbackImportedPrefix} "${res.preset.name}".`
          : `${t.srFeedbackImportedPrefix} "${res.preset.name}" ${t.srFeedbackSessionSuffix}`,
      });
    } catch (err) {
      setFeedback({
        kind: 'error',
        text: err instanceof Error ? err.message : t.srFeedbackImportErr,
      });
    }
  };

  const handleNamingChange = (e: ChangeEvent<HTMLInputElement>): void => {
    const nextTpl = e.target.value;
    if (onNamingTemplateChange) {
      onNamingTemplateChange(nextTpl);
    } else {
      patchSettings({ namingTemplate: nextTpl });
    }
  };

  const handlePreviewClick = (): void => {
    if (disabled || !effectiveCanPreview || previewing) return;
    setPreviewing(true);
    const run = onPreviewRegion ? onPreviewRegion() : previewRegion();
    void Promise.resolve(run).finally(() => {
      if (mountedRef.current) setPreviewing(false);
    });
  };

  return (
    <section
      className={`studio-rack${className ? ` ${className}` : ''}`}
      aria-label={t.srAriaLabel}
      data-disabled={disabled ? 'true' : 'false'}
    >
      <div className="sr-header">
        <div className="sr-title-group">
          <h3 className="sr-title">{t.srTitle}</h3>
          <span className="sr-subtitle">
            {selectedPreset ? selectedPreset.name : t.srCustomParams}
          </span>
        </div>

        <div className="sr-preset-bar">
          <div className="sr-preset-select-wrap">
            <label htmlFor={`${uid}-preset`} className="sr-only">
              {t.srPresetLabel}
            </label>
            <select
              id={`${uid}-preset`}
              className="sr-select"
              value={activePresetId}
              onChange={handlePresetSelect}
              disabled={disabled}
            >
              <option value="">{t.srCustomSettings}</option>
              {builtinList.length > 0 ? (
                <optgroup label={t.srBuiltinPresets}>
                  {builtinList.map((preset) => (
                    <option key={preset.id} value={preset.id}>
                      {preset.name}
                    </option>
                  ))}
                </optgroup>
              ) : null}
              {userList.length > 0 ? (
                <optgroup label={t.srUserPresets}>
                  {userList.map((preset) => (
                    <option key={preset.id} value={preset.id}>
                      {preset.name}
                    </option>
                  ))}
                </optgroup>
              ) : null}
            </select>
          </div>

          <div className="sr-preset-actions">
            <button
              type="button"
              className="sr-btn sr-btn-preview"
              disabled={disabled || !effectiveCanPreview || previewing}
              aria-label={t.srPreviewAria}
              title={
                effectiveCanPreview
                  ? t.srPreviewTitleReady
                  : t.srPreviewTitleDisabled
              }
              onClick={handlePreviewClick}
            >
              {previewing ? t.srPreviewing : t.srPreviewBtn}
            </button>
            <button
              type="button"
              className="sr-btn"
              disabled={disabled}
              aria-expanded={panelMode === 'save'}
              onClick={() => {
                setFeedback(null);
                setPanelMode((m) => (m === 'save' ? 'none' : 'save'));
              }}
            >
              {t.srSaveBtn}
            </button>
            <button
              type="button"
              className="sr-btn"
              disabled={disabled}
              aria-expanded={panelMode === 'import'}
              onClick={() => {
                setFeedback(null);
                setPanelMode((m) => (m === 'import' ? 'none' : 'import'));
              }}
            >
              {t.srImportBtn}
            </button>
            <button
              type="button"
              className="sr-btn"
              disabled={disabled}
              aria-expanded={panelMode === 'export'}
              onClick={handleExportClick}
            >
              {t.srExportBtn}
            </button>
            {selectedPreset && !selectedPreset.builtin ? (
              <button
                type="button"
                className="sr-btn sr-btn-danger"
                disabled={disabled}
                aria-label={`${t.srDeletePresetAriaPrefix} ${selectedPreset.name}`}
                onClick={handleDeleteSelected}
              >
                {t.srDeleteBtn}
              </button>
            ) : null}
          </div>
        </div>
      </div>

      {panelMode === 'save' ? (
        <form className="sr-subpanel" onSubmit={handleSaveSubmit} aria-label={t.srSaveFormAria}>
          <label htmlFor={`${uid}-save-name`} className="sr-label">
            {t.srPresetNameLabel}
          </label>
          <div className="sr-subpanel-row">
            <input
              id={`${uid}-save-name`}
              type="text"
              className="sr-text-input"
              value={saveName}
              onChange={(e) => setSaveName(e.target.value)}
              placeholder={t.srPresetNamePlaceholder}
              maxLength={80}
              disabled={disabled}
            />
            <button type="submit" className="sr-btn sr-btn-primary" disabled={disabled}>
              {t.srSavePresetSubmit}
            </button>
            <button
              type="button"
              className="sr-btn"
              onClick={() => setPanelMode('none')}
            >
              {t.cancelBtn}
            </button>
          </div>
        </form>
      ) : null}

      {panelMode === 'import' ? (
        <form className="sr-subpanel" onSubmit={handleImportSubmit} aria-label={t.srImportFormAria}>
          <label htmlFor={`${uid}-import-json`} className="sr-label">
            {t.srPasteJsonLabel}
          </label>
          <textarea
            id={`${uid}-import-json`}
            className="sr-textarea"
            value={importText}
            onChange={(e) => setImportText(e.target.value)}
            placeholder='{"schema":"hawavoclean.preset.v1","schemaVersion":1,"preset":{...}}'
            disabled={disabled}
          />
          <div className="sr-subpanel-row">
            <button type="submit" className="sr-btn sr-btn-primary" disabled={disabled}>
              {t.srImportPresetSubmit}
            </button>
            <button
              type="button"
              className="sr-btn"
              onClick={() => setPanelMode('none')}
            >
              {t.cancelBtn}
            </button>
          </div>
        </form>
      ) : null}

      {panelMode === 'export' ? (
        <div className="sr-subpanel" role="region" aria-label={t.srExportRegionAria}>
          <label htmlFor={`${uid}-export-json`} className="sr-label">
            {t.srPortableJsonLabel}
          </label>
          <textarea
            id={`${uid}-export-json`}
            className="sr-textarea"
            value={exportedJson}
            readOnly
          />
          <div className="sr-subpanel-row">
            <button
              type="button"
              className="sr-btn"
              onClick={() => setPanelMode('none')}
            >
              {t.srCloseBtn}
            </button>
          </div>
        </div>
      ) : null}

      {feedback ? (
        feedback.kind === 'error' ? (
          <p className="sr-error" role="alert">
            {feedback.text}
          </p>
        ) : (
          <p className="sr-status" role="status" aria-live="polite">
            {feedback.text}
          </p>
        )
      ) : null}

      {/* Amount / Strength — FabFilter/Waves tactile rotary dial with accessible range input */}
      <div className="sr-section" style={{ alignItems: 'center' }}>
        <RotaryKnob
          inputId={`${uid}-strength`}
          label={t.srAmountStrength}
          value={strengthPct}
          min={10}
          max={100}
          step={5}
          defaultValue={75}
          formatValue={(v) => `${Math.round(v)}%`}
          readoutTestId="strength-readout"
          accent="cyan"
          size="md"
          disabled={disabled}
          onChange={(pct) => patchSettings({ strength: Math.round(pct) / 100 })}
        />
      </div>

      {/* Ambience Floor */}
      <div className="sr-section">
        <div className="sr-row-head">
          <span className="sr-label" id={`${uid}-amb-label`}>
            {t.srAmbienceFloor}
          </span>
          <span className="sr-readout">{formatAmbienceLabel(settings.ambienceFloorDb, t.polishOff)}</span>
        </div>
        <div
          className="sr-pill-group"
          role="group"
          aria-labelledby={`${uid}-amb-label`}
        >
          {AMBIENCE_FLOOR_OPTIONS.map((db) => {
            const selected = settings.ambienceFloorDb === db;
            return (
              <button
                key={db === null ? 'off' : String(db)}
                type="button"
                className="sr-pill"
                aria-pressed={selected}
                disabled={disabled}
                onClick={() => patchSettings({ ambienceFloorDb: db })}
              >
                {formatAmbienceLabel(db, t.polishOff)}
              </button>
            );
          })}
        </div>
      </div>

      {/* Compact Finishing Toggles */}
      <div className="sr-section">
        <div className="sr-row-head">
          <span className="sr-label" id={`${uid}-fin-label`}>
            {t.srFinishingChain}
          </span>
          <span className="sr-readout">
            {hpfActive ? `${t.proHpf} ${settings.hpfCutoffHz} Hz` : t.srHpfBypass}
          </span>
        </div>
        <div
          className="sr-pill-group"
          role="group"
          aria-labelledby={`${uid}-fin-label`}
        >
          <button
            type="button"
            className="sr-pill"
            aria-pressed={hpfActive}
            disabled={disabled}
            title={t.srHpfTitle}
            onClick={() => patchSettings({ hpfEnabled: !hpfActive })}
          >
            <span className="sr-led" aria-hidden="true" />
            {t.proHpf}
          </button>
          {FINISHING_TOGGLES.map((toggle) => {
            const active = settings[toggle.key];
            return (
              <button
                key={toggle.key}
                type="button"
                className="sr-pill"
                aria-pressed={active}
                disabled={disabled}
                title={t[toggle.titleKey]}
                onClick={() => patchSettings({ [toggle.key]: !active })}
              >
                <span className="sr-led" aria-hidden="true" />
                {t[toggle.labelKey]}
              </button>
            );
          })}
        </div>

        {hpfActive ? (
          <div className="sr-hpf-row" style={{ justifyContent: 'center' }}>
            <RotaryKnob
              inputId={`${uid}-hpf-hz`}
              label={t.srHpfCutoff}
              value={settings.hpfCutoffHz}
              min={HPF_MIN_HZ}
              max={HPF_MAX_HZ}
              step={5}
              defaultValue={80}
              formatValue={(v) => `${Math.round(v)} Hz`}
              accent="amber"
              size="sm"
              disabled={disabled}
              onChange={(hz) =>
                patchSettings({
                  hpfCutoffHz: Math.min(HPF_MAX_HZ, Math.max(HPF_MIN_HZ, Math.round(hz))),
                })
              }
            />
          </div>
        ) : null}
      </div>

      {/* Delivery Target Pills */}
      <div className="sr-section">
        <span className="sr-label" id={`${uid}-delivery-label`}>
          {t.srDeliveryTarget}
        </span>
        <div
          className="sr-pill-group"
          role="group"
          aria-labelledby={`${uid}-delivery-label`}
        >
          {DELIVERY_OPTIONS.map((opt) => (
            <button
              key={opt.id}
              type="button"
              className="sr-pill"
              aria-pressed={settings.deliveryPreset === opt.id}
              disabled={disabled}
              title={t[opt.descKey]}
              onClick={() => patchSettings({ deliveryPreset: opt.id })}
            >
              {t[opt.labelKey]}
            </button>
          ))}
        </div>
      </div>

      {/* Export Format & Stereo Mode */}
      <div className="sr-grid-2">
        <div className="sr-section">
          <span className="sr-label" id={`${uid}-format-label`}>
            {t.srExportFormat}
          </span>
          <div
            className="sr-pill-group"
            role="group"
            aria-labelledby={`${uid}-format-label`}
          >
            {EXPORT_FORMAT_OPTIONS.map((opt) => {
              const formatDisabled = disabled || (opt.videoOnly === true && !isVideoSource);
              const optLabel = t[opt.labelKey];
              return (
                <button
                  key={opt.id}
                  type="button"
                  className="sr-pill"
                  aria-pressed={settings.exportFormat === opt.id}
                  disabled={formatDisabled}
                  title={
                    opt.videoOnly && !isVideoSource
                      ? t.srFormatMuxVideoOnlyTitle
                      : optLabel
                  }
                  onClick={() => {
                    if (!formatDisabled) {
                      patchSettings({ exportFormat: opt.id });
                    }
                  }}
                >
                  {optLabel}
                </button>
              );
            })}
          </div>
        </div>

        <div className="sr-section">
          <label htmlFor={`${uid}-stereo`} className="sr-label">
            {t.srStereoRouting}
          </label>
          <select
            id={`${uid}-stereo`}
            className="sr-select"
            value={settings.stereoMode}
            disabled={disabled}
            onChange={(e) => patchSettings({ stereoMode: e.target.value as StereoModeId })}
          >
            {STEREO_MODE_OPTIONS.map((opt) => (
              <option key={opt.id} value={opt.id}>
                {t[opt.labelKey]}
              </option>
            ))}
          </select>
        </div>
      </div>

      {/* Batch Output Naming Template */}
      <div className="sr-section">
        <label htmlFor={`${uid}-naming`} className="sr-label">
          {t.srNamingTemplate}
        </label>
        <input
          id={`${uid}-naming`}
          type="text"
          className="sr-text-input"
          value={effectiveNamingTemplate}
          onChange={handleNamingChange}
          placeholder={DEFAULT_NAMING_TEMPLATE}
          disabled={disabled}
          aria-invalid={!namingCheck.ok}
          aria-describedby={`${uid}-naming-preview`}
        />
        <div id={`${uid}-naming-preview`} className="sr-naming-preview">
          <span>
            {namingCheck.ok ? t.srPreviewPrefix : namingCheck.error}
          </span>
          <code>{outputPreview}</code>
        </div>
      </div>
    </section>
  );
}
