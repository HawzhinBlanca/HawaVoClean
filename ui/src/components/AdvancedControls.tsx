import type { Profile } from '../api/types';
import { useI18n, type TranslationCatalog } from '../state/i18n';
import { jobInFlight, useStore } from '../state/store';
import { previewRegion, toggleAdvancedOpen, updateRackSettings } from '../state/actions';
import { ProfileControl } from './ProfileControl';
import { RestoreControl } from './RestoreControl';
import { StudioRack } from './StudioRack';
import { sourceHasVideo } from './VideoPreview';

const PROFILE_LABEL_KEY: Record<Profile, keyof TranslationCatalog> = {
  studio_pro: 'profileStudioPro',
  dereverb: 'profileDereverb',
  studio: 'profileStudio',
  lowband: 'profileLowband',
  production: 'profileProduction',
};

export function AdvancedControls() {
  const { t, isRtl } = useI18n();
  const advancedOpen = useStore((s) => s.advancedOpen);
  const profile = useStore((s) => s.profile);
  const mode = useStore((s) => s.mode);
  const speakerId = useStore((s) => s.speakerId);
  const source = useStore((s) => s.source);
  const original = useStore((s) => s.original);
  const engineReady = useStore((s) => s.engineStatus === 'ready');
  const job = useStore((s) => s.job);
  const rackSettings = useStore((s) => s.rackSettings);
  const batchNamingTemplate = useStore((s) => s.batchNamingTemplate);
  const setBatchNamingTemplate = useStore((s) => s.setBatchNamingTemplate);

  const profileKey = PROFILE_LABEL_KEY[profile];
  const profileLabel = profileKey ? t[profileKey] : profile;
  const modeLabel =
    mode === 'restore' ? `${t.rcModeRestore}${speakerId ? ` (${speakerId})` : ''}` : t.rcModeNatural;
  const summary = `${profileLabel} · ${modeLabel}`;
  const running = jobInFlight(job);
  const canPreview = engineReady && Boolean(source && original) && !running;
  const sampleFileName = source?.name ? source.name.replace(/\.[^.]+$/, '') : 'interview';

  return (
    <div className={`advanced-controls${advancedOpen ? ' open' : ''}`}>
      <button
        type="button"
        className="advanced-toggle"
        onClick={toggleAdvancedOpen}
        aria-expanded={advancedOpen}
        aria-controls="advanced-controls-panel"
      >
        <span className="adv-left">
          <span className="adv-icon" aria-hidden="true">
            {advancedOpen ? '▾' : isRtl ? '◂' : '▸'}
          </span>
          <span className="adv-title caps">{t.advTitle}</span>
        </span>
        <span className="adv-summary">{summary}</span>
      </button>

      {advancedOpen ? (
        <div id="advanced-controls-panel" className="advanced-body">
          <ProfileControl />
          <RestoreControl />
          <StudioRack
            settings={rackSettings}
            onChange={updateRackSettings}
            isVideoSource={sourceHasVideo(source?.path, original)}
            disabled={running}
            canPreview={canPreview}
            onPreviewRegion={previewRegion}
            namingTemplate={batchNamingTemplate}
            onNamingTemplateChange={setBatchNamingTemplate}
            sampleFileName={sampleFileName}
            activeProfile={profile}
          />
        </div>
      ) : null}
    </div>
  );
}
