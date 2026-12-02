import { useI18n } from '../state/i18n';
import { useStore } from '../state/store';
import { IconBolt, IconCheck, IconClip } from './Icons';
import { sourceHasVideo } from './VideoPreview';

export function SmartExplanation() {
  const { t, locale } = useI18n();
  const source = useStore((s) => s.source);
  const analyzing = useStore((s) => s.analyzing);
  const original = useStore((s) => s.original);
  const report = useStore((s) => s.report);
  const mode = useStore((s) => s.mode);
  const profile = useStore((s) => s.profile);
  const loudnessMatch = useStore((s) => s.loudnessMatch);
  const gainOffsetDb = useStore((s) => s.gainOffsetDb);
  const isMp4 = Boolean(
    source && sourceHasVideo(source.path, original) && source.name.toLowerCase().endsWith('.mp4'),
  );

  if (!source) {
    return (
      <div className="smart-explanation empty" role="region" aria-label={t.seEmptyAria}>
        <div className="se-header">
          <IconClip size={14} />
          <span className="se-title">{t.seStep1Title}</span>
        </div>
        <p className="se-body">{t.seStep1Body}</p>
      </div>
    );
  }

  if (analyzing || !original) {
    return (
      <div className="smart-explanation analyzing" role="region" aria-label={t.seAnalyzingAria}>
        <div className="se-header">
          <span className="se-spinner" aria-hidden="true" />
          <span className="se-title">{t.seAnalyzingTitle}</span>
        </div>
        <p className="se-body">{t.seAnalyzingBody}</p>
      </div>
    );
  }

  if (report?.separation) {
    const separation = report.separation;
    return (
      <div className="smart-explanation done" role="region" aria-label={t.seSepAria}>
        <div className="se-header">
          <IconCheck size={14} />
          <span className="se-title">{t.seSepTitle}</span>
          <span className="se-badge med">{t.seExperimental}</span>
        </div>
        <p className="se-body">
          {separation.operation === 'extract' ? t.seKept : t.seRemoved}: {separation.prompt}.{' '}
          {t.seSepBody}
        </p>
      </div>
    );
  }

  if (report) {
    const s = report.summary;
    const enhanced = s.enhanced ?? 0;
    const total = s.units_total ?? 0;
    const reverted = s.reverted ?? 0;
    const continuity = (s.continuity_crossfaded ?? 0) + (s.continuity_reverted ?? 0);

    return (
      <div className="smart-explanation done" role="region" aria-label={t.seDoneAria}>
        <div className="se-header">
          <IconCheck size={14} />
          <span className="se-title">{t.seDoneTitle}</span>
          <span className="se-badge safe">{t.seGuardsRecorded}</span>
        </div>
        <div className="se-metrics">
          <div className="se-metric">
            <span className="se-metric-label">{t.seMetricEnhancedSpeech}</span>
            <span className="se-metric-val mono">{enhanced} / {total} {t.seUnitsLower}</span>
          </div>
          <div className="se-metric">
            <span className="se-metric-label">{t.seMetricPreservedOrig}</span>
            <span className="se-metric-val mono">{reverted} {t.seUnitsLower}</span>
          </div>
          {continuity > 0 ? (
            <div className="se-metric">
              <span className="se-metric-label">{t.seMetricContinuity}</span>
              <span className="se-metric-val mono">{continuity}</span>
            </div>
          ) : null}
        </div>
        <p className="se-body">
          {t.seDoneBodyPrefix}
          {loudnessMatch && Number.isFinite(gainOffsetDb) && Math.abs(gainOffsetDb) > 0.05
            ? ` ${t.seLevelMatchPrefix} (${gainOffsetDb > 0 ? '+' : ''}${gainOffsetDb.toFixed(1)} dB ${t.seLevelMatchMid}) ${t.seLevelMatchSuffix}`
            : ` ${t.seCompareExportHint}`}
        </p>
        {isMp4 ? (
          <div className="se-mp4-notice" role="note" aria-label={t.seMp4NoteAria}>
            <span className="se-mp4-tag">{t.seMp4MasterTag}</span>
            <p className="se-mp4-detail">{t.seMp4MasterDetail}</p>
          </div>
        ) : null}
      </div>
    );
  }

  // Source and analysis are ready, awaiting Clean press.
  const nf = original.noise_floor_db;
  const lufs = original.loudness.integrated_lufs;
  let noiseCategory = t.seNoiseClean;
  let noiseSeverity: 'low' | 'med' | 'high' = 'low';

  if (nf !== null && Number.isFinite(nf)) {
    if (nf > -45) {
      noiseCategory = `${t.seNoiseHigh} (${nf.toFixed(1)} dB)`;
      noiseSeverity = 'high';
    } else if (nf > -55) {
      noiseCategory = `${t.seNoiseModerate} (${nf.toFixed(1)} dB)`;
      noiseSeverity = 'med';
    } else {
      noiseCategory = `${t.seNoiseLow} (${nf.toFixed(1)} dB)`;
      noiseSeverity = 'low';
    }
  }

  const lufsStr = lufs !== null && Number.isFinite(lufs) ? `${lufs.toFixed(1)} LUFS` : '— LUFS';
  const profileDisplay =
    locale === 'en'
      ? profile.replace('_', ' ').toUpperCase()
      : profile === 'studio_pro'
        ? t.profileStudioPro
        : profile === 'dereverb'
          ? t.profileDereverb
          : profile === 'studio'
            ? t.profileStudio
            : profile === 'lowband'
              ? t.profileLowband
              : t.profileProduction;
  const modeDisplay =
    locale === 'en'
      ? mode.toUpperCase()
      : mode === 'restore'
        ? t.rcModeRestore
        : t.rcModeNatural;

  return (
    <div className="smart-explanation armed" role="region" aria-label={t.seArmedAria}>
      <div className="se-header">
        <IconBolt size={14} />
        <span className="se-title">{t.seArmedTitle}</span>
        <span className={`se-badge ${noiseSeverity}`}>{noiseCategory}</span>
      </div>
      <div className="se-metrics">
        <div className="se-metric">
          <span className="se-metric-label">{t.seMetricLoudness}</span>
          <span className="se-metric-val mono">{lufsStr}</span>
        </div>
        <div className="se-metric">
          <span className="se-metric-label">{t.format}</span>
          <span className="se-metric-val mono">
            {Math.round(original.sample_rate / 1000)} kHz · {original.channels}{t.channelsSuffix}
          </span>
        </div>
        <div className="se-metric">
          <span className="se-metric-label">{t.seMetricStrategy}</span>
          <span className="se-metric-val mono">{profileDisplay} · {modeDisplay}</span>
        </div>
      </div>
      <p className="se-body">
        {mode === 'restore' ? t.seArmedRestoreBody : t.seArmedNaturalBody}
      </p>
      {isMp4 ? (
        <div className="se-mp4-notice" role="note" aria-label={t.seMp4NoteAria}>
          <span className="se-mp4-tag">{t.seMp4IsolatedTag}</span>
          <p className="se-mp4-detail">{t.seMp4IsolatedDetail}</p>
        </div>
      ) : null}
    </div>
  );
}
