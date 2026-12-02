/**
 * Internationalization (i18n) catalog for English ('en') and Sorani Kurdish ('ckb').
 * Provides RTL layout switching with LTR preservation for waveforms and numeric displays (D4.4).
 */

import { useSyncExternalStore } from 'react';

export type Locale = 'en' | 'ckb';

export interface TranslationCatalog {
  langToggleLabel: string;
  langToggleAria: string;
  noClip: string;
  uploading: string;
  clip: string;
  sent: string;
  analyzing: string;
  running: string;
  stage: string;
  unit: string;
  units: string;
  done: string;
  failed: string;
  reason: string;
  cancelled: string;
  armed: string;
  length: string;
  format: string;
  mono: string;
  stereo: string;
  channelsSuffix: string;
  noise: string;
  lufs: string;
  engineOffline: string;
  engineConnecting: string;
  engineReady: string;
  engineBusy: string;
  noAnalysis: string;
  profileStudioPro: string;
  profileDereverb: string;
  profileStudio: string;
  profileLowband: string;
  profileProduction: string;
  region: string;
  markStart: string;
  markEnd: string;
  clearRegion: string;

  // Header & shell
  modeSimple: string;
  modePro: string;
  modeSimpleTitle: string;
  modeProTitle: string;
  aiAssistant: string;
  aiAssistantTitle: string;
  modelsLabel: string;
  modelsTitle: string;
  drawerAiTitle: string;
  drawerBatchTitle: string;
  undo: string;
  redo: string;
  batchBtn: string;

  // Simple Studio Workspace
  welcomeTitle: string;
  welcomeSub: string;
  chooseFileBtn: string;
  welcomeFormats: string;
  micTestBtn: string;
  micRecordingPrefix: string;
  micStopEarly: string;
  micUnavailable: string;
  micDenied: string;
  processBtn: string;
  cancelBtn: string;
  play: string;
  pause: string;
  original: string;
  cleaned: string;
  holdForOriginal: string;
  holdOrigShort: string;
  holdForOriginalTitle: string;
  hearRemoved: string;
  hearRemovedTitle: string;
  saveCleanedAudio: string;
  saveCleanedVideo: string;
  saving: string;
  formatWav: string;
  formatAiff: string;
  formatMp3: string;
  formatAac: string;
  formatFlac: string;
  formatOgg: string;
  formatOpus: string;
  formatVideoMux: string;
  trustPrefix: string;
  trustLevelMatchOn: string;
  trustLevelMatchOff: string;
  stagePreflight: string;
  stageDecode: string;
  stageSegment: string;
  stageEnhance: string;
  stageGuard: string;
  stageFinish: string;
  stagePublish: string;
  stageDone: string;
  stageDefault: string;

  // Goal Presets
  goalsAriaLabel: string;
  goalAutoSmartTitle: string;
  goalAutoSmartDesc: string;
  goalVoiceMemoTitle: string;
  goalVoiceMemoDesc: string;
  goalPodcastTitle: string;
  goalPodcastDesc: string;
  goalRemoveEchoTitle: string;
  goalRemoveEchoDesc: string;
  goalFilmTitle: string;
  goalFilmDesc: string;
  presetAppliedPrefix: string;

  // Hero Macro Console
  quickControlsAria: string;
  naturalRoom: string;
  roomDry: string;
  roomSubtle: string;
  roomNatural: string;
  roomWarm: string;
  roomFull: string;
  roomHint: string;
  voicePolish: string;
  polishOff: string;
  polishHint: string;
  cleanAmount: string;
  cleanSub: string;
  autoPreviewOn: string;
  autoPreviewOff: string;
  autoPreviewTitle: string;
  livePreviewActive: string;
  audition8s: string;
  audition8sTitle: string;
  wetDryMix: string;
  realTimeBlend: string;
  activeAfterClean: string;
  deClick: string;
  deClip: string;

  // Audio Health Card
  healthListeningPrefix: string;
  healthListeningSuffix: string;
  healthNoiseReducedPrefix: string;
  healthNoiseReducedSuffix: string;
  healthVoiceCleaned: string;
  healthVoicePreserved: string;
  healthSafetyVerified: string;
  healthHeavyNoise: string;
  healthNoticeableNoise: string;
  healthLowNoise: string;
  healthVoiceQuiet: string;
  healthLoudRecording: string;
  healthDistortionPeaks: string;
  healthVideoWithAudio: string;
  healthAudioRecording: string;
  healthHeadlineDone: string;
  healthHeadlinePreview: string;
  healthHeadlineReady: string;

  // Pro Workspace & AudioStage
  proClean: string;
  proHpf: string;
  proDePlosive: string;
  proDeEss: string;
  proTonal: string;
  proLeveler: string;
  proUnits: string;
  proRuns: string;
  proBatch: string;
  proEnginePresets: string;
  proDeliveryMatch: string;
  proDeliveryPodcast: string;
  proDeliveryEbu: string;
  proDeliveryStream: string;
  proStereoAuto: string;
  proStereoMs: string;
  proStereoMono: string;
  proStereoSplit: string;
  drawerUnitsTitle: string;
  drawerRunsTitle: string;
  drawerEngineTitle: string;
  waveformLabel: string;
  spectrogramLabel: string;
  attenuate24: string;
  attenuate12: string;
  attenuating: string;
  askAi: string;
  clear: string;

  // AudioAssistant
  aaTitle: string;
  aaIntro: string;
  aaAutoRunOn: string;
  aaAutoRunOff: string;
  aaAutoRunTitle: string;
  aaProviderSetupNeeded: string;
  aaProviderLocalAi: string;
  aaProviderStudioCommands: string;
  aaProviderLocalFirst: string;
  aaProviderAssistant: string;
  aaConversationAria: string;
  aaSpeakerYou: string;
  aaSpeakerAssistant: string;
  aaFollowupsAria: string;
  aaExamplesAria: string;
  aaExampleClean: string;
  aaExampleKeepSpeech: string;
  aaExampleRemoveBark: string;
  aaExamplePodcast: string;
  aaExampleHearRemoved: string;
  aaFollowupHearRemoved: string;
  aaFollowupDialBack: string;
  aaFollowupExportWav: string;
  aaFollowupSwitchPro: string;
  aaFollowupDiagnose: string;
  aaFollowupSmartSafe: string;
  aaFollowupDereverbPodcast: string;
  aaRegionPillAria: string;
  aaClearRegionPrefix: string;
  aaRangeTo: string;
  aaClearRegionTitle: string;
  aaBandLabel: string;
  aaBandPillAria: string;
  aaClearBandPrefix: string;
  aaClearBandTitle: string;
  aaInputLabel: string;
  aaInputPlaceholder: string;
  aaPrivacyNote: string;
  aaStopBtn: string;
  aaRunBtn: string;
  aaMakePlanBtn: string;
  aaWorkingHint: string;
  aaSetupRequiredHint: string;
  aaOllamaHintPrefix: string;
  aaRulesOnlyHint: string;
  aaProposedEditAria: string;
  aaYourEdit: string;
  aaPlannedParamsAria: string;
  aaStrengthLabel: string;
  aaRangeLabel: string;
  aaQualityLabel: string;
  aaQualityAria: string;
  aaQualityLarge: string;
  aaQualityBase: string;
  aaQualitySmall: string;
  aaSepDisclosure: string;
  aaRestoreDisclosure: string;
  aaStartingBtn: string;
  aaApplyBtn: string;
  aaListenHint: string;
  aaChipHpfOff: string;
  aaChipRoom: string;
  aaDeliveryMatchInput: string;
  aaDeliveryPodcast: string;
  aaDeliveryBroadcast: string;
  aaDeliveryTv: string;
  aaDeliveryDialogue: string;
  aaDeliveryStreaming: string;
  aaBlockLoadFirst: string;
  aaBlockEngineOffline: string;
  aaBlockAnalyzing: string;
  aaBlockBusy: string;
  aaBlockSepNotInstalled: string;
  aaBlockSepLimit: string;
  aaBlockStudioProUnavail: string;
  aaBlockDereverbUnavail: string;
  aaBlockCleanupUnavail: string;
  aaBlockRestoreUnavail: string;
  aaBlockNoVideoMux: string;
  aaErrSpectralRepair: string;
  aaErrEditNotStarted: string;
  aaErrTimeout: string;
  aaErrNoAnswer: string;
  aaDonePrefix: string;
  aaDoneOutput: string;
  aaDonePeak: string;
  aaDoneUnitsEnhanced: string;
  aaDoneProcessingComplete: string;
  aaDoneNextHint: string;
  aaPlanSmartSafe: string;
  aaPlanCleanPrefix: string;
  aaPlanRestore: string;
  aaPlanSpectralRepair: string;
  aaPlanPreview: string;
  aaPlanExport: string;
  aaPlanOverrideUnit: string;
  aaPlanKeep: string;
  aaPlanRemove: string;
  aaPlanThenClean: string;

  // UnitInspector
  uiTitle: string;
  uiUnitOfPrefix: string;
  uiOf: string;
  uiPrevUnitTitle: string;
  uiPrevUnitAria: string;
  uiNextUnitTitle: string;
  uiNextUnitAria: string;
  uiClearSelectionTitle: string;
  uiClearSelectionAria: string;
  uiShortcutsTitle: string;
  uiKeysBtn: string;
  uiDetailAria: string;
  uiRunSummary: string;
  uiHintSelectUnit: string;
  uiHintAnalyzing: string;
  uiHintProcess: string;
  uiHintLoad: string;
  uiStepUnits: string;
  uiAllShortcuts: string;
  uiStatEnhanced: string;
  uiStatReverted: string;
  uiStatBypassed: string;
  uiStatErrored: string;
  uiStatLufsDelta: string;
  uiUnitActionsAria: string;
  uiLoopUnit: string;
  uiLoopUnitTitle: string;
  uiKeepOriginal: string;
  uiKeepOriginalAriaPrefix: string;
  uiKeepOriginalTitle: string;
  uiForceCleaned: string;
  uiForceCleanedAriaPrefix: string;
  uiForceCleanedTitle: string;
  uiResetAuto: string;
  uiResetAutoAriaPrefix: string;
  uiResetAutoAriaSuffix: string;
  uiResetAutoTitle: string;
  uiHistoryAria: string;
  uiUndoAria: string;
  uiUndoTitle: string;
  uiRedoAria: string;
  uiRedoTitle: string;
  uiUnitPrefix: string;
  uiRowChannel: string;
  uiChannelIndexPrefix: string;
  uiRowRange: string;
  uiRowDuration: string;
  uiSamplesSuffix: string;
  uiRowSpeech: string;
  uiRowRuntime: string;
  uiRowStrength: string;
  uiRowFinishing: string;
  uiNone: string;
  uiNoActions: string;
  uiGuardA: string;
  uiGuardB: string;
  uiNotRun: string;
  uiScoresSuffix: string;
  uiNoScores: string;
  uiGuardBNotRunDesc: string;
  uiYes: string;
  uiNo: string;
  uiScoreEnvelopeCorr: string;
  uiScoreConsonantKeep: string;
  uiScoreHfPreserved: string;
  uiScoreSpectralHoles: string;
  uiScoreMusicalNoise: string;
  uiScoreJsDivMean: string;
  uiScoreJsDivPeak: string;
  uiScoreTimingDrift: string;
  uiScoreAnchorDrift: string;
  uiScoreAnchorsHighConf: string;
  uiScoreAnchorsDeleted: string;
  uiScoreAnchorsSwapped: string;
  uiScoreClippedSamples: string;
  uiVerdictPass: string;
  uiVerdictFail: string;
  uiVerdictWarn: string;
  uiVerdictInconclusive: string;
  uiVerdictError: string;
  uiDecisionEnhanced: string;
  uiDecisionReverted: string;
  uiDecisionContinuity: string;
  uiDecisionUnverified: string;
  uiDecisionError: string;
  uiDecisionNoSpeech: string;

  // StudioRack
  srAriaLabel: string;
  srTitle: string;
  srCustomParams: string;
  srPresetLabel: string;
  srCustomSettings: string;
  srBuiltinPresets: string;
  srUserPresets: string;
  srPreviewBtn: string;
  srPreviewing: string;
  srPreviewAria: string;
  srPreviewTitleReady: string;
  srPreviewTitleDisabled: string;
  srSaveBtn: string;
  srImportBtn: string;
  srExportBtn: string;
  srDeleteBtn: string;
  srDeletePresetAriaPrefix: string;
  srSaveFormAria: string;
  srPresetNameLabel: string;
  srPresetNamePlaceholder: string;
  srSavePresetSubmit: string;
  srImportFormAria: string;
  srPasteJsonLabel: string;
  srImportPresetSubmit: string;
  srExportRegionAria: string;
  srPortableJsonLabel: string;
  srCloseBtn: string;
  srFeedbackLoadedPrefix: string;
  srFeedbackEnterName: string;
  srFeedbackSavedPrefix: string;
  srFeedbackSessionSuffix: string;
  srFeedbackSaveErr: string;
  srFeedbackDeletedPrefix: string;
  srFeedbackDeleteErr: string;
  srFeedbackExportedPrefix: string;
  srFeedbackExportedSuffix: string;
  srFeedbackExportErr: string;
  srFeedbackImportedPrefix: string;
  srFeedbackImportErr: string;
  srAmountStrength: string;
  srAmbienceFloor: string;
  srFinishingChain: string;
  srHpfBypass: string;
  srHpfTitle: string;
  srHpfCutoff: string;
  srTitleDePlosive: string;
  srTitleDeClick: string;
  srTitleDeClip: string;
  srTitleDeEss: string;
  srTitleTonal: string;
  srTitleLeveler: string;
  srDeliveryTarget: string;
  srDeliveryMatchLabel: string;
  srDeliveryMatchDesc: string;
  srDeliveryEbuDesc: string;
  srDeliveryAtscLabel: string;
  srDeliveryAtscDesc: string;
  srDeliveryPodcastDesc: string;
  srDeliveryStreamDesc: string;
  srExportFormat: string;
  srFormatWav24: string;
  srFormatWav32f: string;
  srFormatAiff: string;
  srFormatFlac: string;
  srFormatMp3: string;
  srFormatAac: string;
  srFormatOgg: string;
  srFormatOpus: string;
  srFormatMuxVideo: string;
  srFormatMuxVideoOnlyTitle: string;
  srStereoRouting: string;
  srStereoDualMono: string;
  srStereoSplitSpeakers: string;
  srStereoTrueMs: string;
  srNamingTemplate: string;
  srPreviewPrefix: string;

  // BatchQueue
  bqTitle: string;
  bqOnDeck: string;
  bqProcessing: string;
  bqProgressWord: string;
  bqInspectBtn: string;
  bqInspectTitlePrefix: string;
  bqInspectTitleSuffix: string;
  bqInspectOnDeckSuffix: string;
  bqRetryBtn: string;
  bqBackToQueueAria: string;
  bqBackToQueue: string;
  bqItemsWord: string;
  bqFailedLower: string;
  bqCancelledLower: string;
  bqActiveDeliveryTitle: string;
  bqNamingTemplateTitle: string;
  bqFlaggedOnly: string;
  bqFlaggedOnlyAria: string;
  bqFlaggedOnlyTitle: string;
  bqHistoryBtn: string;
  bqHistoryAria: string;
  bqHistoryTitle: string;
  bqPauseAria: string;
  bqPauseTitle: string;
  bqResumeBtn: string;
  bqResumeAria: string;
  bqResumeTitle: string;
  bqCancelAria: string;
  bqCancelTitle: string;
  bqDismissBtn: string;
  bqDismissAria: string;
  bqDismissTitle: string;
  bqBatchProgressAria: string;
  bqNoFlagged: string;
  bqItemsListAria: string;
  bqDeliveryEbu: string;
  bqDeliveryAtsc: string;
  bqDeliveryDialogue: string;
  bqDeliveryPodcast: string;
  bqDeliveryStreaming: string;
  bqStateQueued: string;
  bqStateRunning: string;
  bqStateDone: string;
  bqStateFailed: string;
  bqStateCancelled: string;
  bqStatePaused: string;
  bqStateInterrupted: string;

  // JobHistory
  jhTitle: string;
  jhKeptSuffix: string;
  jhEmptyMsg: string;
  jhEmptySub: string;
  jhEngineOffline: string;
  jhOnScreen: string;
  jhSuperseded: string;
  jhFileGone: string;
  jhSupersededWhy: string;
  jhArtifactRetrySuffix: string;
  jhExtract: string;
  jhRemove: string;
  jhSeparation: string;
  jhStem: string;
  jhSelected: string;
  jhTook: string;
  jhClipFallback: string;
  jhNoOutput: string;
  jhCurrentlyOnScreen: string;
  jhSeparatedListen: string;
  jhUnitsNotCounted: string;
  jhLufsChange: string;
  jhUnknownError: string;
  jhAtTime: string;
  jhUnavailableOffline: string;
  jhRunSingular: string;
  jhRunPlural: string;
  jhNewestFirst: string;

  // TakeSwitcher
  tsGroupAria: string;
  tsOrigTag: string;
  tsTakeWord: string;
  tsPinPrefix: string;
  tsUnpinPrefix: string;
  tsPinTitle: string;
  tsUnpinTitle: string;
  tsRemovePrefix: string;
  tsUnpinBeforeRemoving: string;
  tsEmptyHint: string;

  // Footer
  footerIdle: string;
  footerJobPrefix: string;
  footerLive: string;
  footerErrorFallback: string;
  footerDismissError: string;

  // EngineBanner
  ebMoment: string;
  ebItsReport: string;
  ebRegionAria: string;
  ebAlertInflight: string;
  ebAlertIdle: string;
  ebTitle: string;
  ebLongInflight: string;
  ebLongKeptPrefix: string;
  ebLongKeptSingular: string;
  ebLongKeptPlural: string;
  ebLongEmpty: string;
  ebShortInflight: string;
  ebShortIdle: string;
  ebReconnecting: string;
  ebRetryIn: string;
  ebSecondsShort: string;
  ebRetryNow: string;

  // SmartExplanation
  seEmptyAria: string;
  seStep1Title: string;
  seStep1Body: string;
  seAnalyzingAria: string;
  seAnalyzingTitle: string;
  seAnalyzingBody: string;
  seSepAria: string;
  seSepTitle: string;
  seExperimental: string;
  seKept: string;
  seRemoved: string;
  seSepBody: string;
  seDoneAria: string;
  seDoneTitle: string;
  seGuardsRecorded: string;
  seMetricEnhancedSpeech: string;
  seMetricPreservedOrig: string;
  seMetricContinuity: string;
  seUnitsLower: string;
  seDoneBodyPrefix: string;
  seLevelMatchPrefix: string;
  seLevelMatchMid: string;
  seLevelMatchSuffix: string;
  seCompareExportHint: string;
  seMp4NoteAria: string;
  seMp4MasterTag: string;
  seMp4MasterDetail: string;
  seArmedAria: string;
  seArmedTitle: string;
  seNoiseClean: string;
  seNoiseHigh: string;
  seNoiseModerate: string;
  seNoiseLow: string;
  seMetricLoudness: string;
  seMetricStrategy: string;
  seArmedRestoreBody: string;
  seArmedNaturalBody: string;
  seMp4IsolatedTag: string;
  seMp4IsolatedDetail: string;

  // AdvancedControls
  advTitle: string;

  // RestorationCard
  restSmartSafeTitle: string;
  restVerdictFallback: string;
  restVerdictQualified: string;
  restAbstainedWithFallbackPrefix: string;
  restAbstainedWithFallbackSuffix: string;
  restAbstainedNoFallback: string;
  restSelectedRoute: string;
  restConfidence: string;
  restFallbackRoute: string;
  restCandidateEval: string;
  restStatusAccepted: string;
  restStatusRejected: string;
  restRationale: string;
  restSpectralTitle: string;
  restGuardRRejected: string;
  restConfShort: string;
  restSnrAbove: string;
  restManual: string;
  restSegRestored: string;
  restSegReduced: string;
  restSegReverted: string;
  restSegBypassed: string;
  restSegErrors: string;
  restRowCutoff: string;
  restCutoffManualTitle: string;
  restCutoffAutoTitle: string;
  restRowSegments: string;
  restStrengthTitle: string;
  restRowModel: string;
  restModelUnknown: string;
  restWeightsPrefix: string;
  restGuardR: string;
  restVerdictNoRestore: string;
  restVerdictNa: string;

  // RestoreControl
  rcModeLabel: string;
  rcModeDisabledReason: string;
  rcModeNatural: string;
  rcModeRestore: string;
  rcNaturalDesc: string;
  rcRestoreDesc: string;
  rcBlockedBadge: string;
  rcBlockedFallback: string;
  rcBlockedSub: string;
  rcOutOfRangeMid: string;
  rcOutOfRangeSuffix: string;
  rcManualCutoffPrefix: string;
  rcManualCutoffSuffix: string;
  rcAutoCutoffSub: string;
  rcSpeakerLabel: string;
  rcCutoffAutoPlaceholder: string;
  rcCutoffTitle: string;
  rcConsentText: string;

  // VideoPreview
  vpDefaultTitle: string;
  vpExpandPrefix: string;
  vpCollapsePrefix: string;
  vpCollapseTitle: string;
  vpErrorText: string;
  vpVideoFrameSuffix: string;
  vpSeekLabel: string;
  vpSyncBadge: string;

  // MetricsTiles
  mtGroupAria: string;
  mtIntegrated: string;
  mtTruePeak: string;
  mtNoiseFloor: string;
  mtChangeTitle: string;
  mtOriginalTag: string;
  mtSayFrom: string;
  mtSayChange: string;
  mtSayOriginalOnly: string;
  mtSayNotMeasured: string;

  // SourceStrip
  ssSectionAria: string;
  ssUploadingPrefix: string;
  ssCancelUploadTitle: string;
  ssCancelUploadAria: string;
  ssUploadFinishing: string;
  ssUploadRunning: string;
  ssAnalyzingPrefix: string;
  ssAnalyzeDetail: string;
  ssCancelAnalyzeTitle: string;
  ssCancelAnalyzeAria: string;
  ssLoadedWord: string;
  ssCannotOpenWord: string;
  ssAcceptedLabel: string;
  ssTrackOfflineErr: string;
  ssTrackInspectErr: string;
  ssWhyOffline: string;
  ssWhyConnecting: string;
  ssWhyRunning: string;
  ssWhyUploading: string;
  ssResolveBtn: string;
  ssResolveTitle: string;
  ssOpenFileBtn: string;
  ssOpenFileTitle: string;
  ssBatchPickTitle: string;
  ssDropRelease: string;
  ssDropBusy: string;
  ssDropUploading: string;
  ssDropOffline: string;
  ssDropWaiting: string;
  ssDropPrompt: string;
  ssDropStartsNow: string;
  ssDropOfflineSub: string;
  ssDropBrowse: string;
  ssFileInputAria: string;
  ssFileInputTitle: string;
  ssOriginFile: string;
  ssOriginUpload: string;
  ssOriginResolve: string;
  ssRateLabel: string;
  ssChannelsLabel: string;
  ssMonoCap: string;
  ssStereoCap: string;
  ssPolyTracksBtnTitle: string;
  ssInspecting: string;
  ssTracksLabel: string;
  ssContainerLabel: string;
  ssMp4AudioOnlyTitle: string;
  ssMp4IsolatedTitle: string;
  ssMp4AudioOnlyVal: string;
  ssMp4IsolatedVal: string;
  ssStatusLabel: string;
  ssAnalyzingLower: string;
  ssNotAnalyzedTitle: string;
  ssNoClipLoaded: string;
  ssPolyPickerAria: string;
  ssPolyPickerTitle: string;
  ssCloseTrackSelector: string;
  ssInspectingTracks: string;
  ssTrackDialogue: string;
  ssTrackSpeechWord: string;
  ssExtractTrackAriaPrefix: string;
  ssLoading: string;
  ssLoadTrack: string;
  ssNoTracksReported: string;

  // WaveformDisplay
  wfShowing: string;
  wfSecondsWord: string;
  wfNoClipAria: string;
  wfZoomDetailUnavail: string;
  wfRendererLabel: string;
  wfViewHelp: string;
  wfRegionPickerAria: string;
  wfMarkStartAriaSuffix: string;
  wfMarkStartTitle: string;
  wfMarkEndAriaSuffix: string;
  wfMarkEndTitle: string;
  wfSelectedRegionSuffix: string;
  wfClearRegionTitle: string;
  wfZoomOutAria: string;
  wfZoomOutTitle: string;
  wfZoomInAria: string;
  wfZoomInTitle: string;
  wfFitBtn: string;
  wfFitTitle: string;
  wfRendererUnavail: string;
  wfRulerTitle: string;
  wfDisplayAria: string;
  wfAnalyzingClip: string;
  wfAnalyzingSub: string;
  wfEmptySub: string;
  wfOverviewAria: string;
  wfOverviewTitle: string;
  wfOverviewHint: string;
}

export const CATALOGS: Record<Locale, TranslationCatalog> = {
  en: {
    langToggleLabel: 'کوردی',
    langToggleAria: 'کوردی — Switch to Sorani Kurdish',
    noClip: 'No clip',
    uploading: 'Uploading',
    clip: 'Clip',
    sent: 'Sent',
    analyzing: 'Analyzing',
    running: 'Running',
    stage: 'Stage',
    unit: 'Unit',
    units: 'Units',
    done: 'Done',
    failed: 'Failed',
    reason: 'Reason',
    cancelled: 'Cancelled',
    armed: 'Armed',
    length: 'Length',
    format: 'Format',
    mono: 'mono',
    stereo: 'stereo',
    channelsSuffix: 'ch',
    noise: 'Noise',
    lufs: 'LUFS',
    engineOffline: 'ENGINE OFFLINE',
    engineConnecting: 'ENGINE CONNECTING',
    engineReady: 'ENGINE READY',
    engineBusy: 'ENGINE BUSY',
    noAnalysis: 'No analysis',
    profileStudioPro: 'Studio Pro',
    profileDereverb: 'Dereverb',
    profileStudio: 'Studio',
    profileLowband: 'Low-band',
    profileProduction: 'Production',
    region: 'Region',
    markStart: 'In',
    markEnd: 'Out',
    clearRegion: 'Clear',

    modeSimple: 'Simple',
    modePro: 'Pro Studio',
    modeSimpleTitle: 'Simple Studio — effortless 3-step voice cleanup',
    modeProTitle: 'Pro Studio — spectrogram, spectrum HPF, surgical repair, and broadcast delivery',
    aiAssistant: 'AI Assistant',
    aiAssistantTitle: 'AI Audio Assistant (Cmd+K)',
    modelsLabel: 'Models',
    modelsTitle: 'Manage local neural models',
    drawerAiTitle: 'AI Audio Assistant',
    drawerBatchTitle: 'Batch Queue',
    undo: 'Undo',
    redo: 'Redo',
    batchBtn: 'Batch…',

    welcomeTitle: 'Make any voice sound studio-recorded',
    welcomeSub:
      'Drop a phone voice memo, podcast, interview, or video here. HawaVoClean removes noise and room echo offline while protecting your natural voice.',
    chooseFileBtn: 'Choose Audio or Video',
    welcomeFormats:
      'Supports WAV, AIFF, FLAC, MP3, M4A, AAC, OGG, Opus, WMA, MP4, MOV, MKV, WebM, MXF · 100% private & offline',
    micTestBtn: 'Test with Mic (5s)',
    micRecordingPrefix: 'Recording…',
    micStopEarly: 'Click to stop early',
    micUnavailable: 'Microphone recording is not available in this browser.',
    micDenied: 'Microphone permission was denied — allow mic access to record a 5s test.',
    processBtn: 'Process',
    cancelBtn: 'Cancel',
    play: 'Play',
    pause: 'Pause',
    original: 'Original',
    cleaned: 'Cleaned',
    holdForOriginal: 'Hold for Original',
    holdOrigShort: 'Hold Orig',
    holdForOriginalTitle: 'Press and hold to briefly hear the raw original recording',
    hearRemoved: 'Hear Removed',
    hearRemovedTitle: 'Hear only the background noise & echo that was removed (D)',
    saveCleanedAudio: 'Save Cleaned Audio',
    saveCleanedVideo: 'Save Cleaned Video',
    saving: 'Saving…',
    formatWav: 'Best Quality (WAV)',
    formatAiff: 'Broadcast Lossless (AIFF)',
    formatMp3: 'Universal Audio (MP3)',
    formatAac: 'Small File (AAC / M4A)',
    formatFlac: 'Lossless (FLAC)',
    formatOgg: 'Web Audio (OGG Vorbis)',
    formatOpus: 'Compact Speech (Opus)',
    formatVideoMux: 'Cleaned Video (MP4)',
    trustPrefix: '100% Private & Offline · Your original file is never modified',
    trustLevelMatchOn: 'Level-matched comparison active',
    trustLevelMatchOff: 'Raw loudness comparison (level match off)',
    stagePreflight: 'Checking your recording…',
    stageDecode: 'Reading audio…',
    stageSegment: 'Finding speech sections…',
    stageEnhance: 'Removing background noise…',
    stageGuard: 'Verifying natural voice clarity…',
    stageFinish: 'Balancing loudness & polish…',
    stagePublish: 'Finalizing cleaned audio…',
    stageDone: 'Cleaning complete!',
    stageDefault: 'Cleaning your audio…',

    goalsAriaLabel: 'Cleaning goals',
    goalAutoSmartTitle: 'Auto Smart Clean',
    goalAutoSmartDesc: 'Picks the safest engine automatically',
    goalVoiceMemoTitle: 'Voice Memo Rescue',
    goalVoiceMemoDesc: 'Phone recordings & noisy rooms',
    goalPodcastTitle: 'Podcast & YouTube',
    goalPodcastDesc: 'Rich, consistent loudness (-16 LUFS)',
    goalRemoveEchoTitle: 'Remove Room Echo',
    goalRemoveEchoDesc: 'Tightens hollow rooms & reverb',
    goalFilmTitle: 'Film & Interview',
    goalFilmDesc: 'Natural ambience + broadcast target',
    presetAppliedPrefix: 'Preset applied:',

    quickControlsAria: 'Quick voice controls',
    naturalRoom: 'Natural Room',
    roomDry: 'Dry',
    roomSubtle: 'Subtle',
    roomNatural: 'Natural',
    roomWarm: 'Warm',
    roomFull: 'Full',
    roomHint: 'Keeps pauses natural',
    voicePolish: 'Voice Polish',
    polishOff: 'Off',
    polishHint: 'Smoothness & clarity',
    cleanAmount: 'Clean Amount',
    cleanSub: 'CLEAN',
    autoPreviewOn: 'Auto-Preview On',
    autoPreviewOff: 'Auto-Preview Off',
    autoPreviewTitle: 'Automatically audition an 8-second loop when you turn a dial',
    livePreviewActive: '● Live Preview Active',
    audition8s: 'Audition 8s (P)',
    audition8sTitle: 'Audition an 8-second preview right now (P)',
    wetDryMix: 'Wet / Dry Mix',
    realTimeBlend: 'Real-time blend',
    activeAfterClean: 'Active after clean',
    deClick: 'De-Click',
    deClip: 'De-Clip',

    healthListeningPrefix: 'Listening to “',
    healthListeningSuffix: '” to check background noise and clarity…',
    healthNoiseReducedPrefix: 'Background noise reduced (',
    healthNoiseReducedSuffix: ' dB quieter)',
    healthVoiceCleaned: 'Voice cleaned & balanced',
    healthVoicePreserved: 'Original voice preserved cleanly',
    healthSafetyVerified: 'Voice safety verified',
    healthHeavyNoise: 'Heavy background noise detected',
    healthNoticeableNoise: 'Noticeable background noise',
    healthLowNoise: 'Low background noise',
    healthVoiceQuiet: 'Voice is quiet — will gently boost',
    healthLoudRecording: 'Loud recording — headroom protected',
    healthDistortionPeaks: 'Some distortion peaks detected',
    healthVideoWithAudio: 'Video with audio',
    healthAudioRecording: 'Audio recording',
    healthHeadlineDone: 'Ready to compare — toggle Original / Cleaned below',
    healthHeadlinePreview: 'Auditioning live preview — click Process to apply to the full recording',
    healthHeadlineReady: 'Ready to clean — pick a goal or turn the Clean dial',

    proClean: 'Clean',
    proHpf: 'HPF',
    proDePlosive: 'De-Plosive',
    proDeEss: 'De-Ess',
    proTonal: 'Tonal',
    proLeveler: 'Leveler',
    proUnits: 'Units',
    proRuns: 'Runs',
    proBatch: 'Batch',
    proEnginePresets: 'Engine & Presets',
    proDeliveryMatch: 'Match',
    proDeliveryPodcast: 'Podcast -16',
    proDeliveryEbu: 'EBU -23',
    proDeliveryStream: 'Stream -14',
    proStereoAuto: 'Auto',
    proStereoMs: 'M/S',
    proStereoMono: 'Mono',
    proStereoSplit: 'Split',
    drawerUnitsTitle: 'Unit Guard Inspector',
    drawerRunsTitle: 'Session Runs',
    drawerEngineTitle: 'Engine, Restore & Presets',
    waveformLabel: 'Waveform',
    spectrogramLabel: 'Spectrogram',
    attenuate24: 'Attenuate −24 dB',
    attenuate12: '−12 dB',
    attenuating: 'Attenuating…',
    askAi: 'Ask AI',
    clear: 'Clear',

    // AudioAssistant
    aaTitle: 'What would you like to hear?',
    aaIntro:
      'Control everything by chat — clean, dereverb, de-ess, HPF, loudness, spectral repair, preview, playback, undo, or export.',
    aaAutoRunOn: 'Auto-Run: On',
    aaAutoRunOff: 'Auto-Run: Off',
    aaAutoRunTitle: 'When enabled, chat commands run immediately without clicking Apply',
    aaProviderSetupNeeded: 'Setup needed',
    aaProviderLocalAi: 'Local AI',
    aaProviderStudioCommands: 'Studio Commands',
    aaProviderLocalFirst: 'Local first',
    aaProviderAssistant: 'Audio assistant',
    aaConversationAria: 'Audio edit conversation',
    aaSpeakerYou: 'You',
    aaSpeakerAssistant: 'Hawa',
    aaFollowupsAria: 'Suggested next chat actions',
    aaExamplesAria: 'Example audio requests',
    aaExampleClean: 'Clean the voice and reduce room noise',
    aaExampleKeepSpeech: 'Keep the speech, remove the music',
    aaExampleRemoveBark: 'Remove the dog barking',
    aaExamplePodcast:
      'Remove room echo, fix harsh S sounds, cut rumble below 90 Hz, master for Podcast',
    aaExampleHearRemoved: 'Hear what was removed',
    aaFollowupHearRemoved: 'Hear what was removed',
    aaFollowupDialBack: 'Dial it back',
    aaFollowupExportWav: 'Export WAV 24-bit',
    aaFollowupSwitchPro: 'Switch to Pro Studio',
    aaFollowupDiagnose: "What's wrong with this audio?",
    aaFollowupSmartSafe: 'Auto Smart Safe',
    aaFollowupDereverbPodcast: 'Remove room echo, master for Podcast',
    aaRegionPillAria: 'Selected waveform region',
    aaClearRegionPrefix: 'Clear region',
    aaRangeTo: 'to',
    aaClearRegionTitle: 'Clear selected region',
    aaBandLabel: 'Band',
    aaBandPillAria: 'Selected spectrogram frequency band',
    aaClearBandPrefix: 'Clear spectral band',
    aaClearBandTitle: 'Clear selected frequency band',
    aaInputLabel: 'Describe your audio edit',
    aaInputPlaceholder:
      'Ask anything: e.g. Remove echo, fix harsh S, HPF 90 Hz, master for Podcast…',
    aaPrivacyNote: 'Your audio stays on this device · Enter to send',
    aaStopBtn: 'Stop',
    aaRunBtn: 'Run',
    aaMakePlanBtn: 'Make a plan',
    aaWorkingHint: 'Working out your edit…',
    aaSetupRequiredHint: 'The local chat service needs to be set up.',
    aaOllamaHintPrefix:
      'All studio commands work offline now. For open-ended free-form chat, pull a local Ollama model (e.g. ',
    aaRulesOnlyHint:
      'Full studio commands are active offline. Add a local Ollama model for open-ended conversation.',
    aaProposedEditAria: 'Proposed audio edit',
    aaYourEdit: 'Your edit',
    aaPlannedParamsAria: 'Planned studio parameters',
    aaStrengthLabel: 'Strength',
    aaRangeLabel: 'Range',
    aaQualityLabel: 'Quality',
    aaQualityAria: 'Separation quality',
    aaQualityLarge: 'Best detail · larger model',
    aaQualityBase: 'Balanced · medium model',
    aaQualitySmall: 'Faster · smaller model',
    aaSepDisclosure: 'Separation is experimental. Listen to the result before exporting.',
    aaRestoreDisclosure:
      'Guarded bandwidth restoration (experimental) — observed speech band stays locked; listen before exporting.',
    aaStartingBtn: 'Starting…',
    aaApplyBtn: 'Apply to recording',
    aaListenHint: 'Listen with Original / Cleaned below, then save the result.',
    aaChipHpfOff: 'HPF Off',
    aaChipRoom: 'Room',
    aaDeliveryMatchInput: 'Match Input',
    aaDeliveryPodcast: 'Podcast -16 LUFS',
    aaDeliveryBroadcast: 'Broadcast -23 LUFS',
    aaDeliveryTv: 'TV -24 LKFS',
    aaDeliveryDialogue: 'Dialogue -27 LKFS',
    aaDeliveryStreaming: 'Streaming -14 LUFS',
    aaBlockLoadFirst: 'Load a recording before applying an edit.',
    aaBlockEngineOffline: 'The audio engine is offline.',
    aaBlockAnalyzing: 'Wait for the recording to finish loading.',
    aaBlockBusy: 'An audio edit is already in progress.',
    aaBlockSepNotInstalled:
      'Sound separation is not installed yet. Voice cleanup is still available.',
    aaBlockSepLimit:
      'Sound separation currently supports recordings up to 60 minutes in mono or stereo. Open a shorter clip to try it.',
    aaBlockStudioProUnavail: 'Studio Pro is unavailable on this machine.',
    aaBlockDereverbUnavail: 'Dereverb is unavailable on this machine.',
    aaBlockCleanupUnavail: 'This cleanup option is unavailable.',
    aaBlockRestoreUnavail: 'Bandwidth restoration is currently unavailable.',
    aaBlockNoVideoMux:
      'This recording has no video track to mux. Ask to export WAV, FLAC, or AAC instead.',
    aaErrSpectralRepair: 'Spectral box repair could not run.',
    aaErrEditNotStarted: 'The edit did not start. Check the processing message below.',
    aaErrTimeout: 'The assistant took too long to answer.',
    aaErrNoAnswer: 'The assistant could not answer. Please try again.',
    aaDonePrefix: 'Done!',
    aaDoneOutput: 'Output',
    aaDonePeak: 'Peak',
    aaDoneUnitsEnhanced: 'units enhanced',
    aaDoneProcessingComplete: 'Processing complete.',
    aaDoneNextHint: 'Say "Hear what was removed", "Dial it back", or "Export WAV".',
    aaPlanSmartSafe: 'Auto Smart Safe (benchmark & pick safest route)',
    aaPlanCleanPrefix: 'Clean the recording',
    aaPlanRestore: 'Restore missing high frequencies',
    aaPlanSpectralRepair: 'Spectral box repair',
    aaPlanPreview: 'Audition fast warm preview',
    aaPlanExport: 'Export cleaned master',
    aaPlanOverrideUnit: 'Override unit',
    aaPlanKeep: 'Keep',
    aaPlanRemove: 'Remove',
    aaPlanThenClean: ', then clean the dialogue',

    // UnitInspector
    uiTitle: 'Unit inspector',
    uiUnitOfPrefix: 'unit',
    uiOf: 'of',
    uiPrevUnitTitle: 'Previous unit ( [ )',
    uiPrevUnitAria: 'Previous unit',
    uiNextUnitTitle: 'Next unit ( ] )',
    uiNextUnitAria: 'Next unit',
    uiClearSelectionTitle: 'Clear selection (Esc)',
    uiClearSelectionAria: 'Clear selection',
    uiShortcutsTitle: 'Keyboard shortcuts (?)',
    uiKeysBtn: 'KEYS',
    uiDetailAria: 'Unit detail',
    uiRunSummary: 'Run summary',
    uiHintSelectUnit: 'Click a verdict segment to inspect a unit',
    uiHintAnalyzing: 'Analyzing the clip',
    uiHintProcess: 'Process the clip to get per-unit guard decisions',
    uiHintLoad: 'Load a clip to begin',
    uiStepUnits: 'step units',
    uiAllShortcuts: 'all shortcuts',
    uiStatEnhanced: 'Enhanced',
    uiStatReverted: 'Reverted',
    uiStatBypassed: 'Bypassed',
    uiStatErrored: 'Errored',
    uiStatLufsDelta: 'LUFS Δ',
    uiUnitActionsAria: 'Unit actions',
    uiLoopUnit: 'Loop unit',
    uiLoopUnitTitle: "Loop playback over this unit's time range",
    uiKeepOriginal: 'Keep original',
    uiKeepOriginalAriaPrefix: 'Keep original audio for unit',
    uiKeepOriginalTitle: 'Force original audio for this unit',
    uiForceCleaned: 'Force cleaned',
    uiForceCleanedAriaPrefix: 'Force cleaned audio for unit',
    uiForceCleanedTitle: 'Force enhanced audio for this unit',
    uiResetAuto: 'Reset auto',
    uiResetAutoAriaPrefix: 'Reset auto — unit',
    uiResetAutoAriaSuffix: 'automatic guard decision',
    uiResetAutoTitle: 'Restore automatic guard decision for this unit',
    uiHistoryAria: 'Undo and redo history',
    uiUndoAria: 'Undo last override or rack edit',
    uiUndoTitle: 'Undo (⌘Z / Ctrl+Z)',
    uiRedoAria: 'Redo last override or rack edit',
    uiRedoTitle: 'Redo (⌘⇧Z / Ctrl+Shift+Z)',
    uiUnitPrefix: 'UNIT',
    uiRowChannel: 'Channel',
    uiChannelIndexPrefix: 'channel index',
    uiRowRange: 'Range',
    uiRowDuration: 'Duration',
    uiSamplesSuffix: 'samples',
    uiRowSpeech: 'Speech',
    uiRowRuntime: 'Runtime',
    uiRowStrength: 'Strength',
    uiRowFinishing: 'Finishing',
    uiNone: 'none',
    uiNoActions: 'no actions',
    uiGuardA: 'Guard A',
    uiGuardB: 'Guard B',
    uiNotRun: 'NOT RUN',
    uiScoresSuffix: 'scores',
    uiNoScores: 'No scores recorded',
    uiGuardBNotRunDesc: 'The second guard runs only when the first one is inconclusive.',
    uiYes: 'YES',
    uiNo: 'NO',
    uiScoreEnvelopeCorr: 'Envelope corr',
    uiScoreConsonantKeep: 'Consonant keep',
    uiScoreHfPreserved: 'HF preserved',
    uiScoreSpectralHoles: 'Spectral holes',
    uiScoreMusicalNoise: 'Musical noise',
    uiScoreJsDivMean: 'JS div · mean',
    uiScoreJsDivPeak: 'JS div · peak',
    uiScoreTimingDrift: 'Timing drift',
    uiScoreAnchorDrift: 'Anchor drift',
    uiScoreAnchorsHighConf: 'Anchors · high conf',
    uiScoreAnchorsDeleted: 'Anchors · deleted',
    uiScoreAnchorsSwapped: 'Anchors · swapped',
    uiScoreClippedSamples: 'Clipped samples',
    uiVerdictPass: 'PASS',
    uiVerdictFail: 'FAIL',
    uiVerdictWarn: 'WARN',
    uiVerdictInconclusive: 'INCONCLUSIVE',
    uiVerdictError: 'ERROR',
    uiDecisionEnhanced: 'ENHANCED',
    uiDecisionReverted: 'REVERTED',
    uiDecisionContinuity: 'CONTINUITY REVERT',
    uiDecisionUnverified: 'UNVERIFIED',
    uiDecisionError: 'ERROR PASSTHROUGH',
    uiDecisionNoSpeech: 'NO SPEECH',

    // StudioRack
    srAriaLabel: 'Studio parameter rack',
    srTitle: 'Studio Rack',
    srCustomParams: 'Custom parameters',
    srPresetLabel: 'Studio preset',
    srCustomSettings: 'Custom settings…',
    srBuiltinPresets: 'Built-in Studio Presets',
    srUserPresets: 'User Presets',
    srPreviewBtn: 'Preview (P)',
    srPreviewing: 'Previewing…',
    srPreviewAria: 'Preview selected region (hotkey P)',
    srPreviewTitleReady: 'Instant warm region preview on Cleaned deck (P)',
    srPreviewTitleDisabled: 'Load a clip while the engine is ready to preview',
    srSaveBtn: 'Save',
    srImportBtn: 'Import',
    srExportBtn: 'Export',
    srDeleteBtn: 'Delete',
    srDeletePresetAriaPrefix: 'Delete preset',
    srSaveFormAria: 'Save user preset',
    srPresetNameLabel: 'Preset Name',
    srPresetNamePlaceholder: 'e.g. Studio Boom Interview',
    srSavePresetSubmit: 'Save Preset',
    srImportFormAria: 'Import preset JSON',
    srPasteJsonLabel: 'Paste Preset JSON',
    srImportPresetSubmit: 'Import Preset',
    srExportRegionAria: 'Exported preset JSON',
    srPortableJsonLabel: 'Portable Preset JSON',
    srCloseBtn: 'Close',
    srFeedbackLoadedPrefix: 'Loaded preset',
    srFeedbackEnterName: 'Enter a preset name before saving.',
    srFeedbackSavedPrefix: 'Saved preset',
    srFeedbackSessionSuffix: 'for this session (storage full or unavailable).',
    srFeedbackSaveErr: 'Unable to save preset.',
    srFeedbackDeletedPrefix: 'Deleted preset',
    srFeedbackDeleteErr: 'Unable to delete preset.',
    srFeedbackExportedPrefix: 'Exported',
    srFeedbackExportedSuffix: 'as JSON.',
    srFeedbackExportErr: 'Unable to export preset JSON.',
    srFeedbackImportedPrefix: 'Imported preset',
    srFeedbackImportErr: 'Unable to import preset.',
    srAmountStrength: 'Amount / Strength',
    srAmbienceFloor: 'Ambience Floor',
    srFinishingChain: 'Finishing Chain',
    srHpfBypass: 'HPF Bypass',
    srHpfTitle: 'High-pass rumble filter (20–120 Hz)',
    srHpfCutoff: 'HPF Cutoff',
    srTitleDePlosive: 'Attenuate vocal P/B wind bursts',
    srTitleDeClick: 'Remove lip and mouth clicks',
    srTitleDeClip: 'Reconstruct clipped peaks',
    srTitleDeEss: 'Tame harsh sibilance',
    srTitleTonal: 'Restore balanced vocal presence',
    srTitleLeveler: 'Smooth dialogue loudness dynamics',
    srDeliveryTarget: 'Delivery Target',
    srDeliveryMatchLabel: 'Match Input',
    srDeliveryMatchDesc: 'Preserve source loudness',
    srDeliveryEbuDesc: 'EBU R128 broadcast (-23 LUFS)',
    srDeliveryAtscLabel: 'ATSC -24',
    srDeliveryAtscDesc: 'ATSC A/85 broadcast (-24 LUFS)',
    srDeliveryPodcastDesc: 'Podcast dialogue (-16 LUFS)',
    srDeliveryStreamDesc: 'Streaming delivery (-14 LUFS)',
    srExportFormat: 'Export Format',
    srFormatWav24: 'WAV 24-bit',
    srFormatWav32f: 'WAV 32f',
    srFormatAiff: 'AIFF',
    srFormatFlac: 'FLAC',
    srFormatMp3: 'MP3',
    srFormatAac: 'AAC',
    srFormatOgg: 'OGG',
    srFormatOpus: 'Opus',
    srFormatMuxVideo: 'Mux Video',
    srFormatMuxVideoOnlyTitle: 'Mux Video is available only when the source is a video file',
    srStereoRouting: 'Stereo Routing',
    srStereoDualMono: 'Dual Mono',
    srStereoSplitSpeakers: 'Split Speakers',
    srStereoTrueMs: 'True Stereo M/S',
    srNamingTemplate: 'Batch Output Naming Template',
    srPreviewPrefix: 'Preview:',

    // BatchQueue
    bqTitle: 'Batch Queue',
    bqOnDeck: 'ON DECK',
    bqProcessing: 'Processing',
    bqProgressWord: 'progress',
    bqInspectBtn: 'Inspect',
    bqInspectTitlePrefix: 'Inspect',
    bqInspectTitleSuffix: 'in transport decks without stopping queue',
    bqInspectOnDeckSuffix: 'on deck',
    bqRetryBtn: 'Retry',
    bqBackToQueueAria: 'Back to batch queue',
    bqBackToQueue: 'Back to Batch Queue',
    bqItemsWord: 'items',
    bqFailedLower: 'failed',
    bqCancelledLower: 'cancelled',
    bqActiveDeliveryTitle: 'Active delivery target:',
    bqNamingTemplateTitle: 'Batch output naming template:',
    bqFlaggedOnly: 'Flagged only',
    bqFlaggedOnlyAria: 'Flagged only — filter flagged items',
    bqFlaggedOnlyTitle: 'Show only items with errors or reverted speech units',
    bqHistoryBtn: 'History',
    bqHistoryAria: 'View history',
    bqHistoryTitle: 'View single-job history runs',
    bqPauseAria: 'Pause batch',
    bqPauseTitle: 'Pause remaining items in batch queue',
    bqResumeBtn: 'Resume',
    bqResumeAria: 'Resume batch',
    bqResumeTitle: 'Resume paused batch queue',
    bqCancelAria: 'Cancel batch',
    bqCancelTitle: 'Cancel all remaining items in batch queue',
    bqDismissBtn: 'Dismiss',
    bqDismissAria: 'Dismiss batch queue',
    bqDismissTitle: 'Dismiss batch queue view',
    bqBatchProgressAria: 'Batch progress',
    bqNoFlagged: 'No flagged items — all runs are clean so far.',
    bqItemsListAria: 'Batch items',
    bqDeliveryEbu: 'EBU R128 (-23 LUFS)',
    bqDeliveryAtsc: 'ATSC A/85 (-24 LUFS)',
    bqDeliveryDialogue: 'Dialogue (-27 LKFS)',
    bqDeliveryPodcast: 'Podcast (-16 LUFS)',
    bqDeliveryStreaming: 'Streaming (-14 LUFS)',
    bqStateQueued: 'QUEUED',
    bqStateRunning: 'RUNNING',
    bqStateDone: 'DONE',
    bqStateFailed: 'FAILED',
    bqStateCancelled: 'CANCELLED',
    bqStatePaused: 'PAUSED',
    bqStateInterrupted: 'INTERRUPTED',

    // JobHistory
    jhTitle: 'Session runs',
    jhKeptSuffix: 'kept',
    jhEmptyMsg: 'Nothing has been processed yet.',
    jhEmptySub:
      'Every finished pass is kept here for the session — its report, its cleaned deck and its meters — and comes back instantly when you pick it.',
    jhEngineOffline:
      'The engine is offline — this run stays in the list and opens again the moment it reconnects.',
    jhOnScreen: 'ON SCREEN',
    jhSuperseded: 'SUPERSEDED',
    jhFileGone: 'FILE GONE',
    jhSupersededWhy:
      'A later run wrote over this run’s files. The report here is this session’s own copy; the files on disk belong to that later run.',
    jhArtifactRetrySuffix: 'Open this run again to check for them once more.',
    jhExtract: 'Extract',
    jhRemove: 'Remove',
    jhSeparation: 'Separation',
    jhStem: 'stem',
    jhSelected: 'selected',
    jhTook: 'took',
    jhClipFallback: 'clip',
    jhNoOutput: 'no output',
    jhCurrentlyOnScreen: 'currently on screen',
    jhSeparatedListen: 'separated sound; listen to assess quality',
    jhUnitsNotCounted: 'units not counted',
    jhLufsChange: 'LUFS change',
    jhUnknownError: 'unknown error',
    jhAtTime: 'at',
    jhUnavailableOffline: 'unavailable while the engine is offline',
    jhRunSingular: 'run',
    jhRunPlural: 'runs',
    jhNewestFirst: 'newest first',

    // TakeSwitcher
    tsGroupAria: 'Multi-take comparison switcher',
    tsOrigTag: 'Orig',
    tsTakeWord: 'Take',
    tsPinPrefix: 'Pin',
    tsUnpinPrefix: 'Unpin',
    tsPinTitle: 'Pin take to protect from overwrite',
    tsUnpinTitle: 'Unpin take',
    tsRemovePrefix: 'Remove',
    tsUnpinBeforeRemoving: 'Unpin before removing',
    tsEmptyHint: 'Run cleanup to compare Take A–C',

    // Footer
    footerIdle: 'idle',
    footerJobPrefix: 'job',
    footerLive: 'live',
    footerErrorFallback: 'Error',
    footerDismissError: 'Dismiss error',

    // EngineBanner
    ebMoment: 'a moment',
    ebItsReport: 'its report',
    ebRegionAria: 'Engine status',
    ebAlertInflight:
      'Engine offline. A run was in flight; its outcome is read back when the engine returns.',
    ebAlertIdle:
      'Engine offline. Nothing on screen was lost, and the app is reconnecting on its own.',
    ebTitle: 'Engine offline',
    ebLongInflight:
      'The engine stopped while a run was in flight. Nothing on screen was lost — when it answers again the run’s real outcome is read back from the engine itself, not guessed.',
    ebLongKeptPrefix: 'The engine stopped answering. Nothing on screen was lost — ',
    ebLongKeptSingular:
      ' is still loaded, and the controls that need the engine come back the moment it does.',
    ebLongKeptPlural:
      ' are still loaded, and the controls that need the engine come back the moment it does.',
    ebLongEmpty:
      'The engine stopped answering. Start it again and this screen reconnects on its own — nothing here needs reloading.',
    ebShortInflight:
      'A run was in flight; its real outcome is read back when the engine returns.',
    ebShortIdle: 'Nothing on screen was lost. Reconnecting automatically.',
    ebReconnecting: 'Reconnecting…',
    ebRetryIn: 'Retry in',
    ebSecondsShort: 's',
    ebRetryNow: 'Retry now',

    // SmartExplanation
    seEmptyAria: 'Smart workflow guide',
    seStep1Title: 'Step 1: Add Media',
    seStep1Body:
      'Drop an audio or video recording above to begin. Describe your edit in the assistant, or use the dialogue cleanup controls.',
    seAnalyzingAria: 'Smart acoustic analysis',
    seAnalyzingTitle: 'Analyzing Acoustic Profile…',
    seAnalyzingBody:
      'Measuring background noise floor, speech frequency spectrum, and dialogue loudness across the take.',
    seSepAria: 'Sound separation result',
    seSepTitle: 'Sound separation complete',
    seExperimental: 'Experimental',
    seKept: 'Kept',
    seRemoved: 'Removed',
    seSepBody:
      'Signal checks cover the output format and timeline. They do not verify word retention or which sounds the model selected. Compare Original vs Cleaned below and listen before exporting.',
    seDoneAria: 'Smart verification report',
    seDoneTitle: 'Processing complete',
    seGuardsRecorded: 'Guard decisions recorded',
    seMetricEnhancedSpeech: 'Enhanced Speech',
    seMetricPreservedOrig: 'Preserved Original',
    seMetricContinuity: 'Continuity Crossfaded',
    seUnitsLower: 'units',
    seDoneBodyPrefix:
      'Signal checks guided which speech units were enhanced or preserved. They do not verify spoken words.',
    seLevelMatchPrefix: 'Level-matched A/B',
    seLevelMatchMid: 'on Cleaned',
    seLevelMatchSuffix: 'active below to eliminate volume bias.',
    seCompareExportHint: 'Compare Original vs Cleaned below, then export your Master WAV.',
    seMp4NoteAria: 'MP4 dialogue extraction note',
    seMp4MasterTag: 'MP4 Dialogue Master',
    seMp4MasterDetail:
      'Master WAV contains the cleaned dialogue extracted from your MP4 container, sample-accurate and ready for timeline import.',
    seArmedAria: 'Smart acoustic assessment',
    seArmedTitle: 'Smart Acoustic Assessment',
    seNoiseClean: 'Clean',
    seNoiseHigh: 'High noise',
    seNoiseModerate: 'Moderate noise',
    seNoiseLow: 'Low noise',
    seMetricLoudness: 'Loudness',
    seMetricStrategy: 'Strategy',
    seArmedRestoreBody:
      'HawaRestore-KD will rebuild missing upper harmonics above cutoff with generative reconstruction.',
    seArmedNaturalBody:
      'Dialogue cleanup reduces noise with signal checks and preserves the original where an enhancement is rejected. Listen to the result to assess speech quality.',
    seMp4IsolatedTag: 'MP4 Dialogue Isolated',
    seMp4IsolatedDetail:
      'Audio stream extracted directly from video container without video recoding. Original frame rate and timeline sync preserved.',

    // AdvancedControls
    advTitle: 'Advanced Controls',

    // RestorationCard
    restSmartSafeTitle: 'Smart Safe Decision',
    restVerdictFallback: 'FALLBACK',
    restVerdictQualified: 'QUALIFIED',
    restAbstainedWithFallbackPrefix: 'Hard guards triggered abstention — fell back to',
    restAbstainedWithFallbackSuffix: '(least intervention).',
    restAbstainedNoFallback:
      'Hard guards triggered abstention — fell back to least intervention route.',
    restSelectedRoute: 'Selected Route',
    restConfidence: 'Confidence',
    restFallbackRoute: 'Fallback Route',
    restCandidateEval: 'Candidate Evaluation',
    restStatusAccepted: 'ACCEPTED',
    restStatusRejected: 'REJECTED',
    restRationale: 'Decision Rationale',
    restSpectralTitle: 'Spectral restoration',
    restGuardRRejected:
      'Guard R rejected every restoration candidate — the Natural master shipped, unchanged.',
    restConfShort: 'conf',
    restSnrAbove: 'SNR above',
    restManual: 'manual',
    restSegRestored: 'restored',
    restSegReduced: 'reduced',
    restSegReverted: 'reverted',
    restSegBypassed: 'bypassed',
    restSegErrors: 'errors',
    restRowCutoff: 'Cutoff',
    restCutoffManualTitle: 'Cutoff asserted by the operator',
    restCutoffAutoTitle: 'Cutoff measured from the audio',
    restRowSegments: 'Segments',
    restStrengthTitle: 'Restoration strength Guard R accepted',
    restRowModel: 'Model',
    restModelUnknown: 'unknown',
    restWeightsPrefix: 'weights sha256',
    restGuardR: 'Guard R',
    restVerdictNoRestore: 'NO_RESTORE',
    restVerdictNa: 'N/A',

    // RestoreControl
    rcModeLabel: 'Mode',
    rcModeDisabledReason: 'The mode is part of the run — cancel it to change this.',
    rcModeNatural: 'Natural',
    rcModeRestore: 'Restore',
    rcNaturalDesc: 'Clean only — no spectral content is invented',
    rcRestoreDesc:
      'HawaRestore-KD rebuilds content above the cutoff, so the output contains audio the source never captured',
    rcBlockedBadge: 'BLOCKED',
    rcBlockedFallback: 'No qualified signed Sorani Restore pack is installed',
    rcBlockedSub: 'Restore is not qualified for production',
    rcOutOfRangeMid: 'leaves nothing above it at',
    rcOutOfRangeSuffix: '— auto-detecting instead (highest usable',
    rcManualCutoffPrefix: 'HawaRestore-KD above',
    rcManualCutoffSuffix: '(manual cutoff)',
    rcAutoCutoffSub: 'HawaRestore-KD above the auto-detected cutoff',
    rcSpeakerLabel: 'Speaker',
    rcCutoffAutoPlaceholder: 'auto',
    rcCutoffTitle: 'Restoration boundary in Hz; leave empty to auto-detect',
    rcConsentText:
      'I acknowledge that Restore uses generative reconstruction to rebuild spectral content not captured in source audio.',

    // VideoPreview
    vpDefaultTitle: 'Video Preview',
    vpExpandPrefix: 'Expand',
    vpCollapsePrefix: 'Collapse',
    vpCollapseTitle: 'Collapse picture-in-picture preview',
    vpErrorText:
      'Video preview unavailable for this stream — audio playback continues normally.',
    vpVideoFrameSuffix: 'video frame',
    vpSeekLabel: 'Seek video preview',
    vpSyncBadge: 'SYNC ≤40ms',

    // MetricsTiles
    mtGroupAria: 'Loudness and noise measurements',
    mtIntegrated: 'Integrated',
    mtTruePeak: 'True peak',
    mtNoiseFloor: 'Noise floor',
    mtChangeTitle: 'Change after cleaning',
    mtOriginalTag: 'original',
    mtSayFrom: 'from',
    mtSayChange: 'change',
    mtSayOriginalOnly: 'original only',
    mtSayNotMeasured: 'not measured yet',

    // SourceStrip
    ssSectionAria: 'Source clip',
    ssUploadingPrefix: 'Uploading',
    ssCancelUploadTitle: 'Cancel the upload (Esc)',
    ssCancelUploadAria: 'Cancel upload',
    ssUploadFinishing: 'writing to the work dir',
    ssUploadRunning: 'uploading',
    ssAnalyzingPrefix: 'Analyzing',
    ssAnalyzeDetail: 'reading the whole file once — the engine is decoding it',
    ssCancelAnalyzeTitle: 'Stop reading this clip',
    ssCancelAnalyzeAria: 'Cancel analysis',
    ssLoadedWord: 'Loaded',
    ssCannotOpenWord: 'Cannot open',
    ssAcceptedLabel: 'Accepted:',
    ssTrackOfflineErr: 'Engine is offline — reconnect to inspect Poly-WAV tracks.',
    ssTrackInspectErr: 'Unable to inspect Poly-WAV tracks.',
    ssWhyOffline:
      'The engine is offline — loading a clip needs it. This comes back on its own when it reconnects.',
    ssWhyConnecting: 'Connecting to the engine…',
    ssWhyRunning: 'A run is in flight — finish or cancel it before loading another clip.',
    ssWhyUploading: 'An upload is in flight — cancel it before loading another clip.',
    ssResolveBtn: 'Use clip selected in Resolve',
    ssResolveTitle: 'Load the clip currently selected in Resolve',
    ssOpenFileBtn: 'Open file…',
    ssOpenFileTitle: 'Choose an audio or video file to clean',
    ssBatchPickTitle: 'Select multiple audio or video files to process as a batch queue',
    ssDropRelease: 'Release to load',
    ssDropBusy: 'Busy — finish or cancel the job first',
    ssDropUploading: 'An upload is already in flight',
    ssDropOffline: 'Engine offline — reconnecting',
    ssDropWaiting: 'Waiting for the engine',
    ssDropPrompt: 'Drop an audio or video file here',
    ssDropStartsNow: 'Analysis starts immediately',
    ssDropOfflineSub:
      'Nothing already loaded is lost — this well opens again the moment the engine answers',
    ssDropBrowse: 'or click to browse',
    ssFileInputAria: 'Choose audio or video files to clean',
    ssFileInputTitle: 'Choose one or more files',
    ssOriginFile: 'file',
    ssOriginUpload: 'upload',
    ssOriginResolve: 'resolve',
    ssRateLabel: 'Rate',
    ssChannelsLabel: 'Channels',
    ssMonoCap: 'Mono',
    ssStereoCap: 'Stereo',
    ssPolyTracksBtnTitle:
      'Inspect and extract an individual channel from this multi-track poly-WAV',
    ssInspecting: 'Inspecting…',
    ssTracksLabel: 'Tracks',
    ssContainerLabel: 'Container',
    ssMp4AudioOnlyTitle: 'Audio-only MP4 container (no video stream)',
    ssMp4IsolatedTitle:
      'Audio stream extracted directly from video container without video re-encoding',
    ssMp4AudioOnlyVal: 'MP4 (Audio Only)',
    ssMp4IsolatedVal: 'MP4 (Audio Isolated)',
    ssStatusLabel: 'Status',
    ssAnalyzingLower: 'analyzing…',
    ssNotAnalyzedTitle: 'This clip has not been analyzed, so there is nothing to process yet.',
    ssNoClipLoaded: 'No clip loaded',
    ssPolyPickerAria: 'Poly-WAV track selector',
    ssPolyPickerTitle: 'Poly-WAV Tracks',
    ssCloseTrackSelector: 'Close track selector',
    ssInspectingTracks: 'Inspecting tracks…',
    ssTrackDialogue: 'Dialogue',
    ssTrackSpeechWord: 'speech',
    ssExtractTrackAriaPrefix: 'Extract and load track',
    ssLoading: 'Loading…',
    ssLoadTrack: 'Load track',
    ssNoTracksReported: 'No individual tracks reported for this file.',

    // WaveformDisplay
    wfShowing: 'showing',
    wfSecondsWord: 'seconds',
    wfNoClipAria: 'Waveform, no clip loaded',
    wfZoomDetailUnavail: 'Zoom detail unavailable:',
    wfRendererLabel: 'Waveform renderer',
    wfViewHelp:
      'Plus and minus zoom about the centre, zero fits the whole clip, Page Up and Page Down move one windowful, Home and End go to the start and the end. Left and right arrows seek the transport. Shift plus drag, or I and O, select a time region; Escape clears it.',
    wfRegionPickerAria: 'Waveform region picker',
    wfMarkStartAriaSuffix: 'mark region start at playhead',
    wfMarkStartTitle: 'Mark region start (I) · or Shift+drag on waveform',
    wfMarkEndAriaSuffix: 'mark region end at playhead',
    wfMarkEndTitle: 'Mark region end (O) · or Shift+drag on waveform',
    wfSelectedRegionSuffix: 'selected region',
    wfClearRegionTitle: 'Clear selected region (Esc)',
    wfZoomOutAria: 'Zoom out',
    wfZoomOutTitle: 'Zoom out (−)',
    wfZoomInAria: 'Zoom in',
    wfZoomInTitle: 'Zoom in (+)',
    wfFitBtn: 'FIT',
    wfFitTitle: 'Reset zoom to the whole clip (or double-click the waveform)',
    wfRendererUnavail: 'Renderer unavailable',
    wfRulerTitle: 'Drag to pan · wheel to zoom · double-click to fit',
    wfDisplayAria: 'Waveform display',
    wfAnalyzingClip: 'Analyzing clip',
    wfAnalyzingSub: 'Decoding and measuring peaks, spectrum and loudness',
    wfEmptySub: 'Open a file or drop one above to begin',
    wfOverviewAria: 'Visible waveform window',
    wfOverviewTitle: 'Drag to scroll the visible window · arrows and page keys when focused',
    wfOverviewHint: 'Overview',
  },
  ckb: {
    langToggleLabel: 'English',
    langToggleAria: 'English — گۆڕین بۆ زمانی ئینگلیزی',
    noClip: 'هیچ کلیپێک نییە',
    uploading: 'بارکردن...',
    clip: 'کلیپ',
    sent: 'نێردراو',
    analyzing: 'شیکردنەوە...',
    running: 'کارپێکردن...',
    stage: 'قۆناغ',
    unit: 'یەکە',
    units: 'یەکەکان',
    done: 'تەواو',
    failed: 'شکستی هێنا',
    reason: 'هۆکار',
    cancelled: 'هەڵوەشێنرایەوە',
    armed: 'ئامادەکراو',
    length: 'درێژی',
    format: 'شێواز',
    mono: 'مۆنۆ',
    stereo: 'ستێریۆ',
    channelsSuffix: 'کەناڵ',
    noise: 'ژاوەژاو',
    lufs: 'LUFS',
    engineOffline: 'بزوێنەر لەسەر هێڵ نییە',
    engineConnecting: 'بزوێنەر پەیوەست دەبێت',
    engineReady: 'بزوێنەر ئامادەیە',
    engineBusy: 'بزوێنەر سەرقاڵە',
    noAnalysis: 'بێ شیکاری',
    profileStudioPro: 'ستۆدیۆ پرۆ',
    profileDereverb: 'لابردنی دەنگدانەوە',
    profileStudio: 'ستۆدیۆ',
    profileLowband: 'باندی نزم',
    profileProduction: 'بەرهەمهێنان',
    region: 'ناوچە',
    markStart: 'دەستپێک',
    markEnd: 'کۆتایی',
    clearRegion: 'سڕینەوە',

    modeSimple: 'سادە',
    modePro: 'ستۆدیۆی پرۆ',
    modeSimpleTitle: 'ستۆدیۆی سادە — پاککردنەوەی دەنگ بە ٣ هەنگاوی ئاسان',
    modeProTitle: 'ستۆدیۆی پرۆ — سپێکترۆگرام، فلتەری HPF، چاککردنەوەی ورد و پەخش',
    aiAssistant: 'یاریدەدەری ژیر',
    aiAssistantTitle: 'یاریدەدەری دەنگی ژیر (Cmd+K)',
    modelsLabel: 'مۆدێلەکان',
    modelsTitle: 'بەڕێوەبردنی مۆدێلە دەمارییە ناوخۆییەکان',
    drawerAiTitle: 'یاریدەدەری دەنگی ژیر',
    drawerBatchTitle: 'ڕیزبەندی کۆمەڵە فایل',
    undo: 'گەڕانەوە',
    redo: 'دووبارەکردنەوە',
    batchBtn: 'کۆمەڵە…',

    welcomeTitle: 'هەر دەنگێک وەک ستۆدیۆ تۆمارکراو لێ بکە',
    welcomeSub:
      'تۆمارێکی مۆبایل، پۆدکاست، چاوپێکەوتن، یان ڤیدیۆیەک بخەرە ئێرە. هاواڤۆکلین ژاوەژاو و دەنگدانەوەی ژوور بەبێ ئینتەرنێت لادەبات و سروشتیبوونی دەنگت دەپارێزێت.',
    chooseFileBtn: 'دەنگ یان ڤیدیۆ هەڵبژێرە',
    welcomeFormats:
      'پشتگیری WAV، AIFF، FLAC، MP3، M4A، AAC، OGG، Opus، WMA، MP4، MOV، MKV، WebM، MXF · ١٠٠٪ تایبەت و بێ ئینتەرنێت',
    micTestBtn: 'تاقیکردنەوە بە مایک (٥ چرکە)',
    micRecordingPrefix: 'تۆمارکردن…',
    micStopEarly: 'کرتە بکە بۆ وەستاندنی زوو',
    micUnavailable: 'تۆمارکردن بە مایکرۆفۆن لەم وێبگەڕەدا بەردەست نییە.',
    micDenied: 'ڕێگەپێدانی مایکرۆفۆن ڕەتکرایەوە — ڕێگە بە مایک بدە بۆ تاقیکردنەوەی ٥ چرکەیی.',
    processBtn: 'پاککردنەوە',
    cancelBtn: 'هەڵوەشاندنەوە',
    play: 'لێدان',
    pause: 'وەستان',
    original: 'سەرەکی',
    cleaned: 'پاککراوە',
    holdForOriginal: 'ڕایگرە بۆ سەرەکی',
    holdOrigShort: 'سەرەکی بگرە',
    holdForOriginalTitle: 'دایگرە و ڕایگرە بۆ بیستنی دەنگە سەرەکییەکە',
    hearRemoved: 'بیستنی لابراوەکان',
    hearRemovedTitle: 'تەنها ئەو ژاوەژاو و دەنگدانەوەیە ببیستە کە لابراوە (D)',
    saveCleanedAudio: 'پاشەکەوتکردنی دەنگی پاککراوە',
    saveCleanedVideo: 'پاشەکەوتکردنی ڤیدیۆی پاککراوە',
    saving: 'پاشەکەوتکردن…',
    formatWav: 'باشترین کوالێتی (WAV)',
    formatAiff: 'بێ کەمبوونەوەی پەخش (AIFF)',
    formatMp3: 'دەنگی گشتی (MP3)',
    formatAac: 'فایلی بچووک (AAC / M4A)',
    formatFlac: 'بێ کەمبوونەوە (FLAC)',
    formatOgg: 'دەنگی وێب (OGG)',
    formatOpus: 'دەنگی پەستێنراو (Opus)',
    formatVideoMux: 'ڤیدیۆی پاککراوە (MP4)',
    trustPrefix: '١٠٠٪ تایبەت و بێ ئینتەرنێت · فایلە سەرەکییەکەت هەرگیز ناگۆڕدرێت',
    trustLevelMatchOn: 'هاوسەنگکردنی بەرزی دەنگ چالاکە',
    trustLevelMatchOff: 'بەراوردکردنی بەرزی خاو (هاوسەنگکردن ناچالاکە)',
    stagePreflight: 'پشکنینی تۆمارەکەت…',
    stageDecode: 'خوێندنەوەی دەنگ…',
    stageSegment: 'دۆزینەوەی بەشەکانی قسەکردن…',
    stageEnhance: 'لابردنی ژاوەژاوی باکگراوند…',
    stageGuard: 'دڵنیابوونەوە لە ڕوونی سروشتی دەنگ…',
    stageFinish: 'هاوسەنگکردنی بەرزی و ڕوونی…',
    stagePublish: 'ئامادەکردنی کۆتایی دەنگی پاککراوە…',
    stageDone: 'پاککردنەوە تەواو بوو!',
    stageDefault: 'پاککردنەوەی دەنگەکەت…',

    goalsAriaLabel: 'ئامانجەکانی پاککردنەوە',
    goalAutoSmartTitle: 'پاککردنەوەی زیرەکی خۆکار',
    goalAutoSmartDesc: 'سەلامەتترین بزوێنەر بە خۆکاری هەڵدەبژێرێت',
    goalVoiceMemoTitle: 'چاککردنەوەی تۆماری مۆبایل',
    goalVoiceMemoDesc: 'تۆماری مۆبایل و ژووری پڕ ژاوەژاو',
    goalPodcastTitle: 'پۆدکاست و یوتیوب',
    goalPodcastDesc: 'دەنگی دەوڵەمەند و هاوسەنگ (-16 LUFS)',
    goalRemoveEchoTitle: 'لابردنی دەنگدانەوەی ژوور',
    goalRemoveEchoDesc: 'ژووری بۆش و دەنگدانەوە کەم دەکاتەوە',
    goalFilmTitle: 'فیلم و چاوپێکەوتن',
    goalFilmDesc: 'کەشی سروشتی + ستانداردی پەخش',
    presetAppliedPrefix: 'ڕێکخستن جێبەجێ کرا:',

    quickControlsAria: 'کۆنتڕۆڵە خێراکانی دەنگ',
    naturalRoom: 'کەشی ژوور',
    roomDry: 'وشک',
    roomSubtle: 'کەم',
    roomNatural: 'سروشتی',
    roomWarm: 'گەرم',
    roomFull: 'پڕ',
    roomHint: 'وەستانەکان سروشتی دەهێڵێتەوە',
    voicePolish: 'ڕوونکردنەوەی دەنگ',
    polishOff: 'ناچالاک',
    polishHint: 'نەرمی و ڕوونی',
    cleanAmount: 'ڕێژەی پاککردنەوە',
    cleanSub: 'پاککردن',
    autoPreviewOn: 'تاقیکردنەوەی خۆکار: چالاک',
    autoPreviewOff: 'تاقیکردنەوەی خۆکار: ناچالاک',
    autoPreviewTitle: 'بە خۆکاری ٨ چرکە گوێ بگرە کاتێک کۆنتڕۆڵێک دەگۆڕیت',
    livePreviewActive: '● پێشبینینی ڕاستەوخۆ چالاکە',
    audition8s: 'گوێگرتنی ٨ چرکە (P)',
    audition8sTitle: 'ئێستا گوێ لە پێشبینینێکی ٨ چرکەیی بگرە (P)',
    wetDryMix: 'تێکەڵکردنی پاک/سەرەکی',
    realTimeBlend: 'تێکەڵکردنی ڕاستەوخۆ',
    activeAfterClean: 'دوای پاککردنەوە چالاک دەبێت',
    deClick: 'لابردنی کرتە',
    deClip: 'چاککردنی تەقین',

    healthListeningPrefix: 'گوێگرتن لە «',
    healthListeningSuffix: '» بۆ پشکنینی ژاوەژاو و ڕوونی…',
    healthNoiseReducedPrefix: 'ژاوەژاوی باکگراوند کەمکرایەوە (',
    healthNoiseReducedSuffix: ' dB بێدەنگتر)',
    healthVoiceCleaned: 'دەنگ پاککرایەوە و هاوسەنگ کرا',
    healthVoicePreserved: 'دەنگە سەرەکییەکە بە پاکی پارێزرا',
    healthSafetyVerified: 'سەلامەتی دەنگ پشتڕاست کرایەوە',
    healthHeavyNoise: 'ژاوەژاوی زۆری باکگراوند دۆزرایەوە',
    healthNoticeableNoise: 'ژاوەژاوی دیاری باکگراوند',
    healthLowNoise: 'ژاوەژاوی باکگراوند کەمە',
    healthVoiceQuiet: 'دەنگ نزمە — بە نەرمی بەرز دەکرێتەوە',
    healthLoudRecording: 'تۆماری بەرز — پارێزگاری لە لوتکە کرا',
    healthDistortionPeaks: 'هەندێک لوتکەی شێواوی دۆزرایەوە',
    healthVideoWithAudio: 'ڤیدیۆ بە دەنگەوە',
    healthAudioRecording: 'تۆماری دەنگی',
    healthHeadlineDone: 'ئامادەیە بۆ بەراورد — لە خوارەوە لە نێوان سەرەکی و پاککراوەدا بگۆڕە',
    healthHeadlinePreview: 'گوێگرتن لە پێشبینین — کرتە لە پاککردنەوە بکە بۆ جێبەجێکردن لەسەر هەموو تۆمارەکە',
    healthHeadlineReady: 'ئامادەیە بۆ پاککردنەوە — ئامانجێک هەڵبژێرە یان کۆنتڕۆڵی پاککردن بسوڕێنە',

    proClean: 'پاککردن',
    proHpf: 'HPF',
    proDePlosive: 'لابردنی تەقە',
    proDeEss: 'کەمکردنی س',
    proTonal: 'تۆن',
    proLeveler: 'هاوسەنگکەر',
    proUnits: 'یەکەکان',
    proRuns: 'کارەکان',
    proBatch: 'کۆمەڵە',
    proEnginePresets: 'بزوێنەر و پێشڕێکخستن',
    proDeliveryMatch: 'هاوشێوە',
    proDeliveryPodcast: 'پۆدکاست -16',
    proDeliveryEbu: 'EBU -23',
    proDeliveryStream: 'پەخش -14',
    proStereoAuto: 'خۆکار',
    proStereoMs: 'M/S',
    proStereoMono: 'مۆنۆ',
    proStereoSplit: 'جیاکردنەوە',
    drawerUnitsTitle: 'پشکنەری پاراستنی یەکەکان',
    drawerRunsTitle: 'کارەکانی ئەم دانیشتنە',
    drawerEngineTitle: 'بزوێنەر، گێڕانەوە و پێشڕێکخستن',
    waveformLabel: 'شەپۆلی دەنگ',
    spectrogramLabel: 'سپێکترۆگرام',
    attenuate24: 'کەمکردنەوە −24 dB',
    attenuate12: '−12 dB',
    attenuating: 'کەمکردنەوە…',
    askAi: 'پرسیار لە ژیر',
    clear: 'سڕینەوە',

    // AudioAssistant
    aaTitle: 'دەتەوێت چۆن دەنگەکە ببیستیت؟',
    aaIntro:
      'هەموو شتێک بە چات کۆنتڕۆڵ بکە — پاککردنەوەی دەنگ، لابردنی دەنگدانەوە، کەمکردنی س، فلتەری HPF، بەرزیی دەنگ، چاککردنەوەی سپێکترال، پێشبینین، لێدان، گەڕانەوە، یان هەناردەکردن.',
    aaAutoRunOn: 'جێبەجێی خۆکار: چالاک',
    aaAutoRunOff: 'جێبەجێی خۆکار: ناچالاک',
    aaAutoRunTitle:
      'کاتێک چالاکە، فەرمانەکانی چات یەکسەر جێبەجێ دەبن بێ کرتەکردن لە دوگمەی جێبەجێکردن',
    aaProviderSetupNeeded: 'ڕێکخستن پێویستە',
    aaProviderLocalAi: 'ژیری دەستکردی ناوخۆیی',
    aaProviderStudioCommands: 'فەرمانەکانی ستۆدیۆ',
    aaProviderLocalFirst: 'سەرەتا ناوخۆیی',
    aaProviderAssistant: 'یاریدەدەری دەنگ',
    aaConversationAria: 'گفتوگۆی دەستکاریی دەنگ',
    aaSpeakerYou: 'تۆ',
    aaSpeakerAssistant: 'هەوا',
    aaFollowupsAria: 'هەنگاوە پێشنیارکراوەکانی دواتر',
    aaExamplesAria: 'نموونەی داواکارییەکانی دەنگ',
    aaExampleClean: 'دەنگەکە پاک بکەرەوە و ژاوەژاوی ژوور کەم بکەرەوە',
    aaExampleKeepSpeech: 'قسەکردنەکە بهێڵەرەوە و میوزیکەکە لاببە',
    aaExampleRemoveBark: 'دەنگی وەڕینی سەگەکە لاببە',
    aaExamplePodcast:
      'دەنگدانەوەی ژوور لاببە، دەنگی «س»ی تیژ نەرم بکە، لەرەی خوار 90 Hz ببڕە و بۆ پۆدکاست ئامادەی بکە',
    aaExampleHearRemoved: 'ئەوەی لابراوە بیبیستم',
    aaFollowupHearRemoved: 'بیستنی لابراوەکان',
    aaFollowupDialBack: 'نەرمتری بکە',
    aaFollowupExportWav: 'پاشەکەوتکردن WAV',
    aaFollowupSwitchPro: 'ستۆدیۆی پرۆ',
    aaFollowupDiagnose: 'کێشەی ئەم دەنگە چییە؟',
    aaFollowupSmartSafe: 'پاککردنەوەی زیرەکی خۆکار',
    aaFollowupDereverbPodcast: 'دەنگدانەوە لاببە و پۆدکاست',
    aaRegionPillAria: 'ناوچەی هەڵبژێردراوی شەپۆلی دەنگ',
    aaClearRegionPrefix: 'سڕینەوەی ناوچە',
    aaRangeTo: 'تا',
    aaClearRegionTitle: 'سڕینەوەی ناوچەی هەڵبژێردراو',
    aaBandLabel: 'باند',
    aaBandPillAria: 'باندی لەرەلەری هەڵبژێردراوی سپێکترۆگرام',
    aaClearBandPrefix: 'سڕینەوەی باندی سپێکترال',
    aaClearBandTitle: 'سڕینەوەی باندی لەرەلەری هەڵبژێردراو',
    aaInputLabel: 'دەستکاریی دەنگەکەت باس بکە',
    aaInputPlaceholder:
      'هەرچی دەتەوێت بنووسە: بۆ نموونە دەنگدانەوە لاببە، دەنگی س نەرم بکە، HPF 90 Hz، بۆ پۆدکاست…',
    aaPrivacyNote: 'دەنگەکەت لەسەر ئەم ئامێرە دەمێنێتەوە · Enter بۆ ناردن',
    aaStopBtn: 'وەستان',
    aaRunBtn: 'جێبەجێ بکە',
    aaMakePlanBtn: 'پلان دابنێ',
    aaWorkingHint: 'ئامادەکردنی پلانی دەستکاری…',
    aaSetupRequiredHint: 'خزمەتگوزاریی چاتی ناوخۆیی پێویستی بە ڕێکخستنە.',
    aaOllamaHintPrefix:
      'هەموو فەرمانەکانی ستۆدیۆ ئێستا بەبێ ئینتەرنێت کار دەکەن. بۆ گفتوگۆی ئازاد، مۆدێلێکی ناوخۆیی Ollama دابگرە (وەک ',
    aaRulesOnlyHint:
      'تەواوی فەرمانەکانی ستۆدیۆ بەبێ ئینتەرنێت کاران. مۆدێلێکی ناوخۆیی Ollama زیاد بکە بۆ گفتوگۆی ئازاد.',
    aaProposedEditAria: 'دەستکاریی پێشنیارکراوی دەنگ',
    aaYourEdit: 'دەستکارییەکەت',
    aaPlannedParamsAria: 'ڕێکخستنە پلانبۆدانراوەکانی ستۆدیۆ',
    aaStrengthLabel: 'هێز',
    aaRangeLabel: 'مەودا',
    aaQualityLabel: 'کوالێتی',
    aaQualityAria: 'کوالێتی جیاکردنەوە',
    aaQualityLarge: 'باشترین وردەکاری · مۆدێلی گەورەتر',
    aaQualityBase: 'هاوسەنگ · مۆدێلی مامناوەند',
    aaQualitySmall: 'خێراتر · مۆدێلی بچووکتر',
    aaSepDisclosure: 'جیاکردنەوەی دەنگ تاقیکارییە. پێش هەناردەکردن گوێ لە ئەنجامەکە بگرە.',
    aaRestoreDisclosure:
      'گەڕاندنەوەی لەرەلەری پارێزراو (تاقیکاری) — باندی قسەکردنی سەرەکی قفڵ دەمێنێتەوە؛ پێش هەناردەکردن گوێ بگرە.',
    aaStartingBtn: 'دەستپێکردن…',
    aaApplyBtn: 'جێبەجێکردن لەسەر تۆمار',
    aaListenHint: 'لە خوارەوە بە سەرەکی / پاککراوە گوێ بگرە، پاشان ئەنجامەکە پاشەکەوت بکە.',
    aaChipHpfOff: 'HPF ناچالاک',
    aaChipRoom: 'ژوور',
    aaDeliveryMatchInput: 'هاوشێوەی سەرەکی',
    aaDeliveryPodcast: 'پۆدکاست -16 LUFS',
    aaDeliveryBroadcast: 'پەخش -23 LUFS',
    aaDeliveryTv: 'تەلەفزیۆن -24 LKFS',
    aaDeliveryDialogue: 'گفتوگۆ -27 LKFS',
    aaDeliveryStreaming: 'ستریمینگ -14 LUFS',
    aaBlockLoadFirst: 'پێش جێبەجێکردنی دەستکاری، تۆمارێک بار بکە.',
    aaBlockEngineOffline: 'بزوێنەری دەنگ لەسەر هێڵ نییە.',
    aaBlockAnalyzing: 'چاوەڕێ بکە تا بارکردنی تۆمارەکە تەواو دەبێت.',
    aaBlockBusy: 'دەستکارییەکی دەنگ لە ئێستادا لە کاردایە.',
    aaBlockSepNotInstalled:
      'جیاکردنەوەی دەنگ هێشتا دانەمەزراوە. پاککردنەوەی دەنگ هێشتا بەردەستە.',
    aaBlockSepLimit:
      'جیاکردنەوەی دەنگ لە ئێستادا پشتگیری تۆمارەکان تا ٦٠ خولەک بە مۆنۆ یان ستێریۆ دەکات. کلیپێکی کورتتر بکەرەوە.',
    aaBlockStudioProUnavail: 'ستۆدیۆ پرۆ لەسەر ئەم ئامێرە بەردەست نییە.',
    aaBlockDereverbUnavail: 'لابردنی دەنگدانەوە لەسەر ئەم ئامێرە بەردەست نییە.',
    aaBlockCleanupUnavail: 'ئەم هەڵبژاردنەی پاککردنەوەی دەنگ بەردەست نییە.',
    aaBlockRestoreUnavail: 'گەڕاندنەوەی لەرەلەر لە ئێستادا بەردەست نییە.',
    aaBlockNoVideoMux:
      'ئەم تۆمارە تراکی ڤیدیۆی نییە بۆ لکاندنەوە. داوای هەناردەکردنی WAV، FLAC، یان AAC بکە.',
    aaErrSpectralRepair: 'چاککردنەوەی ناوچەی سپێکترال نەیتوانی کار بکات.',
    aaErrEditNotStarted: 'دەستکارییەکە دەستی پێ نەکرد. پەیامی خوارەوە بپشکنە.',
    aaErrTimeout: 'وەڵامدانەوەی یاریدەدەر زۆر درێژەی کێشا.',
    aaErrNoAnswer: 'یاریدەدەر نەیتوانی وەڵام بداتەوە. تکایە دووبارە هەوڵ بدەرەوە.',
    aaDonePrefix: 'تەواو!',
    aaDoneOutput: 'دەرچوو',
    aaDonePeak: 'لوتکە',
    aaDoneUnitsEnhanced: 'یەکە پاککرانەوە',
    aaDoneProcessingComplete: 'پاککردنەوەی دەنگ تەواو بوو.',
    aaDoneNextHint:
      'بڵێ «بیستنی لابراوەکان»، «نەرمتری بکە»، یان «پاشەکەوتکردن WAV».',
    aaPlanSmartSafe: 'پاککردنەوەی زیرەکی پارێزراو (پێوانەکردن و هەڵبژاردنی سەلامەتترین ڕێڕەو)',
    aaPlanCleanPrefix: 'پاککردنەوەی تۆمارەکە',
    aaPlanRestore: 'گەڕاندنەوەی لەرەلەرە بەرزە ونبووەکان',
    aaPlanSpectralRepair: 'چاککردنەوەی ناوچەی سپێکترال',
    aaPlanPreview: 'گوێگرتنی خێرای پێشبینین',
    aaPlanExport: 'هەناردەکردنی ماستەری پاککراوە',
    aaPlanOverrideUnit: 'دەستکاریی دەستیی یەکە',
    aaPlanKeep: 'هێشتنەوەی',
    aaPlanRemove: 'لابردنی',
    aaPlanThenClean: '، پاشان پاککردنەوەی گفتوگۆکە',

    // UnitInspector
    uiTitle: 'پشکنەری یەکەکان',
    uiUnitOfPrefix: 'یەکەی',
    uiOf: 'لە',
    uiPrevUnitTitle: 'یەکەی پێشوو ( [ )',
    uiPrevUnitAria: 'یەکەی پێشوو',
    uiNextUnitTitle: 'یەکەی دواتر ( ] )',
    uiNextUnitAria: 'یەکەی دواتر',
    uiClearSelectionTitle: 'لابردنی هەڵبژاردن (Esc)',
    uiClearSelectionAria: 'لابردنی هەڵبژاردن',
    uiShortcutsTitle: 'قەدبڕەکانی کیبۆرد (?)',
    uiKeysBtn: 'قەدبڕ',
    uiDetailAria: 'وردەکاریی یەکە',
    uiRunSummary: 'پوختەی کارەکە',
    uiHintSelectUnit: 'کرتە لە بەشێکی هێڵی بڕیار بکە بۆ پشکنینی یەکەیەک',
    uiHintAnalyzing: 'شیکردنەوەی کلیپەکە',
    uiHintProcess: 'کلیپەکە پاک بکەرەوە بۆ بینینی بڕیارەکانی پاسەوانی کوالێتی',
    uiHintLoad: 'کلیپێک بار بکە بۆ دەستپێکردن',
    uiStepUnits: 'گەڕان لە یەکەکان',
    uiAllShortcuts: 'هەموو قەدبڕەکان',
    uiStatEnhanced: 'پاککراوە',
    uiStatReverted: 'گەڕێنراوە',
    uiStatBypassed: 'تێپەڕێنراو',
    uiStatErrored: 'هەڵەدار',
    uiStatLufsDelta: 'گۆڕانی LUFS',
    uiUnitActionsAria: 'کردارەکانی یەکە',
    uiLoopUnit: 'دووبارەلێدانی یەکە',
    uiLoopUnitTitle: 'دووبارەلێدانەوەی ماوەی کاتی ئەم یەکەیە',
    uiKeepOriginal: 'هێشتنەوەی سەرەکی',
    uiKeepOriginalAriaPrefix: 'هێشتنەوەی دەنگی سەرەکی بۆ یەکەی',
    uiKeepOriginalTitle: 'سەپاندنی دەنگی سەرەکی بۆ ئەم یەکەیە',
    uiForceCleaned: 'سەپاندنی پاککراوە',
    uiForceCleanedAriaPrefix: 'سەپاندنی دەنگی پاککراوە بۆ یەکەی',
    uiForceCleanedTitle: 'سەپاندنی دەنگی پاککراوە بۆ ئەم یەکەیە',
    uiResetAuto: 'گەڕانەوە بۆ خۆکار',
    uiResetAutoAriaPrefix: 'گەڕانەوە بۆ خۆکار — یەکەی',
    uiResetAutoAriaSuffix: 'بڕیاری خۆکاری پاسەوانی کوالێتی',
    uiResetAutoTitle: 'گەڕاندنەوەی بڕیاری خۆکاری پاسەوانی کوالێتی بۆ ئەم یەکەیە',
    uiHistoryAria: 'مێژووی گەڕانەوە و دووبارەکردنەوە',
    uiUndoAria: 'گەڕانەوە لە دوایین دەستکاریی یەکە یان ڕەفە',
    uiUndoTitle: 'گەڕانەوە (⌘Z / Ctrl+Z)',
    uiRedoAria: 'دووبارەکردنەوەی دوایین دەستکاریی یەکە یان ڕەفە',
    uiRedoTitle: 'دووبارەکردنەوە (⌘⇧Z / Ctrl+Shift+Z)',
    uiUnitPrefix: 'یەکە',
    uiRowChannel: 'کەناڵ',
    uiChannelIndexPrefix: 'ژمارەی کەناڵ',
    uiRowRange: 'مەودا',
    uiRowDuration: 'ماوە',
    uiSamplesSuffix: 'سامپڵ',
    uiRowSpeech: 'قسەکردن',
    uiRowRuntime: 'کاتی کارکردن',
    uiRowStrength: 'هێز',
    uiRowFinishing: 'قۆناغی کۆتایی',
    uiNone: 'هیچ',
    uiNoActions: 'بێ کردار',
    uiGuardA: 'پاسەوانی کوالێتی A',
    uiGuardB: 'پاسەوانی کوالێتی B',
    uiNotRun: 'کارپێنەکراو',
    uiScoresSuffix: 'خاڵەکان',
    uiNoScores: 'هیچ خاڵێک تۆمار نەکراوە',
    uiGuardBNotRunDesc:
      'پاسەوانی دووەم تەنها کاتێک کار دەکات کە یەکەمیان ئەنجامی یەکلاکەرەوەی نەبێت.',
    uiYes: 'بەڵێ',
    uiNo: 'نەخێر',
    uiScoreEnvelopeCorr: 'هاوسەنگیی بەرگ',
    uiScoreConsonantKeep: 'پاراستنی نەبزوێن',
    uiScoreHfPreserved: 'پاراستنی لەرەبەرز',
    uiScoreSpectralHoles: 'بۆشایی سپێکترال',
    uiScoreMusicalNoise: 'ژاوەژاوی میوزیکی',
    uiScoreJsDivMean: 'لادانی JS · ناوەند',
    uiScoreJsDivPeak: 'لادانی JS · لوتکە',
    uiScoreTimingDrift: 'لادانی کات',
    uiScoreAnchorDrift: 'لادانی لەنگەر',
    uiScoreAnchorsHighConf: 'لەنگەر · متمانەبەرز',
    uiScoreAnchorsDeleted: 'لەنگەر · سڕاوە',
    uiScoreAnchorsSwapped: 'لەنگەر · گۆڕاو',
    uiScoreClippedSamples: 'نموونە تەقیوەکان',
    uiVerdictPass: 'دەرچوو',
    uiVerdictFail: 'ڕەتکرایەوە',
    uiVerdictWarn: 'ئاگاداری',
    uiVerdictInconclusive: 'یەکلانەبووەوە',
    uiVerdictError: 'هەڵە',
    uiDecisionEnhanced: 'پاککراوە',
    uiDecisionReverted: 'گەڕێنراوە',
    uiDecisionContinuity: 'گەڕانەوەی بەردەوامی',
    uiDecisionUnverified: 'پشتڕاستنەکراوە',
    uiDecisionError: 'تێپەڕینی هەڵە',
    uiDecisionNoSpeech: 'بێ قسەکردن',

    // StudioRack
    srAriaLabel: 'ڕەفەی کۆنتڕۆڵەکانی ستۆدیۆ',
    srTitle: 'ڕەفەی ستۆدیۆ',
    srCustomParams: 'ڕێکخستنی تایبەت',
    srPresetLabel: 'پێشڕێکخستنی ستۆدیۆ',
    srCustomSettings: 'ڕێکخستنی تایبەت…',
    srBuiltinPresets: 'پێشڕێکخستنە ئامادەکانی ستۆدیۆ',
    srUserPresets: 'پێشڕێکخستنەکانی بەکارهێنەر',
    srPreviewBtn: 'پێشبینین (P)',
    srPreviewing: 'پێشبینین…',
    srPreviewAria: 'پێشبینینی ناوچەی هەڵبژێردراو (قەدبڕی P)',
    srPreviewTitleReady: 'پێشبینینی خێرای ناوچە لەسەر دەنگی پاککراوە (P)',
    srPreviewTitleDisabled: 'کلیپێک بار بکە کاتێک بزوێنەر ئامادەیە بۆ پێشبینین',
    srSaveBtn: 'پاشەکەوت',
    srImportBtn: 'هاوردەکردن',
    srExportBtn: 'هەناردەکردن',
    srDeleteBtn: 'سڕینەوە',
    srDeletePresetAriaPrefix: 'سڕینەوەی پێشڕێکخستن',
    srSaveFormAria: 'پاشەکەوتکردنی پێشڕێکخستنی بەکارهێنەر',
    srPresetNameLabel: 'ناوی پێشڕێکخستن',
    srPresetNamePlaceholder: 'نموونە: چاوپێکەوتنی ستۆدیۆ',
    srSavePresetSubmit: 'پاشەکەوتکردنی پێشڕێکخستن',
    srImportFormAria: 'هاوردەکردنی JSONی پێشڕێکخستن',
    srPasteJsonLabel: 'JSONی پێشڕێکخستن بلکێنە',
    srImportPresetSubmit: 'هاوردەکردنی پێشڕێکخستن',
    srExportRegionAria: 'JSONی پێشڕێکخستنی هەناردەکراو',
    srPortableJsonLabel: 'JSONی پێشڕێکخستن بۆ گواستنەوە',
    srCloseBtn: 'داخستن',
    srFeedbackLoadedPrefix: 'پێشڕێکخستن بارکرا:',
    srFeedbackEnterName: 'پێش پاشەکەوتکردن ناوێک بۆ پێشڕێکخستن بنووسە.',
    srFeedbackSavedPrefix: 'پێشڕێکخستن پاشەکەوت کرا:',
    srFeedbackSessionSuffix: 'بۆ ئەم دانیشتنە (بیرگە پڕە یان بەردەست نییە).',
    srFeedbackSaveErr: 'پاشەکەوتکردنی پێشڕێکخستن سەرکەوتوو نەبوو.',
    srFeedbackDeletedPrefix: 'پێشڕێکخستن سڕایەوە:',
    srFeedbackDeleteErr: 'سڕینەوەی پێشڕێکخستن سەرکەوتوو نەبوو.',
    srFeedbackExportedPrefix: 'هەناردە کرا:',
    srFeedbackExportedSuffix: 'بە شێوەی JSON.',
    srFeedbackExportErr: 'هەناردەکردنی JSONی پێشڕێکخستن سەرکەوتوو نەبوو.',
    srFeedbackImportedPrefix: 'پێشڕێکخستن هاوردە کرا:',
    srFeedbackImportErr: 'هاوردەکردنی پێشڕێکخستن سەرکەوتوو نەبوو.',
    srAmountStrength: 'ڕێژە / هێز',
    srAmbienceFloor: 'ئاستی کەشی ژوور',
    srFinishingChain: 'زنجیرەی کۆتایی',
    srHpfBypass: 'تێپەڕاندنی HPF',
    srHpfTitle: 'فلتەری بڕینی لەرەی نزم (20–120 Hz)',
    srHpfCutoff: 'بڕینی HPF',
    srTitleDePlosive: 'کەمکردنەوەی تەقەی هەوای پیتە تەقیوەکان',
    srTitleDeClick: 'لابردنی کرتەی لێو و دەم',
    srTitleDeClip: 'چاککردنەوەی لوتکە تەقیوەکانی دەنگ',
    srTitleDeEss: 'نەرمکردنی دەنگی «س» و «ش»ی تیژ',
    srTitleTonal: 'گەڕاندنەوەی هاوسەنگی و گەرمیی دەنگ',
    srTitleLeveler: 'هاوسەنگکردنی بەرزی و نزمیی گفتوگۆ',
    srDeliveryTarget: 'ئامانجی پەخش',
    srDeliveryMatchLabel: 'هاوشێوەی سەرەکی',
    srDeliveryMatchDesc: 'پاراستنی بەرزیی دەنگی سەرەکی',
    srDeliveryEbuDesc: 'پەخشی EBU R128 (-23 LUFS)',
    srDeliveryAtscLabel: 'پەخش -24',
    srDeliveryAtscDesc: 'پەخشی ATSC A/85 (-24 LUFS)',
    srDeliveryPodcastDesc: 'گفتوگۆی پۆدکاست (-16 LUFS)',
    srDeliveryStreamDesc: 'پەخشی ئۆنلاین (-14 LUFS)',
    srExportFormat: 'شێوازی هەناردەکردن',
    srFormatWav24: 'WAV ٢٤-بت',
    srFormatWav32f: 'WAV 32f',
    srFormatAiff: 'AIFF',
    srFormatFlac: 'FLAC',
    srFormatMp3: 'MP3',
    srFormatAac: 'AAC',
    srFormatOgg: 'OGG',
    srFormatOpus: 'Opus',
    srFormatMuxVideo: 'لکاندنەوەی ڤیدیۆ',
    srFormatMuxVideoOnlyTitle:
      'لکاندنەوەی ڤیدیۆ تەنها کاتێک بەردەستە کە سەرچاوەکە فایلی ڤیدیۆ بێت',
    srStereoRouting: 'ئاراستەکردنی ستێریۆ',
    srStereoDualMono: 'دوو مۆنۆی هاوشێوە',
    srStereoSplitSpeakers: 'جیاکردنەوەی قسەکەران',
    srStereoTrueMs: 'ستێریۆی ڕاستەقینە M/S',
    srNamingTemplate: 'قاڵبی ناونانی فایلی کۆمەڵ',
    srPreviewPrefix: 'پێشبینین:',

    // BatchQueue
    bqTitle: 'ڕێزبەندی کۆمەڵ',
    bqOnDeck: 'لەسەر شاشە',
    bqProcessing: 'پاککردنەوەی دەنگ',
    bqProgressWord: 'پێشکەوتن',
    bqInspectBtn: 'پشکنین',
    bqInspectTitlePrefix: 'پشکنینی',
    bqInspectTitleSuffix: 'لەسەر شاشەی لێدان بێ وەستاندنی ڕێزبەند',
    bqInspectOnDeckSuffix: 'لەسەر شاشە',
    bqRetryBtn: 'دووبارە هەوڵدان',
    bqBackToQueueAria: 'گەڕانەوە بۆ ڕێزبەندی کۆمەڵ',
    bqBackToQueue: 'گەڕانەوە بۆ ڕێزبەندی کۆمەڵ',
    bqItemsWord: 'بڕگە',
    bqFailedLower: 'شکستهێناو',
    bqCancelledLower: 'هەڵوەشاوە',
    bqActiveDeliveryTitle: 'ئامانجی پەخشی چالاک:',
    bqNamingTemplateTitle: 'قاڵبی ناونانی فایلی کۆمەڵ:',
    bqFlaggedOnly: 'تەنها نیشانەکراوەکان',
    bqFlaggedOnlyAria: 'تەنها نیشانەکراوەکان — فلتەرکردنی بڕگە نیشانەکراوەکان',
    bqFlaggedOnlyTitle:
      'تەنها ئەو بڕگانە پیشان بدە کە هەڵە یان یەکەی گەڕێنراوەیان تێدایە',
    bqHistoryBtn: 'مێژوو',
    bqHistoryAria: 'بینینی مێژوو',
    bqHistoryTitle: 'بینینی مێژووی کارە تاکەکان',
    bqPauseAria: 'وەستاندنی کۆمەڵ',
    bqPauseTitle: 'وەستاندنی بڕگە ماوەکانی ناو ڕێزبەندی کۆمەڵ',
    bqResumeBtn: 'بەردەوامبوون',
    bqResumeAria: 'بەردەوامکردنی کۆمەڵ',
    bqResumeTitle: 'بەردەوامکردنەوەی ڕێزبەندی کۆمەڵی وەستاو',
    bqCancelAria: 'هەڵوەشاندنەوەی کۆمەڵ',
    bqCancelTitle: 'هەڵوەشاندنەوەی هەموو بڕگە ماوەکانی ڕێزبەندی کۆمەڵ',
    bqDismissBtn: 'لابردن',
    bqDismissAria: 'داخستنی ڕێزبەندی کۆمەڵ',
    bqDismissTitle: 'داخستنی پیشاندانی ڕێزبەندی کۆمەڵ',
    bqBatchProgressAria: 'پێشکەوتنی کۆمەڵ',
    bqNoFlagged: 'هیچ بڕگەیەکی نیشانەکراو نییە — هەموو کارەکان تا ئێستا پاکن.',
    bqItemsListAria: 'بڕگەکانی کۆمەڵ',
    bqDeliveryEbu: 'پەخشی EBU R128 (-23 LUFS)',
    bqDeliveryAtsc: 'پەخشی ATSC A/85 (-24 LUFS)',
    bqDeliveryDialogue: 'گفتوگۆ (-27 LKFS)',
    bqDeliveryPodcast: 'پۆدکاست (-16 LUFS)',
    bqDeliveryStreaming: 'ستریمینگ (-14 LUFS)',
    bqStateQueued: 'لە ڕیزدا',
    bqStateRunning: 'لە کاردایە',
    bqStateDone: 'تەواو',
    bqStateFailed: 'شکستی هێنا',
    bqStateCancelled: 'هەڵوەشاوە',
    bqStatePaused: 'وەستاو',
    bqStateInterrupted: 'پچڕاو',

    // JobHistory
    jhTitle: 'کارەکانی دانیشتن',
    jhKeptSuffix: 'هەڵگیراوە',
    jhEmptyMsg: 'هێشتا هیچ فایلێک پاک نەکراوەتەوە.',
    jhEmptySub:
      'هەموو کارێکی تەواوبوو لێرە بۆ ئەم دانیشتنە هەڵدەگیرێت — ڕاپۆرت، دەنگی پاککراوە و پێوەرەکانی — و هەر کە هەڵیبژێریت یەکسەر دەگەڕێتەوە.',
    jhEngineOffline:
      'بزوێنەر لەسەر هێڵ نییە — ئەم کارە لە لیستەکەدا دەمێنێتەوە و هەر کە پەیوەست بووەوە دەکرێتەوە.',
    jhOnScreen: 'لەسەر شاشە',
    jhSuperseded: 'جێگۆڕاو',
    jhFileGone: 'فایل ونبووە',
    jhSupersededWhy:
      'کارێکی دواتر فایلەکانی ئەم کارەی سڕییەوە. ڕاپۆرتەکەی ئێرە کۆپیی ئەم دانیشتنەیە؛ فایلەکانی سەر دیسک هی کارە دواترەکەن.',
    jhArtifactRetrySuffix: 'ئەم کارە دووبارە بکەرەوە بۆ پشکنینیان.',
    jhExtract: 'دەرهێنان',
    jhRemove: 'لابردن',
    jhSeparation: 'جیاکردنەوە',
    jhStem: 'بەش',
    jhSelected: 'هەڵبژێردراو',
    jhTook: 'کاتی خایاند',
    jhClipFallback: 'کلیپ',
    jhNoOutput: 'بێ دەرچوو',
    jhCurrentlyOnScreen: 'ئێستا لەسەر شاشەیە',
    jhSeparatedListen: 'دەنگی جیاکراوە؛ گوێ بگرە بۆ هەڵسەنگاندنی کوالێتی',
    jhUnitsNotCounted: 'یەکەکان نەژمێردراون',
    jhLufsChange: 'گۆڕانی LUFS',
    jhUnknownError: 'هەڵەی نەناسراو',
    jhAtTime: 'لە کاتژمێر',
    jhUnavailableOffline: 'بەردەست نییە کاتێک بزوێنەر لەسەر هێڵ نییە',
    jhRunSingular: 'کار',
    jhRunPlural: 'کار',
    jhNewestFirst: 'نوێترین لە سەرەتادا',

    // TakeSwitcher
    tsGroupAria: 'گۆڕینی بەراوردکردنی تێستەکان',
    tsOrigTag: 'سەرەکی',
    tsTakeWord: 'تێست',
    tsPinPrefix: 'جێگیرکردنی',
    tsUnpinPrefix: 'لابردنی جێگیرکردنی',
    tsPinTitle: 'جێگیرکردنی تێست بۆ پاراستنی لە سڕینەوە',
    tsUnpinTitle: 'لابردنی جێگیرکردنی تێست',
    tsRemovePrefix: 'لابردنی',
    tsUnpinBeforeRemoving: 'سەرەتا جێگیرکردن لاببە پێش سڕینەوە',
    tsEmptyHint: 'پاککردنەوەی دەنگ کارپێبکە بۆ بەراوردکردنی تێستەکان A–C',

    // Footer
    footerIdle: 'ئامادە',
    footerJobPrefix: 'کار',
    footerLive: 'ڕاستەوخۆ',
    footerErrorFallback: 'هەڵە',
    footerDismissError: 'داخستنی هەڵە',

    // EngineBanner
    ebMoment: 'ساتێک',
    ebItsReport: 'ڕاپۆرتەکەی',
    ebRegionAria: 'دۆخی بزوێنەر',
    ebAlertInflight:
      'بزوێنەر لەسەر هێڵ نییە. کارێک لە جێبەجێکردندا بوو؛ ئەنجامەکەی کاتێک بزوێنەر دەگەڕێتەوە دەخوێنرێتەوە.',
    ebAlertIdle:
      'بزوێنەر لەسەر هێڵ نییە. هیچ شتێک لەسەر شاشە نەفەوتاوە و بەرنامەکە خۆکارانە پەیوەست دەبێتەوە.',
    ebTitle: 'بزوێنەر لەسەر هێڵ نییە',
    ebLongInflight:
      'بزوێنەر وەستا کاتێک کارێک لە جێبەجێکردندا بوو. هیچ شتێک نەفەوتاوە — کاتێک وەڵام دەداتەوە ئەنجامی ڕاستەقینەی کارەکە ڕاستەوخۆ لە بزوێنەرەوە دەخوێنرێتەوە.',
    ebLongKeptPrefix: 'بزوێنەر لە وەڵامدانەوە وەستا. هیچ شتێک نەفەوتاوە — ',
    ebLongKeptSingular:
      ' هێشتا بارکراوە و کۆنتڕۆڵەکان هەر کە پەیوەست بووەوە دەگەڕێنەوە.',
    ebLongKeptPlural:
      ' هێشتا بارکراون و کۆنتڕۆڵەکان هەر کە پەیوەست بووەوە دەگەڕێنەوە.',
    ebLongEmpty:
      'بزوێنەر لە وەڵامدانەوە وەستا. دووبارە کاری پێ بکەرەوە و ئەم شاشەیە خۆی پەیوەست دەبێتەوە — پێویست بە بارکردنەوە ناکات.',
    ebShortInflight:
      'کارێک لە جێبەجێکردندا بوو؛ ئەنجامی ڕاستەقینەی کاتێک بزوێنەر دەگەڕێتەوە دەخوێنرێتەوە.',
    ebShortIdle: 'هیچ شتێک نەفەوتاوە. بە خۆکاری پەیوەست دەبێتەوە.',
    ebReconnecting: 'پەیوەستبوونەوە…',
    ebRetryIn: 'هەوڵدانەوە دوای',
    ebSecondsShort: 'چرکە',
    ebRetryNow: 'ئێستا هەوڵ بدەرەوە',

    // SmartExplanation
    seEmptyAria: 'ڕێنمایی شێوازی کارکردنی زیرەک',
    seStep1Title: 'هەنگاوی ١: میدیا زیاد بکە',
    seStep1Body:
      'تۆمارێکی دەنگی یان ڤیدیۆیی لە سەرەوە دابنێ بۆ دەستپێکردن. دەستکارییەکەت بە یاریدەدەری ژیر بڵێ یان کۆنتڕۆڵەکانی پاککردنەوەی دەنگ بەکار بهێنە.',
    seAnalyzingAria: 'شیکردنەوەی زیرەکی دەنگی',
    seAnalyzingTitle: 'شیکردنەوەی پڕۆفایلی دەنگی…',
    seAnalyzingBody:
      'پێوانەکردنی ئاستی ژاوەژاوی باکگراوند، شەبەنگی لەرەلەری قسەکردن و بەرزیی دەنگی گفتوگۆ لە تەواوی تێستەکەدا.',
    seSepAria: 'ئەنجامی جیاکردنەوەی دەنگ',
    seSepTitle: 'جیاکردنەوەی دەنگ تەواو بوو',
    seExperimental: 'تاقیکاری',
    seKept: 'هێڵرایەوە',
    seRemoved: 'لابرا',
    seSepBody:
      'پشکنینە سیگناڵییەکان شێوازی دەرچوون و کاتپێوەر دەگرنەوە، بەڵام پاراستنی وشەکان یان هەڵبژاردنی مۆدێل پشتڕاست ناکەنەوە. لە خوارەوە سەرەکی و پاککراوە بەراورد بکە و پێش هەناردەکردن گوێ بگرە.',
    seDoneAria: 'ڕاپۆرتی پشتڕاستکردنەوەی زیرەک',
    seDoneTitle: 'پاککردنەوەی دەنگ تەواو بوو',
    seGuardsRecorded: 'بڕیارەکانی پاسەوانی کوالێتی تۆمار کران',
    seMetricEnhancedSpeech: 'قسەکردنی پاککراوە',
    seMetricPreservedOrig: 'سەرەکی پارێزراو',
    seMetricContinuity: 'تێکەڵکردنی بەردەوامی',
    seUnitsLower: 'یەکە',
    seDoneBodyPrefix:
      'پشکنینە سیگناڵییەکان دیارییان کرد کام یەکەی قسەکردن پاک بکرێتەوە یان بپارێزرێت، بەڵام وشە گوتراوەکان پشتڕاست ناکەنەوە.',
    seLevelMatchPrefix: 'بەراوردی A/Bی هاوسەنگکراو',
    seLevelMatchMid: 'لەسەر پاککراوە',
    seLevelMatchSuffix: 'لە خوارەوە چالاکە بۆ نەهێشتنی جیاوازیی بەرزیی دەنگ.',
    seCompareExportHint:
      'لە خوارەوە سەرەکی و پاککراوە بەراورد بکە، پاشان ماستەری WAV هەناردە بکە.',
    seMp4NoteAria: 'تێبینیی دەرهێنانی گفتوگۆی MP4',
    seMp4MasterTag: 'ماستەری گفتوگۆی MP4',
    seMp4MasterDetail:
      'ماستەری WAV گفتوگۆی پاککراوەی دەرهێنراو لە فایلی MP4 لەخۆدەگرێت، وردەکاریی سامپڵی پارێزراوە و ئامادەیە بۆ تایمڵاین.',
    seArmedAria: 'هەڵسەنگاندنی زیرەکی دەنگی',
    seArmedTitle: 'هەڵسەنگاندنی زیرەکی دەنگی',
    seNoiseClean: 'پاک',
    seNoiseHigh: 'ژاوەژاوی بەرز',
    seNoiseModerate: 'ژاوەژاوی مامناوەند',
    seNoiseLow: 'ژاوەژاوی کەم',
    seMetricLoudness: 'بەرزیی دەنگ',
    seMetricStrategy: 'ستراتیژی',
    seArmedRestoreBody:
      'مۆدێلی HawaRestore-KD لەرەلەرە بەرزە ونبووەکانی سەرووی خاڵی بڕین بە دروستکردنەوەی ژیر بونیاد دەنێتەوە.',
    seArmedNaturalBody:
      'پاککردنەوەی گفتوگۆ بە پشکنینی سیگناڵ ژاوەژاو کەم دەکاتەوە و لە هەر شوێنێک پاککردنەوە ڕەت بکرێتەوە دەنگە سەرەکییەکە دەپارێزێت. گوێ لە ئەنجامەکە بگرە بۆ هەڵسەنگاندنی کوالێتی.',
    seMp4IsolatedTag: 'گفتوگۆی MP4 جیاکرایەوە',
    seMp4IsolatedDetail:
      'تراکی دەنگ ڕاستەوخۆ لە فایلی ڤیدیۆکە دەرهێنرا بێ دووبارە کۆدکردنی ڤیدیۆ. خێرایی فرەیم و هاوکاتیی تایمڵاین پارێزراوە.',

    // AdvancedControls
    advTitle: 'کۆنتڕۆڵە پێشکەوتووەکان',

    // RestorationCard
    restSmartSafeTitle: 'بڕیاری زیرەکی پارێزراو',
    restVerdictFallback: 'گەڕانەوە بۆ سەرەکی',
    restVerdictQualified: 'پەسەندکراو',
    restAbstainedWithFallbackPrefix: 'پاسەوانە توندەکان خۆیان پاراست — گەڕایەوە بۆ',
    restAbstainedWithFallbackSuffix: '(کەمترین دەستکاری).',
    restAbstainedNoFallback:
      'پاسەوانە توندەکان خۆیان پاراست — گەڕایەوە بۆ ڕێڕەوی کەمترین دەستکاری.',
    restSelectedRoute: 'ڕێڕەوی هەڵبژێردراو',
    restConfidence: 'ئاستی متمانە',
    restFallbackRoute: 'ڕێڕەوی جێگرەوە',
    restCandidateEval: 'هەڵسەنگاندنی بژاردەکان',
    restStatusAccepted: 'پەسەندکراو',
    restStatusRejected: 'ڕەتکراوە',
    restRationale: 'هۆکاری بڕیار',
    restSpectralTitle: 'گەڕاندنەوەی لەرەلەر',
    restGuardRRejected:
      'پاسەوانی R هەموو بژاردەکانی گەڕاندنەوەی ڕەتکردەوە — ماستەری سروشتی بێ گۆڕانکاری دەرچوو.',
    restConfShort: 'متمانە',
    restSnrAbove: 'SNR لە سەرووی',
    restManual: 'دەستی',
    restSegRestored: 'گەڕێنراوە',
    restSegReduced: 'کەمکراوە',
    restSegReverted: 'گەڕێنرایەوە',
    restSegBypassed: 'تێپەڕێنراو',
    restSegErrors: 'هەڵەکان',
    restRowCutoff: 'خاڵی بڕین',
    restCutoffManualTitle: 'خاڵی بڕین لەلایەن بەکارهێنەرەوە دیاری کراوە',
    restCutoffAutoTitle: 'خاڵی بڕین لە دەنگەکەوە پێوراوە',
    restRowSegments: 'بەشەکان',
    restStrengthTitle: 'هێزی گەڕاندنەوەی لەرەلەر کە پاسەوانی R پەسەندی کرد',
    restRowModel: 'مۆدێل',
    restModelUnknown: 'نەناسراو',
    restWeightsPrefix: 'کێشەکانی sha256',
    restGuardR: 'پاسەوانی R',
    restVerdictNoRestore: 'بێ گەڕاندنەوە',
    restVerdictNa: 'بەردەست نییە',

    // RestoreControl
    rcModeLabel: 'دۆخ',
    rcModeDisabledReason: 'دۆخەکە بەشێکە لە کارەکە — هەڵی بوەشێنەرەوە بۆ گۆڕینی.',
    rcModeNatural: 'سروشتی',
    rcModeRestore: 'گەڕاندنەوە',
    rcNaturalDesc: 'تەنها پاککردنەوەی دەنگ — هیچ لەرەلەرێکی نوێ دروست ناکرێت',
    rcRestoreDesc:
      'مۆدێلی HawaRestore-KD ناوەڕۆکی سەرووی خاڵی بڕین بونیاد دەنێتەوە کە لە سەرچاوەکەدا تۆمار نەکرابوو',
    rcBlockedBadge: 'بلۆککراو',
    rcBlockedFallback: 'هیچ پاکێجێکی پەسەندکراوی گەڕاندنەوەی سۆرانی دانەمەزراوە',
    rcBlockedSub: 'گەڕاندنەوەی لەرەلەر بۆ بەرهەمهێنان پەسەند نەکراوە',
    rcOutOfRangeMid: 'هیچ مەودایەک لە سەرووی ناهێڵێتەوە لە',
    rcOutOfRangeSuffix: '— بە خۆکاری دیاری دەکرێت (بەرزترین بڕی گونجاو',
    rcManualCutoffPrefix: 'HawaRestore-KD لە سەرووی',
    rcManualCutoffSuffix: '(خاڵی بڕینی دەستی)',
    rcAutoCutoffSub: 'HawaRestore-KD لە سەرووی خاڵی بڕینی خۆکار',
    rcSpeakerLabel: 'قسەکەر',
    rcCutoffAutoPlaceholder: 'خۆکار',
    rcCutoffTitle: 'سنووری گەڕاندنەوەی لەرەلەر بە Hz؛ بە بەتاڵی جێی بهێڵە بۆ خۆکار',
    rcConsentText:
      'ئاگادارم کە گەڕاندنەوەی لەرەلەر دروستکردنەوەی ژیر بەکاردەهێنێت بۆ بونیادنانەوەی لەرەلەرە تۆمارنەکراوەکانی دەنگە سەرەکییەکە.',

    // VideoPreview
    vpDefaultTitle: 'لێدانەوەی ڤیدیۆ',
    vpExpandPrefix: 'فراوانکردنی',
    vpCollapsePrefix: 'کۆکردنەوەی',
    vpCollapseTitle: 'کۆکردنەوەی پەنجەرەی لێدانەوەی ڤیدیۆ',
    vpErrorText:
      'لێدانەوەی ڤیدیۆ بۆ ئەم فایلە بەردەست نییە — لێدانەوەی دەنگ بە ئاسایی بەردەوام دەبێت.',
    vpVideoFrameSuffix: 'فرەیمی ڤیدیۆ',
    vpSeekLabel: 'گۆڕینی کاتی لێدانەوەی ڤیدیۆ',
    vpSyncBadge: 'هاوکات ≤40ms',

    // MetricsTiles
    mtGroupAria: 'پێوانەکانی بەرزیی دەنگ و ژاوەژاو',
    mtIntegrated: 'بەرزیی گشتی',
    mtTruePeak: 'لوتکەی ڕاستەقینە',
    mtNoiseFloor: 'ئاستی ژاوەژاو',
    mtChangeTitle: 'گۆڕانکاری دوای پاککردنەوە',
    mtOriginalTag: 'سەرەکی',
    mtSayFrom: 'لە',
    mtSayChange: 'گۆڕانکاری',
    mtSayOriginalOnly: 'تەنها سەرەکی',
    mtSayNotMeasured: 'هێشتا نەپێوراوە',

    // SourceStrip
    ssSectionAria: 'کلیپی سەرچاوە',
    ssUploadingPrefix: 'بارکردنی',
    ssCancelUploadTitle: 'هەڵوەشاندنەوەی بارکردن (Esc)',
    ssCancelUploadAria: 'هەڵوەشاندنەوەی بارکردن',
    ssUploadFinishing: 'نووسین لە فۆڵدەری کار',
    ssUploadRunning: 'بارکردن',
    ssAnalyzingPrefix: 'شیکردنەوەی',
    ssAnalyzeDetail: 'خوێندنەوەی تەواوی فایلەکە جارێک — بزوێنەر دەنگەکە دەکاتەوە',
    ssCancelAnalyzeTitle: 'وەستاندنی خوێندنەوەی ئەم کلیپە',
    ssCancelAnalyzeAria: 'هەڵوەشاندنەوەی شیکردنەوە',
    ssLoadedWord: 'بارکرا',
    ssCannotOpenWord: 'نەتوانرا بکرێتەوە',
    ssAcceptedLabel: 'پەسەندکراو:',
    ssTrackOfflineErr: 'بزوێنەر لەسەر هێڵ نییە — پەیوەست ببەوە بۆ پشکنینی تراکەکانی Poly-WAV.',
    ssTrackInspectErr: 'نەتوانرا تراکەکانی Poly-WAV بپشکنرێت.',
    ssWhyOffline:
      'بزوێنەر لەسەر هێڵ نییە — بارکردنی کلیپ پێویستی پێیەتی. هەر کە پەیوەست بووەوە خۆی کارا دەبێتەوە.',
    ssWhyConnecting: 'پەیوەستبوون بە بزوێنەر…',
    ssWhyRunning: 'کارێک لە جێبەجێکردندایە — تەواوی بکە یان هەڵی بوەشێنەرەوە پێش بارکردنی کلیپێکی تر.',
    ssWhyUploading: 'بارکردنێک لە پرۆسەدایە — هەڵی بوەشێنەرەوە پێش بارکردنی کلیپێکی تر.',
    ssResolveBtn: 'بەکارهێنانی کلیپی هەڵبژێردراوی Resolve',
    ssResolveTitle: 'بارکردنی ئەو کلیپەی ئێستا لە Resolve هەڵبژێردراوە',
    ssOpenFileBtn: 'کردنەوەی فایل…',
    ssOpenFileTitle: 'فایلێکی دەنگ یان ڤیدیۆ هەڵبژێرە بۆ پاککردنەوە',
    ssBatchPickTitle: 'چەند فایلێکی دەنگ یان ڤیدیۆ هەڵبژێرە بۆ ڕێزبەندی کۆمەڵ',
    ssDropRelease: 'بەربدە بۆ بارکردن',
    ssDropBusy: 'سەرقاڵە — سەرەتا کارەکە تەواو بکە یان هەڵی بوەشێنەرەوە',
    ssDropUploading: 'بارکردنێک لە ئێستادا لە پرۆسەدایە',
    ssDropOffline: 'بزوێنەر لەسەر هێڵ نییە — پەیوەست دەبێتەوە',
    ssDropWaiting: 'چاوەڕێی بزوێنەرە',
    ssDropPrompt: 'فایلی دەنگ یان ڤیدیۆ لێرە دابنێ',
    ssDropStartsNow: 'شیکردنەوە دەستبەجێ دەستپێدەکات',
    ssDropOfflineSub:
      'هیچ شتێکی بارکراو لەدەست نەچووە — هەر کە بزوێنەر وەڵامی دایەوە دەکرێتەوە',
    ssDropBrowse: 'یان کرتە بکە بۆ هەڵبژاردن',
    ssFileInputAria: 'فایلی دەنگ یان ڤیدیۆ هەڵبژێرە بۆ پاککردنەوە',
    ssFileInputTitle: 'فایلێک یان زیاتر هەڵبژێرە',
    ssOriginFile: 'فایل',
    ssOriginUpload: 'بارکراو',
    ssOriginResolve: 'ڕیزۆڵڤ',
    ssRateLabel: 'سامپڵ',
    ssChannelsLabel: 'کەناڵ',
    ssMonoCap: 'مۆنۆ',
    ssStereoCap: 'ستێریۆ',
    ssPolyTracksBtnTitle:
      'پشکنین و دەرهێنانی کەناڵێکی تاک لەم فایلی Poly-WAV فرە-تراکەوە',
    ssInspecting: 'پشکنین…',
    ssTracksLabel: 'تراکەکان',
    ssContainerLabel: 'پێکهاتە',
    ssMp4AudioOnlyTitle: 'پێکهاتەی MP4ی تەنها دەنگ (بێ تراکی ڤیدیۆ)',
    ssMp4IsolatedTitle:
      'تراکی دەنگ ڕاستەوخۆ لە ڤیدیۆکەوە دەرهێنرا بێ دووبارە کۆدکردنی ڤیدیۆ',
    ssMp4AudioOnlyVal: 'MP4 (تەنها دەنگ)',
    ssMp4IsolatedVal: 'MP4 (دەنگ جیاکراوە)',
    ssStatusLabel: 'دۆخ',
    ssAnalyzingLower: 'شیکردنەوە…',
    ssNotAnalyzedTitle: 'ئەم کلیپە هێشتا شیکاری نەکراوە، بۆیە هیچی بۆ پاککردنەوە ئامادە نییە.',
    ssNoClipLoaded: 'هیچ کلیپێک بارنەکراوە',
    ssPolyPickerAria: 'هەڵبژێرەری تراکی Poly-WAV',
    ssPolyPickerTitle: 'تراکەکانی Poly-WAV',
    ssCloseTrackSelector: 'داخستنی هەڵبژێرەری تراک',
    ssInspectingTracks: 'پشکنینی تراکەکان…',
    ssTrackDialogue: 'گفتوگۆ',
    ssTrackSpeechWord: 'قسەکردن',
    ssExtractTrackAriaPrefix: 'دەرهێنان و بارکردنی تراکی',
    ssLoading: 'بارکردن…',
    ssLoadTrack: 'بارکردنی تراک',
    ssNoTracksReported: 'هیچ تراکێکی تاک بۆ ئەم فایلە تۆمار نەکراوە.',

    // WaveformDisplay
    wfShowing: 'پیشاندانی',
    wfSecondsWord: 'چرکە',
    wfNoClipAria: 'شەپۆلی دەنگ، هیچ کلیپێک بارنەکراوە',
    wfZoomDetailUnavail: 'وردەکاریی زووم بەردەست نییە:',
    wfRendererLabel: 'وێنەکێشی شەپۆلی دەنگ',
    wfViewHelp:
      'کۆ و کەم زووم لە ناوەڕاستەوە دەکەن، سفر هەموو کلیپەکە دەگونجێنێت، Page Up و Page Down پەنجەرەیەک دەجووڵێنن، Home و End دەچنە سەرەتا و کۆتایی. تیرەکان کاتی لێدان دەگۆڕن. Shift لەگەڵ ڕاکێشان یان I و O ناوچەیەک هەڵدەبژێرن؛ Escape لای دەبات.',
    wfRegionPickerAria: 'هەڵبژێرەری ناوچەی شەپۆلی دەنگ',
    wfMarkStartAriaSuffix: 'دیاریکردنی دەستپێکی ناوچە لە شوێنی سەری لێدان',
    wfMarkStartTitle: 'دیاریکردنی دەستپێکی ناوچە (I) · یان Shift+ڕاکێشان لەسەر شەپۆل',
    wfMarkEndAriaSuffix: 'دیاریکردنی کۆتایی ناوچە لە شوێنی سەری لێدان',
    wfMarkEndTitle: 'دیاریکردنی کۆتایی ناوچە (O) · یان Shift+ڕاکێشان لەسەر شەپۆل',
    wfSelectedRegionSuffix: 'ناوچەی هەڵبژێردراو',
    wfClearRegionTitle: 'سڕینەوەی ناوچەی هەڵبژێردراو (Esc)',
    wfZoomOutAria: 'بچووککردنەوە',
    wfZoomOutTitle: 'بچووککردنەوە (−)',
    wfZoomInAria: 'گەورەکردن',
    wfZoomInTitle: 'گەورەکردن (+)',
    wfFitBtn: 'تەواو',
    wfFitTitle: 'گەڕاندنەوەی زووم بۆ تەواوی کلیپەکە (یان دووجار کرتە لە شەپۆل بکە)',
    wfRendererUnavail: 'وێنەکێش بەردەست نییە',
    wfRulerTitle: 'ڕابکێشە بۆ جووڵاندن · چەرخی ماوس بۆ زووم · دووجار کرتە بۆ تەواو',
    wfDisplayAria: 'پیشاندانی شەپۆلی دەنگ',
    wfAnalyzingClip: 'شیکردنەوەی کلیپ…',
    wfAnalyzingSub: 'خوێندنەوەی شەپۆل، شەبەنگ و بەرزیی دەنگ',
    wfEmptySub: 'فایلێک بکەرەوە یان لە سەرەوە دایبنێ بۆ دەستپێکردن',
    wfOverviewAria: 'پەنجەرەی بینراوی شەپۆلی دەنگ',
    wfOverviewTitle: 'ڕابکێشە بۆ جووڵاندنی پەنجەرەی بینراو · تیر و دوگمەکانی پەڕە لەکاتی فۆکەسدا',
    wfOverviewHint: 'تێڕوانینی گشتی',
  },
};

const STORAGE_KEY = 'hawavoclean_locale';

function getInitialLocale(): Locale {
  if (typeof window !== 'undefined' && window.localStorage) {
    try {
      const stored = window.localStorage.getItem(STORAGE_KEY);
      if (stored === 'en' || stored === 'ckb') {
        return stored;
      }
    } catch {
      // Ignore storage access restrictions
    }
  }
  return 'en';
}

function applyDocumentLocale(locale: Locale): void {
  if (typeof document !== 'undefined' && document.documentElement) {
    document.documentElement.lang = locale;
    document.documentElement.dir = locale === 'ckb' ? 'rtl' : 'ltr';
  }
}

let currentLocale: Locale = getInitialLocale();
applyDocumentLocale(currentLocale);

const listeners = new Set<() => void>();

/** Re-read persisted locale from localStorage and apply dir/lang immediately. */
export function initLocaleFromStorage(): Locale {
  currentLocale = getInitialLocale();
  applyDocumentLocale(currentLocale);
  for (const listener of listeners) {
    listener();
  }
  return currentLocale;
}

export function setLocale(locale: Locale): void {
  currentLocale = locale;
  if (typeof window !== 'undefined' && window.localStorage) {
    try {
      window.localStorage.setItem(STORAGE_KEY, locale);
    } catch {
      // Ignore storage access restrictions
    }
  }
  applyDocumentLocale(locale);
  for (const listener of listeners) {
    listener();
  }
}

export function getLocale(): Locale {
  return currentLocale;
}

export function useI18n(): {
  locale: Locale;
  t: TranslationCatalog;
  setLocale: (locale: Locale) => void;
  isRtl: boolean;
} {
  const locale = useSyncExternalStore(
    (cb) => {
      listeners.add(cb);
      return () => listeners.delete(cb);
    },
    () => currentLocale,
    () => 'en' as Locale,
  );

  return {
    locale,
    t: CATALOGS[locale] ?? CATALOGS.en,
    setLocale,
    isRtl: locale === 'ckb',
  };
}
