import { act, createElement } from 'react';
import { createRoot, type Root } from 'react-dom/client';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import type { BatchSummary, HawaVoCleanReport, UnitDecisionRecord } from '../api/types';
import { AdvancedControls } from '../components/AdvancedControls';
import { AudioAssistant } from '../components/AudioAssistant';
import { BatchQueue } from '../components/BatchQueue';
import { EngineBanner } from '../components/EngineBanner';
import { Footer } from '../components/Footer';
import { JobHistory } from '../components/JobHistory';
import { MetricsTiles } from '../components/MetricsTiles';
import { RestorationCard } from '../components/RestorationCard';
import { RestoreControl } from '../components/RestoreControl';
import { SmartExplanation } from '../components/SmartExplanation';
import { SourceStrip } from '../components/SourceStrip';
import { StudioRack } from '../components/StudioRack';
import { TakeSwitcher } from '../components/TakeSwitcher';
import { UnitInspector } from '../components/UnitInspector';
import { VideoPreview } from '../components/VideoPreview';
import { WaveformDisplay } from '../components/WaveformDisplay';
import { DEFAULT_STUDIO_RACK_SETTINGS } from './presets';
import { useStore } from './store';
import { CATALOGS, getLocale, setLocale, type TranslationCatalog } from './i18n';

vi.mock('../render/WaveformHost', () => ({
  WaveformHost: class {
    setView = vi.fn();
    setData = vi.fn();
    clear = vi.fn();
    setFocus = vi.fn();
    setHighlight = vi.fn();
    setUnits = vi.fn();
    setPlayhead = vi.fn();
    setHover = vi.fn();
    requestStats = vi.fn();
    dispose = vi.fn();
  },
}));

declare global {
  var IS_REACT_ACT_ENVIRONMENT: boolean | undefined;
}
globalThis.IS_REACT_ACT_ENVIRONMENT = true;

/**
 * International audio/codec acronyms and the English language toggle label that
 * intentionally stay in Latin script inside the Sorani Kurdish (`ckb`) catalog.
 */
const UNIVERSAL_LATIN_KEYS = new Set<keyof TranslationCatalog>([
  'langToggleLabel',
  'lufs',
  'proHpf',
  'proDeliveryEbu',
  'proStereoMs',
  'attenuate12',
  'srFormatWav32f',
  'srFormatAiff',
  'srFormatFlac',
  'srFormatMp3',
  'srFormatAac',
  'srFormatOgg',
  'srFormatOpus',
]);

const KURDISH_SCRIPT_RE = /[\u0600-\u06FF]/;
const PLACEHOLDER_RE = /\b(?:TODO|TBD|FIXME|XXX)\b|\[ckb\]|\[en\]/i;

const pristine = useStore.getState();
let host: HTMLElement | null = null;
let root: Root | null = null;

describe('i18n and RTL layout catalog', () => {
  beforeEach(() => {
    localStorage.clear();
    useStore.setState(pristine, true);
    setLocale('en');
  });

  afterEach(async () => {
    if (root) {
      await act(async () => {
        root?.unmount();
      });
      root = null;
    }
    if (host) {
      host.remove();
      host = null;
    }
    setLocale('en');
    useStore.setState(pristine, true);
  });

  it('defaults to English with LTR direction', () => {
    expect(getLocale()).toBe('en');
    expect(document.documentElement.lang).toBe('en');
    expect(document.documentElement.dir).toBe('ltr');
  });

  it('switches to Sorani Kurdish (ckb) with RTL direction and persists to localStorage', () => {
    setLocale('ckb');
    expect(getLocale()).toBe('ckb');
    expect(document.documentElement.lang).toBe('ckb');
    expect(document.documentElement.dir).toBe('rtl');
    expect(localStorage.getItem('hawavoclean_locale')).toBe('ckb');
    expect(CATALOGS.ckb.langToggleLabel).toBe('English');
  });

  it('contains 100% key parity, non-empty strings, and authentic Sorani Kurdish (no untranslated English placeholders) across catalogs', () => {
    const enKeys = Object.keys(CATALOGS.en).sort() as (keyof TranslationCatalog)[];
    const ckbKeys = Object.keys(CATALOGS.ckb).sort() as (keyof TranslationCatalog)[];
    expect(enKeys).toEqual(ckbKeys);
    expect(enKeys.length).toBeGreaterThan(200);

    const untranslated: string[] = [];
    const missingKurdishScript: string[] = [];
    const placeholderMatches: string[] = [];

    for (const key of enKeys) {
      const enVal = CATALOGS.en[key];
      const ckbVal = CATALOGS.ckb[key];
      expect(typeof enVal).toBe('string');
      expect(typeof ckbVal).toBe('string');
      expect(enVal.trim().length, `empty en key: ${key}`).toBeGreaterThan(0);
      expect(ckbVal.trim().length, `empty ckb key: ${key}`).toBeGreaterThan(0);

      if (PLACEHOLDER_RE.test(ckbVal) || PLACEHOLDER_RE.test(enVal)) {
        placeholderMatches.push(key);
      }

      if (!UNIVERSAL_LATIN_KEYS.has(key)) {
        if (ckbVal.trim() === enVal.trim()) {
          untranslated.push(key);
        }
        if (!KURDISH_SCRIPT_RE.test(ckbVal)) {
          missingKurdishScript.push(`${key}="${ckbVal}"`);
        }
      }
    }

    expect(placeholderMatches).toEqual([]);
    expect(untranslated).toEqual([]);
    expect(missingKurdishScript).toEqual([]);
  });

  it('renders UnitInspector, StudioRack, AudioAssistant, and BatchQueue in Sorani Kurdish RTL', async () => {
    setLocale('ckb');
    expect(document.documentElement.dir).toBe('rtl');

    host = document.createElement('div');
    document.body.appendChild(host);
    root = createRoot(host);

    const unit: UnitDecisionRecord = {
      unit_id: 1,
      channel: 0,
      start_sample: 48000,
      end_sample: 96000,
      start_time_s: 1.0,
      end_time_s: 2.0,
      is_speech: true,
      input_sha256: 'a',
      output_sha256: 'b',
      guard_a_verdict: 'PASS',
      final_decision: 'enhanced',
      decision_reason: 'ok',
      guard_a_scores: { envelope_correlation: 0.96 },
    };

    const report: HawaVoCleanReport = {
      job_id: 'job-ckb-1',
      config_hash: 'cfg',
      input: { path: '/in.wav', sha256: 'a', sample_rate: 48000, channels: 1, samples: 96000, duration_s: 2 },
      output: { path: '/out.wav', sha256: 'b', sample_rate: 48000, channels: 1, samples: 96000, duration_s: 2 },
      core: { id: 'studio_pro', algorithm: 'mossformer2', params_hash: 'p' },
      guard: { id: 'guard_a', probe_hash: 'p', calibration_id: 'c' },
      environment: {},
      summary: { units_total: 1, enhanced: 1, reverted: 0 },
      units: [unit],
    };

    const batch: BatchSummary = {
      batch_id: 'b_ckb',
      state: 'running',
      total_items: 1,
      completed_items: 0,
      failed_items: 0,
      cancelled_items: 0,
      running_items: 1,
      queued_items: 0,
      progress: 0.5,
      created_at: '2026-11-28T00:00:00Z',
      updated_at: '2026-11-28T00:00:01Z',
      jobs: [
        {
          job_id: 'j1',
          seq: 1,
          state: 'running',
          stage: 'enhance',
          progress: 0.5,
          message: '',
          input_path: '/clips/interview.wav',
          output_path: '/clips/interview_studio.wav',
          report_path: '/clips/interview_studio.json',
          profile: 'studio',
          mode: 'natural',
          created_at: '2026-11-28T00:00:00Z',
          started_at: '2026-11-28T00:00:01Z',
          finished_at: null,
        },
      ],
    };

    useStore.setState({
      source: { path: '/clips/interview.wav', name: 'interview.wav', origin: 'file' },
      original: {
        path: '/clips/interview.wav',
        duration_s: 60,
        sample_rate: 48000,
        channels: 1,
        peaks: { min: [-0.2], max: [0.2] },
        rms_db: [-20],
        spectrum: { freqs_hz: [200], db: [-30] },
        loudness: { integrated_lufs: -19, true_peak_dbtp: -1 },
        noise_floor_db: -64.9,
      },
      report,
      selectedUnit: unit,
      batch,
      engineStatus: 'offline',
      engineOfflineSince: Date.now() - 5000,
      engineNextProbeAt: Date.now() + 2000,
      restoreAvailable: true,
      speakers: ['sorani_m1'],
      mode: 'restore',
      speakerId: 'sorani_m1',
    });

    await act(async () => {
      root?.render(
        createElement(
          'div',
          null,
          createElement(SourceStrip),
          createElement(WaveformDisplay),
          createElement(UnitInspector),
          createElement(StudioRack, {
            settings: { ...DEFAULT_STUDIO_RACK_SETTINGS },
            onChange: vi.fn(),
          }),
          createElement(AudioAssistant),
          createElement(BatchQueue),
          createElement(JobHistory),
          createElement(TakeSwitcher, {
            takes: [],
            activeId: 'original',
            onSelect: vi.fn(),
          }),
          createElement(Footer),
          createElement(EngineBanner),
          createElement(SmartExplanation),
          createElement(AdvancedControls),
          createElement(RestoreControl),
          createElement(RestorationCard, {
            rest: {
              mode: 'restore',
              speaker_id: 'sorani_m1',
              guard_r: { verdict: 'PASS', accepted_strength: 0.7 },
              segments: { restored: 1, reduced: 0, reverted: 0, bypassed: 0, errors: 0 },
            },
          }),
          createElement(VideoPreview, {
            videoUrl: 'http://127.0.0.1:8765/api/file?path=/clip.mp4',
            currentTime: 2.5,
            playing: false,
            collapsed: true,
            onToggleCollapse: vi.fn(),
          }),
          createElement(MetricsTiles),
        ),
      );
    });

    const text = host.textContent ?? '';
    // SourceStrip & WaveformDisplay in Sorani Kurdish
    expect(text).toContain('فایل');
    expect(text).toContain('ماوە');
    expect(text).toContain('سامپڵ');
    expect(text).toContain('کەناڵ');
    expect(text).toContain('مۆنۆ');
    expect(text).toContain('تەواو');
    expect(text).toContain('لە 60.0 s');
    expect(host.querySelector('.source-open-btns')?.getAttribute('style')).toBeNull();
    // UnitInspector in Sorani Kurdish
    expect(text).toContain('پشکنەری یەکەکان');
    expect(text).toContain('دووبارەلێدانی یەکە');
    expect(text).toContain('هێشتنەوەی سەرەکی');
    expect(text).toContain('پاسەوانی کوالێتی A');
    expect(text).toContain('هاوسەنگیی بەرگ');
    // StudioRack in Sorani Kurdish
    expect(text).toContain('ڕەفەی ستۆدیۆ');
    expect(text).toContain('ئاستی کەشی ژوور');
    expect(text).toContain('زنجیرەی کۆتایی');
    expect(text).toContain('ئامانجی پەخش');
    expect(text).toContain('شێوازی هەناردەکردن');
    expect(text).toContain('ئاراستەکردنی ستێریۆ');
    // AudioAssistant in Sorani Kurdish
    expect(text).toContain('دەتەوێت چۆن دەنگەکە ببیستیت؟');
    expect(text).toContain('پلان دابنێ');
    expect(text).toContain('دەنگەکەت لەسەر ئەم ئامێرە دەمێنێتەوە');
    // BatchQueue & JobHistory in Sorani Kurdish
    expect(text).toContain('ڕێزبەندی کۆمەڵ');
    expect(text).toContain('تەنها نیشانەکراوەکان');
    expect(text).toContain('پشکنین');
    expect(text).toContain('کارەکانی دانیشتن');
    // TakeSwitcher, Footer, EngineBanner, SmartExplanation, AdvancedControls, RestorationCard, RestoreControl, VideoPreview, MetricsTiles
    expect(text).toContain('تێستەکان');
    expect(text).toContain('ئامادە');
    expect(text).toContain('بزوێنەر لەسەر هێڵ نییە');
    expect(text).toContain('ئێستا هەوڵ بدەرەوە');
    expect(text).toContain('پاککردنەوەی دەنگ تەواو بوو');
    expect(text).toContain('کۆنتڕۆڵە پێشکەوتووەکان');
    expect(text).toContain('گەڕاندنەوەی لەرەلەر');
    expect(text).toContain('لێدانەوەی ڤیدیۆ');
    expect(text).toContain('بەرزیی گشتی');
    expect(text).toContain('ئاستی ژاوەژاو');
  });
});
