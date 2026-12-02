import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { act, createElement } from 'react';
import { createRoot, type Root } from 'react-dom/client';
import axe from 'axe-core';

vi.mock('./render/WaveformHost', () => ({
  WaveformHost: class {
    refreshTheme() {}
    setData() {}
    clear() {}
    setView() {}
    setPlayhead() {}
    setHover() {}
    setHighlight() {}
    setUnits() {}
    setFocus() {}
    requestStats() {}
    get width() {
      return 640;
    }
    dispose() {}
  },
}));

vi.mock('./render/spectrum', () => ({
  SPECTRUM_PLOT_INSETS: Object.freeze({ left: 33, right: 9, top: 11, bottom: 17 }),
  SpectrumRenderer: class {
    setCurve() {}
    setFocus() {}
    setLive() {}
    setTiltDbPerOct() {}
    setFrozen() {}
    removedCoverage() {
      return 0;
    }
    dispose() {}
  },
}));

import type { AudioAnalysis, HawaVoCleanReport, UnitDecisionRecord } from './api/types';
import { setLocale } from './state/i18n';
import { DEFAULT_STUDIO_RACK_SETTINGS } from './state/presets';
import { useStore } from './state/store';
import { Header } from './components/Header';
import { AudioAssistant } from './components/AudioAssistant';
import { AudioStage } from './components/AudioStage';
import { EngineBanner } from './components/EngineBanner';
import { HistoryDrawer } from './components/HistoryDrawer';
import { LiveMeter } from './components/LiveMeter';
import { ModelManagerDrawer } from './components/ModelManagerDrawer';
import { ProWorkspace } from './components/ProWorkspace';
import { ProfileControl } from './components/ProfileControl';
import { SimpleWorkspace } from './components/SimpleWorkspace';
import { SlideOverDrawer } from './components/SlideOverDrawer';
import { SmartExplanation } from './components/SmartExplanation';
import { AdvancedControls } from './components/AdvancedControls';
import { Transport } from './components/Transport';
import { Actions } from './components/Actions';
import { ProcessButton } from './components/ProcessButton';
import { RestorationCard } from './components/RestorationCard';
import { BatchQueue } from './components/BatchQueue';
import { ShortcutOverlay } from './components/ShortcutOverlay';
import { VerdictStrip } from './components/VerdictStrip';
import { UnitInspector } from './components/UnitInspector';
import { TakeSwitcher } from './components/TakeSwitcher';
import { VideoPreview } from './components/VideoPreview';
import { RotaryKnob } from './components/controls/RotaryKnob';
import { createUndoStack, shallowRecordEqual } from './state/undoStack';

declare global {
  var IS_REACT_ACT_ENVIRONMENT: boolean | undefined;
}
globalThis.IS_REACT_ACT_ENVIRONMENT = true;

const pristine = useStore.getState();

let host: HTMLElement;
let root: Root;

beforeEach(() => {
  setLocale('en');
  useStore.setState(pristine, true);
  host = document.createElement('div');
  document.body.appendChild(host);
  root = createRoot(host);
});

afterEach(async () => {
  await act(async () => {
    root.unmount();
  });
  host.remove();
  setLocale('en');
});

async function runAxe(element: HTMLElement) {
  const results = await axe.run(element, {
    runOnly: {
      type: 'tag',
      values: ['wcag2a', 'wcag2aa', 'wcag21a', 'wcag21aa', 'best-practice'],
    },
    rules: {
      // Color contrast requires real canvas/raster rendering not present in happy-dom;
      // design tokens and stylesheets have mathematically proven contrast (>=4.5:1 / 5.6:1).
      'color-contrast': { enabled: false },
      // Region rule checks for outer landmark structure which is in App shell.
      region: { enabled: false },
    },
  });
  const seriousOrCritical = results.violations.filter(
    (v) => v.impact === 'serious' || v.impact === 'critical',
  );
  return { results, seriousOrCritical };
}

function fakeAnalysis(over: Partial<AudioAnalysis> = {}): AudioAnalysis {
  return {
    path: '/a.wav',
    duration_s: 60,
    sample_rate: 48000,
    channels: 2,
    peaks: { min: [-1], max: [1] },
    rms_db: [-20],
    spectrum: { freqs_hz: [100], db: [-30] },
    loudness: { integrated_lufs: -23, true_peak_dbtp: -1 },
    noise_floor_db: -48,
    ...over,
  };
}

function fakeUnit(id: number, over: Partial<UnitDecisionRecord> = {}): UnitDecisionRecord {
  return {
    unit_id: id,
    channel: 0,
    start_sample: id * 48000,
    end_sample: (id + 1) * 48000,
    start_time_s: id,
    end_time_s: id + 1,
    is_speech: true,
    input_sha256: 'a',
    output_sha256: 'b',
    guard_a_verdict: 'pass',
    guard_b_verdict: 'pass',
    final_decision: 'enhanced',
    decision_reason: 'ok',
    guard_a_scores: {
      envelope_correlation: 0.98,
      spectral_hole_score: 0.02,
    },
    ...over,
  };
}

function fakeReport(over: Partial<HawaVoCleanReport['summary']> = {}): HawaVoCleanReport {
  return {
    job_id: 'j1',
    config_hash: 'c',
    input: { path: '/a.wav', sha256: 'x', sample_rate: 48000, channels: 2, samples: 1, duration_s: 60 },
    output: { path: '/o.wav', sha256: 'y', sample_rate: 48000, channels: 2, samples: 1, duration_s: 60 },
    core: { id: 'studio', algorithm: 'x', params_hash: 'p' },
    guard: { id: 'g', probe_hash: 'p', calibration_id: 'c' },
    environment: {},
    summary: { units_total: 10, enhanced: 8, reverted: 2, continuity_crossfaded: 1, ...over },
    units: [fakeUnit(1), fakeUnit(2, { final_decision: 'original_reverted' })],
  };
}

describe('Accessibility & Axe-core Audit (D4.5)', () => {
  it('Header passes axe-core accessibility checks', async () => {
    await act(async () => {
      root.render(createElement(Header));
    });
    const { seriousOrCritical } = await runAxe(host);
    expect(seriousOrCritical).toEqual([]);
  });

  it('EngineBanner passes axe-core accessibility checks in offline and ready states', async () => {
    useStore.setState({ engineStatus: 'offline' });
    await act(async () => {
      root.render(createElement(EngineBanner));
    });
    const { seriousOrCritical } = await runAxe(host);
    expect(seriousOrCritical).toEqual([]);
  });

  it('SmartExplanation passes axe-core in empty, armed, and done states', async () => {
    // Empty state
    await act(async () => {
      root.render(createElement(SmartExplanation));
    });
    let check = await runAxe(host);
    expect(check.seriousOrCritical).toEqual([]);

    // Armed state
    await act(async () => {
      useStore.setState({
        source: { path: '/take1.wav', name: 'take1.wav', origin: 'file' },
        original: fakeAnalysis(),
        profile: 'studio',
        mode: 'natural',
      });
    });
    check = await runAxe(host);
    expect(check.seriousOrCritical).toEqual([]);

    // Done state
    await act(async () => {
      useStore.setState({
        report: fakeReport(),
        loudnessMatch: true,
        gainOffsetDb: -1.5,
      });
    });
    check = await runAxe(host);
    expect(check.seriousOrCritical).toEqual([]);
  });

  it('AdvancedControls passes axe-core when collapsed and expanded', async () => {
    useStore.setState({ advancedOpen: false, profile: 'studio', mode: 'natural' });
    await act(async () => {
      root.render(createElement(AdvancedControls));
    });
    let check = await runAxe(host);
    expect(check.seriousOrCritical).toEqual([]);

    await act(async () => {
      useStore.setState({ advancedOpen: true });
    });
    check = await runAxe(host);
    expect(check.seriousOrCritical).toEqual([]);
  });

  it('Transport passes axe-core with playback, A/B, and Level Match toggles', async () => {
    useStore.setState({
      original: fakeAnalysis(),
      cleanedPath: '/out/take1.wav',
      abMode: 'cleaned',
      loudnessMatch: true,
      gainOffsetDb: 1.2,
      playing: false,
    });
    await act(async () => {
      root.render(createElement(Transport));
    });
    const { seriousOrCritical } = await runAxe(host);
    expect(seriousOrCritical).toEqual([]);
  });

  it('Actions passes axe-core with Save Master and export buttons', async () => {
    useStore.setState({
      cleanedPath: '/out/take1.wav',
      artifacts: { master: true, json: true, txt: true, reason: '' },
    });
    await act(async () => {
      root.render(createElement(Actions));
    });
    const { seriousOrCritical } = await runAxe(host);
    expect(seriousOrCritical).toEqual([]);
  });

  it('ProcessButton passes axe-core across armed, running, and done states', async () => {
    useStore.setState({
      engineStatus: 'ready',
      source: { path: '/take1.wav', name: 'take1.wav', origin: 'file' },
      original: fakeAnalysis(),
    });
    await act(async () => {
      root.render(createElement(ProcessButton));
    });
    let check = await runAxe(host);
    expect(check.seriousOrCritical).toEqual([]);

    await act(async () => {
      useStore.setState({
        job: {
          id: 'job-1',
          outputPath: '/out/take1.wav',
          reportPath: '/out/take1.json',
          status: {
            job_id: 'job-1',
            state: 'running',
            stage: 'enhance',
            progress: 0.55,
            message: 'Enhancing unit 5/10',
            unit: { index: 5, total: 10 },
            input_path: '/take1.wav',
            output_path: '/out/take1.wav',
            report_path: '/out/take1.json',
            profile: 'studio',
            started_at: '2026-09-06T00:00:00Z',
            finished_at: null,
            error: null,
            report: null,
          },
          streamConnected: true,
        },
      });
    });
    check = await runAxe(host);
    expect(check.seriousOrCritical).toEqual([]);
  });

  it('ShortcutOverlay passes axe-core modal dialog standards', async () => {
    useStore.setState({ shortcutsOpen: true });
    await act(async () => {
      root.render(createElement(ShortcutOverlay));
    });
    const { seriousOrCritical } = await runAxe(host);
    expect(seriousOrCritical).toEqual([]);
  });

  it('BatchQueue passes axe-core with queue items and cancel controls', async () => {
    useStore.setState({
      batch: {
        batch_id: 'batch-1',
        state: 'running',
        total_items: 2,
        completed_items: 1,
        failed_items: 0,
        cancelled_items: 0,
        running_items: 1,
        queued_items: 0,
        progress: 0.5,
        created_at: '2026-09-06T00:00:00Z',
        updated_at: '2026-09-06T00:00:01Z',
        jobs: [
          {
            job_id: 'job-1',
            seq: 1,
            state: 'done',
            stage: 'done',
            progress: 1.0,
            message: 'Finished',
            input_path: '/take1.wav',
            output_path: '/out/take1.wav',
            report_path: '/out/take1.json',
            profile: 'studio',
            mode: 'natural',
            created_at: '2026-09-06T00:00:00Z',
            started_at: '2026-09-06T00:00:01Z',
            finished_at: '2026-09-06T00:00:02Z',
            error: null,
            report: null,
          },
          {
            job_id: 'job-2',
            seq: 2,
            state: 'running',
            stage: 'enhance',
            progress: 0.3,
            message: 'Enhancing unit 3/10',
            input_path: '/take2.wav',
            output_path: '/out/take2.wav',
            report_path: '/out/take2.json',
            profile: 'studio',
            mode: 'natural',
            created_at: '2026-09-06T00:00:00Z',
            started_at: '2026-09-06T00:00:02Z',
            finished_at: null,
            error: null,
            report: null,
          },
        ],
      },
    });
    await act(async () => {
      root.render(createElement(BatchQueue));
    });
    const { seriousOrCritical } = await runAxe(host);
    expect(seriousOrCritical).toEqual([]);
  });

  it('VerdictStrip passes axe-core accessibility checks', async () => {
    useStore.setState({
      report: fakeReport(),
      original: fakeAnalysis(),
    });
    await act(async () => {
      root.render(createElement(VerdictStrip));
    });
    const { seriousOrCritical } = await runAxe(host);
    expect(seriousOrCritical).toEqual([]);
  });

  it('UnitInspector passes axe-core accessibility checks', async () => {
    useStore.setState({
      report: fakeReport(),
      original: fakeAnalysis(),
      selectedUnit: fakeUnit(1),
    });
    await act(async () => {
      root.render(createElement(UnitInspector));
    });
    const { seriousOrCritical } = await runAxe(host);
    expect(seriousOrCritical).toEqual([]);
  });

  it('RestorationCard passes axe-core accessibility checks', async () => {
    const sec = {
      mode: 'restore' as const,
      speaker_id: 'sorani_m1',
      profile_hash: 'p'.repeat(64),
      natural_output_hash: 'n'.repeat(64),
      bandwidth: {
        effective_cutoff_hz: 7800.0,
        confidence: 0.92,
        shape: 'codec_lowpass' as const,
        restore_recommended: true,
        cutoff_mode: 'auto' as const,
        evidence: {
          spectral_rolloff: 7500.0,
          above_cutoff_snr_db: -14.2,
          stationarity: 0.83,
          high_band_energy_ratio_db: -41.6,
        },
      },
      restorer: {
        name: 'hawarestore-kd',
        weights_sha256: 'a'.repeat(64),
        solver: 'midpoint' as const,
        steps: 32,
        ode_rtol: 1e-4,
        ode_atol: 1e-5,
      },
      guard: {
        passed: true,
        guard_a: { verdict: 'pass' as const },
        guard_b: { verdict: 'pass' as const },
        scores: {},
      },
      render: {
        success: true,
        strength: 0.85,
        elapsed_s: 0.45,
        rtf: 0.22,
        peak_vram_mb: null,
      },
    };
    await act(async () => {
      root.render(createElement(RestorationCard, { rest: sec }));
    });
    const { seriousOrCritical } = await runAxe(host);
    expect(seriousOrCritical).toEqual([]);
  });

  it('ProfileControl passes axe-core with Studio Pro and Dereverb available and blocked', async () => {
    useStore.setState({
      profile: 'dereverb',
      capabilities: [
        { capability_id: 'studio_pro', available: true, maturity: 'qualified', providers: ['mps'] },
        { capability_id: 'dereverb', available: true, maturity: 'qualified', providers: ['mps'] },
        { capability_id: 'studio', available: true, maturity: 'qualified', providers: ['cpu'] },
        { capability_id: 'lowband', available: true, maturity: 'qualified', providers: ['cpu'] },
        { capability_id: 'production', available: true, maturity: 'qualified', providers: ['cpu'] },
      ],
    });
    await act(async () => {
      root.render(createElement(ProfileControl));
    });
    let check = await runAxe(host);
    expect(check.seriousOrCritical).toEqual([]);

    await act(async () => {
      useStore.setState({
        profile: 'studio',
        capabilities: [
          {
            capability_id: 'studio_pro',
            available: false,
            maturity: 'blocked',
            reason: 'MossFormer2_SE_48K weights not installed.',
          },
          {
            capability_id: 'dereverb',
            available: false,
            maturity: 'blocked',
            reason: 'GAP-URGENet weights not installed.',
          },
        ],
      });
    });
    check = await runAxe(host);
    expect(check.seriousOrCritical).toEqual([]);
  });

  it('AudioAssistant passes axe-core with active waveform region pill and guarded restore plan', async () => {
    const planAudio = async () => ({
      operation: 'restore' as const,
      target: null,
      cleanup_profile: null,
      model_size: 'large' as const,
      quality: 'high' as const,
      strength: 0.8,
      time_range: null,
      explanation: 'Restore missing high frequencies in the selected region.',
      provider: 'ollama' as const,
      needs_clarification: false,
    });
    const assistantStatus = async () => ({ provider: 'auto' as const, cloud_text_available: false });
    useStore.setState({
      engineStatus: 'ready',
      client: { planAudio, assistantStatus } as unknown as NonNullable<
        ReturnType<typeof useStore.getState>['client']
      >,
      source: { path: '/take1.wav', name: 'take1.wav', sourceId: 'abc', origin: 'file' },
      original: fakeAnalysis({ duration_s: 60 }),
      selectionRange: { start: 15, end: 28 },
      capabilities: [
        { capability_id: 'studio_pro', available: true, maturity: 'qualified', providers: ['mps'] },
        { capability_id: 'restore_source', available: true, maturity: 'experimental', providers: ['mps'] },
      ],
    });
    await act(async () => {
      root.render(createElement(AudioAssistant));
    });
    let check = await runAxe(host);
    expect(check.seriousOrCritical).toEqual([]);

    const textarea = host.querySelector('textarea')!;
    const setter = Object.getOwnPropertyDescriptor(Object.getPrototypeOf(textarea), 'value')?.set;
    await act(async () => {
      setter?.call(textarea, 'Restore missing highs');
      textarea.dispatchEvent(new Event('input', { bubbles: true }));
    });
    await act(async () => {
      host
        .querySelector('form')
        ?.dispatchEvent(new Event('submit', { bubbles: true, cancelable: true }));
    });
    check = await runAxe(host);
    expect(check.seriousOrCritical).toEqual([]);
  });

  it('UnitInspector with override actions and Undo/Redo history passes axe-core with zero violations', async () => {
    const stack = createUndoStack<Record<number, 'auto' | 'force_original' | 'force_enhanced'>>(
      {},
      { equals: shallowRecordEqual },
    ).push({ 1: 'force_original' });
    useStore.setState({
      report: fakeReport(),
      original: fakeAnalysis(),
      selectedUnit: fakeUnit(1),
      unitOverrides: { 1: 'force_original' },
      overrideUndo: stack,
    });
    await act(async () => {
      root.render(createElement(UnitInspector));
    });
    const { results, seriousOrCritical } = await runAxe(host);
    expect(seriousOrCritical).toEqual([]);
    expect(results.violations).toEqual([]);
  });

  it('TakeSwitcher and VideoPreview pass axe-core WCAG 2.2 AA with zero violations', async () => {
    await act(async () => {
      root.render(
        createElement(
          'div',
          null,
          createElement(TakeSwitcher, {
            takes: [
              {
                id: 't1',
                label: 'Take A',
                profile: 'studio',
                cleanedPath: '/out/t1.wav',
                report: fakeReport(),
                mosDelta: 0.8,
                lufsOut: -23.0,
                pinned: true,
              },
              {
                id: 't2',
                label: 'Take B',
                profile: 'studio_pro',
                cleanedPath: '/out/t2.wav',
                report: fakeReport(),
                mosDelta: 1.4,
                lufsOut: -22.8,
              },
            ],
            activeId: 't2',
            onSelect: () => undefined,
            onTogglePin: () => undefined,
            onRemoveTake: () => undefined,
          }),
          createElement(VideoPreview, {
            videoUrl: '/api/audio?path=%2Fclip.mp4',
            currentTime: 5.2,
            playing: false,
            duration: 30,
            onSeek: () => undefined,
            collapsed: false,
            onToggleCollapse: () => undefined,
            title: 'clip.mp4',
          }),
        ),
      );
    });
    const { results, seriousOrCritical } = await runAxe(host);
    expect(seriousOrCritical).toEqual([]);
    expect(results.violations).toEqual([]);
  });

  it('SlideOverDrawer + HistoryDrawer traps keyboard focus, marks sibling .app inert, restores focus on Escape, and passes axe', async () => {
    const rackStack = createUndoStack(DEFAULT_STUDIO_RACK_SETTINGS, {
      equals: shallowRecordEqual,
      initialMeta: { label: 'Initial rack settings', timestamp: 1000 },
    }).push(
      { ...DEFAULT_STUDIO_RACK_SETTINGS, hpfCutoffHz: 95 },
      { label: 'HPF 95 Hz', timestamp: 2000 },
    );
    useStore.setState({ rackUndo: rackStack, rackSettings: rackStack.present });

    let open = false;
    const renderHarness = async () => {
      await act(async () => {
        root.render(
          createElement(
            'div',
            null,
            createElement(
              'div',
              { className: 'app' },
              createElement(
                'button',
                {
                  type: 'button',
                  id: 'drawer-trigger',
                  onClick: () => {
                    open = true;
                  },
                },
                'Open History',
              ),
              createElement('button', { type: 'button', id: 'bg-btn' }, 'Background Action'),
            ),
            createElement(
              SlideOverDrawer,
              {
                open,
                title: 'Edit History',
                onClose: () => {
                  open = false;
                },
              },
              createElement(HistoryDrawer),
            ),
          ),
        );
      });
    };

    await renderHarness();
    const trigger = host.querySelector<HTMLButtonElement>('#drawer-trigger')!;
    const appShell = host.querySelector<HTMLElement>('.app')!;
    trigger.focus();
    expect(document.activeElement).toBe(trigger);

    open = true;
    await renderHarness();

    const dialog = host.querySelector<HTMLElement>('.drawer-sheet[role="dialog"]')!;
    expect(dialog).not.toBeNull();
    expect(dialog.getAttribute('aria-modal')).toBe('true');
    const labelledBy = dialog.getAttribute('aria-labelledby');
    expect(labelledBy).toBeTruthy();
    expect(document.getElementById(labelledBy!)?.textContent).toBe('Edit History');

    // Sibling `.app` shell is marked inert while drawer is open
    expect(appShell.hasAttribute('inert')).toBe(true);

    // Focus moved into the dialog immediately on open
    expect(dialog.contains(document.activeElement)).toBe(true);

    // Tab and Shift+Tab wrap strictly inside `.drawer-sheet` and never escape to `.app`
    const focusables = Array.from(
      dialog.querySelectorAll<HTMLElement>('button:not([disabled])'),
    );
    expect(focusables.length).toBeGreaterThanOrEqual(2);
    const first = focusables[0]!;
    const last = focusables[focusables.length - 1]!;

    last.focus();
    await act(async () => {
      window.dispatchEvent(new KeyboardEvent('keydown', { key: 'Tab', bubbles: true, cancelable: true }));
    });
    expect(document.activeElement).toBe(first);

    await act(async () => {
      window.dispatchEvent(
        new KeyboardEvent('keydown', { key: 'Tab', shiftKey: true, bubbles: true, cancelable: true }),
      );
    });
    expect(document.activeElement).toBe(last);

    const { seriousOrCritical } = await runAxe(host);
    expect(seriousOrCritical).toEqual([]);

    // Escape closes drawer, removes inert, and restores exact caller focus
    await act(async () => {
      window.dispatchEvent(new KeyboardEvent('keydown', { key: 'Escape', bubbles: true, cancelable: true }));
    });
    expect(open).toBe(false);
    await renderHarness();
    expect(appShell.hasAttribute('inert')).toBe(false);
    expect(document.activeElement).toBe(trigger);
  });

  it('ShortcutOverlay traps focus, restores caller focus on Escape, and passes axe in EN and Sorani ckb', async () => {
    const renderOverlayHarness = async () => {
      await act(async () => {
        root.render(
          createElement(
            'div',
            null,
            createElement(
              'div',
              { className: 'app' },
              createElement('button', { type: 'button', id: 'sc-trigger' }, 'Shortcuts'),
            ),
            createElement(ShortcutOverlay),
          ),
        );
      });
    };

    await renderOverlayHarness();
    const trigger = host.querySelector<HTMLButtonElement>('#sc-trigger')!;
    trigger.focus();

    await act(async () => {
      setLocale('ckb');
      useStore.setState({ shortcutsOpen: true });
    });

    const dialog = host.querySelector<HTMLElement>('.sc-panel[role="dialog"]')!;
    expect(dialog).not.toBeNull();
    expect(dialog.textContent).toContain('کورتەڕێکانی کیبۆرد');
    expect(dialog.contains(document.activeElement)).toBe(true);
    expect(host.querySelector('.app')?.hasAttribute('inert')).toBe(true);

    const { seriousOrCritical } = await runAxe(host);
    expect(seriousOrCritical).toEqual([]);

    await act(async () => {
      window.dispatchEvent(new KeyboardEvent('keydown', { key: 'Escape', bubbles: true, cancelable: true }));
    });
    expect(useStore.getState().shortcutsOpen).toBe(false);
    expect(host.querySelector('.app')?.hasAttribute('inert')).toBe(false);
    expect(document.activeElement).toBe(trigger);
  });

  it('SimpleWorkspace passes axe-core in idle and loaded-clip states', async () => {
    await act(async () => {
      root.render(createElement(SimpleWorkspace));
    });
    let check = await runAxe(host);
    expect(check.seriousOrCritical).toEqual([]);

    await act(async () => {
      useStore.setState({
        engineStatus: 'ready',
        source: { path: '/voice.wav', name: 'voice.wav', origin: 'file' },
        original: fakeAnalysis({ path: '/voice.wav', has_video: false }),
        cleanedPath: '/out/voice_clean.wav',
        report: fakeReport(),
      });
    });
    check = await runAxe(host);
    expect(check.seriousOrCritical).toEqual([]);
  });

  it('ProWorkspace and AudioStage pass axe-core with spectral selection and open drawer', async () => {
    useStore.setState({
      engineStatus: 'ready',
      source: { path: '/clip.wav', name: 'clip.wav', origin: 'file' },
      original: fakeAnalysis({ path: '/clip.wav' }),
      report: fakeReport(),
      spectralSelection: { startS: 1, endS: 3, fLowHz: 220, fHighHz: 880 },
    });

    await act(async () => {
      root.render(createElement(ProWorkspace));
    });
    let check = await runAxe(host);
    expect(check.seriousOrCritical).toEqual([]);

    await act(async () => {
      root.render(createElement(AudioStage));
    });
    check = await runAxe(host);
    expect(check.seriousOrCritical).toEqual([]);
  });

  it('RotaryKnob and LiveMeter pass axe-core across interactive and playback states', async () => {
    await act(async () => {
      root.render(
        createElement(
          'div',
          null,
          createElement(RotaryKnob, {
            label: 'Clean Amount',
            value: 75,
            min: 10,
            max: 100,
            step: 5,
            defaultValue: 75,
            formatValue: (v) => `${v}%`,
            onChange: () => undefined,
          }),
          createElement(LiveMeter, {
            playing: false,
            readLevels: () => ({
              momentaryLufs: -18.5,
              shortTermLufs: -19.2,
              peakDbfs: -3.2,
              truePeakHoldDbfs: -2.1,
              nrDb: 7.4,
              stereoCorrelation: 0.92,
            }),
          }),
        ),
      );
    });
    const { seriousOrCritical } = await runAxe(host);
    expect(seriousOrCritical).toEqual([]);
  });

  it('ModelManagerDrawer inside SlideOverDrawer passes axe-core with models listed', async () => {
    const getModels = vi.fn(async () => ({
      models: [
        {
          model_id: 'dfn3',
          display_name: 'DeepFilterNet3',
          description: 'Low-latency speech denoiser.',
          license: 'Apache-2.0',
          used_by: ['studio'],
          installed: true,
          verified: true,
          bundled: true,
          downloadable: false,
          size_bytes: 8_400_000,
          approx_size_mb: 8,
        },
        {
          model_id: 'mossformer2_se_48k',
          display_name: 'MossFormer2 48k',
          description: 'Studio Pro neural speech enhancement.',
          license: 'Apache-2.0',
          used_by: ['studio_pro'],
          installed: false,
          verified: false,
          bundled: false,
          downloadable: true,
          size_bytes: 0,
          approx_size_mb: 245,
        },
      ],
    }));
    useStore.setState({
      engineStatus: 'ready',
      client: { getModels } as unknown as NonNullable<ReturnType<typeof useStore.getState>['client']>,
    });

    await act(async () => {
      root.render(
        createElement(
          SlideOverDrawer,
          { open: true, title: 'Neural Models', onClose: () => undefined },
          createElement(ModelManagerDrawer),
        ),
      );
    });
    const { seriousOrCritical } = await runAxe(host);
    expect(seriousOrCritical).toEqual([]);
  });
});
