// components/MeterAndSimple.test.ts — Tests for GPU-composited LiveMeter, tokenized
// Transport & ModelManagerDrawer, Supertone-Clear Simple Studio disclosure ergonomics,
// and AudioWorkletNode + fallback MicTestButton with live input level metering.

import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { act, createElement } from 'react';
import { createRoot, type Root } from 'react-dom/client';
import axe from 'axe-core';

vi.mock('../render/WaveformHost', () => ({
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

import type { AudioAnalysis, ModelStatusV1 } from '../api/types';
import { getPlayer, type LiveMeterLevels } from '../audio/player';
import { setLocale } from '../state/i18n';
import { DEFAULT_STUDIO_RACK_SETTINGS } from '../state/presets';
import { getState, useStore } from '../state/store';
import { AudioHealthCard } from './AudioHealthCard';
import {
  buildMicWorkletModuleSource,
  computePcmLevel,
  MIC_CAPTURE_PROCESSOR_NAME,
  MicTestButton,
} from './controls/MicTestButton';
import { GoalPresets } from './GoalPresets';
import { HeroMacroConsole } from './HeroMacroConsole';
import { LiveMeter } from './LiveMeter';
import { ModelManagerDrawer } from './ModelManagerDrawer';
import { SimpleWorkspace } from './SimpleWorkspace';
import { Transport } from './Transport';

declare global {
  var IS_REACT_ACT_ENVIRONMENT: boolean | undefined;
}
globalThis.IS_REACT_ACT_ENVIRONMENT = true;

const pristine = useStore.getState();

let host: HTMLElement;
let root: Root;

beforeEach(() => {
  window.localStorage.clear();
  setLocale('en');
  useStore.setState(pristine, true);
  host = document.createElement('div');
  document.body.appendChild(host);
  root = createRoot(host);
  const p = getPlayer();
  p.setDeltaMode(false);
  p.setLoopEnabled(false);
  p.setWetDryMix(1);
  p.resetPeakHold();
});

afterEach(async () => {
  vi.useRealTimers();
  vi.unstubAllGlobals();
  await act(async () => {
    root.unmount();
  });
  setLocale('en');
  host.remove();
});

async function runAxe(element: HTMLElement) {
  const results = await axe.run(element, {
    runOnly: {
      type: 'tag',
      values: ['wcag2a', 'wcag2aa', 'wcag21a', 'wcag21aa', 'best-practice'],
    },
    rules: {
      'color-contrast': { enabled: false },
      region: { enabled: false },
    },
  });
  return results.violations.filter((v) => v.impact === 'serious' || v.impact === 'critical');
}

function mockAnalysis(over: Partial<AudioAnalysis> = {}): AudioAnalysis {
  return {
    path: '/clip.wav',
    duration_s: 42.0,
    sample_rate: 48000,
    channels: 1,
    has_video: false,
    peaks: { min: [-0.4], max: [0.4] },
    rms_db: [-21],
    spectrum: { freqs_hz: [80, 1000, 8000], db: [-38, -22, -52] },
    loudness: { integrated_lufs: -27.5, true_peak_dbtp: -0.2 },
    noise_floor_db: -42.0,
    ...over,
  };
}

describe('GPU-Composited LiveMeter (transform-only, zero layout thrash)', () => {
  it('animates momentary, short-term, and stereo correlation exclusively via CSS transform with semantic data-tone/data-state', async () => {
    const rafQueue: FrameRequestCallback[] = [];
    vi.stubGlobal('requestAnimationFrame', (cb: FrameRequestCallback) => {
      rafQueue.push(cb);
      return rafQueue.length;
    });
    vi.stubGlobal('cancelAnimationFrame', vi.fn());

    let levels: LiveMeterLevels = {
      momentaryLufs: -18.0,
      shortTermLufs: -24.0,
      peakDbfs: -4.0,
      truePeakHoldDbfs: -2.0,
      nrDb: 8.5,
      stereoCorrelation: -0.5,
    };

    await act(async () => {
      root.render(createElement(LiveMeter, { playing: true, readLevels: () => levels }));
    });

    // Pump frame 1 (warn peak, negative correlation)
    act(() => {
      rafQueue.shift()?.(100);
    });

    const barM = host.querySelector<HTMLDivElement>('.live-meter-bar-m')!;
    const barS = host.querySelector<HTMLDivElement>('.live-meter-bar-s')!;
    const corrWrap = host.querySelector<HTMLSpanElement>('.live-meter-corr')!;
    const corrFill = host.querySelector<HTMLSpanElement>('.live-meter-corr-fill')!;
    const peakBtn = host.querySelector<HTMLButtonElement>('.live-meter-peak')!;

    // Zero width/left mutations — transform-only GPU composition
    expect(barM.style.width).toBe('');
    expect(barS.style.width).toBe('');
    expect(corrFill.style.width).toBe('');
    expect(corrFill.style.left).toBe('');
    expect(barM.style.transform).toBe('scaleX(0.7000)');
    expect(barS.style.transform).toBe('scaleX(0.6000)');
    expect(corrFill.style.transform).toBe('translateX(25.00%) scaleX(0.2500)');
    expect(barM.dataset.tone).toBe('ok');
    expect(corrFill.dataset.tone).toBe('neg');
    expect(corrWrap.dataset.tone).toBe('neg');
    expect(corrWrap.dataset.visible).toBe('true');
    expect(peakBtn.dataset.state).toBe('warn');

    // Pump frame 2 (clip peak, positive coherent correlation)
    levels = {
      momentaryLufs: -6.0,
      shortTermLufs: -12.0,
      peakDbfs: -0.1,
      truePeakHoldDbfs: -0.1,
      nrDb: 11.2,
      stereoCorrelation: 0.8,
    };
    act(() => {
      rafQueue.shift()?.(200);
    });

    expect(barM.style.transform).toBe('scaleX(0.9000)');
    expect(barM.dataset.tone).toBe('clip');
    expect(corrFill.style.transform).toBe('translateX(50.00%) scaleX(0.4000)');
    expect(corrFill.dataset.tone).toBe('ok');
    expect(peakBtn.dataset.state).toBe('clip');
    expect(peakBtn.textContent).toBe('CLIP');

    expect(await runAxe(host)).toEqual([]);
  });

  it('localizes LiveMeter and Transport labels into Sorani (ckb) with zero inline style blocks', async () => {
    setLocale('ckb');
    useStore.setState({
      original: mockAnalysis(),
      cleaned: mockAnalysis(),
      cleanedPath: '/clean.wav',
      artifacts: { master: true, json: true, txt: true, reason: '' },
      abMode: 'cleaned',
      loudnessMatch: true,
      gainOffsetDb: -1.4,
    });

    await act(async () => {
      root.render(createElement(Transport));
    });

    const meter = host.querySelector<HTMLElement>('.live-meter')!;
    expect(meter.getAttribute('aria-label')).toBe('پێوەری بەرزی و لوتکەی دەنگی ڕاستەوخۆ');
    expect(host.querySelector('input.mix-slider')?.getAttribute('aria-label')).toBe(
      'تێکەڵکردنی پاک و سەرەکی',
    );
    expect(host.querySelector('button.btn-delta')?.textContent).toContain('لابراو');
    expect(host.querySelector('button.btn-loop')?.textContent).toContain('دووبارە');
    expect(await runAxe(host)).toEqual([]);
  });
});

describe('Tokenized ModelManagerDrawer (zero inline styles + EN/ckb)', () => {
  const sampleModels: ModelStatusV1[] = [
    {
      model_id: 'dfn3',
      display_name: 'DeepFilterNet3',
      description: 'Fast studio speech denoiser.',
      license: 'MIT',
      expected_sha256: 'a'.repeat(64),
      approx_size_mb: 18,
      size_bytes: 18 * 1024 * 1024,
      installed: true,
      verified: true,
      downloadable: false,
      bundled: true,
      used_by: ['studio', 'smart_safe'],
    },
    {
      model_id: 'mossformer2',
      display_name: 'MossFormer2 SE 48k',
      description: 'High-fidelity neural speech enhancement.',
      license: 'Apache-2.0',
      expected_sha256: 'b'.repeat(64),
      approx_size_mb: 210,
      size_bytes: 0,
      installed: false,
      verified: false,
      downloadable: true,
      bundled: false,
      used_by: ['studio_pro'],
    },
  ];

  it('renders semantic token classes with zero inline styles and full Sorani localization', async () => {
    const getModels = vi.fn(async () => ({ models: sampleModels }));
    useStore.setState({
      engineStatus: 'ready',
      client: { getModels } as never,
    });

    await act(async () => {
      root.render(createElement(ModelManagerDrawer));
    });
    await act(async () => {
      await Promise.resolve();
    });

    expect(host.querySelectorAll('[style]')).toHaveLength(0);
    expect(host.textContent).toContain('1 of 2 models installed & verified');
    expect(host.querySelector('.mm-badge[data-tone="ok"]')?.textContent).toBe('Installed · Verified');
    expect(host.querySelector('.mm-badge[data-tone="warn"]')?.textContent).toBe(
      'Available to Download',
    );
    expect(await runAxe(host)).toEqual([]);

    // Switch to Sorani Kurdish (ckb) — every visible string translates cleanly
    await act(async () => {
      setLocale('ckb');
    });
    expect(host.textContent).toContain('1 لە 2 مۆدێل دامەزراون و پشتڕاست کراونەتەوە');
    expect(host.textContent).toContain('دامەزراوە · پشتڕاستکراو');
    expect(host.textContent).toContain('بەردەستە بۆ داگرتن');
    expect(host.textContent).toContain('داگرتن و پشتڕاستکردنەوە');
    expect(host.textContent).toContain('ستۆدیۆ پرۆ');
    expect(host.querySelectorAll('[style]')).toHaveLength(0);
    expect(await runAxe(host)).toEqual([]);
  });
});

describe('Supertone-Clear Simple Studio (3-dial hero + collapsible More tuning)', () => {
  it('renders compact 1-line GoalPresets bar and exactly 3 hero dials with More tuning collapsed by default', async () => {
    useStore.setState({
      engineStatus: 'ready',
      source: { path: '/clip.wav', name: 'clip.wav', origin: 'file' },
      original: mockAnalysis(),
      rackSettings: { ...DEFAULT_STUDIO_RACK_SETTINGS },
    });

    await act(async () => {
      root.render(createElement('div', null, createElement(GoalPresets), createElement(HeroMacroConsole)));
    });

    // 1-line compact segmented Goal bar keeps role="group" & aria-pressed
    const goalGroup = host.querySelector<HTMLElement>('.goal-presets.goal-bar[role="group"]');
    expect(goalGroup).not.toBeNull();
    const goalBtns = host.querySelectorAll<HTMLButtonElement>('.goal-card');
    expect(goalBtns).toHaveLength(5);

    // Exactly 3 tactile dials visible upfront: Room Echo, Clean Amount, Voice Polish
    const knobs = host.querySelectorAll('.rotary-knob');
    expect(knobs).toHaveLength(3);

    // Clean Strength dial is unified with Pro Studio: step=5, default=75
    const cleanInput = host.querySelector<HTMLInputElement>(
      '.rotary-knob[data-size="hero"] input.rk-sr-input',
    )!;
    expect(cleanInput).not.toBeNull();
    expect(cleanInput.step).toBe('5');
    expect(cleanInput.value).toBe('75');

    // "More tuning" disclosure starts collapsed — secondary repair pills & Wet/Dry Mix stay hidden
    const moreBtn = host.querySelector<HTMLButtonElement>('button.hc-more-toggle')!;
    expect(moreBtn).not.toBeNull();
    expect(moreBtn.getAttribute('aria-expanded')).toBe('false');
    expect(host.querySelector('.hc-more-pills')).toBeNull();
    expect(host.querySelector('.hc-mix-range')).toBeNull();
    expect(await runAxe(host)).toEqual([]);

    // Expanding "More tuning" reveals all 5 repair pills + Wet/Dry Mix
    await act(async () => {
      moreBtn.click();
    });
    expect(moreBtn.getAttribute('aria-expanded')).toBe('true');
    const repairPills = host.querySelectorAll<HTMLButtonElement>('.hc-more-pills .pill-toggle');
    expect(repairPills).toHaveLength(5);
    const mixRange = host.querySelector<HTMLInputElement>('.hc-mix-range')!;
    expect(mixRange).not.toBeNull();
    expect(mixRange.step).toBe('5');

    // Toggling De-Clip pill updates store rackSettings
    const beforeDeclip = getState().rackSettings.declip;
    const declipBtn = Array.from(repairPills).find((b) => b.textContent?.includes('De-Clip'))!;
    await act(async () => {
      declipBtn.click();
    });
    expect(getState().rackSettings.declip).toBe(!beforeDeclip);
    expect(await runAxe(host)).toEqual([]);
  });

  it('localizes SimpleWorkspace, HeroMacroConsole disclosure, and AudioHealthCard completely in Sorani (ckb)', async () => {
    setLocale('ckb');
    useStore.setState({
      engineStatus: 'ready',
      source: { path: '/clip.wav', name: 'clip.wav', origin: 'file' },
      original: mockAnalysis(),
      rackSettings: { ...DEFAULT_STUDIO_RACK_SETTINGS },
    });

    await act(async () => {
      root.render(createElement(SimpleWorkspace));
    });

    const main = host.querySelector('main.simple-main')!;
    expect(main.getAttribute('aria-label')).toBe('شوێنکاری ستۆدیۆی سادە');
    expect(host.querySelector('.health-card')?.getAttribute('aria-label')).toBe(
      'دەستنیشانکردنی تەندروستی دەنگ',
    );
    const moreBtn = host.querySelector<HTMLButtonElement>('button.hc-more-toggle')!;
    expect(moreBtn.textContent).toContain('ڕێکخستنی زیاتر');
    expect(host.querySelector('.hc-autofix-btn')?.textContent).toBe('چارەسەری خۆکار');

    await act(async () => {
      moreBtn.click();
    });
    expect(host.querySelector('.hc-more-pills')?.getAttribute('aria-label')).toBe(
      'مۆدیولەکانی چاککردنەوەی دەنگ',
    );
    expect(await runAxe(host)).toEqual([]);

    // AudioHealthCard standalone check
    await act(async () => {
      root.render(createElement(AudioHealthCard));
    });
    expect(await runAxe(host)).toEqual([]);
  });
});

describe('MicTestButton — AudioWorkletNode primary capture, live level meter & ScriptProcessorNode fallback', () => {
  it('builds a valid AudioWorklet processor module and computes RMS/peak levels', () => {
    const src = buildMicWorkletModuleSource();
    expect(src).toContain(`registerProcessor('${MIC_CAPTURE_PROCESSOR_NAME}'`);
    expect(src).toContain('this.port.postMessage');

    const silence = computePcmLevel(new Float32Array(128));
    expect(silence.rms).toBe(0);
    expect(silence.peak).toBe(0);

    const loud = computePcmLevel(new Float32Array([0.9, -0.9, 0.9, -0.9]));
    expect(loud.rms).toBeCloseTo(0.9, 3);
    expect(loud.peak).toBeCloseTo(0.9, 3);
    expect(loud.visual).toBe(1);
  });

  it('captures PCM via AudioWorkletNode, drives live GPU input meter, and encodes WAV cleanly', async () => {
    let workletPortOnMessage: ((ev: MessageEvent) => void) | null = null;
    const addModuleSpy = vi.fn(async () => undefined);
    const revokeSpy = vi.fn();
    const createUrlSpy = vi.fn(() => 'blob:mic-worklet-1');
    const stopTrackSpy = vi.fn();
    const workletDisconnectSpy = vi.fn();

    class MockWorkletNode {
      port = {
        set onmessage(fn: ((ev: MessageEvent) => void) | null) {
          workletPortOnMessage = fn;
        },
        get onmessage() {
          return workletPortOnMessage;
        },
        close: vi.fn(),
      };
      connect = vi.fn();
      disconnect = workletDisconnectSpy;
    }

    class MockAudioContext {
      sampleRate = 48000;
      state: AudioContextState = 'running';
      destination = {};
      audioWorklet = { addModule: addModuleSpy };
      createMediaStreamSource = vi.fn(() => ({ connect: vi.fn(), disconnect: vi.fn() }));
      createGain = vi.fn(() => ({ gain: { value: 1 }, connect: vi.fn(), disconnect: vi.fn() }));
      close = vi.fn(async () => undefined);
    }

    const origMedia = navigator.mediaDevices;
    Object.defineProperty(navigator, 'mediaDevices', {
      configurable: true,
      value: {
        getUserMedia: vi.fn(async () => ({
          getTracks: () => [{ stop: stopTrackSpy }],
        })),
      },
    });
    vi.stubGlobal('AudioContext', MockAudioContext);
    vi.stubGlobal('AudioWorkletNode', MockWorkletNode);
    vi.stubGlobal('URL', {
      ...URL,
      createObjectURL: createUrlSpy,
      revokeObjectURL: revokeSpy,
    });

    const recordedFiles: File[] = [];
    try {
      useStore.setState({ engineStatus: 'ready' });
      await act(async () => {
        root.render(
          createElement(MicTestButton, {
            onRecorded: async (file: File) => {
              recordedFiles.push(file);
            },
          }),
        );
      });

      const btn = host.querySelector<HTMLButtonElement>('button.sw-mic-btn')!;
      await act(async () => {
        btn.click();
        await Promise.resolve();
        await Promise.resolve();
      });

      expect(addModuleSpy).toHaveBeenCalledWith('blob:mic-worklet-1');
      expect(revokeSpy).toHaveBeenCalledWith('blob:mic-worklet-1');
      expect(btn.dataset.captureMode).toBe('worklet');
      expect(btn.getAttribute('aria-pressed')).toBe('true');

      // Live input level meter renders inside button during recording
      const meterFill = host.querySelector<HTMLSpanElement>('.sw-mic-meter-fill')!;
      expect(meterFill).not.toBeNull();

      // Emit a loud PCM chunk from AudioWorklet port
      act(() => {
        workletPortOnMessage?.({
          data: {
            pcm: new Float32Array([0.25, -0.5, 0.92, -0.4]),
            rms: 0.56,
            peak: 0.92,
          },
        } as MessageEvent);
      });
      expect(meterFill.style.transform).toBe('scaleX(1.0000)');
      expect(meterFill.dataset.hot).toBe('true');

      // Click again to stop early -> encodes captured 4 samples (44 + 8 = 52 bytes) into WAV
      await act(async () => {
        btn.click();
        await Promise.resolve();
        await Promise.resolve();
      });

      expect(recordedFiles).toHaveLength(1);
      expect(recordedFiles[0]!.name).toBe('mic-test-5s.wav');
      expect(recordedFiles[0]!.size).toBe(44 + 8);
      expect(workletDisconnectSpy).toHaveBeenCalled();
      expect(stopTrackSpy).toHaveBeenCalled();
    } finally {
      Object.defineProperty(navigator, 'mediaDevices', { configurable: true, value: origMedia });
    }
  });

  it('falls back cleanly to ScriptProcessorNode when AudioWorklet is unavailable', async () => {
    let audioProcCb: ((ev: AudioProcessingEvent) => void) | null = null;
    const stopTrackSpy = vi.fn();
    const procDisconnectSpy = vi.fn();

    class LegacyAudioContext {
      sampleRate = 48000;
      state: AudioContextState = 'running';
      destination = {};
      // audioWorklet intentionally omitted to exercise fallback
      createMediaStreamSource = vi.fn(() => ({ connect: vi.fn(), disconnect: vi.fn() }));
      createGain = vi.fn(() => ({ gain: { value: 1 }, connect: vi.fn(), disconnect: vi.fn() }));
      createScriptProcessor = vi.fn(() => ({
        set onaudioprocess(fn: ((ev: AudioProcessingEvent) => void) | null) {
          audioProcCb = fn;
        },
        get onaudioprocess() {
          return audioProcCb;
        },
        connect: vi.fn(),
        disconnect: procDisconnectSpy,
      }));
      close = vi.fn(async () => undefined);
    }

    const origMedia = navigator.mediaDevices;
    Object.defineProperty(navigator, 'mediaDevices', {
      configurable: true,
      value: {
        getUserMedia: vi.fn(async () => ({
          getTracks: () => [{ stop: stopTrackSpy }],
        })),
      },
    });
    vi.stubGlobal('AudioContext', LegacyAudioContext);
    vi.stubGlobal('AudioWorkletNode', undefined);

    const recordedFiles: File[] = [];
    try {
      useStore.setState({ engineStatus: 'ready' });
      await act(async () => {
        root.render(
          createElement(MicTestButton, {
            onRecorded: async (file: File) => {
              recordedFiles.push(file);
            },
          }),
        );
      });

      const btn = host.querySelector<HTMLButtonElement>('button.sw-mic-btn')!;
      await act(async () => {
        btn.click();
        await Promise.resolve();
        await Promise.resolve();
      });

      expect(btn.dataset.captureMode).toBe('fallback');
      const meterFill = host.querySelector<HTMLSpanElement>('.sw-mic-meter-fill')!;
      expect(meterFill).not.toBeNull();

      act(() => {
        audioProcCb?.({
          inputBuffer: {
            getChannelData: () => new Float32Array([0.2, -0.2, 0.2, -0.2, 0.2, -0.2]),
          },
        } as unknown as AudioProcessingEvent);
      });
      expect(meterFill.style.transform).toMatch(/^scaleX\(/);
      expect(meterFill.dataset.hot).toBe('false');

      await act(async () => {
        btn.click();
        await Promise.resolve();
        await Promise.resolve();
      });

      expect(recordedFiles).toHaveLength(1);
      expect(recordedFiles[0]!.size).toBe(44 + 12);
      expect(procDisconnectSpy).toHaveBeenCalled();
      expect(stopTrackSpy).toHaveBeenCalled();
    } finally {
      Object.defineProperty(navigator, 'mediaDevices', { configurable: true, value: origMedia });
    }
  });
});
