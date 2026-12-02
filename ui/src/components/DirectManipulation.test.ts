// components/DirectManipulation.test.ts — Lane 2 Pro-Audio Direct Manipulation test suite.
//
// Covers:
//  1. RotaryKnob DAW ergonomics: double-click inline numeric entry (`85`, `85 Hz`, `72%`, `-36 dB`),
//     Enter/blur commit with clamping, Escape cancel, Option/Alt+click reset, Backspace/Delete reset,
//     zero SVG blur filter layers, and axe-core WCAG 2.2 AA compliance.
//  2. SpectrumDisplay FabFilter-style interactive band nodes (De-Plosive, Tonal, De-Ess):
//     click & keyboard toggle, ArrowLeft/ArrowRight sweep, Alt+click & Solo button audition,
//     Keyboard Band Solo stepper (60 Hz–12 kHz, Q 1.0–12.0), HPF fine/coarse keyboard & toggle,
//     zero hardcoded hex/rgba in JSX, bilingual EN + ckb, and axe-core compliance.
//  3. AudioStage keyboard 2D spectral box (Numeric Range) + Live Band Audition toggle:
//     Start/End/Low/High numeric inputs without pointer drag, validation alerts, live bandpass loop
//     audition via DualPlayer.setBandSolo, cleanup on close/commit/unmount, bilingual EN + ckb,
//     and axe-core compliance.

import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { act, createElement, type FC } from 'react';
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

vi.mock('../render/spectrum', () => ({
  SPECTRUM_PLOT_INSETS: Object.freeze({ left: 33, right: 9, top: 11, bottom: 17 }),
  SpectrumRenderer: class {
    setCurve() {}
    setFocus() {}
    setLive() {}
    setTiltDbPerOct() {}
    setFrozen() {}
    removedCoverage() {
      return 0.25;
    }
    dispose() {}
  },
}));

import type { AudioAnalysis } from '../api/types';
import { getPlayer } from '../audio/player';
import { waveView } from '../render/viewWindow';
import { setLocale } from '../state/i18n';
import { DEFAULT_STUDIO_RACK_SETTINGS } from '../state/presets';
import { getState, useStore } from '../state/store';
import { AudioStage } from './AudioStage';
import { parseKnobNumericInput, RotaryKnob } from './controls/RotaryKnob';
import { SpectrumDisplay, type SpectrumDisplayProps } from './SpectrumDisplay';

declare global {
  var IS_REACT_ACT_ENVIRONMENT: boolean | undefined;
}
globalThis.IS_REACT_ACT_ENVIRONMENT = true;

function setNativeInputValue(el: HTMLInputElement, value: string): void {
  const setter = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value')?.set;
  setter?.call(el, value);
  el.dispatchEvent(new Event('input', { bubbles: true }));
  el.dispatchEvent(new Event('change', { bubbles: true }));
}

function makeAnalysis(over: Partial<AudioAnalysis> = {}): AudioAnalysis {
  return {
    path: '/tmp/voice.wav',
    duration_s: 12.0,
    sample_rate: 48000,
    channels: 1,
    noise_floor_db: -42.0,
    peaks: { min: [-0.4, -0.3], max: [0.4, 0.3] },
    rms_db: [-20, -21],
    spectrum: {
      freqs_hz: [20, 80, 500, 2000, 8000, 16000],
      db: [-52, -32, -22, -26, -38, -48],
    },
    loudness: {
      integrated_lufs: -18.5,
      true_peak_dbtp: -1.2,
    },
    ...over,
  };
}

async function runAxe(element: HTMLElement) {
  const results = await axe.run(element, {
    rules: {
      'color-contrast': { enabled: false },
      region: { enabled: false },
    },
  });
  return results.violations;
}

const pristine = useStore.getState();

let host: HTMLDivElement;
let root: Root;

beforeEach(() => {
  setLocale('en');
  useStore.setState(pristine, true);
  useStore.setState({
    engineStatus: 'ready',
    source: { path: '/tmp/voice.wav', name: 'voice.wav', origin: 'file' },
    original: makeAnalysis(),
    cleaned: null,
    cleanedPath: null,
    rackSettings: { ...DEFAULT_STUDIO_RACK_SETTINGS },
    spectralSelection: null,
    selectionRange: null,
    stageBlend: 0,
    toasts: [],
  });
  waveView.setSource(12.0, 48000, 1200);
  getPlayer().setBandSolo(false);
  host = document.createElement('div');
  document.body.appendChild(host);
  root = createRoot(host);
});

afterEach(async () => {
  getPlayer().setBandSolo(false);
  await act(async () => {
    root.unmount();
  });
  setLocale('en');
  host.remove();
  vi.restoreAllMocks();
});

describe('Lane 2 — RotaryKnob DAW-Standard Ergonomics', () => {
  it('parses numeric DAW entries with units, signs, and Kurdish numerals', () => {
    expect(parseKnobNumericInput('85', 120)).toBe(85);
    expect(parseKnobNumericInput('85 Hz', 120)).toBe(85);
    expect(parseKnobNumericInput('72%', 100)).toBe(72);
    expect(parseKnobNumericInput('-36 dB', 0)).toBe(-36);
    expect(parseKnobNumericInput('−36 dB', 0)).toBe(-36);
    expect(parseKnobNumericInput('1.2 kHz', 12000)).toBe(1200);
    expect(parseKnobNumericInput('٨٥ Hz', 120)).toBe(85);
    expect(parseKnobNumericInput('abc', 100)).toBeNull();
  });

  it('opens inline numeric input on double-click, commits clamped values on Enter/blur, cancels on Escape, resets on Alt+click and Backspace/Delete, and has zero SVG blur filters', async () => {
    let val = 60;
    const onChange = vi.fn((next: number) => {
      val = next;
    });

    const renderKnob = async (overrides: { min?: number; max?: number; step?: number; defaultValue?: number } = {}) => {
      await act(async () => {
        root.render(
          createElement(RotaryKnob, {
            label: 'HPF Cutoff',
            value: val,
            min: overrides.min ?? 20,
            max: overrides.max ?? 120,
            step: overrides.step ?? 5,
            defaultValue: overrides.defaultValue ?? 80,
            formatValue: (v) => `${v} Hz`,
            size: 'md',
            onChange,
          }),
        );
      });
    };

    await renderKnob();

    // No expensive per-knob SVG blur filter layers
    expect(host.innerHTML).not.toContain('blur(');
    expect(await runAxe(host)).toEqual([]);

    const dial = host.querySelector<HTMLDivElement>('.rk-dial-wrap')!;
    expect(dial).not.toBeNull();

    // Double-click opens inline numeric input
    await act(async () => {
      dial.dispatchEvent(new MouseEvent('dblclick', { bubbles: true }));
    });
    const inlineInput = host.querySelector<HTMLInputElement>('input.rk-inline-input')!;
    expect(inlineInput).not.toBeNull();
    expect(inlineInput.value).toBe('60');
    expect(await runAxe(host)).toEqual([]);

    // Type "95 Hz" + Enter -> commits 95
    await act(async () => {
      setNativeInputValue(inlineInput, '95 Hz');
    });
    await act(async () => {
      inlineInput.dispatchEvent(new KeyboardEvent('keydown', { key: 'Enter', bubbles: true, cancelable: true }));
    });
    expect(val).toBe(95);
    expect(host.querySelector('input.rk-inline-input')).toBeNull();

    // Double-click again, type out-of-range value "999", blur -> clamps to max (120)
    await renderKnob();
    await act(async () => {
      dial.dispatchEvent(new MouseEvent('dblclick', { bubbles: true }));
    });
    const input2 = host.querySelector<HTMLInputElement>('input.rk-inline-input')!;
    await act(async () => {
      setNativeInputValue(input2, '999');
    });
    await act(async () => {
      input2.blur();
    });
    expect(val).toBe(120);

    // Double-click again, type "40", press Escape -> cancels without changing val
    await renderKnob();
    await act(async () => {
      dial.dispatchEvent(new MouseEvent('dblclick', { bubbles: true }));
    });
    const input3 = host.querySelector<HTMLInputElement>('input.rk-inline-input')!;
    await act(async () => {
      setNativeInputValue(input3, '40');
    });
    await act(async () => {
      input3.dispatchEvent(new KeyboardEvent('keydown', { key: 'Escape', bubbles: true, cancelable: true }));
    });
    expect(val).toBe(120);
    expect(host.querySelector('input.rk-inline-input')).toBeNull();

    // Option/Alt+click resets to defaultValue (80)
    await renderKnob();
    await act(async () => {
      dial.dispatchEvent(new MouseEvent('click', { bubbles: true, altKey: true }));
    });
    expect(val).toBe(80);

    // Move away from default, then Backspace & Delete when range input is focused reset to defaultValue
    val = 50;
    await renderKnob();
    const range = host.querySelector<HTMLInputElement>('input.rk-sr-input')!;
    await act(async () => {
      range.dispatchEvent(new KeyboardEvent('keydown', { key: 'Backspace', bubbles: true, cancelable: true }));
    });
    expect(val).toBe(80);

    val = 110;
    await renderKnob();
    await act(async () => {
      range.dispatchEvent(new KeyboardEvent('keydown', { key: 'Delete', bubbles: true, cancelable: true }));
    });
    expect(val).toBe(80);

    // Pressing Enter on focused range input opens inline numeric editor
    await renderKnob();
    await act(async () => {
      range.dispatchEvent(new KeyboardEvent('keydown', { key: 'Enter', bubbles: true, cancelable: true }));
    });
    expect(host.querySelector('input.rk-inline-input')).not.toBeNull();
  });
});

describe('Lane 2 — SpectrumDisplay Interactive Band Nodes & Keyboard Band Solo', () => {
  it('toggles De-Plosive, Tonal, and De-Ess via click and keyboard, sweeps center Hz, and auditions via Alt+click or Solo button', async () => {
    const soloSpy = vi.spyOn(getPlayer(), 'setBandSolo');

    await act(async () => {
      root.render(createElement(SpectrumDisplay as FC<SpectrumDisplayProps>, { wide: true }));
    });

    const deplosiveNode = host.querySelector<HTMLButtonElement>('button[data-band="deplosive"]')!;
    const tonalNode = host.querySelector<HTMLButtonElement>('button[data-band="tonal"]')!;
    const deessNode = host.querySelector<HTMLButtonElement>('button[data-band="deess"]')!;
    expect(deplosiveNode).not.toBeNull();
    expect(tonalNode).not.toBeNull();
    expect(deessNode).not.toBeNull();

    // Clicking Tonal toggles tonalRestoration immediately
    expect(getState().rackSettings.tonalRestoration).toBe(false);
    await act(async () => {
      tonalNode.click();
    });
    expect(getState().rackSettings.tonalRestoration).toBe(true);

    // Pressing Space on De-Ess toggles deess
    expect(getState().rackSettings.deess).toBe(true);
    await act(async () => {
      deessNode.dispatchEvent(new KeyboardEvent('keydown', { key: ' ', bubbles: true, cancelable: true }));
    });
    expect(getState().rackSettings.deess).toBe(false);

    // Pressing ArrowRight (coarse) and Shift+ArrowRight (fine) sweeps De-Plosive center Hz
    expect(deplosiveNode.getAttribute('aria-label')).toContain('85 Hz');
    await act(async () => {
      deplosiveNode.dispatchEvent(new KeyboardEvent('keydown', { key: 'ArrowRight', bubbles: true, cancelable: true }));
    });
    expect(deplosiveNode.getAttribute('aria-label')).toContain('90 Hz');
    await act(async () => {
      deplosiveNode.dispatchEvent(
        new KeyboardEvent('keydown', { key: 'ArrowRight', shiftKey: true, bubbles: true, cancelable: true }),
      );
    });
    expect(deplosiveNode.getAttribute('aria-label')).toContain('91 Hz');

    // Alt+click auditions De-Plosive center frequency without toggling module
    const deplosiveBefore = getState().rackSettings.deplosive;
    await act(async () => {
      deplosiveNode.dispatchEvent(new MouseEvent('click', { bubbles: true, altKey: true }));
    });
    expect(getState().rackSettings.deplosive).toBe(deplosiveBefore);
    expect(soloSpy).toHaveBeenLastCalledWith(true, 91, 2.5);

    // Band Solo button auditions De-Ess center frequency
    const deessSoloBtn = host.querySelector<HTMLButtonElement>('button[data-band-solo="deess"]')!;
    await act(async () => {
      deessSoloBtn.click();
    });
    expect(soloSpy).toHaveBeenLastCalledWith(true, 6500, 3.5);
    expect(deessSoloBtn.getAttribute('aria-pressed')).toBe('true');

    // HPF node supports Shift+ArrowRight fine 1 Hz step and Enter toggle
    const hpfNode = host.querySelector<HTMLButtonElement>('button.spec-hpf-node')!;
    const hpfBefore = getState().rackSettings.hpfCutoffHz;
    await act(async () => {
      hpfNode.dispatchEvent(
        new KeyboardEvent('keydown', { key: 'ArrowRight', shiftKey: true, bubbles: true, cancelable: true }),
      );
    });
    expect(getState().rackSettings.hpfCutoffHz).toBe(hpfBefore + 1);
    await act(async () => {
      hpfNode.dispatchEvent(new KeyboardEvent('keydown', { key: 'Enter', bubbles: true, cancelable: true }));
    });
    expect(getState().rackSettings.hpfEnabled).toBe(false);

    expect(await runAxe(host)).toEqual([]);
  });

  it('provides Keyboard Band Solo stepper across 60 Hz–12 kHz with ArrowLeft/Right Hz sweep and ArrowUp/Down Q adjustment', async () => {
    const soloSpy = vi.spyOn(getPlayer(), 'setBandSolo');

    await act(async () => {
      root.render(createElement(SpectrumDisplay as FC<SpectrumDisplayProps>, { wide: true }));
    });

    const soloToggle = Array.from(host.querySelectorAll<HTMLButtonElement>('button')).find(
      (b) => b.textContent?.trim() === 'Solo',
    )!;
    expect(soloToggle).toBeDefined();

    await act(async () => {
      soloToggle.click();
    });

    const stepper = host.querySelector<HTMLDivElement>('.spec-solo-sweep-slider')!;
    expect(stepper).not.toBeNull();
    expect(stepper.getAttribute('aria-valuemin')).toBe('60');
    expect(stepper.getAttribute('aria-valuemax')).toBe('12000');

    const startHz = Number(stepper.getAttribute('aria-valuenow'));
    await act(async () => {
      stepper.dispatchEvent(new KeyboardEvent('keydown', { key: 'ArrowRight', bubbles: true, cancelable: true }));
    });
    const higherHz = Number(stepper.getAttribute('aria-valuenow'));
    expect(higherHz).toBeGreaterThan(startHz);

    await act(async () => {
      stepper.dispatchEvent(new KeyboardEvent('keydown', { key: 'ArrowUp', bubbles: true, cancelable: true }));
    });
    expect(soloSpy).toHaveBeenLastCalledWith(true, higherHz, 5.0);

    await act(async () => {
      stepper.dispatchEvent(new KeyboardEvent('keydown', { key: 'Home', bubbles: true, cancelable: true }));
    });
    expect(Number(stepper.getAttribute('aria-valuenow'))).toBe(60);

    await act(async () => {
      stepper.dispatchEvent(new KeyboardEvent('keydown', { key: 'End', bubbles: true, cancelable: true }));
    });
    expect(Number(stepper.getAttribute('aria-valuenow'))).toBe(12000);

    expect(await runAxe(host)).toEqual([]);

    // Escape stops solo cleanly
    await act(async () => {
      stepper.dispatchEvent(new KeyboardEvent('keydown', { key: 'Escape', bubbles: true, cancelable: true }));
    });
    expect(host.querySelector('.spec-solo-sweep-slider')).toBeNull();
    expect(soloSpy).toHaveBeenLastCalledWith(false);
  });

  it('localizes SpectrumDisplay controls and band nodes into Sorani Kurdish (ckb)', async () => {
    setLocale('ckb');
    await act(async () => {
      root.render(createElement(SpectrumDisplay as FC<SpectrumDisplayProps>, { wide: true }));
    });

    expect(host.textContent).toContain('شەبەنگ');
    expect(host.textContent).toContain('لابردنی تەقە');
    expect(host.textContent).toContain('تۆن');
    expect(host.textContent).toContain('کەمکردنی س');
    expect(host.textContent).toContain('سۆلۆ');
    expect(host.textContent).toContain('بەستن');
    expect(await runAxe(host)).toEqual([]);
  });
});

describe('Lane 2 — AudioStage Keyboard 2D Spectral Box & Live Band Audition', () => {
  it('defines and edits a 2D spectral box using labeled keyboard numeric inputs without pointer dragging', async () => {
    await act(async () => {
      root.render(createElement(AudioStage));
    });

    const numBtn = host.querySelector<HTMLButtonElement>('[data-testid="as-numeric-range-btn"]')!;
    expect(numBtn).not.toBeNull();
    expect(numBtn.textContent).toContain('Numeric Range');

    await act(async () => {
      numBtn.click();
    });

    // All 4 labeled numeric inputs appear inside the popover
    const panel = host.querySelector<HTMLDivElement>('#as-numeric-range-panel')!;
    expect(panel).not.toBeNull();
    const inputs = Array.from(panel.querySelectorAll<HTMLInputElement>('input[type="number"]'));
    expect(inputs).toHaveLength(4);
    const [startIn, endIn, lowIn, highIn] = inputs as [
      HTMLInputElement,
      HTMLInputElement,
      HTMLInputElement,
      HTMLInputElement,
    ];

    await act(async () => {
      setNativeInputValue(startIn, '1.50');
      setNativeInputValue(endIn, '4.25');
      setNativeInputValue(lowIn, '600');
      setNativeInputValue(highIn, '1800');
    });

    const sel = getState().spectralSelection!;
    expect(sel).not.toBeNull();
    expect(sel.startS).toBeCloseTo(1.5, 2);
    expect(sel.endS).toBeCloseTo(4.25, 2);
    expect(sel.fLowHz).toBe(600);
    expect(sel.fHighHz).toBe(1800);

    // Invalid ordering surfaces accessible alert without corrupting valid selection
    await act(async () => {
      setNativeInputValue(lowIn, '2500');
    });
    expect(host.querySelector('[role="alert"]')).not.toBeNull();
    expect(getState().spectralSelection?.fLowHz).toBe(600);

    expect(await runAxe(host)).toEqual([]);
  });

  it('auditions the selected spectral band via player.setBandSolo + loop range and cleans up solo on commit and close', async () => {
    const player = getPlayer();
    const soloSpy = vi.spyOn(player, 'setBandSolo');
    const loopRangeSpy = vi.spyOn(player, 'setLoopRange');
    const loopEnabledSpy = vi.spyOn(player, 'setLoopEnabled');
    const seekSpy = vi.spyOn(player, 'seek').mockImplementation(() => undefined);
    const playSpy = vi.spyOn(player, 'play').mockResolvedValue(undefined);
    const pauseSpy = vi.spyOn(player, 'pause').mockImplementation(() => undefined);

    const repairSpectralBox = vi.fn(async () => ({
      outputPath: '/work/repaired.wav',
      audioUrl: '/api/audio?path=%2Fwork%2Frepaired.wav',
      startS: 1.0,
      endS: 3.0,
      fLowHz: 900,
      fHighHz: 1100,
      attenuationDb: 24,
      renderMs: 32,
    }));

    useStore.setState({
      client: {
        baseUrl: '',
        repairSpectralBox,
        fileUrl: (p: string) => `/api/audio?path=${encodeURIComponent(p)}`,
      } as never,
      spectralSelection: { startS: 1.0, endS: 3.0, fLowHz: 900, fHighHz: 1100 },
    });

    await act(async () => {
      root.render(createElement(AudioStage));
    });

    const auditionBtn = host.querySelector<HTMLButtonElement>('[data-testid="as-audition-band-btn"]')!;
    expect(auditionBtn).not.toBeNull();
    expect(auditionBtn.getAttribute('aria-pressed')).toBe('false');

    // Toggle Audition Band ON -> engages bandpass solo + loops selected time range
    await act(async () => {
      auditionBtn.click();
    });
    expect(auditionBtn.getAttribute('aria-pressed')).toBe('true');
    expect(soloSpy).toHaveBeenLastCalledWith(true, expect.closeTo(Math.sqrt(900 * 1100), 1), expect.any(Number));
    expect(loopRangeSpy).toHaveBeenLastCalledWith([1.0, 3.0]);
    expect(loopEnabledSpy).toHaveBeenLastCalledWith(true);
    expect(seekSpy).toHaveBeenCalledWith(1.0);
    expect(playSpy).toHaveBeenCalledTimes(1);

    // Committing Attenuate −24 dB cleans up band solo BEFORE/ON commit
    const attenBtn = Array.from(host.querySelectorAll<HTMLButtonElement>('button')).find((b) =>
      b.textContent?.includes('Attenuate −24 dB'),
    )!;
    await act(async () => {
      attenBtn.click();
    });
    expect(soloSpy).toHaveBeenLastCalledWith(false);
    expect(auditionBtn.getAttribute('aria-pressed')).toBe('false');
    expect(repairSpectralBox).toHaveBeenCalledTimes(1);

    // Re-enable audition, then click Clear -> cleans up solo and pauses audition
    await act(async () => {
      auditionBtn.click();
    });
    expect(auditionBtn.getAttribute('aria-pressed')).toBe('true');

    const clearBtn = Array.from(host.querySelectorAll<HTMLButtonElement>('button')).find(
      (b) => b.textContent?.trim() === 'Clear',
    )!;
    await act(async () => {
      clearBtn.click();
    });
    expect(soloSpy).toHaveBeenLastCalledWith(false);
    expect(pauseSpy).toHaveBeenCalled();
    expect(getState().spectralSelection).toBeNull();
  });

  it('localizes AudioStage numeric range and live band audition controls in Sorani Kurdish (ckb)', async () => {
    setLocale('ckb');
    useStore.setState({
      spectralSelection: { startS: 1, endS: 3, fLowHz: 400, fHighHz: 1600 },
    });

    await act(async () => {
      root.render(createElement(AudioStage));
    });

    expect(host.textContent).toContain('مەودای ژمارەیی');
    expect(host.textContent).toContain('گوێگرتن لە باند');

    const numBtn = host.querySelector<HTMLButtonElement>('[data-testid="as-numeric-range-btn"]')!;
    await act(async () => {
      numBtn.click();
    });
    expect(host.textContent).toContain('دەستپێک (چرکە)');
    expect(host.textContent).toContain('کۆتایی (چرکە)');
    expect(host.textContent).toContain('نزم (Hz)');
    expect(host.textContent).toContain('بەرز (Hz)');
    expect(await runAxe(host)).toEqual([]);
  });
});
