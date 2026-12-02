// The keyboard map, on screen (goal box B1). A real dialog: focus moves in on
// open, Tab cannot leave it, Esc or a click outside closes it, background shell
// becomes inert, and focus goes back to whatever the user was on before.

import { useCallback, useRef } from 'react';
import { useModalFocusTrap } from '../hooks/useModalFocusTrap';
import { useI18n } from '../state/i18n';
import { useStore } from '../state/store';
import { IconCancel } from './Icons';

interface Binding {
  keys: string[][];
  what: string;
  /** Shown dimmed when the binding only applies in a particular state. */
  when?: string;
}

interface Group {
  title: string;
  rows: Binding[];
}

const GROUPS_EN: readonly Group[] = [
  {
    title: 'Transport',
    rows: [
      { keys: [['Space']], what: 'Play / pause' },
      { keys: [['A']], what: 'Listen to the ORIGINAL deck' },
      { keys: [['B']], what: 'Listen to the CLEANED deck', when: 'after a run' },
      { keys: [['Hold']], what: 'Hold for Original button — briefly audition Original', when: 'after a run' },
      { keys: [['D']], what: 'Toggle Removed (Δ) audition', when: 'after a run' },
      { keys: [['L']], what: 'Toggle region / clip loop' },
      { keys: [['←'], ['→']], what: 'Seek ∓ 5 seconds' },
      { keys: [['Shift', '←'], ['Shift', '→']], what: 'Seek ∓ 1 second' },
    ],
  },
  {
    title: 'Editing',
    rows: [
      { keys: [['⌘', 'Z'], ['Ctrl', 'Z']], what: 'Undo unit override or rack change' },
      {
        keys: [['⌘', 'Shift', 'Z'], ['Ctrl', 'Shift', 'Z']],
        what: 'Redo unit override or rack change',
      },
    ],
  },
  {
    title: 'Units',
    rows: [
      { keys: [['['], [',']], what: 'Select the previous unit' },
      { keys: [[']'], ['.']], what: 'Select the next unit' },
      { keys: [['Esc']], what: 'Clear the selection', when: 'when idle' },
    ],
  },
  {
    title: 'Job',
    rows: [
      { keys: [['P']], what: 'Instant warm region preview (loop)', when: 'when idle' },
      { keys: [['Shift', 'P']], what: 'Process the loaded clip', when: 'when idle' },
      { keys: [['Esc']], what: 'Cancel the upload', when: 'while uploading' },
      { keys: [['Esc']], what: 'Cancel the analysis', when: 'while analyzing' },
      { keys: [['Esc']], what: 'Cancel the running job', when: 'while running' },
    ],
  },
  {
    title: 'Switches',
    rows: [
      { keys: [['Tab']], what: 'Move to the next control' },
      { keys: [['←'], ['→']], what: 'Change the A/B or profile switch', when: 'switch focused' },
    ],
  },
  {
    title: 'Help & Assistant',
    rows: [
      { keys: [['⌘', 'K'], ['Ctrl', 'K']], what: 'Open / close AI Audio Assistant' },
      { keys: [['?']], what: 'Open this panel' },
      { keys: [['Esc']], what: 'Close this panel or active drawer' },
    ],
  },
  {
    title: 'Waveform · keyboard',
    rows: [
      { keys: [['+'], ['−']], what: 'Zoom in / out about the centre', when: 'display focused' },
      { keys: [['0']], what: 'Fit the whole clip', when: 'display focused' },
      { keys: [['PgUp'], ['PgDn']], what: 'Move one windowful', when: 'display focused' },
      { keys: [['Home'], ['End']], what: 'Jump to the start / the end', when: 'display focused' },
      { keys: [['←'], ['→']], what: 'Scroll the window', when: 'overview focused' },
    ],
  },
  {
    title: 'Waveform · pointer',
    rows: [
      { keys: [['Wheel']], what: 'Zoom about the cursor' },
      { keys: [['Shift', 'Wheel']], what: 'Pan the visible window' },
      { keys: [['Drag', 'ruler']], what: 'Pan the visible window' },
      { keys: [['Double', 'click']], what: 'Fit the whole clip' },
      { keys: [['Click', 'segment']], what: 'Select that unit and seek to it' },
      { keys: [['Shift', 'Drag']], what: 'Select a time range' },
    ],
  },
  {
    title: 'Selection',
    rows: [
      { keys: [['I']], what: 'Set selection in-point', when: 'display focused' },
      { keys: [['O']], what: 'Set selection out-point', when: 'display focused' },
      { keys: [['L']], what: 'Toggle region / clip loop' },
      { keys: [['Esc']], what: 'Clear the selection', when: 'display focused' },
    ],
  },
];

const GROUPS_CKB: readonly Group[] = [
  {
    title: 'لێدان و گواستنەوە',
    rows: [
      { keys: [['Space']], what: 'لێدان / وەستان' },
      { keys: [['A']], what: 'گوێگرتن لە کەناڵی سەرەکی' },
      { keys: [['B']], what: 'گوێگرتن لە کەناڵی پاککراوە', when: 'دوای پاککردنەوە' },
      { keys: [['Hold']], what: 'دوگمەی سەرەکی بگرە — بیستنی خێرای دەنگی سەرەکی', when: 'دوای پاککردنەوە' },
      { keys: [['D']], what: 'گۆڕینی گوێگرتن لە لابراوەکان (Δ)', when: 'دوای پاککردنەوە' },
      { keys: [['L']], what: 'گۆڕینی دووبارەلێدانی ناوچە / کلیپ' },
      { keys: [['←'], ['→']], what: 'گەڕان ∓ ٥ چرکە' },
      { keys: [['Shift', '←'], ['Shift', '→']], what: 'گەڕان ∓ ١ چرکە' },
    ],
  },
  {
    title: 'دەستکاری',
    rows: [
      { keys: [['⌘', 'Z'], ['Ctrl', 'Z']], what: 'گەڕانەوەی بڕیاری یەکە یان گۆڕانکاری ڕاک' },
      {
        keys: [['⌘', 'Shift', 'Z'], ['Ctrl', 'Shift', 'Z']],
        what: 'دووبارەکردنەوەی بڕیاری یەکە یان گۆڕانکاری ڕاک',
      },
    ],
  },
  {
    title: 'یەکەکان',
    rows: [
      { keys: [['['], [',']], what: 'هەڵبژاردنی یەکەی پێشوو' },
      { keys: [[']'], ['.']], what: 'هەڵبژاردنی یەکەی داهاتوو' },
      { keys: [['Esc']], what: 'سڕینەوەی هەڵبژاردن', when: 'کاتێک ئامادەیە' },
    ],
  },
  {
    title: 'کار',
    rows: [
      { keys: [['P']], what: 'پێشبینینی خێرای ناوچە (دووبارە)', when: 'کاتێک ئامادەیە' },
      { keys: [['Shift', 'P']], what: 'پاککردنەوەی کلیپی بارکراو', when: 'کاتێک ئامادەیە' },
      { keys: [['Esc']], what: 'هەڵوەشاندنەوەی بارکردن', when: 'لە کاتی بارکردندا' },
      { keys: [['Esc']], what: 'هەڵوەشاندنەوەی شیکردنەوە', when: 'لە کاتی شیکردنەوەدا' },
      { keys: [['Esc']], what: 'هەڵوەشاندنەوەی کاری بەردەوام', when: 'لە کاتی کارکردندا' },
    ],
  },
  {
    title: 'کۆنتڕۆڵەکان',
    rows: [
      { keys: [['Tab']], what: 'چوون بۆ کۆنتڕۆڵی دواتر' },
      { keys: [['←'], ['→']], what: 'گۆڕینی A/B یان پڕۆفایل', when: 'کۆنتڕۆڵ فۆکس کراوە' },
    ],
  },
  {
    title: 'یارمەتی و یاریدەدەر',
    rows: [
      { keys: [['⌘', 'K'], ['Ctrl', 'K']], what: 'کردنەوە / داخستنی یاریدەدەری دەنگی ژیر' },
      { keys: [['?']], what: 'کردنەوەی ئەم پەنجەرەیە' },
      { keys: [['Esc']], what: 'داخستنی ئەم پەنجەرەیە یان دۆڵابی کراوە' },
    ],
  },
  {
    title: 'شەپۆلی دەنگ · کیبۆرد',
    rows: [
      { keys: [['+'], ['−']], what: 'گەورەکردن / بچووککردنەوە لە ناوەڕاستدا', when: 'شاشە فۆکس کراوە' },
      { keys: [['0']], what: 'پیشاندانی هەموو کلیپەکە', when: 'شاشە فۆکس کراوە' },
      { keys: [['PgUp'], ['PgDn']], what: 'جووڵان بەقەد یەک پەنجەرە', when: 'شاشە فۆکس کراوە' },
      { keys: [['Home'], ['End']], what: 'بازدان بۆ سەرەتا / کۆتایی', when: 'شاشە فۆکس کراوە' },
      { keys: [['←'], ['→']], what: 'خشاندنی پەنجەرەی بینین', when: 'پوختەی شەپۆل فۆکس کراوە' },
    ],
  },
  {
    title: 'شەپۆلی دەنگ · ماوس',
    rows: [
      { keys: [['Wheel']], what: 'گەورەکردن لەسەر نیشاندەر' },
      { keys: [['Shift', 'Wheel']], what: 'خشاندنی پەنجەرەی بینین' },
      { keys: [['Drag', 'ruler']], what: 'خشاندنی پەنجەرەی بینین' },
      { keys: [['Double', 'click']], what: 'پیشاندانی هەموو کلیپەکە' },
      { keys: [['Click', 'segment']], what: 'هەڵبژاردنی ئەو یەکەیە و چوون بۆی' },
      { keys: [['Shift', 'Drag']], what: 'هەڵبژاردنی ماوەیەکی کاتی' },
    ],
  },
  {
    title: 'هەڵبژاردنی ناوچە',
    rows: [
      { keys: [['I']], what: 'دانانی خاڵی دەستپێک', when: 'شاشە فۆکس کراوە' },
      { keys: [['O']], what: 'دانانی خاڵی کۆتایی', when: 'شاشە فۆکس کراوە' },
      { keys: [['L']], what: 'گۆڕینی دووبارەلێدانی ناوچە / کلیپ' },
      { keys: [['Esc']], what: 'سڕینەوەی هەڵبژاردن', when: 'شاشە فۆکس کراوە' },
    ],
  },
];

export function ShortcutOverlay() {
  const { locale } = useI18n();
  const isCkb = locale === 'ckb';
  const host = useStore((s) => s.host);
  const open = useStore((s) => s.shortcutsOpen);
  const setOpen = useStore((s) => s.setShortcutsOpen);

  const hostModeLabel = isCkb
    ? host === 'electron'
      ? 'دۆخی دێسکتۆپ'
      : host === 'resolve'
        ? 'دۆخی ڕیزۆڵڤ'
        : 'دۆخی وێب'
    : host === 'electron'
      ? 'desktop mode'
      : host === 'resolve'
        ? 'resolve mode'
        : 'web mode';

  const scrimRef = useRef<HTMLDivElement | null>(null);
  const dialogRef = useRef<HTMLDivElement | null>(null);
  const closeRef = useRef<HTMLButtonElement | null>(null);

  const handleClose = useCallback(() => {
    setOpen(false);
  }, [setOpen]);

  useModalFocusTrap({
    open,
    containerRef: dialogRef,
    initialFocusRef: closeRef,
    boundaryRef: scrimRef,
    onClose: handleClose,
  });

  if (!open) return null;

  const groups = isCkb ? GROUPS_CKB : GROUPS_EN;

  return (
    <div
      ref={scrimRef}
      className="sc-scrim"
      onMouseDown={(e) => {
        if (e.target === e.currentTarget) setOpen(false);
      }}
    >
      <div
        className="panel sc-panel"
        role="dialog"
        aria-modal="true"
        aria-labelledby="sc-title"
        ref={dialogRef}
        tabIndex={-1}
      >
        <div className="panel-head">
          {/* D1 · the dialog's own title is the h2 between the page's h1 and
              the group headings below, which were otherwise an h1 → h3 jump
              (axe: heading-order). Every heading element in this sheet is
              reset to inherit its type, so nothing about the drawing moves. */}
          <h2 className="panel-title" id="sc-title">
            <span>{isCkb ? 'کورتەڕێکانی کیبۆرد' : 'Keyboard shortcuts'}</span>
            <span className="sub">· {hostModeLabel}</span>
          </h2>
          <button
            type="button"
            className="sc-close"
            onClick={() => setOpen(false)}
            ref={closeRef}
            aria-label={isCkb ? 'داخستنی کورتەڕێکان' : 'Close shortcuts'}
            title={isCkb ? 'داخستن (Esc)' : 'Close (Esc)'}
          >
            <kbd>Esc</kbd>
            <IconCancel size={12} />
          </button>
        </div>
        {/* D1 · at 960x640 this list is taller than the dialog and scrolls,
            and a scrolling region with no focusable content is unreachable
            from the keyboard — axe `scrollable-region-focusable`, serious.
            One tab stop, named, is the whole fix: Tab now alternates between
            the close key and the list, and the list takes the arrow and page
            keys the browser gives any focused scroller. */}
        <div
          className="sc-body"
          role="group"
          aria-label={isCkb ? 'لیستی کورتەڕێکان' : 'Shortcut list'}
          tabIndex={0}
        >
          {groups.map((g) => (
            <section className="sc-group" key={g.title}>
              <h3 className="caps">{g.title}</h3>
              {g.rows.map((r, i) => (
                <div className="sc-row" key={`${g.title}-${i}`}>
                  <span className="sc-keys" dir="ltr">
                    {r.keys.map((combo, j) => (
                      <span className="sc-combo" key={j}>
                        {j > 0 ? <span className="sep">/</span> : null}
                        {combo.map((k, n) => (
                          <span className="kwrap" key={n}>
                            {n > 0 ? <span className="plus">+</span> : null}
                            <kbd>{k}</kbd>
                          </span>
                        ))}
                      </span>
                    ))}
                  </span>
                  <span className="sc-what">
                    {r.what}
                    {r.when ? <em> · {r.when}</em> : null}
                  </span>
                </div>
              ))}
            </section>
          ))}
        </div>
        <div className="sc-foot">
          {isCkb ? (
            <span>
              کۆمبینەیشنەکانی تری (<kbd>⌘</kbd>/<kbd>Ctrl</kbd>/<kbd>Alt</kbd>) بۆ وێبگەڕەکە جێهێڵدراون — هیچ شتێک لێرەدا ڕێگرییان لێ ناکات.
            </span>
          ) : (
            <span>
              Other modifier combinations (<kbd>⌘</kbd>/<kbd>Ctrl</kbd>/<kbd>Alt</kbd>) are left to
              the browser — nothing here hijacks them.
            </span>
          )}
        </div>
      </div>
    </div>
  );
}
