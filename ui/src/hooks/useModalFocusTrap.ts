import { useEffect, useRef, type RefObject } from 'react';

const FOCUSABLE_SELECTOR = [
  'a[href]',
  'button:not([disabled])',
  'input:not([disabled]):not([type="hidden"])',
  'select:not([disabled])',
  'textarea:not([disabled])',
  '[tabindex]:not([tabindex="-1"])',
  '[contenteditable="true"]',
].join(', ');

/** Ref-counted `inert` registry so overlapping/switching modals never leak `inert`. */
const inertRefCounts = new WeakMap<HTMLElement, { count: number; hadInert: boolean }>();
let activeModalCount = 0;
let savedBodyOverflow: string | null = null;

function isFocusable(el: HTMLElement): boolean {
  if (el.hasAttribute('disabled')) return false;
  if (el.hasAttribute('hidden') || el.getAttribute('aria-hidden') === 'true') return false;
  if (el.hasAttribute('inert')) return false;
  if (el.closest('[hidden], [inert], [aria-hidden="true"]')) return false;
  if (typeof window !== 'undefined' && typeof window.getComputedStyle === 'function') {
    const style = window.getComputedStyle(el);
    if (style.display === 'none' || style.visibility === 'hidden') return false;
  }
  return true;
}

export function getFocusableElements(container: HTMLElement): HTMLElement[] {
  return Array.from(container.querySelectorAll<HTMLElement>(FOCUSABLE_SELECTOR)).filter(isFocusable);
}

/**
 * Mark background siblings outside the modal tree `inert`.
 *
 * Handles both:
 *  - App-level drawers/modals rendered as siblings of `.app` (`.app` itself becomes `inert`).
 *  - Nested drawers (e.g. inside `ProWorkspace` within `.app`): walks up to `document.body`
 *    and marks every sibling element that does NOT contain the modal, never making an
 *    ancestor of the modal inert.
 */
function acquireBackgroundInert(modalBoundary: HTMLElement): HTMLElement[] {
  const locked: HTMLElement[] = [];
  let cursor: HTMLElement | null = modalBoundary;

  while (cursor && cursor.parentElement && cursor !== document.body) {
    const parent: HTMLElement = cursor.parentElement;
    for (const child of Array.from(parent.children)) {
      if (child === cursor || !(child instanceof HTMLElement)) continue;
      if (child.tagName === 'SCRIPT' || child.tagName === 'STYLE') continue;
      // Preserve live status regions and toast notifications outside the modal only if
      // they aren't interactive shells; `.app` sibling is always marked inert.
      const existing = inertRefCounts.get(child);
      if (existing) {
        existing.count += 1;
      } else {
        const hadInert =
          child.hasAttribute('inert') || Boolean((child as HTMLElement & { inert?: boolean }).inert);
        inertRefCounts.set(child, { count: 1, hadInert });
        child.setAttribute('inert', '');
        (child as HTMLElement & { inert?: boolean }).inert = true;
      }
      locked.push(child);
    }
    cursor = parent;
  }

  return locked;
}

function releaseBackgroundInert(locked: HTMLElement[]): void {
  for (const el of locked) {
    const rec = inertRefCounts.get(el);
    if (!rec) continue;
    rec.count -= 1;
    if (rec.count <= 0) {
      inertRefCounts.delete(el);
      if (!rec.hadInert) {
        el.removeAttribute('inert');
        (el as HTMLElement & { inert?: boolean }).inert = false;
      }
    }
  }
}

export interface UseModalFocusTrapOptions {
  /** Whether the modal/drawer is currently open. */
  open: boolean;
  /** The dialog container element (`role="dialog"`). */
  containerRef: RefObject<HTMLElement | null>;
  /** Callback invoked when the user presses Escape. */
  onClose: () => void;
  /** Optional preferred element inside the dialog to receive initial focus. */
  initialFocusRef?: RefObject<HTMLElement | null> | undefined;
  /**
   * Optional outer wrapper (e.g. backdrop) whose siblings should become `inert`.
   * Defaults to `containerRef.current.parentElement` when it is a backdrop, or `containerRef.current`.
   */
  boundaryRef?: RefObject<HTMLElement | null> | undefined;
}

/**
 * Shared WCAG 2.2 AA modal focus trap + background `inert` + scroll lock.
 *
 * - Moves focus into the dialog on open (to `initialFocusRef`, first focusable child, or container).
 * - Traps Tab / Shift+Tab in capture phase so focus never escapes to background controls.
 * - Guards `focusin` so programmatic or browser-chrome focus jumps stay contained.
 * - Handles Escape in capture phase (`preventDefault` + `stopPropagation`) so global hotkeys do not fire.
 * - Sets `inert` on `.app` / non-modal background siblings and locks body scroll while open.
 * - Restores exact caller focus when the last active modal closes.
 */
export function useModalFocusTrap({
  open,
  containerRef,
  onClose,
  initialFocusRef,
  boundaryRef,
}: UseModalFocusTrapOptions): void {
  const onCloseRef = useRef(onClose);
  onCloseRef.current = onClose;

  useEffect(() => {
    if (!open) return;
    const container = containerRef.current;
    if (!container) return;

    const previousFocus = document.activeElement instanceof HTMLElement ? document.activeElement : null;

    activeModalCount += 1;
    if (activeModalCount === 1 && typeof document !== 'undefined' && document.body) {
      savedBodyOverflow = document.body.style.overflow;
      document.body.style.overflow = 'hidden';
    }

    const boundary =
      boundaryRef?.current ??
      (container.parentElement &&
      container.parentElement !== document.body &&
      (container.parentElement.classList.contains('drawer-backdrop') ||
        container.parentElement.classList.contains('sc-scrim'))
        ? container.parentElement
        : container);

    const lockedSiblings = acquireBackgroundInert(boundary);

    // Move focus into dialog immediately.
    const preferred = initialFocusRef?.current;
    if (preferred && container.contains(preferred) && isFocusable(preferred)) {
      preferred.focus();
    } else {
      const items = getFocusableElements(container);
      if (items.length > 0) {
        items[0]!.focus();
      } else {
        if (!container.hasAttribute('tabindex')) {
          container.setAttribute('tabindex', '-1');
        }
        container.focus();
      }
    }

    const onKeyDown = (e: KeyboardEvent): void => {
      if (e.key === 'Escape') {
        e.preventDefault();
        e.stopPropagation();
        onCloseRef.current();
        return;
      }
      if (e.key !== 'Tab') return;

      const root = containerRef.current;
      if (!root) return;
      const items = getFocusableElements(root);
      if (items.length === 0) {
        e.preventDefault();
        root.focus();
        return;
      }
      const first = items[0]!;
      const last = items[items.length - 1]!;
      const active = document.activeElement as HTMLElement | null;

      if (e.shiftKey) {
        if (!active || active === first || !root.contains(active)) {
          e.preventDefault();
          last.focus();
        }
      } else if (!active || active === last || !root.contains(active)) {
        e.preventDefault();
        first.focus();
      }
    };

    const onFocusIn = (e: FocusEvent): void => {
      const root = containerRef.current;
      if (!root) return;
      const target = e.target as Node | null;
      if (target && root.contains(target)) return;
      const items = getFocusableElements(root);
      if (items.length > 0) {
        items[0]!.focus();
      } else {
        root.focus();
      }
    };

    // Capture phase: the open modal owns Escape and Tab before the global keyboard map.
    window.addEventListener('keydown', onKeyDown, true);
    document.addEventListener('focusin', onFocusIn, true);

    return () => {
      window.removeEventListener('keydown', onKeyDown, true);
      document.removeEventListener('focusin', onFocusIn, true);
      releaseBackgroundInert(lockedSiblings);

      activeModalCount = Math.max(0, activeModalCount - 1);
      if (activeModalCount === 0 && typeof document !== 'undefined' && document.body) {
        document.body.style.overflow = savedBodyOverflow ?? '';
        savedBodyOverflow = null;
      }

      if (activeModalCount === 0 && previousFocus && document.contains(previousFocus)) {
        if (!previousFocus.hasAttribute('disabled') && !previousFocus.closest('[inert]')) {
          previousFocus.focus();
        }
      }
    };
  }, [open, containerRef, initialFocusRef, boundaryRef]);
}
