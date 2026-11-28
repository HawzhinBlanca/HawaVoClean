import { useId, useRef, type ReactNode } from 'react';
import { useModalFocusTrap } from '../hooks/useModalFocusTrap';
import { useI18n } from '../state/i18n';
import { IconCancel } from './Icons';

export interface SlideOverDrawerProps {
  open: boolean;
  title: string;
  onClose: () => void;
  children?: ReactNode;
}

export function SlideOverDrawer({ open, title, onClose, children }: SlideOverDrawerProps) {
  const { locale } = useI18n();
  const isCkb = locale === 'ckb';
  const titleId = useId();
  const backdropRef = useRef<HTMLDivElement | null>(null);
  const sheetRef = useRef<HTMLDivElement | null>(null);
  const closeBtnRef = useRef<HTMLButtonElement | null>(null);

  useModalFocusTrap({
    open,
    containerRef: sheetRef,
    initialFocusRef: closeBtnRef,
    boundaryRef: backdropRef,
    onClose,
  });

  if (!open) return null;

  const closeAria = isCkb ? `داخستنی ${title}` : `Close ${title}`;
  const closeTitle = isCkb ? 'داخستن (Esc)' : 'Close (Esc)';

  return (
    <div
      ref={backdropRef}
      className="drawer-backdrop"
      role="presentation"
      onClick={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <div
        ref={sheetRef}
        className="drawer-sheet"
        role="dialog"
        aria-modal="true"
        aria-labelledby={titleId}
        aria-label={title}
        tabIndex={-1}
      >
        <div className="drawer-head">
          <h2 id={titleId} className="drawer-title">
            {title}
          </h2>
          <button
            ref={closeBtnRef}
            type="button"
            className="drawer-close"
            onClick={onClose}
            aria-label={closeAria}
            title={closeTitle}
          >
            <IconCancel size={13} />
          </button>
        </div>
        {children}
      </div>
    </div>
  );
}
