import { useState, type FormEvent } from 'react';
import { useI18n } from '../state/i18n';
import { jobInFlight, useStore } from '../state/store';

export function QuickChatBar() {
  const { locale } = useI18n();
  const isCkb = locale === 'ckb';
  const engineReady = useStore((s) => s.engineStatus === 'ready');
  const busy = useStore((s) => jobInFlight(s.job) || s.analyzing);
  const setAssistantDrawerOpen = useStore((s) => s.setAssistantDrawerOpen);
  const setPendingChatPrompt = useStore((s) => s.setPendingChatPrompt);
  const [text, setText] = useState('');

  const submit = (e: FormEvent): void => {
    e.preventDefault();
    const trimmed = text.trim();
    if (!trimmed) {
      setAssistantDrawerOpen(true);
      return;
    }
    setPendingChatPrompt(trimmed);
    setAssistantDrawerOpen(true);
    setText('');
  };

  const placeholder = isCkb
    ? 'بە چات داوای هەرشتێک بکە: نموونە «دەنگدانەوە لاببە، کەمکردنی س، پۆدکاست» یان «کێشەی ئەم دەنگە چییە؟»…'
    : 'Control everything by chat: e.g. "Remove echo, fix harsh S, HPF 90 Hz, master for Podcast" or "What\'s wrong with this audio?"…';

  return (
    <form
      className="quick-chat-bar"
      role="search"
      aria-label={isCkb ? 'شریتی خێرای یاریدەدەری دەنگی ژیر' : 'Quick AI audio command bar'}
      onSubmit={submit}
    >
      <span className="qcb-badge" aria-hidden="true">
        <svg
          width="11"
          height="11"
          viewBox="0 0 16 16"
          fill="currentColor"
          aria-hidden="true"
          focusable="false"
        >
          <path d="M8 1.25 9.65 6.35 14.75 8 9.65 9.65 8 14.75 6.35 9.65 1.25 8 6.35 6.35 8 1.25Z" />
        </svg>
        <span>{isCkb ? 'چاتی هاوا' : 'Hawa Chat'}</span>
      </span>
      <label className="sr-only" htmlFor="quick-chat-bar-input">
        {isCkb
          ? 'داوا لە یاریدەدەری هاوا بکە بۆ دەستکاری، لێدان، شیکردنەوە یان هەناردەکردنی دەنگ'
          : 'Ask Hawa AI to edit, play, diagnose, or export audio'}
      </label>
      <input
        id="quick-chat-bar-input"
        type="text"
        className="qcb-input"
        value={text}
        maxLength={2000}
        disabled={!engineReady || busy}
        placeholder={placeholder}
        onChange={(e) => setText(e.target.value)}
      />
      <button
        type="submit"
        className="qcb-btn"
        disabled={!engineReady || busy}
        title={isCkb ? 'ناردن بۆ یاریدەدەری دەنگی ژیر' : 'Send to Hawa AI Assistant'}
      >
        {isCkb ? 'جێبەجێکردن' : 'Ask'}
      </button>
    </form>
  );
}
