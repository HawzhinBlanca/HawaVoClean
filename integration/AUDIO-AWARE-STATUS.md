# Audio-Aware Website Integration Status — 27 November 2026

This document tracks the website worker and frontend integration for the
audio-aware editing contract (`integration/supabase/202611270001_audio_aware_edit.sql`).

## Verified Website Patch (`integration/audio-aware-website.patch`)

- **Target repository:** `HawzhinBlanca/hawzhinstt` (not pushed; patch exported cleanly and verified with `git apply --check`)
- **Verified base SHA:** `03aba11a92c33db890548df233f5767fa189a5e7` (`main`)
- **Modified files (8):**
  - `public/sw-private-cache-cleanup.v1.js` — Guard Service Worker `fetch` handler on `url.protocol !== self.location.protocol` so Safari/WebKit `blob:` download navigations are never intercepted.
  - `src/features/audio-cleaner/audio.ts` — `MIN_REGION_SECONDS` / `MAX_AUDIO_SECONDS`, `formatTimePrecise()`, calibrated sample-aligned volume-safe `buildDifferenceAudio()` (`Original - Result`, `-1.0 dBFS` safety ceiling), and `encodeWavPcm16()`.
  - `src/features/audio-cleaner/useAudioJob.ts` — `EditOptions` v1/v2 with optional validated `parent_job_id` (UUID) and `region` (`start_s`, `end_s`, `>= 0.05s`, `<= 120s`); read-only `outcome === 'explain'` handling (`isExplainJob()` skips audio download); previous completed edit URL retention (`previousAudio`) with strict `URL.revokeObjectURL` cleanup; dedicated `application/octet-stream` download blobs for Safari/WebKit download reliability; typed `defect_timeline`, `audio_observation`, `evidence_summary`, and `anchors` summary models.
  - `src/features/audio-cleaner/RecordingPlayer.tsx` — **Original / Previous / [Result] / Difference** audition switcher; lazy client-side WebAudio `Original - Result` Difference audition with `listen_match` gain compensation, `-1 dBFS` safety limiting, and explicit disclosure that Difference includes gain, phase, and processing changes; waveform region/loop overlay, passage looping, and imperative seek support.
  - `src/pages/AudioCleaner.tsx` — Follow-up revision lineage (`Revising last edit` / `Start fresh from original` toggle passing `parent_job_id`); optional passage `region` selector synced with playhead and waveform; read-only `explain` state without download buttons; Safari-safe DOM-attached `downloadComplement()` + direct `<a download>` link once prepared; **Evidence & diagnosis** card with provenance badges (`Measured`, `Estimated`, `Model detected`, `Model heard`), clickable `defect_timeline` timestamp pills that seek & loop (plus `Target passage`), `audio_observation` panel, and span `anchors` chips.
  - `src/features/audio-cleaner/audio-cleaner.css` — Responsive, WCAG AA styles for revision bar, region selector, difference disclosure, loop bar, evidence card, provenance badges, timestamp pills, and listener observation card.
  - `src/test/audio-cleaner/player.test.tsx` — Unit tests for `buildDifferenceAudio()`, `encodeWavPcm16()`, Previous/Difference audition toggles, and passage looping.
  - `src/test/audio-cleaner/prototype.test.tsx` — Unit tests for `parent_job_id` follow-up + start-fresh toggle, `region` validation (`>= 0.05s`), read-only `explain` jobs (zero storage downloads), clickable `defect_timeline` seek/loop + `Target passage`, `audio_observation` rendering, and `axe` accessibility audit.

### Frontend Verification Results (against `03aba11a92c33db890548df233f5767fa189a5e7`)

- `npm ci --prefer-offline`: **PASS**
- `npm run type-check` (`tsc -b --noEmit`): **PASS** (0 errors)
- `npx eslint src/features/audio-cleaner/ src/pages/AudioCleaner.tsx src/test/audio-cleaner/`: **PASS** (0 errors, 0 warnings)
- `npx vitest run src/test/audio-cleaner/`: **53 passed, 0 failed** (`player.test.tsx`: 5/5, `prototype.test.tsx`: 48/48 including `jest-axe` and Safari `application/octet-stream` download regression)
- `npm run build` (`vite build` + PWA): **PASS**
- `git apply --check integration/audio-aware-website.patch` on clean `03aba11a`: **PASS**

## Backend Worker Upgrade (`src/hawavoclean/website_worker.py`)

- **`sanitize_summary()`**: Whitelists and strictly bounds `defect_timeline` (max 24 spans, finite `0 <= start_s <= end_s <= 120`, finite clamped `confidence`, truncated text), `audio_observation` (bounded `model`, finite `clip_start_s`/`clip_end_s`, `summary`, max 16 `sounds_heard`, `speech_present`, `target_present`, `status`, etc.), and `anchors` (max 8 validated `["+" | "-", start_s, end_s]` entries with `>= 0.05s`), both top-level and nested inside `evidence_summary`/`analysis`, while preserving path/URL/token redaction and the 64 KiB total summary limit.
- **`edit_runtime_capabilities()` & `publish_edit_capabilities()`**: Preserves all existing required capability keys (`version`, `cloud_ai`, `chat`, `separation`) and gracefully probes optional `hawavoclean.audio_listener.probe_audio_listener_runtime()` alongside `span_separation: True`. `publish_edit_capabilities()` projects published snapshots to the strict `audio_edit_publish_capabilities` SQL RPC allowlist (`version`, `cloud_ai`, `chat`, `separation`, optional `engine_revision`) so live Supabase RPC publication never fails with `Invalid local audio capability snapshot`.
- **Post-merge note (`_IMPLEMENTATION_FILES`)**: Once `src/hawavoclean/audio_listener.py` lands on the integration branch, add `"src/hawavoclean/audio_listener.py"` to `_IMPLEMENTATION_FILES` in `src/hawavoclean/website_worker.py` and refresh `.local-ai/website-edit-validation.json` via the controlled two-stem pilot.

### Python Verification Results

- `PYTHONPATH=src /Users/hawzhin/HawaVoClean/.venv/bin/pytest -W error tests/test_website_edit_worker.py tests/test_website_worker.py tests/test_audio_capability_publication.py tests/test_website_validation_receipt.py`: **100 passed, 0 failed, 0 warnings**
- `ruff check` & `ruff format --check`: **PASS**
- `mypy --strict src/hawavoclean/website_worker.py`: **PASS** (0 issues)

## Rollout Checklist

1. Merge backend tracks (`audio_listener.py`, span separation, `website_edit.py`, `website_worker.py`), optionally add `src/hawavoclean/audio_listener.py` to `_IMPLEMENTATION_FILES`, and refresh `.local-ai/website-edit-validation.json`.
2. Apply `integration/supabase/202611270001_audio_aware_edit.sql` to Supabase and verify with `integration/supabase/test-aware-boundaries.sql`.
3. Restart the local worker (`launchctl kickstart -k gui/$(id -u)/app.hawzhin.hawavoclean-audio-worker`) and confirm `audio_edit_capabilities` is fresh.
4. Apply `integration/audio-aware-website.patch` onto `HawzhinBlanca/hawzhinstt` (`git apply integration/audio-aware-website.patch`), run `npm run type-check && npx vitest run src/test/audio-cleaner/ && npm run build`, and deploy when ready.
