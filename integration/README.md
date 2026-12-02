# Current local sound-editing integration

**Ask for a change and Analyze & Auto Clean are live at
https://hawzhin.app/audio-cleaner.** Local chat, real AudioGhost/SAM target and
residual rendering, private downloads and real Lamo cases are verified.
Cloud AI is disabled; reconstruction remains optional/off in Automatic and is
not applied to sound separation. See [the current scope, checks and limits](AUDIO-EDIT-STATUS.md).

The dated rollout sections below are retained as history.

# Automatic website integration

**Analyze & Auto Clean is live at https://hawzhin.app/audio-cleaner**, verified
24 November 2026, final release `b456408e`. Speech-first local processing,
optional reconstruction off by default, cloud AI disabled. See
[current behavior and verified limits](AUTO-CLEAN-STATUS.md),
[public release proof](auto-clean-public-release.json),
[real automatic job](auto-clean-live-flute-proof.json) and
[real processed WAV](auto-clean-live-may3-proof.json).

The following sections retain the original v1 prototype and earlier rollout
history; the current status above supersedes their old pending/retention limits.

# HawaVoClean one-job website prototype

**Live at https://hawzhin.app/audio-cleaner**, verified 24 November 2026.
Website release: `c14115d85ccf`. Cloud AI is disabled.

The signed-in browser uploaded a synthetic WAV, the supervised private worker
cleaned and verified it, and the browser played and downloaded the private result.
The downloaded PCM24 file preserves all 576,000 samples at 48 kHz. See
[deployment evidence](DEPLOYMENT.md) and [machine-readable proof](live-proof.json).
This proves the integration; synthetic audio does not establish perceptual speech quality.

## Scope

One job globally, WAV input/output up to 20 MiB, mono/stereo at 8–48 kHz, at most
120 seconds, 300-second processing timeout. Try **Clean noise gently**. The existing
local rules interpret supported cleanup/strength requests. Unavailable operations
produce an explanation. AudioGhost/SAM separation and full local-LLM chat are not
activated in this bounded prototype. There is no cloud fallback.

The source remains private and immutable. Downloads use authenticated private
Storage bytes and bounded local Blob URLs, never signed playback links. Long-file
streaming and resumable large uploads remain outside this first job proof.

## Runtime and source

- Website: `.integration/website`, branch `codex/hawavoclean-one-job`, based on current
  website `35dc5dc9`, preserving its newer Scribe work. Commits `3dec6421` and
  `c14115d8` were fast-forwarded to the connected repository main and published.
  `website.patch` preserves the changes. Designer-owned files were untouched.
- Backend: `supabase/202611240001_audio_prototype.sql`, applied with explicit owner
  approval to the existing Lovable Cloud project. Live limits and evidence are in
  DEPLOYMENT.md. No plan upgrade or instance change was required.
- Worker: `python -m hawavoclean.website_worker`, installed under launchd as
  `app.hawzhin.hawavoclean-audio-worker`. It invokes the existing local CPU engine,
  verifies report/output, checks timeline parity and conditionally publishes one result.
- Configuration: `HAWA_AUDIO_WORKER_CONFIG` points to a mode-600 private runtime file.
  It contains the public project key and a scoped worker credential. No service-role
  administrator credential is used. Only the credential hash is stored on the backend.
  Credentials stay out of audio subprocesses, source, browser bundles and reports.

The worker can claim/heartbeat/finish an assignment, read its input and insert its
output. It cannot read arbitrary objects, read its stored credential configuration,
change user quotas, or delete objects. Database policy tests cover these boundaries.

## Prototype operating limits

Processing requires the private Mac to remain available. launchd restarts the worker
following process exit and starts it on user login. No power settings were changed.
An uncertain running attempt is never automatically duplicated; an operator must
inspect and resolve it after a crash. An abandoned upload releases the global slot
after ten minutes on the next admission attempt.

Object access expires after 24 hours. This is enforced access expiry; scheduled
physical deletion is not implemented. Physical cleanup and automatic safe recovery
remain work for an unattended production service. Live two-account browser checks
were not performed; the isolated SQL tests cover cross-account ownership and revoke.

## Validation

- Three Python tests pass, including actual local audio rendering/report verification
  with simulated hosted HTTP, plus media and instruction bounds.
- Disposable PostgreSQL tests pass for ownership, idempotency, global admission,
  worker authorization/storage scope, fencing, cancellation, revocation, heartbeat
  and abandoned-upload recovery. Test-only auth/storage schema is never deployed.
- Website TypeScript, two component tests and production build pass.
- Live website release, anonymous refusal, configured worker connectivity and full
  signed-in synthetic upload/render/download were verified.

```sh
.venv/bin/python -m pytest tests/test_website_worker.py -q
cd .integration/website
./node_modules/.bin/tsc -b tsconfig.app.json --noEmit
./node_modules/.bin/vitest run src/test/audio-cleaner/prototype.test.tsx --config audio-prototype-test.config.mjs --configLoader runner
```

Never apply `test-bootstrap.sql` or `test-boundaries.sql` to a production database.


## Quiet Workspace frontend update — 24 November 2026

Owner-selected design 1 is implemented and tested at website commit `c9246187`, pushed to the connected repository. It adds real waveform playback, authenticated A/B previews, input validation, cancellation and reconnect states, and immediate account-lifetime cleanup. **The new frontend publication is pending:** the public release check still serves the earlier prototype, despite a publisher success notice. See [frontend rollout](frontend-rollout.md). Do not equate the older live proof above with this new UI being live.

The website worker now also accepts the chosen visual’s narrow natural-voice cleanup wording. Nine worker tests, including real engine rendering, and 13 frontend tests pass. Cloud AI remains disabled.
