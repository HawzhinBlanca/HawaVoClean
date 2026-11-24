# Analyze & Auto Clean — verified live, 24 November 2026

The speech-first integration is live at **https://hawzhin.app/audio-cleaner**.
Final website release **b456408e** is served from `/assets/index-Do4L-OgV.js`, with
`AudioCleaner-Cdjs1cXG.js`. Fresh public reads verify the release marker, automatic
button, v2 reservation and cloud-off copy. The signed-in final page restores the
real comparison and downloads. Reconstruction is optional and unchecked; cloud AI
is disabled. No existing tool's provider settings were changed.

## Actual hosted proof

Two owner-authorized Lamo journeys completed through the real website, hosted
private job/storage service and private worker. These are distinct from local
mock-transport tests.

- **Automatic Flute 09:** 94.6133 seconds, native 48 kHz mono, 4,541,440 frames.
  Actual candidates did not establish a safe clear improvement, so the engine
  preserved the source. The browser's 3,089,235-byte original download matches the
  untouched source digest exactly. Canonical reference, timeline, finite audio and
  final artifact checks passed. See `auto-clean-live-flute-proof.json`.
- **Manual Natural May3 first 20 seconds:** the approved original's private crop
  produced a real processed PCM24 WAV, 2,880,044 bytes, 48 kHz mono, 960,000 frames.
  Downloaded samples are finite and changed; timeline is unchanged. Independently
  measured output is -23.7189 LUFS / -1.0516 dBTP. The downloaded SHA256 matches the
  hosted manifest. Original/Result playback, listening-level matching and A/B
  position preservation at 8.1 seconds were checked. See
  `auto-clean-live-may3-proof.json`.

Both jobs ran with reconstruction disabled. The automatic result is a preservation
proof, not evidence that speech quality improved. The manual result proves actual
processing/export, not a blind listening preference. No raw recording or output is
committed; downloads remain in the owner's local Downloads folder.

## Backend and worker

The owner approved the concrete v2 access/cleanup upgrade. The SQL editor's complete
25,814 characters were selected/copied and compared exactly before execution.
Lovable reported **Query succeeded / No rows returned**. Migration:
`supabase/202611240002_audio_auto.sql`, SHA256
`a8f8c81f58496afa11ea30554e17477f4e38b333895ce5b6d88923552bae51ff`.
Do not apply this additive migration twice.

Existing Storage DELETE table privilege was verified; no broad privilege or new
administrator credential was added. Private `audio-generated` has a 64 MiB file
limit. Typed intent/consent, server-owned policy revision, actual phases, current
attempt paths, fenced publication, fresh capabilities and bounded expired-object
cleanup/purge are deployed. Account admission and unrelated media policies remain.
Live anonymous claim, capability, private-job and generated-read checks refuse
access (`auto-clean-live-boundaries.json`). Live second-account testing was not
performed; isolated SQL tests cover cross-account ownership and revocation.

The private launchd worker was reloaded only while live checks showed no running
or waiting jobs. Initial live AAC processing exposed an environment difference:
launchd could not find Homebrew FFmpeg/ffprobe. Explicit installed decoder paths
were pinned in its existing environment, offline flags retained, and readiness now
requires executable decoder tools. The retried real Flute job succeeded. The
worker's fresh published snapshot reports automatic available / cloud AI false.

Worker supervision terminates/reaps render groups before scratch deletion, kills
surviving descendants, checks resource use, revalidates actual output files and
refreshes cached capabilities during long jobs. Configuration remains private and
credentials are stripped from inference children. No public engine endpoint,
cloud fallback, paid compute or model download was enabled.

## Processing and limits

Canonical decoding retains source rate/channels/frame count. The source baseline
and at most two justified serial candidates share one frozen full-source plan.
Bounded contextual previews guide selection; actual final encoded files receive
structure/content, loudness/peak and consent checks before publication. Natural
preserves source gain; Podcast uses bounded source-derived gain and a speech rider.
Unsafe optional click repairs are skipped after preflight. Content analysis removes
only the exact known positive finishing gain, leaving model/filter/repair/encoder
changes visible; physical checks still inspect delivered samples.

Limits: 20 MiB source; mono/stereo 8–48 kHz; 120 seconds; 64 MiB per generated WAV;
160 MiB hosted artifacts/job; 512 MiB scratch; 8 GiB sampled process-tree RSS;
300-second job deadline; one global job. Sampled RSS is not a complete guarantee
for unified GPU memory or every full-length neural workload. The private Mac must
remain available. Uncertain crashed-running attempts require operator resolution
and are never duplicated automatically. Access expires after 24 hours; physical
expired-object cleanup is implemented/tested, but a real 24-hour cycle was not
waited through during this session.

## Verification and release evidence

- **40 focused Python checks** pass, including actual controlled DSP, AAC decode,
  native rate/channel/timeline preservation, malformed artifacts, finite/size/peak
  guards, consent, cancellation/descendant cleanup and capability schema/freshness.
- **21 frontend checks**, TypeScript, scoped ESLint and the final production build
  pass. The retry polish hides an old failure while its new upload starts.
- Both legacy-v1 and expanded v2 SQL suites pass in disposable PostgreSQL 17.
- Strict mypy and scoped Ruff pass for the engine/worker.
- Exact release 72588442 additionally passed a fresh frozen Bun install (884
  packages) and independent production build. Final b456408e passes its build and
  fresh public release verification. Both pushes were fast-forwards preserving
  concurrent website work; portable changes are in `hawzhin-auto-clean.patch`.
- Local real-engine pilots include full Flute/Ashtray/May3 automatic preservation
  and successful 20-second May3 Natural/Podcast exports. The final Flute real worker
  plus real engine also passed simulated authenticated transport in 10.44 seconds.
  See `../docs/research/2026-11-24/auto-clean/engine-validation.md` for exact scopes.

Native browser controls and the management connector were unreliable. Direct
signed-in in-app browser controls resolved deployment without copying authentication
secrets. A publication review initially mistook inactive failure labels for a real
build error: all six had aria-hidden=true and zero-row/opacity-zero containers.
Visible UI, independent clean build and actual public artifacts were checked before
retry; publication then completed. This is not a procedure for bypassing real
failed builds or approval rejection.

## Quality boundaries

Automatic diagnosis/ranking is **experimental**, with conservative preservation of
uncertain music/background. Automatic de-essing is skipped until a qualified fixed
preview/full-file envelope exists. Optional source-only reconstruction remains
experimental, eligibility- and consent-gated; it was not applied in the live pilots.
AudioGhost's missing model assets still gate arbitrary sound separation; that is
not activated by this speech-cleanup release. No native-language blind listening,
held-out selector qualification or iZotope/Waves superiority benchmark was completed.
