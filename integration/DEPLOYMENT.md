# Deployment evidence — 24 November 2026

## Verified managed backend

The actual website backend is Lovable Cloud project
`bbae9127-1cf1-402a-b1ff-6dbfc5433ccc`, using Supabase project
`bpqpexwekalrfrodjidn`. It is not either project in the separately signed-in
Supabase organization. Chrome's Lovable More → Database → Manage → Settings and
SQL editor supplied live evidence:

- Database Mini: 2-core shared ARM, 1 GB RAM, 8 GB allocated storage; dashboard
  reports 0.34 GB used. PostgreSQL 17.6.1.016 in Frankfurt.
- No pressure reported for CPU, memory or disk in the displayed last 24 hours.
- Last seven days: 16.1K database requests, 169 database hours.
- Read-only metadata: database size 77,073,555 bytes, max_connections 60;
  25 storage objects totalling 258,940,829 metadata-reported bytes.
- Existing private buckets include transcription-files (2,000,000,000-byte file
  limit), tts-audio (52,428,800), and audio-files/canary-audio with null bucket
  overrides. Null is not proof of unlimited project uploads.
- `has_app_access(uuid)` exists. Existing restrictive Storage policy
  `workspace_approval_required` applies to authenticated callers. It was retained.

The database dashboard allocation and pg_database_size measure different things.
Storage metadata does not establish egress allowances or an unlimited public quota.
The bounded one-job proof requires roughly a few megabytes, within the observed
resource headroom. No subscription or resource size was changed.

## Applied changes

Owner explicitly approved “Apply the audio backend setup” after reviewing its scope.
The migration was applied through Lovable's SQL editor in one transaction; its
result displayed “Query succeeded No rows returned.” A generated credential hash
was inserted, while the credential itself remains only in a private local runtime
file. No administrator service-role key is used by the worker.

The worker credential permits claim/heartbeat/fenced finish and only the active
assignment's input read/output insert. It does not grant private job-table reads,
configuration reads, arbitrary file reads or file deletion. Live anonymous claim
without the worker credential returned HTTP 400; worker-object authorization without
the credential returned false. The configured worker's empty claim succeeded.

Local service `app.hawzhin.hawavoclean-audio-worker` was installed as a user LaunchAgent
with KeepAlive and a protected configuration path. It was observed running. The
service executes local rules and CPU cleanup; cloud AI remains disabled. It completed the hosted synthetic job described below.

Website code preserves the newer remote Scribe change `35dc5dc9`, then adds
`3dec6421` and `c14115d8`. Main was fast-forwarded to `c14115d8` with no force push.
The website build, TypeScript and two frontend tests passed; three Python tests
passed, including real synthetic audio processing with simulated hosted transport.
Disposable SQL checks additionally cover limited worker storage, missing credentials,
abandoned upload expiry and cancellation heartbeats.

## Live browser proof completed

- Publication verified: live website main bundle `/assets/index-CWsvbhiQ.js` embeds
  release `c14115d85ccf` and references the AudioCleaner chunk.
- Signed-in browser upload → hosted job → real private worker → authenticated
  playback/download completed on hawzhin.app. The UI showed completed and Chrome
  showed the WAV download as Done. Downloaded PCM24 WAV: 1,728,044 bytes, 576,000
  frames at 48 kHz, finite and changed samples. Input and output timelines match.
  See `live-proof.json` for digests and limits of the synthetic proof.
- Live anonymous job claim was refused and worker-object check returned false.
  Cross-account ownership/cancellation was exercised in the isolated SQL tests,
  not a second signed-in live browser account.
- Retention remains enforced as access expiry. Physical deletion scheduling and
  uncertain crashed-running-job recovery remain explicit prototype limitations.

No customer recording was used, no cloud inference was called, no existing tools'
provider settings changed, and no broad public engine endpoint was exposed.


## Automatic v2 upgrade — verified 24 November 2026

The owner approved the exact tested upgrade. The complete SQL editor content was
compared before execution; Query succeeded. Private generated artifacts and scoped
expired cleanup are deployed, and the worker is live with explicit installed
FFmpeg/ffprobe paths after a diagnosed launchd lookup failure. Fresh capability
reports auto available/cloud AI false; four anonymous access checks refuse access.

Website 72588442 then b456408e were fast-forwarded and published. The final public
main asset is `/assets/index-Do4L-OgV.js`, Automatic chunk
`AudioCleaner-Cdjs1cXG.js`. Two real authorized Lamo jobs verified automatic
preservation/original download and actual processed PCM24 WAV/aligned A/B/download.
Current evidence, limits, private-worker availability/uncertain-job recovery and
unqualified listening-quality boundaries are in `AUTO-CLEAN-STATUS.md`. This
supersedes the historical physical-cleanup limitation above; no observed24-hour
retention-cycle claim is made.
