# Native integration into hawzhin.app

Research date: 24 November 2026. Read-only source assessment and primary-document research; no product, account, infrastructure or deployment changes. Recommendations below are design proposals, not completed features or proven performance.

## Recommendation

Add HawaVoClean as a native workspace tool at the proposed `/audio-cleaner` route. Keep the existing website login, access rules, private media controls and account lifecycle. A narrow, authenticated audio service should translate user-owned requests into private HawaVoClean work; the browser must not reach the desktop server directly.

The most consequential findings are specific to this website: a second login system, public bearer playback URLs, or a new approval requirement would conflict with decisions already embedded in the inspected checkout. “Modern” should mean reusable, resumable and testable here, rather than a new agent framework.

## Evidence boundary

| Inspected artifact | Exact scope |
|---|---|
| HawaVoClean | `/Users/hawzhin/HawaVoClean`, commit `4932d7a7ee6dd42baac624e0fd65d8409c01e5fd` |
| Website | `/Users/hawzhin/Hawdesign/.worktrees/gemini-web-r16-pro-20261122`, commit `e76edd339842ddab95cc147694a52af1b3d8b7f5` |
| Isolation evidence | `/private/tmp/hawavoclean-web-isolation-review-20261124.json`; previous isolated TestClient execution using synthetic audio/job and harmless shutdown stub |
| Deployment | The exact current live website build, database policies, credentials and cloud configuration were not verified in this research |

The website has React routing and Supabase integration. This source assessment does not establish that every inspected path or policy is currently deployed. The earlier isolation test establishes a local server design gap, not a reported live customer incident.

## Existing pieces to reuse

| Existing contract | Consequence for integration |
|---|---|
| Website `AGENTS.md:2` and `supabase/functions/_shared/accessGate.ts:16` say signed-in, non-anonymous, non-deleted accounts are admitted unless declined/revoked | Preserve `has_app_access`; do not convert the site to invite approval. Validate in staging first, then use the established access rule. Capacity allowances are separate from account admission. |
| `src/lib/workspaceApps.ts:10` defines workspace tools; `src/App.tsx:82` composes `ProtectedRoute`, `RequireAccess`, `AppLayout` and route error handling | Add one lazy audio feature and registry entry. Do not maintain separate launcher/sidebar/tool-switcher lists. |
| `src/hooks/useAuth.ts:47` exposes `captureAuthRequestOwner` with a principal revision and abort signal | Bind uploads, plans, polling and downloads to that lifetime; sign-out/account switch must retire state and drop late responses. |
| `src/lib/privateMedia.ts:6` downloads bytes with the caller's authenticated Storage session and checks account identity again before creating a local object URL | Extend this pattern for preview/output; revoke object URLs when leaving. New browser bearer playback links violate the site's rule. |
| `src/lib/uploadResumeStore.ts:1` has user-scoped IndexedDB upload-resumption records; `tus-js-client` is installed | Reuse the data pattern, but verify/wire the actual uploader. The helper's presence alone does not prove the new flow resumes uploads. |
| `supabase/functions/tts/index.ts:89` verifies the user and `:97` checks application access; `:181` reserves quota through a trusted backend RPC | Reuse the authentication and atomic allowance pattern. Do not route audio cleanup through the cloud TTS function or spend its allowance. |
| HawaVoClean `src/hawavoclean/assistant.py:110` has closed models; `:191` separates planning requests; `:2397` implements planning | Reuse the constrained planner. Website identity, source ownership and resource bounds must remain independently enforced. |

Paths in this table are relative to the website checkout except the explicitly named HawaVoClean paths. The website's Designer feature is owned by another team and must not be modified for this integration.

## Current primary sources and what they change

All sources were accessed on 24 November 2026. These are current vendor/standards/security documents, not claims that every pattern originated in 2026.

1. **Private storage and revocation.** Supabase Storage uses Postgres policies for object operations, but signed-URL use bypasses a fresh policy check because permission was checked at signing. This supports the site's existing authenticated playback decision: keep customer previews/downloads behind current identity and access checks. A copied bearer URL should not become a parallel access mechanism. [Supabase Storage access control](https://supabase.com/docs/guides/storage/security/access-control)

2. **Database ownership.** Enable row-level security on new browser-accessible tables and express ownership using the authenticated subject. RLS complements, rather than substitutes for, ownership checks in a backend that uses privileged credentials. Browser clients must not set trusted processing status, cost/usage, worker leases or model provenance. [Supabase RLS](https://supabase.com/docs/guides/database/postgres/row-level-security)

3. **Verified identity.** Validate the Supabase token with its supported SDK/verification mechanism instead of decoding claims and trusting them. Signature validity does not by itself implement the site's live access-revocation policy; retain `has_app_access`. [Supabase JWT guidance](https://supabase.com/docs/guides/auth/jwts)

4. **Mobile uploads.** Supabase recommends resumable TUS uploads for larger files, unstable networks and upload progress. Its current example requires 6 MiB chunks. Keep the original media immutable, use unique account-owned paths, and recheck actual uploaded bytes and decoded duration before processing. Resumable upload is distinct from resumable inference. [Supabase resumable uploads](https://supabase.com/docs/guides/storage/uploads/resumable-uploads)

5. **Background work.** Supabase Queues offers Postgres-backed durable messages with a visibility window. This is a viable existing-platform option if a separate host must pull jobs, not a reason to add Redis, Celery and a second orchestration platform. Its within-window delivery guarantee is not an end-to-end exactly-once processing/charging guarantee; publication and quota settlement still need idempotency. [Supabase Queues](https://supabase.com/docs/guides/queues)

6. **Reconnectable progress.** The HTML standard provides SSE event IDs and reconnect behavior. Native `EventSource` accepts a URL and credential mode, not an arbitrary Authorization header. With the site's bearer authentication, start with authenticated polling or use authenticated fetch streaming; do not place the user's token in a stream URL. An event stream is a notification channel, not the authoritative job record. [HTML Living Standard: SSE](https://html.spec.whatwg.org/multipage/server-sent-events.html)

7. **Local structured planning.** Ollama supports a JSON Schema in its `format` parameter and demonstrates validating the returned value. This fits the existing constrained planner, but valid JSON does not prove a safe or semantically correct plan. Independently validate the operation, bounds, source version and currently installed capability before starting work. [Ollama structured outputs](https://docs.ollama.com/capabilities/structured-outputs)

8. **Object-level authorization.** Every endpoint taking a job/source/artifact ID needs an ownership check; unpredictable IDs are not an authorization boundary. This directly applies to the cross-session access reproduced in HawaVoClean. [OWASP API1: Broken Object Level Authorization](https://api-security.owasp.org/editions/2023/en/0xa1-broken-object-level-authorization/)

9. **Untrusted media.** Allowlist needed formats, generate storage names, limit bytes and processing resources, and inspect the content rather than trusting the browser MIME label. Decode in a constrained worker with no arbitrary network retrieval. [OWASP File Upload guidance](https://cheatsheetseries.owasp.org/cheatsheets/File_Upload_Cheat_Sheet.html)

## Proposed user experience

One native page contains Upload, a plain-language instruction box, a short plan and a before/after player. Example: “Remove the traffic and keep the voice natural.” The app answers with the action it can actually perform, such as “Reduce background noise; preserve the original recording.” An unavailable sound-separation operation should be explained before queueing.

Provide a short preview before full processing, with a clearly marked interval and no implication that one preview proves the whole recording. Follow-ups such as “less aggressive” create a revised plan against a named source/result version. They must not silently target whichever file happens to be selected when a delayed response arrives.

For comparison, keep original and processed timelines aligned; offer instantaneous original/processed switching, optionally a mix control. An audition loudness-matching mode can reduce “louder sounds better” bias, but must be labelled and must not silently alter the exported master. Device/browser playback may resample: audition is not evidence of bit-identical output.

Show actual states—uploading, checking, queued, processing, ready, failed, cancelled—plus a recoverable job page. The browser can close without deleting accepted work. “Offline” and “worker unavailable” are separate states. Show progress only to the precision the worker reports; do not invent an exact completion time before measurements exist.

Keep the advanced workstation optional. Mobile users should get large playback controls, keyboard-accessible actions, labelled progress, and the same privacy model. Cloud chat stays disabled. The local model runs on the processing host; website users still upload their recordings to owner-controlled infrastructure.

## Minimum service and data contract

The following is a proposed public contract, not new code. Actual endpoint naming can follow the site's existing edge-function convention.

| Operation | Required invariant |
|---|---|
| Create upload | Server establishes owner, immutable source ID, allowed path, byte/type limits and expiry; browser does not choose another owner |
| Finalize source | Verify storage object, actual size/hash and supported decoded media before `ready` |
| Plan edit | Authenticated owner, source/version, bounded instruction and conversation revision; no processing side effect |
| Create preview/full job | Owner, immutable plan revision/hash, source version, idempotency key, atomic allowance reservation and capability validation |
| Read/list/progress | Owner-scoped rows only; no engine paths, secrets, other customer IDs or internal raw errors |
| Cancel/retry | Owner plus legal state transition; distinguish cancellation requested from confirmed; retries reconcile existing attempts |
| Read/download result | Current user/access checks, immutable artifact identity and bounded authenticated bytes; no browser bearer playback link |
| Delete | Owner-only; mark inaccessible immediately, cancel/reconcile active work, remove originals/previews/results/scratch under a tracked cleanup process |

Suggested durable records are `audio_sources`, `audio_plans`, `audio_jobs` and `audio_artifacts`, each with an immutable owner. Reuse a pre-existing suitable job record if the current production schema provides one; do not duplicate orchestration without inspecting it. A job needs at least source/plan versions, operation, state, revision, attempt ID, engine mapping, reserved usage, lease/heartbeat when pulled remotely, safe error code and timestamps. Published artifacts need source/plan/model provenance, size/hash, storage identity and expiry.

Use one authoritative job state with conditional transitions. The website job is the customer record; the current HawaVoClean queue can be the worker's execution record. A trusted mapping and reconciliation process links them. After a lost reply, query/reconcile the prior idempotency key rather than submitting new work. If a worker lease expires, a late worker must not publish over a newer attempt. Cancellation needs a final state and usage-settlement rule even if the worker stops mid-render.

Do not pass service-role credentials or broad object-store credentials to a model process. The trusted broker verifies ownership, chooses fixed local input/output paths, validates the result and publishes. Prompts cannot choose shell commands, filesystem paths, URLs, credentials, owner identity or arbitrary model downloads.

## Public-mode boundary

At the inspected HawaVoClean commit, `--web-public` confines filesystem access but sessions are shared-authority capabilities. `GET /` and `/index.html` mint sessions; `/api/v1/jobs` lists the shared manager; audio/job routes lack customer binding; `/api/shutdown` remains available to a session. The prior isolated reproduction verified these facts without touching a live server.

Therefore the preferred integration exposes a deliberately small audio contract and keeps the entire HawaVoClean HTTP surface private. A blind catch-all proxy or a login-protected iframe would preserve the privacy problem. Blocking only `/api/session` also misses automatic index bootstrap. An iframe is only a packaging option after equivalent ownership enforcement, and offers little benefit for this site's existing native tools.

## Release admission tests

- Two accounts: B cannot enumerate, read, preview, export, cancel, retry, delete or subscribe to A's source/job/artifact—even with known IDs. Check direct Storage requests and legacy engine routes.
- Access revocation: new metadata/byte requests fail; an already downloaded local copy cannot be remotely recalled, and no product claim should imply otherwise.
- Shared device: sign-out/account switch aborts pending requests, drops late completions, clears scoped state and releases audio URLs/contexts.
- Upload interruption: resume the same owned file after reload, reject a substituted file, enforce byte/duration limits server-side and clean abandoned uploads.
- Duplicate/retry crash cases: repeated submit, dropped response, worker restart and stale lease produce one accepted job/publication and one appropriate usage settlement.
- Cancellation/delete races: cancellation is acknowledged honestly; deleting while a worker runs prevents later resurrection/publication of the deleted result.
- Planner attacks and ambiguity: unknown operations/fields, path/URL instructions, unavailable models and ambiguous target speakers cannot produce unauthorized execution.
- Privacy: logs/error reporting/service-worker caches contain no audio, private transcript text, instruction content or bearer URLs; preserve the site's existing Sentry scrubbing.
- Real media: whole flow on desktop and mobile with owner-approved recordings, actual worker/runtime, before/after listening and final download—not only mocked API success.

## Changes to the earlier general proposal

1. Replace the general suggestion of browser signed playback/download links with this site's authenticated-byte pattern. Internal worker transfer credentials, if needed, are a separate trust boundary.
2. Replace a default invite-only production gate with staging validation followed by the established signed-in access policy; ask the owner explicitly before changing access rules.
3. Treat 24-hour retention as a proposed product decision requiring complete deletion behavior, not something the existing upload TTL already guarantees.
4. Treat local Mac model success and Linux/GPU-host parity separately. Website integration cannot erase an Apple-specific model adapter requirement.

These refinements are based on current inspected source contracts and primary documentation. They do not authorize implementation, paid infrastructure or deployment.
