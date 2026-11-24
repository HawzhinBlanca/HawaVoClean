# Web integration patterns for HawaVoClean in hawzhin.app

Research date: **24 November 2026**. This is a design assessment of the existing applications and current primary documentation. No application code, deployed configuration, credentials or customer media were changed. Findings describe inspected source; recommendations are proposed work, not verified deployed capabilities.

## Decision

Use a **native, lazy-loaded website feature with a small authenticated audio API**, backed by the existing private HawaVoClean engine. Reuse the website's identity, access rule and account lifecycle. Upload large media directly to private storage with resumption; accept processing into durable jobs; serve short comparisons within a deliberate memory budget. Full-length playback and download require an authenticated streaming path that preserves the website's prohibition on new bearer playback links.

The important integration work is the boundary between the existing systems. A new frontend framework, login system, public desktop server or orchestration platform does not solve that boundary.

## Inspected evidence and limitations

| Scope | Evidence |
|---|---|
| HawaVoClean | `/Users/hawzhin/HawaVoClean`, HEAD `4932d7a7ee6dd42baac624e0fd65d8409c01e5fd`; React/Vite UI and Python HTTP engine |
| Website | `/Users/hawzhin/Hawdesign/.worktrees/gemini-web-r16-pro-20261122`, HEAD `e76edd339842ddab95cc147694a52af1b3d8b7f5`; React website with Supabase identity/storage |
| Rules | Read the website's [AGENTS.md](/Users/hawzhin/Hawdesign/.worktrees/gemini-web-r16-pro-20261122/AGENTS.md:2): preserve signed-in access, account-scoped state, authenticated private-media reads, existing service-worker/privacy behavior and the single tool registry |
| Prior assessment | [Website integration dossier](/Users/hawzhin/HawaVoClean/docs/research/2026-11-24/website-integration.md), including the earlier isolated ownership test; this research did not repeat it against live services |
| Coordinated service audit | [Existing system map](/Users/hawzhin/HawaVoClean/docs/research/2026-11-24/integration-focused/existing-system-map.md), current Core candidate `29a33edaa615ae3791c071f44574a0270d428a64` in `/Users/hawzhin/Hawdesign/.worktrees/studio-craft-v4`; used for the customer gateway/session findings below |
| Not established | Exact production deployment, current hosting plan, live storage policies, hardware throughput and browser memory ceilings |

Specific source findings:

- [privateMedia.ts](/Users/hawzhin/Hawdesign/.worktrees/gemini-web-r16-pro-20261122/src/lib/privateMedia.ts:7) downloads the complete object with the caller's Storage session, rechecks the account, then creates a Blob URL. It is an existing privacy pattern, not a streaming implementation.
- [uploadResumeStore.ts](/Users/hawzhin/Hawdesign/.worktrees/gemini-web-r16-pro-20261122/src/lib/uploadResumeStore.ts:1) provides user-scoped IndexedDB records. Its key uses name, size and modification time; its local expiry is 24 hours. Neither proves content identity or the storage server's expiry policy.
- [player.ts](/Users/hawzhin/HawaVoClean/ui/src/audio/player.ts:139) uses a 128 MiB **encoded file** threshold for its in-memory path. It retains raw bytes and copies them before [Web Audio decoding](/Users/hawzhin/HawaVoClean/ui/src/audio/player.ts:684). Larger files can use the media-element path; porting the memory path unchanged is unsuitable for an unrestricted mobile workload.
- The engine already has [bounded file streaming and byte ranges](/Users/hawzhin/HawaVoClean/src/hawavoclean/server/app.py:1183), and [verified immutable artifact routes](/Users/hawzhin/HawaVoClean/src/hawavoclean/server/app.py:3780). They need an owner-aware website boundary; existing range support is not customer authorization.

## Packaging comparison

| Approach | What it buys | What still has to be solved | Fit here |
|---|---|---|---|
| Native website feature + narrow API adapter | Existing navigation, login, account teardown, accessibility patterns and deployment; reusable React components and typed client contract | Owned jobs/artifacts, upload finalization, private engine mapping, media transport | **Recommended.** Reuse the site's route protection and `workspaceApps.ts`; keep engine execution behind the existing service layer. |
| Separate-origin iframe | Stronger document/style separation; independently deployable complete UI | Backend ownership remains mandatory; parent/child account lifetime, CSP, resize/focus, navigation and messaging become additional contracts | Possible later for a genuinely independent hosted workstation; little benefit for this integration's first release. |
| Web Component / shadow DOM | Reusable element and style encapsulation across different host frameworks | Auth, backend isolation, routing, state and versioning still remain | Useful if this becomes a distributable widget; unnecessary packaging work for these two React applications. |
| Independently deployed microfrontend | Independent release ownership | Asset compatibility, shared dependencies, rollback and authentication contracts | Use only if independent team/release needs justify it. A lazy feature module already gives code splitting. |

An iframe creates a separate browsing context and can be sandboxed, but it does not fix a shared-authority API. Cross-origin messaging needs exact target origins, sender/source checks and a constrained message schema. A subdomain is cross-origin but is not automatically cross-site; avoid blanket assumptions about cookie blocking. [MDN iframe](https://developer.mozilla.org/en-US/docs/Web/HTML/Reference/Elements/iframe), [MDN postMessage](https://developer.mozilla.org/en-US/docs/Web/API/Window/postMessage)

Shadow DOM provides encapsulation; it is not an authorization boundary. The packaging verdict above is an engineering judgment from the inspected applications, not a vendor benchmark. [MDN shadow DOM](https://developer.mozilla.org/en-US/docs/Web/API/Web_components/Using_shadow_DOM)

Keep the desktop app and local server usable independently. Reuse the planner, processing operations, artifact manifest and stable UI primitives. Introduce a web client adapter that exchanges owned source/job/artifact IDs; do not import desktop filesystem paths, Electron bridges or shutdown controls into the public client.

## Upload and job transport

Use authenticated TUS uploads directly to the project's storage hostname. Current Supabase guidance recommends its direct `project-id.storage.supabase.co` endpoint and specifies 6 MiB chunks in its client example. Keep uploads under server-assigned owner paths, with immutable source IDs and no overwrite of accepted originals. Reuse the existing resume store after verifying its actual uploader wiring and account lifecycle. [Supabase resumable uploads](https://supabase.com/docs/guides/storage/uploads/resumable-uploads)

Do not POST the whole recording through a website request proxy or wait for inference in that request. Cloudflare currently documents request-body maxima of 100 MB on Free/Pro and 200 MB on Business; the domain's plan controls this, independently of the engine's configured upload maximum. Actual deployed limits remain unverified. Streaming responses avoids whole-output buffering in the proxy. [Cloudflare Workers limits](https://developers.cloudflare.com/workers/platform/limits/)

For resumption, query the authoritative server offset, refresh the user's credentials and bind the resume record to the current account. Validate the saved upload URL against the allowed storage origin before attaching credentials. A matching filename/size/date is only a candidate match: use a content digest where practical, or start a new source when identity is uncertain. Do not assume optional protocol checksum extensions are enabled. Handle expired uploads explicitly. TUS defines HEAD/offset recovery and PATCH continuation; these mechanics resume transfer, not model execution. [tus protocol](https://tus.io/protocols/resumable-upload)

Finalize only after verifying the completed object's owner, byte count and supported decoded media. A durable job acceptance must survive a closed browser tab. Retrying acceptance after a lost response must recover the same idempotency key, not create another render. Keep job state authoritative in the existing service database; use its established execution mechanism before introducing a second queue. Supabase Queues is a fallback compatible with the current database stack, but its visibility-window delivery guarantee does not establish exactly-once processing, publication or usage settlement. [Supabase Queues](https://supabase.com/docs/guides/queues)

## Playback is the largest hidden browser risk

Encoded size is a poor memory limit. One hour of 48 kHz stereo Float32 audio requires `48,000 × 3,600 × 2 × 4` bytes: **about 1.29 GiB for one decoded deck**, or **2.58 GiB for original plus cleaned**, before retained encoded bytes, decode copies and the page. This is a calculated lower bound for those PCM arrays, not a measured browser crash. Web Audio's `decodeAudioData` expects complete file data and resamples to its context's rate. [MDN decodeAudioData](https://developer.mozilla.org/en-US/docs/Web/API/BaseAudioContext/decodeAudioData)

Use two playback paths:

1. **Bounded comparison preview:** fetch bytes through the existing authenticated Storage pattern; cap decoded duration × sample rate × channels × active decks, with headroom for copies. Load only the selected preview interval. Release prior Blob URLs, buffers and contexts on replacement/unmount/account change. Produce small waveform peaks on the worker rather than decoding a long master just to draw it.
2. **Full result:** stream immutable bytes with Range support and use browser-managed playback/download. Preserve sample-accurate A/B in the bounded preview; do not promise sample-locked switching between independently streamed media elements. Clearly distinguish any audition encoding/loudness adjustment from the exported processing artifact.

There is an authentication gap to resolve before claiming the second path is ready: `<audio src>` does not offer an arbitrary Authorization-header option. Its `crossOrigin` setting controls CORS and credential mode, not insertion of the site's Supabase bearer header. Merely returning an authenticated Storage URL will therefore not replace the Blob helper. [MDN media credentials](https://developer.mozilla.org/en-US/docs/Web/API/HTMLMediaElement/crossOrigin)

The target is a **same-origin authenticated media gateway tied to the existing website identity and live access policy**, addressed by opaque artifact ID. The [coordinated service audit](/Users/hawzhin/HawaVoClean/docs/research/2026-11-24/integration-focused/existing-system-map.md:80) found no compatible customer cookie bridge: customer nginx omits Cookie and Range forwarding, while the existing office `hawa_session` belongs to Google/office identity and must not be reused for visitors. Therefore the proposed existing-identity session bridge and media route are specific missing integration work, not an existing capability or a second login. Scope any credential to the media route, retire it with the account lifetime, and independently verify ownership/access on each new request. Establish this before enabling unrestricted long-file playback/download. An alternative fetch-to-MediaSource or service-worker header-injection design introduces codec and worker-lifecycle complexity; it should not be the default for this site's existing PWA.

The gateway must stream rather than call `blob()`/`arrayBuffer()` on the full result. Preserve correct `200`/`206`/`416`, content length/range/type, suffix/open-ended range behavior and a consistent immutable version. Support HEAD metadata without a body, validators/If-Range where used, private no-store responses and authenticated attachment downloads. The current engine helper is a foundation; it does not implement ETag/If-Range handling in the inspected code. Do not forward arbitrary filesystem paths or redirect to a public storage URL. New requests must fail after access revocation; already downloaded bytes cannot be recalled. [MDN Range requests](https://developer.mozilla.org/en-US/docs/Web/HTTP/Guides/Range_requests)

## Progress and private worker connectivity

| Mechanism | Decision |
|---|---|
| Authenticated polling | Start here: reuse current bearer fetch/account abort handling, return authoritative state plus a monotonically increasing revision, back off when idle and reload state after reconnect. Browser visibility affects polling, not job execution. |
| SSE over authenticated fetch | Add if polling latency/load justifies it. Reconcile snapshots after interruption; handle token refresh and proxy buffering. Native EventSource only exposes URL/credential mode, so do not put tokens in its query string. |
| WebSocket | Defer until a bidirectional real-time requirement exists. Progress alone does not justify another persistent transport lifecycle. |

The SSE standard supports event IDs/reconnection; the inspected engine's [event formatter](/Users/hawzhin/HawaVoClean/src/hawavoclean/server/app.py:1209) emits event/data fields, while `seq` lives inside the status JSON. Its stream starts with a fresh snapshot. Do not claim durable event replay or Last-Event-ID support without implementing it. [HTML SSE standard](https://html.spec.whatwg.org/dev/server-sent-events.html)

An outbound-pulling worker is a good fit when an owner-controlled machine has intermittent availability: it claims an authorized durable job, renews its lease, stages fixed input/output paths, invokes the existing engine and publishes only the current attempt. The browser never depends on a connection to that machine. Offline means queued/unavailable, not silently failed or complete.

Cloudflare Tunnel is also **outbound-initiated**. The real distinction is that it routes requests to an origin, whereas job pulling consumes durable work without publishing an application route. Tunnel does not supply job persistence, per-user artifact ownership or protection from a sleeping host. Reuse an existing tunnel for a narrow trusted service boundary if the current topology already provides it; do not tunnel the entire local desktop API to website users. [Cloudflare Tunnel](https://developers.cloudflare.com/cloudflare-one/networks/connectors/cloudflare-tunnel/)

## Minimal client contract and admission tests

| Client operation | Contract |
|---|---|
| Start/resume upload | Owned source ID, allowed object identity and limits; resumable byte progress distinct from job progress |
| Finalize/plan | Verified source version plus instruction revision; planning has no render side effect |
| Accept/cancel job | Immutable source/plan references, idempotency key, authoritative job ID and legal transition; requested cancellation distinct from confirmed |
| Read progress | Current owner/access check, state revision and safe failure code; no local paths or internal exceptions |
| Preview/play/export | Artifact ID, immutable version, duration/channels/rate/byte size and media type; bounded authenticated preview or authenticated stream; no bearer playback URL |

Before rollout, verify with actual browsers and the real private worker:

- Interrupted upload, reload/reselection, token refresh, mismatched file identity, stale resume record and ownership rejection. A complete object is required before acceptance.
- Close the tab after acceptance; reopen and recover the job. Repeated submit and network loss do not duplicate work. Sleep/restart the worker and reject stale-attempt publication.
- iOS Safari, Android Chrome and desktop browsers: long low-bitrate media below the old encoded-size threshold, selected preview, rapid A/B, seeking, repeated file replacement and background/foreground transitions. Measure peak memory and time-to-preview; no claimed threshold is validated yet.
- Authenticated GET/HEAD, initial/middle/suffix/out-of-range reads, inconsistent upstream responses and interrupted downloads. An owner mismatch, revoked access or account switch must block the next read; logs, PWA caches and copied URLs reveal no private bytes or credentials.
- Preserve original/export duration, channel layout, sample-rate metadata and timeline mapping. A preview must not masquerade as the full result. Test unsupported/corrupt media without destabilizing other jobs.
- Run the existing local app's upload, local-file, playback and export flows after extracting any shared client code. The website adapter must not change local authorization assumptions by accident.

This assessment uses **12 primary sources**, linked where each affects a decision. They were accessed on 24 November 2026. The Range guide reports a 28 July 2026 update; other references include living standards and vendor documentation. An older stable protocol can remain the best fit: currency was checked, but novelty alone was not used as a selection criterion.
