# Existing website and service integration map

Research date: 24 November 2026. Scope: read-only source inspection; no website, Core, worker, database, gateway, or deployment changes. This is an integration recommendation for the existing HawaVoClean engine, not a replacement audio-model programme.

## Recommendation

**Prefer a native Audio Cleaner page in hawzhin.app, a small independent audio module behind the existing customer gateway, and the existing PostgreSQL/outbox/Restate infrastructure. Keep HawaVoClean as the private native audio worker.** This avoids introducing another durable workflow service merely because the earlier report overlooked one already present.

Reuse infrastructure and authentication primitives, not Designer's job domain. Audio jobs must belong to the verified website user and have their own limits, states, files, and processing attempts. Do not make visitors choose a design brand, create fake design requests, route audio through ChatInbox/DesignRun, or reuse Designer's cloud-model budget. Keep cloud chat disabled.

This preference is conditional on verifying the deployed Core version and its spare capacity. Local source proves the implementation exists, not that this exact version is deployed or suitably available. If the existing office service cannot provide the required availability or must remain isolated from public audio load, use a narrow Supabase audio module with its own durable queue and the same native worker contract. Choose one job authority and one orchestration system; do not run Core and Supabase queues as co-equal controllers.

## Source identities and an important correction

| Source | Inspected identity | Qualification |
|---|---|---|
| Website | `/Users/hawzhin/Hawdesign/.worktrees/gemini-web-r16-pro-20261122`, commit `e76edd339842ddab95cc147694a52af1b3d8b7f5` | Clean checkout. Latest local `main` is `6688ca4a`; the auth, registry, private-media, routing and TTS files cited below are identical between main and this branch. No remote refresh or live parity check. |
| Current Core candidate | `/Users/hawzhin/Hawdesign/.worktrees/studio-craft-v4`, commit `29a33edaa615ae3791c071f44574a0270d428a64`, 24 November | Checkout has ongoing design work. The customer/auth, worker, outbox, gateway and compose files cited here were checked against HEAD and are unchanged. No edits performed. |
| Earlier Core release candidate | `/Users/hawzhin/Hawdesign/.worktrees/gemini-hawa-r16-pro-20261122`, commit `761a0363e23552dca14917d3cc33a5dfff4ae100` | Provides the 22 November comparison point; not asserted live. |
| Root Core checkout | `/Users/hawzhin/Hawdesign`, commit `1adf47abcc0e06e2a6a3aa6b1bb47ed2e076d9e6` | **Dated 14 October and lacks the customer API.** Its filesystem location must not be mistaken for the latest system. Staged user `.claude/launch.json` left untouched. |

In references below, `WEB` means the website checkout above and `CORE` means the current Core candidate above. Paths plus commit identify the evidence; deployment facts remain unverified.

## What already exists

### Website identity and navigation

The workspace already has one tools registry, `WEB/src/lib/workspaceApps.ts:10`, and authenticated routes under the existing layout in `WEB/src/App.tsx:82`. Add Audio Cleaner to those shared integration points and implement a sibling feature. Designer-owned frontend files do not need changes.

The current access rule is explicitly **signed in is in**. `WEB/supabase/migrations/20261116090000_signed_in_is_in.sql:1` documents and implements the truth table: a nonanonymous, nondeleted signed-in account works without a grant row; pending and approved grants work; declined/revoked grants fail. Preserve this rule, rather than inventing an approval waitlist.

`WEB/src/hooks/useAuth.ts:35` aborts work and advances a principal revision on sign-out/account changes. `captureAuthRequestOwner` at line 47 exposes that lifetime to feature clients. The new audio page should use this primitive for uploads, plans, job polls, previews and exports so a response started under one account cannot appear under another.

### There is already a website-to-private-Core gateway

Designer is not implemented as a Supabase edge audio-style worker. Its frontend calls an allowlisted API origin, with the workspace bearer token, `redirect: error`, `cache: no-store` and no cookies: `WEB/src/features/designer/api.ts:665`, `:798`, `:1820`. This is useful integration evidence, not a reason to modify that feature.

The intended topology is described in committed configuration:

`hawzhin.app browser → design-api.hawzhin.app → Cloudflare tunnel → loopback customer nginx listener → Core`

`CORE/infra/cloudflared/config.template.yml:29` routes only `/v1/customer/` on the customer hostname. `CORE/infra/docker/nginx.conf:342` separates public customer and Desk listeners from the office listener. The customer gateway strips incoming headers and forwards a small allowlist, sets `X-Hawa-Public-Gateway: customer`, and does not forward office proof or worker credentials (`:396`). Anything outside the customer prefix is refused (`:440`).

A new `/v1/customer/audio/...` namespace can use that existing ingress while being registered by a separate audio module. This is a namespace suggestion, not an existing endpoint. A new hostname, broad public proxy or exposure of HawaVoClean's local HTTP UI is unnecessary for the initial bridge.

### Core already verifies the same website identity

`CORE/apps/core/src/customer/supabase-member.ts:59` creates the verifier. It checks the bearer with the fixed Supabase `/auth/v1/user` endpoint, rejects anonymous/invalid identities, and calls `has_app_access` (`:107–125`). It distinguishes dependency failure from actual access denial. The verifier can be reused without using Designer's account or request methods.

An outdated first-line comment says a member still needs a customer/client grant. Executable current behavior is more recent: `CORE/apps/core/src/customer/customer-requests.ts:172` automatically provisions an unknown website-approved user, using migration `CORE/packages/db/migrations/131_customer_automatic_accounts.sql:13`. This creates an all-brands Designer account and never reactivates one explicitly disabled. Therefore it would be wrong to infer a fresh user-approval step from the old comment.

For audio, use verified `(issuer, subject)` ownership in a dedicated ledger. Avoid invoking Designer's automatic account provisioning merely to run an audio job: all-brand design membership is irrelevant to audio ownership. Retain an explicit audio disable only if an actual product requirement calls for it; website access revocation already applies.

### Durable orchestration already exists, but the old task entry point is retired

The committed production configuration pins Restate **1.7.10**, `CORE/infra/docker/docker-compose.prod.yml:279`; the lockfile resolves SDK **1.17.0**, `CORE/pnpm-lock.yaml:166`. These are source pins, not an observed running version. The compose comments warn that a 1.8 upgrade migrates partitions one way. No upgrade is needed to evaluate the audio bridge.

Current customer creation takes an account lock, checks an idempotency key/body hash, enforces admission, then inserts the request and outbox command in one transaction: `CORE/apps/core/src/customer/customer-requests.ts:911–951`. This is the right transactional pattern for audio, with audio-specific data and limits.

The outbox has durable claims and stale-holder protection. `CORE/packages/db/src/repositories/outbox.repository.ts:88` explains the claim token; `:161–185` claims due work using `FOR UPDATE SKIP LOCKED`; `:28–55` has bounded retry/backoff and distinct handling of long-lived commands. `CORE/apps/worker/src/outbox-consumer.ts:431` registers the actual command handlers.

The active design dispatch path is:

`customer.request.open → dispatchCustomer → ChatInbox/web:<account> → RequestLifecycle → DesignRun`

Evidence: `CORE/apps/worker/src/workflow-dispatcher.ts:40–58`, `CORE/apps/worker/src/index.ts:74–110`. **Do not reuse the old `TaskWorkflow` path** from the October root checkout. In current source it is a permanently refusing compatibility service (`index.ts:48–71`), and `task.created`/`task.dispatch` are explicitly retired (`outbox-consumer.ts:453–463`).

The reusable component is the durable substrate. Add a distinct `audio.job.start` command and `AudioJob` service, with short metadata references in the journal. Keep media bytes out of commands and Restate history. A native HawaVoClean process claims work through a narrowly authenticated worker interface; its lease, attempt and final result must be reconciled with the audio ledger. Do not issue it an office user token or unrestricted database credentials.

### Progress and quotas already have useful patterns

Current Designer supports an SSE hub with single-use 60-second tickets, periodic membership checks, ownership checks per event and bounded streams: `CORE/apps/core/src/customer/customer-stream.ts:1–13`. That is an implemented design pattern, not a generic event bus ready for audio. Its checks explicitly query design accounts, client grants and design jobs. For the first audio bridge, ordinary authenticated status polling is simpler; use an independent audio progress stream later if measurements justify it. Never send a reusable JWT in a query string.

Designer limits are design counts/concurrency plus office-wide and per-round budgets (`CORE/apps/core/src/customer/customer-requests.ts:635–648`), coupled to brand DNA. TTS independently has per-user rate limits, owner spend checks, atomic character reservation and refunds (`WEB/supabase/functions/tts/index.ts:174–212`). Reuse the reservation/settlement discipline, not either quota unit. Audio should reserve admitted duration, bytes and bounded compute work, enforce per-user and global concurrency, settle once, and release unused reservations when cancellation/failure is final. Metadata-reported duration is not sufficient until the private worker has decoded and validated it.

### Media storage needs an explicit integration choice

The website already reads private Supabase media with authenticated Storage downloads and then creates a local object URL. It verifies ownership before download and checks the current account after download: `WEB/src/lib/privateMedia.ts:4–20`. Preserve this behavior. `WEB/src/lib/uploadResumeStore.ts:1` and `package.json:68` supply TUS resume support, but their presence does not prove a new audio upload path is implemented.

This helper downloads the **whole file**; it is not authenticated HTTP Range streaming. A search of current website/customer code found no Supabase-identity-to-HttpOnly-cookie media bridge. Customer nginx explicitly omits Cookie (`CORE/infra/docker/nginx.conf:398`), and the Designer API omits browser credentials (`WEB/src/features/designer/api.ts:802`). Core does issue an office `hawa_session` cookie for Google sign-in (`CORE/apps/core/src/routes/auth.routes.ts:206`), but that is a different authority and must not become visitor audio access. Start with bounded authenticated preview blobs. Before promising long native-player playback or memory-efficient large-file download, implement and qualify a dedicated media transport using the existing Supabase identity, current ownership and revocation checks; do not invent a second login or substitute shareable bearer media links. A plain `<audio src>` cannot attach the app's arbitrary bearer header.

Core has a local content-addressed blob store with atomic file/database discipline (`CORE/packages/db/src/blobs/store.ts:1–17`) and authenticated response helpers (`CORE/apps/core/src/services/blob-response.ts:1–14`). However it currently allows only Ogg among audio types and caps blobs at 100 MiB (`CORE/packages/contracts/src/blobs.ts:9–28`). Customer uploads are buffered and capped at 50,000,000 bytes (`CORE/infra/docker/nginx.conf:387–391`). Its header allowlist does not forward TUS or Range headers. Customer binary responses currently buffer design images/downloads (`customer.routes.ts:239–287`). These are **not ready-made large-audio transport guarantees**.

For general visitor audio, the default integration should use an independent private audio bucket and authenticated resumable uploads, following the website's existing Storage ownership model. Core can retain the single authoritative job ledger and trusted artifact references while the native worker receives access only to the current job's objects. Validate every reference against verified user/job ownership; no caller-supplied fetch URLs. Storage completion and job creation are separate systems, so use finalize/reconcile plus orphan cleanup, not a fictional cross-database transaction. Private reads remain authenticated bytes, not bearer playback links. This does use remote storage; it must be accurately described separately from “audio AI runs on our private computer.”

If the product requires source audio to stay solely on the private machine, use dedicated local audio storage and a resumable authenticated upload module instead. Do not solve this by broadly raising Designer's upload cap or enabling generic headers. That alternative adds more transport and availability work and must be measured before selection.

## Core versus a narrow Supabase module

| Decision factor | Existing Core + separate audio module | Narrow Supabase audio module |
|---|---|---|
| Existing durable facilities | Reuses PostgreSQL, outbox, Restate, worker operations | Must introduce/qualify its own audio queue and job lifecycle |
| Website identity | Existing verified Supabase member primitive | Native Supabase identity/RLS |
| Product fit | New audio schema required; Designer schema is unsuitable | New audio tables fit the website naturally |
| Isolation | Needs separate audio capacity/budgets and no design-domain dependencies | Keeps audio control plane away from Designer releases |
| Private computer offline | Public Core may be unavailable if hosted on that computer; queued acceptance needs an available control plane | Can accept uploads/jobs while native worker is offline, within enforced limits |
| Best reason to choose | Confirmed live, maintained Core already available with capacity | Availability/isolation requirements outweigh avoiding another orchestration path |

**Decision gate before implementation:** identify the actual deployed Core commit/topology, uptime expectations, available native audio hardware and whether visitor uploads may use the existing cloud storage. If Core is on the same intermittently available workstation and the service must accept requests continuously, that is a concrete reason to choose the independent Supabase control plane. Do not assume an always-on Core because a production compose file exists. Do not claim “no cloud” while using hosted storage.

## Smallest credible implementation surface

These are proposed changes, not edits made in this research:

1. Website: new `src/pages/AudioCleaner.tsx` and `src/features/audioCleaner/` with its own API/types/state; register one route and one `workspaceApps` entry; extend private-media handling only as required. Use existing auth lifetime and private cache rules. Leave `src/features/designer/` and `src/pages/Designer.tsx` alone.
2. Core option: new `apps/core/src/audio/` routes/services and one route registration in `apps/core/src/app.ts`; new audio job/attempt/artifact/quota tables and repository; reuse the member verifier. No fake clients, design requests, brand DNA, Canva or model-gateway calls.
3. Durable execution: new audio service/dispatcher handler, plus the worker's explicit service registration. Current registration invariants require coordinated updates to `apps/worker/src/index.ts`, `apps/worker/src/services.ts:10` and `scripts/restate-bluegreen.ts:204`, and the service-list check. Keep all existing service names bound. An independent audio Restate deployment may be preferable if release coupling is unacceptable, while retaining the same existing Restate server.
4. HawaVoClean: add a small noninteractive adapter that accepts a pinned validated plan, executes existing engines in a per-job directory and reports bounded progress, cancellation and verified outputs. Keep its desktop web server private. Reuse its current planner/executor behavior; audio quality upgrades are a separate decision.
5. Storage: new private bucket/policies and bounded resumable transport, or an explicitly chosen local-only equivalent. Output and source cleanup need a recorded lifecycle. Do not write audio blobs into existing design artifact rows.

Before launch, the meaningful proofs are two-account isolation over every operation, sign-out/revocation handling, duplicate submission, crash/retry reconciliation, expired worker claim rejection, actual cancellation, quota races, storage cleanup, worker-offline behavior, representative large/mobile uploads and real preview/download playback. Current source checks did not run these audio integration tests because the integration does not yet exist.

## Conflicts and limits to carry forward

- Supersedes any advice to select a new queue before inspecting existing Core: Restate/outbox already exist.
- Supersedes any suggestion that the old `TaskWorkflow` dispatcher is the current integration seam: it is retired.
- The verifier's initial “needs customer/client grant” comment is stale against current automatic account behavior. Preserve the dated owner access rule.
- Existing private-media code is authoritative for playback; old TTS file comments mentioning signed URLs are not permission to introduce them.
- “Latest local branch,” “release candidate,” and “deployed” are distinct. No live database, release manifest on the running host, gateway or resource-capacity evidence was obtained in this source audit.
- Cloudflare Tunnel itself establishes outbound connections. A private worker's outbound job-claim interface is preferable for a narrow job-only authority boundary and independent buffering, not because tunnels inherently require inbound firewall ports.
- The recommendation does not imply permission to modify another team's active Designer work. The proposed audio module remains separate, with coordinated shared registration changes only when implementation is authorized.
