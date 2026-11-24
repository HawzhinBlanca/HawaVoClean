# Verified deployment and selected HawaVoClean integration plan

**24 November 2026 · Live checks approximately 14:24–14:35 Baghdad**

## Decision after checking the deployment

For the **public hawzhin.app audio feature**, use the existing hosted Supabase
environment for authenticated audio admission, private storage, durable job records
and a bounded claim queue. Connect one private Apple Silicon worker outbound to
execute the existing HawaVoClean engine and local chat planner. Keep the current
website frontend and login. **Cloud AI stays disabled.**

This selects the availability fallback in the earlier blueprint. The reason is now
observed: the existing Core/Restate backend runs on the same shared Mac as the future
audio worker, and that computer is currently on battery. Recent local watchdog
records also contain connectivity failures. Putting public audio intake on that
machine would make upload acceptance, job status and processing share its power and
network failure domain.

Core has spare capacity for small control requests; CPU saturation is **not** why
this recommendation changes. Its existing PostgreSQL/outbox/Restate foundation is
a credible private prototype option. Keep it serving its current design workload;
do not duplicate audio state between Core and Supabase or route audio through design
jobs. The new public feature should have one audio job authority.

This confirms the architectural direction. It is **not a public-launch capacity
certificate**: hosted quotas and full audio service throughput are not yet measured.

## What is actually deployed

| Component | Live evidence | Consequence |
|---|---|---|
| hawzhin.app frontend | HTTP 200; served bundle release marker `6688ca4a28f2`, matching known local main `6688ca4a28f255250348250f4d52874a077f949e` | Build the audio page into this existing React application |
| Frontend hosting | Cloudflare edge plus Lovable script/deployment-header evidence | Retain current hosting; do not assume Cloudflare Pages or migrate hosts for this feature |
| Customer backend | Deployed client points to `design-api.hawzhin.app/v1/customer`; anonymous request receives the expected `401 WORKSPACE_SIGN_IN_REQUIRED` | Existing gateway is reachable and protected; an audio service does not yet exist there |
| Core and design worker | Running image revision, build environment and health response agree on `e46ac5bd2fa016567c5b52cc09e037a677f5cef4`, built 22 November | The live backend is older than the 24 November candidate reviewed previously |
| Restate | Version **1.7.10** running locally in Docker Desktop | Existing workflow platform is real; no runtime upgrade is needed for its current use |
| Supabase authentication | Configured project's health returned HTTP 200, GoTrue 2.198.0 | Existing hosted identity is reachable; this does not establish database/storage capacity |
| HawaVoClean and local chat | Installed files/cached models exist; no running HawaVoClean server or Ollama listener found during inspection | A supervised audio worker must be implemented and started as a later change; this is not already a public audio service |

The frontend release marker is metadata from a served asset, not a byte-identical
reproducible-build attestation. The Core identity has stronger cross-checks from
running images and HTTP. No signed-in customer workflow or processing job was
executed in this audit. Exact methods and hashes are in the
[website report](website-runtime.md) and [Core report](core-runtime.md).

## Capacity and availability findings

| Resource | Observed state | What can be concluded |
|---|---|---|
| Physical audio host | Apple **M5 Max**, **18 CPU / 40 GPU cores**, **48 GiB memory** | Suitable hardware to qualify a bounded native audio pilot; not a measured public concurrency limit |
| Host memory headroom | Final sample reported **45G used, 1,703M unused and about 11G compressed**; CPU was **88.82% idle** | CPU has sampled headroom, but memory is already heavily used. Reclaimable/compressed memory is not a guaranteed model allocation; qualify headroom before starting public processing |
| Host storage | Approximately **797 GiB free** | Current local scratch space is ample for a small pilot; hosted storage is a separate allowance |
| Docker VM | **8 vCPU, 20.24 GiB memory** | Current website containers share this VM; native MLX audio should remain outside the Linux design-worker container |
| Core / worker memory | About **170 MiB / 117 MiB**, with low sampled CPU | Small control-plane requests are not currently resource constrained |
| Other production memory | Postgres about **249–259 MiB**, Restate about **1.05 GiB**, cutout about **2.28 GiB** | There is an existing workload to protect; container limits are ceilings, not dedicated reservations |
| Work backlog | Outbox **0 pending**, **0 stale**, **2 pre-existing failed commands** | No observed queue backlog; failed design commands remain unrelated and untouched |
| Docker data filesystem | Tool reported **162 G available** | Separate from host free space; neither number proves future media retention capacity |
| Uptime / power | Host booted at **10:29 UTC**; main containers started at **10:30 UTC**. IOKit reports external power disconnected and battery discharging | Shared-host availability is a real dependency. A short current uptime is not an SLA; continuous operation is not established |
| Audio runtime | Current qualified cleanup manifests are present; local chat is stopped; SAM/AudioGhost offline model files are absent | Offer only installed, verified operations once the worker is running; do not promise every sound-separation operation at launch |

The host inspection found no swap usage at the sample time. That does not prove
that simultaneous local AI, audio and design work will stay within memory limits.
See the [audio-host report](audio-worker-capacity.md) for detailed sampling and the
limits of retained historical render timings.

Two existing internal health bodies report **degraded** despite passing container
health checks: Core for an expiring design spending policy, and its worker for the
two failed commands. This audit did not alter the policy, retry those commands or
call a model. Their condition should not silently become an audio dependency.

### Recent availability evidence

The existing host-local watchdog log from 17 November through 24 November 11:26 UTC
contains **2,088 all-public-reachable lines and 93 problem lines**. A failing pass can
produce several lines. Customer API failures include HTTP 530/502 and connection
failures; some passes failed for the website, API and Desk together, consistent with
a possible local connection problem. These records do not identify every outage's
cause.

No gap exceeding 15 minutes was found between the parsed public-check log entries.
Nevertheless, this monitor runs on the same machine and is not an independent
availability measurement. **Do not turn these counts into an uptime percentage.**
The protected monthly SLO endpoint could not be read without an administrator
session. No new collector or watchdog run was started.

The sanitized aggregate is saved in [watchdog-history-summary.json](watchdog-history-summary.json).

### Capacity that remains unverified

Supabase CLI management access was not authenticated. Lovable project reads failed
through both available connections, and separate database-status and seven-day
analytics reads also returned connector errors. Therefore the actual hosted
database tier, connection headroom, storage bytes, egress allowance, upload limits,
live RLS configuration and visitor volume are **unknown** in this audit.

No load test or new audio render was performed on the production host. Retained
short-file render timings are not a sustained throughput or multi-user benchmark.
Do not publish users/hour, audio-minutes/day or unlimited file-size claims from
this evidence. Architecture can be selected now; numerical admission limits need
those measurements before public release.

## Selected architecture

```mermaid
flowchart TB
    U[hawzhin.app: upload, instructions, preview] --> A[Existing hosted login and audio API]
    U -->|Authenticated resumable upload| S[Private audio storage]
    A --> J[Owned audio jobs and bounded durable queue]
    W[Private Mac worker: initially one audio job] -->|Outbound claim, heartbeat, completion| J
    W -->|Job-scoped input and output transfers| S
    W --> L[Local chat planner]
    W --> E[Existing HawaVoClean engine]
    J -->|Owned status and result manifest| A
    S --> M[Authenticated preview and streaming delivery]
    M --> U
```

The hosted API validates identity and owns jobs; the local engine owns execution.
Persist their mapping and reconcile before retries. Use one queue/claim authority
within the hosted audio service. Confirm whether the existing project supports
Supabase Queues before selecting that implementation; a bounded atomic PostgreSQL
claim mechanism is an alternative, not another simultaneous queue.

The worker pulls only work it can execute and begins with **one audio job at a
time** as a conservative admission policy. This is a proposed limit, not measured
maximum capacity. Use per-user and global backlog/storage limits. Do not retain
unbounded uploads while the worker is offline.

When the Mac is offline, the website can retain accepted jobs and show “Waiting
for the private audio processor.” Preview and local chat interpretation also wait
for their required local runtime. Do not silently use a cloud model to compensate.
Users can retrieve already-published retained results through hosted authenticated
delivery without depending on the Mac.

Keep the current audio engine private, including its shared desktop server,
filesystem routes, shutdown and model-install operations. The browser receives
opaque owned source/job/artifact IDs. A late or cancelled attempt cannot publish
over a newer result. Cancellation must reach the real native process; duplicate
submissions must recover the existing job rather than spend compute again.

## Website and media details retained from research

- Add a normal **Audio Cleaner** page and tool-registry entry with the existing
  account lifecycle. Preserve signed-in access and account-switch cleanup.
- Use authenticated resumable uploads directly to a dedicated private audio bucket.
  Confirm live policies and quotas before creating the feature. Do not pass large
  audio through the current 50,000,000-byte customer proxy.
- Show a short, bounded before/after preview. Generate waveform peaks privately;
  do not decode an entire hour-long recording just to display its waveform.
- Implement authenticated Range streaming and downloads tied to the existing
  website identity. Whole-file Blob downloads, office cookies and shareable bearer
  links do not satisfy this long-media transport requirement.
- Start with authenticated polling for progress. The newer customer SSE module
  reviewed in source is not deployed; audio does not need it for its first release.
- Preserve the original and version each refinement. Define retention across
  originals, previews, outputs, partial transfers and worker scratch.

Hosted storage and job coordination are **not cloud AI**, but they do mean visitors'
audio is uploaded to a service. Describe that honestly. Cloud AI remains disabled
for HawaVoClean; unrelated existing design-provider configuration was not changed.

## Concrete implementation order

1. **Read the actual hosted project allowances and policies.** Resolve management
   visibility, record storage/database/egress limits, and set bounded admission.
   This is the remaining capacity prerequisite; do not provision or upgrade a plan
   merely to complete this audit.
2. **Build one owned job end to end.** Hosted source/job → outbound private worker
   → pinned existing engine → verified private output. Prove two-account isolation,
   repeat-submit recovery, cancellation and restart reconciliation.
3. **Add the native page, local chat and preview.** Bring up a dedicated supervised
   worker/runtime as an explicit implementation step; keep the user's desktop
   session separate. Verify no cloud-provider request occurs.
4. **Qualify power, memory, long media and conservative capacity.** Establish reliable
   external power and sufficient measured memory headroom before public processing.
   Test authenticated seeking and
   downloads on mobile/desktop; measure render time, peak memory, scratch and
   responsiveness under one representative audio job plus normal existing work.
   Use the results to set duration/file limits before raising concurrency.
5. **Release with honest availability.** Worker heartbeat, bounded offline backlog,
   retention/deletion, one-time usage settlement and an admission kill switch.
   Move processing to a dedicated always-on Apple host when continuous turnaround
   is required; the hosted API and job contract remain unchanged.

No new audio-model competition is required to connect the installed engine. SAM or
other unavailable capabilities can be added after their own local installation and
qualification; the website must not present them as ready merely because their
source adapters exist.

## What changed during this check

Only research/evidence documents and the required memory record were updated.
No application code, services, power settings, Docker allocation, production data,
model installation, credentials, cloud-provider setting or deployment changed.
No cloud AI request, customer upload, load test or processing job was submitted.

This document supersedes the earlier Core-first preference **for the public audio
feature**, based on live deployment and power/connectivity evidence. The earlier
systems comparison and ownership/media contracts remain applicable.
