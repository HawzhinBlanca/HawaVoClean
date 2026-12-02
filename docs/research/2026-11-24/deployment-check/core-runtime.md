# Actual Core runtime and control-plane capacity

Checked **24 November 2026, approximately 11:24–11:28 UTC / 14:24–14:28 Baghdad**.
Scope: read-only runtime inspection. No jobs submitted, no service restarted, no
configuration changed, no ad-hoc production SQL, no cloud-AI inference, and no
customer content inspected. Existing health endpoints perform their normal bounded
health checks; no new load test or monitoring collector was run.

## Finding

The proposed reuse foundation **really is running**, on this Mac's Docker Desktop:
Core, the green worker, PostgreSQL, Restate, nginx, Desk, cutout and Vector.
Its current control-plane load is light and its database/workflow dependencies are
connected. This supports a small separate audio module as a reuse candidate.

It does **not** establish unattended public-service availability or audio throughput.
All main containers started together at 10:30 UTC today. Current queue metrics show
no pending work but two pre-existing failed outbox commands. The Core and worker
health bodies are degraded even though their container health checks pass. Keep
audio's capacity, ownership and processing separate; do not rerun those unrelated
failed commands as part of the integration.

## Deployed revision, verified through independent runtime fields

| Component | Observed running identity |
|---|---|
| Core | `e46ac5bd2fa016567c5b52cc09e037a677f5cef4` |
| Green worker | Same `e46ac5bd2fa016567c5b52cc09e037a677f5cef4` |
| Restate | Image `ghcr.io/restatedev/restate:1.7.10` |
| Docker Engine | 29.9.3 on Docker Desktop, arm64 application images |

Core and worker revision agree across the image OCI revision label, container
`HAWA_BUILD_COMMIT` and actual HTTP health response. The image tags still contain
`canva-only-20260913`, but those mutable tag names do not describe the release date.
The images were built on 22 November at approximately 08:03–08:04 UTC and containers
created at 08:05 UTC. Git identifies `e46ac5bd` as the 22 November Release 15 seal.

Core image ID:
`sha256:4b5e6e5c6bd1ef6c7b3e836f5b08d769419a68f414a1f32fd80cba65a5a482b0`.
Worker image ID:
`sha256:40eba09775c390cdb133b49dfed1fd64b0534716a457434d5d2732f5bcf5a9c1`.

This corrects the previous research's uncertainty: the running backend is not the
24 November source candidate `29a33edaa`. Its release source is available under
`/Users/hawzhin/.hawa/releases/e46ac5bd2fa016567c5b52cc09e037a677f5cef4`.

## Observed health and work state

`GET http://127.0.0.1:8080/v1/health`, 11:27:06 UTC:

- HTTP 200; body **degraded**; elapsed approximately 55 ms for this one local request.
- PostgreSQL connected; disk writable; Restate connected; cutout connected.
- Restate probe: paused 0, backing off 0, failed 0, inbox 0, stuck 0.
- Existing design funnel idle; no parked client messages.
- The observed degradation is the existing design spending policy being **expiring**.
  This is unrelated to a new local-only audio operation and is not a reason to enable
  cloud AI or reuse the design budget.
- All nine reported background jobs had zero consecutive failures at this sample.
- Paid health probe status was **disabled**. Deployed source confirms the health
  handler reads existing provider-call evidence instead of sending an AI request.

The running worker's existing `/health`, 11:27–11:28 UTC:

- HTTP 200; body **degraded**; green deployment, background mode live.
- PostgreSQL connected, outbox active, automation-membership gaps 0.
- Outbox pending **0**, stale over five minutes **0**, failed **2**.
- No redrive, retirement or data repair was performed.

The worker's `/ready` returned nine bound services: `TaskWorkflow`, `TaskService`,
`ChatInbox`, `Delivery`, `TelegramSender`, `WahaSender`, `RequestLifecycle`,
`DesignRun` and `OfficeDecisionGateway`. The two legacy task names remain bound as
explicit refusal handlers in this deployed source. **No AudioJob service exists.**

`GET /v1/operations/slo` returned **401** without an administrator session. Its
source can return unmeasured data when no collector is configured, but that branch
was not observed. Therefore this report does not assert a measured SLO, zero
observations, or an availability percentage. Root investigation separately examines
existing public-uptime history; no collector was run here.

## Capacity snapshot

Docker's current VM reports **8 vCPUs and 21,731,454,976 bytes (about 20.24 GiB) of
memory**. This is the VM allocation, not the physical Mac's total memory.

Two low-impact `docker stats --no-stream` samples a few minutes apart:

| Service | Observed memory | Configured limit | Observed CPU range, Docker reporting |
|---|---:|---:|---:|
| Core | 170.2–170.7 MiB | 6 GiB | 0–0.05% |
| Green worker | 117.1–117.3 MiB | 2 GiB | 0.23–0.26% |
| PostgreSQL | 249.1–258.6 MiB | 4 GiB | 0.29–0.40% |
| Restate | 1.041–1.052 GiB | 3 GiB | 1.36–1.56% |
| Cutout | 2.277 GiB | 12 GiB | 0.01% |
| nginx | about 8.1 MiB | 256 MiB | 0% |
| Desk | about 16.0 MiB | 256 MiB | 0% |
| Vector | 147.1 MiB | 192 MiB | 0.01% |

The test PostgreSQL container was also running, using about 373 MiB of its 2 GiB
limit. Per-container CPU limits are Core 4, worker 4, PostgreSQL 2, Restate 2 and
nginx 1 CPU. Container limits are ceilings, **not reserved capacity**; their sum
exceeds the Docker VM's available memory. Do not infer spare model memory from
those limits or assume each container may peak simultaneously.

`df` inside PostgreSQL and Restate showed their shared Docker data filesystem at
259 G total, 84 G used, 162 G available, 35% used. These are tool-reported units.
Host storage and Apple unified-memory pressure are separate measurements assigned
to the audio-host inspection.

All five inspected primary containers had restart policy `unless-stopped`, zero
recorded container restarts, no current OOM-killed flag, and matching starts at
10:30:22 UTC. A daemon/host restart can restart these containers without proving an
application crash. Conversely, a zero restart counter does not prove continuous
availability. This report does not assign a cause to that common start time.

The current picture supports **light control-plane work**, not a claimed number of
audio users or audio minutes per hour. Audio inference has not been benchmarked
against simultaneous design work. The first audio worker should have explicit
one-job admission and resource budgets, with measured headroom before expansion.

## Integration seams confirmed against the deployed release

Comparing `e46ac5bd` with the previously reviewed `29a33edaa`:

- The Supabase member verifier, outbox repository, worker registration, dispatcher,
  outbox consumer, production Compose and automatic-account migration are unchanged
  in the inspected relevant files.
- The deployed customer code already supports automatic website-approved accounts;
  audio can reuse the verifier without requiring a design account/brand.
- Newer customer routes and customer-request logic differ. The customer SSE module
  present in the 24 November candidate is **not in the deployed release**. Keep
  audio progress on ordinary authenticated polling for the first bridge.
- The actual nginx bind-mounted configuration still caps customer bodies at
  **50,000,000 bytes**, forwards bearer identity, strips Cookie and lacks Range
  forwarding. It routes only the allowlisted customer namespace. A new audio route
  must be explicitly admitted; a whole-engine catch-all is not appropriate.
- The large-media recommendations remain necessary: resumable direct storage upload,
  bounded preview and an explicitly implemented authenticated streaming transport.

The native audio engine must remain outside the design worker's 2 GiB container.
Do not interpret reusing Restate/Core as running MLX inside that Linux container.

## Recommendation from this check

**Reuse of the actual Core/outbox/Restate foundation is technically credible for a
bounded pilot.** Current load does not justify buying a new workflow platform.
Add an independent audio namespace and lifecycle with separate storage/ownership,
quotas, worker credentials, retry records and publication rules.

However, an always-available public intake service should not depend on an
unqualified shared laptop. If the root availability/host inspection cannot establish
the required operating availability, the existing Supabase environment remains the
better place for durable audio admission and waiting work, with the private worker
connecting outbound. This avoids coupling website acceptance to the computer being
awake. That fallback is about availability and isolation, not CPU saturation.

Either option must keep HawaVoClean cloud AI disabled. Existing unrelated design
provider configuration was not changed; a disabled health probe does not mean all
existing website design providers are disabled. No AI calls were made by this check.

## Evidence method

- Read the vault operating rules and historical production runbook first. The old
  runbook's September release identity was treated as history, not live truth.
- Used formatted `docker ps`, filtered `docker inspect`/`docker image inspect`,
  `docker info`, two `docker stats --no-stream` samples and filesystem `df`.
- Read existing local Core health and worker health/readiness. Filtered responses
  to service status, aggregate counts, revision and timestamps.
- Compared scoped Git paths for deployed and proposed revisions; inspected actual
  bind-mounted nginx configuration and deployed health source before requesting it.
- No environment dump, credential output, raw customer logs, raw job payloads,
  production SQL, deployment, stress test or worker execution.

These are point-in-time observations and source comparisons, not an availability
guarantee or a processing benchmark.
