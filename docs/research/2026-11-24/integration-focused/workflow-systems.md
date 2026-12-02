# Workflow systems for HawaVoClean inside hawzhin.app

Research checked **24 November 2026**. This document compares integration and job coordination systems, not audio models or GPU providers. It adds to the [existing hosting dossier](../hosting-systems.md). No services were provisioned, no paid calls were made, and no production configuration was changed.

## Decision

**First qualify reuse of the existing Core PostgreSQL/outbox/Restate foundation, through a separate audio service.** Do not buy or introduce another workflow platform merely because this feature is new. This recommendation is conditional on confirming which Core revision and dispatcher actually serve the website, that the existing service has capacity and operational ownership, and that audio receives its own customer ownership rules.

The current relevant Core source checkout is `/Users/hawzhin/Hawdesign/.worktrees/studio-craft-v4`, commit `29a33edaa615ae3791c071f44574a0270d428a64` (24 November). Its committed production Compose pins **Restate 1.7.10**; `apps/worker/package.json` and the lockfile identify **TypeScript SDK 1.17.0**. This is source evidence, not verification of the running production version. The existing dispatcher sends durable outbox commands with stable idempotency keys and requires a real invocation receipt. Its current `RequestLifecycle → DesignRun` domain concerns design requests: reuse infrastructure and patterns, not that business lifecycle for audio.

If Core cannot be reused for a documented reason, the smallest fallback is a narrow PostgreSQL claim/lease service in the already operated stack. Supabase Queues is one implementation option, not a second queue to add beside an already functioning Core dispatcher. Inngest Python Connect is the most relevant newly verified external alternative when managed workflow operations justify a new service. Cloudflare Workflows is a credible alternative when Cloudflare becomes the chosen coordination home. Temporal and Trigger.dev do not currently justify replacing the existing foundation for this one feature. These rankings are project-specific engineering judgments.

## Comparison at the research date

| Candidate | Private Python worker / long audio job | Retry, cancellation and version behavior | Added operational burden and fit |
|---|---|---|---|
| **Existing Core + Restate** | Keep Restate calling the reachable Core adapter; a private Mac worker pulls assignments outbound. Adapter durably waits for verified completion, with reconciliation. Restate's normal service dispatch is push, so it does not itself solve reaching a laptop behind NAT. | Journals preserve completed steps. External submit/publish still need idempotency. Durable completion promises plus timers work for the boundary. Cancellation must also reach the engine. Immutable deployments keep retries on their original endpoint. | Best conditional fit: infrastructure already present in current source. Requires an audio namespace, customer contract, lease bridge and production qualification. No Restate upgrade is required merely to add audio. |
| **PostgreSQL claim/lease or Supabase Queues** | Worker claims only when its engine is ready. Long compute occurs outside the database transaction. Queue visibility is a delivery lease, not a native-process execution lock. | Build explicit status, heartbeat, cancellation, retry classification, fencing and reconciliation. Queue delivery does not provide workflow replay/versioning. Persist protocol and engine revisions. | Smallest fallback if the existing dispatcher is unavailable or unsuitable. Prefer one authority in Core or Supabase; do not create parallel customer job ledgers with conflicting ownership. |
| **Cloudflare Workflows + HTTP-pull Queues** | Workflows coordinates; HTTP-pull Queues lets an external Python process fetch work. Unlimited step wall time is not unlimited CPU or MLX execution. Audio stays on a qualified worker. | Durable step retries and waits; Queues is at least once. Terminating orchestration must also request engine cancellation. Application owns idempotent external effects and in-flight revision compatibility. | Good fit only if coordination moves to an already operated Cloudflare backend. Adds workflow state and queue infrastructure beside Core. Durable Objects can serialize state per named object but are optional, not another necessary layer. |
| **Temporal, self-hosted or Cloud** | Native Python workers poll task queues outbound. Wrap engine submission/monitoring in normal Activities, with heartbeats and deadlines; keep model computation outside deterministic Workflow code. | Long Activities can heartbeat progress and receive cancellation. Retries can repeat Activity effects. Pinned/Auto-Upgrade Worker Versioning supports deliberate rollout; retained old workers or replay-safe migration still matter. | Strong for a larger multi-service workflow estate. A self-hosted production service adds operational responsibility; Cloud removes some platform operation, not Python-worker hosting. Duplicates current Restate capability for this integration. |
| **Inngest + Python Connect** | Current docs explicitly support Python outbound WebSocket workers. Requires a long-running process. Python worker concurrency exists, but defaults to unlimited: explicitly cap the pilot at one engine job. | Durable steps, waits, retries and controls. Cancellation acts between steps; it cannot kill a running audio subprocess. Standard Python orchestration replays handler code and reuses recorded step outputs. | The strongest alternative when outbound connectivity plus managed workflow UI is the deciding need. Still introduces a new control plane and requires an engine cancel/lease bridge. Cloud workflow service is not cloud AI, but neither is automatically authorized to activate. |
| **Trigger.dev v4** | Python support executes scripts from TypeScript tasks through a build extension. A development interpreter path does not preserve a Mac interpreter in production. Packaging Python does not supply Apple MLX/GPU parity. | Long-running tasks support configured maximum duration. Retries still require idempotent submission/publication. Validate runner/subprocess cancellation and deployed task versions before selection. | Useful when a product already uses Trigger tasks. Here it adds a TypeScript wrapper and platform migration. Self-hosting includes dashboard, Postgres, Redis, supervisor and runners; it is not just installing a Python library. |

The comparison describes available capabilities, not a benchmark or a claim that any vendor is universally best. Source details and consequential limitations follow.

## What the latest developments actually change

### Restate: useful improvements, with a real existing-version constraint

Restate **1.8 was announced 15 October 2026**. Virtual queues are enabled by default, and existing clusters undergo scheduler migration. The release improves visibility into why work waits and supports concurrency controls. Its announcement still describes rate limits, priorities and capacity controls as future additions; do not plan the pilot around those features as shipped. Restate dispatches to registered service endpoints rather than waiting for an ordinary worker task-queue poll. [Restate 1.8 announcement](https://restate.dev/blog/announcing-restate-1-8)

The release notes require all nodes to reach at least **1.7.3** before 1.8 and describe a per-partition migration interruption. Core's Compose already deliberately pins 1.7.10 and warns that 1.8 needs testing on a copy of `restate_data`. Keep that separation: audio integration should not silently become a workflow-runtime migration. Also verify SDK compatibility before adopting examples from today's documentation, especially newer signal/coroutine APIs. [Official Restate releases](https://github.com/restatedev/restate/releases)

Restate's awakeables and workflow promises support a durable external completion boundary; waiting handlers can suspend. A shared completion handler can resolve a workflow promise while its run handler waits. An exclusive Virtual Object handler that waits can block other calls to that object, so cancellation/status admission must not depend on acquiring that same blocked handler. Use primitives available in the pinned runtime/SDK, and pair the wait with a durable deadline plus database reconciliation. [External events](https://docs.restate.dev/develop/ts/external-events)

The critical guarantee is narrower than “audio runs once.” If a service loses its Restate connection during an external operation, the old operation can continue while a new attempt starts. Restate explicitly documents this, offers attempt-abort signaling, and still requires idempotency for effects already delivered. Therefore record a durable engine job ID before waiting and query it on uncertain retry; never blindly resubmit an expensive audio operation. [Durable steps](https://docs.restate.dev/develop/ts/durable-steps)

Registered immutable endpoints allow retries to remain on their initial deployment; old endpoints must remain available until their work drains. Virtual Object state still needs compatible schemas. Pin the **external engine/runtime/recipe revision as well**, because workflow-code pinning does not pin whichever model installation a Mac happens to run. [Restate versioning](https://docs.restate.dev/services/versioning)

### PostgreSQL/Supabase: useful transport, not a replacement for job semantics

Supabase Queues is built on `pgmq` and documents exactly-once delivery **within a customizable visibility window**. A worker can finish an artifact and crash before acknowledgment; a later delivery can then repeat the attempt. That is why the existing dossier's lease, fence, artifact verification and acknowledgment-last rules remain necessary. [Supabase Queues](https://supabase.com/docs/guides/queues)

Plain PostgreSQL also supports `FOR UPDATE SKIP LOCKED` for queue-like consumers. Its role is an atomic, short claim transaction; commit the lease and release the database lock before audio begins. This is a feasible narrow bridge using an existing database, not a reason to hold a SQL transaction open for an hour or write a general workflow platform. [PostgreSQL locking clauses](https://www.postgresql.org/docs/current/sql-select.html)

### Cloudflare: long waits are supported; heavy audio is still elsewhere

The Workflows limits page, updated **10 November 2026**, distinguishes unlimited wall time per step from active CPU limits: paid steps default to 30 seconds of CPU, configurable to five minutes. Non-stream step results and events are limited to 1 MiB. Pass private object references and small manifests, not audio blobs, through workflow histories. [Workflows limits](https://developers.cloudflare.com/workflows/reference/limits/)

HTTP-pull Queues supports external environments and languages and specifically identifies long-running or consumption-limited work as a use case. This fits a private Python worker, but creates another transport to operate if Core already dispatches reliably. Queue delivery is at least once. [Pull consumers](https://developers.cloudflare.com/queues/configuration/pull-consumers/), [delivery guarantees](https://developers.cloudflare.com/queues/reference/delivery-guarantees/)

Durable Objects supply named coordination with colocated strongly consistent storage. They can be useful for per-worker slots or interactive sessions, but they retain Worker-like execution limits. Adding a Durable Object, Queue, Workflow and Core record to one simple job would create more state to reconcile; select the minimum required primitives. [Durable Objects](https://developers.cloudflare.com/durable-objects/concepts/what-are-durable-objects/)

### Inngest: Python Connect is a real current option

Current Connect documentation requires Python SDK **0.5.0+** and the Connect extra; worker concurrency requires **0.5.12+**. It uses a persistent outbound connection and supports long-running workers rather than ordinary request-limited serverless runtimes. Its unlimited default concurrency is unsuitable for the present single-engine pilot. These are minimum feature versions, not a recommendation to pin an old version. [Connect requirements and concurrency](https://www.inngest.com/docs/durable-execution/deploying-functions/connect)

Cancellation happens between steps. A finish timeout does not interrupt the external operation already running inside a step. Thus putting a 40-minute audio render in one step without an independent cancellation channel would make the website's Stop button misleading. Python currently uses standard replay-based orchestration, whereas current TypeScript SDK v4 adds checkpointing; do not assume feature parity. [Cancellation and timeouts](https://www.inngest.com/docs/durable-execution/guides-and-advanced/cancellation/timeouts), [durable workflow execution](https://www.inngest.com/docs/durable-execution/durable-workflows)

### Temporal and Trigger.dev: credible, but not reasons to replace working infrastructure

Temporal's long-running Activity pattern explicitly uses heartbeat timeouts and progress payloads; cancellation reaches Activities on heartbeats. A missed heartbeat can permit another attempt, so resource fencing remains important. Worker Versioning offers pinned workflows or automatic upgrades with replay-safe code requirements. Production self-hosting and the local development server are separate deployment choices. These capabilities are useful if workflow complexity outgrows the present foundation, not proof that another engine is required now. [Activity failures](https://docs.temporal.io/encyclopedia/detecting-activity-failures), [Worker Versioning](https://docs.temporal.io/worker-versioning), [self-hosted service](https://docs.temporal.io/self-hosted-guide)

Trigger's Python extension adds scripts/dependencies to a task build and runs them through its TypeScript task API; `devPythonBinaryPath` has no effect in production. Its current self-hosting guide says v3 tasks are end of life, 4.5.0 is the last version supporting them, and later versions reject v3 triggers/deploys. The guide also lists checkpoints, automatic scaling and warm starts as Cloud-only. This materially weakens a casual “self-host Trigger and keep everything the same” proposal. [Python extension](https://trigger.dev/docs/config/extensions/pythonExtension), [self-hosting and v3 end of life](https://trigger.dev/docs/self-hosting/overview), [maximum duration](https://trigger.dev/changelog/max-duration)

## Recommended integration boundary

```mermaid
flowchart LR
    A[Signed-in hawzhin.app visitor] --> B[Core audio API\nowner checks and job record]
    B --> C[Existing transaction and outbox]
    C --> D[Separate AudioJob orchestration\nexisting Restate if qualified]
    D --> E[Claimable engine assignment]
    W[Private HawaVoClean worker] -->|outbound claim, heartbeat, completion| E
    W --> X[Existing local audio engine]
    W --> S[Private audio storage]
    E -->|verified terminal receipt| D
    D --> B
    B -->|owned status and result manifest| A
```

This is an inferred design, not implemented behavior. The claimable assignment is a boundary inside the selected authority, not a proposal for a second general-purpose queue. Restate coordinates a job; it does not replace the existing engine's local execution record. Store the relationship among customer job, orchestration invocation, assignment attempt and local engine job explicitly.

1. **Admit atomically.** Validate the customer and supported request, reserve its job ID, and write the dispatch command in the same transaction. Use an owner-scoped idempotency key plus request hash; reject same-key/different-request reuse.
2. **Claim narrowly.** The worker requests one capability-matched assignment when ready. Its lease has a monotonically changing fencing generation. A timeout means the server is uncertain about execution, not that the old process has stopped.
3. **Reconcile before resubmitting.** Persist the local engine job receipt. On network or worker restart, inspect that durable local record and the remote attempt record. Do not allocate a replacement until the overlap policy and fencing protect publication.
4. **Cancel durably.** Record the customer's desired cancellation in the authoritative job. Worker heartbeat/poll delivers it to the local engine; acknowledge actual stopping separately. A completion/cancel race uses one transactionally checked terminal transition. Orchestration cancellation alone is insufficient.
5. **Publish once visibly.** Upload attempt-specific artifacts, verify them, then conditionally publish one manifest for the winning generation. A stale worker cannot publish or overwrite a newer result. Acknowledge/complete the dispatch after the receipt and manifest are durable.
6. **Keep media out of orchestration.** Workflow histories contain identifiers, recipe revisions and small receipts. Preserve the site's authenticated private-media contract; do not turn callback tokens or internal artifact paths into public download URLs.

## Decision gates before implementation

The next proof should be small and use synthetic audio. Confirm the currently deployed Core/website revision and live dispatcher; qualify a separate audio contract and customer scope; prove a private worker can complete a job without exposing its desktop server; test duplicate dispatch, dropped completion, restart, lease expiration and cancellation races; then drain an in-flight job through a version rollout. These tests decide whether existing Restate reuse works. They are more informative than adopting another vendor on the strength of its feature list.

Only reopen the platform choice when a concrete gate fails: unavailable Core ownership or uptime, unsuitable customer isolation, unmanageable outbound bridge, unsupported deployment compatibility, or measured scheduling requirements. Do not use the absence of a new product name as evidence of missing capability.

## Local evidence

- Current Core source: `/Users/hawzhin/Hawdesign/.worktrees/studio-craft-v4`, commit `29a33edaa615ae3791c071f44574a0270d428a64`; production runtime pin and migration warning in `infra/docker/docker-compose.prod.yml:280–284`; SDK manifest in `apps/worker/package.json:18` and lockfile resolution at `pnpm-lock.yaml:166`.
- Existing dispatch receipt/idempotency boundary: `apps/worker/src/workflow-dispatcher.ts:1–93`; actual request lifecycle must remain separate from audio semantics.
- Parent investigation: current customer request write plus outbox enqueue in `apps/core/src/customer/customer-requests.ts:947–951`; customer account provisioning at `:172–176`; retired TaskWorkflow handling at `apps/worker/src/index.ts:48–71`. These references document a reuse candidate, not proof the live environment is running this revision.

All external links above are primary official documentation, repositories or release announcements accessed on 24 November 2026. Current documentation may describe features newer than the installed versions; implementation must use pinned-version verification.
