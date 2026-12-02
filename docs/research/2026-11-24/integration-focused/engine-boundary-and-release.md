# Preserve HawaVoClean behind a website adapter

Research date: 24 November 2026. Proposal only; no application code or deployment changed.
Engine reviewed: `4932d7a7ee6dd42baac624e0fd65d8409c01e5fd`.

## Decision

Integrate the existing engine through a small private adapter. Keep website identity,
ownership, admission and delivery in the website backend. Keep audio processing,
its qualified capabilities and its local execution ledger in HawaVoClean. Do not
make an audio-model upgrade a prerequisite for the website integration.

An adapter is justified because the two applications have different identities,
file references and lifecycle contracts. This follows the separation described in
Microsoft's [adapter-layer pattern](https://learn.microsoft.com/en-us/azure/architecture/patterns/anti-corruption-layer).
It does not imply buying Azure or creating a separately deployed service for each layer.

## What can be reused

| Existing component | Reuse | Required boundary |
|---|---|---|
| Closed processing contracts | Translate a validated website plan into `ProcessingRequestV1` | Owner is derived from authenticated identity; browser cannot choose paths, execution host or credentials |
| Capability endpoint | Advertise only capabilities available on the assigned worker | Do not offer a feature merely because a model appears in upstream documentation |
| Local assistant | Existing rules/Ollama planner and closed operation schema | Cloud providers remain disabled; revalidate capability and plan revision before execution |
| JobManager | Durable local jobs, subprocess supervision, cancellation, idempotency and verified outputs | Map each website job to the stable local job; reconcile before resubmission |
| Audio processing and reports | Existing code, checkpoints, guard decisions and export settings | Return a filtered customer report and opaque artifact IDs, not raw paths or internal diagnostics |
| Selected React components | Preview controls, accessible player behaviour and useful studio controls | Inject website transport/auth; do not copy the desktop bridge or entire application bootstrap |

Local evidence: `src/hawavoclean/server/contracts.py:256` and `:358`,
`src/hawavoclean/server/app.py:2646`, `:3328`, `:3339`, `:3712`,
`src/hawavoclean/server/jobs.py:993`, `:1336`, `:1347`, `:1524`, `:1659`,
and `ui/src/bridge/index.ts:20`.

The current web bridge expects same-origin engine cookies and deliberately rejects
ordinary frontend development ports. `JobStatusResponseV1` contains output/report
paths. Neither is an appropriate website customer contract without translation.
The engine's public mode also lacks per-customer isolation; see the controlled
reproduction documented in [the earlier proposal](../../../hawzhin-app-audio-integration.md).

## Adapter options

| Approach | Benefit | Cost / decision |
|---|---|---|
| Private versioned engine HTTP API on the worker | Preserves existing validation, execution and cancellation; process boundary simplifies packaging | Preferred starting point. Run a dedicated service instance/state root, bind only loopback, and allow only adapter-controlled calls. No public proxy to the whole server |
| Direct Python integration | Avoids a loopback hop | Suitable if extracting a documented service facade is smaller than operating the API. Direct use of internal JobManager fields creates unnecessary coupling |
| CLI per website request | Simple demonstration | Poor primary integration: recreates lifecycle, retries, cancellation and publication that the server already handles |
| Whole desktop app in iframe | Fast visual demo | Does not solve customer ownership, auth, upload, navigation or long-file playback. Not the public product boundary |

Worker source import must use a supported managed-upload or trusted local-source
registration path, with explicit lifetime and cleanup. Do not write directly into
engine database tables or infer a local path from an untrusted filename. A website
job's source can outlive a local execution; preserve the private original for later
refinement and rehydrate it when local cleanup has removed the execution copy.

## Proposed customer API

Names below are design placeholders, not routes that already exist.

| Operation | Purpose and invariant |
|---|---|
| `GET /audio/capabilities` | Current supported operations and service availability, filtered to public capabilities |
| `POST /audio/sources` | Reserve an owned source and authorized upload destination; enforce size/storage allowance |
| `POST /audio/sources/:id/complete` | Verify stored object, actual size and media metadata before it becomes processable |
| `POST /audio/plans` | Interpret text against source ID, source revision and capability version; produce a short action summary |
| `POST /audio/jobs` | Admit an immutable validated plan; return 202 and an owned status URL; owner-scoped idempotency |
| `GET /audio/jobs/:id` | Current lifecycle, revision, truthful stage/progress, output IDs and recoverable errors |
| `POST /audio/jobs/:id/cancel` | Persist cancellation intent; repeated requests are safe |
| `POST /audio/jobs/:id/retry` | Explicit retry of an eligible failure; retain stable logical job with a new fenced execution attempt |
| `GET /audio/artifacts/:id` | Authorized preview, report or download; recheck current owner and access |
| `DELETE /audio/sources/:id` | Persist deletion intent, stop dependent work and make files inaccessible before physical cleanup completes |

The route prefix should follow the actual existing Core customer API convention.
Do not introduce another API origin solely to match these example names. Small
JSON control requests and direct-to-storage media transfers follow different paths.

Return an immediate acceptance and durable status rather than hold an HTTP request
open for inference. Polling is a valid first implementation; add the existing
authenticated event-stream facility when its identity and event contracts fit.
Microsoft documents this [asynchronous request/reply pattern](https://learn.microsoft.com/en-us/azure/architecture/patterns/asynchronous-request-reply).
Closing the tab or losing an event connection must not stop an admitted job.

## One job, three distinct records

These are separate responsibilities, not three competing queues:

1. **Website audio ledger:** authoritative customer ownership, requested plan,
   admission, attempt, retention, artifact manifest and usage settlement.
2. **Existing Restate workflow:** durable coordination, timeouts and recovery for
   an `AudioJob` lifecycle, using primitives supported by the pinned deployment.
3. **HawaVoClean ledger:** authoritative local execution state and output evidence.

Admission plus workflow dispatch intent belongs in one database transaction using
the existing outbox. The adapter claims only admitted work for its capabilities.
Initially claim one audio job per worker; do not bulk-fill a hidden local queue.

For each attempt, persist the external job ID, request hash, stable engine
idempotency key, local job ID, worker identity and lease/fencing generation. On a
lost response, query the local ledger before creating work again. If the worker is
unreachable, do not immediately run a second copy elsewhere. Lease expiry alone
does not prove the first process stopped.

Upload output into an attempt-specific private destination. Verify its manifest,
then atomically publish only if that attempt still owns the job and cancellation or
deletion has not won. Reject late results from old attempts. Usage settlement must
be idempotent; a queue acknowledgement is not proof of exactly-once execution.

Restate supports durable external completions through
[awakeables/workflow promises](https://docs.restate.dev/develop/ts/external-events).
Use the features available in the site's pinned versions, not every feature in
the rolling documentation. Worker completions terminate at the restricted Core
worker API; browsers and workers need no direct Restate administration access.

## Chat is an instruction layer

Keep the present local planner. Bind each response to the current account, source,
source revision and preceding plan revision. Convert follow-ups such as “less
aggressive” into a new immutable plan, preserving the earlier result.

Execute only allowlisted operations with validated parameters. A chat response
cannot select another user's object, an arbitrary URL, a shell command, a model
download or cloud execution. Unsupported requests produce an honest explanation;
they must not silently select a different processor. Present a concise action
description and ask a focused question only when the target is ambiguous.

MCP can later expose a carefully scoped audio tool to outside assistants. It is not
needed to connect the website's own chat to its own backend; its documented purpose
is [context/tool exchange between AI applications and servers](https://modelcontextprotocol.io/docs/learn/architecture).

## Integration acceptance, separate from model research

The initial success criterion is that website users receive the same supported
processing as the current app, with correct ownership, recovery and delivery.

- **Engine parity:** pinned engine/model/config on the same host; compare source
  digest, exact selected operation, sample rate, channel handling, duration,
  reports and audible result. Require identical output where deterministic;
  define tolerance/seed expectations for nondeterministic inference. Do not claim
  cross-hardware byte equality without evidence.
- **Two accounts:** exercise list/read/preview/download/cancel/retry/delete across
  identities; account switching aborts old requests and removes old playback URLs.
  Access revocation applies to API, storage and retained media sessions.
- **Interrupted work:** reconnect, duplicate submit, expired auth, worker restart,
  lost completion, cancellation racing completion and stale-attempt publication.
  Verify one committed result and one usage settlement.
- **Media:** interrupted/resumed upload with changed-file detection; invalid or
  truncated media; duration and memory limits; video import; authenticated seeking
  and download; mobile Safari/Chrome; expiration and deletion across all copies.
- **Operational fit:** measure queue wait, processing time/audio minute, failure
  rate and worker memory on existing fixtures and representative supported files.
  Bound admission to available capacity; do not promise an unmeasured turnaround.

Reuse current engine regression fixtures and add tests for the new integration
boundaries. A broad worldwide audio-model competition is a separate improvement
project and is not a release prerequisite for the unchanged engine.

Rollout controls should independently disable new admissions, keep status and
downloads available, and drain or explicitly cancel admitted work. A rollback of
the website should not orphan running jobs or delete previously published files.

## Evidence limits

This is a source and architecture review. No new end-to-end integration, load test,
quality benchmark or production deployment was executed. Final endpoint names,
database placement and delivery transport must match the verified deployed Core,
website and storage schema before implementation.
