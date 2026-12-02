# Hosting and job systems for HawaVoClean on hawzhin.app

Research date: **24 November 2026**. All external sources below are official documentation or vendor pricing pages accessed on that date. Repository observations are against HawaVoClean `4932d7a7ee6dd42baac624e0fd65d8409c01e5fd`. This is research and a proposed design, not deployment or a performance benchmark. No accounts, paid resources, credentials or model calls were used.

## Recommendation

Keep hawzhin.app's existing website, login and database. Preserve its signed-in access policy; capacity limits must not introduce a new invitation or approval gate. Add a narrow user-owned audio job service and private file storage. Start with **one private Apple Silicon worker that pulls admitted jobs over outbound HTTPS**, running the existing HawaVoClean engine and local chat. Keep OpenAI and other hosted inference APIs disabled. Separate the worker's process and work directory from the user's desktop sessions. Website-specific source contracts are documented in [Native integration](website-integration.md).

This preserves the currently supported MLX vocal-separation path and avoids exposing the shared HawaVoClean HTTP server to customers. The office/home machine is suitable only for a bounded pilot after verifying spare capacity, sleep behavior, internet/power reliability and restart recovery. It is not automatically an always-available public service. A dedicated machine or approved rented GPU worker can follow measured demand; changing host requires model/backend parity testing.

This recommendation is a synthesis of the verified platform capabilities and current source. It is not a finding that one vendor is universally fastest or cheapest.

## Current source constraints

- `src/hawavoclean/server/jobs.py` already provides a durable single-worker FIFO scheduler, request-hash-bound idempotency, progress, explicit retries and process-tree cancellation. Its file owner lease protects one local job store; it is not a distributed per-job lease.
- `src/hawavoclean/separation/runtime.py:429` and `:463` explicitly mark MLX RoFormer unavailable on CUDA. `roformer.py` uses Apple Silicon MLX. A Linux GPU cannot run this adapter unchanged.
- `deploy/Dockerfile` installs `.[ui]` into a Linux Python image. That is not evidence that optional model environments, checkpoints, acceleration or equivalent quality are installed.
- `docs/web-deployment.md`'s generic “15–30×” processing claim is not a measured capacity estimate for the chosen website host. Never use it to size capacity or price minutes.
- The independent website isolation review found shared session authority and cross-session job/audio access. Therefore the private engine needs an ownership-enforcing public boundary; a tunnel or login page alone is insufficient.

## Platform comparison

| Option | Verified capability and practical implication | Recommendation |
|---|---|---|
| Existing Apple Silicon machine | Fits the current MLX runtime. Outbound worker polling does not need a public port on the machine. Availability and capacity remain local operational responsibilities. | **Pilot first**, one job at a time and low account limits. This is an architectural recommendation, not vendor evidence. |
| Dedicated rented Linux GPU | A persistent machine can retain model weights and warm processes. Runpod sells dedicated GPU Pods. Different backend, precision, codec libraries and hardware require qualification. | **Evaluate after CUDA parity**, especially for steady traffic or predictable preview latency. [Runpod pricing](https://www.runpod.io/pricing) |
| Modal serverless GPU | Python containers can scale down; startup and first-use initialization add latency. Warm-container settings trade cost for lower startup delay. CPU, RAM and GPU are priced separately. | **Strong candidate for intermittent paid demand**, after porting and measuring the exact pipeline. [Cold starts](https://modal.com/docs/guide/cold-start), [pricing](https://modal.com/pricing) |
| Runpod Serverless | Flex workers scale to zero; active workers stay running. Billing spans worker start through stop. Queue-based endpoints support asynchronous jobs. GPU classes can contain multiple device types. | **Alternative GPU candidate**; constrain hardware where reproducibility matters and benchmark cold/warm runs. [Billing](https://docs.runpod.io/serverless/pricing), [async requests](https://docs.runpod.io/serverless/endpoints/send-requests) |
| Cloudflare Workers | Good place for small authenticated requests and coordination. Standard Workers have 128 MB memory and bounded CPU execution, not a native Python/MLX model host. | **Keep for web/API coordination**, not these heavy audio models. [Worker limits](https://developers.cloudflare.com/workers/platform/limits/) |
| Cloudflare Containers | Runs Linux/amd64 images. Documented standard/default limits are up to 4 vCPU, 12 GiB RAM and 20 GB disk per instance; higher limits may be requested. Current instance table does not offer a GPU selection. | **Not the default full-quality engine host**. Potential CPU utility work later; not a drop-in MLX or CUDA replacement. [Architecture](https://developers.cloudflare.com/containers/concepts/architecture/), [limits](https://developers.cloudflare.com/containers/platform/limits/) |
| Supabase Queues | Postgres-native durable queue, visibility windows and archival. Fits the existing database stack. Its exactly-once statement applies within a visibility window, not to end-to-end processing effects. | **Use if the website needs a queue and lacks an established dispatcher**. Do not add it beside another equivalent dispatcher just for novelty. [Queues](https://supabase.com/docs/guides/queues), [API](https://supabase.com/docs/guides/queues/api) |
| Cloudflare Queues | At-least-once delivery, HTTP pull consumers outside Cloudflare and explicit acknowledgement. Pull consumers are suited to long tasks and controlled consumption rates. | **Good alternative**, but not an extra dependency if Supabase already owns dispatch. [Delivery](https://developers.cloudflare.com/queues/reference/delivery-guarantees/), [pull consumers](https://developers.cloudflare.com/queues/configuration/pull-consumers/) |

Rented infrastructure and third-party inference APIs are different decisions: on rented compute the owner deploys and controls the selected model/runtime; a hosted inference API chooses and operates its own service contract. Both may process uploaded customer data outside the owner's premises. Neither is currently authorized for deployment or spending. “Cloud chat disabled” must remain true regardless of future compute-host choice.

## Minimal durable execution contract

The website database should own the user-visible job, while the HawaVoClean local ledger owns execution on its worker. These records have different purposes; they must be linked and reconciled rather than both independently deciding whether to rerun work.

1. **Admit.** Authenticate the user, validate the closed operation schema, check source ownership and per-user limits, and reserve one job under a unique `(user_id, idempotency_key)` with a request hash. Reusing a key for different input returns conflict. The browser cannot submit host paths, commands, engine credentials or arbitrary URLs.
2. **Commit dispatch atomically.** Save the job and a dispatch record in one database transaction. If existing website dispatch already supplies this, reuse it. Otherwise use a narrow Postgres claim procedure or Supabase Queues plus a job ledger. Queue messages contain a job ID/revision, not audio bytes or credentials.
3. **Pull when ready.** One worker retrieves one admitted job through a restricted server-to-server endpoint. Claim it with `worker_id`, an expiring lease and a monotonically increasing attempt/fencing number. No public HawaVoClean endpoint or inbound worker tunnel is required for this design.
4. **Bridge to local execution.** Bind the external job/revision to a stable local idempotency key. Record the local job ID durably. On reconnect, query/reconcile the existing job before starting another. Decode and process inside a bounded child process using existing supervision.
5. **Heartbeat and cancel.** Extend the lease while work remains healthy. Cancellation is a durable desired state, not only a browser connection ending. The worker checks it, invokes existing process-tree cancellation, and reports the terminal result. Lost lease means stop or abandon publication; a stale worker cannot commit a result after a new attempt owns the job.
6. **Publish once.** Upload verified artifacts under an immutable attempt-scoped prefix, with checksums and model/config provenance. Atomically select that generation as the completed result only if the current attempt still owns the job and cancellation has not won the race. Acknowledge/archive the queue item after that commit. Duplicate delivery after completion returns the existing result.
7. **Recover.** Retry transient download/network/worker failures with bounded attempts and backoff. Do not retry malformed files, unavailable capabilities or memory failures indefinitely. Reconcile uncertain outcomes before rerunning; distinguish a failed operation from lost acknowledgement. Keep failed jobs visible and recoverable.

The above protocol is a design recommendation. Queue vendors do not implement its entire business transaction automatically. In particular, Supabase's destructive `pop` removes a message before processing; use a visibility-based read and acknowledge/archive after durable completion. Cloudflare's documented at-least-once semantics also require deduplication. [Supabase queue API](https://supabase.com/docs/guides/queues/api), [Cloudflare guarantees](https://developers.cloudflare.com/queues/reference/delivery-guarantees/)

For the first worker, one pending full-length job per user plus a bounded total queue is simpler than building a complex fairness scheduler. Short chat planning and previews should have a small controlled budget so a long upload does not make basic interaction unusable. Measure local model memory contention before allowing planner and audio inference to load concurrently. If demand justifies multiple workers, use capability labels (`apple_mlx`, `cuda`, exact model revision) and the same lease/publication contract rather than sharing the current local ledger across hosts.

## Upload and storage path

Prefer the site's existing private storage first. Supabase recommends resumable TUS uploads for files above 6 MB, unstable connections or progress reporting; the current example requires 6 MiB chunks. This matches large recordings and mobile networks. Upload directly to storage under an owner-scoped object key; the API creates the upload authorization and finalizes admission after checking actual size/checksum and decoded limits. [Supabase resumable uploads](https://supabase.com/docs/guides/storage/uploads/resumable-uploads)

For previews and results, preserve the website's authenticated Storage byte requests and local object URLs. Recheck the account before accepting bytes, abort requests on account change and revoke local URLs on exit. Do not introduce bearer playback/download URLs for customers. Internal worker-scoped transfer credentials are a separate boundary and must not be exposed to browsers or model processes. These rules come from the inspected website's existing private-media contract, as detailed in [Native integration](website-integration.md).

R2 is a later alternative if measured storage/download costs warrant it. Standard storage is listed at $0.015/GB-month plus operation costs and zero R2 internet egress fees. That does not make the overall system free: compute-provider transfers, website/database charges and retained model storage remain. Keep one authoritative object store for customer media, rather than copying all recordings into both services. An R2 migration would also need an authenticated-byte gateway preserving current account/access checks; it must not replace them with customer bearer URLs. [R2 pricing](https://developers.cloudflare.com/r2/pricing/)

Track originals, previews, stems, output files and scratch artifacts as one retention group. Deny access immediately after the retention deadline; perform physical deletion and reconcile incomplete uploads/orphan attempts separately. Do not promise exact deletion from a lifecycle rule alone. Avoid logging signed URLs, audio content, full local paths or free-form chat into broadly accessible infrastructure logs.

## Costs: verified prices, not an app quote

Prices checked **24 November 2026**, USD before taxes, discounts and plan-specific allowances. Prices and availability must be checked again before purchase. No workload was timed on these hosts.

| Resource | Official listed price | What it does not include or establish |
|---|---:|---|
| Modal L4 | $0.000222/GPU-second = $0.7992/GPU-hour | CPU, RAM, persistent storage, transfer and warm capacity; whether this GPU fits the desired model |
| Modal CPU / RAM | $0.0000131/physical-core-second / $0.00000222/GiB-second | Actual HawaVoClean allocation and peak usage are unmeasured |
| Runpod L4 Pod, listed configuration | $0.69/hour | Region/availability/offer selection, persistent storage and actual workload speed |
| Runpod 24 GB serverless class (L4/A5000/3090/MIG 24 GB) | $0.75/hour | Which permitted device is selected; initialization/idle are part of worker lifetime |
| R2 Standard | $0.015/GB-month; Class A $4.50/million; Class B $0.36/million | Compute charges and other providers' network charges |

Sources: [Modal pricing](https://modal.com/pricing), [Runpod pricing](https://www.runpod.io/pricing) (page dated 12 November 2026), [Runpod billing](https://docs.runpod.io/serverless/pricing), [R2 pricing](https://developers.cloudflare.com/r2/pricing/).

Use measured values in these calculations:

```text
seconds billed per successful job =
  processing + decoding/encoding + transfers while allocated
  + amortized cold initialization + warm idle allocation + retry overhead

compute cost per delivered audio minute =
  all billed compute costs / successful delivered audio minutes

monthly total =
  compute + persistent/model storage + customer media + operations/egress
  + website/database + monitoring + support/operating cost

dedicated/serverless break-even active hours =
  dedicated monthly fixed cost / equivalent serverless hourly cost
```

The break-even expression assumes equivalent throughput, quality and non-compute costs; otherwise compare cost per successful delivered minute. An illustrative fixed cost of $500/month versus $1/effective billed hour breaks even at 500 hours/month, about 68% of a 730-hour month. These are hypothetical inputs, not a quote or measured HawaVoClean economics. An always-warm single worker may cost more at low traffic, while scale-to-zero can make the first preview slower. Model loading often matters more than nominal container startup. [Modal initialization and warm capacity](https://modal.com/docs/guide/cold-start)

Do not set customer “unlimited” use or a price per audio minute until full job, preview, failure and rerun costs have been measured separately for cleanup, vocal separation and SAM extraction. Their costs need not be similar.

## Failures to test before public access

| Failure | Expected behavior |
|---|---|
| Two accounts guess each other's source/job/result IDs | No access, listing, cancellation or authenticated download of another account's bytes |
| Browser closes after submit / double click / timeout | One job; reopening recovers status and result |
| Worker sleeps, loses network or restarts | Honest queued/interrupted status; lease expiry; reconciliation before bounded retry |
| Old worker finishes after replacement | Stale attempt rejected at final publication |
| Cancel races with completion | One atomic terminal decision; no late result exposed as a successful cancelled job |
| Crash after result upload, before queue acknowledgement | Existing valid result reused; duplicate work/charging avoided; orphan artifacts reclaimed |
| Large, corrupt or misleading file | Actual decoded limits enforced; bounded disk/RAM/runtime; safe rejection |
| Capability disappears or host changes | Unsupported operation unavailable; no silent lower-quality substitute |
| Retention passes while a result page remains open | New authenticated byte requests fail; local URLs are retired; deletion reconciliation covers all artifacts. Previously downloaded copies cannot be remotely recalled. |
| Local chat model competes with audio model for memory | Admission/concurrency prevents overload; measured fallback is explicit |

## Staged host decision

1. **Now: design and qualification.** Confirm which existing website dispatch/storage components can be reused. Freeze worker/runtime capabilities and build the privacy/recovery tests. No hosting purchase is needed to settle the interface.
2. **Pilot: one private Apple worker.** Validate in staging, then preserve the established signed-in access policy with explicit bounded capacity and usage allowances. Enable only verified installed operations and measure p50/p95 queue wait, preview latency, runtime, failures, peak memory, CPU/GPU utilization and bytes stored/transferred. Report planned downtime honestly; do not add invitation approval.
3. **Public readiness: dedicated capacity.** Choose a dedicated Apple host if retaining MLX is the lowest-risk path; or qualify CUDA equivalents and compare Modal/Runpod on identical recordings. Obtain host/region/retention approval before moving customer audio.
4. **Scale only at a measured trigger.** Add a second qualified worker when observed queue delay or availability fails the agreed target. Keep one dispatch system and one publication contract. Defer Kubernetes, Redis/Celery, multi-cloud failover, a generic agent platform and a large workflow engine until a measured requirement justifies them.

## Evidence limits

This review verifies documented platform behavior and current advertised prices, not provider uptime, region availability, account-specific allowances, legal terms suitability, customer recordings, backend quality parity or real operating cost. Commercial hosting is an optional future decision; cloud inference remains disabled. Public-service ownership and deletion controls are required regardless of host.
