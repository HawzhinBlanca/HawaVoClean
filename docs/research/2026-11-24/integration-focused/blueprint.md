# HawaVoClean inside hawzhin.app: integration research and recommended blueprint

**24 November 2026 · Research and proposal only · No integration deployed**

**Live-deployment decision now available:** the subsequent
[deployment check and selected plan](../deployment-check/confirmed-plan.md) identifies
the actual website/Core releases and host capacity. It selects the hosted Supabase
fallback for public audio admission/storage, with a private Mac worker, because the
existing Core shares a battery-powered workstation and its network availability.
This supersedes the Core-first preference below for the public feature. Source
comparison and engine/media contracts remain useful; hosted quotas and measured
public processing capacity remain release gates.

## Recommendation

Add HawaVoClean as a native **Audio Cleaner** tool in hawzhin.app. Reuse the website's
login, navigation and private storage. Prefer its existing Core backend and durable
workflow infrastructure, with a separate audio module. Keep the current HawaVoClean
engine on a private Apple Silicon worker and connect it through a small adapter.
Keep cloud AI disabled.

This recommendation is based on current official systems documentation and the
actual source of both applications. It supersedes the earlier model-heavy plan for
this integration decision. Audio-model improvements remain a separate optional
workstream; they are not prerequisites for putting the current app on the website.

The one platform decision still requiring deployment evidence is **whether the
existing Core backend is continuously available and has capacity for this feature**.
The preferred reuse path is concrete below. If that evidence fails, use the existing
Supabase platform for a narrow audio job service instead. Do not operate both as
competing job controllers.

## What the investigation found in your systems

| Finding from inspected source | Consequence for the integration |
|---|---|
| Both products already use React; the website has a protected workspace and tool registry | Add one normal feature page, proposed `/audio-cleaner`; a frontend rewrite, iframe or separate login adds little value |
| Current Core already has PostgreSQL, a transactional outbox, Restate and workers | Qualify reuse before adding Temporal, Inngest, Trigger.dev or a second queue service |
| The current customer workflow is `ChatInbox → RequestLifecycle → DesignRun`; old `TaskWorkflow` is retired | Create a separate `AudioJob` lifecycle; do not turn audio into a design request or require brand/client setup |
| Website membership is already verified in Core | Reuse the Supabase identity verifier and preserve signed-in access unless revoked/declined; audio ownership does not require Designer membership |
| Existing Core ingress accepts small customer requests, with a 50,000,000-byte body cap; its blob contract is limited | Use the existing ingress for JSON control only; large audio uploads go directly to a private audio bucket |
| Existing private playback downloads entire files; no compatible customer cookie/Range bridge was found | Keep previews bounded; implement authenticated streaming before promising unrestricted long-recording playback/download |
| HawaVoClean already has versioned contracts, a local planner, cancellation, durable jobs and verified artifacts | Preserve these behind an adapter rather than recreate the audio engine in the website |
| Current `--web-public` is not a customer isolation layer | Keep all raw engine endpoints private and expose only owner-scoped audio operations |

Evidence is pinned to HawaVoClean `4932d7a7`, website `e76edd33` (relevant files also
checked against local main `6688ca4a`), and Core `29a33edaa` dated 24 November. The
root Core directory is an older 14 October checkout; relying on its location would
have produced an outdated architecture. These are **source identities, not proof
of the running production release**. See the [existing-system map](existing-system-map.md).

## What current worldwide systems research changes

| System / current development | Assessment for this project |
|---|---|
| **Restate 1.8**, announced 15 October 2026, enables its virtual-queue scheduler by default | Useful improvements, but Core source deliberately pins 1.7.10 with SDK 1.17.0. Keep the audio feature separate from that runtime migration; use compatible existing primitives. [Release](https://restate.dev/blog/announcing-restate-1-8) |
| **Inngest Python Connect** now supports persistent outbound Python workers and explicit concurrency | A credible managed alternative if running workflow infrastructure becomes the problem. Its default unlimited concurrency must be capped, and cancellation still needs to reach the audio subprocess. [Official documentation](https://www.inngest.com/docs/durable-execution/deploying-functions/connect) |
| **Cloudflare Workflows and HTTP-pull Queues** support durable coordination and external workers | Strong option when Cloudflare is the chosen backend. Long wall time does not mean unlimited CPU or MLX support. It would duplicate existing coordination here. [Limits](https://developers.cloudflare.com/workflows/reference/limits/), [pull consumers](https://developers.cloudflare.com/queues/configuration/pull-consumers/) |
| **Temporal** has native Python workers, heartbeats and workflow versioning | Capable, but replacing existing Restate for this one feature adds a second workflow platform. [Worker versioning](https://docs.temporal.io/worker-versioning) |
| **Trigger.dev v4** has Python script support; self-hosting has a larger service stack and different features from Cloud | Does not preserve the current Apple runtime merely by packaging a Python task. No clear advantage over a narrow adapter here. [Python extension](https://trigger.dev/docs/config/extensions/pythonExtension), [self-hosting](https://trigger.dev/docs/self-hosting/overview) |
| **Supabase/PostgreSQL queues** fit the website's existing identity/storage platform | Best fallback if Core's availability or isolation makes reuse unsuitable. Visibility guarantees still need job idempotency, recovery and stale-attempt rejection. [Supabase Queues](https://supabase.com/docs/guides/queues) |

The selection criterion is compatibility, reliability and added operating work,
not which product has the newest name. This is a project-specific recommendation,
not a measured global ranking. Full comparison: [workflow systems](workflow-systems.md).

## Visitor experience

1. Open **Audio Cleaner** using the normal website account.
2. Upload audio or video; interrupted transfers can resume.
3. Ask naturally: “Clean the noise and keep my voice natural.”
4. Read the short proposed action and hear a selected before/after preview.
5. Process the recording, leave the page if needed, and return to its status/result.
6. Download or refine it: “Less aggressive” creates a new version and keeps the
   original intact within the retention period.

Do not require visitors to choose a model, runtime or hardware. Offer only operations
that the current worker actually supports. Ambiguous targets need a short question;
unsupported tasks need a clear explanation. Chat interprets intent through the
existing local planner; trusted application code validates and executes the plan.

## Recommended architecture

```mermaid
flowchart TB
    U[hawzhin.app Audio Cleaner] -->|Existing login; small requests| A[Dedicated audio API in Core]
    U -->|Authenticated resumable upload| S[Private audio storage]
    A --> J[User-owned audio jobs and artifacts]
    J --> O[Existing transaction and outbox]
    O --> R[Separate AudioJob workflow in existing Restate]
    R --> B[Restricted worker assignment interface]
    W[Private Apple worker] -->|Outbound claim and progress| B
    W -->|Job-scoped transfers| S
    W --> E[Existing HawaVoClean engine and local planner]
    E --> W
    W -->|Verified completion| B
    B --> J
    J -->|Owned status| A
    S --> M[Authenticated media delivery]
    M -->|Short preview or streamed result| U
```

This is a proposed design. The audio API and assignment/media interfaces do not yet
exist. The worker claims only when ready, initially one audio job at a time. It does
not expose the local desktop server, Ollama, model installation or shutdown routes.
The existing customer gateway can carry the small control API; a separate broad
public tunnel to HawaVoClean is unnecessary.

**Three records have distinct jobs:** the website ledger owns customers and results;
Restate coordinates durable work; HawaVoClean owns local execution. Persist their
mapping. On uncertain retries, inspect the existing local job before submitting
again. Only the current attempt may publish a result. Cancellation must reach the
real processing process, not merely stop the progress display.

Admit the job and its dispatch intent in one database transaction. Store media in
private storage and finalize it separately after verification; storage upload and
database admission do not share an imaginary transaction. Reconcile abandoned
uploads and clean them up. Keep media bytes out of workflow histories.

See [engine boundary and release contract](engine-boundary-and-release.md) for the
proposed API, ownership fields, recovery protocol and adapter trade-offs.

## Uploads, playback and privacy

**Uploads:** use authenticated resumable TUS transfers directly to the existing
storage service, into a dedicated private audio bucket. Current Supabase guidance
uses its direct storage hostname and 6 MiB chunks. Reuse the account-scoped resume
store, with file-identity verification; same filename/size/date alone is not proof
of the same content. Finalize only a complete, owned, validated source.
[Supabase upload guidance](https://supabase.com/docs/guides/storage/uploads/resumable-uploads)

**Preview:** use bounded selected intervals and authenticated private bytes, which
fit the website's current policy. Produce waveform peaks on the worker. Do not
decode a long recording in the browser just to draw its waveform.

**Full result:** add an authenticated streaming gateway with byte ranges, tied to
the existing Supabase identity and current access checks. A native audio element
cannot attach the website's bearer header, and the current customer gateway strips
cookies. This needs a deliberate existing-identity session bridge or another
qualified authenticated streaming transport. The office Google-login cookie is not
the visitor's identity. Do not substitute public or bearer-link playback.

The memory reason is concrete: an hour of 48 kHz stereo Float32 audio occupies about
**1.29 GiB per decoded track**, or **2.58 GiB for original plus cleaned**, before
extra buffers. A small compressed file is therefore not a safe browser-memory
limit. This is a calculation, not a measured device crash. Full streaming and
bounded comparisons address different needs. [Web Audio decoding](https://developer.mozilla.org/en-US/docs/Web/API/BaseAudioContext/decodeAudioData),
[byte-range delivery](https://developer.mozilla.org/en-US/docs/Web/HTTP/Guides/Range_requests)

**Local first:** the AI runs on infrastructure you control. Website visitors still
upload audio to the service; using hosted private storage is not on-device processing.
Cloud AI remains off. If audio must never touch hosted storage, choose the local-only
storage alternative explicitly; it adds upload/availability work and changes this
default. No such stronger requirement was inferred from the existing cloud-chat choice.

Set a documented retention period across source, previews, outputs, worker scratch
and temporary uploads. Make deletion revoke access promptly and complete cleanup
as a tracked operation. Log job IDs, timings and safe error categories rather than
raw audio, prompts, transcripts, personal filenames or credentials.

Full browser and transport analysis: [media/web patterns](media-web-patterns.md).

## Build order after this research

| Stage | Concrete output | Evidence required to move on |
|---|---|---|
| **0. Confirm deployment fit** | Pin actual live website/Core/schema, gateway, storage rules, worker host and expected availability; select Core reuse or the Supabase fallback once | Existing Core can support the required availability/capacity, or a documented reason selects the fallback. Do not infer uptime from a Compose file |
| **1. Prove the private bridge** | One owned source → audio job → private HawaVoClean → verified private result, using current supported processing | Same engine/config output parity; duplicate submission and lost-response recovery; two-account isolation; real cancellation |
| **2. Add the native website flow** | Registered page, resumable upload, local chat plan, bounded A/B preview, recoverable status, authenticated result delivery | Account-switch teardown, interrupted upload/reconnect, mobile memory checks, large-file seeking/download, no cloud AI calls |
| **3. Qualify operation and release** | Capacity limits, cleanup, worker heartbeat/offline status, metrics, version compatibility and rollback controls | Worker restart/offline tests, stale-result rejection, one usage settlement, retention/deletion, drain during update; controlled release preserving the existing access policy |

Keep initial scope to the operations already supported and qualified by the current
engine. Use the app's regression fixtures and representative files to prove the
adapter does not alter processing. A new worldwide model comparison is not a gate
for an unchanged-engine integration.

Initial admission limits must reflect measured worker capacity. Record processing
seconds per audio minute by operation; with ratio `r`, one worker provides at most
`60/r` audio minutes per hour before overhead and safety margin. This is a sizing
formula, not measured throughput. Test preview/chat responsiveness while a render
is active; they share hardware and need explicit resource limits.

Start status with ordinary authenticated polling. Reuse the site's account-lifetime
handling; introduce an audio-specific event stream only when needed. The existing
Designer stream's ownership checks are design-specific. A disconnected browser
does not cancel admitted processing. [Asynchronous request/reply guidance](https://learn.microsoft.com/en-us/azure/architecture/patterns/asynchronous-request-reply)

## What would change this recommendation

- If Core runs on an intermittently available office computer and visitors must
  submit jobs at any time, put the audio control plane in the existing Supabase
  environment. It can accept bounded queued work while the private engine is off.
- If public demand exceeds the private worker, add qualified workers using the same
  job protocol. Keep the current Apple/MLX path for the first bridge; Linux/GPU
  parity is a separate measured migration, not a hosting assumption.
- If independent releases become necessary, give AudioJob its own deployment on
  the existing durable platform before adopting a second platform solely for that.

There is no justified need now for a new frontend framework, Kubernetes, an MCP
server, a microfrontend platform, or simultaneous queues from multiple vendors.
Those should solve demonstrated future needs rather than enlarge the first bridge.

## Verification and limits of this research

Completed: read-only source comparison, current official systems/media documentation,
version and architectural fit review, and an implementation blueprint. The earlier
isolated synthetic test established the shared-authority gap in engine public mode;
it was not a test of live customers. The direct public homepage could not be read
through the web research tool, so no live build assertion is made.

Not performed: production configuration inspection, integration implementation,
new model downloads, inference benchmarks, load tests, customer uploads or deployment.
Traffic, host capacity, uptime target and chosen retention/allowances remain release
inputs. This research supports a specific architecture and bounded proof sequence;
it does not claim those future tests already pass.

## Evidence pack

- [Existing systems and exact source references](existing-system-map.md)
- [Six workflow systems, current developments and trade-offs](workflow-systems.md)
- [Frontend packaging, uploads, media and progress](media-web-patterns.md)
- [Engine adapter, API and release acceptance](engine-boundary-and-release.md)
- [Earlier audio/model research](../audio-models.md), retained as supplementary context
