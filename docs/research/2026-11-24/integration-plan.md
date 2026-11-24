# HawaVoClean on hawzhin.app: research-backed integration plan

**Research cutoff: 24 November 2026. Status: proposal, before implementation.**

**Scope correction and superseding plan:** the owner clarified that the requested
research concerns integrating the existing HawaVoClean into hawzhin.app. The current
[integration-focused blueprint](integration-focused/blueprint.md) traces the actual
Core/website, compares six workflow systems and defines the private engine/media
bridge. It supersedes this document's platform and rollout recommendations where
they differ. In particular, existing Core already has Restate/outbox infrastructure;
new audio-model qualification is a separate improvement track, not a prerequisite
for integrating the unchanged engine. This earlier research is retained as context.

## Recommended direction

Build a native **Clean Audio** tool inside hawzhin.app. Reuse its existing sign-in,
access policy, private media handling and workspace navigation. Give visitors one
simple conversation, backed by a small set of task-specific audio engines and a
private processing worker. Keep cloud AI providers disabled.

Begin with the current Apple Silicon runtime for staging and a capacity-limited
pilot. Have that worker pull jobs over outbound HTTPS, so the website never exposes
the desktop server or Ollama. Select a dedicated public host only after measuring
quality, speed, memory and availability on the exact models. Preserve the same
customer API if processing later moves to dedicated Apple hardware or a qualified
Linux GPU host.

This is the best-supported fit for the inspected application and owner preferences.
It is not a claim that one model or vendor is best worldwide. Research identifies
credible candidates; actual recording tests determine the production defaults.

## What was reviewed

- Current primary model repositories/cards, research papers, release notes and
  hosting/security documentation, including developments from October–November 2026.
- HawaVoClean source `4932d7a7ee6dd42baac624e0fd65d8409c01e5fd`.
- Website source `e76edd339842ddab95cc147694a52af1b3d8b7f5` in the inspected R16 worktree.
- The earlier isolated two-session public-mode reproduction. This is not a test of
  the live website or a claim of a live customer incident.

The current deployed website build/schema, available hosting capacity, traffic,
budget and representative customer recordings remain unverified. No paid calls,
model downloads, customer uploads, application edits or deployment took place.

Detailed evidence is split into [audio models](audio-models.md),
[hosting systems and prices](hosting-systems.md),
[website integration contracts](website-integration.md), and
[chat, browser execution and evaluation](chat-browser-and-evaluation.md).

## New findings that change the earlier proposal

| Finding | Change to the plan |
|---|---|
| AudioGhost is now v1.4 at reviewed upstream `e1691a32dc595871079894efb296d42bfb985400`, 22 November. Its README documents v1.3 unofficial standard-model mirrors without a Hugging Face account; Meta's SAM License still applies. | Review an adapter upgrade and exact model provenance; the local pinned v1.2 does not gain this automatically. Mirror accessibility and tensor equivalence were not tested here. The older blanket statement that every setup requires gated downloads is stale. [AudioGhost README](https://github.com/0x0funky/audioghost-ai/blob/e1691a32dc595871079894efb296d42bfb985400/README.md) |
| The website explicitly requires authenticated private-media bytes and preserves signed-in access unless revoked/declined. | Do not add public bearer playback links, a second login, or an invitation-approval gate. This refines the previous generic proposal. [Inspected site contracts](website-integration.md) |
| Meta's own SAM table does not rank Large highest in every category. Span hints and reranking have separate quality/resource trade-offs. | Select model/settings per task after comparison; do not hard-code Large/High as a universal quality winner. [SAM-Audio](https://github.com/facebookresearch/sam-audio) |
| UniPASE is a released 2026 generative-enhancement candidate; newer text/speaker work has narrower or less verified deployment scope. | Compare UniPASE in an explicit rescue mode; keep natural cleanup as the conservative default. Track speaker extraction separately. [UniPASE](https://github.com/Xiaobin-Rong/unipase), [candidate assessment](audio-models.md) |
| A September 2026 study raised predicted MOS scores without matching listener improvements. | Require blinded listening and word/voice preservation checks; use quality scores as evidence, not the sole selection rule. [Study](https://arxiv.org/abs/2609.39028) |
| Browser AI has improved: Transformers.js 4.3 adds structured output and Safari 26+ WebGPU support. | Keep browser execution as an optional later track. The current full Python/MLX/SAM pipeline has not been ported or qualified across phones and browsers. [Release](https://github.com/huggingface/transformers.js/releases/tag/4.3.0) |

A superficially attractive November SDK, GigaEdge Spench, was excluded because its
latest paper is withdrawn. Paper-only systems, unverified weight licenses and
vendor demo speeds are not implementation commitments. [Withdrawal](https://arxiv.org/abs/2611.13243)

## The visitor experience

Proposed route: `/audio-cleaner`, registered as a normal workspace tool.

1. **Upload** audio or video, with progress and resumption after a broken connection.
2. **Ask** in plain language: “Keep my voice natural and remove the background noise.”
3. **Review a short action description** and hear a selected preview. Ask one focused
   clarification when a particular sound or speaker is ambiguous.
4. **Process the full recording**, with real queue/progress status and cancellation.
5. **Compare, refine and download.** “Less aggressive” creates another version;
   the original and previous good result remain available within the retention policy.

Basic users should not choose model names, precision or GPU settings. A separate
advanced view can expose region selection, sound stems and strength. Audition
loudness matching should be labelled and separate from export loudness. A preview
is a sample of the chosen processing, not proof of the entire recording's quality.

“Local-first” on the website means the owner runs the models on controlled
infrastructure. Visitors' audio is uploaded; it does not stay on their devices.
Do not describe that as fully on-device processing.

## Architecture and ownership

```mermaid
flowchart TB
    U[hawzhin.app: upload, chat, preview] --> A[Existing login and narrow audio API]
    U -->|Authenticated resumable upload| S[Existing private media storage]
    A --> J[User-owned plans and durable job records]
    A --> S
    W[Private worker: outbound job pull] --> B[Restricted worker API]
    B --> J
    B -->|Scoped transfers| S
    W --> L[Local text planner]
    W --> E[Qualified HawaVoClean audio engines]
    E --> V[Verify and publish immutable result]
    V --> B
    J --> A
    S -->|Authenticated bytes| U
```

**Website layer:** reuse the workspace registry, protected routes, Supabase identity,
live access checks, account-switch abort and private object-URL playback. Check
ownership for every source, plan, job, progress stream, preview, report and download.
Direct storage policies must enforce the same owner/access constraints.

**Job layer:** use an existing suitable dispatcher if one exists in the production
schema. Otherwise prefer a small Postgres claim mechanism or Supabase Queues within
the existing stack. Pick one; do not introduce parallel dispatch systems. Persist
admission and dispatch atomically. Deduplicate repeated submits using owner-scoped
idempotency keys and immutable request hashes. [Supabase Queues](https://supabase.com/docs/guides/queues)

**Worker layer:** start with one isolated worker process/work directory. Lease each
job, send heartbeats, persist cancellation intent and reject stale attempts at result
publication. Reconcile the remote job with HawaVoClean's existing local execution
ledger before retrying. Publish a verified generation atomically and acknowledge
delivery afterward. Queue visibility does not guarantee exactly-once execution or
usage settlement. See the [execution protocol](hosting-systems.md).

**Model boundary:** trusted code resolves fixed local paths and available engines.
The planner returns a closed operation schema; it cannot select credentials, owners,
shell commands, arbitrary URLs or downloads. Audio child processes do not inherit
broad website/storage credentials. A changed file or plan revision invalidates a
stale preview or delayed response.

**Public boundary:** do not expose raw HawaVoClean routes. Its current `--web-public`
mode protects host paths but not one visitor from another: the earlier controlled
test reproduced shared job/audio access and shutdown admission. A login-protected
iframe or catch-all proxy retains that gap. The native feature uses a deliberately
narrow, ownership-enforcing interface.

## Engine and planner choices

| Visitor intent | Initial role | Research decision |
|---|---|---|
| Clean noise/reverb; keep natural speech | Existing qualified HawaVoClean profiles | Retain as baseline; verify each profile on the final host |
| Separate speech/vocals from music | Current RoFormer family | Preserve supported MLX path; compare checkpoint/backend changes before moving to CUDA |
| Remove/extract a described sound | SAM-Audio through a reviewed AudioGhost adapter | Compare sizes, region hints, model residual and quality settings; audit current mirrors/licenses |
| Recover badly damaged speech | Optional generative rescue | Compare UniPASE with existing profiles; never silently reconstruct dialogue |
| Keep one person amid other voices | Separate target-speaker capability | Later evaluation; diarization alone is not waveform separation |
| Understand plain-language requests | Existing local structured planner | Baseline Qwen3:8b; test Qwen3.5:4b and Gemma4:12b before upgrading; no cloud provider |

The first model test should be bounded: baseline plus at most two relevant
challengers per operation. Choose a production default from those results; do not
run a costly ensemble of every model on every request. A second take can be an
explicit user action. Optional official SAM reranking must justify its additional
latency/memory against actual results, rather than being enabled on faith.

Recent Qwen/Gemma availability establishes useful local candidates, not Sorani
command accuracy. Test operation, target, polarity, time range and follow-up intent
separately from JSON validity. [Qwen local variants](https://ollama.com/library/qwen3.5),
[Gemma local deployment](https://gemma.ai/deployment/ollama/),
[structured-output semantic limits](https://arxiv.org/abs/2609.23742)

## Hosting and cost decision

| Choice | Fit now | Trigger for reconsideration |
|---|---|---|
| Current Apple Silicon worker | Best starting fit for existing MLX stack; bounded pilot only after availability checks | Queue delay, reliability or resource contention exceeds the agreed target |
| Dedicated Apple machine | Preserves implementation compatibility; operating cost and supply still need confirmation | Need predictable uptime without a CUDA port |
| Dedicated NVIDIA GPU | Potentially good for sustained SAM workloads; not an unchanged MLX host | Qualified CUDA path plus measured sustained demand |
| Modal / Runpod serverless GPU | Plausible for intermittent demand after backend qualification | Cold/warm latency and cost per successful audio minute meet requirements |
| Cloudflare Workers / Containers | Website coordination; standard documented Containers are Linux CPU infrastructure | Suitable CPU utility workload, not assumed full-model parity |
| Fully in-browser inference | Promising future privacy/performance option for lightweight supported tasks | Proven conversions, device coverage, download size and quality parity |

Current illustrative GPU prices are about **$0.75–$0.80 per allocated GPU-hour** for
the cited Runpod 24 GB serverless class and Modal L4 GPU component. This is not the
cost of processing an hour of audio and not the total service price. Modal CPU/RAM,
model loading, idle time, previews, retries, storage and transfers may add cost;
the Runpod class can include different GPU types. No workload was timed there.
[Modal pricing](https://modal.com/pricing), [Runpod pricing](https://www.runpod.io/pricing)

Use measured **total cost per successful delivered audio minute**, separately for
cleanup, music separation and specific-sound extraction. Do not buy a GPU or set
unlimited allowances from someone else's real-time benchmark. Exact prices,
region, availability and terms must be rechecked before purchase.

## Quality and reliability admission

The proposed first qualification set is **90 short speech clips** (30 each Sorani,
Arabic and English), **20 longer recordings** within each engine's supported scope,
and **15 sound-target mixtures/negative controls**. Include clean recordings, quiet
consonants, names/numbers, reverb, transient noise, music and overlapping speakers.
Use a separate **120-case command suite** for language, ambiguity and unsafe plans.
These are planned tests; none were run in this research.

Native listeners compare blinded, loudness-matched candidates. Check word/voice
preservation, target leakage, stereo/timing, introduced artifacts and performance.
Use reference metrics only where a valid clean reference exists. Report per-language
outcomes and uncertainty; no single MOS or ASR score can certify all speech.
Unresolved critical word changes or speaker swaps block that capability/preset.
Details and limitations: [evaluation protocol](chat-browser-and-evaluation.md).

For the service, require two-account isolation, sign-out/revocation, resume after
network loss, repeated-submit deduplication, worker restart, cancellation/delete
races, stale-worker rejection, storage exhaustion and recovery after publication
but before acknowledgement. Test with known IDs and direct storage requests.
Confirm real output playback/download on desktop and mobile, not only mocked APIs.

Define retention before launch. A suggested short default remains a product choice,
not a promise already delivered by upload TTL. Expire access promptly and track
deletion of originals, previews, stems, results and worker scratch files. Previously
downloaded bytes cannot be recalled. Follow the site's authenticated-byte policy.

## Ordered implementation plan and completion evidence

| Stage | Work | Required evidence before proceeding |
|---|---|---|
| 0. Bind the real starting point | Inspect current live release/schema, current website branch and available worker; pin model/code/license inventory | Exact source/runtime inventory; no assumption the inspected worktree equals production |
| 1. Choose task defaults | Run the bounded offline audio and command comparisons; qualify model distribution/runtime changes | Saved outputs/provenance, native listening results, performance/resource measurements and explicit unsupported cases |
| 2. Establish the private service | Implement ownership, authenticated media, allowance reservation, durable admission, outbound worker and reconciliation | Passing two-account, direct-route, idempotency, lease, cancellation, deletion and crash tests |
| 3. Add the native tool | Workspace route, resumable upload, chat/clarification, preview, progress, compare/refine/download | Real source-to-result flow; account-switch isolation; mobile/keyboard/accessibility checks |
| 4. Qualify in staging | Run real representative jobs and bounded concurrency; verify alerts, retention and restart recovery | End-to-end recordings and reports, measured queue/preview/service targets, no cross-user access |
| 5. Release with bounded capacity | Preserve existing signed-in access; apply transparent per-account usage limits and operation-specific availability | Reviewable deployment/rollback plan and separate final deployment authorization |
| 6. Add capacity/features when justified | Qualified host migration, another worker, advanced extraction or browser mode | Same quality/privacy gates on changed runtime plus measured benefit |

Stages 1 and 2 can proceed independently after Stage 0; the first complete UI slice
can use the already-qualified cleanup baseline. Advanced separation is not a reason
to block that slice, but it must not be advertised as ready before its own checks.

Do not change the existing signed-in access decision, enable external AI, move
customer audio to a rented provider, accept model terms, spend money or publish
without the authority appropriate to that action. This research does none of them.

## What remains to decide from evidence

- Which exact current website schema/dispatcher is the integration target?
- Which already-controlled machine can remain available, and what spare capacity does it have?
- Which model/preset wins each operation and language on representative recordings?
- What upload/duration, retention and per-account usage limits fit measured capacity?
- When public availability requires paid compute, which approved region/host provides
  the best measured cost and latency at the required quality?

These unknowns do not prevent a concrete interface design. They prevent honest
claims of a fixed monthly price, universal best quality or production readiness today.
