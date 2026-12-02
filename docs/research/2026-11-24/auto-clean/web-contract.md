# Analyze & Auto Clean: website and private-worker contract

Date: 24 November 2026. **Plan only.** No product, database, worker-service, provider, model or deployment changes made for this audit.

Inspected website: `c9246187f260f6d60abfe600218d70d587054288` in `.integration/website`. Inspected worker: current local `src/hawavoclean/website_worker.py` (including the bounded natural-voice wording normalization). These are different release identities; the source checkout is not proof of the deployed frontend.

## Decision

Keep the existing signed-in hawzhin.app page, user-owned hosted job ledger/private objects, one bounded outbound private worker and local real engine. Add **typed automatic intent**, not an instruction-string trick. The automatic mode must analyze the actual immutable audio, choose from capabilities that are really installed and qualified for the requested policy, process and verify it, then publish a fenced selected result plus a readable summary. Cloud AI remains disabled. Automatic processing does not require an LLM to choose DSP stages.

Scope clarified by the owner through the parent agent: **speech first; preserve music/background when uncertain**. Auto mode must never silently turn into sound separation or run speech denoising indiscriminately over music. Uncertain content/routing is a reason to preserve/abstain, and the report must say so. A heuristic music detector cannot be represented as a guarantee that no music will be affected.

The primary page action becomes **Analyze & Auto Clean**. Existing manual instructions remain available through a secondary “Describe a change” mode. Reconstruction is a distinct, initially off **Allow voice reconstruction when needed** option; consent is permission to consider a qualified reconstruction candidate, not permission to invent missing capabilities or apply it unconditionally.

This contract does not make the experimental acoustic proxies calibrated classifiers. The engine audit must define which measurements and conservative routing decisions are appropriate for the first release. No universal “best quality” score or competitor superiority is established by this integration.

## Verified current seams and limits

| Current behavior | Evidence |
|---|---|
| Website submits only a text instruction; reads a small job row with state/message/expiry; has no auto or consent field | `.integration/website/src/features/audio-cleaner/useAudioJob.ts:6`, `:12`, `:91` |
| Selected UI provides file validation, player, instruction textarea and Clean recording; previews/downloads are authenticated Blob URLs | `.integration/website/src/pages/AudioCleaner.tsx:95`, `:113`, `:121`; `useAudioJob.ts:147` |
| Worker accepts only clean/production-or-studio/strength, explicitly rejects time regions, HPF, repair, ambience, delivery and stereo overrides | `src/hawavoclean/website_worker.py:45` |
| Input independently bounded to WAV, mono/stereo, 8–48 kHz, 120 seconds and 20 MiB | `website_worker.py:78` |
| Worker strips credential-like environment entries, sets cloud/model offline switches, executes the existing CLI, verifies report and timeline | `website_worker.py:138`, `:168`, `:184` |
| Render subprocess has a 300-second deadline, but HTTP requests have separate 30-second timeouts and verifier another 30 seconds; this is not yet one strict whole-job deadline | `website_worker.py:94`, `:159`, `:180` |
| Existing ledger enforces owner/access/expiry and one global active job; running attempts are not automatically recycled | `integration/supabase/202611240001_audio_prototype.sql:28`, `:31`, `:48`, `:76` |
| Heartbeat and finish are attempt-fenced; current output object path is a static owner/job/output.wav and object authorization is job-state scoped, not attempt scoped | same SQL `:89`, `:100`, `:114` |
| Physical object deletion and safe uncertain-attempt reconciliation remain unresolved; access expires after 24 h | `integration/DEPLOYMENT.md`; existing project memory |

### Output-size admission is a real blocker

Current limits allow a 20 MiB input and require output <=20 MiB. PCM24 WAV at 48 kHz/stereo for 120 seconds is about **34.56 MB** before headers. A valid long PCM16 stereo upload can therefore pass input admission, render, then fail the result-size check. Do not hide this by silently quantizing or discarding channels to fit “best quality.”

Two valid choices must be made before implementation:

1. Keep the existing output limit and preflight projected final encoding size; display an honest duration restriction for stereo/rate combinations. At 48 kHz/stereo/PCM24 the 20 MiB ceiling is roughly 72.8 seconds.
2. Preferably qualify a separate ~40 MiB output allowance while keeping input <=20 MiB and 120 seconds. A dedicated private output bucket avoids widening the existing input bucket's object ceiling. Recheck actual project storage/egress and all ownership/worker policies; a one-job storage calculation does not establish public throughput capacity.

This is an implementation decision, not an applied bucket/schema change.

## Proposed versioned request

Illustrative contract; numeric policy limits and delivery target values must come from the audited engine policy rather than UI heuristics:

```ts
type AutoCleanRequestV1 = {
  version: 1;
  jobId: string;                 // UUID, idempotency identity
  mode: 'auto';
  policy: 'speech-preserve-v1'; // server allowlist, pinned on admission
  delivery: 'natural-speech';  // declared output purpose, not guessed from noise
  reconstruction: {
    allow: boolean;             // false by default
    consentVersion: 'voice-reconstruction-v1' | null;
  };
};
type ManualCleanRequestV1 = {
  version: 1;
  jobId: string;
  mode: 'manual';
  instruction: string;         // bounded, validated, separate from auto plan
  reconstruction: { allow: false; consentVersion: null };
};
```

The current user identity comes from authenticated server context, never the payload. No client profile/model/stage selection is authoritative. Unknown fields, malformed enums and contradictory consent combinations are rejected. Reuse the existing same-owner/same-request idempotency rule, extended to every immutable option. Reusing a job ID with changed mode/consent/policy must be a conflict.

Record `mode`, `request_version`, immutable request/options, server policy revision and consent version/time in the private job. Bind them to the source object identity and worker-computed source digest. Upload path stays immutable/no upsert. Choosing a different recording resets consent and starts a new job ID. A same-person session refresh may continue; sign-out/account lifetime changes clear local state and revoke URLs immediately, as the current page already does.

Do not overload an instruction such as “AUTO” or “use AI.” It cannot safely distinguish intent, consent, policy version or historical reproducibility and could accidentally flow through the limited rules parser.

## Capability and availability contract

Publish a small signed-in-readable capability snapshot through the existing hosted boundary. A worker-only, narrowly scoped update RPC supplies a fresh snapshot containing:

- policy and engine revision, analysis schema revision;
- supported stages, installed model/pack digests and maturity (`qualified`, `experimental`, `blocked`) as internal decision metadata;
- a user-safe availability reason and last heartbeat/expiry;
- budget readiness for the single active job.

No model credentials, host filesystem paths, hardware identifiers or raw diagnostic traces reach the public UI. The page shows only meaningful availability (“Auto cleanup available”, “Reconstruction unavailable”, “Processor offline”). A stale snapshot must never enable a gated capability. Worker admission rechecks actual capability and current asset integrity even if the page was recently loaded.

If optional reconstruction becomes unavailable after submission, continue with non-generative auto cleanup only when the policy explicitly permits that outcome and report **“Reconstruction was not applied: unavailable.”** Do not claim it ran or require a fake success. If the pinned auto policy itself is unavailable, fail clearly with a retryable availability reason, not a silent different algorithm or cloud fallback.

## Job/state and report additions

Keep the current coarse states so admission and cancellation remain understandable:

`uploading → queued → running → completed | failed | cancelled`

Add a worker-written phase under `running`: `analyzing`, `choosing`, `processing`, `checking`, `publishing`. Those phases must reflect actual work and include a monotonic stage sequence, not a timer-driven animation. Show indeterminate progress unless a measured total is available. Do not manufacture an ETA or a 0–100 “quality improvement.”

Proposed sanitized result summary:

```ts
type AutoCleanSummaryV1 = {
  version: 1;
  policyRevision: string;
  sourceDigest: string;
  selectedOutcome: 'processed' | 'preserved_original';
  selectedCandidate: string;
  declinedCandidates: Array<{ candidate: string; reason: string }>;
  findings: Array<{
    kind: 'noise' | 'echo' | 'hum' | 'clipping' | 'level' | 'bandwidth';
    evidence: 'measured' | 'heuristic' | 'uncertain';
    summary: string;
  }>;
  treatments: Array<{
    kind: string;
    status: 'applied' | 'skipped' | 'unavailable' | 'rejected';
    reason: string;
  }>;
  reconstruction: { allowed: boolean; applied: boolean; reason: string };
  checks: { validAudio: boolean; timelineMatch: boolean; withinOutputBounds: boolean };
  limitations: string[];
};
```

Store bounded summaries in owner-protected JSONB (for example, a measured 64 KiB maximum, enforced in SQL), not an arbitrary browser-writable report. A separate full technical report, if retained, is private and bounded with its own access policy; the current bucket's WAV-only MIME restriction does not already permit JSON. Do not serialize arbitrary model/provider exceptions into customer messages.

A “preserved original” result is a successful conservative outcome, not an error or a fake cleaned result. UI copy, player label and download name must agree. Raw heuristic numbers are not shown as calibrated confidence percentages. Output checks cannot establish that every word/phoneme/speaker trait is preserved; report their actual scope. `preserved_original` means the unchanged source artifact, not a normalized or recoded substitute. If only delivery loudness changed, report that as processing.

## Safe publication and cancellation

The current no-retry/static-output-path prototype is insufficient for multi-candidate work or future retries. Before extending it:

- Write private candidate outputs under `owner/job/attempt/candidate.wav`, with validated UUIDs and bounded candidate IDs.
- Restrict worker insertion to the **current attempt**, not merely a running job with the same ID.
- A fenced finish RPC atomically publishes the selected artifact pointer/digest/summary and completes the current attempt only after verified object existence and bounds. Owner reads permit only input and the selected completed artifact, never unpublished candidates.
- All candidates and plans bind to the actual input digest, policy and engine revision. Candidate records include the selected and declined treatment chains and reasons. Speech denoising/de-reverb candidates are ineligible when music/background preservation is uncertain; preserve the source rather than silently separating it. No output overwrite/upsert. If publication is uncertain, reconcile the receipt/object manifest before any rerender.
- Cancellation/revocation/expiry checks run before and after analysis, between candidate stages, during child execution and immediately before publication. A cancelled result cannot become visible because a subprocess or upload completed late.
- Use one supervisor for all children with an **overall deadline** covering analysis, selection, final render, verification and upload, plus per-stage ceilings and memory limits. Network timeouts must fit the remaining deadline. Cancellation should not be blocked for an unrelated 30-second HTTP timeout.
- Continue preserving the source and never silently overlap an uncertain running attempt after a restart. One global slot remains until measured capacity justifies more.

## UX in the selected light workspace

1. Choose/drop a recording; validate bounds locally, then independently on the worker.
2. Primary **Analyze & Auto Clean**. Show the optional reconstruction checkbox directly below with plain-language consequence; disable it with a useful availability reason when blocked. No generic AI/model dashboard.
3. During processing show actual phase and cancel action. Explain offline waiting and let the person safely leave and return.
4. Completion automatically loads authenticated Original and Result previews. Preserve playback position when switching. A/B comparison should offer **matched listening level** separately from the actual export level, so louder is not misrepresented as cleaner.
5. Display two or three plain-language change lines and expandable “What happened / What was skipped.” Include “Already clean—original preserved” when appropriate.
6. Keep manual instructions as an optional secondary route, not an extra obligatory approval step for the normal automatic action. Complex/unsupported requests still get clarification.
7. Reconstruction consent applies to the current immutable source/job only. It does not accept new model licenses, enable downloads, change global cloud settings or authorize blanket voice regeneration.

A single loudness target is a product delivery choice. Measuring a recording cannot tell us whether the person needs broadcast, podcast or an untouched archival master. Keep a documented default and optional simple output-purpose control; do not guess a different target per noise type. Word/speaker leveling is a separate engine capability, not the same as static LUFS normalization.

## Acceptance tests before calling it fully wired

- Auth/RLS: non-owner read/cancel/object access denied; revoked account stopped; sign-out/account switch aborts requests and drops old previews; private diagnostic summaries and candidates never leak.
- Request integrity: mode/consent immutable; cross-job and stale-attempt writes/finishes refused; unknown request fields rejected; reconstruction=false never invokes a generative stage.
- Real audio path: auto request invokes actual analysis and engine, not mocked preset selection; stored plan and report identify decisions from those exact bytes. Already-clean/silence/music/mixed/crosstalk inputs test abstention and preserve behavior. Final output is independently checked for finite samples, exact source frame count, sample rate and channel count, selected encoding/byte bounds, and the pinned policy’s measured loudness/peak limits. Do not merely accept a subprocess exit code or a successful object upload.
- Cancellation/restart: cancel during analysis/candidate/render/verification/upload; no late publication; uncertain result reconciliation; failed optional stage honestly recorded.
- Bounds: malformed/long/multichannel WAV, projected PCM24 output size, memory-pressure/offline host, total time budget, over-budget candidate count, 24-hour expiry and physical cleanup.
- UI: real stage transitions; no fake percentages; reconstruction disabled/unavailable states; corrected download labels; keyboard/touch/mobile flow; matched-level A/B behaves independently of export loudness.
- Release: published bundle identity matches the intended commit; actual signed-in upload → real worker → summary/A-B → downloaded WAV verified. The local QA harness is not this proof.
- Quality: blinded matched-level listening against untouched source and pinned competitor settings on the same corpus. A passing transport test or objective score is not evidence of “better than iZotope/Waves.”

## Existing release boundary

The selected frontend is built and pushed at c9246187, but the last recorded public check still served c14115d85ccf; Lovable UI success and HTTP release identity disagreed. Publication and the fresh signed-in live journey are pending per `integration/frontend-rollout.md`. Resolve that evidence gap rather than building a second route or bypassing existing hosting/auth. This audit did not retry publication or claim the live state changed.

## Recommended implementation order

1. Fix the output-size decision and define the precise local engine auto policy/qualification boundary.
2. Add tested typed request, consent, capability, stage and report contracts plus attempt-scoped publication in a disposable database.
3. Build the local worker orchestration and real-audio tests, cloud disabled; qualify measurements and processing budgets before availability is advertised.
4. Add the single primary action and optional reconstruction control to the selected page; wire all states to real job data.
5. Run browser/security/failure/real-engine evidence, publish through the existing route and verify served identity.
6. Run the listening comparison; advertise only the task/language categories supported by actual results.

This design preserves a simple one-click user experience while making the backend's selection and evidence real. It does not substitute button polish for qualified audio decisions.

## Plan delta: real M4A / MP4 recording import

The owner has now authorized the benchmark recording `Flute 09.m4a.mp4` and its folder. Root's **metadata-only** inventory reports AAC, audio-only MP4, mono 48 kHz, approximately 94.61 seconds and 3.09 MB. The folder contains other M4A/MP4 audio-only recordings. This audit did not decode, listen to, upload or process those files. The current website would reject these originals at its `.wav`/RIFF gate, and the private worker similarly requires `sf.info(...).format == WAV` (`AudioCleaner.tsx:95`, `features/audio-cleaner/audio.ts`, `website_worker.py:78`). Automatic analysis cannot be demonstrated on the owner's originals through the website until bounded import is connected.

### Reuse the format vocabulary, not the transcription conversion

- Shared `src/lib/mediaFormats.ts:1` already recognizes `audio/mp4`, M4A and MP4 extensions and missing MIME metadata. Reuse that vocabulary/validation plumbing, intersected with **the audio worker's actual admitted container/codec allowlist**. Do not expose every `MEDIA_ACCEPT` format before the audio backend supports it.
- `isVideoMedia` (`mediaFormats.ts:12`) classifies `.mp4` by extension. That is a picker hint, not proof that the file contains video. An audio-only file named `.m4a.mp4` must be classified from probed streams rather than sent down a video-only error path.
- Do **not** reuse Dengnoos `chunkAudioFile` as the enhancement master importer: `src/lib/audio-chunking.ts:189` documents intentional **16 kHz mono** conversion for transcription; its fallback creates a 16 kHz decode context (`:230`), and its primary WebCodecs path also accumulates 16 kHz mono chunks (`streaming-decode.ts:94`). This would discard original bandwidth/stereo information before quality evaluation.
- `src/lib/mpegAudio.ts` is a useful example of lazy local single-thread FFmpeg, WORKERFS, cancellation and capped output, but it is a specific MPEG-PS preparation path for transcription. It is not evidence that arbitrary M4A/MP4 browser conversion is mastering-quality or frame-identical across browsers.

### Recommended authoritative path

**Upload and retain the original container unchanged; decode canonically once on the private worker.** This is preferable to browser-first transcoding because the worker already has a pinned local decoding path and can produce one reproducible timeline for analysis, candidates, A/B and verification. It also avoids depending on each visitor's browser codec/resampling/priming behavior. Browser local decode may provide a provisional lightweight preview, but it is not the analysis/processing authority or benchmark reference.

1. Admit bounded raw uploads (`WAV`, `M4A`/audio MP4 initially) with explicit encoded-byte cap. Keep original bytes, original filename as private metadata and a digest. Do not rename a compressed container to `input.wav` and assume it became PCM; use a neutral source-object identity and server-validated media kind. MIME/extension checks are advisory, never the trust boundary.
2. Worker probes real streams using the existing `probe_audio` path (`audio/probe.py:268`, `:317`). Initially admit one supported audio track; refuse ambiguous multiple-audio-track files until a track-selection contract exists. Preserve the selected sample rate/channel count within the currently approved bounds. `-vn` extracts audio and does not request video processing. User-visible import support must distinguish audio-only MP4 from future full-video roundtrip/remux support.
3. Use the existing supervised **whole-file** `iter_decode_audio(..., max_decoded_samples=120 * sample_rate, timeout_s=remaining_budget)` or `decode_audio_to_memmap` adapter (`audio/decode.py:313`, `:588`) to produce one canonical float32 PCM stage. Enforce actual decoded frames and finite/amplitude checks independently of container duration. Do not silently take only the first 120 seconds of a longer recording; an overflow is an honest admission failure.
4. Analyze the canonical stage, take preview windows by slicing that stage, and process the chosen full-file candidate from that same stage. Record original digest, selected stream index, container/codec, canonical rate/channels/actual frame count, decoder binary/version identity and canonical PCM digest. Final checks compare output against this canonical sample sequence, not `round(container_duration * sample_rate)`.
5. For final A/B, publish an authenticated **canonical original reference** alongside the selected result, so both use the same sample timeline and decoded content. Keep **Download original file** available as the untouched container; distinguish it from a WAV export of the decoded reference. Do not represent a transcode as bit-identical original bytes. If the decision preserves the source, no processing claim is made.

Adding reference audio makes the previously noted object-size decision more important: 120 seconds / stereo / 48 kHz float32 PCM is approximately **46.08 MB** before WAV headers, while PCM24 is approximately 34.56 MB. The preferred canonical-reference path therefore requires a separately verified bounded reference/output allowance (for example, a 48 MiB per-object cap in a private output/reference bucket), plus total-job storage/egress accounting. Input may remain <=20 MiB compressed bytes. No quota or bucket change is authorized by this plan alone. A conservative first implementation may instead impose an explicitly projected reference/output bound; it must not silently truncate, downsample or collapse stereo to fit the old ceiling.

### AAC priming and frame accuracy

There is a concrete local gotcha, not merely a theoretical concern. `audio/decode.py:66` documents incorrect initial AAC samples after an independent seek without MDCT preroll. `:209` documents a lossy MP4 fixture whose packet-declared durations disagree with whole-file decoded sample count, producing about 1.5 ms drift over 95 seconds. The streaming whole-file path explicitly avoids seek/preroll ambiguity and is documented to match the whole-file decoder (`:321`).

Therefore:

- Respect the pinned decoder's MP4 edit-list / AAC priming handling and retain relevant stream timing metadata in provenance. Do not invent a fixed universal priming trim or force the decode to match an approximate container duration.
- Establish canonical frame zero from the **single complete decode**. Use actual counted frames. All candidate windows, result alignment and A/B positions derive from that stage; do not compare independently sought compressed decodes and assert sample equality.
- A future video replacement/export needs a separate original audio/video timing-offset/remux contract. An audio-only web cleaner should not claim it already preserves complete A/V sync.
- Browser playback of the raw compressed original can differ from the canonical reference because of browser decoder/priming interpretation. Use the canonical reference for final quality comparison and the untouched raw file only for original-file preservation/download.

Required import tests: the owner's authorized `.m4a.mp4` source and representative M4A/MP4 files; missing/misleading MIME and double extensions; truncated/damaged containers; unsupported/multiple tracks; actual decoded-frame overflow despite small encoded size; mono/stereo rate/channel preservation; first/last audible samples against the pinned whole-file reference; candidate-window slices against the same canonical PCM; no hidden 16 kHz/mono conversion; cancellation during probe/decode; and final browser A/B/download through the real hosted/private-worker path. Metadata inventory alone is not an audio-quality or frame-accuracy result.
