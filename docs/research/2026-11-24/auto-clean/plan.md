# Analyze & Auto Clean in hawzhin.app — implementation blueprint

Date: 24 November 2026. **Research/plan only. No automatic-feature implementation has started.**

Owner request: build a real one-action assistant, aim to outperform iZotope/Waves, keep reconstruction optional and cloud AI disabled, and establish the strongest plan before starting. Owner clarified **speech first, preserving music/background when uncertain**. Owner authorized evaluation of the named Flute 09 recording and its containing Lamo Zaweezan folder. This plan completes the pre-implementation research step; a superiority claim remains a separate evidence gate.

## Decision

Build a versioned, measured **speech-preserving automatic strategy inside the existing HawaVoClean engine**, connected to the existing signed-in hawzhin.app page and private outbound worker. Do not expose the existing experimental Smart Safe path unchanged. Do not use chat text as an automatic-mode command, blindly stack processors, or install a new generic audio/chat model as a substitute for selection quality.

The target is faithful, natural, intelligible speech with appropriate background preservation and useful levels. Less noise is one component of that target; removing words, room character or backing music to improve a noise score is failure. The original must remain a real selectable outcome.

Cold runtime checks found Production, Studio/DFN3, Studio Pro/MossFormer2, dedicated discriminative Dereverb/TFGridNet and Lowband runnable under their integrity contracts. That does not qualify their automatic selection on real speech. Acoustic triage and NISQA selection remain experimental. Source reconstruction/LavaSR is experimental; enrolled reconstruction and AudioGhost separation are currently blocked. See [engine audit](engine-audit.md).

## One user action, real engine decisions

```mermaid
flowchart LR
  A[Choose recording] --> B[Analyze & Auto Clean]
  B --> C[Decode once and measure]
  C --> D[Choose suitable candidates]
  D --> E[Compare brief previews]
  E --> F[Render selected treatment]
  F --> G[Check final exported audio]
  G --> H[Original / Result and download]
  C --> P[Preserve when uncertain]
  E --> P
  G --> P
  P --> H
```

No extra approval click is required for ordinary non-generative cleanup. The website remains the existing workspace tool, with one primary action and manual instructions as a secondary option.

### 1. Keep the original and decode it once

- Accept bounded WAV and the owner's actual M4A/audio-in-MP4 formats, including `.m4a.mp4`. Inspect streams/codecs, not filename suffix alone. Initially reject actual video/multiple audio-stream ambiguity clearly rather than silently selecting or truncating material.
- Retain immutable original encoded bytes privately. Decode the complete accepted stream once on the private worker into a bounded canonical PCM reference using the existing native decoder. Derive all analysis, comparison windows and candidate renders from that same reference.
- AAC edit lists, priming/padding and packet-duration estimates are not exact decoded frame counts. Count actual decoded samples; align preview/output to that reference. Avoid independently seeking/redecoding AAC for each preview.
- Reuse existing media-format knowledge, not the transcription converter: that converter intentionally reduces material to 16 kHz mono and would undermine full-quality mastering.
- Preserve input source rate and channel layout at delivery. Permit internal model resampling, then convert back, align exactly and verify after conversion. Never silently collapse stereo or guess dual-mono from an averaged channel.

### 2. Measure before selecting treatment

Measure duration/rate/channels, speech activity, loudness distribution, true peak/clipping, spectral/noise/room-tail evidence and channel coherence. Inspect each stereo channel plus relevant mid/side evidence; opposite-phase or split-mic material must not disappear through mono averaging.

Commit one immutable candidate plan **before** scoring previews: stage order, parameters, stereo strategy and whole-recording-derived tonal/level/gating targets. Replay the same plan for the full render, with documented warm-up/context around preview boundaries. Do not rank a short excerpt using freshly recomputed gain targets and then render a different full-file chain. Add preview/full-render parity tests for Natural vs Podcast and dereverb with exactly one leveler.

Keep a clear distinction between actual measurements and uncertain heuristic classifications. No user-facing confidence percentages from the current uncalibrated proxies. A text model does not hear the recording; a local planner may explain a measured result later, but it is not the acoustic judge.

### 3. Shortlist treatments; do not run everything

Original baseline **plus at most two justified non-generative alternatives** per job; serial isolated preview workers, at most three representative windows with a bounded total preview duration. Begin with the existing ten-second total preview design, then adjust only from measured quality/runtime evidence. Include voiced portions, room tails and changing conditions where available.

| Evidence / purpose | Candidate treatment | Hard restriction |
|---|---|---|
| Already clean, silence, uncertain content/music/crosstalk | Original; possibly a separately declared delivery-only result | No automatic extraction or background removal; unchanged really means unchanged source bytes |
| Mild steady noise/hum/clicks | Conservative existing Production / measured repair | Apply only indicated stages; clean-control bypass must be explicit |
| Stronger speech noise | Studio/DFN3 versus Studio Pro/MossFormer2 where ready and within budget | No assumption that the larger network wins |
| Credible room-echo problem | Dedicated discriminative Dereverb candidate versus a suitable baseline | Stage order must be evaluated; Studio's stale WPE header is not its current implementation |
| Low-band recording | Ready Lowband route / conservative original | Do not automatically synthesize missing frequencies |
| Uneven voice level | Existing bounded dialogue rider when needed | Gate silence/background; preserve expressiveness; not claimed as diarized per-speaker balance |
| Delivery loudness/peak need | Existing gain/true-peak finishing | Separate final loudness from time-varying speech riding |

The selected chain has an explicit stage inventory so denoising, repair, EQ, riding or limiting are not accidentally applied twice. The existing safe-finishing gentle→minimal→bypass ladder is reused. No unconditional denoise→dereverb order: Waves' current dedicated dereverb guide recommends dereverb before denoising in its own workflow; HawaVoClean must compare valid chains rather than generalize one vendor's ordering to every model.

### 4. Choose by fidelity and useful improvement

Use matched-level preview copies to avoid rewarding a louder candidate. Reject technical/artifact/content-risk failures before ranking. Use multiple diagnostics and representative-window consistency; NISQA can assist but cannot be the sole decision or a claim that words survived. ASR disagreement may flag a timecode, never clear linguistic integrity.

The router/thresholds must be calibrated on authorized development material and independently evaluated on held-out speakers/sessions before being presented as a validated automatic quality choice. On ties, weak evidence, missing scorer/model or uncertain background preservation, take the least-intervention outcome and explain it. If a required quality route is unavailable or the host lacks resources, wait/refuse honestly rather than claim an equivalent result from an undisclosed cheaper route or cloud fallback.

### 5. Finish and verify the actual deliverable

Keep two distinct checks: content/artifact comparisons at aligned, appropriately level-matched analysis level; physical peak/loudness/format checks at actual export level. Reuse independent final-file verification, which already checks digests, structure and peak bounds, but strengthen the automatic path's perceptual/guard ordering.

The audited Smart Safe invariant check currently precedes later finishing and limiting, and a newly rendered fallback is not checked by the corresponding guard. Correct that before reuse. Validate **every final chosen or fallback file after finishing, source-rate conversion, limiting, encoding and decoding**, and bind its report/digests to those exact bytes. Do not copy a passed flag from an earlier candidate.

Check finite samples, exact canonical frame count/rate/channels, alignment, peak/clipping, allowed gain/level distribution, stage outcomes and artifact limits. Reconstruction adds protected-band checks. Engineering guards are not proof of zero word or speaker changes; that needs the separate listening qualification.

The default purpose is **Natural speech**: preserve appropriate source loudness and expression, and make only needed repairs/level corrections. Implement this as an explicit bounded source-loudness/headroom policy; `delivery_preset=None` currently masters toward the configured podcast-like target and is not a source-matching setting. Existing `match_input` bypass behavior also cannot simply be copied to processed audio without checking newly created peaks. Offer **Podcast** as an optional output purpose using existing -19 LUFS mono/-16 LUFS stereo and -1 dBTP target, with headroom/limiter constraints. Do not guess broadcast/podcast intent from noise. An unchanged-source outcome remains possible under the Natural default; skip riding, limiting, resampling and re-encoding for that outcome. Verify original identity/valid decoded structure separately from processed-master peak rules: the current CLI master verifier hardcodes -1 dBTP and must not force a valid unchanged -0.5 dBTP source to be normalized. Processed outputs still meet their pinned peak/headroom policy. A normalized output is labelled delivery-adjusted, not unchanged.

Record the **actual selected route/model/config/lock/provider and stage inventory**, independently of the selector-policy hash. Current Smart Safe reporting can inherit base-config core identity and phase-coherent metadata even after choosing a different core. Result provenance must describe what actually rendered the delivered samples.

### 6. Reconstruction is genuinely optional

Off by default in UI **and server contract**. A checkbox applies only to the current recording/job and resets on source change. Permit only a ready, permitted reconstruction route and meaningful bandwidth damage; full-band material should not be rebuilt merely because the checkbox is on.

Current source restoration is experimental, so expose it only as a clearly labelled opt-in experimental route until its own qualification passes. Version source-mode LavaSR as a separate evaluation arm; the existing enrolled-speaker restoration addendum does not automatically qualify it. Preserve a non-reconstructed result for comparison; disclose which detail was generated. No reconstruction on missing/tampered consent, no automatic enrollment, no pretending missing words were recovered. AudioGhost is not a prerequisite for this speech-cleanup release and its absent assets stay blocked.

## Website and hosted contract

Use the existing Supabase ownership/private-storage admission and one private worker. Audio travels from the visitor to that existing private processing infrastructure; cloud AI off does not mean browser-on-device processing. No new cloud inference, public engine endpoint, identity system or broad administrator credential.

[Detailed contract](web-contract.md) covers typed auto/manual intent, immutable policy/consent, fresh capability snapshots, actual phases, limited worker RPCs and bounded sanitized summaries. Use attempt-scoped artifacts and a fenced selected-artifact manifest; the current static `output.wav` permission is insufficient for robust multiple-candidate/retry publication. Candidate files are private and never directly listable by customers.

**Resolve the size conflict first.** Keep encoded input <=20 MiB and duration <=120 seconds initially. Plan a separate private **64 MiB per-generated-artifact ceiling**, with tighter role/encoding/decoded-sample checks: a 120-second, 48 kHz stereo float32 canonical reference is ~46.08 MB; PCM24 delivery is ~34.56 MB. A 40 MiB cap covers PCM24 but not float32 reference artifacts. For full-file sample-aligned A/B, publish **one full canonical PCM WAV reference** with actual counted frames, plus the chosen final result. Keep raw original download separate. Do not compare independently browser-decoded AAC against WAV and imply exact alignment. If a qualified browser needs a lighter listening path, publish explicitly labelled paired excerpt windows with identical source_start_sample/frame_count; never represent excerpts as full-file playback. Artifact roles/counts are fixed: one encoded original <=20 MiB; at most one canonical listening reference <=64 MiB; at most one selected result <=64 MiB; one summary <=64 KiB. No preview candidates or intermediate model outputs are uploaded. Enforce an aggregate **160 MiB hosted budget per logical job**, including abandoned-attempt objects, not merely per-object limits. Keep scratch audio/logs bounded at an initial **512 MiB per active job**, separate from read-only model assets; measure/qualify that budget before enabling auto. Reconcile/remove abandoned artifacts before any retry can consume the same reserved budget. Recheck actual hosted storage/egress and retention admission before applying this change. Propagate distinct input/reference/output bounds through UI, RPC, Storage, download and worker checks. Do not reduce fidelity to fit the old output cap.

One supervised global job initially. Overall deadline covers decode, analysis, candidates, render, verification and upload, rather than only render. Per-stage timeouts must fit that budget. Measure cold/warm RTF and peak RSS for each candidate on the actual private host; installed 48 GB RAM is not free headroom. Serial short-lived model workers release memory; no all-model cache, hidden bulk queue, automatic model downloads or cloud fallback. Do not expand the old 300-second render timeout or promise an ETA without these measurements.

Cancellation/revocation/expiry checks run throughout, and late attempts cannot publish. Reconcile uncertain completion before retrying. Add actual physical retention cleanup before calling the service unattended; existing 24-hour access expiry alone is not deletion.

## What the person sees

- Choose/drop a recording → **Analyze & Auto Clean**.
- Optional reconstruction clearly separate, off by default, unavailable states explained.
- Real phases: Analyzing, Comparing treatments, Cleaning, Balancing, Checking, Ready (only phases actually executed). Cancel and reconnect work across all stages.
- Automatic Original/Result listening with the same playhead and a **Match listening level** toggle independent of export loudness. Keep manual chat/instructions available for refinement.
- Two or three factual change lines, expandable skipped/rejected treatments, and a correctly labelled download. 'Already clean—original preserved' is a successful result. No invented improvement percentage or unconditional 'studio quality'.

## Owner-authorized pilot evidence obtained now

Metadata inventory of the authorized Lamo Zaweezan folder found 81 media files: 80 AAC streams and one existing PCM24 WAV, durations approximately 46.4–136.4 seconds; one exceeds 120 seconds. Existing processed WAVs must be excluded from original-source/held-out inventory; hash/deduplicate before splitting. Filenames do not establish speech, language, speaker count or music content.

The named **Flute 09.m4a.mp4** is AAC, mono, 48 kHz, 3,089,235 encoded bytes. A bounded local canonical decode and deterministic analysis counted 4,541,440 samples / 94.6133 seconds, reported full-band content and zero measured clipping. Unqualified spectral proxies suggest testing a room-echo candidate, but their low-confidence reverb reading is not a diagnosis or superiority evidence. This source does not justify automatic reconstruction merely by its filename or the heuristic result.

No audio was uploaded, modified, enhanced or transcribed for this planning audit. Read-only metadata and one local decode/analysis do not establish perceptual improvement. Detailed private inventory/triage remain in `/private/tmp`, not committed raw audio. Use this owner-approved folder as a development/pilot source, not as an independently qualified multi-speaker population or unseen acceptance corpus. Do not quietly repurpose earlier processed examples as fresh held-out tests.

## How to establish 'better than iZotope and Waves'

Current research must include **RX 12 Repair Assistant and Photon Voice Restore**, plus **Waves V17 Clarity Vx/DeReverb and Vocal Rider**, with sensible matched delivery. Compare automatic/default workflows and expert-tuned workflows separately, at equal operator-time budgets. These products already have local processing; privacy alone is not proof of a unique advantage. See [current vendor evidence](competitors.md).

Give all comparator arms the **same available input information**: no isolated clean stem, music sidechain or reference recording for a vendor if HawaVoClean receives only the mixed original. Freeze exact builds/model/network resets, decoder/rate, chain order and operator budgets in the manifest.

Use randomized native-language listening for speech quality, intrusive background, overall preference, intelligibility/word content, speaker consistency and artifacts; evaluate real level-riding/delivery separately. Preserve original and clean-control arms. Use current [ITU P.835 July 2026](https://www.itu.int/rec/T-REC-P.835-202607-I/en) as the method reference and verify its full procedure before claiming compliance. [Microsoft DNSMOS](https://github.com/microsoft/DNS-Challenge/blob/master/DNSMOS/README.md) treats predicted measures as proxies; they are secondary evidence here.

The existing [Sorani acceptance protocol](../../../sorani-evaluation-protocol.md) and [source assessment](../../../sorani-corpus-source-assessment.md) are drafts with explicit rights/approval/holdout/reviewer gates. The owner-provided folder permits this pilot evaluation; it does not silently approve those exact locked protocols, dataset terms or a release claim. Preserve their floors; an initial 90-clip language-balanced development proposal is not a substitute for the larger established acceptance design. Revise/version the protocol for the new selector and comparator conditions before approval. Separate development, acceptance and reserve by speaker/session/source fingerprint. Do not tune on acceptance outcomes.

Predeclare paired preference/quality margins and cluster-aware confidence intervals, report every language/condition and selector misroute, and do not hide losing/inconclusive categories. Evaluate actual automatic selections, not an oracle that retrospectively chooses the best output. No observed serious word/identity failure or clean-control regression; demonstrate useful improvement and no background damage in the intended strata before default enablement. Zero observed failures is not universal perfection.

Local inventory shows RX 11 and older WaveShells; current RX 12/Photon/V17 availability/licensing and reference renders are unverified. No vendor was installed, activated, trialed or purchased. Latest-version comparisons need appropriately licensed local processing or owner-provided reference renders. No benchmark outputs or superiority results exist yet.

## Build sequence and release gates

1. **Foundation:** final-deliverable/fallback guard ordering; native-rate/frame/channel contract; bounded full-quality M4A/MP4 canonical import; generated-artifact size and overall budget. Mutation, fallback, AAC-padding, non-48k, split/anti-phase stereo, clean/no-op (-0.5 dBTP source included), preview/full-plan parity, actual selected-core provenance and over-budget tests.
2. **Versioned strategy:** measured evidence, ready shortlist, representative previews, stage-once finishing, least-intervention/preserve, immutable decision/report/consent. Optional reconstruction never runs by default. Synthetic/controlled fixtures for engineering regression; owner-approved folder for pilot only.
3. **Hosted wiring:** typed request and capability/phase/summary schema, attempt paths and fenced publication, private owned reference/result reads, cancellation/restart/retention and independent admission control. Test in disposable database before live migration.
4. **Frontend:** add the real button to selected design 1, optional reconstruction, matched-level A/B and honest result explanations; complete keyboard/mobile/error/reconnect and worst-case two-minute stereo browser-memory checks. Qualify the reference WAV encoding on supported Safari/Chrome; use honest paired excerpt fallback if the full-file player is not qualified. No extra pages/model dashboard.
5. **Qualification:** locked pilot/acceptance procedure and real vendor comparisons, measure host budgets, calibrate selector, preserve a separate reconstruction arm. Do not call technical/synthetic tests a speech-quality win.
6. **Rollout:** resolve the existing publication mismatch first; feature remains unavailable until required policy/runtime/evidence gates pass. Publish through the existing route, verify served commit and signed-in real upload→engine→A/B→download. Bounded beta and comparative superiority are distinct release claims.

The owner has requested implementation; no additional generic 'go ahead' is needed. This document satisfies the requested plan-first step. Missing qualification inputs or runtime capacity must be reported specifically, never filled with invented success. The separate pending Lovable publication click from the prior frontend task is not resolved by this plan.

## Planning review

Independent engine, hosted-contract and competitor/evaluation reviews are complete. Consequential findings were resolved in this blueprint; see [review record](review.md). This is a planning-consistency pass, not a processing-quality or production-readiness pass.

## Evidence boundary

This research changes planning documents only. Model-cold readiness checks, media metadata inventory and a bounded local decode/heuristic analysis were performed. No new enhancement inference, quality benchmark, vendor render, app code, database, running service, model download, provider or deployment changed. Cloud AI remains disabled. 'Better than RX/Photon/Waves' is the target to test, not a result of this plan.
