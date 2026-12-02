# Automatic speech-cleaning quality strategy — 25 November 2026

## What the owner approved

The owner preferred B (Studio / DeepFilterNet3), confirmed that it sounds
natural, then asked for deeper automatic decisions and autonomous improvement.
That is a listening preference on the Lamo example, not a universal quality
qualification. Cloud AI and reconstruction remain off.

## Confirmed failures, rather than assumed causes

The original real automatic Flute09 job preserved the recording. A fresh trace
showed that the recording **passed speech/music eligibility**. A low-confidence
energy-decay echo proxy then shortlisted only Dereverb and Production. B was
never compared. Dereverb failed a technical check; Production showed no clear
benefit. The cause for this example was shortlist allocation, not the music gate.

The website also rendered DFN3 over the whole take, whereas the preferred native
B workflow uses source speech units with real neighboring context. Under the
new full-file sectional checks, the whole-take version fails in 36–48 seconds.
Its predicted local quality is 3.908/5; native-style contextual rendering yields
4.436/5 and passes the unchanged checks. A separate 75 Hz filter experiment
does not resolve this difference. The largest flagged waveform step at
43.2188 seconds is smaller after processing; that observation alone does not
prove speech fidelity. The solution changes the renderer, not guard thresholds.

An intermediate attempt that resegmented each short preview produced different
model contexts from the full recording. That approach was discarded. The final
plan freezes source-unit boundaries and contexts once. Each preview contains
the complete original context of every source unit contributing to its scored
passage. Full output replays those units. A 44.1 kHz regression verifies exact
preview/full sample agreement inside the scored passage, including resampling.

## Shipped decision behavior

1. Preserve the immutable original and decode/count its complete native timeline.
2. Retain conservative speech/music/uncertainty admission; no relaxed music gate.
3. Select an early, middle and later passage, totaling at most ten scored seconds.
   Channels are assessed by energy without cancelling opposite-phase stereo.
   Supply actual source context, never splice unrelated input through a model.
4. Compare at most two non-generative alternatives. A weak echo proxy cannot
   exclude DFN3. Observed source noise predictions can allocate the second trial
   to MossFormer2 instead of Dereverb. This only chooses what to test; it cannot
   authorize a result or override a safety/content gate.
5. Require technical checks and useful multi-axis improvement. A local drop in
   coloration, continuity, noise or overall prediction cannot be hidden by a
   better average elsewhere. These predictions remain experimental proxies.
6. Render the chosen treatment using the frozen plan. Verify the actual encoded
   file globally and in contiguous sections covering its complete timeline,
   including a merged short tail. Reject missing sectional evidence or a
   preview benefit that does not hold in the final file.
7. Apply indicated finishing once, retain the original as a valid outcome, and
   provide matched listening gain separately from export gain. Refuse to claim
   neural cleanup when no speech unit was actually rendered.

The hosted request-policy contract remains `speech-preserve-v1`; the measured
implementation is separately identified as `speech-multiwindow-2026-11-25` and
by source digests. No database permissions, authentication policy, credential,
file quota or job-concurrency setting changes.

## Natural-language integration

The existing local Qwen planner now chooses the same real automatic selector
for generic/natural cleanup and analysis requests. Explicit gentle cleanup
continues to select Production; explicit source selection continues to select
SAM. The website-only typed `smart_safe` intent maps to `EditPlan(clean, auto)`;
it does not invoke the desktop Smart Safe endpoint or enable reconstruction.

A real self-test caught Qwen initially interpreting “Keep all speech” as
cleanup. Explicit operation checks now reject a keep/remove-to-clean mismatch,
and the prompt names that distinction. Retesting “Keep all speech” and
“Extract speech” returns extraction; natural hiss cleanup returns automatic
cleaning. Narrow exact-English fallback remains labelled and local during a
chat outage; compound targets, regions and invalid controls still clarify.

The separation functional receipt now binds the two automatic-strategy adapter
files too. A fresh real two-stem MPS speech test under the final source passed
in 33.639 seconds. It proves functional operation, not separation quality.

## Pilot evidence and limits

Five approved Lamo originals and the already-clean B control were tested
serially. Source-bound adaptive-matrix results:

| Case | Result | Approximate elapsed time |
|---|---|---:|
| Flute09 | Contextual Studio selected; all eight final sections pass | 26.8 s |
| 25 | Original preserved; neither denoiser shows clear consistent benefit | 19.5 s |
| April1 | Original preserved; alternate final render fails an artifact check | 23.7 s |
| Content01 | Original preserved; no clear consistent benefit | 19.0 s |
| Ashtray12 | Studio selected | 24.2 s |
| Clean B control | Original preserved | 23.2 s |

Observed peak process-tree RSS stayed below 3.3 GiB in that matrix, within the
existing 8 GiB worker limit; all jobs stayed within the existing 300-second
budget. Those are observed pilots, not a guarantee for every two-minute stereo
input. The matrix preceded a final refusal of zero-rendered-unit claims and
chat-intent hardening; those changes have regression tests and a fresh real
functional test. The subsequent live full Flute job matches the tested local
render **byte for byte**, and its original download matches the approved encoded
source exactly: 4,541,440 native samples, 48 kHz mono, PCM24 result, 94.613333 s.

No clean ground truth, held-out population, transcript verification or native
listener panel was created. The three preserved originals are not claimed
perfect, already clean, or impossible to improve. Preservation means the
bounded selector did not establish a safe useful result. NISQA is not a
listener-qualified Sorani ranker, and the existing spectral/content-risk checks
do not prove words or speaker traits are unchanged. Vendor superiority remains
unmeasured.

## Speech-detector investigation

The official MIT-licensed Silero VAD was downloaded for local evaluation only:
commit `bfa5f8cef40abb5de2bd4a2f4c3f22778172dfec`, 2,241,404-byte JIT asset,
SHA256 `07b3e9d41c520f59db3ca3f38fb944eb87e641bc3108ba14254f062b3fd9b24a`.
Git blob identity, size and license were verified before loading. On these
originals it finds substantial speech; the energy units already cover roughly
98–100% of their timelines as speech. This does **not** establish missed quiet
speech as the main cause of preservation. The detector is not added as a new
production dependency or used to lower music protections.

Silero's official documentation distinguishes voice activity from foreground
speaker identity and notes voice-like music failure modes. AST/AudioSet was
also considered as a possible content classifier; adding a new classifier
without qualification would not repair the demonstrated shortlist/context
bugs. Sources: [official Silero repository](https://github.com/snakers4/silero-vad),
[official limitations/release discussion](https://github.com/snakers4/silero-vad/discussions/678),
[AST model card](https://huggingface.co/MIT/ast-finetuned-audioset-10-10-0.4593).

## Verification artifacts

Private full reports, canonical audio, source digests, failed hypotheses and
pilot renders remain under `.local-ai/auto-quality-v2/`; no private audio is
committed. Public bounded receipts are in `integration/`. The UI patch names
treatments clearly, removes repeated listening guidance and labels cleanup as
cleanup even when requested through chat. Final release/publication status is
recorded separately; a Git push alone is not proof of live publication.
