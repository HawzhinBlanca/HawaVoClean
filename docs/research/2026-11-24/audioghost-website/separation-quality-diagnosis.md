# SAM Audio quality diagnosis for HawaVoClean

Checked 24 November 2026 against primary upstream documentation, the paper and
the reviewed local source. This is diagnostic research, not another listening
test. The owner's report that speech/background separation sounds poor is a
quality failure to investigate even though the local render and file checks pass.

## What the current engine actually provides

The reviewed AudioGhost v1.4 Lite loader removes the vision encoder, text/visual
rankers and automatic span predictor. Its text-conditioning and separation
backbone remain; manual temporal anchors are supported internally. HawaVoClean's
current website adapter uses one seed/candidate, no anchors, 25-second chunks,
and 32 midpoint steps for High. Both model stems are decoded. Source:
[reviewed Lite implementation](https://github.com/0x0funky/audioghost-ai/blob/e1691a32dc595871079894efb296d42bfb985400/backend/workers/sam_lite.py),
and local `src/hawavoclean/separation/worker.py`.

These omissions matter when comparing with published quality claims. Meta's
paper configuration uses 16 midpoint steps, eight-candidate reranking and
predicted temporal spans for text prompting. Its long-form method combines
overlapping latent predictions at every integration step. AudioGhost instead
finishes independent chunks, then crossfades decoded audio with shared noise.
Crossfading is not that latent multi-diffusion algorithm. The paper also notes
that most training clips are shorter than 30 seconds. Source:
[paper, inference and long-form sections](https://arxiv.org/html/2512.18099v1#S6.SS1).

An official repository contributor stated in June 2026 that multi-diffusion had
not been implemented there. That dated status, plus the current Lite code,
means replacing the loader with the full public API does not automatically
reproduce the paper's long-form method. Source:
[Meta repository discussion](https://github.com/facebookresearch/sam-audio/issues/102).

This does **not** establish that Lite's memory/numerical optimizations caused
the audible failure. Loading omitted modules only to leave their features
disabled would not address the missing candidate selection or temporal cues.

## Prompt and model selection

Current Meta instructions recommend lowercase noun/verb phrases matching the
sound, such as `man speaking`; the local planner should preserve the user's
instruction separately from that bounded sound description. Meta documents
positive/negative temporal anchors, candidate reranking, and TV variants aimed
at better target correctness. Its published table lists speech scores of 4.25
for Base, 4.03 for Large and 3.99 for Small. These figures justify testing model
choices, not declaring one universally best. Source:
[official prompting and model documentation](https://github.com/facebookresearch/sam-audio#prompting-methods).

The paper says absolute subjective ratings depend on the paired baseline, and
its overall scale analysis favors Large on most tasks. More ODE steps generally
help, but they are not a substitute for selecting among candidates. Consequently,
neither the table nor High's step count predicts which output the owner will
prefer on Lamo. Source:
[paper, latency and model-scale analyses](https://arxiv.org/html/2512.18099v1#S7.SS6).

## Recommended diagnosis and next experiments

1. **Treat cleanup and source selection as separate intents.** Route requests to
   clean/denoise a voice through the existing guarded speech-cleanup candidates.
   Use SAM for explicit selection/removal of a sound. This is a recommendation,
   not a claim that speech cleanup has already won this comparison.
   DeepFilterNet is explicitly a speech-enhancement/noise-suppression framework;
   it is an appropriate existing local comparison. Source:
   [DeepFilterNet](https://github.com/Rikorose/DeepFilterNet).
2. **Compare a representative noisy excerpt under 25 seconds first.** Include
   audible speech plus the background the owner wants removed. This isolates
   within-chunk behavior from long-form stitching. A voice-dominant or silent
   six-second control establishes limited functional behavior, not useful
   background separation.
3. **Keep the comparison small and controlled.** Use the untouched source,
   guarded Wiener, DFN3, and SAM with a few explicit descriptions such as
   `person speaking`, then fixed seeds/16-versus-32 steps. Change one factor at a
   time. Include SAM followed by mild speech cleanup only when preserving
   speech is the explicit goal; do not send music stems through it.
4. **Choose by level-matched listening and speech preservation.** Check actual
   background leakage, missing consonants, watery/metallic artifacts and changes
   to voice identity. A nearly silent residual, louder result, valid timeline,
   or low estimated noise floor is not sufficient. The noisy original is not a
   clean ground-truth reference for objective quality scoring.
5. **Add richer SAM conditioning only after the baseline result is understood.**
   Internal Lite anchors can be tested locally without downloading a new model,
   but exposing them through the website requires a bounded contract change.
   Base/Small comparisons, TV checkpoints, predicted spans and multiple
   candidates are separate measured experiments; none promises a fix.

## Actual Lamo diagnosis and local comparisons

The owner clarified that the unwanted background is hiss, room noise or echo.
The first shared comparison used the actual full website speech target and
model residual. Their hashes and exact timelines match the recorded live job;
this is not a swapped-file or offset failure. The speech output retains about
96% of source energy, correlation is 0.99458, and diagnostic quiet windows are
essentially unchanged. The residual is roughly 54 dB below the source. That is
consistent with the owner's poor-cleaning report: the mixture was assigned to
the semantic speech source rather than usefully denoised.

`website_edit._separate` explicitly records `speech_cleanup_applied=false` and
performs shared peak attenuation only. The current path rejects combined
separation/cleanup requests. Its self-test proves execution and artifact
integrity, not successful background removal. The earlier integration result
must not be treated as an approved listening result.

Two real existing speech-cleaner comparisons were run on the same original
first 20 seconds, Natural mode, one pass, input-matched loudness, reports retained:

| Route | Actual processing | Change in lowest-energy source windows |
|---|---|---:|
| Existing SAM speech | Source selection, no denoiser | +0.07 dB |
| Studio / DFN3 | One enhanced unit, no fallback | -24.77 dB |
| Studio Pro / MossFormer2 | One enhanced unit, no fallback | -15.90 dB |
| Dedicated Dereverb | One enhanced unit, no fallback | +0.09 dB |

These windows are diagnostic energy proxies, not clean-ground-truth noise labels.
Less background energy does not establish better speech or unchanged words.
All three new processing reports passed signal checks. All comparison clips keep
960,000 native samples at 48 kHz mono. Separate PCM24 listening copies use attenuation only to
match approximately -25.66 LUFS. Reconstruction and cloud AI are off throughout.
The owner has not approved either new cleanup candidate's listening quality.

The current Studio lock actually sets `wpe_dereverb=false` and
`tail_suppress=false`, despite the older broad algorithm description. Studio Pro
also has no WPE pre-stage. The dedicated discriminative dereverb comparison did
not materially reduce these measured quiet windows; that alone does not assess
reverberation. Do not advertise echo removal from the denoiser comparison.

Private audio, full reports and signal analysis remain under
`.local-ai/quality-investigation/`; a bounded non-audio summary is in
`integration/audio-quality-review-20261124.json`. The source and old outputs are
retained. Production engine/routing code was not changed by this investigation.

The most plausible issue to test first is task/configuration mismatch:
semantic selection of a speech source need not remove all noise perceived as
belonging to that source. That is an inference from the task and current path,
not a confirmed diagnosis of this recording. Also inspect the implementation
and actual selected/residual roles; do not dismiss an engineering defect merely
because the model runs.

## Optional ranking is not a free quality switch

SAM Audio Judge compares mixture, separated output and text across recall,
precision, faithfulness and overall quality. Its model card is gated, and a
single current weight file is about 6.14 GB; predicted spans and CLAP require
additional assets. A full ranking/localization pipeline needs a new local
memory/latency plan, potentially staged generation and ranking, plus access
approval where required. Sources:
[Judge model card](https://huggingface.co/facebook/sam-audio-judge),
[official file listing](https://huggingface.co/facebook/sam-audio-judge/tree/main),
[AudioGhost architecture](https://github.com/0x0funky/audioghost-ai#-performance).

Local capacity reported by the implementation operator: 48 GiB physical memory,
24 GiB MPS allocator cap and 30 GiB website edit process-tree limit. These are
separate bounds, not evidence that a larger combined pipeline fits.

No audio was uploaded, no terms accepted, no credentials created, no models
downloaded and no inference run for this research. Cloud AI and optional voice
reconstruction remain disabled. Functional installation/self-test receipts must
not be presented as perceptual-quality qualification.

Task clarification received after this review: the immediate complaint is hiss,
room noise and echo. The owner-reported separation quality remains failed while
the root agent compares the existing local speech-cleanup profiles on the same
approved excerpt. This is not a reason to download Judge/span/TV models or
select a new production model from cross-table ratings.
