# Conversational audio editing — development implementation

Desktop implementation baseline: 19 November 2026. Updated 24 November 2026 for
the public AudioGhost runtime and private website development contract. This is
source-checkout work, not a new signed production release, proof of live website
availability or a claim of universally best sound quality.

## Open the app

Double-click **Open HawaVoClean.command** in the repository. The launcher opens
the native desktop app and starts its private local chat service if necessary.
It uses installed assets; it never downloads models or enables cloud chat.

Load a recording and try:

- “Clean the voice and reduce room noise.”
- “Keep the speech and remove the music.”
- “Remove the dog barking.”
- “Actually, keep just the music instead.”

Read the proposed edit, choose **Apply to recording**, then compare Original and
Cleaned before saving. Asking the assistant does not start an audio job. Changing
the source retires the previous plan. Unsupported or unresolved requests ask for
clarification instead of silently running another operation.

## What runs where

The local Ollama model interprets text only. Qwen3:8b is installed in this
checkout's ignored `.local-ai` directory and served on a private loopback port.
The existing Ollama service on port 11434 is unchanged. Cloud chat is disabled.

Dialogue cleanup runs through the existing guarded Wiener/DFN3/WPE profiles.
Explicit Extract/Remove jobs run a separately installed, pinned AudioGhost
SAM-Audio Lite worker before optional dialogue cleanup. Extract selects the
model's target; Remove selects its generated residual. Other sound effects do
not automatically pass through a speech enhancer.

The queue, cancellation, A/B listening, existing export controls and immutable
audio/report generations remain shared. Requests go to workers through stdin,
not prompt-bearing process arguments. Source digests, selected stems, model and
runtime identities, settings and cleanup stage boundaries are retained in the
processing report. Signal checks do not prove that words or speaker identity
were preserved.

## AudioGhost model setup

The adapter now supports pinned AudioGhost v1.4 public FP32 model packs, shared
codec and T5 assets in the isolated local runtime. The owner accepted the exact
SAM License for this installation on 24 November 2026. Public model downloads
need no Hugging Face token, while the original gated Meta route remains a
separate option with its own access requirements.

The explicit model setup command verifies all seven pinned files and activates
their local receipt only after verification. Missing or changed assets keep
separation unavailable; processing never downloads them. See
[runtime setup](audioghost-runtime.md) for upgrade, activation and diagnostic
commands. A verified installation is separate from a successful real render or
listening-quality evaluation.

Large/High is the highest exposed separation preset. It is not a comparison
against every model, precision variant or reranker. CPU remains the default and
MPS remains experimental pending measurements. Desktop separation accepts
mono/stereo at 8–192 kHz, at most 120 seconds. The website contract uses the
tighter 20 MiB, 8–48 kHz, 120-second envelope. Streaming decode enforces actual
duration even when container metadata is wrong. Long-file separation and real
Sorani listening quality remain unqualified.

## Private website development contract

The v3 adapter accepts one whole-recording instruction plus up to four recent
text messages. Local planning chooses one operation: basic speech cleanup,
Extract one sound, or Remove one sound. Unresolved, compound or unsupported
requests produce a bounded clarification without processing audio. User text
cannot choose providers, model files, execution paths or the operator profile.

The website keeps one shared audio job at a time. Fresh capability checks must
confirm both installed local chat and sound separation before accepting a new
instruction job. Private requests travel in a local file, not process arguments.
The worker supervises cancellation, deadlines and memory/scratch limits, then
independently verifies the source reference, native timeline, audio bounds and
model/settings provenance before publishing private results.

Extract/Remove can return both the selected sound and the opposite
model-generated stem. “Other sounds” is not computed as original minus result.
Sound stems receive bounded attenuation for safe peaks; they do not automatically
pass through a speech enhancer. Failed separation is a failed job with no
published stems; only guarded cleanup may complete with the original preserved.
Reconstruction stays optional in the separate Auto Clean flow and is disabled
for these instruction jobs. Cloud AI remains disabled.

This describes the implemented transport and engine contract. The completed
24 November deployment, real Lamo renders, private downloads and measured local
capacity are recorded separately in
[the live integration status](../integration/AUDIO-EDIT-STATUS.md).
Perceptual and cross-vendor qualification remain separate.

## Historical desktop verification, 19 November 2026

- Real local-model prompts test speech extraction, noise removal, non-speech
  extraction, dialogue cleanup, follow-up changes and unsupported requests.
  `.local-ai/planner-live-verification.json` records the initial live protocol;
  additional paraphrase checks and earlier failures remain beside it. These
  generated instructions contain no user audio or personal data.
- A real browser check uploaded a synthetic two-second WAV, planned cleanup,
  applied it through the job API, and reached a completed master with A/B and
  report downloads. This proves plumbing, not real speech quality.
- Native Electron shell smoke test and all 45 desktop tests pass.
- UI production build, TypeScript checking and all 574 UI tests pass.
- Focused backend checks cover request contracts, model readiness, source
  lineage/publication, bounded decoding, symlink rejection, durable jobs,
  cancellation and chat response validation. Final counts are recorded below
  after all implementation changes.
- The broad unit run encountered sandbox-denied subprocess/shared-memory
  operations; those files are rerun with OS permissions. A pre-existing Resolve
  test expects nine trusted-sender checks while committed code has ten. This
  integration changes neither Resolve code nor that assertion.
- No real AudioGhost inference, listening comparison, enrolled-speaker
  restoration, signed packaging or final release qualification is claimed.

Final desktop-baseline verification: **157 focused backend tests**, **574 UI
tests**, **45 desktop tests**, the native shell smoke test, Ruff, strict mypy and schema generation
checks pass. **13/13 live local instruction cases** pass. All 16 training/checkpoint
tests and all 11 server lifecycle tests pass when rerun with OS permissions;
process-supervision tests also pass outside the sandbox. The unrelated existing
Resolve nine-versus-ten assertion remains failing. The initial broad run's
obsolete doctor-wording assertion was updated to test the corrected diagnostic
and passes in the focused suite.

The 24 November website extension separately passed 35 focused v3 worker tests,
17 existing v1/v2 worker tests, the disposable v1/v2/v3 SQL boundary suites, Ruff
and strict mypy for the worker and its new tests. These use synthetic fixtures
or simulated separation, and establish transport/validation boundaries rather
than real SAM quality or live hosted availability.

The subsequent live rollout completed real local Qwen/SAM extraction and full
Lamo voice-removal jobs, unchanged-original and both-stem downloads, aligned
playback, quiet-selection advice and clarification handling. The final selected
backend suite passed 373 checks and the website passed 44 checks, TypeScript,
lint and production build. These establish the bounded integration, not semantic
target accuracy or word-preservation quality; see the linked live evidence.

## Engineering references

- [Local chat setup](local-audio-chat.md)
- [AudioGhost runtime setup](audioghost-runtime.md)
- [Original dated assessment](audioghost-integration-assessment.md)
- `src/hawavoclean/assistant.py`: bounded local text planning and validated plans
- `src/hawavoclean/audio_edit.py`: separation, cleanup and publication
- `src/hawavoclean/separation/`: isolated worker and installation diagnostics
- `src/hawavoclean/website_edit.py`: bounded local-language website execution
- `src/hawavoclean/website_worker.py`: private website transport and validation
- `ui/src/components/AudioAssistant.tsx`: review-before-apply chat workflow

