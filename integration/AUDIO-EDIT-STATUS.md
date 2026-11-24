# Local natural-language audio editing — 24 November 2026

HawaVoClean's **Ask for a change** flow is working at
https://hawzhin.app/audio-cleaner. Local Qwen interprets the instruction; the
private Mac executes cleanup or AudioGhost/SAM separation. Cloud AI is disabled.
The final website release is `ce483390`; its public assets and signed-in result
page were verified after publication.
Analyze & Auto Clean remains available independently, with reconstruction
optional and off by default. This is a bounded one-job integration, not a
perceptual-quality certification or an iZotope/Waves comparison.

## What is connected

- The browser sends the original instruction and up to four recent clarification
  messages. It cannot choose a provider, model path, command or engine settings.
- A closed local planner permits basic cleanup or one whole-recording sound to
  keep/remove. Unsupported regions, compound edits and ambiguous voice identity
  ask for clarification. A follow-up starts from the same immutable original.
- Separation uses Large/High, FP32, seed 0 on the measured MPS provider. It makes
  one inference for both the target and the model residual. The companion is
  downloaded lazily; it is not original-minus-target subtraction.
- Reference, selected result and optional companion are checked independently
  before publication. Exact native rate, channel count and frames are retained;
  final stems receive shared attenuation only when needed for the peak ceiling.
- The original and results remain private to the signed-in owner. The existing
  private worker credential gains only the bounded v3 artifact scope approved by
  the owner. Anonymous capability access was refused with HTTP 401.

## Installed and verified locally

The owner accepted the SAM License dated 19 November 2025. Seven pinned assets
were verified, including the 11,745,701,648-byte Large FP32 model, shared codec,
T5 weights, configuration and tokenizer files. Standard public copies require no
Hugging Face credential. The optional gated TV models are not installed.

AudioGhost helper revision: `e1691a32dc595871079894efb296d42bfb985400`.
SAM code revision: `bb4c6999d2677c7402360e426afc01ddfad6dce0`.
Exact pins and setup commands are in [the runtime guide](../docs/audioghost-runtime.md).
Model files, accepted-license record, credentials, raw recordings and pilot WAVs
stay under ignored private storage.

An operator-owned functional self-test receipt binds the exact profile, runtime
manifest, model receipt and seven implementation/helper files. Missing or stale
receipts block capability publication and new v3 jobs. A separate isolated
runtime probe runs once per valid worker-start fingerprint, without importing
large model code into the broker or probing during active inference.

The private local chat service starts at login on loopback port 11435, with
`OLLAMA_NO_CLOUD=1`, one loaded model and zero keep-alive. Every separation
explicitly unloads the instruction model and verifies it is gone first. The
audio worker also starts at login. Neither service changes the Mac's power settings.

## Real checks

- A local instruction-driven May3 Lamo cleanup produced a real processed WAV,
  with local Qwen, unchanged native timeline and no reconstruction/cloud AI.
- Serial Large/High pilots on the approved Lamo crop: MPS 52.312 seconds, CPU
  70.467 seconds. The later final-source positive speech pilot took 31.734
  seconds with warm file caches. These are measured runs, not service promises.
- The full 94.613-second mono Lamo recording completed a local five-chunk render
  in 150.952 seconds. Peak sampled process-tree RSS was 19,455,184 KiB; sampled
  Metal driver allocation was 19,622,248,448 bytes. The full pilot predates only
  the later provider-identity and quiet-selection reporting guards; its source
  fingerprint is retained privately. The final functional receipt comes from
  a positive speech render under the frozen final source.
- A real signed-in website **Keep the speech** job completed. Its selected WAV,
  companion WAV and unchanged original were downloaded and matched the server
  manifests. Playback worked; A/B switching retained the 5.9-second position.
- A real website **Remove the voices** job completed on the full original
  M4A/MP4. Both generated downloads retain all 4,541,440 frames at 48 kHz mono.
  The 3,089,235-byte original download is byte-identical to the approved source.
- A real very-quiet extraction displayed the visible advisory rather than
  claiming that the requested sound was confidently found. Quiet removal remains
  valid. Ambiguous speech and clarification follow-ups are checked separately.
- Final targeted backend/model/process suite: **373 passed**. Frontend checks:
  **44 passed**, TypeScript, scoped lint and production build. Disposable SQL
  v1/v2 regression and v3 ownership/admission/provenance/expiry tests passed.
  Repository-wide Ruff and strict mypy passed.

Evidence: [backend application](audio-edit-backend-proof.json),
[server records without private object paths](audio-edit-server-proofs.json),
[live extraction](audio-edit-live-extract-proof.json),
[live full removal](audio-edit-live-remove-proof.json),
[real clarification and quiet-selection UI](audio-edit-conversation-proof.json),
[measured local capacity](audio-edit-local-capacity-proof.json),
[local cleanup](audio-edit-local-clean-proof.json),
[public release](audio-edit-public-release.json),
[website patch](audio-edit-website.patch).

## Operating limits and remaining qualification

One job globally; source up to 20 MiB, 120 seconds, mono/stereo, 8–48 kHz; generated
files up to 64 MiB each, total job budget 160 MiB. V3 has a 3,600-second whole-job
deadline, 30 GiB process-tree RSS cap and an MPS allocator cap of the lesser of
24 GiB or 75% of the recommended working set. Existing Auto Clean retains its
300-second/8-GiB limits. Failures never become successful separation no-ops.

The Mac must remain online. Capability signals expire after 90 seconds. Results
expire after 24 hours; the existing bounded private-worker maintenance removes
expired non-running objects. Uncertain running work remains held for an operator
instead of being duplicated automatically.

The real capacity pilot is mono, approximately 95 seconds. Two-minute stereo
throughput, unattended uptime, multiple physical browsers/accounts and perceptual
speaker/word/music fidelity have not all been qualified. Signal and hash checks
do not establish semantic target accuracy. Large/High is an exposed preset, not
proof of a universal quality winner. Human listening and vendor comparisons
remain open.

Browser verification note: the in-app automation downloaded the first file
after navigation reliably, while a subsequent `downloadMedia` call timed out.
Reloading the completed job and loading its previews allowed each original and
stem download to be verified. No browser security settings were changed; this
observation is not a claim about every browser's download behavior.
