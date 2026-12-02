# Local separation engine audit for hawzhin.app

24 November 2026. Read-only source/runtime audit; no weights downloaded, no model
inference, no service restarted and no product source changed for this audit.
Existing owner memory was searched/read first. This document complements the
separate current-upstream/model/license audit.

## Reuse boundary

The local engine already supports a supervised, offline AudioGhost SAM-Audio path.
`separation/runtime.py` verifies three upstream Git blob identities at AudioGhost
79653d1a789f4fc73893d10733e2324ed088cecf, launches isolated Python3.11 through stdin,
bounds worker output, supervises cancellation/deadline and exclusively publishes a
validated selected stem. `separation/worker.py` verifies torch/torchaudio2.9 and
SAM source bb4c6999d2677c7402360e426afc01ddfad6dce0 before loading. The installed
manifest points to the existing ignored isolated runtime and compatible FFmpeg8
libraries. It still records models_downloaded=false.

The current loader/readiness expects official Hub cache paths for
facebook/sam-audio-{small,base,large}/config.json and checkpoint.pt, plus its actual
T5 model/tokenizer. A new safetensors mirror is not a drop-in replacement: update
and test the reviewed loader/asset manifest deliberately; do not fabricate an
HF-cache checkpoint name or bypass any applicable access/terms requirement.
`download_audioghost_model.py` currently requires a token and downloads unpinned
main revisions, so an explicit pinned setup path is preferable for the new model
source. Runtime/inference remain offline regardless of setup source.

Do not use the whole native `run_audio_edit()` path unbounded on the website. The
engine parent now permits3600seconds/4GiB, while each isolated pass remains120sec;
`audio_edit` implements longer overlap-add chunks. The website should retain its
independent20MiB,120second,mono/stereo8–48kHz admission and artifact bounds.

## Smallest website contract

Add a versioned separation branch to the existing private outbound job worker and
same global render slot. No public local engine/LLM endpoint or browser-to-localhost
call is needed. A browser loopback call would address each visitor's computer.

Client intent can remain small: version/mode=separate, instruction<=2000 printable
characters, original_name/content_type and reconstruction=false. The private worker
resolves the text into a closed plan: operation extract|remove, one target<=160
characters, optional finite time_range within the actual source duration, optional
explicit speech cleanup only, and server-owned engine/model/quality/seed policy.
Keep unknown UI/export/restore/command/path fields invalid. Existing native planner
returns many Studio operations and therefore cannot be executed blindly.

A lean first flow is upload → Understanding request → Separating sound → Checking
result → authenticated comparison/download. The explicit user separation action
can authorize a clear plan; an ambiguous/unrepresentable request returns a concise
clarification and publishes no success artifact. Show the interpreted Keep/Remove
and target, and allow cancellation. If a separate plan-review flow is added, do not
hold the global audio slot indefinitely while awaiting user review.

The strict v2 SQL manifest permits only reference/result and at most two generated
objects. A new branch must deliberately extend policy, roles, current-attempt path
allowlists and object count; never weaken all v2 checks. The minimum product can
retain **canonical reference + selected result**, which exactly matches existing
engine capability. If publishing both stems, SAM must decode target and generated
residual during **one** inference; expose original/reference, target and other
sounds with the selected result aliasing its appropriate stem. Three native FLOAT
WAVs at120sec/48kHz/stereo plus a20MiB source require about151.8MiB, within the existing
160MiB total bound; JSON/header overhead still needs checking. Reusing the old
count<=2 finish rule would reject such a job.

Remove returns the model's generated residual, not mathematical mixture-minus-
target. Label this honestly. Do not claim that target+residual exactly equals the
source or that a residual proves all selected content disappeared. No automatic
speech enhancer/leveler should process flute/music/SFX stems. Explicit cleanup of
extracted speech can run serially after SAM exits, with separate stage provenance.

## Natural-language readiness

`assistant.py` supports loopback-only Ollama structured outputs with validated
closed plans, no raw audio, no proxies or redirects, and cloud_text_available=false.
The Qwen3:8b manifest exists at127.0.0.1:11435, but an actual permission-enabled
800ms status probe found that service unreachable; only the labelled common-English
rules mode is currently available. Root must supervise that existing private local
service for open-ended instructions, leaving port11434 untouched.

Set HAWAVOCLEAN_OLLAMA_KEEP_ALIVE=0 for website planning and wait for unload before
SAM. Actual current code defaults to5m, despite older documentation saying unload;
that can retain roughly6GiB while SAM starts. Website worker currently forces
HAWAVOCLEAN_CHAT_PROVIDER=rules, so the new local planning child needs a deliberate
local-only provider setting. Current planner transport has a90sec bound; keep
planning under the whole job/cancellation/resource supervisor. Test real English
and requested non-English paraphrases, explicit target/removal polarity, followups,
ambiguous/negated requests and injection/unsupported operations. Schema validity
alone is not semantic-understanding evidence.

## Quality and routing hazards

`probe_separation_capabilities` combines generic vocal/music RoFormer with SAM.
A true combined available flag does not prove arbitrary target separation works.
Publish separate generic-vocal/music and open-prompt/SAM readiness, with the exact
installed model/provider and qualified limits. Existing cold asset presence is only
an absence check; the worker still verifies configuration/tokenizer/runtime.

The RoFormer classifier currently accepts modifiers including male, female and
language names, but always returns the generic vocal stem. Thus a request for one
sex/language/specific speaker can silently become all vocals. Restrict the website's
fast route to generic canonical vocal/music targets, or route qualified targets to
SAM/clarification. Do not label a RoFormer render as AudioGhost. At least one actual
arbitrary-prompt SAM inference is required to establish this requested integration.

Speech Auto Clean content/MOS guards are inappropriate for intentional separation:
large spectral/loudness changes are expected. Validate finite samples, exact source
rate/channels/frames, artifact bounds and stated physical finishing; retain actual
model/config/text-encoder/runtime hashes, seed/settings and selected role. Separation
semantics/target quality requires listening. Silence may be valid for a remove job.

Optional time ranges have a special existing meaning: separate a padded region,
splice it into the **full source timeline**, preserving mixture outside. They do
not export only that time interval. Explain this or clarify a cropping request.
The untouched outside region may have original true peak above-1dBTP; do not reuse
v2's global processed-peak gate and then alter outside audio merely to pass it.
Either define/test a source-relative scoped peak policy or keep the first website
separation scope to full recordings. Full-recording exports can use one attenuation-
only linked finishing policy and verify the actual encoded output.

## Capacity and pilot recommendation

Current read-only telemetry reports48GiB system memory and72% system-wide memory
free. Isolated torch2.9 is MPS-built and MPS-available when tested with real process
permission; its recommended allocation is40,200,896,512bytes (~37.44GiB). A restricted
probe returned false, so do not mistake that for missing hardware. This is momentary
headroom, not a model-capacity qualification.

The pinned SAM Lite worker explicitly uses FP32 for CPU/MPS and25sec overlapping
chunks. High means32 midpoint steps, i.e.64 transformer forwards per chunk/channel.
MPS automatically uses transformer batch1 and codec decode batch1; stereo doubles
work. A full94sec Flute source needs about four mono chunk passes, before overhead.
The existing website8GiB process-RSS/300sec job limits are not SAM-Large qualification.
RSS also does not capture every unified GPU allocation. Pilot progressively with
short authorized crops, then a full authorized source, with bounded process/MPS
memory, cancellation, actual step progress and a measured job deadline. Unload local
chat first, run only one model job, and do not change system GPU/power limits.

Use an installed model/precision only after actual success at the advertised length;
no silent Smaller/Fast or CPU fallback labelled best/Large. The48GiB host may support
Large, but no actual weight/inference run has established its cost or stability here.
Use Lamo speech extraction/removal and a justified arbitrary prompt, plus a known
positive/negative control. A filename such as Flute09 does not establish that a
flute is audible. Downloaded stems, channel/time alignment, measured bounds,
provable model provenance and user-listenable A/B are required; they do not prove
universal quality or superiority over commercial tools.

## Suggested edit ownership

1. Root/model owner: exact permitted pinned assets, cache/runtime loader readiness,
   model download, progressive real inference capacity/quality evidence and service
   setup with no cloud fallback.
2. Separation engine owner: a narrow website separation/planning wrapper, selected
   (or deliberately dual) stem validation/finishing/provenance, isolated worker
   extension only if dual output is agreed, and meaningful cancellation/shape/
   silence/role tests. Keep Auto Clean source independent.
3. Backend owner: additive v3 mode/policy/limits/capability/phase/manifest RLS and
   current-attempt publication/cleanup boundary tests, preserving old modes.
4. Frontend owner: new explicit sound-separation request, local-assistant/capability
   state, clear interpreted target, actual progress, aligned Original/Result/Other
   controls as applicable, ownership-lifetime cleanup and authenticated downloads.

Root should freeze selected-only versus both-stems and full-clip versus scoped
semantics before parallel edits. Those two choices determine SQL/artifact/UI scope.

## Implemented wrapper and actual local planner smoke (2026-11-24)

The agreed v3 scope is whole-recording, one target, with both model-generated stems.
`website_edit.py` forces SAM, keeps an immutable native-rate FLOAT reference, requests
selected and companion from one call, verifies reference/source identity and exact
rate/channel/frame alignment, and applies only shared static attenuation to the
PCM24 stems. Speech-MOS/content guards are deliberately absent for arbitrary sounds.
Model/config/text-encoder hashes, actual device/provider and stem roles are required.
Clarification produces only a bounded summary and phase, with exit status2; failures
never become successful cleanup. Cleanup calls the existing guarded engine using a
new strictly validated typed `{profile,strength}` option, preserving the existing
text/manual/Auto CLI behavior.

A real Qwen3:8b experiment exposed why the native desktop planner must not be reused
unchanged: 'Keep the flute' also proposed StudioPro cleanup, a0–10s region, HPF,
de-essing, tonal restoration, Podcast delivery and stereo processing. Rejecting all
those extra options was correct but made a simple website command unusable. The
website now reuses the same bounded loopback-only transport and installed model with
a separate trusted prompt and closed five-field schema: operation, target,
cleanup_profile, strength, explanation. No native desktop planner API changed.

Actual plan-only loopback checks (no audio/SAM inference) returned:

| Instruction | Observed result |
| --- | --- |
| Keep the flute | extract; English target flute; provider ollama |
| Remove the voices | remove; target speech; provider ollama |
| Separate one of the voices | clarification: what distinguishes the voice? |
| Do not remove the flute | clarification of the wanted result |
| Remove flute then clean speech | clarification: choose one change |
| تەنها دەنگی شمشاڵ بهێڵەوە | extract; target flute; provider ollama |

The first Sorani trial transliterated the instrument as 'sheshal'. Adding a trusted
common-acoustic-terminology example (شمشاڵ = flute) produced the English target in
the retest. This is evidence for these requests, not general multilingual quality
qualification. Each actual check used keep_alive0 and explicitly confirmed the
configured local model was absent from `/api/ps` afterward. Local AI unavailability
may yield clearly labelled limited English rules, but heavy separation fails closed
unless chat memory release can be confirmed. Cloud AI remained disabled.

Validation:69 dedicated wrapper/closed-planner tests plus21 existing Auto Clean
regression tests passed; Ruff and strict mypy passed on the changed implementation
and dedicated tests. Those tests use controlled model/transport outputs and bounded
real audio decoding/encoding/measurement only. They do not qualify SAM quality,
capacity or audible selection accuracy; root owns those real Lamo pilots.

A separate controlled process test now exercises the actual standalone SAM worker's
entry point and watchdog without importing torch, transformers or NumPy: a fake
website parent starts a detached child in its own session, child reaches the guarded
inference function, then the parent is SIGKILLed. The child exits within the bounded
five-second check, established by EOF on a pipe held only by that child. This avoids
privileged process inspection and does not confuse a dead zombie with a running
worker. The test passed in0.42sec; Ruff and strict mypy passed. The watchdog starts
inside `worker.main()` before the function that imports any model libraries. Normal
supervised cancellation remains covered separately by worker/runtime tests.

Review also found and the backend owners corrected acceptance of a completed
preserved-original separation: only cleanup may preserve the original; failed SAM
must fail without a completed artifact manifest. Worker and SQL now also require a
published complement's declared role to be the opposite of the selected stem.

A later real CLI trial found another planner edge case: the model produced valid
extract/flute fields with an explanation consisting only of one space. JSON
minLength1 accepted it, but the typed model stripped it empty and rejected the plan.
The wrapper now synthesizes only a missing display rationale for otherwise typed
clean/extract/remove plans; it never repairs execution parameters or a clarification.
A JSON-schema non-whitespace regex was trialed and removed because the local service
rejected that generation format and triggered labelled rules fallback. Final actual
checks after removing the regex succeeded with genuine provider ollama/fallback null:
keep flute twice, remove voices => speech, and ambiguous voice clarification. Final
`/api/ps` was exactly `{models:[]}` before handing the host to real SAM inference.
Four regression cases cover blank rationale versus invalid execution fields.

Root also found that an inherited legacy `TRANSFORMERS_CACHE` redirected T5 lookup
away from the fully verified offline Hub cache. The installer-owned worker environment
now forces its HF_HOME/Hub roots and removes all three legacy Transformers/BERT cache
aliases. Three isolated regression cases verify this and preserve explicitly selected
custom-runtime cache settings. The public-model suite passed68 cases; the updated
wrapper/watchdog/Auto suite passed95. These checks required no model inference or
network access; only the separate actual planner smoke used private loopback.

Root's real controls later established that the named Flute09 recording behaves as
speech: a six-second speech extraction retained roughly original loudness, while
full-recording flute extraction was near-silent and the companion held the voice.
A filename is not evidence of an audible instrument. At root's direction, extraction
now emits a non-blocking `quiet_selection` warning when final selected LUFS<=-60 and
original LUFS>-50. The warning says the target may be absent or not reliably isolated;
it changes neither the requested operation nor valid quiet output. Quiet removal is
valid and receives no such warning. Quiet-extraction summary text avoids claiming
that the requested sound was successfully kept. Eight exact meter-boundary cases
plus one real silence/encoded-artifact test were added; UI owner was asked to expose
the warning visibly and label the target 'Requested sound'.
