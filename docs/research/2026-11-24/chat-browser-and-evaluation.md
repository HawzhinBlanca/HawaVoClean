# Chat, browser execution and quality evaluation

Research date: **24 November 2026**. This is source research and a proposed test
design. No new model was installed, benchmarked or activated in this review.

## Findings that affect the integration

| Development | Verified evidence | Decision for HawaVoClean |
|---|---|---|
| Smaller current local chat models | Qwen3.5 has 4B/9B local Ollama variants. Google also publishes Gemma 4 and local Ollama variants. These are available alternatives, not demonstrated winners on our commands. [S1–S4] | Keep the installed Qwen3:8b as the baseline. Evaluate Qwen3.5:4b and Gemma4:12b; expand to Qwen3.5:9b if needed. Choose by exact instruction accuracy, clarification behavior, memory alongside audio models and latency. |
| Specialized tiny function callers | FunctionGemma is a 270M model designed for function calling and further task specialization. Its vendor demo results depend on fine-tuning. [S5] | Defer a custom fine-tune until there is a consented, labelled command set and evidence that planner cost is material. Do not replace multilingual chat with an untested tiny model. |
| Local constrained output | Ollama accepts JSON Schema and recommends validating parsed outputs. Its current cloud service does not support this structured-output feature. [S6] | Preserve local-only structured planning and independent server validation. No cloud fallback. |
| Structural validity is not intent accuracy | A September 2026 preprint separates valid schema from correct meaning and reports remaining semantic errors despite constrained decoding. [S7] | Evaluate “remove music” versus “keep music”, scope, negation and follow-ups independently of JSON validity. Treat this paper as research evidence, not a guarantee about every model. |
| Better browser AI support | Transformers.js 4.3.0 adds experimental structured generation and WebGPU support for Safari 26+; the official release listing also shows 4.3.2. [S8] | Browser inference is increasingly useful, but optional. Do not say Safari has no support. Do not make a multi-gigabyte model download a prerequisite for uploading a recording. |
| Browser resource boundaries remain | ONNX Runtime Web documents model-file, allocation and WASM memory constraints; Hugging Face still flags device/browser-specific WebGPU behavior. [S9–S10] | Retain waveform, playback and lightweight analysis in the browser. Defer a fully in-browser copy of the current Python/MLX/SAM pipeline until conversion, device coverage and audio parity are proven. The documented WASM limit is not a universal limit on every WebGPU framework. |
| Predicted quality can be misleading | A 30 September 2026 study improved several predicted MOS values without a corresponding MUSHRA listening improvement on the tested systems. [S11] | No model is promoted solely because DNSMOS/NISQA rose. Validate meaning, speaker and intended retained sounds, with listening tests on held-out recordings. |
| Current challenge evaluation is multidimensional | URGENT 2026 combines quality, content, speaker/emotion and subjective evaluation; its blind final ranking uses listener tests. [S12] | Use a smaller task-specific version of that approach. Public challenge scores are useful screening evidence, not proof for Sorani customer recordings. |

## Proposed command pipeline

`message + selected file/region + current edit state + measured diagnostics`
→ `local planner`
→ `closed operation plan`
→ `server capability and ownership validation`
→ `preview`
→ `explicit full processing`.

The planner returns operations and bounded parameters. It never chooses filesystem
paths, commands, download locations, credentials, spending allowances or authorization.
The server resolves opaque user-owned source and region IDs. Store the plan version,
source digest and parent-result ID so “less aggressive” modifies the intended take.
Preserve original instructions alongside any English target description needed by a
separation model; test translation, negation and speaker ambiguity. A schema-valid
request to remove the wrong thing is still a failed plan.

Do not claim the text planner listened to the recording. A diagnosis may use measured
noise/clipping/loudness observations, clearly bounded by what those measures detect.
Ask the visitor to mark a region or choose a voice when the requested speaker/sound is
ambiguous. “Speech versus music” and “one person versus other people” need distinct
capabilities. Refuse or clarify unsupported requests without silently substituting
ordinary denoising.

Start with a bounded context window and serial scheduling on the pilot machine.
Measure the trade-off between keeping the planner warm and freeing memory for audio
models. Larger default context and larger parameter count do not establish better
quality for this narrow task. Pin model digest, tokenizer and inference version;
`latest` is not an adequate release identifier.

## Proposed benchmark before selecting defaults

These are proposed evaluation sizes and gates, not completed results or statistical
proof that the application is universally safe.

1. **Command suite:** at least 120 reviewed cases across English, Sorani and Arabic,
   including mixed-language text, typos, negation, contradictory instructions,
   follow-ups, source replacement, unavailable models and malicious instructions.
   Score operation, target, time range, strength, clarification and invalid-request
   rejection separately. Report each language, not only an overall average.
2. **Audio corpus:** initially 90 short recordings, balanced across those languages,
   covering speech/noise, reverb, music, overlap and device degradation. Include
   pristine controls, target-absent clips and controlled mixtures with known clean
   references. Add 20 longer recordings for drift, chunk boundaries and resource
   behavior, within each engine's supported limits, and 15 sound-target mixtures
   including absent-target negatives. Obtain rights/consent; do not send recordings
   to outside APIs by default. See the audio dossier for the category allocation.
3. **Limited candidates:** existing HawaVoClean baseline plus at most two relevant
   challengers per operation. Evaluate a denoiser on denoising and a separator on
   isolation. Do not compare different task scores as one leaderboard.
4. **Blind listening:** use fluent listeners for each language, randomized identities,
   matched audition loudness, and separate ratings for clarity, naturalness, retained
   speech/identity and intended removal. Use reference-based listening only where a
   valid reference exists. An adapted A/B test must not be called a standards-compliant
   MUSHRA study without following its full protocol. [S13]
5. **Fidelity:** manually review names, numbers, negation, quiet consonants and overlap.
   ASR word/character error is a supporting signal and can itself be biased. On known
   mixtures use appropriate reference metrics and retained-target leakage measures.
   Check stereo, duration, sample count, clipping, silence and chunk transitions.
6. **Performance:** record exact device/model/precision, cold/warm loading, peak RAM
   and VRAM, per-operation processing time, successful cost per audio minute and failure
   rate. Include retries, previews and startup in cost, not only neural inference time.
7. **Promotion:** retain the baseline unless the challenger improves the intended
   task without unacceptable content/identity regressions. Report uncertainty and
   per-language results. If evidence is tied, prefer the simpler/lower-cost option.
   A finite passing test set cannot establish zero future word damage.

Use one versioned engine choice per capability after qualification. Do not run every
candidate for every visitor by default. An optional second take should preserve the
previous result and disclose additional processing; identical seeds are not a promise
of identical output across hardware or precision.

## Source register

All sources accessed 24 November 2026. Publisher/model-card claims are not independent
local benchmark results. Primary preprints are labelled as research rather than products.

- **S1:** [Qwen3.5-4B model card](https://huggingface.co/Qwen/Qwen3.5-4B), official Qwen model; family citation February 2026.
- **S2:** [Ollama Qwen3.5 variants](https://ollama.com/library/qwen3.5), official runtime registry; mutable tags.
- **S3:** [Gemma 4 model family](https://deepmind.google/models/gemma/gemma-4/), official model description.
- **S4:** [Gemma with Ollama](https://gemma.ai/deployment/ollama/), official local deployment documentation. Download sizes vary by quantization/runtime; they are not runtime-memory measurements.
- **S5:** [FunctionGemma overview](https://deepmind.google/models/gemma/functiongemma/), official model overview; task-specific fine-tuning is material to its demonstrated performance.
- **S6:** [Ollama structured outputs](https://docs.ollama.com/capabilities/structured-outputs), current official documentation.
- **S7:** [Constrained Decoding Eliminates Structural Failures in Small LLMs but Reveals a Scale-Dependent Semantic Gap](https://arxiv.org/abs/2609.23742), preprint, 20 September 2026.
- **S8:** [Transformers.js 4.3.0 release](https://github.com/huggingface/transformers.js/releases/tag/4.3.0) and [official release listing](https://github.com/huggingface/transformers.js/releases), September/October 2026.
- **S9:** [ONNX Runtime Web large-model guidance](https://onnxruntime.ai/docs/tutorials/web/large-models.html), current official documentation; constraints apply to the documented implementation.
- **S10:** [Transformers.js WebGPU guidance](https://huggingface.co/docs/transformers.js/main/en/guides/webgpu), current official documentation; interpret alongside newer release notes.
- **S11:** [Improving Predicted MOS Scores, Not Perceived Quality](https://arxiv.org/abs/2609.39028), primary preprint, 30 September 2026.
- **S12:** [URGENT 2026 Track 1 evaluation](https://urgent-challenge.github.io/urgent2026/track1/), official challenge; page advertises a 3 November blind-test update.
- **S13:** [ITU-R BS.1534-3](https://www.itu.int/rec/R-REC-BS.1534-3-201510-I), current in-force listing for MUSHRA; standards availability does not mean this proposed pilot has followed the protocol.
