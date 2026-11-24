# HawaVoClean Analyze & Auto Clean — real engine audit

Date: 24 November 2026. Plan-only audit; no product, service, model, provider or configuration changes. Inspected source checkout at root HEAD `4932d7a7` plus current working-tree website worker. Source comments containing benchmark claims are treated as local historical descriptions, not fresh quality proof or independent vendor comparisons.

## Finding

Most of the processing pieces already exist. The missing work is a trustworthy automatic orchestration/selection layer and its qualification, not another generic chat model. Simply exposing current `--mode smart_safe` as a production-quality automatic button would bypass explicit qualification boundaries and inherit final-output verification and rate-contract problems below.

The owner clarified **speech first; preserve music/background when uncertain**. The baseline must therefore include untouched original, and uncertain speech/music/crosstalk must abstain from speech-only enhancement or target removal. Do not infer permission to extract voices or remove a backing track from the Auto Clean action.

## Runtime readiness checked now

A bounded 45-second subprocess ran `capabilities_v1()` with HF/Transformers offline and `OLLAMA_NO_CLOUD=1`. It exited 0 without inference, network downloads, or starting a service. `natural_contract.py:1–13` specifies that this inspection checks dependencies in a child interpreter and streams file hashes without constructing enhancers or loading neural weights.

| Capability | Actual cold probe | Meaning and restriction |
|---|---|---|
| Production | available / qualified / CPU | Wiener/DD spectral core, exact config/lock/calibration/runtime contract matches. |
| Studio | available / qualified / CPU | DFN3 core ready. Current frozen parameters disable WPE and tail suppression. |
| Studio Pro | available / qualified / CPU | MossFormer2 48 kHz route ready. Availability is not superiority over every route. |
| Dereverb | available / qualified / CPU | Discriminative GAP-URGENet/TFGridNet route ready; generative bandwidth extension disabled in its Natural contract. |
| Lowband | available / qualified / CPU | Existing restricted DFN3 low-band route ready. |
| Smart analysis | available / experimental | Bounded heuristic acoustic proxies; not a calibrated Sorani diagnostic classifier. |
| Smart Safe | available / experimental | Local NISQA v2 is available, but no signed Sorani listener-calibrated qualified ranker. |
| Source reconstruction | available / experimental / CPU | LavaSR v2 guarded bandwidth extension exists; requires explicit reconstruction consent. |
| Enrolled reconstruction | blocked | No qualified signed enrolled-speaker pack installed. |
| AudioGhost separation | blocked | Offline model files absent. |
| Cloud | blocked | No cloud execution enabled. |

These labels come from `server/app.py:924–1089`. “Qualified” for an individual Natural route is a **runnable integrity/provenance contract**, not a new blinded listening qualification for an automatic selector. Providers above describe this check process; they do not independently qualify GPU/MPS latency in the supervised website worker. Heavy candidates need a fresh worker-host resource measurement before admission.

## Reusable pieces, with source anchors

| Function | Evidence | What can actually be reused |
|---|---|---|
| Measurements | `server/analysis.py:1–17` | Streaming waveform, spectrum, BS.1770 loudness and oversampled true peak; memory independent of file duration. |
| Acoustic triage | `smart_safe/analyzer.py:1–13,99–133,153–188` | Noise/hum/reverb/clipping/rumble/bandwidth/music/crosstalk/coherence proxies with conservative bounds and explicit uncertainty. Invalid reports map to restrictive evidence. It explicitly declares `experimental_unqualified`. |
| Defect-conditioned finishing | `finishing/detect.py:18–38`; `finishing/safe_finish.py:44–175` | Measured hum/click/mud/sibilance corrections, bounded tonal adjustment, de-essing, level riding; not every stage must run. |
| Dialogue level riding | `finishing/dynamics.py:9–77`; `finishing/safe_finish.py:167–173` | A real 400 ms speech-relative RMS gain rider already exists, with silence gate, smooth interpolation, default -3/+2 dB bounds. It is **not** only static loudness. It is not diarized per-speaker balancing either. Minimal/bypass guard fallback omits riding. |
| Loudness finishing | `finishing/loudness.py:109–132`; `pipeline.py:1950–2035` | Static master gain backed off against limiter budget, optional delivery preset, true-peak limiting. Loudness measurement and speech riding are different stages. |
| Finishing safeguard | `finishing/safe_finish.py:178–284` | Gentle → minimal → bypass ladder guarded by Guard B. Reuse rather than invent an unconditional EQ/compressor chain. |
| Candidate comparison | `smart_safe/preview.py:149–225,492–528,684–744,882–987` | Up to three representative speech-active preview windows, render/score evidence, hard-guard evaluation and candidate hashes. Current preview budget defaults to ten seconds. |
| Abstention/least change | `smart_safe/decision.py:234–297,348–364,404–463` | Eligibility rules, mandatory consent for reconstruction, hard guards before score ranking; low confidence, ties and insufficient clean-input improvement choose least intervention. |
| Source reconstruction | `server/app.py:954–1001`; `restoration/neural_bwe.py:55–61,85–146` | Offline SHA-locked LavaSR v2 (Apache-2.0), source-conditioned 48 kHz bandwidth extension. Optional and experimental, not recovery of provably original missing speech. |
| Immutable output | `pipeline.py:2773–2784`; `website_worker.py` | Existing report/audio publication and owned hosted transport can remain. Automatic metadata must bind to the exact output generation. |

## High-value gotchas that change the plan

### 1. Smart Safe is deliberately experimental

`guard/perceptual_mos.py:116–159` always reports `qualified_ranker=False`, `maturity=experimental` until a signed Sorani listener-calibrated artifact exists. Local NISQA/DNSMOS availability does not change that. The acoustic fallback is explicitly uncalibrated (`perceptual_mos.py:10–15,141–157`).

`smart_safe/preview.py:958–965` constructs an unsigned/unqualified baseline ranker by default. The general decision function rejects unqualified rankers when `require_qualified_ranker=True` (`decision.py:348–364`), but current pipeline calls it with `ranker=None` and `require_qualified_ranker=False` (`pipeline.py:2443–2467`). This must not be silently relabelled qualified because it returns a result.

### 2. Existing Smart Safe “post-master” verification is not after the actual final master

`pipeline.py:2535–2553` verifies the first full render, then, on failure, re-renders a fallback without a second corresponding verification. Optional repair, tonal processing, de-essing, dialogue riding and delivery/limiter operations occur **after** this check (`2578–2659`). The report's `post_master_verified` field at `2681` therefore describes the earlier check, not necessarily the delivered samples.

The existing CLI verifier already independently checks final-file digest, media frame/rate/channel structure and measured true-peak ceiling (`cli.py:2100–2141`), and the website worker invokes it. The gap is the **additional perceptual/content/artifact guard ordering and fallback verification**, not absence of all final-file verification.

Required before a public Auto Clean path: verify the **actual final encoded/decoded output** after every chosen finishing stage, loudness, limiting and format conversion; reverify each fallback; bind the result and report hashes; never publish a passed flag inherited from another candidate. This audit documents the ordering issue but makes no fix.

### 3. Rate/timeline contract mismatch

Current Smart Safe keeps the source rate for preserve but renders other routes at 48 kHz (`pipeline.py:2516–2524`). Website worker currently verifies exact frames, sample rate and channels before upload. A 44.1 kHz or 8 kHz input routed through non-preserve Smart Safe will conflict with that hosted contract. Decide and test one explicit format contract. Recommendation: preserve source frame count/rate/channels at final delivery, with any internal resampling made explicit and verified after conversion.

### 4. “Studio includes WPE” is a stale description

The `enhancement/studio.py:1–7` header says WPE + DFN3, but actual locked `STUDIO_PARAMS` disable `wpe_dereverb` and `tail_suppress` (`46,59`). The dedicated dereverb route is now TFGridNet/GAP-URGENet with `enable_bwe=False` in the Natural contract (`resources/configs/dereverb.toml:1–6,42–46`; `enhancement/dereverb_neural.py:76–99`). Do not build a plan based on the old header, or chain WPE and MossFormer2 automatically merely because both are familiar audio terms.

### 5. Route-specific finishing differs

Production config enables the level rider (`resources/configs/production.toml:75–98`), while dereverb disables it (`dereverb.toml:73–92`). Therefore selecting “dereverb” does not imply complete leveling. Any new combination needs a pinned validated plan/contract and a final-output check, not an undeclared post-filter.

### 6. Stereo and uncertain content must not collapse to one mono diagnosis

The current Smart Safe path averages channels to `mono_raw` for preview/selection (`pipeline.py:2426`) and may render separate stereo modes later (`2471–2509`). Opposite-phase stereo and split-mic different speakers can cancel or mislead that average. The analysis report already has coherence evidence; automatic admission needs per-channel and mid/side checks, preserving stereo and backing/background when uncertain. No automatic dual-mono collapse.

### 7. Candidate compute is not free

`generate_all_previews` defaults to `only_eligible=False` (`preview.py:882–928`) and `decide()` does not turn that on (`966–976`). Including every registered model can render unnecessary or unsuitable candidates and retain cached enhancer instances. The current website's one-global-job and timeout limits do not alone bound a multi-candidate RSS/GPU footprint. Use an explicit runtime-ready shortlist, serial candidate workers and a hard whole-job resource/time budget. Do not send analysis to an LLM or start/download models on demand.

### 8. Guard names are not human word-preservation evidence

`restoration/linguistic_guard.py:34–110` uses filtered spectral divergence despite CTC/linguistic naming. `guard/phonetic_guard.py:1–12` uses local WavLM active-frame similarity, or a deterministic MFCC fallback when unavailable. These are valuable engineering checks, not proof that every Sorani word or identity survived. Backend/proxy/availability must appear in evidence, and difficult real recordings need human listening.

### 9. Natural purpose and unchanged-source verification need explicit policies

Passing `delivery_preset=None` to the current Natural pipeline does not mean match input loudness: it follows configured static targets, typically -19 LUFS mono/-16 stereo (`pipeline.py:1993–2012`). A Natural default needs an explicit bounded source-loudness/headroom target and genuine no-op bypass; Podcast must remain separate. Likewise `cli.py:2137` hardcodes the -1 dBTP ceiling. A clean unchanged source above -1 dBTP should not be secretly normalized just to pass a processed-delivery verifier. Verify untouched original identity separately from processed-delivery peak policy.

### 10. Preview/render parity and truthful route provenance

Commit the route, stage-once graph, order, parameters and whole-file-derived tonal/loudness settings before preview scoring, and reuse that exact plan for the full render. Ranking a preview without the final rider/delivery chain can select a different sounding final result. Existing Smart Safe report metadata uses the base config core identity and `phase_coherent=True` (`pipeline.py:2736–2744`) even though selected neural routes differ. New auto reports must record selected core/model/config/lock/provider identities separately from the decision hash; do not inherit the base Production core metadata as if that ran.

## Recommended minimal engine plan

1. **Dedicated automatic job strategy**, not a magic text command or a model that hears a recording. Version the request/analysis/plan/output evidence. Reconstruction permission defaults false on the server; text wording cannot turn it on.
2. **Inspect original once:** exact format/duration/channel/timeline, loudness/true peak/clipping and per-channel acoustic measurements. Include uncertainty and content risks. Invalid/silent/already-clean or uncertain music/backing takes the preserve/abstain branch rather than speech-only suppression.
3. **Conservative ready-route shortlist:** original baseline plus at most two justified Natural alternatives from production, Studio/Studio Pro or dedicated dereverb/lowband. Speech-first does not mean remove music. No automatic extraction, reconstruction, all-model ensemble or unconditional multi-core chain.
4. **Bounded representative preview comparison:** reuse the three-window approach, with windows covering speech, tails and distinct conditions where possible, and a total decode/candidate budget. Loudness-match evaluation copies so louder does not automatically win. Keep original as a candidate. Record proxy scorer and ranking limitations.
5. **Least intervention on uncertainty:** preserve original/background; explicitly say no safe automatic improvement was established. Do not treat a speculative MOS increase as enough to overrule artifacts, word risk or uncertain music detection. Candidate rules/thresholds are a proposed experimental policy until calibrated on the held-out corpus.
6. **Render the chosen real Natural route once**, then defect-conditioned finishing/level riding/delivery chosen through an explicit supported plan. Preserve channels/time and source-rate contract at delivery. Reconstruction, when separately enabled and runtime-ready, produces a clearly disclosed distinct candidate and retains non-reconstructed comparison.
7. **Verify actual final output and every fallback**, not a precursor: finite samples, actual decoded duration/frame/rate/channels, alignment, clipping/true peak, loudness and gain budgets, active-speech/phonetic/speaker/artifact checks with their actual backends; protected-band invariants on reconstruction; final report ↔ audio identity. Unverified final output does not publish.
8. **Public qualification gate:** real Sorani/Arabic/English speech, short/long within bounds, clean controls, noise/reverb/uneven levels/clipping, music/backing, crosstalk, split/anti-phase stereo. Native blind listening and transcripts assess word/identity fidelity. Compare against named current iZotope/Waves workflows under level-matched settings and record versions/presets. No superiority claim follows from this code audit or NISQA alone.

## Required implementation tests

- Mutation after the first render verification: aggressive EQ/leveling/limiting must trigger final recheck and cannot reuse an earlier passed flag.
- First candidate fails; fallback renderer also fails or alters length: refuse publication or verify a valid preserve baseline, never skip the fallback guard.
- Reconstruction false/default/absent/tampered consent: no generative model construction or output; unready optional reconstruction clearly reported.
- Non-48 kHz 8k/16k/44.1k inputs: source duration/frame/rate/channels preserved at delivery (or enforce a clearly versioned alternative contract).
- Both stereo channels, anti-phase, silence on one channel, distinct speakers per channel: no cancellation-induced wrong diagnosis or channel swap/collapse.
- Clean speech, clean speech+music, uncertain background/crosstalk: preserve baseline remains eligible; no implicit backing removal; low-confidence/tie abstention.
- Rider/finishing guard: gentle result, minimal fallback, bypass fallback and delivery limiter all reflected in final treatment summary and output evidence.
- Scorer missing/mismatched weights: honest proxy/blocked state; no download, cloud fallback or fabricated confidence.
- Candidate timeout/memory budget: child terminated/cleaned, original retained, same one-job authority; no duplicate execution after uncertain restart.
- Hosted boundaries: account ownership/cancellation/expiry, final plan/report and output generation match, browser retry/reconnect does not start multiple jobs.

## What was not done

No inference, render, model download, new service, provider enablement, threshold tuning, product code fix, listening test or iZotope/Waves benchmark was performed in this audit. The one model-cold readiness probe only establishes the currently runnable contract-level components. Root should incorporate these findings into the plan before implementation begins.
