# Speech evidence and measured finishing — 25 November 2026

Follow-up to the published `speech-multiwindow-2026-11-25` upgrade. This work
keeps owner-preferred natural B as the listening reference, cloud AI off and
reconstruction off. It adds evidence for demonstrated failures; it does not
claim professional superiority or a perceptually perfect automatic diagnosis.

## What the controlled tests established

Copies derived from the approved processed B recording received known added
hiss, mains hum, echo, a quiet middle region, synthetic music and opposite-phase
stereo. Processed B is a surrogate reference, not a clean studio master. These
controls help isolate decisions; they do not qualify all languages, listeners,
natural music or recording conditions.

The old speech proxy rejected the hiss case before any denoiser ran. Verified
local Silero activity found substantial speech in that same case. The first
finishing experiment also demonstrated why noise-floor movement cannot count
as uneven voice: hum in pauses falsely triggered the old energy-based rider.
That intermediate strategy was rejected. Diagnostic matrices in private scratch
are superseded by the final immutable-source matrix.

## Decisions and their reasons

- Vendored, hash-verified MIT Silero VAD supplies independent local speech
  activity. It runs on CPU without network access. Positive speech evidence can
  support a noisy-speech admission; music, overlap, uncertainty, silence and
  stereo eligibility checks remain unchanged. Voice activity does not prove
  absence of music, foreground identity, transcription accuracy or Sorani
  qualification.
- Level analysis uses measured speech windows, with robust active-speech spread
  over 10 dB before slow riding is considered. Missing model evidence means no
  automatic riding. Gain remains bounded at -3/+2 dB and is frozen from the full
  original. Stereo shares one curve, preserving channel balance. Noise and
  silence cannot create a level correction merely through their own energy.
- A separate inexpensive finishing alternative can compete when a measured
  repair or level correction has a purpose even though neither denoiser wins.
  At most two neural treatment alternatives are constructed. Finishing still
  needs per-passage quality non-regression, unchanged technical guards, a real
  measured sample change and full final encoded-file verification. It cannot
  turn a no-op into a processed-success claim.
- Mains treatment qualifies exact persistent 50 or 60 Hz lines from separated
  real source windows: phase coherence at least .95, prominence at least 8,
  stable coefficient in at least 75% of sampled windows, and a minimum material
  amplitude. Competing mains tones are ambiguous and preserved. Only measured
  lines are subtracted using a fixed native-phase source estimate. Unmeasured
  harmonics are not notched. Drifting/intermittent hum remains a known limit.
- Comparison windows retain native source-unit context. Rendering, finishing
  and measurements use the same frozen plan. The full chronological checks,
  gain/headroom ceilings, original-byte preservation, job quota and isolation
  limits remain in place. Runtime evidence publishes activity counts rather
  than truncating a long internal activity timeline into a misleading report.

The weak room-decay proxy remains a hypothesis. It does not force dereverb or
exclude B. A generic one-click request still does not perform source separation;
explicit extract/remove requests continue through the local AudioGhost model.

## Model identity and sources

Silero JIT: official commit `bfa5f8cef40abb5de2bd4a2f4c3f22778172dfec`,
2,241,404 bytes, SHA256
`07b3e9d41c520f59db3ca3f38fb944eb87e641bc3108ba14254f062b3fd9b24a`.
The verified bytes themselves are loaded, avoiding a verification/load pathname
race. The optional model, license and provenance are packaged under resources.
Unavailable, corrupt or unusable weights return conservative local fallback.

Primary references: [official repository](https://github.com/snakers4/silero-vad),
[upstream model loader](https://raw.githubusercontent.com/snakers4/silero-vad/master/src/silero_vad/model.py),
[voice-like music caveats](https://github.com/snakers4/silero-vad/discussions/678).
Research and verification date: 2026-11-25.

## Verification

Final frozen-source matrix: 13 pilots,all within the existing 300-second/8 GiB
bounds;observed max 36.595 s and 3324.1 MiB process-tree RSS. 233 related checks passed;
66 focused checks re-passed after the source/model receipt registration fix,
including a regression with real packaged source files. Strict typing/style pass.

| Control | Final decision | Surrogate result |
|---|---|---|
| Known added hiss | Contextual DFN3 | SI-SDR 22.33 → 29.39 dB |
| Known stationary mains | Measured finishing only | SI-SDR 15.10 → 23.40 dB |
| Known echo | Contextual DFN3 | SI-SDR 7.96 → 8.58 dB; no echo-removal superiority claim |
| Known quiet middle | Speech-only level riding | Bounded correction,not full normalization |
| Speech with synthetic music | Original preserved | No selective removal |
| Pure synthetic music | Original preserved | No speech cleanup |
| Opposite-phase stereo | Original preserved | No collapsing channels |

Five approved originals plus processed B control:Flute/Ashtray receive Studio;
25/April1/Content01 and B control are preserved without an established checked
benefit. Full Flute is identical to the previous natural live render.

The source-only receipt deliberately caps files at 1 MiB. The 2.24 MiB JIT initially
failed that registration bound despite actual extraction succeeding. The fix
keeps large weights out of the source list,binds their pinned loader code,and
retains exact runtime model-byte verification. Audio-processing source stayed
identical to the frozen pilots. A fresh real two-stem MPS extraction was repeated
against final source b400922 and passed in 35.146 s before restoring the worker.

Three actual website jobs were completed:automatic hiss cleanup,local-language
cleanup selecting measured level finishing,and full original Flute Auto. Each
result download is byte-identical to its local pilot. Original downloads checked
on hiss/Flute match uploaded encoded bytes. No frontend,database,access or launch
configuration changes were required. The existing worker is running;cloud AI
and reconstruction are off.

See integration/audio-auto-followup-20261125.json and the three dated live
follow-up proof files for source bindings and identities. Private audio/full
diagnostics remain ignored under .local-ai/auto-quality-v2/qualified-followup/;
the signed-in screenshot remains private and is not committed.

This remains experimental selection. No independent listener panel, clean
reference corpus, word-fidelity check, held-out benchmark or iZotope/Waves
comparison was performed. Preserving an original means a safe useful change
was not established, not that the recording is perfect or cannot be improved.
