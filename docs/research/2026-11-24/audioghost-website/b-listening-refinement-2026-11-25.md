# Lamo B listening investigation — 25 November 2026

## Owner decision and cause

The owner listened to the same original 20-second, loudness-matched comparison
and preferred **B: Studio / DeepFilterNet3** over **A: Studio Pro /
MossFormer2_SE_48K**. This resolves the earlier pending A/B preference for that
excerpt; it is not full-recording or general quality approval.

After the refinement trials, the owner also explicitly answered **“B already
sounds natural.”** Preserve that character; there is no owner-reported voice
naturalness defect to fix with a weaker blend or extra processing. The new
full recording remains a separate listening check.

The measured difference supports the preference: B suppresses more background
in the same source pauses. At 11.3–12.7 seconds, attenuation relative to the
source is 37.72 dB for B versus 21.38 dB for A. These are fixed-window energy
changes, not measured SNR, proven word preservation, or evidence of echo removal.
The previews were matched to approximately -25.66 LUFS, so the preference is
not explained by a louder delivery. Model names and the label “Pro” do not
predict which cleaner wins on a particular recording.

The existing strictly offline NISQA v2 model predicts 4.646/5 for B and 4.098/5
for A (original 3.170/5) on the same 20 seconds. B also scores better on the
model's noise and coloration dimensions. This is supporting evidence only:
the ranker is not qualified against this owner's Sorani listening judgments,
and its `calibrated` flag is not language/content qualification.

## Controlled refinements

Both trials retain B and the untouched source. Natural mode, one speech-cleaning
pass, 48 kHz, no reconstruction, cloud disabled:

| Same original 20 seconds | Local NISQA prediction | Fixed-pause change from original |
|---|---:|---:|
| B baseline | 4.646 | -37.72 dB |
| B with existing aligned 95% wet / 5% original edit | 4.578 | -25.05 dB |
| B followed by existing dedicated discriminative dereverb | 4.614 | -37.14 dB |

The gentler blend restores some original background; a small coloration-score
increase (4.278 versus 4.274) does not establish better voice detail. The
dedicated dereverb changes little and has no demonstrated audible benefit on
this excerpt. Score differences are predictions, not statistical significance
tests. Neither is established as an improvement over B. Do not add processing
merely to call a result refined. No model lock or production routing changed.

The 95% control is a post-cleanup, delay-aligned waveform edit; the original
pipeline guard report does not independently qualify the final blend. Delay
alignment does not make all neural spectral phase changes disappear.

## Full recording check

The actual preferred Studio route processed all **94.613333 seconds /
4,541,440 native samples**. All five units were enhanced, with no error
passthrough, guard/continuity reversion, or clipped samples. Source pauses at
11.3–12.7, 45.6–47.2 and 56.1–58.7 seconds fall approximately 37.61, 31.42 and
39.59 dB respectively. Timing/finite-sample checks pass; they do not verify words.

Eight fixed, contiguous windows across the full recording were scored for the
original, full B and full 95% alternative. B's prediction exceeds the original
and gentler alternative in all eight windows. The 60–72-second window is B's
lowest predicted result (3.855 versus original 2.551 and gentler 3.749); it is a
useful listening review point, not a diagnosed defect. The 40–60-second unit
also shows a lower high-frequency retention proxy than other units, which
requires listening rather than an automatic claim of missing consonants.

Full PCM24 listening copies and later-passage comparisons retain exact native
timelines, are finite/unclipped, and use attenuation only for common loudness.
Full-file processing has different boundary context from a standalone 20-second
crop; compare the full-derived candidates against each other.

The full B→dereverb trial also completed with actual neural processing and no
error/reversion. Across the same eight windows, its prediction is lower than B
in seven and effectively identical in the weakest 60–72-second window (3.856
versus 3.855). This supplies no convincing reason to add it to the default chain.
It does not prove that all room reverberation has been removed by B.

## Evidence and next quality gate

Private evidence and reproducible evaluation helpers are retained beneath
`.local-ai/quality-investigation/`, including `b-refinement-evidence.json`,
`b-full-window-review.json`, actual pipeline reports, and `listen-refined/`.
The bounded non-audio receipt is `integration/audio-b-refinement-20261125.json`.
No private audio is committed or uploaded.

Keep B as the owner-preferred baseline for this recording. Full-result listening
and a specific remaining defect should guide the next adjustment. This does
not make Studio the automatic choice for music or uncertain mixed material.
The website's current automatic eligibility gate can still preserve uncertain
audio; choosing a local B sample does not establish that the live website
automatically routes this recording through B. Production integration and any
combined separation/cleanup chain need their own tested change. Cloud AI and
reconstruction remain disabled.
