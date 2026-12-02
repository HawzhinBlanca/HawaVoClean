# Offline automatic engine implementation and pilot evidence

Date: 24 November 2026. This records engineering verification, not listening qualification or a vendor-quality comparison.

## Pilot snapshot and DSP checks

- Engine: `src/hawavoclean/auto_clean.py`, SHA256 `31146ad72fec6e892fe8162f4485057b461fd8ba57a4b3b0282f5393f5422275`.
- Dedicated suite: **16 passed**, latest run 2.98 seconds. Includes native 8/44.1/48 kHz identity, anti-phase stereo, AAC full canonical decode, final timeline mutation, independently verified original fallback, reconstruction fail-closed, immutable preview/full gain-plan parity, actual isolated Production rendering, unsafe-transient repair preflight, exact known-gain analysis and an injected post-encoded transient that still fails the unchanged guard while staying below the physical peak ceiling.
- Scoped Ruff and strict mypy both pass.
- CLI: `python -m hawavoclean.auto_clean --source ... --output-directory NEW_EMPTY_PRIVATE_DIR --delivery natural|podcast [--allow-reconstruction] [--manual-instruction TEXT] [--timeout-seconds 300]`.
- A fresh private directory receives atomic phase updates, full canonical `reference.wav`, a selected PCM24 `result.wav` when processing succeeds, bounded summary and manifest. Preserved outcomes select `reference.wav`; the original encoded source remains untouched.

## Final-snapshot real-recording runs

The authorized May3 original was decoded at native 48 kHz mono. Its first 960,000 frames formed a private 20-second canonical evaluation crop. The original was not edited.

- Original SHA256: `214d1720ce81616b5a014a3e9652bdbdc3fb45145c67e48283d946d90f889ff0`.
- Crop SHA256: `84525d0d749dc045093e166118889dd034d995969eafa9b84f5a2c9f3b1ff953`.
- Crop metadata: `.local-ai/auto-evaluation/inputs/may3-first20s-canonical.json`.

Each run used cloud-disabled/offline environment flags, reconstruction disabled, serial short-lived children, a 300-second deadline, an 8 GiB process-tree RSS ceiling and a 512 MiB scratch ceiling. RSS was sampled every 200 ms; it is observed process RSS rather than a complete unified GPU-memory capacity guarantee.

| Final-snapshot case | Outcome | Elapsed | Sampled peak tree RSS | Sampled peak scratch | Encoded result |
| --- | --- | ---: | ---: | ---: | --- |
| `may3-first20s-manual-natural-v3` | Processed, Production/Wiener CPU | 4.38 s | 1,076.89 MiB | 15.84 MiB | -23.7189 LUFS, -1.0516 dBTP |
| `may3-first20s-manual-podcast-v4` | Processed, Production/Wiener CPU | 4.39 s | 1,070.83 MiB | 15.84 MiB | -21.9105 LUFS, -1.0516 dBTP |
| `may3-first20s-auto-v1` | Original preserved | 7.76 s | 951.78 MiB | 15.02 MiB | Unchanged -23.6979 LUFS, -0.5965 dBTP |

For the automatic case, actual TFGridNet dereverberation ran on MPS and was declined by the artifact guard; actual Production/Wiener and NISQA ran but did not establish a clear multi-axis improvement. Keeping the original is therefore the intended conservative result. Manual positives establish the complete real processing/export path; they do not establish an automatic quality improvement.

Podcast aims at -19 LUFS mono/-16 LUFS stereo within the fixed gain and limiter budgets. This recording could not reach -19 LUFS within those bounds. Its summary explicitly records this constraint rather than claiming the target was reached.

Private evidence for each case is under `.local-ai/auto-evaluation/<case>/`: `pilot-evidence.json`, exact manifest, summary, canonical reference and selected result. Selected results are re-read after PCM24 encoding, structurally/physically checked and digest-bound to actual model/config/provider provenance.

## Earlier whole-file development runs

The full 46.4-second Ashtray 12 and 48.064-second May3 originals were also run serially under the earlier `4cb249f204353d4b1dee8a19310b1252fefa465571e365a2fd187b9531a68339` snapshot. They completed in 7.50 and 7.02 seconds, with sampled peak process-tree RSS of 1,037.92 and 1,359.97 MiB. Both preserved the original after actual guarded previews. Evidence remains in `ashtray12-auto-v1` and `may3-auto-v1`; these should not be represented as final-snapshot render benchmarks. The separate root-owned Flute adapter test covers worker integration.

## Two finishing findings and their fixes

1. A steep source slope can be an ordinary speech transient. The existing single-sample interpolator's trial on May3 changed one such event and triggered the unchanged impulse guard, including when the trial was applied without a model. Automatic click repair now undergoes fixed-threshold artifact preflight around every affected source neighbourhood before its accepted positions are frozen. An unverified trial, boundary or excessive candidate count skips this optional stage with an explicit reason. Final guards were not loosened.
2. Intentional rider/static/limiter gain can otherwise appear as model-induced delta impulses. The guard now reads the **final encoded samples** and removes only the recorded, strictly positive, bounded source-rider/static/limiter gain envelope for content-risk analysis. The limiter envelope includes its final verified trim. Model output, filters, click repairs and encoder/injected transients remain in the comparison. Actual encoded audio still receives peak/loudness and limiting-budget checks, and quality scoring uses actual delivered audio at matched listening level. A separate read-only audit found no correctness defect and independently reconstructed 44.1 kHz stereo/distinct-channel gain cases within `5.96e-8`.

## Boundaries

- The selector and acoustic classifications remain experimental. No native-language listening, blind held-out qualification or iZotope/Waves benchmark was performed in these runs. No claim of listening-quality superiority is supported.
- At most two justified candidate routes are compared; the scored excerpt is at most ten seconds, with real half-second context around its boundaries. Changing conditions outside that excerpt can be missed.
- Automatic de-essing is explicitly skipped pending a qualified frozen preview/full-file envelope. Unsupported stages are not reported as applied.
- Optional source-only reconstruction remains experimental and opt-in, with meaningful-bandlimit/source-rate eligibility and protected-band checks. It was not enabled in these pilots. AudioGhost's absent assets remain unavailable.
- The observed timings do not qualify a full 120-second neural Studio Pro, dereverb or reconstruction render. One supervised global job and the fixed deadline remain necessary.

## Deployment dependency follow-up

A launchd service can have a smaller PATH than the interactive development shell. The first live Flute attempt exposed that FFmpeg/FFprobe could therefore be absent from the service resolver even though interactive adapter tests passed. Model availability alone was insufficient to advertise audio readiness.

`runtime_capabilities()` now checks both existing binary resolvers for installed executable files before model readiness probes. If either is missing or non-executable, automatic cleanup and optional reconstruction both return unavailable with a path-free decoding-tools reason. No downloads, cloud fallback or executable launch is added by this cold check. Deployment configuration must explicitly pin the installed binary paths or supply an appropriate service PATH.

This capability-only follow-up changes the module SHA256 to `532f37af6ec6a864e4cf02fc4998980a94aa6235e9a77da14f243c5892cd77c3`; the DSP/render path and all pilot audio above are unchanged. The dedicated suite now has **21 passing tests** (3.57 seconds), including either/both resolver missing, non-executable resolution and valid cold readiness. Scoped Ruff and strict mypy pass.
