# HawaVoClean web frontend directions

Date: 24 November 2026. Status: three visual concepts presented; owner selection pending. No website implementation or provider setting changed.

The owner requested three professional, minimal, lean, powerful web designs, researched beyond generic AI styling. The current signed-in page at https://hawzhin.app/audio-cleaner was visually inspected before ideation. These are interface proposals, not screenshots of deployed new features.

## Primary references

- [FabFilter Pro-Q 4 overview](https://www.fabfilter.com/help/pro-q/using/overview): prioritize the audio display and reveal controls where relevant.
- [Auphonic Editor](https://auphonic.com/help/web/auphoniceditor.html): make listening and waveform controls readily accessible.
- [Auphonic productions](https://auphonic.com/help/web/production.html): keep the recording as the central unit of work.
- [Hindenburg Pro](https://hindenburg.com/support/licensing-faq-s/pro-subscription-options/): restrained professional workspace and functional simplicity.
- [Current RX product](https://izotope.com/products/rx-standard): current product is RX 12; avoid treating older RX 11 materials as the latest interface.

These informed our project-specific interpretation; this is not a benchmark or an objective ranking of design systems.

## Three concepts, in presentation order

1. **Quiet Workspace** — white and deep teal, labeled tool sidebar, recording and broad waveform above the instruction field. Recommended starting direction because it fits the existing workspace while improving hierarchy and discoverability.
2. **Studio Console** — graphite and amber, horizontal tool access, dominant listening stage and a narrow instruction rail. Suits focused audio work, with stronger separation between listening and requesting changes.
3. **Editorial Desk** — ivory and terracotta, compact icon rail, instruction first and a smaller inline recording/player below. A document-like alternative that emphasizes the user's intent.

Each uses the same example ready-to-clean state: Interview.wav, instruction, listening controls and one Clean recording action. Waveforms are proposed UI additions. Neither the visual examples nor ordinary-language example text establish new backend parsing or separation capability. Cloud AI remains disabled. Retain current WAV/20 MiB/two-minute limits until backend capability changes.

Generated previews:

- 1: `/Users/hawzhin/.codex/generated_images/01a1f029-efeb-7001-aa05-d738afd5a597/exec-a187a414-0a02-44ee-8939-369fb96dc19e.png`
- 2: `/Users/hawzhin/.codex/generated_images/01a1f029-efeb-7001-aa05-d738afd5a597/exec-1146903a-3b32-4d5e-a038-b507306d74e5.png`
- 3: `/Users/hawzhin/.codex/generated_images/01a1f029-efeb-7001-aa05-d738afd5a597/exec-d6fee063-8007-4bfc-82d7-aa24173712c4.png`

No direction is approved yet. After selection, implement a responsive version with labeled accessible controls, honest loading/failure/completed states, real decoded waveform data, and authenticated playback/download. The conceptual icon rail in option 3 would need accessible names and tooltips. A visit to the already-open live page showed an old completed result alongside a refresh-status warning; do not infer a new processing failure or general service health from that stale page. Recheck status behavior during implementation.
