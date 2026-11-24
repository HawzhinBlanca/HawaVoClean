# Speech evidence and finishing follow-up — 25 November 2026

Local validation complete:233 related checks,strict typing/style and13 frozen
source-bound pilots passed. Hiss false rejection is fixed with verified local
speech evidence. Speech-only,stereo-linked level planning avoids noise-floor
false positives. A separate guarded finishing alternative reduces measured
stationary mains lines without notching unmeasured harmonics. Natural B control
is preserved;full Flute output matches the first live upgrade exactly. Music,
overlap,uncertainty and stereo admission thresholds remain unchanged.

Worker release and fresh real two-stem self-test are pending at this checkpoint.
No frontend/database/access changes are needed. Cloud AI/reconstruction stay off.
See audio-auto-followup-20261125.json and the dated speech-evidence-finishing report.
The previous completed release below remains the verified live baseline.

---

# Automatic quality upgrade — 25 November 2026

Implemented, published and verified live: https://hawzhin.app/audio-cleaner

Auto and “Reduce the background hiss and keep the voice natural” both deliver
the tested contextual DFN3 file byte for byte on full Flute09. Original download
is exactly the approved encoded source. Native result: PCM24,48kmono,4,541,440
frames/94.613333s. Matched A/B retained a paused0.5s playhead. Website6e5816c7 is
published; observed main module /assets/index-CSoMbvqO.js.

256 related backend checks passed;113 focused checks re-passed after final
nonfunctional style normalization. Strict typing/style pass.46 audio UI/player
checks,strict TypeScript and an isolated locked-dependency production build
pass. Final real two-stem separation functional check passed in33.639s.
The existing audio-worker LaunchAgent is restored and running with its final
source-bound receipt. Its permissions/plist are unchanged. Local chat stays on.

The selector compares early/middle/later passages with frozen real source-unit
context,then checks the complete encoded final recording section by section.
Source noise predictions allocate the two-model budget; a weak echo proxy no
longer excludes B. No model parameter lock or guard threshold was changed.
Explicit gentle cleanup and sound extraction/removal remain separate; mismatched
chat intents clarify instead of silently changing the requested operation.

Five approved originals plus the clean B control were tested. Two originals
were processed;three and the clean control were preserved when a safe useful
benefit was not established. These are development pilots,not independent word
or listening qualification. The verified official MIT-licensed Silero VAD
experiment did not establish missed quiet speech as the main problem;it is not
added as a production dependency. No audio was sent to cloud AI. Reconstruction
remains explicit/optional and was off in every pilot and live request.

The published UI names treatments clearly,removes repeated guidance and labels
chat cleanup as cleanup. Existing access,resource and global one-job limits
remain unchanged. See the dated quality-strategy report and bounded receipts:
audio-auto-quality-20261125.json,auto-quality-live-flute-proof-20261125.json,
auto-quality-live-chat-proof-20261125.json,auto-quality-public-release-20261125.json.
Private audio,the signed-in screenshot and full reports remain ignored under
.local-ai/auto-quality-v2/.

Operational gotcha: this local website clone's origin points to another local
checkout. Actual hosting repository:https://github.com/HawzhinBlanca/hawzhinstt.git.
Verify that upstream before calling a push published. Lovable's management
connector was unavailable;a fresh authenticated in-app publishing tab succeeded.
A push alone is not proof of publication.
