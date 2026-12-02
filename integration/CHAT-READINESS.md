# Audio analysis and chat — 25 November 2026

The audio engine measures the recording and selects checked treatments. The local
chat model interprets text and dispatches one supported whole-recording action.
Those are separate stages. Chat currently does not receive the audio findings,
hear the recording, or maintain a sequence of completed edits.

| Request | Current behavior |
|---|---|
| Analyze this recording and clean only what needs fixing | Automatic measured cleanup |
| Reduce background hiss and keep the voice natural | Automatic measured cleanup |
| Make it cleaner but do not change my voice | Automatic measured cleanup |
| Keep only the flute | Local target-sound extraction |
| Remove the voices | Local removal with remaining audio |
| Make the last sentence louder | Clarification; regional editing unsupported |
| Remove echo, reduce noise, and level the voice | Clarification; explicit combined edits unsupported |
| Do not remove the flute | Clarification; no positive edit intent |
| Make it less processed than that | Clarification; conversational strength revision unsupported |

These nine actual instruction cases were checked against the installed local
model. They are a small development check, not perfect language understanding.
The natural analyze-then-clean wording initially hit an overly broad compound
edit guard. The narrow correction admits that one automatic operation while
still refusing appended extraction/removal or fixed-strength changes. Offline
fallback now offers only website-supported actions rather than desktop tools.

157 related regression checks passed, including real automatic-engine dispatch,
unsupported-operation refusals and source-bound receipt checks. The corrected
phrase was also run through the real local engine on the approved 20-second
Lamo excerpt: it selected automatic cleanup and produced native 48 kHz mono
processed audio. Cloud AI and reconstruction stayed off.

The next capability gap is connecting measured findings and completed-edit state
to chat so it can explain the diagnosis and honor follow-up revisions. That
capability is not claimed by this correction. Each request starts from the
original. Echo estimates, sound separation and perceptual choice remain
experimental; word fidelity and general naturalness are not independently
qualified.

Release and real separation-functional-check status are recorded in
`audio-chat-readiness-20261125.json`. Existing permissions, frontend, database,
model parameters and audio-processing policies are unchanged.
