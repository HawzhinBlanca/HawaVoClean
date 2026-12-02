# Quiet Workspace frontend rollout — 24 November 2026

The owner chose design 1 and requested a professional, fully wired frontend for HawaVoClean in hawzhin.app. The implementation is committed in the website checkout at c9246187 and fast-forwarded to the connected GitHub main branch.

## Implemented

- Flat light/teal listening workspace, using the existing website shell, identity and tokens.
- File chooser and drop target, real WAV header/size/duration checks before upload, decoded waveform and keyboard seek/play/volume controls.
- Existing private job reservation/upload/submit/cancel flow, clear busy/offline/error/completed states, reconnect recovery and automatic preview loading for newly completed jobs.
- Authenticated original/output reads, position-preserving A/B listening, local Blob downloads and object URL cleanup. Old-account UI remounts immediately on account-lifetime changes. No additional SDK auth clients are initialized.
- Responsive 390px/320px layouts, 44px player controls and reduced-motion handling. Existing workspace navigation and other tools are preserved.

## Validation

13 focused frontend tests pass, including upload/cancellation/reconnect/account isolation, automatic result loading and player behavior. Scoped lint, TypeScript and production build pass. `design-qa.md` in the website checkout records two comparison passes against the chosen visual, focused type/control inspection and phone overflow/navigation checks; final visual result passed. Browser captures use synthetic recordings and simulated transport in an uncommitted QA-only harness; that harness is not shipped. A browser download-event helper stalled and is not counted as completed download proof.

The selected visual's natural-language example exposed a real local-rules ambiguity: 'keep the voice natural' was parsed as extraction, and 'reduce ... hiss' was not a recognized cleanup verb. The private website worker now recognizes a narrow whole-request cleanup grammar for these combinations and maps natural-voice requests to existing gentle cleanup. Additional operations/regions/targets do not match the normalization and keep their normal refusal checks. Nine worker tests pass, including real CPU rendering/report validation using the selected example, plus negative separation and region cases. Cloud text/audio inference remains disabled. Worker restart followed an idle scratch/child-process check and launchd subsequently reported running.

## Publication boundary — still pending

The Lovable connector returns internal errors. The existing Chrome publisher reported a successful update, but a fresh public bundle check still found c14115d85ccf / index-CWsvbhiQ.js, not c9246187. The new GitHub commit is visible in Lovable history and the Publish control still reports unpublished changes. A second native click attempt reported elementHasNoFrame; native screenshots were blank while accessibility text was available. This is a publisher/browser-control limitation, not evidence that the new UI is live.

Asked the owner to click **Publish changes** in the open Lovable project and reply 'published'. That manual action is pending. After it, verify the public release and perform a fresh signed-in synthetic upload → private cleanup → A/B → completed WAV download on the real frontend. Until then do not claim the frontend rollout is complete. The earlier one-job live proof in live-proof.json remains historical evidence for the existing prototype only.

Current limits remain one global job, 20 MiB, two-minute mono/stereo WAV at 8–48 kHz. Physical retention cleanup, unattended recovery, real speech-quality qualification and arbitrary sound separation remain outside this frontend change.


## Resolved by the automatic release — 24 November 2026

The earlier publication mismatch is resolved. Current b456408e is verified in the
fresh public main bundle and Automatic UI chunk; the real signed-in page restores
canonical comparison/downloads. Automatic Flute preservation and Manual Natural
May3 processed-WAV journeys completed. See `AUTO-CLEAN-STATUS.md` and the four
`auto-clean-*proof/release/boundaries` evidence files. Prior publisher notices alone
were not used as proof. Cloud AI remains off; reconstruction remains optional/off.
