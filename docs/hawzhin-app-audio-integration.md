# HawaVoClean inside hawzhin.app

**Live prototype update, 24 November 2026:** the approved one-job prototype is now
published at https://hawzhin.app/audio-cleaner. Actual backend limits were checked
through Lovable Cloud, a scoped private worker is supervised locally, and a signed-in
synthetic upload/cleanup/download passed. See [deployment evidence](../integration/DEPLOYMENT.md)
and [prototype scope](../integration/README.md). The earlier proposal below remains
historical context. Cloud AI stays disabled.

Reviewed 24 November 2026 against HawaVoClean commit `4932d7a`.
Status: initial proposal retained for reference; no website, DNS, hosting or product code changed.

**Current recommendation, 24 November 2026:** read the
[verified deployment and selected plan](research/2026-11-24/deployment-check/confirmed-plan.md).
Actual deployment and host checks now select hosted Supabase audio admission/storage
plus a private Mac worker for the public feature. The current Core backend shares a
battery-powered workstation; its light CPU load does not establish public availability
or spare model memory. This supersedes the conditional Core-first preference in the
[integration research](research/2026-11-24/integration-focused/blueprint.md). Earlier
audio-model research remains supplementary; new models are not prerequisites for
integrating the supported existing engine. Cloud AI remains disabled.

## Recommended experience

Add a native **Clean Audio** page at the proposed route `hawzhin.app/audio-cleaner`,
using the site's existing design and sign-in. Keep the first screen simple:

1. Upload audio or video.
2. Type an instruction, such as “Remove the background noise and keep my voice natural.”
3. Hear a short before/after preview, then process the full recording.
4. Download the result or refine it: “Less aggressive” or “Reduce the echo too.”

Show queue/progress, cancel, recoverable errors and the user's own recent results.
Expose advanced Studio controls only when requested. Preserve the source file.
Explain unsupported or ambiguous requests instead of promising perfect recovery.

## Smallest suitable architecture

```mermaid
flowchart LR
    A[hawzhin.app: upload and chat] --> B[Existing login and private audio API]
    B --> C[User-owned files and jobs]
    C --> D[Private HawaVoClean worker]
    D --> E[Preview and final result]
    E --> B
    B --> A
```

- Reuse the existing React website and its authentication rather than creating a second account system.
- Add a narrow audio API that verifies identity and checks ownership on every upload,
  plan, job, progress, cancellation, retry, preview and download request.
- Give each website job an external ID bound to its authenticated user. Keep internal
  HawaVoClean IDs, paths, credentials and administrative routes inaccessible to browsers.
- Reuse HawaVoClean's durable queue and processing implementation. Add durable user/job
  mappings and idempotency so reconnects and repeated clicks do not duplicate work.
- Start with one processing worker and a bounded queue. Enforce per-user duration,
  storage and processing quotas, plus server-wide limits. Measure real runtime and
  cost per audio minute before choosing a larger machine or setting paid allowances.
- Reuse the website's private storage and authenticated resumable uploads; validate
  actual uploaded size and decoded duration before admitting a job. Account-scoped
  access must also cover previews, reports and certificates. Follow the site's
  authenticated-byte playback/download pattern and release local object URLs when
  leaving. Do not introduce new browser bearer playback links. R2 would need an
  equivalent authenticated access layer and is not a required second storage service.
- Define retention explicitly (a suggested beta default is 24 hours), including
  worker scratch files, outputs, previews and originals. Enforce download expiry in
  the API; object lifecycle cleanup alone is not an exact deletion deadline.

## Hosting and the local-first preference

Keep the website on its current host. Run Python, FFmpeg, the audio models and local
Ollama on a separate always-on machine you control. OpenAI/cloud chat stays disabled.
For visitors, this means upload-and-process on your infrastructure, **not** audio
that stays on their device.

An existing Apple Silicon machine is a reasonable limited pilot if availability and
spare capacity are verified. Current RoFormer integration uses Apple Silicon MLX;
a generic Linux/NVIDIA container is not automatically equivalent. A dedicated public
worker needs its exact models, dependencies, acceleration and quality validated.
The current Docker image installs the base application, not all model runtimes and weights.

Standard Cloudflare Workers have a 128 MB memory limit and bounded CPU time; use the
website layer for authentication and coordination, with heavy inference in the worker.
Large uploads should go directly to private storage where needed, rather than assuming
the app's 512 MiB upload setting overrides Cloudflare's request limits.

## Confirmed public-service gap

The existing `--web-public` option limits filesystem access and disables native source
registration/model installation. It does not implement per-customer isolation.

At the reviewed commit:

- Session validation grants shared server access, without a customer identity.
- `GET /` and `/index.html` automatically mint sessions. Protecting only `/api/session`
  as currently suggested in `docs/web-deployment.md` does not protect this path.
- `/api/v1/jobs` lists the shared manager's jobs, and job/audio access is not owner-scoped.
- The authenticated shutdown route remains available.

An isolated in-process check with synthetic files, two browser sessions and a harmless
shutdown stub reproduced cross-session job/audio access and shutdown admission. No live
site or running service was probed by that test. Therefore expose only the narrow
website API and keep the entire engine private, or implement complete ownership
enforcement throughout the engine before exposing the shared Studio. A login screen
or iframe alone does not solve this.

Source locations: `src/hawavoclean/server/app.py` session handling, `list_v1_jobs`,
audio/artifact routes, `shutdown`, and `_serve_web_public_index`;
`src/hawavoclean/separation/roformer.py`; `deploy/Dockerfile`.

## Release order and evidence needed

1. Validate cleanup in staging, then use bounded capacity with the website's existing
   signed-in access policy. Do not add a new invitation-approval gate.
2. Verify two real accounts cannot read, enumerate, cancel or download each other's
   data; verify anonymous and legacy/direct-engine routes are closed.
3. Test a real uploaded recording through chat, preview, full processing, reconnect,
   cancellation, download and deletion on desktop and mobile.
4. Measure quality with representative speech/music recordings and human listening.
   Verify workload limits and recovery when the worker restarts or is unavailable.
5. Enable vocal/music separation after validating the target host. Enable arbitrary
   sound extraction/removal only after SAM-Audio access, weights and real quality
   checks are complete. Do not promise separation of any individual speaker or sound.

## References

- [Cloudflare Workers resource and upload limits](https://developers.cloudflare.com/workers/platform/limits/), checked 24 November 2026.
- [Supabase private storage access policies](https://supabase.com/docs/guides/storage/security/access-control), checked 24 November 2026.
- [R2 temporary upload/download links](https://developers.cloudflare.com/r2/api/s3/presigned-urls/), checked 24 November 2026.
- [R2 lifecycle deletion timing](https://developers.cloudflare.com/r2/buckets/object-lifecycles/), checked 24 November 2026.
