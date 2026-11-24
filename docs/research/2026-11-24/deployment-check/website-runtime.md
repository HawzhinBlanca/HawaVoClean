# Actual hawzhin.app deployment and hosted-service check

Observed **24 November 2026, 11:26–11:29 UTC** (14:26–14:29 Asia/Baghdad).
Read-only inspection. No sign-in changes, deployments, uploads, processing requests,
database writes, AI calls or configuration changes occurred.

This report establishes the website side. The cross-report
[selected integration plan](confirmed-plan.md) uses hosted Supabase audio admission
and storage with a private worker after considering the actual Core host's power,
memory and availability. The gateway reuse described below is an available option,
not the selected public-audio dependency.

## What is confirmed live

| Check | Observed result | What it establishes |
|---|---|---|
| `GET https://hawzhin.app/` | HTTP 200, 6,803-byte HTML, Cloudflare server header, `no-cache, must-revalidate, max-age=0` | The public website was reachable from this computer at the sample time |
| DNS resolution | IPv4 `185.158.133.1` | Current resolved public entry point; not a capacity or origin-host proof |
| Main module | `/assets/index-B4UYmOhQ.js`, HTTP 200, 678,295 bytes, immutable cache headers | Exact served asset identified |
| Release marker in main module | Sentry configuration embeds `release:"6688ca4a28f2"` | Matches local website main commit prefix; this is deployed build metadata, not a fresh reproducible build attestation |
| Local matching commit | `6688ca4a28f255250348250f4d52874a077f949e`, 22 November 2026, merge of PR70 | The website release marker matches a known local commit rather than the inspected R16 worktree HEAD |
| Designer module | `/assets/Designer-DOQyk0ZE.js`, HTTP 200, 251,459 bytes | The live website contains the customer integration code |
| API origin compiled into Designer | `https://design-api.hawzhin.app`; request prefix `/v1/customer` | Actual deployed client points to the expected customer Core gateway |
| Deployed client request behavior | `redirect:"error"`, `cache:"no-store"`, `credentials:"omit"`, bearer authorization | Customer transport remains bearer-based; a media cookie bridge cannot be assumed |
| Anonymous `GET https://design-api.hawzhin.app/v1/customer/capabilities` | HTTP 401 with `WORKSPACE_SIGN_IN_REQUIRED` | Public gateway and customer auth route responded; this is expected anonymous refusal, not a failed service. It does not prove a valid customer's complete workflow |
| Supabase `GET /auth/v1/health` at the frontend's configured project | HTTP 200, GoTrue `v2.198.0` | The configured hosted authentication service was reachable; no session was created |
| `/sw.js` and `/registerSW.js` | Both HTTP 200 | Current public service-worker resources are available; installed browser cache recovery was not tested |

The deployed bundle references the existing Supabase project used by the inspected
website source. The health request used its already-public publishable key from the
project's local configuration; no key value was printed or saved in this report.

Public bundle SHA-256 evidence:

- Main module: `465f8332cce5758bdfcecf060cf39bc20c5415181d1b6a506b79d7b2dda98db7`
- Designer module: `c814fb5bb653f285c6e5f544bc72379f2ff7fd24f1ec8ced61a32406aa2932da`

No matching asset file existed in the inspected worktree's existing `dist/`, so
byte-for-byte equality against an ordinary local build was not asserted. No build
was run for this inspection. The release marker plus actual compiled API configuration
is stronger evidence than repository configuration alone, with that stated limit.

## Hosting conclusion

The live site has **Cloudflare at its edge**, but that does not establish that it
uses Cloudflare Pages. Its public HTML includes the Lovable `/__l5e/events.js` script;
served asset responses include Lovable-style deployment headers. Repository README
and recorded prior releases identify the existing Lovable project and publishing
workflow. The evidence supports **Lovable-served frontend behind Cloudflare**, not a
confirmed migration to Pages.

This matters because adding Cloudflare Workflows/Queues is not automatically a
reuse of the website's current application runtime. Existing static hosting can
remain unchanged while a normal React feature uses the customer Core API and
private Supabase storage. No hosting migration is required just to add the tool.

The page contains a preconnection hint to `ai.gateway.lovable.dev`. A preconnection
is not proof of an AI request, nor evidence that HawaVoClean cloud AI is enabled.
No AI endpoint was invoked. Other existing website features were not modified or
disabled by this inspection; the requested HawaVoClean integration keeps cloud AI off.

## Hosted capacity evidence and limits

Current management metadata was sought through available read-only paths:

- Supabase CLI `2.62.10` is installed. `supabase projects list --output json` returned
  a not-authenticated error. No login, token creation or project change followed.
- Lovable's `get_project` connector was tried for the existing project using both
  available account connections. Both returned internal tool errors. Therefore its
  current plan, project analytics and database metadata were not retrieved.
- Independent `get_database_status` and seven-day aggregate `get_project_analytics`
  reads also returned internal tool errors; the metadata limitation was not inferred
  solely from the project-details endpoint. No database query was attempted.
- No Cloudflare management session or account capacity was inferred from the public
  HTTP headers. Public reachability is not proof of plan entitlement, traffic,
  storage headroom or an uptime guarantee.

The inspected source has a historical `storage.buckets` migration configuring a
500 MiB file-size limit for its existing media bucket. **That is source configuration,
not verification of the live bucket limit**, and it is not a total storage or
egress allowance. No existing bucket was enumerated and no customer object or row
was read. Live upload size, retention, RLS policy state, stored bytes, monthly egress,
database compute plan, connections and edge-function headroom remain unverified
through the accessible hosted management paths.

Consequently this inspection supports retaining the website's current frontend,
auth and customer API topology. It does **not** support publishing a numerical
visitor/audio capacity or claiming that hosted storage has room for unrestricted
large recordings. Those limits need the actual project metrics/settings or a
subsequent bounded implementation qualification. Local Core/worker measurements
are reported separately by the runtime audit.

## Integration consequences

1. Register a native Audio Cleaner feature in the currently deployed React website.
   Its release line is now identified; no replacement frontend platform is needed.
2. Reuse the existing customer gateway origin for small authenticated control
   requests, after implementing the separate audio namespace and ownership checks.
   A successful anonymous refusal establishes gateway reachability, not that audio
   endpoints already exist.
3. Keep audio bytes off the current customer request proxy. Use a dedicated private
   audio bucket and resumable uploads only after confirming live storage limits and
   policies. Do not repurpose existing transcript/TTS artifacts as audio job state.
4. Keep short preview playback in the established authenticated-byte pattern. Long
   results still require authenticated streaming; deployed `credentials:"omit"`
   confirms the current browser API is not a native media session bridge.
5. Final backend choice should use observed Core availability and host headroom,
   not the assumption that this website already runs on Cloudflare Pages. If the
   private Core host is intermittent, continuous request acceptance needs an
   available control plane even while the audio engine is asleep/offline.

## Methods and local evidence

- Public DNS plus bounded GETs through Python `urllib.request`; known website URLs
  and the actual asset filenames read from its returned HTML, not a route scan.
- Only response status, selected public headers, safe health fields, compiled
  origins and release markers were emitted. Cookies and key values were excluded.
- Public resource snapshots retained temporarily under
  `/private/tmp/hawzhin-live-*-20261124.*`; they are published website code, not
  customer data. The hashes above allow comparison without retaining them forever.
- Website source: `/Users/hawzhin/Hawdesign/.worktrees/gemini-web-r16-pro-20261122`;
  `vite.config.ts:14` explains the commit-derived release marker;
  `src/lib/sentry.ts:97` consumes it; `src/features/designer/api.ts:1822` sets the
  customer API origin. Relevant current main commit is stated above.
- Existing website policy: `AGENTS.md` preserves signed-in access, authenticated
  private media, account teardown, privacy scrubbing and Designer team ownership.
- Public URLs: [website](https://hawzhin.app/),
  [customer gateway](https://design-api.hawzhin.app/v1/customer/capabilities).

These were spot observations, not a load test or historical availability study.
The browser's signed-in user flow was not exercised and no new account/session was
created. See the separate Core and audio-host findings before assigning capacity.
