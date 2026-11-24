# Native HawaVoClean host: observed readiness and capacity

Observed **24 November 2026, approximately 11:25–11:30 UTC / 14:25–14:30 Baghdad**.
Read-only inspection. No server was started, no processing job was submitted, no
models were downloaded, and no cloud AI request or configuration change was made.

## Assessment

The Mac has substantial hardware and a usable installed HawaVoClean toolkit, but
**it is not currently a running, continuously available website audio worker**.
The app's local service and Ollama were not running at inspection. The machine is
currently on battery. Initial concurrency of one is a sensible proposed limit,
not measured public-service capacity. A users-per-hour or sustained audio-minutes
capacity claim is not supported by the available evidence.

## Observed host state

| Item | Actual observation | Meaning |
|---|---|---|
| Processor | Apple M5 Max; 18 CPU cores and 40 GPU cores | Appropriate native Apple/MLX host; does not establish every model's throughput |
| Physical memory | 51,539,607,552 bytes = 48 GiB | Shared by the desktop, Docker VM, model runtimes and other applications |
| Memory during audit | Early VM snapshot approximately 5.9 GiB immediately free; final `top` reported 45G used, 1,703M unused, about 11G compressor, 4,043M wired | Headroom changes with existing work. Installed 48 GiB is not free audio-worker capacity; reclaimable caches and compressed memory complicate simple subtraction |
| Swap | Allocated/used 0; swap-in/out counters 0 | No observed swap use in this boot; not proof of safe peak model concurrency |
| CPU final sample | 4.63% user + 6.53% system, 88.82% idle; load averages 3.70/3.94/4.03 | A quiet instantaneous CPU snapshot, not a sustained-load test |
| Disk | Approximately 797 GiB free on 1.8 TiB data volume | Plenty of current staging room; quotas/cleanup still required for a public service |
| Boot | 24 November at 10:29:12 UTC; about one hour uptime at audit | Cannot establish continuous availability from this snapshot |
| Power | IOKit: `ExternalConnected=false`, `IsCharging=false`, battery82%, discharge current −1,850mA, estimated119 minutes remaining | Currently on battery; this is not an always-on power arrangement |
| Sleep | `pmset -g custom` exposed AC sleep0/display sleep0; no separate battery stanza returned | AC policy alone does not qualify battery/lid-close behavior |
| Thermal | No recorded thermal/performance warning in `pmset -g therm` | This is not a stress-test thermal qualification |

`pmset -g batt` inconsistently labelled the source “AC Power” while reporting
discharging. The lower-level `ioreg -r -c AppleSmartBattery -a` fields above resolve
that specific ambiguity. Neither battery estimates nor idle samples are guarantees.

The `memory_pressure` utility printed its own 67% “system-wide memory free” metric
early in the audit. That is not treated as 32 GiB of guaranteed allocatable model
memory; physical page counts and the later `top` reading show why such a claim
would be unsafe. Capacity must account for the concurrently operated Core stack.

## Current services, installed runtimes and models

- No Ollama process/listener was observed. GET requests to the configured
  `127.0.0.1:11435/api/tags` and usual `127.0.0.1:11434/api/tags` both returned
  connection refused. Qwen3:8b's local model manifest is cached, and the local chat
  configuration selects it; cached weights are different from a running service.
- HawaVoClean's rendezvous directory was empty. The observed Python listener at
  port8642 did not identify as HawaVoClean in its process command; it was not
  probed as though it were an audio service. No HawaVoClean desktop/engine process
  was identified in the process/listener inspection.
- No launchd entry whose program/arguments referenced HawaVoClean or Ollama was
  found in the user/system LaunchAgents or system LaunchDaemons directories.
  This does not exclude an uninspected alternative service manager.
- The durable local SQLite ledger contains **5 completed jobs and no active or
  queued jobs**, plus5 completed batches. Its modification timestamp is
  22 November08:15:20 UTC. Inspection used SQLite read-only mode and selected
  counts/timing/build metadata, not audio or customer filenames.
- Source `.venv` is Python3.14.5 with HawaVoClean distribution3.3.0,
  NumPy2.5.2, PyTorch2.13.0, FastAPI0.141.1, SoundFile0.14.0 and
  DeepFilterNet0.5.6. The separate AudioGhost environment is Python3.11.15.
- A model-cold `load_natural_route_contract(..., activate_runtime_config=False)`
  check passed for **production, studio, studio_pro, dereverb and lowband**.
  All five reported CPU providers in the inspected context. This verifies local
  contracts/configuration/dependency and locked-asset checks, not current server
  availability, perceptual quality or throughput.
- AudioGhost's cold probe explicitly returned unavailable: **offline model files
  are not installed**. Installer metadata still says `models_downloaded=false`.
  Do not promise arbitrary described-sound separation as an installed capability.
- RoFormer's runtime executable and cached checkpoint/config exist; the checkpoint
  is1,007,816,988 bytes. No fresh MLX inference was run, so file presence alone is
  not a newly established execution or quality result.

Cold checks ran with offline Hugging Face/Transformers settings, `OLLAMA_NO_CLOUD=1`
and Python bytecode writes disabled. They did not start the app or load a processing
job. The current assistant source offers rules/Ollama only and returns
`cloud_text_available=false`; the versioned processing endpoint rejects deployed
cloud execution. Nothing in this audit enabled cloud AI.

## Retained execution evidence: useful but bounded

Two actual completed local production jobs from21 November retain full report
metadata matching the currently inspected clean engine revision
`4932d7a7ee6dd42baac624e0fd65d8409c01e5fd` (`source_dirty=false`). Both used
Python3.14.5, CPU execution, 48kHz mono input/output and94.613333 seconds of audio.
Their elapsed execution times are **4.254 seconds and3.822 seconds**, corresponding
to real-time factors of approximately **0.045 and0.040**. They retain the same
configuration hash `0935c0be95aa2ea0955e37ec80dffd6d604272994ae1e86c95004431c8437835`.

These are real short single-file receipts in this host's local ledger, not merely
an analyzer timing. The report environment identifies macOS arm64 and CPU model
`arm`; it does not independently encode the exact Mac model. They do not establish
concurrent-user capacity, worst-case stereo/long-media behavior, peak memory,
upload/download time, chat responsiveness during rendering or performance of
other operations. Do not extrapolate their speed into an unlimited public quota.

Other retained evidence is narrower:

- The19 November local planner proof contains7 cases, with7 passes, cloud disabled
  and no audio accessed; median elapsed2.344s, maximum3.362s. A zero-time deterministic
  guard is included. This is instruction planning history, not current availability.
- The stored19 November dereverberation scorecard has8 measurements for the
  `11b_gap_predictor_plus_lavasr_pb` component, RTF0.119–0.264, median0.1212 on MPS.
  It is a component research benchmark, not the complete website processing path.
- Three other completed ledger jobs are `studio_pro` with wall times6.784–7.743s,
  but they lack retained inline report metadata sufficient for a defensible
  duration/config-normalized throughput comparison.
- `docs/natural-streaming-render.md:96` explicitly leaves the three-hour stereo
  `<2GB RSS` render gate unclaimed. Streaming analyzer/upload memory demonstrations
  and checked readiness-task boxes do not fill that missing render evidence.

## Consequence for the integration plan

Keep the current Mac as a **capacity-limited pilot worker candidate** using the
existing engine. Before accepting public work, it needs an explicit supervised
worker/planner lifecycle, reliable power/availability, limits that preserve Core
and desktop headroom, and monitored recovery. The durable website job authority
should remain able to describe unavailable/queued work; do not advertise the
desktop app itself as a continuously running service.

Start with one worker assignment at a time and existing qualified cleanup
operations, then measure representative end-to-end jobs with peak memory and
co-running Core responsiveness before setting visitor limits. This is a proposed
admission strategy, not permission to change power settings, start services,
download missing SAM assets or enable cloud providers.

## Evidence methods and local references

Read-only methods: filtered `sysctl`, `system_profiler` graphics metadata,
`memory_pressure`, `vm_stat`, `top -l1 -n0`, `df`, `uptime`, `pmset`, filtered
IOKit battery properties, process metadata/listeners, loopback GET tags, launchd
program matching, SQLite `mode=ro` aggregate/report metadata queries, installed
package metadata and model-cold route checks. Credentials, raw process arguments,
recording names/paths and audio content were not emitted into this report.

Relevant source: `src/hawavoclean/paths.py`, `natural_contract.py`,
`assistant.py:364`, `server/app.py:917`, `separation/runtime.py:354`,
`separation/roformer.py:293`, `docs/local-audio-chat.md`,
`docs/natural-streaming-render.md:96`; retained local proofs under
`.local-ai/` and the per-user application state ledger. No fresh load test or
inference benchmark was run.
