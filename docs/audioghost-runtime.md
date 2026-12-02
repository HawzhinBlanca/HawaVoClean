# Optional AudioGhost runtime

HawaVoClean's separation adapter executes AudioGhost in a separate local Python
environment. It does not install models, accept Hugging Face terms, download
assets or silently substitute the existing cleaner for a failed separation.

Source checkouts discover the installer-owned runtime manifest automatically.
These optional overrides are **engine-process environment variables**, never
client-supplied paths; set both together only for a custom reviewed installation:

```sh
export HAWAVOCLEAN_AUDIOGHOST_PYTHON=/absolute/path/to/audioghost-env/bin/python
export HAWAVOCLEAN_AUDIOGHOST_ROOT=/absolute/path/to/audioghost-ai
```

For a source checkout, `python scripts/install_audioghost_runtime.py` prints a
reviewable installation plan. Add `--install` to install only the isolated
runtime under the checkout's ignored `.local-ai/`, without downloading SAM
weights or accepting model terms. Its bounded local manifest is discovered
automatically when both environment overrides are absent. If using overrides,
set both together.
The installer can reuse an existing FFmpeg 4–8 shared-library directory via
`--ffmpeg-lib`; it does not downgrade the system FFmpeg. The library directory
is applied only to the isolated model worker. For explicit runtime overrides,
set `HAWAVOCLEAN_AUDIOGHOST_FFMPEG_LIB` as needed. TorchCodec 0.9.1 cannot use
the system's FFmpeg 9 libraries; on this machine compatible FFmpeg 8 libraries
already exist in the user's Miniconda installation.

The current adapter requires AudioGhost v1.4 commit
`e1691a32dc595871079894efb296d42bfb985400`. Four imported upstream worker files,
including the public-model resolver, are checked against reviewed Git blob
identities before execution. AudioGhost is MIT-licensed; the separate SAM-Audio
code/model dependencies remain subject to Meta's SAM License.

For an existing installation of the previously reviewed v1.2 commit, the explicit
code-only upgrade is:

```sh
python scripts/install_audioghost_runtime.py --install --upgrade-reviewed --code-only
```

It replaces only files that exactly match the previous reviewed contents, keeps
them under `.local-ai/audioghost-backup-79653d1a789f/`, and leaves the existing
isolated Python packages in place. Locally modified files are refused. A code
installation resets model readiness; explicitly verify and activate the model
pack afterward.

Use upstream's Python 3.11 installation instructions and tested constraints:
torch/torchaudio 2.9.0, NumPy below 2, transformers below 5, huggingface_hub below
1, with SAM-Audio installed from git at
`bb4c6999d2677c7402360e426afc01ddfad6dce0` (the adapter verifies its installed
distribution's commit metadata). The parent's newer numerical environment is
not changed. Inference and readiness probes force Hugging Face and Transformers
offline mode. No credential is passed in worker arguments or requests.

## Pinned public model setup

On 24 November 2026, the owner accepted the SAM License dated 19 November 2025
for this local installation and hawzhin.app setup. The ignored local acceptance
record identifies the exact license version and SHA256. Public distribution does
not remove those license obligations; other installations need their own owner
acceptance before downloading.

The standard Small/Base/Large FP32 files are distributed publicly by AudioGhost.
Their pinned download path needs no Hugging Face account or token. This is a
separate supported distribution from the original gated Meta checkpoints; gated
or TV variants are not included in this setup.

```sh
python scripts/setup_audioghost_public_models.py --model-size large
python scripts/setup_audioghost_public_models.py --model-size large --download --activate
```

The first command reports the download size. The second explicitly downloads or
reuses and verifies seven files: the selected SAM configuration and FP32
safetensors, shared audio codec safetensors, and T5 configuration, tokenizer,
SentencePiece model and safetensors. Every file has a pinned source revision,
byte count and SHA256 in the setup script. Safetensors containers are checked
before activation. Large plus shared codec/T5 requires about 13.07 GB of files,
before runtime caches and inference memory; Small and Base are alternatives, not
additional mandatory downloads.

The installer-owned locations are `.local-ai/audioghost-models/` and
`.local-ai/audioghost-hf/hub/`. A private
`.local-ai/audioghost-models-<size>.json` receipt records the verified assets and
file modification identities. Only a successful `--activate` updates the local
runtime manifest's model/cache locations and `models_downloaded` flag. Processing
never invokes this setup command or downloads missing assets.

Website capability heartbeats validate reviewed helper identities, license and
installation receipts, required files, sizes, modification identities and the
pinned T5 cache reference. They avoid importing Torch or rereading gigabytes of
weights. Inference separately hashes its checkpoint, SAM configuration, T5
weights and shared codec before model use and records actual identities in the
result. A missing or changed installation fails closed.

### Website functional self-test gate

Installed files alone do not enable website sound separation. The worker also
requires a private mode-600 `.local-ai/website-edit-validation.json` receipt from
a controlled real website-wrapper pilot. This is a functional self-test, not
perceptual-quality qualification or proof that the chosen sound is isolated
correctly.

The version-1 receipt binds SHA256 identities for
`.local-ai/website-edit-profile.json`,
`.local-ai/audioghost-models-<size>.json` (`large` for the current profile),
`.local-ai/audioghost-runtime.json`, and the implementation. The implementation
identity is a canonical sorted map of relative filenames to their SHA256 values for
`src/hawavoclean/separation/runtime.py`,
`src/hawavoclean/separation/worker.py`, `src/hawavoclean/website_edit.py`, and the
four reviewed helpers under `.local-ai/audioghost-ai/backend/workers/`:
`__init__.py`, `compat.py`, `sam_lite.py` and `model_files.py`. It records cloud
AI disabled, the actual CPU/MPS provider,
native rate/frame/channel counts and optionally measured elapsed time. A changed
binding invalidates the receipt.

Only an operator, after a controlled successful real inference, calls
`hawavoclean.website_worker.create_validation_receipt(source, output_directory,
elapsed_seconds=measured_elapsed_seconds)`. The builder independently verifies
the source/reference samples, both model stems, timeline and peak bounds, actual
profile/provider, and model identities against the installation receipt before
atomically writing the receipt. Normal jobs, clients and capability checks never
create one automatically.

Before first advertising availability, each worker process additionally runs an
isolated imports/tokenizer/provider probe without loading model weights, once
per valid binding fingerprint. Subsequent heartbeats use the cheap receipt/stat
checks. A changed fingerprint during an active SAM job remains unavailable until
the worker is idle; it never starts another runtime probe alongside that job.
Missing, stale or failed self-tests keep separation unavailable. Every v3 job
rechecks the receipt before downloading audio or starting its engine, preventing
an older cached capability snapshot from authorizing an untested changed profile.

Check installation from HawaVoClean with:

```sh
python -m hawavoclean.separation.installation --model-size large --device cpu
```

Add `--check-access` to make a read-only online metadata request using an
already-configured Hugging Face credential. This reports only access status,
never the token. It does not accept license terms or download model files.
Exit status 2 means the optional runtime remains unavailable.
This broader diagnostic also reports alternative vocal/music engines; its
overall available flag alone is not proof that SAM-Audio is ready. The website
uses the separate SAM installation-receipt checks described above.

The original gated Meta route remains separate. After the owner receives access
on the relevant Meta model page, authenticate locally using the isolated
runtime's CLI:

```sh
.local-ai/audioghost-env/bin/hf auth login
.venv/bin/python scripts/download_audioghost_model.py --check
.venv/bin/python scripts/download_audioghost_model.py --model-size large
```

Enter the credential only in the local login prompt. The explicit download
command obtains only the selected Meta configuration/checkpoint and the T5
configuration, tokenizer and necessary PyTorch or safetensors weights. It does
not accept gated terms, download unused vision/ranking models, run inference or
certify output quality. Use `--model-size small` for a smaller initial setup.
The command is never invoked by processing or readiness checks.

## Processing contract

The desktop adapter accepts a decoded WAV, one explicit sound prompt, Extract
or Remove, Small/Base/Large, Fast/Balanced/High, a fixed seed and a local provider. CPU is the
default. CUDA is optional; MPS is experimental and explicitly selected. CPU/MPS
use FP32, CUDA FP16. High requests 32 upstream integration steps; it is not a
measured guarantee of best perceptual quality. Large/High is an operator-selected
preset, not a universally best model or a measured CPU/MPS recommendation.
Provider qualification and real-engine evidence remain separate from setup.
Remove selects the model residual. When requested, the companion output is the
opposite model-generated stem; neither stem is produced by subtracting the other
from the original.

The desktop separation envelope is at most two minutes, one or two channels,
and 8–192 kHz WAV. The website development contract is tighter: 20 MiB input,
at most 120 seconds, mono/stereo at 8–48 kHz. It supports WAV or AAC/ALAC audio
in M4A/MP4 containers; video import is unavailable. Full input, noise and chunk
results remain in upstream host memory; long media is not qualified. Model input
is resampled to the installed codec's rate;
the selected output is resampled back and independently checked for exact source
rate, channel count, sample count, finite samples and extreme amplitudes. Silence
is valid when an intentionally removed target occupied the whole recording.

The parent owns the complete worker process tree, cancellation and a deadline.
Failed and cancelled separation publishes no selected or companion stem. Website
separation failures are failed jobs, never successful unchanged-audio results.
Guarded cleanup alone may preserve the original when no safe improvement is
established. Final output creation is exclusive and cannot replace an existing
file. Returned metadata includes
the exact SAM checkpoint/configuration and text encoder SHA-256, selected stem,
provider/precision, seed/settings, code revision and experimental status.
The actual isolated runtime's package versions are recorded separately from
the main engine's finishing environment.

Source review and adapter tests establish the orchestration and validation
boundary. They do **not** establish real AudioGhost output quality, Sorani word
preservation, MPS reliability, six-hour support or a packaged runtime installation.
Installation, hosted availability and a successful real render must be verified
separately. This document does not certify live deployment or listening quality.

The 24 November website rollout has its separate recorded verification at
[AUDIO-EDIT-STATUS](../integration/AUDIO-EDIT-STATUS.md). Its fixed Large/High FP32
MPS profile passed real serial Lamo pilots, including approximately 95 seconds
of mono audio; this does not turn experimental MPS or semantic separation into
general perceptual qualification. The isolated MPS process sets an allocator
ceiling of min(24 GiB, 75% of the recommended working set), and verifies the
loaded model's actual provider. An inherited `AUDIOGHOST_DEVICE` cannot override
the typed request. The website uses a 30 GiB process-tree RSS limit and a
3,600-second deadline, independently of Auto Clean's existing limits.

An inherited legacy `TRANSFORMERS_CACHE` initially hid the verified T5 files.
The installer-owned worker now pins its Hub/home cache and removes the three
legacy Transformers cache aliases. This isolation is necessary even when
`HF_HUB_OFFLINE=1`; offline mode alone does not select the correct cache.

Historical implementation check on 19 November 2026: no SAM-Audio cached models
were found. The isolated Python 3.11.15 runtime was installed successfully with
torch/torchaudio 2.9.0, NumPy 1.26.4,
transformers 4.57.6, huggingface_hub 0.36.2, and the pinned SAM source commit.
The upstream engine and SAM processor imported successfully with the compatible
FFmpeg 8 shared libraries. A full offline worker probe stopped specifically on
missing SAM/text-encoder assets; ordinary readiness returned that unavailable
state in about 1 ms without importing the large runtime. No Hugging Face
credential was configured, and no model inference was run.

Historical sources checked 19 November 2026:
[AudioGhost pinned engine](https://github.com/0x0funky/audioghost-ai/blob/79653d1a789f4fc73893d10733e2324ed088cecf/backend/workers/sam_lite.py),
[tested dependencies](https://github.com/0x0funky/audioghost-ai/blob/79653d1a789f4fc73893d10733e2324ed088cecf/backend/constraints.txt),
[model access and SAM License](https://huggingface.co/facebook/sam-audio-small).

Updated sources checked 24 November 2026:
[AudioGhost v1.4 model resolver](https://github.com/0x0funky/audioghost-ai/blob/e1691a32dc595871079894efb296d42bfb985400/backend/workers/model_files.py),
[pinned public Large pack](https://huggingface.co/audioghostai/sam-audio-large/tree/7bf1729fe319e18c5660815ff043ddfad7c186db),
[pinned shared codec](https://huggingface.co/audioghostai/sam-audio-shared/tree/5d42138ea73286536710c3a0170f10fb9081ac83),
[pinned T5 assets](https://huggingface.co/google-t5/t5-base/tree/a9723ea7f1b39c1eae772870f3b547bf6ef7e6c1).
