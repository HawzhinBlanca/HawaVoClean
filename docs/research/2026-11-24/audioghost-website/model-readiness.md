# AudioGhost local model readiness — 24 November 2026

Read-only audit. No model weights downloaded, no terms accepted, no credentials
created, and no third-party source executed by this audit.

## Current source and existing installation

Current upstream main is `e1691a32dc595871079894efb296d42bfb985400` (v1.4).
HawaVoClean's installed optional runtime is pinned to the older
`79653d1a789f4fc73893d10733e2324ed088cecf` implementation. Its downloader only
supports Meta's `config.json`/`checkpoint.pt` layout and requires a local HF login.
That does not implement the public mirror/safetensors path added upstream later.
The SAM code commit remains `bb4c6999d2677c7402360e426afc01ddfad6dce0` in
upstream's current installation instructions.

Primary sources: [AudioGhost README](https://github.com/0x0funky/audioghost-ai),
[current source tree](https://api.github.com/repos/0x0funky/audioghost-ai/git/trees/e1691a32dc595871079894efb296d42bfb985400?recursive=1),
[pinned model resolver](https://github.com/0x0funky/audioghost-ai/blob/e1691a32dc595871079894efb296d42bfb985400/backend/workers/model_files.py),
[pinned loader](https://github.com/0x0funky/audioghost-ai/blob/e1691a32dc595871079894efb296d42bfb985400/backend/workers/sam_lite.py).

## Access and the concrete consent boundary

The maintainer publishes ungated `audioghostai` mirrors and documents them as an
alternate distribution path without an HF account. Original Meta endpoints remain
gated. Mirrors are explicitly unofficial and not Meta-endorsed; their model cards
retain the SAM License. The model card says that downloading or using accepts that
license, and upstream's first-run flow requires acceptance before downloading.
An instruction to install missing models should not be silently recorded as that
specific acceptance.

The license text is dated **19 November 2025**, 7,353 bytes, SHA256
`4dea99bfaa016e21bc860d73f344236bd1e5c4977d1a9a8fd32f822b500ae1be`.
Upstream records per-install acceptance of version `2025-11-19` in
`sam_license_accepted.json`; that record must not be fabricated. No account/token is
necessary for these standard public copies once the owner approves the license.
The optional `-tv` variants still require Meta access and are outside this setup.

Sources: [mirror card](https://huggingface.co/audioghostai/sam-audio-small/blob/35d4733466c38b09db6880d0c8fc5d254b609754/README.md),
[exact mirrored license](https://huggingface.co/audioghostai/sam-audio-small/blob/35d4733466c38b09db6880d0c8fc5d254b609754/LICENSE),
[upstream acceptance mechanism](https://github.com/0x0funky/audioghost-ai/blob/e1691a32dc595871079894efb296d42bfb985400/backend/model_license.py),
[official Meta model/access page](https://huggingface.co/facebook/sam-audio-large).

## Exact public assets for Mac/CPU FP32

Metadata was read from Hugging Face's public model API with file blobs enabled.
Checksums below are the published LFS SHA256 values, not locally verified weight
checksums: no weights were downloaded in this audit. Decimal bytes are exact.

| Asset | Pinned revision | File | Bytes | SHA256 |
|---|---|---|---:|---|
| Small | `35d4733466c38b09db6880d0c8fc5d254b609754` | `model.fp32.safetensors` | 1,984,936,272 | `7f099bfbd9ddd8dcdc45e15c3d881fc3990a663212600f0370b05b934a34c951` |
| Base | `a0fdbb70578ca6de916bdc22c7713813cae80eac` | `model.fp32.safetensors` | 4,609,776,520 | `8d1b035f8463d5a7d1755d8137aba3475244788ab5d515861b77fbb5e232f70e` |
| Large | `7bf1729fe319e18c5660815ff043ddfad7c186db` | `model.fp32.safetensors` | 11,745,701,648 | `839c3ab9b9bdaa0b5403d8e87072748c7fce17774f1b0e3c8cf58503ccb8d914` |
| Shared codec | `5d42138ea73286536710c3a0170f10fb9081ac83` | `audio_codec.safetensors` | 430,723,572 | `93929d357aadba28365a643cf5513dbb49e059a3045d7e8c0729108efd964a49` |
| T5 base | `a9723ea7f1b39c1eae772870f3b547bf6ef7e6c1` | `model.safetensors` | 891,646,390 | `a90903540cc02cbeb7ff9f823f1a80eb778c7e22426a0e620b01c77a5ec8f5b4` |

Each SAM repo also needs its `config.json` (2,251 bytes); Small configuration
SHA256 is `50a67c841676043afdd3af6484ef6a1b47e300e36ee24eb3e07c31da8216f47b`.
The codec/sample rate is 48 kHz. The configuration names `t5-base`, whose public
repository resolves to `google-t5/t5-base` (Apache-2.0). Required text assets include
`config.json` (1,208 bytes), `spiece.model` (791,656), and `tokenizer.json`
(1,389,353). Preserve the loader's actual `t5-base` cache lookup when installing
for offline mode rather than assuming a differently named alias cache will work.

Standard FP16 files also exist, but the supported CPU loader forces FP32. MPS is
experimental, explicitly opt-in, and cannot be treated as qualified merely from
Apple hardware availability. Upstream Mac default is CPU; its NVIDIA performance
numbers are not Mac capacity evidence. The repo describes model-file tensor
equivalence, but this audit did not independently compare them to gated Meta
weights. A digest match proves downloaded integrity, not source equivalence or
perceptual quality.

Public manifests: [Small](https://huggingface.co/api/models/audioghostai/sam-audio-small?blobs=true),
[Base](https://huggingface.co/api/models/audioghostai/sam-audio-base?blobs=true),
[Large](https://huggingface.co/api/models/audioghostai/sam-audio-large?blobs=true),
[shared](https://huggingface.co/api/models/audioghostai/sam-audio-shared?blobs=true),
[T5](https://huggingface.co/api/models/t5-base?blobs=true).

## Minimal reviewed runtime delta

The `__init__.py` and `compat.py` Git blob IDs are unchanged. The safetensors loader
and added `model_files.py` are needed; merely copying weights into the old runtime
will not fix its format/provenance checks.

| Reviewed helper at e1691a3 | Git blob SHA1 |
|---|---|
| `backend/workers/__init__.py` | `e7e331b43ce901e5f2e7a5e3638930cfa8eefa8a` |
| `backend/workers/compat.py` | `98b2a5f82d303a45a9a5b0e2eac9ac076565f279` |
| `backend/workers/sam_lite.py` | `1ef69d2287ca569c16f4f9e117cd42928c65749c` |
| `backend/workers/model_files.py` | `47413e6ab6caa743750d8755aa373a2d6f22194a` |

Continue isolating Python 3.11/PyTorch 2.9/TorchCodec and compatible FFmpeg libraries
from the main engine. No reason was found to replace the whole upstream web stack,
add Redis/Celery, expose its unowned sessions publicly or enable AudioGhost Cloud.
Use the website's existing owned jobs and private worker instead. ^[inferred]

## Implementation recommendation and measurements still required

1. Obtain the concrete versioned SAM-license approval before downloading weights.
   Use public mirrors with `token=False`; do not request a new HF credential for
   standard models. Keep original gated Meta/TV routes fail-closed.
2. Pin helper revisions and every selected model/text revision. Download only the
   chosen FP32 model, shared codec and T5/tokenizer files into private model storage.
   Validate byte size, SHA256 and safetensors/config structure before readiness.
   Run every inference/readiness process offline and keep cloud AI disabled.
3. Budget model choice honestly: Small including codec/T5 is approximately 3.31 GB
   on disk, Base 5.93 GB and Large 13.07 GB, before runtime/caches. The current
   8 GiB process-tree limit cannot fit Large FP32 parameters alone. Measure host
   pressure and inference memory/time before enabling larger per-job budgets.
4. Begin a short serial supervised Lamo pilot and measure CPU/MPS independently;
   do not infer two-minute throughput from short clips. Preserve exact source
   timeline and return the selected target or model residual, with both stem
   provenance and the original available. Do not silently call denoising a
   successful separation or use source-minus-target as a substitute residual.
5. Natural-language planning should produce explicit Extract/Remove + one bounded
   target prompt before dispatch. Retain the original user instruction, the exact
   English sound prompt and model/settings/seed provenance. Direct English text
   prompting is upstream's documented path; multilingual quality is unqualified.

These are implementation recommendations, not completed setup/inference proof.

## Small-asset verification follow-up, 24 November 2026

The initial state above predates the implementation work in this session. The
following additional pins were verified before model activation. Configurations
and tokenizers need explicit identities too: accepting an existing local file
and merely recording its freshly computed digest does not establish that it
matches the selected upstream revision.

| Asset | Bytes | SHA256 |
| --- | ---: | --- |
| SAM Small config | 2,251 | `50a67c841676043afdd3af6484ef6a1b47e300e36ee24eb3e07c31da8216f47b` |
| SAM Base config | 2,251 | `b99a0ee6296edaeb8d355d41d365b33faa94b40af00b2c34d643a43617b10fb2` |
| SAM Large config | 2,251 | `b768c3b04e107a7afb3865d9126c6159d4b604b4d3279f99446f4f50b9f2c26d` |
| T5 config | 1,208 | `46dd7cb62d29c81fb551e0ef1ea274c24a46ba441eeb948897706252933df033` |
| T5 spiece.model | 791,656 | `d60acb128cf7b7f2536e8f38a5b18a05535c9e14c7a355904270e15b0945ea86` |
| T5 tokenizer.json | 1,389,353 | `d2acde0d8d71dd30a711834b07781b9c89feaac33fd332f60507699282740066` |

Small and Base configurations were fetched from their pinned revisions and
hashed directly. The Large/T5 local files matched the pinned HF API Git-blob
identities before their SHA256 values were recorded. The selected T5 revision
contains the four required relevant assets only; it has no optional
`tokenizer_config.json`, `special_tokens_map.json` or `added_tokens.json`.
Sources: [Small config](https://huggingface.co/audioghostai/sam-audio-small/resolve/35d4733466c38b09db6880d0c8fc5d254b609754/config.json),
[Base config](https://huggingface.co/audioghostai/sam-audio-base/resolve/a0fdbb70578ca6de916bdc22c7713813cae80eac/config.json),
[Large metadata](https://huggingface.co/api/models/audioghostai/sam-audio-large?blobs=true),
[T5 metadata](https://huggingface.co/api/models/t5-base?blobs=true).
