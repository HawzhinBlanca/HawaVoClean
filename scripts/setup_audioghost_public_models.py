"""Explicit, pinned public-model setup after owner SAM-license acceptance.

Never called by inference. Public distribution does not remove Meta's license.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import importlib
import json
import os
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
LOCAL = ROOT / ".local-ai"
LICENSE_VERSION = "2025-11-19"
LICENSE_SHA256 = "4dea99bfaa016e21bc860d73f344236bd1e5c4977d1a9a8fd32f822b500ae1be"
UPSTREAM_COMMIT = "e1691a32dc595871079894efb296d42bfb985400"
MODELS = {
    "small": (
        "35d4733466c38b09db6880d0c8fc5d254b609754",
        1984936272,
        "7f099bfbd9ddd8dcdc45e15c3d881fc3990a663212600f0370b05b934a34c951",
    ),
    "base": (
        "a0fdbb70578ca6de916bdc22c7713813cae80eac",
        4609776520,
        "8d1b035f8463d5a7d1755d8137aba3475244788ab5d515861b77fbb5e232f70e",
    ),
    "large": (
        "7bf1729fe319e18c5660815ff043ddfad7c186db",
        11745701648,
        "839c3ab9b9bdaa0b5403d8e87072748c7fce17774f1b0e3c8cf58503ccb8d914",
    ),
}
CONFIG_SHA256 = {
    "small": "50a67c841676043afdd3af6484ef6a1b47e300e36ee24eb3e07c31da8216f47b",
    "base": "b99a0ee6296edaeb8d355d41d365b33faa94b40af00b2c34d643a43617b10fb2",
    "large": "b768c3b04e107a7afb3865d9126c6159d4b604b4d3279f99446f4f50b9f2c26d",
}
SHARED_REVISION = "5d42138ea73286536710c3a0170f10fb9081ac83"
CODEC_BYTES = 430723572
CODEC_SHA256 = "93929d357aadba28365a643cf5513dbb49e059a3045d7e8c0729108efd964a49"
TEXT_REVISION = "a9723ea7f1b39c1eae772870f3b547bf6ef7e6c1"
TEXT_BYTES = 891646390
TEXT_SHA256 = "a90903540cc02cbeb7ff9f823f1a80eb778c7e22426a0e620b01c77a5ec8f5b4"
TEXT_ASSETS = {
    "config.json": (1208, "46dd7cb62d29c81fb551e0ef1ea274c24a46ba441eeb948897706252933df033"),
    "spiece.model": (791656, "d60acb128cf7b7f2536e8f38a5b18a05535c9e14c7a355904270e15b0945ea86"),
    "tokenizer.json": (1389353, "d2acde0d8d71dd30a711834b07781b9c89feaac33fd332f60507699282740066"),
    "model.safetensors": (TEXT_BYTES, TEXT_SHA256),
}


def digest(path: Path) -> str:
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


@contextlib.contextmanager
def _download_env() -> Iterator[None]:
    """Temporarily configure HuggingFace download env vars and restore on exit."""
    unset_keys = ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE")
    set_values = {
        "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1",
        "HF_HUB_DISABLE_TELEMETRY": "1",
        "HF_HUB_DISABLE_XET": "1",
    }
    previous = {key: os.environ.get(key) for key in (*unset_keys, *set_values)}
    try:
        for key in unset_keys:
            os.environ.pop(key, None)
        os.environ.update(set_values)
        yield
    except BaseException:
        for key, old in previous.items():
            if old is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = old
        raise


def download(size: str, *, activate: bool = False) -> int:
    ack = LOCAL / "sam-license-acceptance.json"
    accepted: dict[str, Any] = {}
    if ack.is_file() and not ack.is_symlink():
        try:
            raw_ack = ack.read_bytes()[:65537]
            if len(raw_ack) <= 65536:
                parsed_ack = json.loads(raw_ack.decode("utf-8"))
                if isinstance(parsed_ack, dict):
                    accepted = parsed_ack
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            accepted = {}
    if (
        accepted.get("accepted") is not True
        or accepted.get("version") != LICENSE_VERSION
        or accepted.get("license_sha256") != LICENSE_SHA256
    ):
        print("Owner acceptance of the exact SAM License is required before model downloads.")
        return 2
    with _download_env():
        return _download_verified(size, activate=activate)


def _download_verified(size: str, *, activate: bool = False) -> int:
    hub = importlib.import_module("huggingface_hub")
    cache = LOCAL / "audioghost-hf/hub"
    directory = LOCAL / "audioghost-models"
    revision, model_bytes, model_sha = MODELS[size]
    started = time.monotonic()

    def asset(
        repo: str,
        rev: str,
        filename: str,
        *,
        expected_bytes: int | None = None,
        expected_sha: str | None = None,
        local: bool = True,
    ) -> dict[str, Any]:
        arguments: dict[str, Any] = {
            "repo_id": repo,
            "revision": rev,
            "filename": filename,
            "token": False,
            "cache_dir": str(cache),
        }
        if local:
            arguments["local_dir"] = str(directory / repo.split("/")[-1])
        installed = directory / repo.split("/")[-1] / filename if local else None
        # Existing locally installed files still pass the full pinned checks
        # below; never redownload a complete 12 GB file merely for hub metadata.
        path = (
            installed
            if installed is not None and installed.is_file()
            else Path(hub.hf_hub_download(**arguments))
        )
        if path.is_symlink():
            resolved = path.resolve()
            if not resolved.is_relative_to(cache.resolve()):
                raise ValueError("Unexpected model cache link")
        if expected_bytes is not None and path.stat().st_size != expected_bytes:
            raise ValueError("Model byte count differs from its pinned source")
        sha = digest(path)
        if expected_sha is not None and sha != expected_sha:
            raise ValueError("Model digest differs from its pinned source")
        if filename.endswith(".safetensors"):
            tensors = importlib.import_module("safetensors")
            with tensors.safe_open(str(path), framework="pt", device="cpu") as tensor_file:
                if not list(tensor_file.keys()):
                    raise ValueError("Empty model tensors")
        result = {
            "repo": repo,
            "revision": rev,
            "filename": filename,
            "bytes": path.stat().st_size,
            "sha256": sha,
            "path": str(path),
            "verified_mtime_ns": path.stat().st_mtime_ns,
        }
        print(
            json.dumps({key: result[key] for key in ("repo", "filename", "bytes", "sha256")}),
            flush=True,
        )
        return result

    def model() -> list[dict[str, Any]]:
        repo = "audioghostai/sam-audio-" + size
        config = asset(
            repo, revision, "config.json", expected_bytes=2251, expected_sha=CONFIG_SHA256[size]
        )
        parsed = json.loads(Path(config["path"]).read_text())
        if (parsed.get("text_encoder") or {}).get("name", "t5-base") != "t5-base":
            raise ValueError("Unexpected text encoder")
        return [
            config,
            asset(
                repo,
                revision,
                "model.fp32.safetensors",
                expected_bytes=model_bytes,
                expected_sha=model_sha,
            ),
        ]

    def codec() -> list[dict[str, Any]]:
        return [
            asset(
                "audioghostai/sam-audio-shared",
                SHARED_REVISION,
                "audio_codec.safetensors",
                expected_bytes=CODEC_BYTES,
                expected_sha=CODEC_SHA256,
            )
        ]

    def text() -> list[dict[str, Any]]:
        info = hub.HfApi(token=False).model_info("t5-base", revision=TEXT_REVISION)
        available = {item.rfilename for item in info.siblings or []}
        required = set(TEXT_ASSETS)
        if not required.issubset(available):
            raise ValueError("Pinned text-encoder layout is incomplete")
        records = [
            asset(
                "t5-base",
                TEXT_REVISION,
                filename,
                expected_bytes=TEXT_ASSETS[filename][0],
                expected_sha=TEXT_ASSETS[filename][1],
                local=False,
            )
            for filename in TEXT_ASSETS
        ]
        # The pinned alias cache is exactly what upstream's offline t5-base lookup uses.
        refs = cache / "models--t5-base/refs"
        refs.mkdir(parents=True, exist_ok=True)
        (refs / "main").write_text(TEXT_REVISION)
        return records

    with ThreadPoolExecutor(max_workers=3) as executor:
        futures = [executor.submit(task) for task in (model, codec, text)]
        records: list[dict[str, Any]] = []
        try:
            for future in futures:
                records.extend(future.result())
        except Exception:
            for future in futures:
                future.cancel()
            raise
    manifest = {
        "version": 1,
        "model_size": size,
        "precision": "fp32",
        "license_version": LICENSE_VERSION,
        "license_sha256": LICENSE_SHA256,
        "upstream_commit": UPSTREAM_COMMIT,
        "verified_at": datetime.now(UTC).isoformat(),
        "model_directory": str(directory),
        "hf_cache": str(cache),
        "assets": records,
    }
    target = LOCAL / ("audioghost-models-" + size + ".json")
    target.write_text(json.dumps(manifest, indent=2))
    target.chmod(0o600)
    if activate:
        runtime_path = LOCAL / "audioghost-runtime.json"
        runtime = json.loads(runtime_path.read_text())
        if (
            runtime.get("commit") != UPSTREAM_COMMIT
            or runtime.get("HAWAVOCLEAN_AUDIOGHOST_PYTHON")
            != str(LOCAL / "audioghost-env/bin/python")
            or runtime.get("HAWAVOCLEAN_AUDIOGHOST_ROOT") != str(LOCAL / "audioghost-ai")
        ):
            raise ValueError("The reviewed runtime update must be installed before activation")
        runtime.update(models_downloaded=True, model_directory=str(directory), hf_cache=str(cache))
        temporary = runtime_path.with_suffix(".json.new")
        temporary.write_text(json.dumps(runtime, indent=2) + "\n")
        temporary.chmod(0o600)
        temporary.replace(runtime_path)
    print(
        json.dumps(
            {
                "verified": True,
                "model_size": size,
                "assets": len(records),
                "elapsed_seconds": round(time.monotonic() - started, 1),
                "inference_run": False,
            }
        ),
        flush=True,
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-size", choices=tuple(MODELS), default="large")
    parser.add_argument("--download", action="store_true")
    parser.add_argument(
        "--activate",
        action="store_true",
        help="Activate only after all pinned assets pass verification",
    )
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    arguments = parser.parse_args()
    if not arguments.download:
        print(
            json.dumps(
                {
                    "model_size": arguments.model_size,
                    "bytes_with_codec_and_text": MODELS[arguments.model_size][1]
                    + CODEC_BYTES
                    + TEXT_BYTES,
                    "license_acceptance_required": True,
                    "network_inference": False,
                },
                indent=2,
            )
        )
        return 0
    if not arguments.worker:
        python = LOCAL / "audioghost-env/bin/python"
        if not python.is_file():
            raise SystemExit("Install the isolated AudioGhost runtime first")
        os.execv(
            str(python),
            [
                str(python),
                "-I",
                "-B",
                str(Path(__file__).resolve()),
                "--worker",
                "--download",
                "--model-size",
                arguments.model_size,
                *(["--activate"] if arguments.activate else []),
            ],
        )
    try:
        return download(arguments.model_size, activate=arguments.activate)
    except Exception as error:
        print(
            "Pinned model setup interrupted ("
            + type(error).__name__
            + "). Existing partial downloads can be resumed.",
            flush=True,
        )
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
