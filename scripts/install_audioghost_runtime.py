#!/usr/bin/env python3
"""Install only the isolated AudioGhost code/runtime, never gated model weights.

Run with --install after reviewing the commands printed by a dry run. Existing
HawaVoClean packages, system packages and services are not modified.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import urllib.request
from pathlib import Path
from typing import Any

COMMIT = "e1691a32dc595871079894efb296d42bfb985400"
PREVIOUS_COMMIT = "79653d1a789f4fc73893d10733e2324ed088cecf"
SAM_COMMIT = "bb4c6999d2677c7402360e426afc01ddfad6dce0"
PERCEPTION_COMMIT = "e72b6810b1133e1c879f2cc965d276eb73803f1f"
ALLOWED_RAW_PREFIX = "https://raw.githubusercontent.com/0x0funky/audioghost-ai/"
MAX_REVIEWED_FILE_BYTES = 1024 * 1024
HELPERS = {
    "backend/workers/__init__.py": "e7e331b43ce901e5f2e7a5e3638930cfa8eefa8a",
    "backend/workers/compat.py": "98b2a5f82d303a45a9a5b0e2eac9ac076565f279",
    "backend/workers/sam_lite.py": "1ef69d2287ca569c16f4f9e117cd42928c65749c",
    "backend/workers/model_files.py": "47413e6ab6caa743750d8755aa373a2d6f22194a",
}


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *_args: Any, **_kwargs: Any) -> None:
        return None


def _fetch_reviewed_file(url: str) -> bytes:
    """Download a bounded file strictly from the pinned GitHub raw prefix without redirects."""
    if not url.startswith(ALLOWED_RAW_PREFIX) or ".." in url.split("/"):
        raise SystemExit(f"Refusing to fetch unreviewed URL: {url}")
    opener = urllib.request.build_opener(_NoRedirectHandler())
    with opener.open(url, timeout=30) as response:
        content: bytes = response.read(MAX_REVIEWED_FILE_BYTES + 1)
    if len(content) > MAX_REVIEWED_FILE_BYTES:
        raise SystemExit(f"Downloaded runtime file exceeds {MAX_REVIEWED_FILE_BYTES} bytes: {url}")
    return content


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--install", action="store_true")
    parser.add_argument(
        "--upgrade-reviewed",
        action="store_true",
        help="Back up and replace only exact files from the previous reviewed version",
    )
    parser.add_argument(
        "--code-only",
        action="store_true",
        help="Update helpers in an existing isolated environment",
    )
    parser.add_argument("--python", default="python3.11", help="Existing Python 3.11 executable")
    parser.add_argument(
        "--ffmpeg-lib", help="Existing compatible FFmpeg 4–8 shared-library directory"
    )
    arguments = parser.parse_args()
    repository = Path(__file__).resolve().parents[1]
    local = repository / ".local-ai"
    root, environment = local / "audioghost-ai", local / "audioghost-env"
    uv = shutil.which("uv")
    if not uv:
        raise SystemExit("uv must be installed first")
    cache = local / "uv-cache"
    library_candidates = (
        [Path(arguments.ffmpeg_lib)]
        if arguments.ffmpeg_lib
        else [
            Path("/opt/homebrew/opt/ffmpeg@7/lib"),
            Path("/opt/homebrew/opt/ffmpeg@8/lib"),
            Path.home() / "miniconda3/lib",
            Path("/opt/anaconda3/lib"),
            Path("/opt/homebrew/opt/ffmpeg/lib"),
        ]
    )
    ffmpeg_library = next(
        (
            path
            for path in library_candidates
            if path.is_absolute()
            and any(
                (path / f"libavutil.{version}.dylib").is_file() for version in (56, 57, 58, 59, 60)
            )
        ),
        None,
    )
    if arguments.ffmpeg_lib and ffmpeg_library is None:
        raise SystemExit("Specified directory does not contain supported FFmpeg shared libraries")
    base = [
        uv,
        "--cache-dir",
        str(cache),
        "pip",
        "install",
        "--python",
        str(environment / "bin/python"),
    ]
    commands = [
        [uv, "--cache-dir", str(cache), "venv", "--python", arguments.python, str(environment)],
        [
            *base,
            "-c",
            str(root / "backend/constraints.txt"),
            "torch==2.9.0",
            "torchvision==0.24.0",
            "torchaudio==2.9.0",
        ],
        [
            *base,
            "-c",
            str(root / "backend/constraints.txt"),
            "-r",
            str(root / "backend/requirements-lean.txt"),
            "soundfile>=0.12,<0.14",
        ],
        [
            *base,
            "--no-deps",
            f"git+https://github.com/facebookresearch/perception_models@{PERCEPTION_COMMIT}",
        ],
        [*base, "--no-deps", f"git+https://github.com/facebookresearch/sam-audio.git@{SAM_COMMIT}"],
    ]
    print(
        json.dumps(
            {
                "engine_commit": COMMIT,
                "commands": commands,
                "model_download": False,
                "license_acceptance": False,
                "ffmpeg_library_path": str(ffmpeg_library) if ffmpeg_library else None,
            },
            indent=2,
        ),
        flush=True,
    )
    if not arguments.install:
        return
    if arguments.code_only and not (environment / "bin/python").is_file():
        raise SystemExit("Code-only update requires the existing isolated runtime")
    if environment.exists():
        commands.pop(0)
    for relative in [
        *HELPERS,
        "LICENSE",
        "backend/constraints.txt",
        "backend/requirements-lean.txt",
    ]:
        destination = root / relative
        url = f"{ALLOWED_RAW_PREFIX}{COMMIT}/{relative}"
        content = _fetch_reviewed_file(url)
        if relative in HELPERS:
            digest = hashlib.sha1(
                b"blob " + str(len(content)).encode() + b"\0" + content
            ).hexdigest()
            if digest != HELPERS[relative]:
                raise SystemExit("Downloaded helper does not match its reviewed identity")
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.exists() and destination.read_bytes() != content:
            if not arguments.upgrade_reviewed:
                raise SystemExit(f"Refusing to overwrite modified runtime file: {relative}")
            previous_url = f"{ALLOWED_RAW_PREFIX}{PREVIOUS_COMMIT}/{relative}"
            previous = _fetch_reviewed_file(previous_url)
            if destination.read_bytes() != previous:
                raise SystemExit(f"Refusing to replace a locally changed runtime file: {relative}")
            backup = local / ("audioghost-backup-" + PREVIOUS_COMMIT[:12]) / relative
            backup.parent.mkdir(parents=True, exist_ok=True)
            if backup.exists() and backup.read_bytes() != previous:
                raise SystemExit("The existing runtime backup differs from its source")
            backup.write_bytes(previous)
        destination.write_bytes(content)
    if not arguments.code_only:
        for command in commands:
            subprocess.run(command, check=True, shell=False)
    (local / "audioghost-runtime.json").write_text(
        json.dumps(
            {
                "HAWAVOCLEAN_AUDIOGHOST_PYTHON": str(environment / "bin/python"),
                "HAWAVOCLEAN_AUDIOGHOST_ROOT": str(root),
                "commit": COMMIT,
                "models_downloaded": False,
                **({"ffmpeg_library_path": str(ffmpeg_library)} if ffmpeg_library else {}),
            },
            indent=2,
        )
        + "\n"
    )
    print(
        "Isolated runtime installed. Model access and weights are a separate explicit setup step."
    )


if __name__ == "__main__":
    main()
