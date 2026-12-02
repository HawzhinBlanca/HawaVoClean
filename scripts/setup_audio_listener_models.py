"""Verify or download pinned local audio-listener models and write a mode-0600 receipt.

Never imported or called by runtime inference. Supports:
- ``--verify-only``: hashes and stats already-downloaded weights in
  ``.local-ai/models/{gemma-4-e4b,aadd}`` and writes
  ``.local-ai/audio-listener-runtime.json`` (mode ``0600``).
- ``--download``: safely downloads pinned HuggingFace revisions over HTTPS with
  host, path, and size checks, then verifies and writes the receipt.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import stat
import sys
import urllib.parse
import urllib.request
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from hawavoclean.audio_listener import (  # noqa: E402
    AADD_BYTES,
    AADD_FILENAME,
    AADD_RELPATH,
    AADD_REPO,
    AADD_REVISION,
    AADD_SHA256,
    GEMMA_MMPROJ_BYTES,
    GEMMA_MMPROJ_FILENAME,
    GEMMA_MMPROJ_RELPATH,
    GEMMA_MMPROJ_SHA256,
    GEMMA_MODEL_BYTES,
    GEMMA_MODEL_FILENAME,
    GEMMA_MODEL_RELPATH,
    GEMMA_MODEL_SHA256,
    GEMMA_REPO,
    GEMMA_REVISION,
    RECEIPT_FILENAME,
    RECEIPT_VERSION,
)

DEFAULT_LOCAL_ROOT = ROOT / ".local-ai"
_ALLOWED_DOWNLOAD_HOSTS = frozenset(
    {
        "huggingface.co",
        "cdn-lfs.huggingface.co",
        "cdn-lfs-us-1.huggingface.co",
        "cdn-lfs-eu-1.huggingface.co",
        "cas-bridge.xethub.hf.co",
        "transfer.xethub.hf.co",
    }
)
_CHUNK_BYTES = 4 * 1024 * 1024
_DOWNLOAD_TIMEOUT_S = 120.0


@dataclass(frozen=True)
class PinnedAssetSpec:
    family: str
    slot: str
    repo: str
    revision: str
    filename: str
    relpath: str
    max_bytes: int
    expected_bytes: int
    expected_sha256: str

    @property
    def url(self) -> str:
        return f"https://huggingface.co/{self.repo}/resolve/{self.revision}/{self.filename}"


PINNED_ASSETS: tuple[PinnedAssetSpec, ...] = (
    PinnedAssetSpec(
        family="gemma_4_e4b",
        slot="model",
        repo=GEMMA_REPO,
        revision=GEMMA_REVISION,
        filename=GEMMA_MODEL_FILENAME,
        relpath=GEMMA_MODEL_RELPATH,
        max_bytes=8 * 1024**3,
        expected_bytes=GEMMA_MODEL_BYTES,
        expected_sha256=GEMMA_MODEL_SHA256,
    ),
    PinnedAssetSpec(
        family="gemma_4_e4b",
        slot="mmproj",
        repo=GEMMA_REPO,
        revision=GEMMA_REVISION,
        filename=GEMMA_MMPROJ_FILENAME,
        relpath=GEMMA_MMPROJ_RELPATH,
        max_bytes=2 * 1024**3,
        expected_bytes=GEMMA_MMPROJ_BYTES,
        expected_sha256=GEMMA_MMPROJ_SHA256,
    ),
    PinnedAssetSpec(
        family="aadd",
        slot="checkpoint",
        repo=AADD_REPO,
        revision=AADD_REVISION,
        filename=AADD_FILENAME,
        relpath=AADD_RELPATH,
        max_bytes=1 * 1024**3,
        expected_bytes=AADD_BYTES,
        expected_sha256=AADD_SHA256,
    ),
)


class _SafeHttpsRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Enforce HTTPS-only redirects to approved HuggingFace CDN hosts."""

    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: Any,
        code: int,
        msg: str,
        headers: Any,
        newurl: str,
    ) -> urllib.request.Request | None:
        _validate_download_url(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _validate_download_url(url: str) -> None:
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme != "https":
        raise ValueError("Refusing non-HTTPS model download URL.")
    host = (parsed.hostname or "").lower()
    if host not in _ALLOWED_DOWNLOAD_HOSTS and not host.endswith(".huggingface.co"):
        raise ValueError(f"Refusing download from unapproved host {host!r}.")


def _sha256_file(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(_CHUNK_BYTES), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def _resolve_target_path(models_root: Path, relpath: str) -> Path:
    rel = Path(relpath)
    if rel.is_absolute() or ".." in rel.parts:
        raise ValueError(f"Unsafe asset relative path: {relpath!r}")
    if models_root.is_symlink():
        raise ValueError("Models root must not be a symlink.")
    current = models_root
    for part in rel.parts:
        current = current / part
        if current.is_symlink():
            raise ValueError(f"Refusing symlinked path under models root: {relpath!r}")
    resolved_root = models_root.resolve()
    resolved_target = current.resolve()
    if not resolved_target.is_relative_to(resolved_root):
        raise ValueError(f"Asset path escapes models root: {relpath!r}")
    return current


def _download_asset(spec: PinnedAssetSpec, models_root: Path) -> Path:
    _validate_download_url(spec.url)
    target = _resolve_target_path(models_root, spec.relpath)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.parent.is_symlink() or target.is_symlink():
        raise ValueError(f"Refusing symlinked download destination for {spec.filename}.")

    part_path = target.with_name(target.name + ".part")
    if part_path.is_symlink():
        raise ValueError(f"Refusing symlinked partial download file for {spec.filename}.")

    opener = urllib.request.build_opener(_SafeHttpsRedirectHandler())
    request = urllib.request.Request(
        spec.url,
        headers={"User-Agent": "hawavoclean-audio-listener-setup/1"},
    )
    total = 0
    try:
        with opener.open(request, timeout=_DOWNLOAD_TIMEOUT_S) as response:
            final_url = response.geturl()
            _validate_download_url(final_url)
            content_length = response.headers.get("Content-Length")
            if content_length is not None:
                expected_len = int(content_length)
                if expected_len <= 0 or expected_len > spec.max_bytes:
                    raise ValueError(
                        f"Remote content length for {spec.filename} is outside allowed bounds."
                    )
            fd = os.open(
                part_path,
                os.O_WRONLY | os.O_CREAT | os.O_TRUNC,
                0o600,
            )
            with os.fdopen(fd, "wb") as out_stream:
                while True:
                    chunk = response.read(_CHUNK_BYTES)
                    if not chunk:
                        break
                    total += len(chunk)
                    if total > spec.max_bytes:
                        raise ValueError(
                            f"Download for {spec.filename} exceeded maximum allowed size."
                        )
                    out_stream.write(chunk)
        if total <= 0:
            raise ValueError(f"Downloaded file {spec.filename} was empty.")
        os.replace(part_path, target)
    except Exception:
        if part_path.exists() and not part_path.is_symlink():
            part_path.unlink(missing_ok=True)
        raise
    return target


def _verify_asset_record(spec: PinnedAssetSpec, models_root: Path) -> dict[str, Any] | None:
    target = _resolve_target_path(models_root, spec.relpath)
    if not target.exists():
        return None
    st = os.lstat(target)
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
        raise ValueError(f"Asset {spec.filename} must be a regular non-symlink file.")
    if st.st_size <= 0 or st.st_size > spec.max_bytes:
        raise ValueError(f"Asset {spec.filename} has invalid byte size ({st.st_size}).")
    if st.st_size != spec.expected_bytes:
        raise ValueError(
            f"Asset {spec.filename} byte size {st.st_size} differs from pinned {spec.expected_bytes}."
        )
    digest = _sha256_file(target)
    if digest != spec.expected_sha256:
        raise ValueError(f"Asset {spec.filename} SHA-256 differs from pinned source.")
    # Re-stat after hashing to detect concurrent modification during verification.
    post_st = os.lstat(target)
    if post_st.st_size != st.st_size or post_st.st_mtime_ns != st.st_mtime_ns:
        raise ValueError(f"Asset {spec.filename} changed while being verified.")
    return {
        "filename": spec.filename,
        "relpath": spec.relpath,
        "bytes": st.st_size,
        "sha256": digest,
        "verified_mtime_ns": st.st_mtime_ns,
    }


def _find_llama_mtmd_cli(explicit: str | None = None) -> str | None:
    candidates: list[Path] = []
    if explicit:
        explicit_path = Path(explicit)
        if not explicit_path.is_absolute() or explicit_path.name != "llama-mtmd-cli":
            raise ValueError("--llama-mtmd-cli must be an absolute path to llama-mtmd-cli.")
        if not explicit_path.is_file() or not os.access(explicit_path, os.X_OK):
            raise ValueError("Provided llama-mtmd-cli path is not executable.")
        return str(explicit_path)
    which_hit = shutil.which("llama-mtmd-cli")
    if which_hit:
        candidates.append(Path(which_hit))
    candidates.extend(
        [
            Path("/opt/homebrew/bin/llama-mtmd-cli"),
            Path("/usr/local/bin/llama-mtmd-cli"),
        ]
    )
    for candidate in candidates:
        if (
            candidate.name == "llama-mtmd-cli"
            and candidate.is_file()
            and os.access(candidate, os.X_OK)
        ):
            return str(candidate)
    return None


def _write_receipt_atomic(local_root: Path, payload: dict[str, Any]) -> Path:
    local_root.mkdir(parents=True, exist_ok=True)
    receipt_path = local_root / RECEIPT_FILENAME
    if receipt_path.is_symlink():
        raise ValueError("Refusing to overwrite symlinked runtime receipt.")
    tmp_path = local_root / f".{RECEIPT_FILENAME}.tmp.{os.getpid()}"
    if tmp_path.is_symlink():
        raise ValueError("Refusing symlinked temporary receipt path.")
    encoded = (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8")
    fd = os.open(tmp_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(encoded)
        if os.name == "posix":
            os.chmod(tmp_path, 0o600)
        os.replace(tmp_path, receipt_path)
        if os.name == "posix":
            os.chmod(receipt_path, 0o600)
    except Exception:
        if tmp_path.exists() and not tmp_path.is_symlink():
            tmp_path.unlink(missing_ok=True)
        raise
    return receipt_path


def verify_and_write_receipt(
    *,
    local_root: Path = DEFAULT_LOCAL_ROOT,
    llama_mtmd_cli: str | None = None,
) -> dict[str, Any]:
    """Verify existing pinned files under ``<local_root>/models`` and write mode-0600 receipt."""
    models_root = local_root / "models"
    if not models_root.is_dir() or models_root.is_symlink():
        raise ValueError("Local models directory is missing or invalid.")

    verified: dict[tuple[str, str], dict[str, Any] | None] = {}
    for spec in PINNED_ASSETS:
        verified[(spec.family, spec.slot)] = _verify_asset_record(spec, models_root)

    gemma_model = verified[("gemma_4_e4b", "model")]
    gemma_mmproj = verified[("gemma_4_e4b", "mmproj")]
    if (gemma_model is None) != (gemma_mmproj is None):
        raise ValueError("Incomplete Gemma 4 E4B files: both model and mmproj GGUF are required.")

    gemma_entry: dict[str, Any] | None = None
    if gemma_model is not None and gemma_mmproj is not None:
        gemma_entry = {
            "repo": GEMMA_REPO,
            "revision": GEMMA_REVISION,
            "model": gemma_model,
            "mmproj": gemma_mmproj,
        }

    aadd_ckpt = verified[("aadd", "checkpoint")]
    aadd_entry: dict[str, Any] | None = None
    if aadd_ckpt is not None:
        aadd_entry = {
            "repo": AADD_REPO,
            "revision": AADD_REVISION,
            "checkpoint": aadd_ckpt,
        }

    if gemma_entry is None and aadd_entry is None:
        raise ValueError("No pinned Gemma 4 E4B or AADD model files were found to verify.")

    cli_path = _find_llama_mtmd_cli(llama_mtmd_cli)
    receipt: dict[str, Any] = {
        "version": RECEIPT_VERSION,
        "verified_at": datetime.now(UTC).isoformat(),
        "llama_mtmd_cli": cli_path,
        "gemma_4_e4b": gemma_entry,
        "aadd": aadd_entry,
    }
    _write_receipt_atomic(local_root, receipt)
    return receipt


def download_and_verify(
    *,
    local_root: Path = DEFAULT_LOCAL_ROOT,
    families: Sequence[str] = ("gemma_4_e4b", "aadd"),
    llama_mtmd_cli: str | None = None,
) -> dict[str, Any]:
    """Download pinned revisions safely over HTTPS, then verify and write receipt."""
    models_root = local_root / "models"
    models_root.mkdir(parents=True, exist_ok=True)
    selected = set(families)
    for spec in PINNED_ASSETS:
        if spec.family not in selected:
            continue
        _download_asset(spec, models_root)
    return verify_and_write_receipt(local_root=local_root, llama_mtmd_cli=llama_mtmd_cli)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--verify-only",
        action="store_true",
        help="Verify already-downloaded model files and write mode-0600 receipt.",
    )
    mode.add_argument(
        "--download",
        action="store_true",
        help="Download pinned Gemma 4 E4B and AADD revisions over HTTPS and write receipt.",
    )
    parser.add_argument(
        "--local-root",
        type=Path,
        default=DEFAULT_LOCAL_ROOT,
        help="Path to the .local-ai directory (default: <repo>/.local-ai).",
    )
    parser.add_argument(
        "--models",
        choices=("all", "gemma", "aadd"),
        default="all",
        help="Which model family to download when using --download.",
    )
    parser.add_argument(
        "--llama-mtmd-cli",
        type=str,
        default=None,
        help="Optional explicit absolute path to llama-mtmd-cli executable.",
    )
    args = parser.parse_args(argv)

    try:
        if args.verify_only:
            receipt = verify_and_write_receipt(
                local_root=args.local_root,
                llama_mtmd_cli=args.llama_mtmd_cli,
            )
        else:
            families = (
                ("gemma_4_e4b", "aadd")
                if args.models == "all"
                else ("gemma_4_e4b",)
                if args.models == "gemma"
                else ("aadd",)
            )
            receipt = download_and_verify(
                local_root=args.local_root,
                families=families,
                llama_mtmd_cli=args.llama_mtmd_cli,
            )
    except Exception as exc:
        print(
            json.dumps({"verified": False, "error": f"{type(exc).__name__}: {exc}"}),
            file=sys.stderr,
        )
        return 2

    summary = {
        "verified": True,
        "version": receipt["version"],
        "gemma_4_e4b": receipt["gemma_4_e4b"] is not None,
        "aadd": receipt["aadd"] is not None,
        "llama_mtmd_cli_found": receipt["llama_mtmd_cli"] is not None,
    }
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
