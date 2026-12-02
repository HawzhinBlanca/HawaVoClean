"""Offline unit tests for scripts/install_audioghost_runtime.py."""

from __future__ import annotations

import hashlib
import http.client
import importlib.util
import io
import json
import socket
import sys
import types
import urllib.error
import urllib.request
import urllib.response
from dataclasses import dataclass, field
from pathlib import Path
from types import TracebackType
from typing import Any, Self

import pytest

REVIEWED_NON_HELPERS = (
    "LICENSE",
    "backend/constraints.txt",
    "backend/requirements-lean.txt",
)


def _git_blob_sha1(content: bytes) -> str:
    return hashlib.sha1(b"blob " + str(len(content)).encode() + b"\0" + content).hexdigest()


class _FakeResponse:
    def __init__(self, payload: bytes) -> None:
        self._payload = payload
        self.read_sizes: list[int | None] = []

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        _exc_type: type[BaseException] | None,
        _exc_val: BaseException | None,
        _exc_tb: TracebackType | None,
    ) -> None:
        return None

    def read(self, size: int | None = None) -> bytes:
        self.read_sizes.append(size)
        if size is None or size < 0:
            return self._payload
        return self._payload[:size]


@dataclass
class InstallerFixture:
    module: types.ModuleType
    repo: Path
    local: Path
    root: Path
    environment: Path
    uv_bin: str
    current_payloads: dict[str, bytes]
    previous_payloads: dict[str, bytes]
    fetched_urls: list[str] = field(default_factory=list)
    subprocess_calls: list[tuple[list[str], dict[str, Any]]] = field(default_factory=list)

    def url_for(self, commit: str, relative: str) -> str:
        return f"{self.module.ALLOWED_RAW_PREFIX}{commit}/{relative}"

    def make_ffmpeg_dir(self, name: str = "ffmpeg-lib", *, version: int | None = 59) -> Path:
        lib_dir = self.repo / name
        lib_dir.mkdir(parents=True, exist_ok=True)
        if version is not None:
            (lib_dir / f"libavutil.{version}.dylib").write_bytes(b"fake-dylib")
        return lib_dir

    def create_existing_venv(self) -> Path:
        python_bin = self.environment / "bin/python"
        python_bin.parent.mkdir(parents=True, exist_ok=True)
        python_bin.write_text("#!/bin/sh\n")
        return python_bin

    def run_main(
        self,
        monkeypatch: pytest.MonkeyPatch,
        argv: list[str],
    ) -> None:
        monkeypatch.setattr(sys, "argv", ["install_audioghost_runtime.py", *argv])
        self.module.main()


@pytest.fixture
def installer(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> InstallerFixture:
    script = Path(__file__).resolve().parents[2] / "scripts/install_audioghost_runtime.py"
    spec = importlib.util.spec_from_file_location("_install_audioghost_runtime_test", script)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    # Guarantee no test can ever make a real network connection.
    def no_network(*_args: Any, **_kwargs: Any) -> None:
        raise AssertionError("installer unit tests must never connect to the network")

    monkeypatch.setattr(socket.socket, "connect", no_network)

    # Isolate all filesystem paths inside tmp_path.
    repo = (tmp_path / "repo").resolve()
    fake_script = repo / "scripts" / "install_audioghost_runtime.py"
    fake_script.parent.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(module, "__file__", str(fake_script))

    uv_bin = str(tmp_path / "bin/uv")
    monkeypatch.setattr(module.shutil, "which", lambda name: uv_bin if name == "uv" else None)

    helper_paths = list(module.HELPERS.keys())
    current_payloads: dict[str, bytes] = {
        rel: f"# current {rel}\n".encode() for rel in [*helper_paths, *REVIEWED_NON_HELPERS]
    }
    previous_payloads: dict[str, bytes] = {
        rel: f"# previous {rel}\n".encode() for rel in [*helper_paths, *REVIEWED_NON_HELPERS]
    }
    monkeypatch.setattr(
        module,
        "HELPERS",
        {rel: _git_blob_sha1(current_payloads[rel]) for rel in helper_paths},
    )

    local = repo / ".local-ai"
    fixture = InstallerFixture(
        module=module,
        repo=repo,
        local=local,
        root=local / "audioghost-ai",
        environment=local / "audioghost-env",
        uv_bin=uv_bin,
        current_payloads=current_payloads,
        previous_payloads=previous_payloads,
    )

    def fake_fetch(url: str) -> bytes:
        fixture.fetched_urls.append(url)
        current_prefix = f"{module.ALLOWED_RAW_PREFIX}{module.COMMIT}/"
        previous_prefix = f"{module.ALLOWED_RAW_PREFIX}{module.PREVIOUS_COMMIT}/"
        if url.startswith(current_prefix):
            rel = url.removeprefix(current_prefix)
            return fixture.current_payloads[rel]
        if url.startswith(previous_prefix):
            rel = url.removeprefix(previous_prefix)
            return fixture.previous_payloads[rel]
        raise AssertionError(f"Unexpected URL in mocked fetch: {url}")

    def fake_subprocess_run(command: list[str], **kwargs: Any) -> Any:
        fixture.subprocess_calls.append((list(command), dict(kwargs)))
        return types.SimpleNamespace(returncode=0)

    monkeypatch.setattr(module, "_fetch_reviewed_file", fake_fetch)
    monkeypatch.setattr(module.subprocess, "run", fake_subprocess_run)
    return fixture


def _load_real_module() -> types.ModuleType:
    script = Path(__file__).resolve().parents[2] / "scripts/install_audioghost_runtime.py"
    spec = importlib.util.spec_from_file_location("_install_audioghost_runtime_real", script)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# ---------------------------------------------------------------------------
# Dry-run JSON manifest output & argument validation
# ---------------------------------------------------------------------------


def test_dry_run_outputs_manifest_with_custom_python_and_valid_ffmpeg_lib(
    installer: InstallerFixture,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    ffmpeg_dir = installer.make_ffmpeg_dir(version=58)
    installer.run_main(
        monkeypatch,
        ["--python", "/opt/python/3.11/bin/python3.11", "--ffmpeg-lib", str(ffmpeg_dir)],
    )
    manifest = json.loads(capsys.readouterr().out)
    assert manifest["engine_commit"] == installer.module.COMMIT
    assert manifest["model_download"] is False
    assert manifest["license_acceptance"] is False
    assert manifest["ffmpeg_library_path"] == str(ffmpeg_dir)

    commands = manifest["commands"]
    assert len(commands) == 5
    assert commands[0] == [
        installer.uv_bin,
        "--cache-dir",
        str(installer.local / "uv-cache"),
        "venv",
        "--python",
        "/opt/python/3.11/bin/python3.11",
        str(installer.environment),
    ]
    assert any(installer.module.PERCEPTION_COMMIT in part for part in commands[3])
    assert any(installer.module.SAM_COMMIT in part for part in commands[4])
    assert not installer.fetched_urls
    assert not installer.subprocess_calls
    assert not installer.local.exists()


@pytest.mark.parametrize("version", [56, 57, 58, 59, 60])
def test_dry_run_accepts_all_supported_ffmpeg_dylib_versions(
    installer: InstallerFixture,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    version: int,
) -> None:
    ffmpeg_dir = installer.make_ffmpeg_dir(f"ffmpeg-{version}", version=version)
    installer.run_main(monkeypatch, ["--ffmpeg-lib", str(ffmpeg_dir)])
    manifest = json.loads(capsys.readouterr().out)
    assert manifest["ffmpeg_library_path"] == str(ffmpeg_dir)


@pytest.mark.parametrize(
    "case",
    ["empty_dir", "unsupported_version", "relative_path"],
)
def test_dry_run_rejects_invalid_ffmpeg_lib(
    installer: InstallerFixture,
    monkeypatch: pytest.MonkeyPatch,
    case: str,
) -> None:
    if case == "empty_dir":
        target = str(installer.make_ffmpeg_dir("empty-ffmpeg", version=None))
    elif case == "unsupported_version":
        target = str(installer.make_ffmpeg_dir("old-ffmpeg", version=55))
    else:
        rel_dir = installer.make_ffmpeg_dir("rel-ffmpeg", version=59)
        monkeypatch.chdir(installer.repo)
        target = rel_dir.name

    with pytest.raises(
        SystemExit, match="Specified directory does not contain supported FFmpeg shared libraries"
    ):
        installer.run_main(monkeypatch, ["--ffmpeg-lib", target])
    assert not installer.fetched_urls
    assert not installer.subprocess_calls


def test_main_requires_uv_on_path(
    installer: InstallerFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(installer.module.shutil, "which", lambda _name: None)
    with pytest.raises(SystemExit, match="uv must be installed first"):
        installer.run_main(monkeypatch, [])


def test_real_helper_manifest_pins_valid_git_blob_sha1_hashes() -> None:
    module = _load_real_module()
    assert len(module.HELPERS) == 4
    for rel, digest in module.HELPERS.items():
        assert rel.startswith("backend/workers/")
        assert len(digest) == 40
        assert all(ch in "0123456789abcdef" for ch in digest)


# ---------------------------------------------------------------------------
# _fetch_reviewed_file security & bounding tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_url",
    [
        "http://raw.githubusercontent.com/0x0funky/audioghost-ai/main/LICENSE",
        "https://evil.example.com/0x0funky/audioghost-ai/main/LICENSE",
        "https://raw.githubusercontent.com/otheruser/audioghost-ai/main/LICENSE",
        "file:///etc/passwd",
        "https://raw.githubusercontent.com/0x0funky/audioghost-ai/deadbeef/../secret",
        "https://raw.githubusercontent.com/0x0funky/audioghost-ai/deadbeef/backend/../../secret",
    ],
)
def test_fetch_reviewed_file_rejects_unreviewed_urls_and_path_traversal(
    monkeypatch: pytest.MonkeyPatch,
    bad_url: str,
) -> None:
    module = _load_real_module()

    def forbidden_opener(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("build_opener must not be called for rejected URLs")

    monkeypatch.setattr(urllib.request, "build_opener", forbidden_opener)
    with pytest.raises(SystemExit, match="Refusing to fetch unreviewed URL"):
        module._fetch_reviewed_file(bad_url)


def test_fetch_reviewed_file_rejects_redirects_via_no_redirect_handler(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = _load_real_module()

    def no_network(*_args: Any, **_kwargs: Any) -> None:
        raise AssertionError("network must not be contacted")

    monkeypatch.setattr(socket.socket, "connect", no_network)

    # Direct unit verification of _NoRedirectHandler.redirect_request
    handler = module._NoRedirectHandler()
    req = urllib.request.Request(f"{module.ALLOWED_RAW_PREFIX}{module.COMMIT}/LICENSE")
    assert (
        handler.redirect_request(
            req,
            io.BytesIO(b""),
            302,
            "Found",
            http.client.HTTPMessage(),
            "https://evil.example.com/payload",
        )
        is None
    )

    # End-to-end verification through _fetch_reviewed_file and OpenerDirector
    opened_urls: list[str] = []
    created_responses: list[urllib.response.addinfourl] = []

    class FakeRedirectHTTPSHandler(urllib.request.HTTPSHandler):
        def https_open(self, req: urllib.request.Request) -> Any:
            opened_urls.append(req.full_url)
            headers = http.client.HTTPMessage()
            headers["Location"] = "https://evil.example.com/redirected"
            resp = urllib.response.addinfourl(io.BytesIO(b""), headers, req.full_url, code=302)
            created_responses.append(resp)
            return self.parent.error("http", req, resp, 302, "Found", headers)

    real_build_opener = urllib.request.build_opener
    seen_handlers: list[Any] = []

    def patched_build_opener(*handlers: Any) -> urllib.request.OpenerDirector:
        seen_handlers.extend(handlers)
        return real_build_opener(FakeRedirectHTTPSHandler(), *handlers)

    monkeypatch.setattr(urllib.request, "build_opener", patched_build_opener)
    url = f"{module.ALLOWED_RAW_PREFIX}{module.COMMIT}/LICENSE"
    with pytest.raises(urllib.error.HTTPError) as exc_info:
        module._fetch_reviewed_file(url)
    try:
        assert exc_info.value.code == 302
        assert opened_urls == [url]
        assert any(isinstance(h, module._NoRedirectHandler) for h in seen_handlers)
    finally:
        exc_info.value.close()
        for resp in created_responses:
            resp.close()


def test_fetch_reviewed_file_rejects_oversized_response_and_bounds_read(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = _load_real_module()
    oversized = b"x" * (module.MAX_REVIEWED_FILE_BYTES + 128)
    fake_response = _FakeResponse(oversized)
    seen_timeouts: list[int] = []

    class FakeOpener:
        def open(self, _url: str, *, timeout: int) -> _FakeResponse:
            seen_timeouts.append(timeout)
            return fake_response

    monkeypatch.setattr(urllib.request, "build_opener", lambda *_handlers: FakeOpener())
    url = f"{module.ALLOWED_RAW_PREFIX}{module.COMMIT}/LICENSE"
    with pytest.raises(SystemExit, match="Downloaded runtime file exceeds"):
        module._fetch_reviewed_file(url)
    assert fake_response.read_sizes == [module.MAX_REVIEWED_FILE_BYTES + 1]
    assert seen_timeouts == [30]


def test_fetch_reviewed_file_accepts_valid_pinned_url_up_to_exact_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = _load_real_module()
    payload = b"a" * module.MAX_REVIEWED_FILE_BYTES
    fake_response = _FakeResponse(payload)
    seen_urls: list[str] = []

    class FakeOpener:
        def open(self, url: str, *, timeout: int) -> _FakeResponse:
            assert timeout == 30
            seen_urls.append(url)
            return fake_response

    monkeypatch.setattr(urllib.request, "build_opener", lambda *_handlers: FakeOpener())
    url = f"{module.ALLOWED_RAW_PREFIX}{module.COMMIT}/backend/workers/compat.py"
    result = module._fetch_reviewed_file(url)
    assert result == payload
    assert seen_urls == [url]
    assert fake_response.read_sizes == [module.MAX_REVIEWED_FILE_BYTES + 1]


# ---------------------------------------------------------------------------
# --install, SHA-1 helper pin, overwrite / --upgrade-reviewed, --code-only
# ---------------------------------------------------------------------------


def test_install_fresh_downloads_files_runs_subprocess_with_shell_false_and_writes_manifest(
    installer: InstallerFixture,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    ffmpeg_dir = installer.make_ffmpeg_dir(version=60)
    installer.run_main(monkeypatch, ["--install", "--ffmpeg-lib", str(ffmpeg_dir)])

    out = capsys.readouterr().out
    assert "Isolated runtime installed." in out

    # All 7 reviewed files were downloaded and written verbatim.
    assert len(installer.fetched_urls) == 7
    for rel, expected in installer.current_payloads.items():
        assert (installer.root / rel).read_bytes() == expected

    # All 5 commands executed with check=True and shell=False.
    assert len(installer.subprocess_calls) == 5
    for _cmd, kwargs in installer.subprocess_calls:
        assert kwargs["check"] is True
        assert kwargs["shell"] is False

    runtime_manifest = json.loads((installer.local / "audioghost-runtime.json").read_text())
    assert runtime_manifest == {
        "HAWAVOCLEAN_AUDIOGHOST_PYTHON": str(installer.environment / "bin/python"),
        "HAWAVOCLEAN_AUDIOGHOST_ROOT": str(installer.root),
        "commit": installer.module.COMMIT,
        "models_downloaded": False,
        "ffmpeg_library_path": str(ffmpeg_dir),
    }


def test_install_skips_venv_creation_when_environment_already_exists(
    installer: InstallerFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    installer.create_existing_venv()
    ffmpeg_dir = installer.make_ffmpeg_dir(version=59)
    installer.run_main(monkeypatch, ["--install", "--ffmpeg-lib", str(ffmpeg_dir)])

    assert len(installer.subprocess_calls) == 4
    assert all("venv" not in cmd for cmd, _kwargs in installer.subprocess_calls)
    assert all(kwargs["shell"] is False for _cmd, kwargs in installer.subprocess_calls)


def test_install_rejects_tampered_helper_git_blob_sha1(
    installer: InstallerFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tampered_rel = "backend/workers/compat.py"
    installer.current_payloads[tampered_rel] = b"# tampered helper payload\n"

    with pytest.raises(SystemExit, match="Downloaded helper does not match its reviewed identity"):
        installer.run_main(monkeypatch, ["--install"])

    assert not (installer.root / tampered_rel).exists()
    assert not installer.subprocess_calls
    assert not (installer.local / "audioghost-runtime.json").exists()


def test_install_refuses_to_overwrite_modified_runtime_file_without_upgrade_reviewed(
    installer: InstallerFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    target = installer.root / "backend/workers/compat.py"
    target.parent.mkdir(parents=True, exist_ok=True)
    original = installer.previous_payloads["backend/workers/compat.py"]
    target.write_bytes(original)

    with pytest.raises(
        SystemExit, match="Refusing to overwrite modified runtime file: backend/workers/compat.py"
    ):
        installer.run_main(monkeypatch, ["--install"])

    assert target.read_bytes() == original
    assert not installer.subprocess_calls
    assert not (installer.local / "audioghost-runtime.json").exists()


def test_install_allows_identical_existing_runtime_file_without_upgrade_reviewed(
    installer: InstallerFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    target = installer.root / "backend/workers/compat.py"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(installer.current_payloads["backend/workers/compat.py"])

    installer.run_main(monkeypatch, ["--install"])
    backup_dir = installer.local / ("audioghost-backup-" + installer.module.PREVIOUS_COMMIT[:12])
    assert not backup_dir.exists()
    assert len(installer.subprocess_calls) == 5


def test_upgrade_reviewed_backs_up_matching_previous_commit_file_and_updates(
    installer: InstallerFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rel = "backend/workers/sam_lite.py"
    target = installer.root / rel
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(installer.previous_payloads[rel])

    installer.run_main(monkeypatch, ["--install", "--upgrade-reviewed"])

    backup = installer.local / ("audioghost-backup-" + installer.module.PREVIOUS_COMMIT[:12]) / rel
    assert backup.read_bytes() == installer.previous_payloads[rel]
    assert target.read_bytes() == installer.current_payloads[rel]
    assert installer.url_for(installer.module.PREVIOUS_COMMIT, rel) in installer.fetched_urls
    assert all(kwargs["shell"] is False for _cmd, kwargs in installer.subprocess_calls)


def test_upgrade_reviewed_refuses_if_local_file_differs_from_previous_commit(
    installer: InstallerFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rel = "backend/workers/model_files.py"
    target = installer.root / rel
    target.parent.mkdir(parents=True, exist_ok=True)
    local_edit = b"# local operator modification\n"
    target.write_bytes(local_edit)

    with pytest.raises(
        SystemExit,
        match=f"Refusing to replace a locally changed runtime file: {rel}",
    ):
        installer.run_main(monkeypatch, ["--install", "--upgrade-reviewed"])

    backup = installer.local / ("audioghost-backup-" + installer.module.PREVIOUS_COMMIT[:12]) / rel
    assert target.read_bytes() == local_edit
    assert not backup.exists()
    assert not installer.subprocess_calls


def test_upgrade_reviewed_refuses_if_existing_backup_differs_from_previous_commit(
    installer: InstallerFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rel = "backend/workers/compat.py"
    target = installer.root / rel
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(installer.previous_payloads[rel])

    backup = installer.local / ("audioghost-backup-" + installer.module.PREVIOUS_COMMIT[:12]) / rel
    backup.parent.mkdir(parents=True, exist_ok=True)
    corrupted_backup = b"# divergent backup\n"
    backup.write_bytes(corrupted_backup)

    with pytest.raises(SystemExit, match="The existing runtime backup differs from its source"):
        installer.run_main(monkeypatch, ["--install", "--upgrade-reviewed"])

    assert target.read_bytes() == installer.previous_payloads[rel]
    assert backup.read_bytes() == corrupted_backup
    assert not installer.subprocess_calls


def test_upgrade_reviewed_accepts_identical_existing_backup(
    installer: InstallerFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rel = "backend/workers/compat.py"
    target = installer.root / rel
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(installer.previous_payloads[rel])

    backup = installer.local / ("audioghost-backup-" + installer.module.PREVIOUS_COMMIT[:12]) / rel
    backup.parent.mkdir(parents=True, exist_ok=True)
    backup.write_bytes(installer.previous_payloads[rel])

    installer.run_main(monkeypatch, ["--install", "--upgrade-reviewed"])
    assert target.read_bytes() == installer.current_payloads[rel]
    assert backup.read_bytes() == installer.previous_payloads[rel]


def test_code_only_fails_closed_when_isolated_venv_python_is_missing(
    installer: InstallerFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with pytest.raises(SystemExit, match="Code-only update requires the existing isolated runtime"):
        installer.run_main(monkeypatch, ["--install", "--code-only"])

    assert not installer.fetched_urls
    assert not installer.subprocess_calls
    assert not (installer.local / "audioghost-runtime.json").exists()


def test_code_only_updates_reviewed_files_and_skips_all_pip_commands(
    installer: InstallerFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    installer.create_existing_venv()
    installer.run_main(monkeypatch, ["--install", "--code-only"])

    assert len(installer.fetched_urls) == 7
    for rel, expected in installer.current_payloads.items():
        assert (installer.root / rel).read_bytes() == expected
    assert installer.subprocess_calls == []

    runtime_manifest = json.loads((installer.local / "audioghost-runtime.json").read_text())
    assert runtime_manifest["HAWAVOCLEAN_AUDIOGHOST_PYTHON"] == str(
        installer.environment / "bin/python"
    )
    assert runtime_manifest["commit"] == installer.module.COMMIT
    assert runtime_manifest["models_downloaded"] is False
