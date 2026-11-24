"""Bounded Supabase prototype worker. No public engine endpoint or cloud inference."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import signal
import subprocess
import sys
import tempfile
import time
from contextlib import ExitStack, suppress
from pathlib import Path
from typing import Any, cast
from uuid import UUID

import httpx
import numpy as np
import soundfile as sf

MAX_BYTES = 20 * 1024 * 1024
MAX_SECONDS = 120
MAX_GENERATED_BYTES = 64 * 1024 * 1024
MAX_JOB_BYTES = 160 * 1024 * 1024
MAX_SCRATCH_BYTES = 512 * 1024 * 1024
MAX_WORKER_RSS_KIB = 8 * 1024 * 1024
AUTO_PHASES = frozenset(
    {"analyzing", "comparing", "processing", "balancing", "checking", "publishing"}
)


def command(source: Path, output: Path, instruction: str) -> tuple[list[str], str]:
    # Dependency-free local planner avoids loading an LLM alongside a render.
    os.environ["HAWAVOCLEAN_CHAT_PROVIDER"] = "rules"
    os.environ["OLLAMA_NO_CLOUD"] = "1"
    from hawavoclean.assistant import AudioPlanRequest, plan_audio

    # The general planner treats "keep voice" as extraction. In this bounded
    # cleanup grammar, an explicit "keep the voice natural" qualifier means
    # gentle cleanup, never a new separation operation. Match the whole request
    # so additional targets, regions and operations retain their normal checks.
    cleanup = re.fullmatch(
        r"\s*(?:please\s+)?(?P<verb>clean|reduce|remove)\s+(?:the\s+)?"
        r"(?:background\s+)?(?:noise|hiss)(?:\s+(?P<gentle>gently|lightly))?"
        r"(?P<natural>\s+(?:and\s+keep|while\s+keeping)\s+(?:the\s+)?voice\s+natural)?"
        r"[.!]?\s*",
        instruction,
        re.IGNORECASE,
    )
    if cleanup and (cleanup["verb"].lower() == "reduce" or cleanup["natural"]):
        instruction = (
            "Clean noise gently" if cleanup["gentle"] or cleanup["natural"] else "Clean noise"
        )
    plan = plan_audio(AudioPlanRequest(message=instruction, allow_cloud_text=False))
    if plan.operation != "clean" or plan.needs_clarification:
        raise ValueError(plan.explanation)
    if plan.cleanup_profile not in ("production", "studio") or any(
        getattr(plan, key) is not None
        for key in (
            "time_range",
            "hpf_enabled",
            "hpf_cutoff_hz",
            "pro_repair",
            "ambience_floor_db",
            "delivery_preset",
            "stereo_mode",
        )
    ):
        raise ValueError("This prototype supports basic noise cleanup and strength only.")
    return [
        sys.executable,
        "-m",
        "hawavoclean.cli",
        "process",
        str(source),
        "--output",
        str(output),
        "--mode",
        "natural",
        "--profile",
        plan.cleanup_profile,
        "--strength",
        str(plan.strength),
    ], plan.explanation


def validate_source(path: Path) -> None:
    if path.stat().st_size > MAX_BYTES:
        raise ValueError("Recording exceeds the 20 MiB prototype limit.")
    info = sf.info(path)
    if info.format != "WAV" or info.channels not in (1, 2) or not 8000 <= info.samplerate <= 48000:
        raise ValueError("Use a mono or stereo WAV recording at 8–48 kHz.")
    if not 0 < info.frames / info.samplerate <= MAX_SECONDS:
        raise ValueError("Use a recording up to two minutes long.")


def sanitize_summary(summary: dict[str, Any]) -> dict[str, Any]:
    allowed = {
        "version",
        "outcome",
        "policyRevision",
        "policy_revision",
        "selectedCandidate",
        "declinedCandidates",
        "findings",
        "treatments",
        "reconstruction",
        "checks",
        "limitations",
        "listen_match",
        "metrics",
        "provenance",
        "selector_maturity",
        "reconstruction_applied",
        "policy",
        "selected_candidate",
        "declined_candidates",
        "measurements",
        "analysis",
        "runtime",
    }

    def clean(value: object, depth: int = 0) -> object:
        if depth > 8:
            return "Details omitted"
        if isinstance(value, dict):
            return {
                str(key)[:80]: clean(item, depth + 1)
                for key, item in list(value.items())[:40]
                if not any(
                    word in str(key).lower()
                    for word in ("token", "password", "secret", "file_path", "traceback")
                )
            }
        if isinstance(value, list):
            return [clean(item, depth + 1) for item in value[:30]]
        if isinstance(value, str):
            return (
                "Private diagnostic omitted"
                if any(part in value for part in ("/Users/", "/private/", "/tmp/", "sk-proj-"))
                else value[:1000]
            )
        if isinstance(value, float) and not np.isfinite(value):
            return None
        return value if value is None or isinstance(value, (bool, int, float)) else str(value)[:120]

    return {key: clean(value) for key, value in summary.items() if key in allowed}


def file_digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_bounded_json(path: Path, limit: int) -> dict[str, Any]:
    if path.is_symlink() or not path.is_file() or path.stat().st_size > limit:
        raise ValueError("Invalid bounded result metadata.")
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise ValueError("Invalid result metadata.")
    return value


def scratch_bytes(directory: Path) -> int:
    total = 0
    for path in directory.rglob("*"):
        if path.is_symlink():
            raise ValueError("Invalid processing artifact.")
        if path.is_file():
            total += path.stat().st_size
    return total


def process_tree_rss_kib(pid: int) -> int:
    result = subprocess.run(
        ["ps", "-axo", "pid=,ppid=,rss="], capture_output=True, text=True, timeout=3, check=True
    )
    rows = [
        tuple(map(int, line.split()))
        for line in result.stdout.splitlines()
        if len(line.split()) == 3
    ]
    selected = {pid}
    for _ in range(16):
        added = {child for child, parent, _ in rows if parent in selected}
        if added <= selected:
            break
        selected |= added
    return sum(rss for child, _, rss in rows if child in selected)


def terminate_group(process: subprocess.Popen[bytes]) -> None:
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        process.wait(timeout=5)
        return
    with suppress(subprocess.TimeoutExpired):
        process.wait(timeout=5)
    # Waiting for the leader alone does not reap a renderer descendant that
    # ignored TERM. The private session belongs exclusively to this job.
    with suppress(ProcessLookupError):
        os.killpg(process.pid, signal.SIGKILL)
    process.wait(timeout=5)


def verify_generated_audio(path: Path) -> dict[str, int]:
    if (
        path.is_symlink()
        or not path.is_file()
        or not 0 < path.stat().st_size <= MAX_GENERATED_BYTES
    ):
        raise ValueError("Result exceeds its allowed size.")
    info = sf.info(path)
    if (
        info.format != "WAV"
        or info.channels not in (1, 2)
        or not 8000 <= info.samplerate <= 48000
        or not 0 < info.frames <= MAX_SECONDS * info.samplerate
    ):
        raise ValueError("Invalid generated audio format.")
    with sf.SoundFile(path) as stream:
        for block in stream.blocks(blocksize=65536, dtype="float32", always_2d=True):
            if not np.isfinite(block).all():
                raise ValueError("Result contains invalid samples.")
    return {"sample_rate": info.samplerate, "frames": info.frames, "channels": info.channels}


class Worker:
    def __init__(self, url: str, key: str, worker_token: str) -> None:
        if not url.startswith("https://") or not url.endswith(".supabase.co"):
            raise ValueError("Use the exact HTTPS Supabase project origin.")
        self._capability_snapshot: dict[str, Any] | None = None
        self._capability_published_at = 0.0
        self.client = httpx.Client(
            base_url=url,
            timeout=30,
            follow_redirects=False,
            headers={
                "apikey": key,
                "Authorization": f"Bearer {key}",
                "x-hawa-audio-worker": worker_token,
            },
        )

    def rpc(self, name: str, payload: dict[str, Any]) -> object:
        r = self.client.post("/rest/v1/rpc/audio_prototype_" + name, json=payload)
        r.raise_for_status()
        return r.json() if r.content else None

    def auto_rpc(self, name: str, payload: dict[str, Any]) -> object:
        response = self.client.post("/rest/v1/rpc/audio_auto_" + name, json=payload, timeout=5)
        response.raise_for_status()
        return response.json() if response.content else None

    def active(self, job: dict[str, Any], phase: str = "analyzing") -> bool:
        if job.get("request_version", 1) == 2:
            if (
                self._capability_snapshot is not None
                and time.monotonic() - self._capability_published_at >= 30
            ):
                self.auto_rpc("publish_capabilities", {"snapshot": self._capability_snapshot})
                self._capability_published_at = time.monotonic()
            return (
                self.auto_rpc(
                    "heartbeat", {"job_id": job["id"], "attempt_id": job["attempt"], "phase": phase}
                )
                is True
            )
        return self.rpc("heartbeat", {"job_id": job["id"], "attempt_id": job["attempt"]}) is True

    def publish_capabilities(self) -> None:
        from hawavoclean.auto_clean import runtime_capabilities

        runtime = runtime_capabilities()
        snapshot: dict[str, Any] = {"version": 1, "cloud_ai": False}
        for kind in ("auto", "reconstruction"):
            capability = runtime[kind]
            snapshot[kind] = {
                "available": capability.get("available") is True,
                "reason": str(capability.get("reason", ""))[:500],
            }
        self.auto_rpc("publish_capabilities", {"snapshot": snapshot})
        self._capability_snapshot = snapshot
        self._capability_published_at = time.monotonic()

    def cleanup_expired(self) -> None:
        rows = self.auto_rpc("cleanup_candidates", {"limit_count": 32})
        if not isinstance(rows, list):
            return
        groups: dict[str, list[str]] = {}
        for row in rows:
            bucket, name = row.get("bucket_id"), row.get("name")
            if bucket not in ("audio-prototype", "audio-generated") or not isinstance(name, str):
                raise ValueError("Invalid cleanup artifact")
            parts = name.split("/")
            if len(parts) not in (3, 4) or parts[-1] not in (
                "input.wav",
                "output.wav",
                "reference.wav",
                "result.wav",
            ):
                raise ValueError("Invalid cleanup path")
            for part in parts[:-1]:
                UUID(part)
            groups.setdefault(bucket, []).append(name)
        for bucket, names in groups.items():
            response = self.client.request(
                "DELETE", "/storage/v1/object/" + bucket, json={"prefixes": names}
            )
            response.raise_for_status()
        self.auto_rpc("purge_expired", {"limit_count": 32})

    def auto_command(
        self, source: Path, directory: Path, options: dict[str, Any], remaining: float
    ) -> list[str]:
        delivery = options.get("delivery", "natural")
        if delivery not in ("natural", "podcast"):
            raise ValueError("Choose Natural or Podcast delivery.")
        reconstruction = options.get("reconstruction", {})
        allow = reconstruction.get("allow") is True
        if allow and reconstruction.get("consent_version") != "voice-reconstruction-v1":
            raise ValueError("Reconstruction requires consent for this recording.")
        args = [
            sys.executable,
            "-m",
            "hawavoclean.auto_clean",
            "--source",
            str(source),
            "--output-directory",
            str(directory),
            "--delivery",
            delivery,
            "--timeout-seconds",
            str(max(1, int(remaining))),
        ]
        if options.get("mode") == "manual":
            if allow:
                raise ValueError(
                    "Reconstruction is available only through its explicit automatic option."
                )
            instruction = options.get("instruction")
            if not isinstance(instruction, str) or not 1 <= len(instruction.strip()) <= 2000:
                raise ValueError("Describe a supported cleanup request.")
            args += ["--manual-instruction", instruction]
        elif options.get("mode") != "auto":
            raise ValueError("Choose automatic or manual cleanup.")
        if allow:
            args.append("--allow-reconstruction")
        return args

    def run_auto_job(self, job: dict[str, Any]) -> bool:
        owner, job_id, attempt = (str(UUID(job[key])) for key in ("owner_id", "id", "attempt"))
        prefix = f"{owner}/{job_id}"
        summary: dict[str, Any]
        manifest: dict[str, Any]
        succeeded, message, summary, manifest = (
            False,
            "Processing failed. The original is preserved.",
            {},
            {},
        )
        process: subprocess.Popen[bytes] | None = None
        deadline = time.monotonic() + 300
        try:
            options = job.get("options")
            if not isinstance(options, dict) or options.get("version") != 1:
                raise ValueError("This audio request version is unavailable.")
            expected_policy = (
                "speech-preserve-v1" if options.get("mode") == "auto" else "manual-clean-v1"
            )
            if job.get("policy_revision") != expected_policy:
                raise ValueError("This audio policy is unavailable.")
            with (
                tempfile.TemporaryDirectory(prefix="hawa-web-") as scratch,
                ExitStack() as child_cleanup,
            ):
                directory = Path(scratch)
                source = directory / "input.wav"
                if not self.active(job):
                    raise ValueError("Cancelled or access revoked.")
                with self.client.stream(
                    "GET",
                    "/storage/v1/object/authenticated/audio-prototype/" + prefix + "/input.wav",
                    timeout=15,
                ) as response:
                    response.raise_for_status()
                    size = 0
                    with source.open("xb") as output:
                        for block in response.iter_bytes(65536):
                            size += len(block)
                            if size > MAX_BYTES or time.monotonic() >= deadline:
                                raise ValueError(
                                    "Recording exceeds the upload or processing limit."
                                )
                            output.write(block)
                if not size:
                    raise ValueError("Choose a non-empty recording.")
                output_directory = directory / "result"
                output_directory.mkdir()
                env = {
                    key: value
                    for key, value in os.environ.items()
                    if not key.startswith("GIT_CONFIG_")
                    and not any(
                        word in key.upper()
                        for word in ("KEY", "TOKEN", "SECRET", "PASSWORD", "SUPABASE")
                    )
                }
                env.update(
                    OLLAMA_NO_CLOUD="1",
                    HF_HUB_OFFLINE="1",
                    TRANSFORMERS_OFFLINE="1",
                    HAWAVOCLEAN_CHAT_PROVIDER="rules",
                    HAWAVOCLEAN_WORK_DIR=str(directory / "work"),
                    HAWAVOCLEAN_STATE_DIR=str(directory / "state"),
                )
                process = subprocess.Popen(
                    self.auto_command(
                        source, output_directory, options, deadline - time.monotonic()
                    ),
                    env=env,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    start_new_session=True,
                )
                # Reap the render before deleting its working files, including
                # cancellation and resource-limit exits from this scope.
                child_cleanup.callback(terminate_group, process)
                phase = "analyzing"
                while process.poll() is None:
                    if time.monotonic() >= deadline:
                        raise ValueError(
                            "Processing time limit reached. Your original is preserved."
                        )
                    progress = output_directory / "phase.json"
                    if (
                        progress.is_file()
                        and not progress.is_symlink()
                        and progress.stat().st_size <= 4096
                    ):
                        try:
                            proposed = json.loads(progress.read_text()).get("phase")
                            if proposed in AUTO_PHASES:
                                phase = proposed
                        except (ValueError, OSError):
                            pass
                    if not self.active(job, phase):
                        raise ValueError("Cancelled or access revoked.")
                    if (
                        scratch_bytes(directory) > MAX_SCRATCH_BYTES
                        or process_tree_rss_kib(process.pid) > MAX_WORKER_RSS_KIB
                    ):
                        raise ValueError(
                            "The private processor reached its resource limit. Your original is preserved."
                        )
                    time.sleep(0.5)
                if scratch_bytes(directory) > MAX_SCRATCH_BYTES:
                    raise ValueError("Processing scratch limit reached.")
                if process.returncode != 0:
                    raise ValueError(
                        "No safe automatic result could be completed. Your original is preserved; try a gentler manual request."
                    )
                child_manifest = load_bounded_json(output_directory / "manifest.json", 8192)
                summary = load_bounded_json(output_directory / "summary.json", 65536)
                if summary.get("policy_revision") != expected_policy:
                    raise ValueError("The result policy does not match this request.")
                outcome = child_manifest.get("outcome")
                if child_manifest.get("version") != 1 or outcome not in (
                    "processed",
                    "preserved_original",
                ):
                    raise ValueError("Invalid processing result.")
                applied = child_manifest.get("reconstruction_applied")
                if not isinstance(applied, bool) or (
                    applied and options.get("reconstruction", {}).get("allow") is not True
                ):
                    raise ValueError("Unexpected reconstruction result.")
                reference_name, result_name = (
                    child_manifest.get("reference"),
                    child_manifest.get("result"),
                )
                if reference_name != "reference.wav" or result_name not in (
                    "reference.wav",
                    "result.wav",
                ):
                    raise ValueError("Invalid result artifact.")
                if outcome == "preserved_original" and result_name != reference_name:
                    raise ValueError("Original preservation could not be verified.")
                if (outcome == "processed" and result_name == reference_name) or (
                    outcome == "preserved_original" and applied
                ):
                    raise ValueError("Result outcome does not match its artifacts.")
                audio_info = None
                artifacts: dict[str, dict[str, Any]] = {}
                total = size
                for name in dict.fromkeys((reference_name, result_name)):
                    path = output_directory / name
                    info = verify_generated_audio(path)
                    if audio_info is None:
                        audio_info = info
                    elif info != audio_info:
                        raise ValueError("Output timeline mismatch.")
                    total += path.stat().st_size
                    artifacts[name] = {
                        "path": f"{prefix}/{attempt}/{name}",
                        "bytes": path.stat().st_size,
                        "sha256": file_digest(path),
                    }
                if total > MAX_JOB_BYTES or audio_info != {
                    key: child_manifest.get(key) for key in ("sample_rate", "frames", "channels")
                }:
                    raise ValueError("Output manifest mismatch.")
                if outcome == "processed":
                    from hawavoclean.finishing.loudness import measure_loudness_and_peaks

                    delivered, rate = sf.read(
                        output_directory / result_name, dtype="float32", always_2d=True
                    )
                    measured = measure_loudness_and_peaks(delivered.T, rate)
                    if measured.true_peak_dbtp > -1.0 + 0.000001:
                        raise ValueError("The final result exceeds its peak limit.")
                    del delivered
                summary = sanitize_summary(summary)
                summary.update(version=1, outcome=outcome, reconstruction_applied=applied)
                if len(json.dumps(summary).encode()) > 65536:
                    raise ValueError("Result summary exceeds its limit.")
                manifest = {
                    "version": 1,
                    "outcome": outcome,
                    "reference": artifacts[reference_name],
                    "result": artifacts[result_name],
                    "audio": audio_info,
                    "reconstruction_applied": applied,
                    "source_sha256": file_digest(source),
                }
                for name, artifact in artifacts.items():
                    if time.monotonic() >= deadline or not self.active(job, "publishing"):
                        raise ValueError("Cancelled, expired, or processing time limit reached.")
                    with (output_directory / name).open("rb") as data:
                        response = self.client.post(
                            "/storage/v1/object/audio-generated/" + artifact["path"],
                            content=data,
                            headers={"Content-Type": "audio/wav"},
                            timeout=min(15, max(1, deadline - time.monotonic())),
                        )
                        response.raise_for_status()
                if not self.active(job, "publishing"):
                    raise ValueError("Cancelled or access revoked.")
                succeeded = True
                message = (
                    "Original preserved: no safe improvement was established."
                    if outcome == "preserved_original"
                    else "Your recording is ready. Compare the result before downloading."
                )
        except ValueError as exc:
            message = str(exc)[:700]
        except Exception as exc:
            print(f"audio_auto_failed:{type(exc).__name__}", file=sys.stderr)
            message = "Processing interrupted. Your original is preserved; please retry or ask the operator to check this job."
        finally:
            if process is not None and process.poll() is None:
                terminate_group(process)
            self.auto_rpc(
                "finish",
                {
                    "job_id": job_id,
                    "attempt_id": attempt,
                    "succeeded": succeeded,
                    "safe_message": message,
                    "summary": summary if succeeded else {},
                    "manifest": manifest if succeeded else {},
                },
            )
        return True

    def run_one(self) -> bool:
        rows = cast(list[dict[str, Any]] | None, self.rpc("claim", {}))
        if not rows:
            return False
        job = rows[0]
        if job.get("request_version", 1) == 2:
            return self.run_auto_job(job)
        # Validate IDs before constructing any object route or filesystem reference.
        prefix = f"{UUID(job['owner_id'])}/{UUID(job['id'])}"
        UUID(job["attempt"])
        succeeded, message = False, "Processing failed. The original is preserved."
        process: subprocess.Popen[bytes] | None = None
        try:
            with tempfile.TemporaryDirectory(prefix="hawa-web-") as scratch:
                source, output = Path(scratch) / "input.wav", Path(scratch) / "output.wav"
                with self.client.stream(
                    "GET",
                    "/storage/v1/object/authenticated/audio-prototype/" + prefix + "/input.wav",
                ) as response:
                    response.raise_for_status()
                    size = 0
                    with source.open("wb") as f:
                        for block in response.iter_bytes(65536):
                            size += len(block)
                            if size > MAX_BYTES:
                                raise ValueError("Recording exceeds the 20 MiB prototype limit.")
                            f.write(block)
                validate_source(source)
                args, explanation = command(source, output, job["instruction"])
                env = {
                    k: v
                    for k, v in os.environ.items()
                    if not k.startswith("GIT_CONFIG_")
                    and not any(
                        s in k.upper() for s in ("KEY", "TOKEN", "SECRET", "PASSWORD", "SUPABASE")
                    )
                }
                env.update(
                    OLLAMA_NO_CLOUD="1",
                    HF_HUB_OFFLINE="1",
                    TRANSFORMERS_OFFLINE="1",
                    HAWAVOCLEAN_CHAT_PROVIDER="rules",
                    HAWAVOCLEAN_WORK_DIR=str(Path(scratch) / "work"),
                    HAWAVOCLEAN_STATE_DIR=str(Path(scratch) / "state"),
                )
                if not self.active(job):
                    raise ValueError("Cancelled or access revoked.")
                process = subprocess.Popen(
                    args, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
                )
                deadline = time.monotonic() + 300
                while process.poll() is None:
                    if time.monotonic() > deadline or not self.active(job):
                        raise ValueError(
                            "Cancelled, access revoked, or processing time limit reached."
                        )
                    time.sleep(1)
                if process.returncode != 0 or not output.exists():
                    raise RuntimeError("Engine failed")
                subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "hawavoclean.cli",
                        "verify",
                        str(output),
                        "--report",
                        str(output.with_suffix(".hawavoclean.json")),
                    ],
                    env=env,
                    check=True,
                    timeout=30,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                original_info, result_info = sf.info(source), sf.info(output)
                if (original_info.frames, original_info.samplerate, original_info.channels) != (
                    result_info.frames,
                    result_info.samplerate,
                    result_info.channels,
                ):
                    raise RuntimeError("Output timeline mismatch")
                if output.stat().st_size > MAX_BYTES:
                    raise ValueError("Result exceeds the prototype download limit.")
                if not self.active(job):
                    raise ValueError("Cancelled or access revoked.")
                # Immutable path; no upsert. Uncertain upload never triggers another render.
                with output.open("rb") as f:
                    r = self.client.post(
                        "/storage/v1/object/audio-prototype/" + prefix + "/output.wav",
                        content=f,
                        headers={"Content-Type": "audio/wav"},
                    )
                    r.raise_for_status()
                succeeded, message = True, explanation
        except ValueError as exc:
            message = str(exc)
        except Exception as exc:
            print(f"audio_job_failed:{type(exc).__name__}", file=sys.stderr)
            # Never copy raw HTTP/provider/filesystem errors into customer-visible state.
            message = "Processing interrupted. The original is preserved; ask the operator to check this job."
        finally:
            if process is not None and process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
            self.rpc(
                "finish",
                {
                    "job_id": job["id"],
                    "attempt_id": job["attempt"],
                    "succeeded": succeeded,
                    "safe_message": message,
                },
            )
        return True


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()
    config_path = Path(os.environ["HAWA_AUDIO_WORKER_CONFIG"])
    if config_path.stat().st_mode & 0o077:
        raise ValueError("Worker configuration must be private (mode 600).")
    config = json.loads(config_path.read_text())
    worker = Worker(config["url"], config["publishable_key"], config["worker_token"])
    next_maintenance = 0.0
    while True:
        if time.monotonic() >= next_maintenance:
            try:
                worker.publish_capabilities()
                worker.cleanup_expired()
            except Exception as exc:
                print(f"audio_maintenance_unavailable:{type(exc).__name__}", file=sys.stderr)
            next_maintenance = time.monotonic() + 30
        worker.run_one()
        if args.once:
            return
        time.sleep(3)


if __name__ == "__main__":
    main()
