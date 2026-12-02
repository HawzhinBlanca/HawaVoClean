"""Command-line interface for HawaVoClean 3.3."""

import argparse
import atexit
import contextlib
import json
import math
import os
import queue
import subprocess
import sys
import tempfile
import threading
import time
import tomllib
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal, NoReturn

import numpy as np
import scipy
import soundfile as sf

from hawavoclean import __version__
from hawavoclean.audio.delivery import DELIVERY_PRESETS, DeliveryPreset
from hawavoclean.audio.probe import probe_audio
from hawavoclean.config import load_config
from hawavoclean.enhancement.factory import CORE_REGISTRY
from hawavoclean.errors import (
    ExitCode,
    HawaVoCleanError,
    InvalidUserInputError,
    PreflightError,
    PublicationError,
)
from hawavoclean.finishing.loudness import measure_loudness_and_peaks
from hawavoclean.guard.calibration import load_calibration_artifact
from hawavoclean.hashing import hash_file, hash_json_canonical
from hawavoclean.logging import get_logger, setup_logging
from hawavoclean.multipass import MAX_PASSES, run_multipass
from hawavoclean.paths import (
    ffmpeg_bin_path,
    ffprobe_bin_path,
    models_dir,
    profile_config_path,
)
from hawavoclean.paths import profiles_root as paths_profiles_root
from hawavoclean.pipeline import run_pipeline
from hawavoclean.process_supervisor import ProcessSupervisor
from hawavoclean.progress import ProgressEvent
from hawavoclean.publication import (
    public_output_path,
    publication_paths,
    resolve_committed_publication,
)
from hawavoclean.record_bundle import (
    ProcessingRecord,
    RecordTrustedKey,
    RecordTrustStore,
    create_processing_record,
    sign_processing_record,
    verify_processing_record,
)
from hawavoclean.report.writer import load_json_report
from hawavoclean.watchdog import child_env, install_parent_death_watchdog

logger = get_logger("cli")

#: Profiles reachable from the command line, in the order they are offered.
#: Each name is a TOML in ``hawavoclean/resources/configs/``; ``doctor``
#: validates every one of them, so adding a file here without adding the
#: config (or vice versa) fails preflight rather than at run time.
PROFILE_CHOICES: tuple[str, ...] = (
    "production",
    "studio",
    "studio_pro",
    "dereverb",
    "lowband",
    "development",
)


def exit_with_code(code: ExitCode | int, message: str | None = None) -> NoReturn:
    """Print message and terminate process with standard exit code."""
    if message:
        if int(code) != ExitCode.SUCCESS:
            sys.stderr.write(f"ERROR: {message}\n")
        else:
            sys.stdout.write(f"{message}\n")
    sys.exit(int(code))


def cmd_doctor(_args: argparse.Namespace) -> int:
    """Run full diagnostic environment preflight checks."""
    print("================================================================================")
    print("                     HAWAVOCLEAN - SYSTEM DOCTOR                         ")
    print("================================================================================")

    all_passed = True

    # 1. Python runtime and numeric stack
    py_ver = sys.version.split()[0]
    print(f"[OK] Python version: {py_ver}")
    print(
        f"[OK] Numeric stack: numpy {np.__version__}, scipy {scipy.__version__}, "
        f"soundfile {sf.__version__}"
    )

    # 2. FFmpeg and FFprobe binaries
    ffmpeg_path = ffmpeg_bin_path()
    ffprobe_path = ffprobe_bin_path()
    if ffmpeg_path:
        print(f"[OK] FFmpeg found: {ffmpeg_path}")
    else:
        print("[WARN] FFmpeg binary not found in PATH; falling back to soundfile.")

    if ffprobe_path:
        print(f"[OK] FFprobe found: {ffprobe_path}")
    else:
        print("[WARN] FFprobe binary not found in PATH; falling back to soundfile.")

    # 3. Configuration files (packaged resources, CWD-independent). Every
    # profile the CLI offers must load, or `--profile <name>` would fail
    # after the user has already committed to a run.
    for profile in PROFILE_CHOICES:
        cfg_path = profile_config_path(profile)
        if not cfg_path.exists():
            print(f"[FAIL] {profile} config missing: {cfg_path}")
            all_passed = False
            continue
        try:
            load_config(cfg_path, is_production=profile != "development")
            print(f"[OK] Profile config valid: {profile} ({cfg_path.name})")
        except Exception as e:
            print(f"[FAIL] {profile} config invalid: {e}")
            all_passed = False

    # 4. Guard calibration artifact — including integrity recompute
    calib_file = models_dir() / "guard-calibration.json"
    if calib_file.exists():
        try:
            data = load_calibration_artifact(calib_file)
            expected_id = hash_json_canonical(data["thresholds"])
            if data["calibration_id"] != expected_id:
                print(
                    f"[FAIL] Guard calibration integrity: calibration_id does not "
                    f"recompute from thresholds ({calib_file})"
                )
                all_passed = False
            else:
                print(
                    f"[OK] Guard calibration valid: {calib_file} "
                    f"(ID: {data['calibration_id'][:12]}...)"
                )
        except Exception as e:
            print(f"[FAIL] Guard calibration invalid: {e}")
            all_passed = False
    else:
        print(f"[FAIL] Guard calibration missing: {calib_file}")
        all_passed = False

    # 5. Core locks — params hash must match each implemented core
    for core_id, registration in CORE_REGISTRY.items():
        lock_file = models_dir() / registration.lock_filename
        if lock_file.exists():
            try:
                with open(lock_file, "rb") as f:
                    lock = tomllib.load(f)
                if lock.get("params_hash") != registration.implementation_params_hash():
                    print(f"[FAIL] {core_id}: lock params_hash does not match implementation.")
                    all_passed = False
                else:
                    print(f"[OK] Core lock verified: {core_id} ({lock_file.name})")
            except Exception as e:
                print(f"[FAIL] {core_id}: core lock unreadable: {e}")
                all_passed = False
        else:
            print(f"[FAIL] {core_id}: core lock missing: {lock_file}")
            all_passed = False

    # 6. Production capabilities status (Quarantine boundaries)
    print(
        "[OK] Core lock inspection complete. Live route readiness is reported by "
        "/api/v1/capabilities; source/enrolled Restore requires qualified signed packs."
    )

    print("================================================================================")
    if all_passed:
        print("Doctor status: ALL CHECKS PASSED. Ready for processing.")
        return int(ExitCode.SUCCESS)
    print("Doctor status: PREFLIGHT FAILED. Address errors above before processing.")
    return int(ExitCode.PREFLIGHT_FAILURE)


def _repo_root() -> Path:
    """Repository root for source checkouts, independent of the caller's CWD."""
    return Path(__file__).resolve().parents[2]


def cmd_restore_doctor(_args: argparse.Namespace) -> int:
    """Run full preflight diagnostics for HawaRestore-KD spectral restoration."""
    print("================================================================================")
    print("                HAWAVOCLEAN - SPECTRAL RESTORATION DOCTOR (v2.1)                ")
    print("================================================================================")
    print(
        "[BLOCKED] Production capability: Restore is NOT production qualified (blocked).\n"
        "          Loose checkpoint and profiles are quarantined for research evaluation only."
    )

    all_passed = True

    # 1. Upstream research checkout — informational, never a gate.
    #
    # vendors/universr is an upstream clone carrying its own .git, so it is not
    # tracked here. Nothing in restore mode imports it: HawaRestoreKD is
    # self-contained, and UniverSRBaseline is a research-only comparison
    # baseline used by the benchmark. Failing preflight on its absence would
    # make every fresh clone — including every CI checkout — report a broken
    # restore installation that is in fact complete.
    pinned_commit = "26dc21c44e11f9f19e823f02b0d4641dd5ea5af2"
    vendor_dir = _repo_root() / "vendors" / "universr"
    if not vendor_dir.is_dir():
        print(
            f"[INFO] Upstream UniverSR checkout absent ({vendor_dir}); not required for restore "
            f"mode, only for the research benchmark baseline."
        )
    elif not (vendor_dir / "LICENSE").exists():
        print(f"[WARN] Upstream UniverSR checkout has no LICENSE file: {vendor_dir}")
    else:
        print(f"[OK] Upstream research baseline present: UniverSR ({pinned_commit[:8]}..., MIT)")

    # 2. 10 Speaker Profiles validation
    from hawavoclean.restoration.profiles import validate_all_profiles

    # Resolved through paths.profiles_root(), never the working directory: the
    # doctor must report on the profiles the pipeline would actually load.
    profiles_root = paths_profiles_root()
    if not profiles_root.exists():
        print(f"[FAIL] Profiles root directory missing: {profiles_root}")
        all_passed = False
    else:
        try:
            profs = validate_all_profiles(profiles_root=profiles_root)
            for spk_id, prof in profs.items():
                print(
                    f"[OK] Profile verified: {spk_id} ({prof.display_name}) "
                    f"[median F0: {prof.f0_statistics.median_hz:.1f} Hz, hash: {prof.profile_embedding_sha256[:8]}...]"
                )
        except Exception as e:
            print(f"[FAIL] Profile validation failed: {e}")
            all_passed = False

    # 3. 48 kHz Processing path & F0 Extractor
    from hawavoclean.restoration.f0 import F0Extractor

    try:
        f0_ext = F0Extractor(sample_rate=48000)
        synth_sig = np.sin(2 * np.pi * 150.0 * np.linspace(0, 1, 48000, endpoint=False)).astype(
            np.float32
        )
        f0_res = f0_ext.extract(synth_sig)
        if abs(f0_res.statistics.median_hz - 150.0) < 5.0:
            print(
                f"[OK] F0 Extractor verified on 48 kHz (extracted {f0_res.statistics.median_hz:.1f} Hz)"
            )
        else:
            print(
                f"[FAIL] F0 Extractor inaccuracy: expected 150 Hz, got {f0_res.statistics.median_hz:.1f} Hz"
            )
            all_passed = False
    except Exception as e:
        print(f"[FAIL] F0 Extractor error: {e}")
        all_passed = False

    # 4. HawaRestore-KD and Guard R
    from hawavoclean.restoration.guard import RestorationGuard
    from hawavoclean.restoration.hawarestore_kd import HawaRestoreKD
    from hawavoclean.restoration.protected_band import verify_protected_band_invariance

    try:
        restorer = HawaRestoreKD(sample_rate=48000)
        guard_r = RestorationGuard(sample_rate=48000)

        # Deterministic smoke test on band-limited speech-like input
        t = np.linspace(0, 0.5, int(48000 * 0.5), endpoint=False, dtype=np.float32)
        clean = (0.5 * np.sin(2 * np.pi * 150 * t) + 0.3 * np.sin(2 * np.pi * 2500 * t)).astype(
            np.float32
        )
        sos_lp = scipy.signal.butter(6, 4000 / 24000, btype="lowpass", output="sos")
        lp_sig = scipy.signal.sosfiltfilt(sos_lp, clean).astype(np.float32)

        cands = restorer.restore(lp_sig, sample_rate=48000, effective_cutoff_hz=4000.0, seed=123)
        sel_audio, g_res = guard_r.select_best_candidate(lp_sig, cands, cutoff_hz=4000.0)

        prot_chk = verify_protected_band_invariance(
            lp_sig,
            sel_audio,
            sample_rate=48000,
            cutoff_hz=4000.0,
            # Both tolerances must mirror Guard R exactly, or the doctor reports a
            # failure for audio the production gate accepts.
            tolerance_rms=guard_r.config.protected_band_threshold,
            tolerance_stft=guard_r.config.protected_band_threshold * 2.0,
        )
        if not prot_chk.passes_invariance:
            print(
                f"[FAIL] Protected-band invariance failure: RMS={prot_chk.rms_waveform_error:.6f}"
            )
            all_passed = False
        elif g_res.accepted_strength <= 0.0:
            print(
                f"[FAIL] Active restoration rejected: Guard R selected strength {g_res.accepted_strength:.2f} "
                f"(reverted to Natural). Reason: {g_res.reason}"
            )
            all_passed = False
        else:
            print(
                f"[OK] HawaRestore-KD & Guard R verified (verdict={g_res.verdict}, "
                f"strength={g_res.accepted_strength:.2f})"
            )
    except Exception as e:
        print(f"[FAIL] Restoration smoke test failed: {e}")
        all_passed = False

    print("================================================================================")
    if all_passed:
        print(
            "Restore-Doctor status: ALL RESTORATION CHECKS PASSED "
            "(RESEARCH-ONLY: quarantined prototype, not production qualified)."
        )
        return int(ExitCode.SUCCESS)
    print("Restore-Doctor status: PREFLIGHT FAILED. Address errors above.")
    return int(ExitCode.PREFLIGHT_FAILURE)


def cmd_speaker_profile(args: argparse.Namespace) -> int:
    """Validate speaker profile schema, consent record, and embedding hashes."""
    from hawavoclean.restoration.profiles import validate_speaker_profile

    target = Path(args.profile_target)
    validated = 0
    try:
        if target.is_dir():
            if (target / "profile.json").exists():
                prof = validate_speaker_profile(target / "profile.json", base_dir=target)
                print(f"[OK] Speaker profile valid: {prof.speaker_id} ({prof.display_name})")
                validated += 1
            else:
                for sub in sorted(target.iterdir()):
                    if sub.is_dir() and (sub / "profile.json").exists():
                        prof = validate_speaker_profile(sub / "profile.json", base_dir=sub)
                        print(
                            f"[OK] Speaker profile valid: {prof.speaker_id} ({prof.display_name})"
                        )
                        validated += 1
        else:
            prof = validate_speaker_profile(target, base_dir=target.parent)
            print(f"[OK] Speaker profile valid: {prof.speaker_id} ({prof.display_name})")
            validated += 1
        if validated == 0:
            # Exit 0 here would let a mistyped or empty path pass a CI gate as
            # "all profiles validated".
            print(f"[FAIL] No speaker profiles found under: {target}")
            return int(ExitCode.INVALID_USER_INPUT)
        print(f"[OK] {validated} speaker profile(s) validated.")
        return int(ExitCode.SUCCESS)
    except Exception as e:
        print(f"[FAIL] Speaker profile invalid: {e}")
        return int(ExitCode.INVALID_USER_INPUT)


def cmd_enroll_speaker(args: argparse.Namespace) -> int:
    """Enroll a real speaker from production audio files."""
    from hawavoclean.enrollment import enroll_speaker

    audio_dir = Path(args.audio_dir)
    if not audio_dir.is_dir():
        print(f"[FAIL] Audio directory not found: {audio_dir}")
        return int(ExitCode.INVALID_USER_INPUT)

    output_dir = (
        Path(args.output_dir) if args.output_dir else (paths_profiles_root() / args.speaker_id)
    )

    try:
        result = enroll_speaker(
            speaker_id=args.speaker_id,
            display_name=args.display_name or args.speaker_id.replace("_", " ").title(),
            audio_dir=audio_dir,
            output_dir=output_dir,
            consent_granted=args.consent_granted,
            consent_note=args.consent_note
            or "Enrolled by producer from owned production recordings.",
            verbose=True,
        )
        print(f"\n{'=' * 60}")
        print(f"✅ Enrollment complete: {result.speaker_id}")
        print(f"   Files: {result.n_files}")
        print(f"   Duration: {result.total_duration_s / 3600:.1f} hours")
        print(
            f"   F0: {result.f0_median_hz:.1f} Hz (range {result.f0_p05_hz:.1f} – {result.f0_p95_hz:.1f})"
        )
        print(f"   Embedding: {result.embedding_dim}-dim")
        print(f"   Profile: {result.profile_dir}")
        print(f"{'=' * 60}")

        # Auto-validate the created profile
        from hawavoclean.restoration.profiles import validate_speaker_profile

        prof = validate_speaker_profile(output_dir / "profile.json", base_dir=output_dir)
        print(f"   Validation: ✅ PASS ({prof.speaker_id})")
        return int(ExitCode.SUCCESS)
    except Exception as e:
        print(f"[FAIL] Enrollment failed: {e}")
        logger.exception("Enrollment error")
        return int(ExitCode.PREFLIGHT_FAILURE)


def cmd_restoration_benchmark(args: argparse.Namespace) -> int:
    """Run comprehensive restoration benchmark across cutoffs and baselines."""
    import sys

    repo_root = Path(__file__).resolve().parents[2]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    from research.restoration.benchmark import run_restoration_benchmark

    manifest = getattr(args, "manifest_opt", None) or getattr(args, "manifest", None)
    output = getattr(args, "output", "benchmark_results.json")
    print("Running restoration benchmark across 10 speakers and cutoffs...")
    rep = run_restoration_benchmark(manifest_path=manifest, output_json_path=output)
    print("Benchmark complete! Summary:")
    for method, stats in rep["summary"].items():
        print(
            f"  - {method:32s}: fullband LSD={stats['mean_fullband_lsd_db']:.2f} dB, "
            f"highband LSD={stats['mean_highband_lsd_db']:.2f} dB, "
            f"spk_sim={stats['mean_speaker_similarity']:.3f}"
        )
    print(f"Report written to {output}")
    return int(ExitCode.SUCCESS)


class _JsonLineSink:
    """``--progress-json``: one JSON object per line on the ORIGINAL stdout.

    The real stdout is duplicated to a private descriptor for the JSON
    stream, and fd 1 is then pointed at stderr. Anything else that writes to
    stdout afterwards — a stray ``print``, a library banner, the spawned
    enhancement worker (which inherits fd 1) — lands on stderr, so the JSON
    stream is never corrupted.
    """

    def __init__(self) -> None:
        sys.stdout.flush()
        self._stdout_fd = sys.stdout.fileno()
        json_fd = os.dup(self._stdout_fd)
        os.dup2(sys.stderr.fileno(), self._stdout_fd)
        self._out = os.fdopen(json_fd, "w", encoding="utf-8", buffering=1)

    def emit(self, obj: dict[str, Any]) -> None:
        try:
            self._out.write(json.dumps(obj, separators=(",", ":")) + "\n")
            self._out.flush()
        except OSError as e:  # reader went away: keep processing, log once
            logger.warning(f"progress stream closed: {e}")

    def close(self) -> None:
        """Flush the stream and hand fd 1 back to the original stdout."""
        with contextlib.suppress(OSError, ValueError):
            self._out.flush()
            os.dup2(self._out.fileno(), self._stdout_fd)
            self._out.close()


def cmd_process(args: argparse.Namespace) -> int:
    """Process an audio file through the HawaVoClean pipeline."""
    sink = _JsonLineSink() if getattr(args, "progress_json", False) else None

    def fail(code: ExitCode, prefix: str, e: BaseException) -> int:
        logger.error(f"{prefix}: {e}")
        if sink is not None:
            sink.emit({"event": "error", "code": code.name, "message": str(e)})
        return int(code)

    on_progress = None
    if sink is not None:

        def on_progress(event: ProgressEvent) -> None:
            sink.emit(event.to_dict())

    clean_only = bool(getattr(args, "clean_only", False))
    requested_profile: str | None = getattr(args, "profile", None)
    profile = requested_profile or "production"
    in_path = Path(args.input)
    if in_path.is_dir():
        # Route directory input directly to batch processing
        args.profile = profile
        args.inputs = [in_path]
        args.output_dir = args.output
        args.suffix = getattr(args, "suffix", "_clean")
        args.skip_existing = False
        args.per_file_timeout_s = 1800.0
        return cmd_batch(args)

    mode = getattr(args, "mode", "natural")
    passes = getattr(args, "passes", 1)
    speaker_id = getattr(args, "speaker_id", None)
    is_source_restore = mode == "restore" and not speaker_id
    allow_research_restore = (
        bool(getattr(args, "allow_research_restore", False))
        or os.environ.get("HAWAVOCLEAN_ALLOW_RESEARCH_RESTORE") == "1"
    )
    strength = getattr(args, "strength", None)
    raw_time_range = getattr(args, "time_range", None)
    raw_ambience_floor_db = getattr(args, "ambience_floor_db", None)
    ambience_floor_db: float | None = None
    if raw_ambience_floor_db is not None:
        val_floor = float(raw_ambience_floor_db)
        if not math.isfinite(val_floor) or not -120.0 <= val_floor <= -12.0:
            exit_with_code(
                ExitCode.INVALID_USER_INPUT,
                "--ambience-floor-db must be a finite number between -120.0 and -12.0",
            )
        ambience_floor_db = val_floor
    raw_delivery_preset = getattr(args, "delivery_preset", None)
    delivery_preset: DeliveryPreset | None = None
    if raw_delivery_preset is not None:
        if raw_delivery_preset not in DELIVERY_PRESETS:
            exit_with_code(
                ExitCode.INVALID_USER_INPUT,
                f"Unsupported --delivery-preset: {raw_delivery_preset!r}",
            )
        delivery_preset = raw_delivery_preset
    raw_stereo_mode = getattr(args, "stereo_mode", None)
    stereo_mode: str | None = None
    if raw_stereo_mode is not None:
        if raw_stereo_mode not in ("auto", "dual_mono_same", "split_speakers", "true_stereo_ms"):
            exit_with_code(
                ExitCode.INVALID_USER_INPUT,
                f"Unsupported --stereo-mode: {raw_stereo_mode!r}",
            )
        stereo_mode = str(raw_stereo_mode)
    raw_pro_repair = getattr(args, "pro_repair", None)
    pro_repair: dict[str, bool] | None = None
    if raw_pro_repair is not None:
        allowed_repair = {
            "declip",
            "deplosive",
            "declick",
            "mouthDeclick",
            "mouth_declick",
            "deess",
            "tonalRestoration",
            "tonal_restoration",
            "levelRider",
            "level_rider",
        }
        tokens = [tok.strip() for tok in str(raw_pro_repair).split(",") if tok.strip()]
        parsed_repair: dict[str, bool] = {}
        bad_tokens: list[str] = []
        for tok in tokens:
            if "=" in tok:
                key, val = tok.split("=", 1)
                key = key.strip()
                val_low = val.strip().lower()
                if key not in allowed_repair or val_low not in ("true", "false"):
                    bad_tokens.append(tok)
                else:
                    parsed_repair[key] = val_low == "true"
            elif tok not in allowed_repair:
                bad_tokens.append(tok)
            else:
                parsed_repair[tok] = True
        if bad_tokens:
            exit_with_code(
                ExitCode.INVALID_USER_INPUT,
                f"Unsupported --pro-repair flag(s): {', '.join(bad_tokens)}",
            )
        if parsed_repair:
            pro_repair = parsed_repair
    raw_no_hpf = bool(getattr(args, "no_hpf", False))
    raw_hpf_cutoff_hz = getattr(args, "hpf_cutoff_hz", None)
    hpf_enabled: bool | None = None
    hpf_cutoff_hz: float | None = None
    if raw_no_hpf:
        hpf_enabled = False
    elif raw_hpf_cutoff_hz is not None:
        val_hpf = float(raw_hpf_cutoff_hz)
        if not math.isfinite(val_hpf) or not 20.0 <= val_hpf <= 250.0:
            exit_with_code(
                ExitCode.INVALID_USER_INPUT,
                "--hpf-cutoff-hz must be a finite number between 20.0 and 250.0",
            )
        hpf_enabled = True
        hpf_cutoff_hz = val_hpf
    time_range: tuple[float, float] | None = None
    if strength is not None and (
        not math.isfinite(float(strength)) or not 0.1 <= float(strength) <= 1.0
    ):
        exit_with_code(
            ExitCode.INVALID_USER_INPUT,
            "--strength must be a finite number between 0.1 and 1.0",
        )
    if raw_time_range is not None:
        if len(raw_time_range) != 2:
            exit_with_code(ExitCode.INVALID_USER_INPUT, "--time-range requires START END")
        start_s, end_s = float(raw_time_range[0]), float(raw_time_range[1])
        if (
            not math.isfinite(start_s)
            or not math.isfinite(end_s)
            or start_s < 0.0
            or end_s <= start_s
            or end_s > 86400.0
        ):
            exit_with_code(
                ExitCode.INVALID_USER_INPUT,
                "--time-range must satisfy 0 <= START < END <= 86400",
            )
        time_range = (start_s, end_s)
    needs_edit_blend = (strength is not None and float(strength) < 1.0) or time_range is not None
    if needs_edit_blend and (passes != 1 or (mode != "natural" and not is_source_restore)):
        exit_with_code(
            ExitCode.INVALID_USER_INPUT,
            "--strength and --time-range are supported only for single-pass natural or source-restore mode",
        )
    if mode in ("restore", "smart_safe") and passes != 1:
        exit_with_code(
            ExitCode.INVALID_USER_INPUT,
            f"{mode.capitalize()} mode is single-pass only: --mode {mode} cannot be combined with "
            "--passes. Re-run with --passes 1 (the default).",
        )
    if mode == "restore":
        if is_source_restore:
            from hawavoclean.restoration.neural_bwe import probe_neural_bwe_runtime

            bwe_ok, bwe_reason = probe_neural_bwe_runtime()
            if not bwe_ok:
                msg = (
                    f"Source restoration is unavailable ({bwe_reason}). "
                    "Restore mode requires an explicit --speaker-id <ID> when source restoration weights are not installed."
                )
                if sink is not None:
                    try:
                        return fail(
                            ExitCode.INVALID_USER_INPUT,
                            "Invalid user input",
                            InvalidUserInputError(msg),
                        )
                    finally:
                        sink.close()
                exit_with_code(ExitCode.INVALID_USER_INPUT, msg)
        elif profile != "development" and not allow_research_restore:
            exit_with_code(
                ExitCode.INVALID_USER_INPUT,
                f"Production restoration capability is BLOCKED for profile '{profile}': No qualified signed "
                f"Sorani Restore pack is installed. Loose research checkpoints and profiles are quarantined "
                f"behind research boundaries and cannot enter a production job or report (pass "
                f"--allow-research-restore or use --profile development for research evaluation).",
            )
    args.profile = profile
    try:
        if is_source_restore:
            _run_source_restoration(
                args=args,
                requested_profile=requested_profile,
                strength=float(strength) if strength is not None else 1.0,
                time_range=time_range,
                clean_only=clean_only,
                on_progress=on_progress,
                ambience_floor_db=ambience_floor_db,
                delivery_preset=delivery_preset,
                pro_repair=pro_repair,
                stereo_mode=stereo_mode,
                hpf_enabled=hpf_enabled,
                hpf_cutoff_hz=hpf_cutoff_hz,
            )
        elif needs_edit_blend:
            _run_natural_edit_blend(
                args=args,
                strength=float(strength) if strength is not None else 1.0,
                time_range=time_range,
                clean_only=clean_only,
                on_progress=on_progress,
                allow_research_restore=allow_research_restore,
                ambience_floor_db=ambience_floor_db,
                delivery_preset=delivery_preset,
                pro_repair=pro_repair,
                stereo_mode=stereo_mode,
                hpf_enabled=hpf_enabled,
                hpf_cutoff_hz=hpf_cutoff_hz,
            )
        elif passes == 1:
            # The default path: byte-identical to a run before --passes
            # existed, including the progress event stream.
            run_pipeline(
                input_path=args.input,
                output_path=args.output,
                config_path=args.config,
                profile=profile,
                overwrite=args.overwrite,
                on_progress=on_progress,
                mode=getattr(args, "mode", "natural"),
                speaker_id=speaker_id,
                cutoff=getattr(args, "cutoff", "auto"),
                cutoff_hz=getattr(args, "cutoff_hz", None),
                profiles_dir=_resolve_profiles_dir(getattr(args, "profiles_dir", None)),
                clean_only=clean_only,
                original_input_path=getattr(args, "original_input_path", None),
                allow_research_restore=allow_research_restore,
                ambience_floor_db=ambience_floor_db,
                delivery_preset=delivery_preset,
                pro_repair=pro_repair,
                stereo_mode=stereo_mode,
                hpf_enabled=hpf_enabled,
                hpf_cutoff_hz=hpf_cutoff_hz,
            )
        else:
            run_multipass(
                input_path=args.input,
                output_path=args.output,
                passes=passes,
                config_path=args.config,
                profile=profile,
                overwrite=args.overwrite,
                on_progress=on_progress,
                clean_only=clean_only,
                original_input_path=getattr(args, "original_input_path", None),
            )
        processing_record: ProcessingRecord | None = None
        record_destination = getattr(args, "record_bundle", None)
        if record_destination is not None:
            out_path = public_output_path(args.output)
            published = publication_paths(out_path)
            if sink is not None:
                sink.emit(
                    {
                        "event": "progress",
                        "stage": "record_bundle",
                        "progress": 0.995,
                        "message": "Creating and verifying Full Processing Record",
                    }
                )
            processing_record = create_processing_record(
                master_path=published.audio,
                report_path=published.json,
                summary_path=published.txt,
                destination=record_destination,
                overwrite=bool(args.overwrite),
            )
        if sink is not None:
            out_path = public_output_path(args.output)
            done: dict[str, Any] = {
                "event": "done",
                "progress": 1.0,
                "output_path": str(out_path),
                "report_path": str(out_path.parent / f"{out_path.stem}.hawavoclean.json"),
            }
            if processing_record is not None:
                done["bundle"] = _processing_record_payload(
                    processing_record,
                    event="processing_record_verified",
                    operation="create",
                )
            sink.emit(done)
        return int(ExitCode.SUCCESS)
    except PreflightError as e:
        return fail(ExitCode.PREFLIGHT_FAILURE, "Preflight failure", e)
    except InvalidUserInputError as e:
        return fail(ExitCode.INVALID_USER_INPUT, "Invalid user input", e)
    except PublicationError as e:
        return fail(ExitCode.PUBLICATION_FAILURE, "Publication failure", e)
    except HawaVoCleanError as e:
        return fail(e.exit_code, "Processing error", e)
    except Exception as e:
        logger.error(f"Unhandled error: {e}", exc_info=True)
        if sink is not None:
            sink.emit(
                {
                    "event": "error",
                    "code": ExitCode.PUBLICATION_FAILURE.name,
                    "message": f"{type(e).__name__}: {e}",
                }
            )
        return int(ExitCode.PUBLICATION_FAILURE)
    finally:
        if sink is not None:
            sink.close()


def _resolve_profiles_dir(explicit: str | Path | None) -> Path:
    """Where to look for speaker profiles when the caller did not say.

    ``--profiles-dir`` defaulted to the literal relative string ``"profiles"``,
    which is exactly the working-directory trap :func:`paths.profiles_root`
    exists to avoid, and it ignored ``HAWAVOCLEAN_PROFILES_DIR`` outright.
    Running ``process --mode restore`` from the folder holding the audio
    therefore failed to find profiles that the server and the doctor both
    located without trouble. An explicit flag still wins; absent one, the CLI
    resolves the same way as everything else in the system.
    """
    if explicit is None:
        return paths_profiles_root()
    return Path(explicit)


def _splice_time_range_waveform(
    orig_data: np.ndarray[Any, np.dtype[np.float32]],
    processed_seg: np.ndarray[Any, np.dtype[np.float32]],
    start_idx: int,
    end_idx: int,
    sample_rate: int,
) -> np.ndarray[Any, np.dtype[np.float32]]:
    """Splice a limited processed slice into ``orig_data`` with exact outside bit-identity."""
    from hawavoclean.finishing.limiter import apply_lookahead_limiter

    limited_seg = apply_lookahead_limiter(
        processed_seg, sample_rate, ceiling_dbtp=-1.0
    ).limited_waveform
    seg_len = end_idx - start_idx
    fade = min(int(round(0.030 * sample_rate)), seg_len // 2)
    result = orig_data.copy()
    if fade > 0:
        orig_seg = orig_data[:, start_idx:end_idx]
        t = (np.arange(fade, dtype=np.float64) + 0.5) / fade
        fade_in = np.sin(0.5 * np.pi * t).astype(np.float32)
        fade_out = np.cos(0.5 * np.pi * t).astype(np.float32)
        spliced = limited_seg.copy()
        if start_idx > 0:
            spliced[:, :fade] = orig_seg[:, :fade] * fade_out + limited_seg[:, :fade] * fade_in
        if end_idx < orig_data.shape[1]:
            spliced[:, -fade:] = limited_seg[:, -fade:] * fade_out + orig_seg[:, -fade:] * fade_in
        result[:, start_idx:end_idx] = spliced
    else:
        result[:, start_idx:end_idx] = limited_seg
    return result


def _surgical_encode_params(
    source: Path,
    time_range: tuple[float, float] | None,
) -> tuple[Literal["pcm24", "float32"], bool]:
    """Preserve float32 bit-identity on FLOAT/DOUBLE WAVs when splicing a surgical time_range."""
    if time_range is None:
        return "pcm24", True
    with contextlib.suppress(OSError, RuntimeError):
        src_info = sf.info(str(source))
        if src_info.format in {"WAV", "WAVEX", "RF64"} and src_info.subtype in {
            "FLOAT",
            "DOUBLE",
        }:
            return "float32", False
    return "pcm24", False


def _match_segment_loudness(
    reference: np.ndarray[Any, np.dtype[np.float32]],
    candidate: np.ndarray[Any, np.dtype[np.float32]],
    sample_rate: int,
) -> np.ndarray[Any, np.dtype[np.float32]]:
    """Level-match ``candidate`` to ``reference`` so splices and partial blends never step-jump."""
    ref_m = measure_loudness_and_peaks(reference, sample_rate)
    cand_m = measure_loudness_and_peaks(candidate, sample_rate)
    if ref_m.integrated_lufs <= -65.0 or cand_m.integrated_lufs <= -65.0:
        return candidate
    gain_db = float(np.clip(ref_m.integrated_lufs - cand_m.integrated_lufs, -24.0, 24.0))
    if abs(gain_db) < 0.05:
        return candidate
    return np.ascontiguousarray(
        candidate.astype(np.float64) * (10.0 ** (gain_db / 20.0)), dtype=np.float32
    )


def _run_natural_edit_blend(
    *,
    args: argparse.Namespace,
    strength: float,
    time_range: tuple[float, float] | None,
    clean_only: bool,
    on_progress: Any,
    allow_research_restore: bool,
    ambience_floor_db: float | None = None,
    delivery_preset: DeliveryPreset | None = None,
    pro_repair: dict[str, bool] | None = None,
    stereo_mode: str | None = None,
    hpf_enabled: bool | None = None,
    hpf_cutoff_hz: float | None = None,
) -> None:
    """Run single-pass natural cleanup with wet/dry strength and/or surgical time_range."""
    from hawavoclean.audio.decode import decode_audio
    from hawavoclean.audio.delivery import apply_delivery_loudness
    from hawavoclean.audio.encode import encode_audio
    from hawavoclean.audio.resample import resample_audio
    from hawavoclean.audio.types import AudioBuffer
    from hawavoclean.enhancement.studio_pro import blend_wet_dry
    from hawavoclean.finishing.limiter import apply_lookahead_limiter
    from hawavoclean.finishing.loudness import compute_static_master_gain
    from hawavoclean.publication import publish_output_generation
    from hawavoclean.report.schema import HawaVoCleanReport, MediaStats
    from hawavoclean.report.summary import generate_human_summary
    from hawavoclean.report.writer import serialize_json_report

    source = Path(args.input).resolve()
    out_path = public_output_path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    probe = probe_audio(source)
    original = decode_audio(probe)
    sr = original.sample_rate
    orig_data = original.data

    with tempfile.TemporaryDirectory(prefix=".hawa-edit-", dir=out_path.parent) as tmp_dir:
        work = Path(tmp_dir)
        tmp_out = work / "processed.wav"
        if time_range is not None:
            start_s, end_s = time_range
            if start_s >= original.duration_s:
                raise InvalidUserInputError(
                    f"--time-range start ({start_s}s) exceeds clip duration ({original.duration_s:.2f}s)"
                )
            start_idx = max(0, min(original.samples, int(round(start_s * sr))))
            end_idx = max(start_idx + 1, min(original.samples, int(round(end_s * sr))))
            pad_samples = int(round(1.5 * sr))
            pad_start = max(0, start_idx - pad_samples)
            pad_end = min(original.samples, end_idx + pad_samples)
            tmp_in = work / "slice_in.wav"
            sf.write(tmp_in, orig_data[:, pad_start:pad_end].T, sr, subtype="FLOAT")
            # Use match_input inside the slice so the processed window never steps +-10 dB
            # away from the surrounding untouched context.
            report = run_pipeline(
                input_path=tmp_in,
                output_path=tmp_out,
                config_path=args.config,
                profile=args.profile,
                overwrite=True,
                on_progress=on_progress,
                mode="natural",
                clean_only=clean_only,
                original_input_path=getattr(args, "original_input_path", None) or str(source),
                allow_research_restore=allow_research_restore,
                ambience_floor_db=ambience_floor_db,
                delivery_preset="match_input",
                pro_repair=pro_repair,
                stereo_mode=stereo_mode,
                hpf_enabled=hpf_enabled,
                hpf_cutoff_hz=hpf_cutoff_hz,
            )
            enh_raw, enh_sr = sf.read(tmp_out, dtype="float32", always_2d=True)
            enh_window = resample_audio(enh_raw.T, enh_sr, sr, pad_end - pad_start)
            inner_start = start_idx - pad_start
            inner_end = end_idx - pad_start
            orig_seg = orig_data[:, start_idx:end_idx]
            enh_seg = _match_segment_loudness(orig_seg, enh_window[:, inner_start:inner_end], sr)
            if strength < 1.0:
                blended_seg = np.stack(
                    [
                        blend_wet_dry(orig_seg[ch], enh_seg[ch], sr, strength)
                        for ch in range(original.channels)
                    ],
                    axis=0,
                )
            else:
                blended_seg = enh_seg
            result = _splice_time_range_waveform(orig_data, blended_seg, start_idx, end_idx, sr)
            if delivery_preset is not None:
                in_lufs = measure_loudness_and_peaks(orig_data, sr).integrated_lufs
                result, _ = apply_delivery_loudness(result, sr, delivery_preset, input_lufs=in_lufs)
        else:
            # Render wet track level-matched to input so partial strength blends
            # two loudness-aligned signals before final mastering/delivery.
            report = run_pipeline(
                input_path=args.input,
                output_path=tmp_out,
                config_path=args.config,
                profile=args.profile,
                overwrite=True,
                on_progress=on_progress,
                mode="natural",
                clean_only=clean_only,
                original_input_path=getattr(args, "original_input_path", None),
                allow_research_restore=allow_research_restore,
                ambience_floor_db=ambience_floor_db,
                delivery_preset="match_input",
                pro_repair=pro_repair,
                stereo_mode=stereo_mode,
                hpf_enabled=hpf_enabled,
                hpf_cutoff_hz=hpf_cutoff_hz,
            )
            enh_raw, enh_sr = sf.read(tmp_out, dtype="float32", always_2d=True)
            enh_full = _match_segment_loudness(
                orig_data, resample_audio(enh_raw.T, enh_sr, sr, original.samples), sr
            )
            result = np.stack(
                [
                    blend_wet_dry(orig_data[ch], enh_full[ch], sr, strength)
                    for ch in range(original.channels)
                ],
                axis=0,
            )
            if delivery_preset is not None:
                in_lufs = measure_loudness_and_peaks(orig_data, sr).integrated_lufs
                result, _ = apply_delivery_loudness(result, sr, delivery_preset, input_lufs=in_lufs)
            else:
                blended_m = measure_loudness_and_peaks(result, sr)
                target_lufs = -16.0 if original.channels > 1 else -19.0
                gain_db = compute_static_master_gain(
                    measured_lufs=blended_m.integrated_lufs,
                    target_lufs=target_lufs,
                    current_true_peak_dbtp=blended_m.true_peak_dbtp,
                    true_peak_ceiling_dbtp=-1.0,
                    max_limiter_reduction_db=2.5,
                )
                gained = np.ascontiguousarray(
                    result * float(10.0 ** (gain_db / 20.0)), dtype=np.float32
                )
                result = apply_lookahead_limiter(gained, sr, ceiling_dbtp=-1.0).limited_waveform

        tmp_final = work / "final.wav"
        output_bit_depth, use_dither = _surgical_encode_params(source, time_range)
        encode_audio(
            AudioBuffer(result, sr),
            tmp_final,
            output_bit_depth=output_bit_depth,
            dither=use_dither,
            seed_context=report.config_hash,
        )
        enc_data, enc_sr = sf.read(tmp_final, dtype="float32", always_2d=True)
        enc_buf = AudioBuffer(enc_data.T, enc_sr)
        out_meas = measure_loudness_and_peaks(enc_buf.data, enc_buf.sample_rate)
        in_meas = measure_loudness_and_peaks(orig_data, sr)
        orig_path_str = str(getattr(args, "original_input_path", None) or source)
        payload = report.model_dump()
        payload["input"] = MediaStats(
            path=orig_path_str,
            sha256=probe.sha256,
            sample_rate=sr,
            channels=original.channels,
            samples=original.samples,
            duration_s=original.duration_s,
            integrated_lufs=in_meas.integrated_lufs,
            true_peak_dbtp=in_meas.true_peak_dbtp,
        ).model_dump()
        payload["output"] = MediaStats(
            path=str(out_path),
            sha256=hash_file(tmp_final),
            sample_rate=enc_buf.sample_rate,
            channels=enc_buf.channels,
            samples=enc_buf.samples,
            duration_s=enc_buf.duration_s,
            integrated_lufs=out_meas.integrated_lufs,
            true_peak_dbtp=out_meas.true_peak_dbtp,
        ).model_dump()
        updated_report = HawaVoCleanReport.model_validate(payload)
        publish_output_generation(
            tmp_final,
            out_path,
            serialize_json_report(updated_report),
            generate_human_summary(updated_report),
            overwrite=bool(args.overwrite),
        )


def _select_restore_clean_profile(requested_profile: str | None) -> str:
    """Pick the best runnable pre-clean profile for source-conditioned restore."""
    from hawavoclean.natural_contract import load_natural_route_contract

    if requested_profile is None or requested_profile == "studio_pro":
        candidates: tuple[str, ...] = ("studio_pro", "studio", "production")
    else:
        candidates = (requested_profile, "production")
    for candidate in candidates:
        try:
            load_natural_route_contract(candidate, activate_runtime_config=False)
        except Exception:
            continue
        return candidate
    return "production"


def _source_restore_strengths(target_strength: float) -> list[float]:
    """Build descending candidate strengths ending with the 0.0 fail-closed fallback."""
    out: list[float] = []
    for value in (target_strength, 0.75, 0.5, 0.25, 0.0):
        if value <= target_strength + 1e-6 and all(abs(value - seen) > 1e-6 for seen in out):
            out.append(float(value))
    return out


def _run_source_restoration(
    *,
    args: argparse.Namespace,
    requested_profile: str | None,
    strength: float,
    time_range: tuple[float, float] | None,
    clean_only: bool,
    on_progress: Any,
    ambience_floor_db: float | None = None,
    delivery_preset: DeliveryPreset | None = None,
    pro_repair: dict[str, bool] | None = None,
    stereo_mode: str | None = None,
    hpf_enabled: bool | None = None,
    hpf_cutoff_hz: float | None = None,
) -> None:
    """Execute guarded 48 kHz source-conditioned bandwidth restoration (LavaSR v2)."""
    from hawavoclean.audio.decode import decode_audio
    from hawavoclean.audio.encode import encode_audio
    from hawavoclean.audio.resample import resample_audio
    from hawavoclean.audio.types import AudioBuffer
    from hawavoclean.finishing.limiter import apply_lookahead_limiter
    from hawavoclean.hashing import hash_bytes
    from hawavoclean.progress import emit_progress
    from hawavoclean.publication import publication_exists, publish_output_generation
    from hawavoclean.report.schema import HawaVoCleanReport, MediaStats
    from hawavoclean.report.summary import generate_human_summary
    from hawavoclean.report.writer import serialize_json_report
    from hawavoclean.restoration.bandwidth import BandwidthDetector
    from hawavoclean.restoration.neural_bwe import (
        LAVASR_MODEL_LICENSE,
        LAVASR_MODEL_NAME,
        LAVASR_V2_CONFIG_SHA256,
        LAVASR_V2_WEIGHTS_SHA256,
        NeuralBWERestorer,
        probe_neural_bwe_runtime,
    )
    from hawavoclean.restoration.protected_band import (
        ProtectedBandVerification,
        verify_protected_band_invariance,
    )
    from hawavoclean.runtime import resolve_device

    cutoff_mode = getattr(args, "cutoff", "auto")
    cutoff_hz_arg = getattr(args, "cutoff_hz", None)
    if cutoff_mode not in ("auto", "manual"):
        raise InvalidUserInputError(f"Unknown cutoff mode: '{cutoff_mode}' (expected auto|manual)")
    if cutoff_mode == "manual" and cutoff_hz_arg is None:
        raise InvalidUserInputError("--cutoff manual requires an explicit --cutoff-hz <Hz>")
    effective_cutoff_mode = "manual" if cutoff_hz_arg is not None else "auto"

    source = Path(args.input).resolve()
    orig_path_str = str(getattr(args, "original_input_path", None) or source)
    out_path = public_output_path(args.output)
    if out_path.suffix.lower() != ".wav":
        raise PublicationError(
            f"Output must be a .wav file, got {out_path.name!r}. "
            "The published master is RIFF/WAVE audio and the name has to match."
        )
    if out_path.is_dir():
        raise PublicationError(f"Output path is a directory: {out_path}.")
    if out_path == source or out_path == Path(orig_path_str).resolve():
        raise PublicationError(f"Refusing to write output over the input: {source}.")
    if not bool(args.overwrite) and publication_exists(out_path):
        raise PublicationError(
            f"Destination output file already exists and overwrite=False: {out_path} "
            "(pass --overwrite to replace it)"
        )

    bwe_ok, bwe_reason = probe_neural_bwe_runtime()
    if not bwe_ok:
        raise PreflightError(f"Source restoration runtime unavailable: {bwe_reason}")

    emit_progress(
        on_progress,
        ProgressEvent("preflight", 0.02, "Verified guarded source restoration runtime"),
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    probe = probe_audio(source)
    original = decode_audio(probe)
    sr = original.sample_rate
    orig_data = original.data
    channels = original.channels

    start_idx = 0
    end_idx = original.samples
    pad_start = 0
    pad_end = original.samples
    if time_range is not None:
        start_s, end_s = time_range
        if start_s >= original.duration_s:
            raise InvalidUserInputError(
                f"--time-range start ({start_s}s) exceeds clip duration ({original.duration_s:.2f}s)"
            )
        start_idx = max(0, min(original.samples, int(round(start_s * sr))))
        end_idx = max(start_idx + 1, min(original.samples, int(round(end_s * sr))))
        pad_samples = int(round(1.5 * sr))
        pad_start = max(0, start_idx - pad_samples)
        pad_end = min(original.samples, end_idx + pad_samples)
        work_orig = orig_data[:, pad_start:pad_end]
    else:
        work_orig = orig_data

    work_sr = 48000
    if sr != work_sr:
        work_48k = np.stack(
            [resample_audio(work_orig[ch], sr, work_sr) for ch in range(channels)],
            axis=0,
        )
    else:
        work_48k = np.ascontiguousarray(work_orig, dtype=np.float32)
    n_48k = int(work_48k.shape[1])

    bw_est = BandwidthDetector(sample_rate=work_sr).detect(
        work_48k, override_cutoff_hz=cutoff_hz_arg
    )
    emit_progress(
        on_progress,
        ProgressEvent(
            "decode",
            0.08,
            f"Analyzed bandwidth ({bw_est.shape}, cutoff {bw_est.effective_cutoff_hz:.0f} Hz)",
        ),
    )

    clean_profile = _select_restore_clean_profile(requested_profile)

    def _scaled_clean_progress(event: ProgressEvent) -> None:
        scaled = 0.12 + 0.46 * min(1.0, max(0.0, float(event.progress)))
        emit_progress(
            on_progress,
            ProgressEvent(
                "enhance",
                round(scaled, 3),
                event.message,
                event.unit_index,
                event.unit_total,
            ),
        )

    with tempfile.TemporaryDirectory(prefix=".hawa-restore-", dir=out_path.parent) as tmp_dir:
        work_dir = Path(tmp_dir)
        tmp_clean_in = work_dir / "clean_in.wav"
        tmp_clean_out = work_dir / "cleaned.wav"
        sf.write(tmp_clean_in, work_48k.T, work_sr, subtype="FLOAT")

        clean_report = run_pipeline(
            input_path=tmp_clean_in,
            output_path=tmp_clean_out,
            config_path=getattr(args, "config", None),
            profile=clean_profile,
            overwrite=True,
            on_progress=_scaled_clean_progress if on_progress is not None else None,
            mode="natural",
            clean_only=True,
            original_input_path=orig_path_str,
            ambience_floor_db=ambience_floor_db,
            delivery_preset="match_input" if time_range is not None else delivery_preset,
            pro_repair=pro_repair,
            stereo_mode=stereo_mode,
            hpf_enabled=hpf_enabled,
            hpf_cutoff_hz=hpf_cutoff_hz,
        )
        clean_raw, clean_sr = sf.read(tmp_clean_out, dtype="float32", always_2d=True)
        cleaned_48k = (
            resample_audio(clean_raw.T, clean_sr, work_sr, n_48k)
            if clean_sr != work_sr or clean_raw.shape[0] != n_48k
            else np.ascontiguousarray(clean_raw.T, dtype=np.float32)
        )

        restored_48k = cleaned_48k
        accepted_strength = 0.0
        guard_verdict = "NO_RESTORE"
        guard_reason = (
            f"Input is already {bw_est.shape} (cutoff {bw_est.effective_cutoff_hz:.0f} Hz); "
            "bypassed generative bandwidth extension"
        )
        restorer_device = resolve_device("auto", preference=("mps", "cuda", "cpu")).resolved
        segments_counts: dict[str, int] = {
            "restored": 0,
            "reduced": 0,
            "reverted": 0,
            "bypassed": 1,
            "errors": 0,
        }
        review_entries: list[dict[str, Any]] = []
        pb_check = ProtectedBandVerification(
            max_waveform_abs_error=0.0,
            rms_waveform_error=0.0,
            complex_stft_relative_error=0.0,
            max_phase_deviation_rad=0.0,
            worst_band_energy_deviation_db=0.0,
            worst_band_center_hz=0.0,
            passes_invariance=True,
        )

        if bw_est.restore_recommended:
            emit_progress(
                on_progress,
                ProgressEvent(
                    "enhance",
                    0.62,
                    f"Extending missing highs above {bw_est.effective_cutoff_hz:.0f} Hz (LavaSR v2)",
                ),
            )
            restorer = NeuralBWERestorer(device="auto", sample_rate=work_sr)
            restorer_device = restorer.device
            render_result = restorer.render(
                cleaned_48k,
                sample_rate=work_sr,
                effective_cutoff_hz=bw_est.effective_cutoff_hz,
                strengths=_source_restore_strengths(strength),
            )
            emit_progress(
                on_progress,
                ProgressEvent("guard", 0.82, "Verifying protected-band spectral invariance"),
            )
            best_active = next((c for c in render_result.candidates if c.strength > 0.0), None)
            if render_result.success and best_active is not None:
                cand_audio = np.ascontiguousarray(
                    np.atleast_2d(best_active.audio), dtype=np.float32
                )
                pb_check = verify_protected_band_invariance(
                    cleaned_48k,
                    cand_audio,
                    sample_rate=work_sr,
                    cutoff_hz=bw_est.effective_cutoff_hz,
                    tolerance_rms=0.05,
                    tolerance_stft=0.10,
                    max_third_octave_deviation_db=6.0,
                )
                if (
                    pb_check.passes_invariance
                    and pb_check.worst_band_energy_deviation_db <= 6.0
                    and bool(np.all(np.isfinite(cand_audio)))
                ):
                    restored_48k = cand_audio
                    accepted_strength = float(best_active.strength)
                    guard_verdict = "PASS"
                    guard_reason = (
                        "Protected-band invariance verified "
                        f"(worst_band={pb_check.worst_band_energy_deviation_db:.4f} dB <= 6.0 dB)"
                    )
                    reduced = accepted_strength < strength - 1e-6
                    segments_counts = {
                        "restored": 0 if reduced else 1,
                        "reduced": 1 if reduced else 0,
                        "reverted": 0,
                        "bypassed": 0,
                        "errors": 0,
                    }
                else:
                    restored_48k = cleaned_48k
                    accepted_strength = 0.0
                    guard_verdict = "FAIL"
                    guard_reason = (
                        "Protected-band invariance failed "
                        f"(worst_band={pb_check.worst_band_energy_deviation_db:.2f} dB); "
                        "reverted to cleaned signal"
                    )
                    segments_counts = {
                        "restored": 0,
                        "reduced": 0,
                        "reverted": 1,
                        "bypassed": 0,
                        "errors": 0,
                    }
                    review_entries.append(
                        {
                            "segment_index": 0,
                            "start_time_s": float(time_range[0]) if time_range else 0.0,
                            "action": "reverted",
                            "verdict": "FAIL",
                            "reason": guard_reason,
                        }
                    )
            else:
                restored_48k = cleaned_48k
                accepted_strength = 0.0
                is_error = render_result.fallback_status == "runtime_error"
                guard_verdict = "ERROR" if is_error else "FAIL"
                guard_reason = (
                    render_result.error_message
                    or f"Reverted to cleaned signal ({render_result.fallback_status})"
                )
                pb_check = ProtectedBandVerification(
                    max_waveform_abs_error=0.0,
                    rms_waveform_error=0.0,
                    complex_stft_relative_error=0.0,
                    max_phase_deviation_rad=0.0,
                    worst_band_energy_deviation_db=0.0,
                    worst_band_center_hz=0.0,
                    passes_invariance=False,
                )
                segments_counts = {
                    "restored": 0,
                    "reduced": 0,
                    "reverted": 0 if is_error else 1,
                    "bypassed": 0,
                    "errors": 1 if is_error else 0,
                }
                review_entries.append(
                    {
                        "segment_index": 0,
                        "start_time_s": float(time_range[0]) if time_range else 0.0,
                        "action": "error" if is_error else "reverted",
                        "verdict": guard_verdict,
                        "reason": guard_reason,
                    }
                )

        emit_progress(
            on_progress,
            ProgressEvent("finish", 0.90, "Applying lookahead limiter and encoding master"),
        )
        cleaned_limited = apply_lookahead_limiter(
            cleaned_48k, work_sr, ceiling_dbtp=-1.0
        ).limited_waveform
        restored_limited = apply_lookahead_limiter(
            restored_48k, work_sr, ceiling_dbtp=-1.0
        ).limited_waveform

        post_pb_passes = True
        post_pb_worst_db = 0.0
        post_pb_fallback = False
        post_pb_reason = "No active bandwidth extension applied"
        shipped_48k = restored_limited

        if accepted_strength > 0.0:
            post_pb = verify_protected_band_invariance(
                cleaned_limited,
                restored_limited,
                sample_rate=work_sr,
                cutoff_hz=bw_est.effective_cutoff_hz,
                tolerance_rms=0.05,
                tolerance_stft=0.10,
                max_third_octave_deviation_db=6.0,
            )
            post_pb_worst_db = float(post_pb.worst_band_energy_deviation_db)
            if not post_pb.passes_invariance or post_pb_worst_db > 6.0:
                shipped_48k = cleaned_limited
                post_pb_passes = False
                post_pb_fallback = True
                post_pb_reason = (
                    f"Post-mastering protected-band drift ({post_pb_worst_db:.2f} dB) exceeded "
                    "6.0 dB; reverted to mastered cleaned signal"
                )
                accepted_strength = 0.0
                guard_verdict = "FAIL"
                guard_reason = post_pb_reason
                segments_counts = {
                    "restored": 0,
                    "reduced": 0,
                    "reverted": 1,
                    "bypassed": 0,
                    "errors": 0,
                }
                review_entries.append(
                    {
                        "segment_index": 0,
                        "start_time_s": float(time_range[0]) if time_range else 0.0,
                        "action": "post_mastering_reverted",
                        "verdict": "FAIL",
                        "reason": post_pb_reason,
                    }
                )
            else:
                post_pb_reason = (
                    f"Post-mastering protected-band invariance verified ({post_pb_worst_db:.4f} dB)"
                )

        if time_range is not None:
            shipped_window = (
                resample_audio(shipped_48k, work_sr, sr, pad_end - pad_start)
                if sr != work_sr
                else shipped_48k
            )
            inner_start = start_idx - pad_start
            inner_end = end_idx - pad_start
            rest_seg = _match_segment_loudness(
                orig_data[:, start_idx:end_idx],
                shipped_window[:, inner_start:inner_end],
                sr,
            )
            result = _splice_time_range_waveform(orig_data, rest_seg, start_idx, end_idx, sr)
            out_sr = sr
        else:
            result = shipped_48k
            out_sr = work_sr

        if delivery_preset is not None:
            from hawavoclean.audio.delivery import apply_delivery_loudness

            in_lufs = measure_loudness_and_peaks(orig_data, sr).integrated_lufs
            result, _ = apply_delivery_loudness(result, out_sr, delivery_preset, input_lufs=in_lufs)

        tmp_final = work_dir / "final.wav"
        output_bit_depth, use_dither = _surgical_encode_params(source, time_range)

        encode_audio(
            AudioBuffer(result, out_sr),
            tmp_final,
            output_bit_depth=output_bit_depth,
            dither=use_dither,
            seed_context=clean_report.config_hash,
        )
        enc_data, enc_sr = sf.read(tmp_final, dtype="float32", always_2d=True)
        enc_buf = AudioBuffer(enc_data.T, enc_sr)
        out_meas = measure_loudness_and_peaks(enc_buf.data, enc_buf.sample_rate)
        in_meas = measure_loudness_and_peaks(orig_data, sr)

        pb_dict: dict[str, Any] = {
            "max_waveform_abs_error": float(pb_check.max_waveform_abs_error),
            "rms_waveform_error": float(pb_check.rms_waveform_error),
            "complex_stft_relative_error": float(pb_check.complex_stft_relative_error),
            "max_phase_deviation_rad": float(pb_check.max_phase_deviation_rad),
            "worst_band_energy_deviation_db": float(pb_check.worst_band_energy_deviation_db),
            "worst_band_center_hz": float(pb_check.worst_band_center_hz),
            "passes_invariance": bool(pb_check.passes_invariance),
        }
        restoration_payload: dict[str, Any] = {
            "mode": "restore_source",
            "maturity": "experimental",
            "reconstruction_disclosed": True,
            "speaker_id": None,
            "profile_hash": None,
            "clean_profile": clean_profile,
            "natural_output_hash": hash_bytes(cleaned_48k.tobytes()),
            "bandwidth": {**bw_est.to_dict(), "cutoff_mode": effective_cutoff_mode},
            "restorer": {
                "name": LAVASR_MODEL_NAME,
                "license": LAVASR_MODEL_LICENSE,
                "weights_sha256": LAVASR_V2_WEIGHTS_SHA256,
                "config_sha256": LAVASR_V2_CONFIG_SHA256,
                "device": restorer_device,
                "solver": "lavasr_v2_protected_band",
                "maturity": "experimental",
                "production_qualified": False,
            },
            "segments": segments_counts,
            "guard_r": {
                "verdict": guard_verdict,
                "accepted_strength": float(accepted_strength),
                "reason": guard_reason,
                "protected_band": pb_dict,
            },
            "protected_band": pb_dict,
            "post_mastering_verification": {
                "passes": post_pb_passes,
                "worst_band_energy_deviation_db": post_pb_worst_db,
                "fallback_applied": post_pb_fallback,
                "reason": post_pb_reason,
            },
            "review_timecodes": review_entries,
        }
        if time_range is not None:
            restoration_payload["time_range"] = [time_range[0], time_range[1]]

        payload = clean_report.model_dump()
        payload["input"] = MediaStats(
            path=orig_path_str,
            sha256=probe.sha256,
            sample_rate=sr,
            channels=original.channels,
            samples=original.samples,
            duration_s=original.duration_s,
            integrated_lufs=in_meas.integrated_lufs,
            true_peak_dbtp=in_meas.true_peak_dbtp,
        ).model_dump()
        payload["output"] = MediaStats(
            path=str(out_path),
            sha256=hash_file(tmp_final),
            sample_rate=enc_buf.sample_rate,
            channels=enc_buf.channels,
            samples=enc_buf.samples,
            duration_s=enc_buf.duration_s,
            integrated_lufs=out_meas.integrated_lufs,
            true_peak_dbtp=out_meas.true_peak_dbtp,
        ).model_dump()
        payload["restoration"] = restoration_payload
        updated_report = HawaVoCleanReport.model_validate(payload)
        emit_progress(on_progress, ProgressEvent("publish", 0.98, "Publishing master"))
        publish_output_generation(
            tmp_final,
            out_path,
            serialize_json_report(updated_report),
            generate_human_summary(updated_report),
            overwrite=bool(args.overwrite),
            clean_only=clean_only,
        )


def _strength_arg(value: str) -> float:
    try:
        parsed = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"invalid strength: {value!r}") from exc
    if not math.isfinite(parsed) or not 0.1 <= parsed <= 1.0:
        raise argparse.ArgumentTypeError("--strength must be finite and between 0.1 and 1.0")
    return parsed


def _cutoff_hz_arg(value: str) -> float:
    """``--cutoff-hz``: a finite, positive frequency.

    ``type=float`` accepted ``nan`` and ``inf`` because Python's float() does.
    ``nan`` then survived the detector's clamp -- every comparison against it
    is False -- and reached the report as a value ``json.dumps`` refuses to
    emit, so a single typo produced an unwritable report at the very end of a
    full run. ``inf``, ``0`` and negatives were silently clamped to a bound the
    user never asked for.
    """
    try:
        hz = float(value)
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"--cutoff-hz must be a frequency in Hz, got {value!r}"
        ) from None
    if not math.isfinite(hz) or hz <= 0.0:
        raise argparse.ArgumentTypeError(
            f"--cutoff-hz must be a finite positive frequency in Hz, got {value!r}"
        )
    return hz


def _passes_arg(value: str) -> int | str:
    """``--passes``: an integer 1..4 or 'auto'. Anything else is refused."""
    if value == "auto":
        return "auto"
    try:
        n = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"--passes must be an integer 1..{MAX_PASSES} or 'auto', got {value!r}"
        ) from None
    if not 1 <= n <= MAX_PASSES:
        raise argparse.ArgumentTypeError(
            f"--passes must be an integer 1..{MAX_PASSES} or 'auto', got {value!r}"
        )
    return n


_AUDIO_SUFFIXES = {
    ".wav",
    ".wave",
    ".mp4",
    ".m4a",
    ".mp3",
    ".flac",
    ".aif",
    ".aiff",
    ".aifc",
}


def _clean_stem(path: Path) -> str:
    """Strip stacked audio suffixes: 'Flute 09.m4a.mp4' -> 'Flute 09'."""
    name = path.name
    while True:
        stem, dot, ext = name.rpartition(".")
        if dot and f".{ext.lower()}" in _AUDIO_SUFFIXES and stem:
            name = stem
        else:
            return name


def cmd_batch_worker(_args: argparse.Namespace) -> int:
    """The long-lived side of ``batch``. Not for hand use.

    Reads one JSON request per line on stdin, publishes that file, writes one
    JSON reply per line on a private duplicate of stdout. Everything else —
    logs, tracebacks, a library banner, anything the spawned enhancement
    workers print on the fd 1 they inherit — is pushed onto stderr by
    :class:`_JsonLineSink`, which the parent captures to a file, because a pipe
    nobody drains is a deadlock waiting for a chatty run. Without that, one
    stray ``print`` three processes down would arrive as a protocol line.

    It keeps its enhancement pool warm between files (:func:`set_pool_reuse`),
    which is the whole point: the model is the same object for every file in
    the batch instead of being loaded 77 times.
    """
    from hawavoclean.enhancement.worker import set_pool_reuse, shutdown_pool_cache

    sink = _JsonLineSink()
    set_pool_reuse(True)
    try:
        sink.emit({"event": "ready"})
        for raw in sys.stdin:
            raw = raw.strip()
            if not raw:
                continue
            reply: dict[str, Any]
            try:
                req = json.loads(raw)
            except ValueError as e:
                sink.emit({"ok": False, "code": int(ExitCode.INVALID_USER_INPUT), "error": str(e)})
                continue
            if req.get("op") == "quit":
                break
            try:
                run_pipeline(
                    input_path=req["input"],
                    output_path=req["output"],
                    profile=req["profile"],
                    overwrite=bool(req.get("overwrite", False)),
                    mode=str(req.get("mode", "natural")),
                    speaker_id=req.get("speaker_id"),
                    cutoff=str(req.get("cutoff", "auto")),
                    cutoff_hz=req.get("cutoff_hz"),
                    profiles_dir=_resolve_profiles_dir(req.get("profiles_dir")),
                    clean_only=bool(req.get("clean_only", False)),
                    allow_research_restore=bool(req.get("allow_research_restore", False)),
                )
                reply = {"ok": True}
            except HawaVoCleanError as e:
                reply = {"ok": False, "code": int(e.exit_code), "error": f"{e}"}
            except Exception as e:
                reply = {
                    "ok": False,
                    "code": int(ExitCode.PUBLICATION_FAILURE),
                    "error": f"{type(e).__name__}: {e}",
                }
            sink.emit(reply)
    finally:
        shutdown_pool_cache()
        sink.close()
    return int(ExitCode.SUCCESS)


class _BatchChild:
    """One warm child process, restarted whenever it stops being trustworthy.

    The per-file child existed for isolation — a stuck decoder, a wedged
    model or a segfault must cost one file, not the batch — and that is kept
    exactly: every file still runs under a hard deadline in a process the
    parent can kill, and a breach kills the whole process group and starts a
    new child. What is dropped is the part isolation never needed, which is
    reloading the interpreter and the enhancement core for every file
    (measured at 1.5-2.0 s per file, most of it model load).

    A child is discarded, never reused, after a deadline breach or an
    unexpected exit: the next file gets a process whose state nobody has to
    reason about.
    """

    def __init__(self, env: dict[str, str] | None = None) -> None:
        self._proc: subprocess.Popen[str] | None = None
        self._supervisor: ProcessSupervisor | None = None
        self._lines: queue.Queue[str | None] = queue.Queue()
        self._reader: threading.Thread | None = None
        self._stderr_path: Path | None = None
        self._env = env
        self.spawns = 0

    def _spawn(self) -> None:
        self.close()
        self._stderr_path = Path(tempfile.mkstemp(prefix="hawavoclean-batch-", suffix=".log")[1])
        err = open(self._stderr_path, "w", encoding="utf-8")  # noqa: SIM115 - owned by the child
        try:
            self._supervisor = ProcessSupervisor.spawn(
                [sys.executable, "-m", "hawavoclean.cli", "batch-worker"],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=err,
                text=True,
                # child_env: a batch killed with SIGKILL cannot reap this
                # child, so the child is told whose death to watch for.
                env=child_env(self._env),
            )
            self._proc = self._supervisor.process
        finally:
            err.close()
        self.spawns += 1
        self._lines = queue.Queue()
        self._reader = threading.Thread(target=self._pump, args=(self._proc,), daemon=True)
        self._reader.start()

    def _pump(self, proc: subprocess.Popen[str]) -> None:
        try:
            assert proc.stdout is not None
            for line in proc.stdout:
                self._lines.put(line)
        finally:
            self._lines.put(None)  # EOF sentinel: the child is gone

    def _await_line(self, deadline: float) -> str | None:
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return None
            try:
                line = self._lines.get(timeout=min(remaining, 0.5))
            except queue.Empty:
                continue
            if line is None:
                raise EOFError("batch worker exited")
            line = line.strip()
            if line:
                return line

    def _await_reply(self, deadline: float) -> dict[str, Any] | None:
        """The next JSON object the child sends, or ``None`` at the deadline.

        Anything on the pipe that is not a JSON object did not come from the
        protocol — it is output that escaped onto fd 1 somewhere below — and
        it is dropped rather than allowed to fail the file it arrived during.
        """
        while True:
            line = self._await_line(deadline)
            if line is None:
                return None
            try:
                parsed = json.loads(line)
            except ValueError:
                logger.debug("batch worker wrote a non-protocol line: %.120s", line)
                continue
            if isinstance(parsed, dict):
                return parsed

    def stderr_tail(self) -> str:
        if self._stderr_path is None or not self._stderr_path.exists():
            return "no output"
        lines = [
            ln for ln in self._stderr_path.read_text(errors="replace").splitlines() if ln.strip()
        ]
        return lines[-1][-160:] if lines else "no output"

    def run(
        self,
        src: Path,
        dest: Path,
        profile: str,
        overwrite: bool,
        timeout_s: float,
        mode: str = "natural",
        speaker_id: str | None = None,
        cutoff: str = "auto",
        cutoff_hz: float | None = None,
        profiles_dir: str | Path | None = None,
        clean_only: bool = False,
        allow_research_restore: bool = False,
    ) -> str:
        deadline = time.monotonic() + timeout_s
        try:
            if self._proc is None or self._proc.poll() is not None:
                self._spawn()
                if self._await_reply(deadline) is None:
                    raise TimeoutError
            assert self._proc is not None and self._proc.stdin is not None
            payload: dict[str, Any] = {
                "input": str(src),
                "output": str(dest),
                "profile": profile,
                "overwrite": overwrite,
                "mode": mode,
                "speaker_id": speaker_id,
                "cutoff": cutoff,
                "cutoff_hz": cutoff_hz,
                "profiles_dir": str(_resolve_profiles_dir(profiles_dir)),
                "clean_only": clean_only,
                "allow_research_restore": allow_research_restore,
            }
            self._proc.stdin.write(json.dumps(payload) + "\n")
            self._proc.stdin.flush()
            reply = self._await_reply(deadline)
            if reply is None:
                raise TimeoutError
        except TimeoutError:
            self.close()
            return f"FAILED: timed out after {timeout_s:.0f}s (killed; batch continued)"
        except (EOFError, BrokenPipeError, OSError):
            tail = self.stderr_tail()
            code = self._proc.poll() if self._proc is not None else None
            self.close()
            return f"FAILED (exit {code}): {tail}"
        if not reply.get("ok"):
            return f"FAILED (exit {reply.get('code')}): {str(reply.get('error', ''))[-160:]}"
        return _summarize_published(dest)

    def close(self) -> None:
        proc, self._proc = self._proc, None
        supervisor, self._supervisor = self._supervisor, None
        if proc is not None:
            with contextlib.suppress(Exception):
                if proc.stdin is not None:
                    proc.stdin.close()
            if supervisor is not None:
                # Give the worker and its warm model pool a short cleanup
                # window, then end the complete POSIX group / Windows job.
                with contextlib.suppress(Exception):
                    supervisor.terminate_tree(0.5)
                supervisor.close(kill_remaining=True)
            elif proc.poll() is None:  # defensive for a partially initialized instance
                with contextlib.suppress(Exception):
                    proc.kill()
            with contextlib.suppress(Exception):
                proc.wait(timeout=5.0)
        reader, self._reader = self._reader, None
        if reader is not None:
            reader.join(timeout=2.0)
        if proc is not None:
            for stream in (proc.stdout, proc.stderr):
                if stream is not None:
                    with contextlib.suppress(Exception):
                        stream.close()
        if self._stderr_path is not None:
            path, self._stderr_path = self._stderr_path, None
            with contextlib.suppress(OSError):
                path.unlink()


#: The batch's warm child. Module-level so a batch (and the tests that call
#: ``_run_one_isolated`` directly) share one, and so atexit can end it.
_batch_child = _BatchChild()
atexit.register(_batch_child.close)


def _summarize_published(dest: Path) -> str:
    """The one-line status of a file that published successfully."""
    report_path = dest.parent / f"{dest.stem}.hawavoclean.json"
    if report_path.exists():
        try:
            rep = json.loads(report_path.read_text(encoding="utf-8"))
            summ = rep["summary"]
            return (
                f"ok: {summ['enhanced']}/{summ['units_total']} units enhanced, "
                f"{rep['output']['integrated_lufs']:.1f} LUFS"
            )
        except Exception as e:
            return f"FAILED: published but report unreadable ({type(e).__name__})"
    if dest.exists() and dest.stat().st_size > 0:
        return f"ok: published clean master ({dest.stat().st_size / (1024 * 1024):.1f} MB)"
    return "FAILED: output file missing after publish"


def _run_one_isolated(
    src: Path,
    dest: Path,
    profile: str,
    overwrite: bool,
    timeout_s: float,
    mode: str = "natural",
    speaker_id: str | None = None,
    cutoff: str = "auto",
    cutoff_hz: float | None = None,
    profiles_dir: str | Path | None = None,
    clean_only: bool = False,
    allow_research_restore: bool = False,
) -> str:
    """Process one file in a child process under a hard deadline."""
    return _batch_child.run(
        src=src,
        dest=dest,
        profile=profile,
        overwrite=overwrite,
        timeout_s=timeout_s,
        mode=mode,
        speaker_id=speaker_id,
        cutoff=cutoff,
        cutoff_hz=cutoff_hz,
        profiles_dir=_resolve_profiles_dir(profiles_dir),
        clean_only=clean_only,
        allow_research_restore=allow_research_restore,
    )


def cmd_batch(args: argparse.Namespace) -> int:
    """Process many files; one failure never aborts the rest.

    Each file gets its own pipeline run, output, and audit report. The
    summary names every failure; the exit code is non-zero if any file
    failed, so scripts cannot mistake a partial batch for a clean one.
    """
    out_dir = Path(args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    inputs: list[Path] = []
    for raw in args.inputs:
        candidate = Path(raw)
        if candidate.is_file():
            inputs.append(candidate)
        elif candidate.is_dir():
            for child in sorted(candidate.iterdir()):
                if (
                    child.is_file()
                    and child.suffix.lower() in _AUDIO_SUFFIXES
                    and not child.name.startswith(".")
                ):
                    inputs.append(child)
        else:
            print(f"[SKIP] not an audio file or directory: {candidate}")

    if not inputs:
        exit_with_code(ExitCode.INVALID_USER_INPUT, "No input files to process.")

    # Two inputs that clean to the same stem ('a.wav' and 'a.m4a') would
    # silently overwrite (or silently skip) each other. Refuse up front.
    dest_to_srcs: dict[Path, list[Path]] = {}
    for src in inputs:
        dest_to_srcs.setdefault(out_dir / f"{_clean_stem(src)}{args.suffix}.wav", []).append(src)
    collisions = {d: srcs for d, srcs in dest_to_srcs.items() if len(srcs) > 1}
    if collisions:
        lines = [
            f"  {d.name}  <-  {', '.join(x.name for x in srcs)}" for d, srcs in collisions.items()
        ]
        exit_with_code(
            ExitCode.INVALID_USER_INPUT,
            "Output name collision: these inputs would write the same file:\n"
            + "\n".join(lines)
            + "\nRename the inputs or run them in separate batches.",
        )

    mode = getattr(args, "mode", "natural")
    speaker_id = getattr(args, "speaker_id", None)
    clean_only = bool(getattr(args, "clean_only", False))
    allow_research_restore = (
        bool(getattr(args, "allow_research_restore", False))
        or os.environ.get("HAWAVOCLEAN_ALLOW_RESEARCH_RESTORE") == "1"
    )
    if mode == "restore":
        if not speaker_id:
            exit_with_code(
                ExitCode.INVALID_USER_INPUT,
                "Restore mode requires an explicit --speaker-id <ID>",
            )
        if args.profile != "development" and not allow_research_restore:
            exit_with_code(
                ExitCode.INVALID_USER_INPUT,
                f"Production restoration capability is BLOCKED for profile '{args.profile}': No qualified signed "
                f"Sorani Restore pack is installed. Loose research checkpoints and profiles are quarantined "
                f"behind research boundaries and cannot enter a production job or report (pass "
                f"--allow-research-restore or use --profile development for research evaluation).",
            )

    results: list[tuple[str, str]] = []
    failed = 0
    try:
        for i, src in enumerate(inputs, 1):
            dest = out_dir / f"{_clean_stem(src)}{args.suffix}.wav"
            if dest.exists() and args.skip_existing:
                results.append((src.name, "skipped (exists)"))
                print(f"[{i}/{len(inputs)}] SKIP {src.name} (output exists)")
                continue
            print(f"[{i}/{len(inputs)}] {src.name} -> {dest.name}")
            if mode != "natural" or speaker_id is not None:
                status = _run_one_isolated(
                    src,
                    dest,
                    args.profile,
                    args.overwrite or args.skip_existing,
                    args.per_file_timeout_s,
                    mode=mode,
                    speaker_id=speaker_id,
                    cutoff=getattr(args, "cutoff", "auto"),
                    cutoff_hz=getattr(args, "cutoff_hz", None),
                    profiles_dir=_resolve_profiles_dir(getattr(args, "profiles_dir", None)),
                    clean_only=clean_only,
                    allow_research_restore=allow_research_restore,
                )
            else:
                status = _run_one_isolated(
                    src,
                    dest,
                    args.profile,
                    args.overwrite or args.skip_existing,
                    args.per_file_timeout_s,
                    clean_only=clean_only,
                )
            if not status.startswith("ok"):
                failed += 1
            results.append((src.name, status))
    finally:
        # The warm child outlives files, never the batch — including when the
        # batch ends on Ctrl-C.
        _batch_child.close()

    print("================================================================================")
    print(f"BATCH SUMMARY: {len(inputs) - failed}/{len(inputs)} succeeded")
    for name, status in results:
        print(f"  {name}: {status}")
    print("================================================================================")
    return int(ExitCode.SUCCESS if failed == 0 else ExitCode.PUBLICATION_FAILURE)


def cmd_verify(args: argparse.Namespace) -> int:
    """Check an output audio master against its JSON report.

    Two different strengths of answer come out of this, and the caller is
    told which one they got. When a committed publication bundle sits beside
    the audio, the generation's own digests anchor the check and a report
    edited in step with the audio is caught. With no bundle -- a moved or
    hand-assembled pair -- the report is taken as given, and all that can be
    established is that the two agree with each other. Both used to print the
    same "VERIFICATION PASSED" and exit 0, so a pair an attacker had rewritten
    was indistinguishable from an anchored one.
    """
    public_audio = public_output_path(args.output)
    public_report = public_output_path(args.report)
    expected_report = publication_paths(public_audio).json
    committed = (
        resolve_committed_publication(public_audio) if public_report == expected_report else None
    )
    if committed is None:
        audio_path = public_audio.resolve()
        report_path = public_report.resolve()
    else:
        audio_path, report_path, _ = committed

    if not audio_path.exists():
        exit_with_code(ExitCode.INVALID_USER_INPUT, f"Audio file not found: {audio_path}")

    if not report_path.exists():
        exit_with_code(ExitCode.INVALID_USER_INPUT, f"Report file not found: {report_path}")

    try:
        report = load_json_report(report_path)
    except Exception as e:
        exit_with_code(ExitCode.PUBLICATION_FAILURE, f"Failed to load or validate JSON report: {e}")

    # Check SHA-256
    actual_sha256 = hash_file(audio_path)
    if actual_sha256 != report.output.sha256:
        exit_with_code(
            ExitCode.PUBLICATION_FAILURE,
            f"Checksum mismatch for {audio_path}: expected {report.output.sha256}, "
            f"got {actual_sha256}",
        )

    # Check sample structure
    try:
        media = probe_audio(audio_path)
    except Exception as e:
        exit_with_code(ExitCode.PUBLICATION_FAILURE, f"Cannot probe verified audio: {e}")

    if media.samples != report.output.samples:
        exit_with_code(
            ExitCode.PUBLICATION_FAILURE,
            f"Sample count mismatch: expected {report.output.samples}, got {media.samples}",
        )

    if media.sample_rate != report.output.sample_rate:
        exit_with_code(
            ExitCode.PUBLICATION_FAILURE,
            f"Sample rate mismatch: expected {report.output.sample_rate}, got {media.sample_rate}",
        )

    if media.channels != report.output.channels:
        exit_with_code(
            ExitCode.PUBLICATION_FAILURE,
            f"Channels mismatch: expected {report.output.channels}, got {media.channels}",
        )

    # Check loudness and peak bounds against the -1.0 dBTP ceiling
    data, sr = sf.read(str(audio_path), dtype="float32", always_2d=True)
    loudness = measure_loudness_and_peaks(data.T, sr)

    if report.output.true_peak_dbtp is not None and loudness.true_peak_dbtp > -1.0:
        exit_with_code(
            ExitCode.PUBLICATION_FAILURE,
            f"True peak {loudness.true_peak_dbtp:.3f} dBTP exceeds ceiling -1.0 dBTP",
        )

    print("================================================================================")
    print(f"VERIFICATION PASSED: {audio_path}")
    if committed is None:
        print("  Anchored by:         nothing — no committed publication bundle was found")
        print("                       beside this audio, so the report was taken as given.")
        print("                       A report edited together with the audio would still")
        print("                       pass. Verify the file where it was published to get")
        print("                       the generation digests behind this answer.")
    else:
        print("  Anchored by:         the committed generation's own digests")
    print(f"  SHA-256:             {actual_sha256}")
    print(f"  Samples:             {media.samples:,}")
    print(f"  Integrated Loudness: {loudness.integrated_lufs:.1f} LUFS")
    print(f"  True Peak:           {loudness.true_peak_dbtp:.1f} dBTP")
    if report.restoration:
        print(f"  Restoration Mode:    {report.restoration.get('mode')}")
        print(f"  Restored Speaker:    {report.restoration.get('speaker_id')}")
        model_name = report.restoration.get("restorer", {}).get("name")
        if model_name:
            print(f"  Restorer Model:      {model_name}")
        cutoff_val = report.restoration.get("bandwidth", {}).get("effective_cutoff_hz")
        if cutoff_val is not None:
            print(f"  Effective Cutoff:    {cutoff_val:.1f} Hz")
    print("================================================================================")
    return int(ExitCode.SUCCESS)


def _processing_record_payload(
    record: ProcessingRecord, *, event: str, operation: str
) -> dict[str, object]:
    """Return the stable, one-line JSON result for Processing Record commands."""

    return {
        "schema_version": 1,
        "event": event,
        "operation": operation,
        "path": str(record.path),
        "archive_sha256": record.archive_sha256,
        "content_sha256": record.content_sha256,
        "master_sha256": record.master_sha256,
        "report_sha256": record.report_sha256,
        "summary_sha256": record.summary_sha256,
        "total_uncompressed_bytes": record.total_uncompressed_bytes,
        "internal_hashes_verified": True,
        "authenticated_publisher": record.authenticated_publisher,
        "key_id": record.key_id,
        "signature_sha256": record.signature_sha256,
    }


def _emit_processing_record_result(
    record: ProcessingRecord, *, event: str, operation: str, json_output: bool
) -> None:
    payload = _processing_record_payload(record, event=event, operation=operation)
    if json_output:
        sys.stdout.write(
            json.dumps(
                payload,
                sort_keys=True,
                separators=(",", ":"),
                ensure_ascii=False,
                allow_nan=False,
            )
            + "\n"
        )
        return

    action_map = {"create": "CREATED", "verify": "VERIFIED", "sign": "SIGNED"}
    action = action_map.get(operation, operation.upper())
    print("================================================================================")
    print(f"FULL PROCESSING RECORD {action}: {record.path}")
    print(f"  Archive SHA-256:        {record.archive_sha256}")
    print(f"  Content SHA-256:        {record.content_sha256}")
    print(f"  Uncompressed bytes:     {record.total_uncompressed_bytes:,}")
    print("  Internal hashes:        VERIFIED")
    if record.authenticated_publisher:
        print(f"  Publisher authentication: VERIFIED (key_id: {record.key_id})")
    elif record.key_id is not None:
        print(f"  Publisher authentication: UNVERIFIED (signed by key_id: {record.key_id})")
    else:
        print("  Publisher authentication: ABSENT (integrity-only archive, not a signature)")
    print("================================================================================")


def _parse_private_key(value: str) -> bytes:
    p = Path(value)
    if p.is_file():
        raw = p.read_bytes()
        if len(raw) == 32:
            return raw
        try:
            text = raw.decode("utf-8").strip()
            decoded = bytes.fromhex(text)
            if len(decoded) == 32:
                return decoded
        except Exception:
            pass
        raise PublicationError(
            f"Private key file {value} must contain 32 raw bytes or 64 hex characters"
        )
    try:
        decoded = bytes.fromhex(value.strip())
        if len(decoded) == 32:
            return decoded
    except Exception:
        pass
    raise PublicationError(
        "Private key must be a 64-character hex string or path to a 32-byte private key file"
    )


def _parse_trusted_key_item(spec: str) -> list[RecordTrustedKey]:
    spec = spec.strip()
    spec_path = Path(spec)
    if spec_path.is_file():
        try:
            content = spec_path.read_text(encoding="utf-8")
            data = json.loads(content)
        except Exception:
            data = None
        if isinstance(data, list):
            keys: list[RecordTrustedKey] = []
            for item in data:
                if isinstance(item, dict):
                    keys.append(
                        RecordTrustedKey.from_hex(
                            key_id=str(item["key_id"]),
                            public_key_hex=str(item["public_key_hex"]),
                            revoked=bool(item.get("revoked", False)),
                        )
                    )
            return keys
        elif isinstance(data, dict) and "keys" in data and isinstance(data["keys"], list):
            keys = []
            for item in data["keys"]:
                if isinstance(item, dict):
                    keys.append(
                        RecordTrustedKey.from_hex(
                            key_id=str(item["key_id"]),
                            public_key_hex=str(item["public_key_hex"]),
                            revoked=bool(item.get("revoked", False)),
                        )
                    )
            return keys

    revoked = False
    if spec.startswith("revoked:"):
        revoked = True
        spec = spec[len("revoked:") :]

    if ":" not in spec:
        raise PublicationError(
            f"Invalid trusted key specification {spec!r}: expected '[revoked:]KEY_ID:HEX_OR_FILE'"
        )
    key_id, material = spec.split(":", 1)
    material_path = Path(material)
    if material_path.is_file():
        raw = material_path.read_bytes()
        if len(raw) == 32:
            return [RecordTrustedKey(key_id=key_id, public_key_bytes=raw, revoked=revoked)]
        try:
            text = raw.decode("utf-8").strip()
            return [RecordTrustedKey.from_hex(key_id=key_id, public_key_hex=text, revoked=revoked)]
        except Exception as exc:
            raise PublicationError(f"Invalid public key in file {material}: {exc}") from exc
    return [RecordTrustedKey.from_hex(key_id=key_id, public_key_hex=material, revoked=revoked)]


def _parse_trust_store(specs: Sequence[str] | None) -> RecordTrustStore | None:
    if not specs:
        return None
    keys: list[RecordTrustedKey] = []
    for spec in specs:
        keys.extend(_parse_trusted_key_item(spec))
    return RecordTrustStore(keys)


def cmd_record_create(args: argparse.Namespace) -> int:
    """Create and atomically publish a portable Full Processing Record ZIP."""

    has_key_id = getattr(args, "signing_key_id", None) is not None
    has_private_key = getattr(args, "signing_private_key", None) is not None
    if has_key_id != has_private_key:
        raise PublicationError(
            "Both --signing-key-id and --signing-private-key must be provided to sign a record"
        )
    private_key = _parse_private_key(args.signing_private_key) if has_private_key else None
    trust_store = _parse_trust_store(getattr(args, "trusted_keys", None))

    try:
        record = create_processing_record(
            master_path=args.master,
            report_path=args.report,
            summary_path=args.summary,
            destination=args.output,
            overwrite=bool(args.overwrite),
            signing_key_id=args.signing_key_id,
            signing_private_key=private_key,
            trust_store=trust_store,
        )
    except HawaVoCleanError:
        raise
    except (OSError, ValueError) as error:
        raise PublicationError(f"Cannot create Full Processing Record: {error}") from error
    _emit_processing_record_result(
        record,
        event="processing_record_created",
        operation="create",
        json_output=bool(args.record_json),
    )
    return int(ExitCode.SUCCESS)


def cmd_record_verify(args: argparse.Namespace) -> int:
    """Verify the closed archive, internal hashes, and report/master binding."""

    trust_store = _parse_trust_store(getattr(args, "trusted_keys", None))
    try:
        record = verify_processing_record(
            args.record,
            trust_store=trust_store,
            require_authenticated=bool(getattr(args, "require_authenticated", False)),
        )
    except HawaVoCleanError:
        raise
    except (OSError, ValueError) as error:
        raise PublicationError(f"Cannot verify Full Processing Record: {error}") from error
    _emit_processing_record_result(
        record,
        event="processing_record_verified",
        operation="verify",
        json_output=bool(args.record_json),
    )
    return int(ExitCode.SUCCESS)


def cmd_record_sign(args: argparse.Namespace) -> int:
    """Sign an existing Full Processing Record with an Ed25519 publisher key."""

    private_key = _parse_private_key(args.private_key)
    trust_store = _parse_trust_store(getattr(args, "trusted_keys", None))
    try:
        record = sign_processing_record(
            archive_path=args.record,
            key_id=args.key_id,
            private_key=private_key,
            destination=args.output,
            overwrite=bool(args.overwrite),
            trust_store=trust_store,
        )
    except HawaVoCleanError:
        raise
    except (OSError, ValueError) as error:
        raise PublicationError(f"Cannot sign Full Processing Record: {error}") from error
    _emit_processing_record_result(
        record,
        event="processing_record_signed",
        operation="sign",
        json_output=bool(args.record_json),
    )
    return int(ExitCode.SUCCESS)


def _emit_processing_record_error(args: argparse.Namespace, error: HawaVoCleanError) -> bool:
    """Emit one machine-readable error when a record command requested JSON."""

    if getattr(args, "command", None) != "record" or not getattr(args, "record_json", False):
        return False
    payload = {
        "schema_version": 1,
        "event": "processing_record_error",
        "operation": getattr(args, "record_action", "unknown"),
        "error": {
            "code": error.exit_code.name,
            "exit_code": int(error.exit_code),
            "message": str(error),
        },
    }
    sys.stdout.write(
        json.dumps(
            payload,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )
        + "\n"
    )
    return True


def cmd_audit_models(_args: argparse.Namespace) -> int:
    """Verify provenance for every registered core: params hash, weights
    digests, license allowlist, calibration integrity.

    Exits non-zero on any verification failure — an audit that cannot fail
    is not an audit.
    """
    policy_path = models_dir() / "license-policy.toml"
    calib_path = models_dir() / "guard-calibration.json"

    failures: list[str] = []

    print("================================================================================")
    print("                      HAWAVOCLEAN - MODEL AUDIT                          ")
    print("================================================================================")

    if not policy_path.exists():
        failures.append(f"license policy missing: {policy_path}")
        allowed: list[str] = []
    else:
        with open(policy_path, "rb") as f:
            allowed = list(tomllib.load(f).get("allowed_licenses", []))

    for core_id, registration in CORE_REGISTRY.items():
        lock_path = models_dir() / registration.lock_filename
        print(f"Core: {core_id}")
        if not lock_path.exists():
            failures.append(f"{core_id}: lockfile missing: {lock_path}")
            continue
        with open(lock_path, "rb") as f:
            lock = tomllib.load(f)

        print(f"  Algorithm:      {lock.get('algorithm')}")
        print(f"  Code license:   {lock.get('code_license')}")

        # 1a. Params hash matches the implemented core
        actual = registration.implementation_params_hash()
        if lock.get("params_hash") != actual:
            failures.append(
                f"{core_id}: params_hash mismatch: lockfile "
                f"{str(lock.get('params_hash'))[:16]}... vs implementation {actual[:16]}..."
            )
        else:
            print(f"  Params hash:    {actual[:16]}... [VERIFIED against implementation]")

        # 1b. The lock's own tables must reconstruct params_hash
        payload: dict[str, object] = dict(lock.get("params", {}))
        weight_table = {str(k): str(v) for k, v in dict(lock.get("weight_sha256", {})).items()}
        if weight_table:
            payload["weights_sha256"] = weight_table
        if hash_json_canonical(payload) != lock.get("params_hash"):
            failures.append(
                f"{core_id}: lock tables do not recompute to params_hash "
                "(the lockfile has been hand-edited)"
            )
        else:
            print("  Lock tables:    recompute to params_hash [VERIFIED]")

        # 2. Licenses must be allowlisted
        for key in ("code_license", "model_license", "wpe_license"):
            lic = lock.get(key)
            if lic is None:
                continue
            if allowed and str(lic) not in allowed:
                failures.append(f"{core_id}: {key} {lic!r} is not in the allowlist {allowed}")
            elif allowed:
                print(f"  License check:  {key}={lic!r} allowlisted [VERIFIED]")

        # 3. Weights digests must resolve against the files on disk
        for fname, digest in weight_table.items():
            candidate = models_dir() / str(fname)
            if not candidate.exists():
                failures.append(f"{core_id}: declared weights file missing: {fname}")
            elif hash_file(candidate) != digest:
                failures.append(f"{core_id}: weights digest mismatch for {fname}")
            else:
                print(f"  Weights:        {fname} [VERIFIED]")

    # 4. Calibration artifact integrity
    if calib_path.exists():
        try:
            calib = load_calibration_artifact(calib_path)
            if calib["calibration_id"] != hash_json_canonical(calib["thresholds"]):
                failures.append("calibration_id does not recompute from thresholds")
            else:
                print(f"Calibration:      {calib['calibration_id'][:16]}... [VERIFIED]")
        except Exception as e:
            failures.append(f"calibration artifact unreadable: {e}")
    else:
        failures.append(f"calibration artifact missing: {calib_path}")

    print("================================================================================")
    if failures:
        for fmsg in failures:
            print(f"[FAIL] {fmsg}")
        print("Audit status: FAILED")
        return int(ExitCode.PREFLIGHT_FAILURE)
    print("Audit status: ALL PROVENANCE CHECKS VERIFIED")
    return int(ExitCode.SUCCESS)


def cmd_calibrate(args: argparse.Namespace) -> int:
    """Measure guard accept/revert rates over a calibration corpus."""
    from hawavoclean.eval.calibrate import run_calibration

    print(f"Measuring guard rates over manifest: {args.manifest}")
    res = run_calibration(
        manifest_path=args.manifest,
        output_calibration_path=args.output,
        corruption_profile=args.corruption_profile,
    )
    m = res["measured"]
    print(f"Calibration measured and written to: {args.output}")
    print(f"  Corpus items:        {m['item_count']}")
    print(
        f"  False accept rate:   {res['metrics']['calibration_false_accept_rate']:.4f} "
        f"({m['corrupted_accepted']}/{m['corrupted_evaluations']} corrupted accepted)"
    )
    print(
        f"  False revert rate:   {res['metrics']['calibration_false_revert_rate']:.4f} "
        f"({m['benign_rejected']}/{m['benign_evaluations']} benign rejected)"
    )
    return int(ExitCode.SUCCESS)


def cmd_eval(args: argparse.Namespace) -> int:
    """Run automated acceptance gates on an acceptance dataset."""
    from hawavoclean.eval.acceptance import evaluate_acceptance_gates

    print(f"Evaluating acceptance gates against manifest: {args.manifest}")
    res = evaluate_acceptance_gates(
        manifest_path=args.manifest,
        output_dir=args.output_dir,
    )
    passed = res["release_gate_status"] == "PASSED"
    print(f"Acceptance Evaluation Outcome: {res['release_gate_status']}")
    print(f"  Passed Items: {res['passed_items']} / {res['total_items']}")
    print(f"  Enhanced speech units: {res['speech_units_enhanced']} / {res['speech_units_total']}")
    for item in res["results"]:
        if not item["passed"]:
            for f in item["failures"]:
                print(f"  [FAIL] {item['id']}: {f}")
    for f in res["corpus_failures"]:
        print(f"  [FAIL] corpus: {f}")
    return int(ExitCode.SUCCESS if passed else ExitCode.PUBLICATION_FAILURE)


def cmd_benchmark(args: argparse.Namespace) -> int:
    """Execute the measured benchmark over a corpus."""
    from hawavoclean.research.benchmark import run_benchmark

    print(f"Running benchmark against manifest: {args.manifest}")
    res = run_benchmark(
        manifest_path=args.manifest,
        output_report_path=args.output,
    )
    m = res["measured"]
    print(f"Benchmark complete. Report written to: {args.output}")
    print(f"  Units enhanced: {m['units_enhanced']} / {m['units_total']}")
    print(f"  Real-time factor: {m['real_time_factor']:.3f}")
    return int(ExitCode.SUCCESS)


def cmd_blind_abx(args: argparse.Namespace) -> int:
    """Generate randomized blind listening test trial sheet."""
    from hawavoclean.eval.blind_abx import generate_blind_trial_manifest

    print(f"Generating Blind ABX Listening Trial Sheet from manifest: {args.manifest}")
    out = generate_blind_trial_manifest(
        system_a_manifest=args.manifest,
        system_b_manifest=args.manifest_b or args.manifest,
        output_sheet_path=args.output,
    )
    print(f"Blind ABX Session created: {out}")
    return int(ExitCode.SUCCESS)


def cmd_metrics(args: argparse.Namespace) -> int:
    """Compute standard SE quality metrics (PESQ, ESTOI, SI-SNR, LSD) on a pair."""
    from hawavoclean.eval.metrics import compute_corpus_metrics, compute_metrics

    if args.corpus:
        # Corpus mode: JSON file with list of {"reference": ..., "candidate": ...}
        corpus_data = json.loads(Path(args.corpus).read_text())
        pairs = [(p["reference"], p["candidate"]) for p in corpus_data]
        report = compute_corpus_metrics(pairs, output_path=args.output)
        agg = report["aggregate"]
        print(f"Corpus metrics ({report['total_pairs']} pairs):")
        for name in ("pesq_wb", "estoi", "si_snr_db", "lsd_db", "separation_db"):
            stats = agg.get(name)
            if stats:
                print(f"  {name:15s}  mean={stats['mean']:.4f}  std={stats['std']:.4f}")
            else:
                print(f"  {name:15s}  (not available)")
    else:
        if not args.reference or not args.candidate:
            print("Error: provide --reference and --candidate, or --corpus")
            return int(ExitCode.PREFLIGHT_FAILURE)
        m = compute_metrics(args.reference, args.candidate)
        result = {
            "pesq_wb": m.pesq_wb,
            "estoi": m.estoi,
            "si_snr_db": m.si_snr_db,
            "lsd_db": m.lsd_db,
            "separation_db": m.separation_db,
            "duration_s": m.duration_s,
            "compute_time_s": m.compute_time_s,
            "warnings": m.warnings,
        }
        if args.output:
            Path(args.output).write_text(json.dumps(result, indent=2) + "\n")
        print(f"PESQ (wb):    {m.pesq_wb or 'N/A'}")
        print(f"ESTOI:        {m.estoi or 'N/A'}")
        print(f"SI-SNR (dB):  {m.si_snr_db:.2f}")
        print(f"LSD (dB):     {m.lsd_db:.4f}")
        print(f"Separation:   {m.separation_db:.2f} dB")
        if m.warnings:
            for w in m.warnings:
                print(f"  [WARN] {w}")
    return int(ExitCode.SUCCESS)


def cmd_serve(args: argparse.Namespace) -> int:
    """Run the loopback HTTP engine bridge for the UI (docs/ui-contract.md)."""
    try:
        from hawavoclean.server.app import run_server
    except ImportError as e:
        exit_with_code(
            ExitCode.PREFLIGHT_FAILURE,
            f"The engine server needs the 'ui' extra ({e}). Install it with: uv sync --extra ui",
        )
    token = args.token
    if bool(args.token_stdin):
        # Native shells pass the bootstrap secret through a one-shot pipe so
        # it never appears in process listings, crash command lines, or launch
        # diagnostics. The bounded read also prevents a broken parent from
        # turning startup into an unbounded secret ingestion channel.
        raw = sys.stdin.readline(258)
        if len(raw) > 257 or (len(raw) == 257 and not raw.endswith(("\n", "\r"))):
            raise InvalidUserInputError("--token-stdin input exceeds 256 characters")
        token = raw.rstrip("\r\n")
    if token is None or not token or len(token) > 256:
        raise InvalidUserInputError("server token must contain 1-256 characters")
    ui_dir = Path(args.ui_dir).resolve() if args.ui_dir else None
    web_public = bool(getattr(args, "web_public", False))
    cors_origins = (
        tuple(part.strip() for part in str(args.cors_origins).split(",") if part.strip())
        if getattr(args, "cors_origins", None)
        else None
    )
    if web_public or cors_origins:
        return run_server(
            host=args.host,
            port=int(args.port),
            token=token,
            ui_dir=ui_dir,
            web_public=web_public,
            cors_origins=cors_origins,
        )
    return run_server(host=args.host, port=int(args.port), token=token, ui_dir=ui_dir)


def _install_signal_handlers() -> None:
    """Make SIGTERM unwind the stack like SIGINT does.

    A bare SIGTERM kills the process without running finally: blocks, which
    would orphan the isolated worker subprocess and skip workspace cleanup.
    Raising KeyboardInterrupt lets every cleanup path run; the exit code
    stays conventional (130).

    This handler is also the parent-death watchdog's escalation rung: a
    process spawned from a background job inherits ``SIGINT=SIG_IGN`` across
    exec, and in that topology the watchdog self-delivers SIGTERM instead —
    so this must be installed before the watchdog is armed.
    """
    import signal

    def _raise(_signum: int, _frame: object) -> None:
        raise KeyboardInterrupt

    with contextlib.suppress(Exception):
        signal.signal(signal.SIGTERM, _raise)


def main() -> None:
    """CLI entry point: one boundary turns KeyboardInterrupt into a clean exit.

    The interrupt may be a Ctrl-C mid-run, the SIGTERM handler above, or the
    parent-death watchdog's self-interrupt — which, when the spawner died
    before the child finished arming, can land anywhere in startup, including
    inside ``threading.Thread.start()``. Catching at the outermost frame is
    the only place that covers them all: "Interrupted." and the conventional
    130, never a raw traceback.
    """
    try:
        _main()
    except KeyboardInterrupt:
        sys.stderr.write("\nInterrupted.\n")
        sys.exit(130)


def _main() -> None:
    """Build the parser and dispatch (may raise KeyboardInterrupt)."""
    setup_logging()
    _install_signal_handlers()
    # Before argument parsing, let alone any work: everything above an armed
    # watchdog is time a killed parent's orphan spends unwatched.
    install_parent_death_watchdog()
    parser = argparse.ArgumentParser(
        prog="hawavoclean",
        description=(
            "HawaVoClean - dialogue audio cleanup (Wiener spectral denoising, "
            "spectral-change guarded finishing, BS.1770 mastering)"
        ),
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")

    subparsers = parser.add_subparsers(dest="command", required=True)

    # doctor
    p_doctor = subparsers.add_parser(
        "doctor", help="Run system preflight and dependency diagnostics"
    )
    p_doctor.set_defaults(func=cmd_doctor)

    # restore-doctor
    p_restore_doc = subparsers.add_parser(
        "restore-doctor", help="Run restoration preflight and profile diagnostics"
    )
    p_restore_doc.set_defaults(func=cmd_restore_doctor)

    # speaker-profile
    p_spk = subparsers.add_parser(
        "speaker-profile", help="Validate speaker profile metadata, consent, and embeddings"
    )
    p_spk_sub = p_spk.add_subparsers(dest="profile_action", required=True)
    p_spk_val = p_spk_sub.add_parser("validate", help="Validate speaker profile")
    p_spk_val.add_argument("profile_target", help="Path to profile.json or profiles directory")
    p_spk_val.set_defaults(func=cmd_speaker_profile)

    # enroll-speaker
    p_enroll = subparsers.add_parser(
        "enroll-speaker",
        help="Enroll a real speaker from production audio files",
    )
    p_enroll.add_argument(
        "--speaker-id",
        required=True,
        help="Machine-readable speaker ID (e.g., seidi_nursi)",
    )
    p_enroll.add_argument(
        "--display-name",
        default=None,
        help="Human-readable name (default: derived from speaker-id)",
    )
    p_enroll.add_argument(
        "--audio-dir",
        required=True,
        help="Directory containing clean WAV/FLAC files for this speaker",
    )
    p_enroll.add_argument(
        "--output-dir",
        default=None,
        help="Output profile directory (default: profiles/<speaker-id>/)",
    )
    p_enroll.add_argument(
        "--consent-note",
        default=None,
        help="Consent record note (default: producer enrollment)",
    )
    p_enroll.add_argument(
        "--consent-granted",
        action="store_true",
        default=False,
        help="Explicitly confirm speaker consent verification",
    )
    p_enroll.set_defaults(func=cmd_enroll_speaker)

    # restoration-benchmark
    p_rest_bench = subparsers.add_parser(
        "restoration-benchmark", help="Run restoration benchmark across cutoffs and models"
    )
    p_rest_bench.add_argument(
        "manifest", nargs="?", default=None, help="Path to benchmark manifest JSON"
    )
    p_rest_bench.add_argument(
        "--manifest", "-m", dest="manifest_opt", help="Path to benchmark manifest JSON"
    )
    p_rest_bench.add_argument(
        "--output", "-o", default="benchmark_results.json", help="Path to output JSON"
    )
    p_rest_bench.set_defaults(func=cmd_restoration_benchmark)

    # process
    p_proc = subparsers.add_parser("process", help="Process an audio file through HawaVoClean")
    p_proc.add_argument("input", help="Path to input audio file")
    p_proc.add_argument("--output", "-o", required=True, help="Path to output mastered WAV")
    p_proc.add_argument("--config", "-c", help="Path to custom TOML configuration")
    p_proc.add_argument("--profile", "-p", choices=PROFILE_CHOICES, default=None)
    p_proc.add_argument(
        "--mode",
        choices=["natural", "restore", "smart_safe"],
        default="natural",
        help="Processing mode: natural (default), restore, or smart_safe",
    )
    p_proc.add_argument(
        "--speaker-id",
        help="Required for restore mode: character speaker identifier (e.g. character_01)",
    )
    p_proc.add_argument(
        "--cutoff",
        choices=["auto", "manual"],
        default="auto",
        help="Cutoff detection mode: auto (default) or manual (requires --cutoff-hz)",
    )
    p_proc.add_argument(
        "--cutoff-hz",
        type=_cutoff_hz_arg,
        help="Explicit cutoff frequency in Hz (e.g. 7800.0); clamped to the detector range",
    )
    p_proc.add_argument(
        "--profiles-dir",
        default=None,
        help=(
            "Path to speaker profiles directory "
            "(default: $HAWAVOCLEAN_PROFILES_DIR, else the installed profiles tree)"
        ),
    )
    p_proc.add_argument(
        "--strength",
        type=_strength_arg,
        default=None,
        help="Optional wet/dry parallel blend strength in [0.1, 1.0] (default: 1.0)",
    )
    p_proc.add_argument(
        "--time-range",
        nargs=2,
        type=float,
        metavar=("START_S", "END_S"),
        default=None,
        help="Optional surgical edit range in seconds (samples outside remain bit-identical)",
    )
    p_proc.add_argument(
        "--ambience-floor-db",
        type=float,
        default=None,
        help="Optional target room-tone ambience floor in dBFS ([-120.0, -12.0])",
    )
    p_proc.add_argument(
        "--delivery-preset",
        choices=sorted(DELIVERY_PRESETS.keys()),
        default=None,
        help="Optional broadcast/streaming loudness delivery preset",
    )
    p_proc.add_argument(
        "--stereo-mode",
        choices=["auto", "dual_mono_same", "split_speakers", "true_stereo_ms"],
        default=None,
        help="Optional stereo routing mode (auto, dual_mono_same, split_speakers, true_stereo_ms)",
    )
    p_proc.add_argument(
        "--pro-repair",
        default=None,
        help="Optional comma-separated surgical dialogue repair flags (declip,deplosive,declick)",
    )
    p_proc.add_argument(
        "--hpf-cutoff-hz",
        type=float,
        default=None,
        help="Optional high-pass filter cutoff in Hz ([20.0, 250.0])",
    )
    p_proc.add_argument(
        "--no-hpf",
        action="store_true",
        default=False,
        help="Disable high-pass / subsonic filtering",
    )
    p_proc.add_argument(
        "--overwrite", action="store_true", help="Overwrite destination output if exists"
    )
    p_proc.add_argument(
        "--record-bundle",
        metavar="ZIP",
        help=(
            "After publishing the master, create and verify a portable Full Processing "
            "Record ZIP. The command succeeds only when the ZIP verifies."
        ),
    )
    p_proc.add_argument(
        "--progress-json",
        action="store_true",
        help="Emit one JSON progress object per line on stdout (logs stay on stderr)",
    )
    p_proc.add_argument(
        "--passes",
        type=_passes_arg,
        default=1,
        metavar="N|auto",
        help=(
            f"Run the pipeline N times (1..{MAX_PASSES}), each pass re-enhancing the "
            "previous pass's mastered output; 'auto' adds passes only while the guard "
            "does not regress and measured speech/floor separation improves by >= 0.5 dB, "
            "discarding a pass that fails (default: 1). "
            "process only — batch always runs single-pass jobs."
        ),
    )
    p_proc.add_argument(
        "--clean-only",
        "--no-sidecars",
        dest="clean_only",
        action="store_true",
        help="Output only the master audio WAV file; omit .json and .txt sidecar reports",
    )
    p_proc.add_argument(
        "--original-input-path",
        default=None,
        help=argparse.SUPPRESS,
    )
    p_proc.add_argument(
        "--allow-research-restore",
        action="store_true",
        default=False,
        help="Allow execution of quarantined research restoration models in non-development profiles",
    )
    p_proc.set_defaults(func=cmd_process)

    # batch
    p_batch = subparsers.add_parser(
        "batch", help="Process many files; failures are isolated and summarized"
    )
    p_batch.add_argument("inputs", nargs="+", help="Input audio files")
    p_batch.add_argument("--output-dir", "-o", required=True, help="Directory for outputs")
    p_batch.add_argument("--profile", "-p", choices=PROFILE_CHOICES, default="production")
    p_batch.add_argument(
        "--suffix", default="_clean", help="Appended to each stem (default: _clean)"
    )
    p_batch.add_argument(
        "--clean-only",
        "--no-sidecars",
        dest="clean_only",
        action="store_true",
        help="Output only master audio WAV files; omit .json and .txt sidecar reports",
    )
    p_batch.add_argument("--overwrite", action="store_true", help="Overwrite existing outputs")
    p_batch.add_argument(
        "--skip-existing", action="store_true", help="Skip inputs whose output already exists"
    )
    p_batch.add_argument(
        "--per-file-timeout-s",
        type=float,
        default=1800.0,
        help="Hard deadline per file; a hung file is killed and the batch continues (default 1800)",
    )
    p_batch.add_argument(
        "--mode",
        choices=["natural", "restore", "smart_safe"],
        default="natural",
        help="Processing mode: natural (default), restore, or smart_safe",
    )
    p_batch.add_argument(
        "--speaker-id",
        help="Required for restore mode: character speaker identifier (e.g. character_01)",
    )
    p_batch.add_argument(
        "--cutoff",
        choices=["auto", "manual"],
        default="auto",
        help="Cutoff detection mode: auto (default) or manual (requires --cutoff-hz)",
    )
    p_batch.add_argument(
        "--cutoff-hz",
        type=_cutoff_hz_arg,
        help="Explicit cutoff frequency in Hz (e.g. 7800.0); clamped to the detector range",
    )
    p_batch.add_argument(
        "--profiles-dir",
        default=None,
        help=(
            "Path to speaker profiles directory "
            "(default: $HAWAVOCLEAN_PROFILES_DIR, else the installed profiles tree)"
        ),
    )
    p_batch.add_argument(
        "--allow-research-restore",
        action="store_true",
        default=False,
        help="Allow execution of quarantined research restoration models in non-development profiles",
    )
    p_batch.set_defaults(func=cmd_batch)

    # batch-worker: the long-lived child `batch` drives. Registered so it can
    # be launched by name, hidden because it is a protocol, not a command.
    p_bw = subparsers.add_parser("batch-worker", help=argparse.SUPPRESS)
    p_bw.set_defaults(func=cmd_batch_worker)

    # serve
    p_serve = subparsers.add_parser(
        "serve", help="Run the loopback HTTP engine bridge used by the HawaVoClean UI"
    )
    p_serve.add_argument("--host", default="127.0.0.1", help="Loopback address (default 127.0.0.1)")
    p_serve.add_argument("--port", type=int, default=0, help="TCP port; 0 = OS-assigned (default)")
    serve_token = p_serve.add_mutually_exclusive_group(required=True)
    serve_token.add_argument(
        "--token",
        help="Legacy shared-secret argv transport (deprecated; prefer --token-stdin)",
    )
    serve_token.add_argument(
        "--token-stdin",
        action="store_true",
        help="Read the shared secret once from standard input",
    )
    p_serve.add_argument("--ui-dir", help="Directory with index.html + assets/ to serve at /")
    p_serve.add_argument(
        "--web-public",
        action="store_true",
        help="Lock server to upload-only web mode (forbids host filesystem paths and model installs)",
    )
    p_serve.add_argument(
        "--cors-origins",
        default=None,
        help="Comma-separated explicit HTTPS browser origins allowed in web-public mode",
    )
    p_serve.set_defaults(func=cmd_serve)

    # verify
    p_ver = subparsers.add_parser("verify", help="Verify output audio master against JSON report")
    p_ver.add_argument("output", help="Path to mastered WAV file")
    p_ver.add_argument("--report", "-r", required=True, help="Path to .hawavoclean.json report")
    p_ver.set_defaults(func=cmd_verify)

    # Full Processing Record. This remains separate from ``verify`` because
    # the latter verifies a loose master/report pair and can provide a weaker,
    # unanchored answer. Record verification checks the archive's closed
    # inventory and every internal binding, while explicitly making no claim
    # that a publisher signature is present.
    p_record = subparsers.add_parser(
        "record", help="Create or verify a portable Full Processing Record ZIP"
    )
    p_record_sub = p_record.add_subparsers(dest="record_action", required=True)

    p_record_create = p_record_sub.add_parser(
        "create", help="Create a Full Processing Record from a master and its reports"
    )
    p_record_create.add_argument("master", help="Path to the self-contained mastered WAV")
    p_record_create.add_argument(
        "--report", "-r", required=True, help="Path to the validated .hawavoclean.json report"
    )
    p_record_create.add_argument(
        "--summary", "-s", required=True, help="Path to the human-readable report summary"
    )
    p_record_create.add_argument(
        "--output", "-o", required=True, help="Destination .zip Processing Record"
    )
    p_record_create.add_argument(
        "--overwrite",
        action="store_true",
        help="Atomically replace an existing destination (default: fail safely)",
    )
    p_record_create.add_argument(
        "--signing-key-id",
        help="Optional Ed25519 key ID to authenticate this record at creation",
    )
    p_record_create.add_argument(
        "--signing-private-key",
        help="Private key (hex string or path to 32-byte key file) matching --signing-key-id",
    )
    p_record_create.add_argument(
        "--trusted-key",
        dest="trusted_keys",
        action="append",
        help="Optional trusted public key spec ('[revoked:]KEY_ID:HEX_OR_FILE' or path to JSON trust store)",
    )
    p_record_create.add_argument(
        "--json",
        dest="record_json",
        action="store_true",
        help="Emit exactly one machine-readable JSON result on stdout",
    )
    p_record_create.set_defaults(func=cmd_record_create)

    p_record_verify = p_record_sub.add_parser(
        "verify", help="Verify archive layout, hashes, and report/master binding"
    )
    p_record_verify.add_argument("record", help="Path to a Full Processing Record .zip")
    p_record_verify.add_argument(
        "--trusted-key",
        dest="trusted_keys",
        action="append",
        help="Trusted public key spec ('[revoked:]KEY_ID:HEX_OR_FILE' or path to JSON trust store)",
    )
    p_record_verify.add_argument(
        "--require-authenticated",
        action="store_true",
        help="Require that the record has a valid signature from a trusted non-revoked key",
    )
    p_record_verify.add_argument(
        "--json",
        dest="record_json",
        action="store_true",
        help="Emit exactly one machine-readable JSON result on stdout",
    )
    p_record_verify.set_defaults(func=cmd_record_verify)

    p_record_sign = p_record_sub.add_parser(
        "sign", help="Sign an existing Full Processing Record with an Ed25519 publisher key"
    )
    p_record_sign.add_argument("record", help="Path to an existing Full Processing Record .zip")
    p_record_sign.add_argument(
        "--key-id", required=True, help="Ed25519 key identifier for publisher signature"
    )
    p_record_sign.add_argument(
        "--private-key",
        required=True,
        help="Private key (hex string or path to 32-byte key file)",
    )
    p_record_sign.add_argument(
        "--output", "-o", help="Optional new destination .zip (default: sign in place)"
    )
    p_record_sign.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite destination if different from input archive",
    )
    p_record_sign.add_argument(
        "--trusted-key",
        dest="trusted_keys",
        action="append",
        help="Optional trusted public key spec to verify signature upon signing",
    )
    p_record_sign.add_argument(
        "--json",
        dest="record_json",
        action="store_true",
        help="Emit exactly one machine-readable JSON result on stdout",
    )
    p_record_sign.set_defaults(func=cmd_record_sign)

    # audit-models
    p_audit = subparsers.add_parser(
        "audit-models", help="Verify core provenance, license allowlist, calibration integrity"
    )
    p_audit.set_defaults(func=cmd_audit_models)

    # calibrate
    p_calib = subparsers.add_parser(
        "calibrate", help="Measure guard accept/revert rates over a corpus manifest"
    )
    p_calib.add_argument(
        "--manifest", "-m", default="data/calibration/manifest.json", help="Path to corpus manifest"
    )
    p_calib.add_argument(
        "--output",
        "-o",
        default="guard-calibration.measured.json",
        help="Destination calibration JSON",
    )
    p_calib.add_argument(
        "--corruption-profile",
        choices=["mild", "standard", "severe"],
        default="standard",
        help="Corruption operator suite to measure against",
    )
    p_calib.set_defaults(func=cmd_calibrate)

    # eval
    p_eval = subparsers.add_parser(
        "eval", help="Run hard acceptance gates against an acceptance manifest"
    )
    p_eval.add_argument(
        "--manifest", "-m", default="data/acceptance/manifest.json", help="Path to corpus manifest"
    )
    p_eval.add_argument(
        "--output-dir", "-o", default="data/acceptance/outputs", help="Output directory for results"
    )
    p_eval.set_defaults(func=cmd_eval)

    # benchmark
    p_bench = subparsers.add_parser("benchmark", help="Run the measured pipeline benchmark")
    p_bench.add_argument(
        "--manifest", "-m", default="data/acceptance/manifest.json", help="Path to corpus manifest"
    )
    p_bench.add_argument(
        "--output", "-o", default="benchmark_results.json", help="Output report JSON"
    )
    p_bench.set_defaults(func=cmd_benchmark)

    # blind-abx
    p_abx = subparsers.add_parser(
        "blind-abx", help="Generate randomized blind listening trial sheet"
    )
    p_abx.add_argument(
        "--manifest",
        "-m",
        default="data/acceptance/manifest.json",
        help="Path to System A manifest",
    )
    p_abx.add_argument("--manifest-b", help="Optional Path to System B manifest (comparison)")
    p_abx.add_argument(
        "--output",
        "-o",
        default="blind_abx_session.json",
        help="Destination trial sheet JSON",
    )
    p_abx.set_defaults(func=cmd_blind_abx)

    # metrics
    p_metrics = subparsers.add_parser(
        "metrics",
        help="Compute research-grade SE quality metrics (PESQ, ESTOI, SI-SNR, LSD)",
    )
    p_metrics.add_argument("--reference", "-r", help="Reference (clean) WAV file")
    p_metrics.add_argument("--candidate", "-c", help="Candidate (enhanced) WAV file")
    p_metrics.add_argument(
        "--corpus",
        help='JSON file with list of {"reference": ..., "candidate": ...} pairs',
    )
    p_metrics.add_argument(
        "--output", "-o", help="Output JSON path (single-pair or corpus results)"
    )
    p_metrics.set_defaults(func=cmd_metrics)

    args = parser.parse_args()
    try:
        code = args.func(args)
    except HawaVoCleanError as e:
        # Every subcommand maps known failures to their documented exit code —
        # not just `process`. No tracebacks for user-facing errors.
        if not _emit_processing_record_error(args, e):
            logger.error(str(e))
        sys.exit(int(e.exit_code))
    sys.exit(code)


if __name__ == "__main__":
    main()
