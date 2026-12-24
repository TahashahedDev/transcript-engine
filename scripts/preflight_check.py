#!/usr/bin/env python3
"""
Preflight checks for the configured backend.

Run BEFORE starting the API server and submitting any job:
    python scripts/preflight_check.py

Use --require-cuda to validate an NVIDIA deployment independently of ASR selection.
Exits 0 if all required checks pass.
Exits 1 and prints exactly how to fix each failure.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

# ── Helpers ───────────────────────────────────────────────────────────────────

PASS  = "\033[32m✓\033[0m"
FAIL  = "\033[31m✗\033[0m"
WARN  = "\033[33m!\033[0m"
RESET = "\033[0m"
BOLD  = "\033[1m"

_failures: list[tuple[str, str]] = []   # (label, fix_command)
_warnings: list[tuple[str, str]] = []   # (label, note)


def ok(label: str, detail: str = "") -> None:
    suffix = f"  ({detail})" if detail else ""
    print(f"  {PASS}  {label}{suffix}")


def fail(label: str, fix: str) -> None:
    print(f"  {FAIL}  {label}")
    print(f"       Fix: {fix}")
    _failures.append((label, fix))


def warn(label: str, note: str = "") -> None:
    suffix = f"  ({note})" if note else ""
    print(f"  {WARN}  {label}{suffix}")
    _warnings.append((label, note))


def section(title: str) -> None:
    print(f"\n{BOLD}{title}{RESET}")


def _run(cmd: list[str], timeout: int = 10) -> tuple[int, str]:
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return r.returncode, (r.stdout + r.stderr).strip()
    except (subprocess.TimeoutExpired, FileNotFoundError):
        return 1, ""


def _load_env() -> None:
    """Load .env if it exists so checks see the same vars the API sees."""
    env_path = Path(".env")
    if not env_path.exists():
        return
    for line in env_path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, _, v = line.partition("=")
        k = k.strip()
        v = v.strip().strip('"').strip("'")
        os.environ.setdefault(k, v)


# ── Check functions ────────────────────────────────────────────────────────────


def check_python() -> None:
    section("Python")
    v = sys.version_info
    ver_str = f"{v.major}.{v.minor}.{v.micro}"
    if v >= (3, 12):
        ok("Python ≥ 3.12", ver_str)
    else:
        fail(f"Python ≥ 3.12 required (found {ver_str})",
             "apt-get install python3.12 && python3.12 -m venv .venv")


def check_nvidia() -> None:
    section("NVIDIA Driver")
    rc, out = _run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total",
                     "--format=csv,noheader"])
    if rc == 0 and out:
        for line in out.splitlines()[:1]:
            ok("nvidia-smi", line.strip())
    else:
        warn("nvidia-smi not found or failed", "Check the NVIDIA driver and container GPU access")


def check_cuda(required: bool) -> None:
    section("PyTorch / CUDA")
    try:
        import torch
        ok("PyTorch installed", torch.__version__)

        if not torch.cuda.is_available():
            if required:
                fail("CUDA unavailable in this PyTorch environment",
                     "Use an NVIDIA host with compatible drivers and a CUDA PyTorch build (see DEPLOYMENT.md)")
            else:
                ok("CUDA unavailable; Whisper can use CPU")
            return

        index = torch.cuda.current_device()
        dev_name = torch.cuda.get_device_name(index)
        vram_gb = torch.cuda.get_device_properties(index).total_memory / 1e9
        ok("CUDA available", f"{dev_name} — {vram_gb:.1f} GB VRAM")

        if vram_gb < 16:
            warn("VRAM < 16 GB",
                 "Parakeet + pyannote need ~5-6 GB peak; less headroom for large batches")
        else:
            ok("VRAM ≥ 16 GB", f"{vram_gb:.1f} GB")

        # Quick smoke test
        try:
            x = torch.ones(1, device="cuda")
            _ = x + x
            torch.cuda.synchronize()
            ok("CUDA kernel execution")
        except Exception as exc:
            fail(f"CUDA kernel test failed: {exc}",
                 "Reinstall CUDA-compatible PyTorch matching your driver version")

    except Exception as exc:
        fail(f"PyTorch / CUDA check failed: {exc}",
             "Check your PyTorch installation and NVIDIA driver (see DEPLOYMENT.md)")


def check_nemo() -> None:
    section("NeMo / Parakeet")
    try:
        import nemo
        ok("nemo_toolkit installed", getattr(nemo, "__version__", "unknown"))
    except ImportError:
        fail("nemo_toolkit not installed",
             'pip install ".[nvidia]"  or  pip install nemo_toolkit[asr]')
        return

    try:
        from nemo.collections.asr.models import EncDecRNNTBPEModel  # noqa: F401
        ok("EncDecRNNTBPEModel importable")
    except Exception as exc:
        fail(f"EncDecRNNTBPEModel import failed: {exc}",
             'pip install ".[nvidia]"')
        return

    # Check if model is cached locally (avoids 5-10 min download on first job)
    model_id = os.environ.get("TE_PARAKEET_MODEL", "nvidia/parakeet-tdt-0.6b-v2")
    org, name = model_id.split("/", 1)
    cache_slug = f"models--{org}--{name}"

    hf_home = os.environ.get("HF_HOME", str(Path.home() / ".cache" / "huggingface"))
    te_cache = os.environ.get("TE_MODELS_CACHE_DIR", str(Path.home() / ".cache" / "transcript_engine"))
    nemo_cache = Path.home() / ".cache" / "torch" / "NeMo"

    found_in: str | None = None
    for search_root in [te_cache, hf_home, str(Path.home() / ".cache" / "huggingface")]:
        candidate = Path(search_root) / "hub" / cache_slug
        if candidate.exists() and any(candidate.iterdir()):
            found_in = str(candidate)
            break
    # NeMo native cache
    if found_in is None and nemo_cache.exists():
        for p in nemo_cache.rglob("parakeet*"):
            if p.is_dir():
                found_in = str(p)
                break

    if found_in:
        ok("Parakeet model cached", found_in)
    else:
        warn("Parakeet model not found in cache",
             "First job will download ~2.5 GB — run: python scripts/download_models.py")


def check_pyannote() -> None:
    section("pyannote / Diarization")
    try:
        from pyannote.audio import Pipeline  # noqa: F401
        ok("pyannote.audio installed")
    except ImportError:
        fail("pyannote.audio not installed",
             'pip install -e "."  (included in base dependencies)')
        return

    # Check model cache
    model_id = "pyannote/speaker-diarization-3.1"
    org, name = model_id.split("/", 1)
    cache_slug = f"models--{org}--{name}"

    hf_home = os.environ.get("HF_HOME", str(Path.home() / ".cache" / "huggingface"))
    te_cache = os.environ.get("TE_MODELS_CACHE_DIR",
                               str(Path.home() / ".cache" / "transcript_engine"))

    found_in: str | None = None
    for search_root in [te_cache, hf_home, str(Path.home() / ".cache" / "huggingface")]:
        candidate = Path(search_root) / "hub" / cache_slug
        if candidate.exists() and any(candidate.iterdir()):
            found_in = str(candidate)
            break

    if found_in:
        ok("pyannote/speaker-diarization-3.1 cached", found_in)
    else:
        warn("pyannote model not found in cache",
             "First job will download — run: python scripts/download_models.py")


def check_hf_token() -> None:
    section("HuggingFace Token")
    token = os.environ.get("TE_HF_TOKEN") or os.environ.get("HF_TOKEN", "")
    if not token or token in ("hf_your_token_here", ""):
        warn("TE_HF_TOKEN not set", "Gated diarization models require a Hugging Face token")
        return
    ok("TE_HF_TOKEN is set", f"{token[:8]}...")

    # Validate token
    try:
        from huggingface_hub import HfApi
        api = HfApi(token=token)
        user = api.whoami()
        ok("HF token valid", f"logged in as {user.get('name', '?')}")
    except Exception as exc:
        msg = str(exc)
        if "401" in msg or "invalid" in msg.lower():
            warn("HF token is invalid or expired",
                 "Update .env with a valid token to use gated diarization models")
        else:
            warn(f"Could not validate HF token: {msg}",
                 "Check internet connection; token may still be valid")


def check_ffmpeg() -> None:
    section("ffmpeg")
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        fail("ffmpeg not found on PATH",
             "apt-get install -y ffmpeg")
        return
    rc, out = _run(["ffmpeg", "-version"])
    if rc != 0:
        fail("ffmpeg failed to run", "Check the FFmpeg installation on this host")
        return
    ver = out.splitlines()[0] if out else "unknown"
    ok("ffmpeg installed", ver[:60])


def check_dirs() -> None:
    section("Directories & Disk")
    api_temp = os.environ.get("TE_API_TEMP_DIR", "temp")
    api_out  = os.environ.get("TE_API_OUTPUT_DIR", "outputs")

    for label, path_str in [("temp dir", api_temp), ("output dir", api_out)]:
        p = Path(path_str)
        try:
            p.mkdir(parents=True, exist_ok=True)
            test_file = p / ".preflight_write_test"
            test_file.write_text("ok")
            test_file.unlink()
            ok(f"{label} writable", str(p.resolve()))
        except Exception as exc:
            fail(f"{label} not writable: {exc}",
                 f"chmod 777 {path_str}  or fix permissions")

    # Disk space: need at least 10 GB for a 2 GB upload + processing + models
    try:
        import shutil as _shutil
        usage = _shutil.disk_usage(".")
        free_gb = usage.free / 1e9
        if free_gb >= 10:
            ok("Disk space", f"{free_gb:.1f} GB free")
        elif free_gb >= 5:
            warn(f"Low disk space ({free_gb:.1f} GB free)",
                 "Recommended ≥ 10 GB; a 90-min MP4 + WAV + outputs can use 3-4 GB")
        else:
            fail(f"Insufficient disk space ({free_gb:.1f} GB free)",
                 "Free at least 10 GB before processing large recordings")
    except Exception as exc:
        warn(f"Could not check disk space: {exc}")


def check_transcript_engine() -> tuple[str, bool] | None:
    section("Transcript Engine Package")
    try:
        import transcript_engine  # noqa: F401
        ok("transcript_engine importable")
    except ImportError as exc:
        fail(f"transcript_engine not installed: {exc}",
             'pip install -e "."')
        return None

    try:
        from transcript_engine.config.settings import Settings
        s = Settings()
        ok("Settings loadable", f"cache_dir={s.models_cache_dir}")
        return s.pipeline.transcription.device, s.pipeline.diarization.enabled
    except Exception:
        fail("Settings failed to load", "Check .env for invalid or missing configuration")
        return None


def check_api_deps() -> None:
    section("API Dependencies")
    for pkg, install in [
        ("fastapi", "fastapi"),
        ("uvicorn", "uvicorn[standard]"),
        ("multipart", "python-multipart"),
        ("sse_starlette", "sse-starlette"),
    ]:
        try:
            __import__(pkg)
            ok(pkg)
        except ImportError:
            fail(f"{pkg} not installed",
                 f'pip install "{install}"  or  pip install -e "."')


def check_internet(required: bool = False) -> None:
    section("Internet Connectivity")
    rc, _ = _run(["curl", "-s", "--max-time", "5", "-o", "/dev/null",
                   "-w", "%{http_code}", "https://huggingface.co"], timeout=10)
    if rc == 0:
        ok("huggingface.co reachable")
    elif required:
        fail("Cannot reach huggingface.co",
             "Check network/firewall — required for first-time model download")
    else:
        warn("Cannot reach huggingface.co (offline or firewall)",
             "OK if models are already cached; run download_models.py while online")


# ── Main ──────────────────────────────────────────────────────────────────────

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--require-cuda", action="store_true", help="Require a working CUDA runtime")
    args = parser.parse_args(argv)
    _failures.clear()
    _warnings.clear()
    print(f"\n{BOLD}Transcript Engine — Preflight Check{RESET}")
    print("=" * 52)

    _load_env()

    check_python()
    config = check_transcript_engine()
    backend = os.environ.get("TE_ASR_BACKEND", "whisper").lower()
    ok("ASR backend", "Parakeet" if backend == "parakeet" else "WhisperX")
    device, diarization = config if config is not None else ("auto", False)
    requires_cuda = args.require_cuda or backend == "parakeet" or device == "cuda"
    if requires_cuda:
        check_nvidia()
    if requires_cuda or device == "auto":
        check_cuda(required=requires_cuda)
    if backend == "parakeet":
        check_nemo()
    if diarization:
        check_pyannote()
        check_hf_token()
    check_ffmpeg()
    check_dirs()
    check_api_deps()
    check_internet()

    print("\n" + "=" * 52)
    if _failures:
        print(f"\n{BOLD}\033[31mFAILED — {len(_failures)} blocker(s){RESET}")
        for label, fix in _failures:
            print(f"\n  Problem: {label}")
            print(f"  Fix:     {fix}")
        if _warnings:
            print(f"\n{WARN}  {len(_warnings)} warning(s) — see above")
        print()
        return 1

    if _warnings:
        print(f"\n{BOLD}\033[33mPASSED with {len(_warnings)} warning(s){RESET}")
        for label, note in _warnings:
            print(f"  {WARN}  {label}")
            if note:
                print(f"       {note}")
        print()

    print(f"\n{BOLD}\033[32mPREFLIGHT PASSED{RESET}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
