"""hephaestus-setup: write the model preset, environment and launch scripts.

One command per machine. It looks at the RAM and the CPU cores this process is
really allowed to use (Android can limit Termux to 2 of 8 cores), picks a
profile, and writes plain text files you can read and edit:

    models.ini        the llama-server router preset (small + big model)
    hephaestus.env    the HEPHAESTUS_* settings the worker needs
    start-server.*    starts the language models and the embedder
    start-worker.*    starts the worker with those settings

It never starts anything and never overwrites a file without --force.
Standard library only; works on Linux, Android (Termux), macOS and Windows.
"""

import argparse
import os
import platform
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

GB = 1024 ** 3

# Hugging Face repos (unsloth GGUF builds) and the file that goes with each.
MODELS = {
    "0.8B": ("unsloth/Qwen3.5-0.8B-GGUF", "Qwen3.5-0.8B-Q4_K_M.gguf"),
    "2B": ("unsloth/Qwen3.5-2B-GGUF", "Qwen3.5-2B-Q4_K_M.gguf"),
    "4B": ("unsloth/Qwen3.5-4B-GGUF", "Qwen3.5-4B-Q4_K_M.gguf"),
    "9B": ("unsloth/Qwen3.5-9B-GGUF", "Qwen3.5-9B-Q4_K_M.gguf"),
}
EMBEDDER = ("ggml-org/bge-small-en-v1.5-Q8_0-GGUF", "Q8_0")

# profile -> (small model, big model, context size, retention days)
PROFILES = {
    "phone": ("0.8B", "2B", 2048, 90),
    "laptop-light": ("2B", "4B", 4096, 90),
    "laptop": ("4B", "9B", 4096, 90),
}
# Rough RAM each profile needs for its big model plus the rest of the system.
NEEDS_GB = {"phone": 3.0, "laptop-light": 6.0, "laptop": 10.0}
PORT, EMBED_PORT = 8080, 8082


# --- looking at the machine ---------------------------------------------------


def usable_cores() -> int:
    """Cores this process may use (not just the ones the machine has)."""
    try:
        return max(1, len(os.sched_getaffinity(0)))  # type: ignore[attr-defined]
    except (AttributeError, OSError):
        return max(1, os.cpu_count() or 1)


def total_ram_bytes() -> Optional[int]:
    """Total RAM, or None if this system will not say."""
    try:
        if sys.platform.startswith("win"):
            import ctypes

            class Status(ctypes.Structure):
                _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong),
                            ("total", ctypes.c_ulonglong),
                            ("free", ctypes.c_ulonglong),
                            ("pt", ctypes.c_ulonglong), ("pf", ctypes.c_ulonglong),
                            ("vt", ctypes.c_ulonglong), ("vf", ctypes.c_ulonglong),
                            ("ext", ctypes.c_ulonglong)]

            status = Status()
            status.length = ctypes.sizeof(Status)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(  # type: ignore[attr-defined]
                ctypes.byref(status))
            return int(status.total)
        if sys.platform == "darwin":
            import subprocess
            out = subprocess.run(["sysctl", "-n", "hw.memsize"],
                                 capture_output=True, text=True, timeout=5)
            return int(out.stdout.strip())
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemTotal:"):
                    return int(line.split()[1]) * 1024
    except Exception:  # any failure just means "unknown"
        return None
    return None


def is_android() -> bool:
    return "ANDROID_ROOT" in os.environ or "com.termux" in os.environ.get(
        "PREFIX", "")


def recommend(ram_bytes: Optional[int], android: bool) -> str:
    if android or ram_bytes is None:
        return "phone"
    gb = ram_bytes / GB
    if gb >= NEEDS_GB["laptop"] + 2:
        return "laptop"
    if gb >= NEEDS_GB["laptop-light"] + 1:
        return "laptop-light"
    return "phone"


# --- building the plan --------------------------------------------------------


def plan(profile: str, cores: int, home: Path,
         model_dir: Optional[Path] = None) -> Dict[str, Any]:
    """Everything the files need, as plain data (tested without touching disk)."""
    if profile not in PROFILES:
        raise ValueError(f"unknown profile '{profile}'; use one of "
                         + ", ".join(PROFILES))
    small, big, ctx, retention = PROFILES[profile]
    return {
        "profile": profile,
        "small": small, "big": big, "ctx": ctx, "retention": retention,
        "threads": max(1, cores),
        "model_dir": model_dir,
        "home": home,
        "db": home / "hephaestus.db",
        "url": f"http://127.0.0.1:{PORT}",
        "embed_url": f"http://127.0.0.1:{EMBED_PORT}",
    }


def _model_source(p: Dict[str, Any], which: str) -> str:
    repo, filename = MODELS[p[which]]
    if p["model_dir"] is not None:
        return str(Path(p["model_dir"]) / filename)
    return repo + ":Q4_K_M"


def render_ini(p: Dict[str, Any]) -> str:
    """The router preset. Local files use `model =`, repos use `hf-repo =`."""
    out: List[str] = []
    for section, which in (("small", "small"), ("big", "big")):
        out.append(f"[{section}]")
        source = _model_source(p, which)
        if p["model_dir"] is not None:
            out.append("model = " + Path(source).as_posix())
        else:
            out.append("hf-repo = " + source)
        out += [f"ctx-size = {p['ctx']}", f"threads = {p['threads']}",
                "parallel = 1", ""]
    return "\n".join(out)


def render_env(p: Dict[str, Any], windows: bool) -> str:
    values = [
        ("HEPHAESTUS_DB", str(p["db"])),
        ("HEPHAESTUS_LLM_URL", p["url"]),
        ("HEPHAESTUS_MODEL_A", "small"),
        ("HEPHAESTUS_MODEL_B", "big"),
        ("HEPHAESTUS_EMBED_URL", p["embed_url"]),
        ("HEPHAESTUS_RETENTION_DAYS", str(p["retention"])),
    ]
    if windows:
        return "\n".join(f"set {k}={v}" for k, v in values) + "\n"
    return "\n".join(f'export {k}="{v}"' for k, v in values) + "\n"


def render_server_script(p: Dict[str, Any], ini: Path, windows: bool) -> str:
    embed = (f"llama-server -hf {EMBEDDER[0]}:{EMBEDDER[1]} --embeddings "
             f"--pooling cls -c 512 -ub 512 -np 1 -t 1 --host 127.0.0.1 "
             f"--port {EMBED_PORT}")
    router = (f'llama-server --models-preset "{ini}" --models-max 1 '
              f"--host 127.0.0.1 --port {PORT}")
    if windows:
        return ("@echo off\r\n"
                f"start \"hephaestus-embedder\" /min cmd /c {embed}\r\n"
                f"{router}\r\n")
    return ("#!/bin/sh\n"
            "# Starts the embedder in the background, then the model router.\n"
            f'{embed} > "{ini.parent}/embedder.log" 2>&1 &\n'
            f"exec {router}\n")


def render_worker_script(env: Path, windows: bool) -> str:
    if windows:
        return f'@echo off\r\ncall "{env}"\r\nhephaestus-worker\r\n'
    return f'#!/bin/sh\n. "{env}"\nexec hephaestus-worker\n'


# --- writing ------------------------------------------------------------------


def write_files(p: Dict[str, Any], windows: bool, force: bool) -> List[Path]:
    home: Path = p["home"]
    home.mkdir(parents=True, exist_ok=True)
    ext = ".bat" if windows else ".sh"
    env_name = "hephaestus.bat" if windows else "hephaestus.env"
    ini = home / "models.ini"
    env = home / env_name
    files = {
        ini: render_ini(p),
        env: render_env(p, windows),
        home / f"start-server{ext}": render_server_script(p, ini, windows),
        home / f"start-worker{ext}": render_worker_script(env, windows),
    }
    existing = [f for f in files if f.exists()]
    if existing and not force:
        raise FileExistsError(
            "already exists: " + ", ".join(str(f) for f in existing)
            + " (use --force to overwrite)")
    for path, text in files.items():
        with open(path, "w", newline="") as f:
            f.write(text)
        if not windows and path.suffix == ".sh":
            path.chmod(0o755)
    return list(files)


def describe(p: Dict[str, Any], ram: Optional[int], cores: int,
             recommended: str) -> str:
    ram_text = f"{ram / GB:.1f} GB" if ram else "unknown"
    lines = [
        f"machine: {platform.system()}, RAM {ram_text}, usable cores {cores}",
        f"profile: {p['profile']} (recommended for this machine: {recommended})",
        f"models:  small = Qwen3.5-{p['small']}, big = Qwen3.5-{p['big']}, "
        f"context {p['ctx']}, threads {p['threads']}",
    ]
    need = NEEDS_GB.get(p["profile"], 0)
    if ram and ram / GB < need:
        lines.append(f"WARNING: this profile wants about {need:.0f} GB of RAM; "
                     "the big model may not fit.")
    if shutil.which("llama-server") is None:
        lines.append("WARNING: llama-server is not on PATH (install llama.cpp: "
                     "Termux `pkg install llama-cpp`, Windows `winget install "
                     "llama.cpp`, macOS `brew install llama.cpp`).")
    return "\n".join(lines)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="hephaestus-setup",
        description="Write the model preset, settings and launch scripts.")
    parser.add_argument("--profile", choices=sorted(PROFILES),
                        help="default: chosen from this machine's RAM")
    parser.add_argument("--dir", help="where to write (default ~/.hephaestus)")
    parser.add_argument("--models-dir",
                        help="folder holding the .gguf files; without it the "
                             "models are downloaded by llama-server on first use")
    parser.add_argument("--threads", type=int,
                        help="override the detected usable cores")
    parser.add_argument("--force", action="store_true", help="overwrite files")
    parser.add_argument("--dry-run", action="store_true",
                        help="print the plan and the files, write nothing")
    args = parser.parse_args(argv)

    ram, cores = total_ram_bytes(), args.threads or usable_cores()
    recommended = recommend(ram, is_android())
    profile = args.profile or recommended
    home = Path(args.dir) if args.dir else Path.home() / ".hephaestus"
    p = plan(profile, cores, home,
             Path(args.models_dir) if args.models_dir else None)
    windows = sys.platform.startswith("win")
    print(describe(p, ram, cores, recommended))
    if args.dry_run:
        print("\n--- models.ini ---\n" + render_ini(p))
        print("--- settings ---\n" + render_env(p, windows))
        return 0
    try:
        written = write_files(p, windows, args.force)
    except FileExistsError as exc:
        print(exc, file=sys.stderr)
        return 1
    print("\nwrote:")
    for path in written:
        print("  " + str(path))
    ext = ".bat" if windows else ".sh"
    print(f"\nnext: run start-server{ext} in one window, wait for it to "
          f"listen, then start-worker{ext} in another, then `hephaestus-check`.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
