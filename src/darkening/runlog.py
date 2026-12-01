"""Reproducibility metadata written next to every result."""
import json, platform, subprocess, sys, time
from importlib.metadata import version
from pathlib import Path

from .config import ROOT


def write(out_dir: Path, inputs: dict, extra: dict | None = None) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    pkgs = {p: version(p) for p in ("numpy", "xarray", "scipy", "netCDF4", "pandas")}
    git = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain"], capture_output=True, text=True).stdout.strip())
    log = {"utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "command": " ".join(sys.argv),
           "python": platform.python_version(), "packages": pkgs, "git_commit": git, "git_dirty": dirty,
           "inputs": inputs, **(extra or {})}
    (out_dir / "run_log.json").write_text(json.dumps(log, indent=1))
