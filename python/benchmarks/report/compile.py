"""Compile a .tex report to PDF with whatever LaTeX engine is available.

Order: a cached Tectonic, then tectonic / pdflatex / xelatex / lualatex on PATH, then a one-time download
of the standalone Tectonic release for this OS / CPU from GitHub (no TeX installation needed; it fetches
the packages it uses on first run).
"""

from __future__ import annotations

import platform
import shutil
import subprocess
import tarfile
import urllib.request
import zipfile
from pathlib import Path
from typing import Tuple

TECTONIC_VERSION = "0.15.0"
_BASE = f"https://github.com/tectonic-typesetting/tectonic/releases/download/tectonic%40{TECTONIC_VERSION}/"


def _tectonic_asset() -> str:
    sysname, mach = platform.system(), platform.machine().lower()
    arm = mach in ("arm64", "aarch64")
    if sysname == "Windows":
        return f"tectonic-{TECTONIC_VERSION}-x86_64-pc-windows-msvc.zip"
    if sysname == "Darwin":
        return f"tectonic-{TECTONIC_VERSION}-{'aarch64' if arm else 'x86_64'}-apple-darwin.tar.gz"
    return f"tectonic-{TECTONIC_VERSION}-{'aarch64' if arm else 'x86_64'}-unknown-linux-musl.tar.gz"


def find_compiler(cache_dir: Path, download: bool = True) -> Tuple[str, Path]:
    exe = "tectonic.exe" if platform.system() == "Windows" else "tectonic"
    cached = cache_dir / "tectonic" / exe
    for name in ("tectonic", "pdflatex", "xelatex", "lualatex"):  # an installed TeX works offline
        found = shutil.which(name)
        if found:
            return name, Path(found)
    if cached.exists():
        return "tectonic", cached
    if not download:
        raise FileNotFoundError("no LaTeX compiler found (install tectonic or TeX Live)")
    cached.parent.mkdir(parents=True, exist_ok=True)
    asset = _tectonic_asset()
    archive = cached.parent / asset
    req = urllib.request.Request(_BASE + asset, headers={"User-Agent": "drex-bench"})
    with urllib.request.urlopen(req, timeout=300) as resp, open(archive, "wb") as out:
        shutil.copyfileobj(resp, out)
    if asset.endswith(".zip"):
        with zipfile.ZipFile(archive) as zf:
            zf.extractall(cached.parent)
    else:
        with tarfile.open(archive) as tf:
            tf.extractall(cached.parent, filter="data")
    archive.unlink(missing_ok=True)
    if platform.system() != "Windows":
        cached.chmod(0o755)
    return "tectonic", cached


def compile_pdf(tex: Path, cache_dir: Path, download: bool = True) -> Path:
    name, exe = find_compiler(cache_dir, download)
    out_dir = tex.parent
    if name == "tectonic":
        cmd = [str(exe), "--keep-logs", "--outdir", str(out_dir), str(tex)]
        runs = 1
    else:
        cmd = [str(exe), "-interaction=nonstopmode", "-halt-on-error", f"-output-directory={out_dir}", str(tex)]
        runs = 2  # longtable widths settle on the second pass
    for _ in range(runs):
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=900)
        if p.returncode != 0:
            raise RuntimeError(f"{name} failed:\n{(p.stdout + p.stderr)[-2000:]}")
    for ext in (".aux", ".log", ".out", ".toc"):
        tex.with_suffix(ext).unlink(missing_ok=True)
    pdf = tex.with_suffix(".pdf")
    if not pdf.exists():
        raise RuntimeError(f"{name} produced no PDF")
    return pdf
