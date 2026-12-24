#!/usr/bin/env python3
"""Checks an all-CPU build (cmake -DDREX_PORTABLE=ON).

  python3 tests/starter/test_portable.py <dist folder> [levels...]

  - the starters choose an engine, take DREX_CPU_LEVEL, and say why when they cannot start one
  - the Python SDK suite passes through drex_lib with every engine this CPU runs
  - no engine holds instructions above its level outside code that asks the CPU first (needs objdump)
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import tempfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
WIN = os.name == "nt"
# The tile kernels and the instruction probes are compiled for higher levels on purpose; their callers check CPUID
GUARDED = re.compile(r"\bdrex::(tile|probes)::")

EVEX = re.compile(r"%zmm|%k[0-7]|%[xyz]mm(1[6-9]|2\d|3[01])\b|\{1to")
TILES = re.compile(r"%tmm|\bldtilecfg|\btilerelease|\btilezero")


def too_high(level: str, line: str) -> bool:
    if level == "amx":
        return False
    if TILES.search(line):
        return True
    if level == "avx512_bf16":
        return False
    if "dpbf16" in line:
        return True
    if level == "avx512_vnni":
        return False
    if "vpdp" in line and level in ("avx512", "avx2"):
        return True
    return level.startswith("avx2") and EVEX.search(line) is not None


def scan(engine: Path, level: str) -> Counter:
    """Functions with instructions the level does not have, except the guarded ones."""
    bad: Counter = Counter()
    p = subprocess.Popen(["objdump", "-d", "-C", "--no-show-raw-insn", str(engine)], stdout=subprocess.PIPE, text=True, errors="replace")
    name = ""
    for line in p.stdout:
        if line.endswith(">:\n"):
            name = line[line.index("<") + 1:-3]
        elif too_high(level, line):
            # What the function belongs to, not what its template arguments mention
            owner = name
            while (shorter := re.sub(r"<[^<>]*>", "", owner)) != owner:
                owner = shorter
            if not GUARDED.search(owner.split("(")[0] or owner):
                bad[name] += 1
    if p.wait() != 0:
        raise SystemExit(f"objdump failed on {engine}")
    return bad


def run(cmd, level=None, **kw):
    env = dict(os.environ, DREX_TUNE="off")
    env.pop("DREX_CPU_LEVEL", None)
    if level is not None:
        env["DREX_CPU_LEVEL"] = level
    env.update(kw.pop("env", {}))
    return subprocess.run(cmd, env=env, capture_output=True, text=True, errors="replace", **kw)


def main() -> int:
    dist = Path(sys.argv[1]).resolve()
    levels = [l for arg in sys.argv[2:] for l in arg.split(";") if l]
    exe, lib = ".exe" if WIN else "", "drex_lib.dll" if WIN else "libdrex_lib.so"
    cli = dist / f"drex_cli{exe}"
    failures = []

    def check(ok: bool, what: str) -> None:
        print(("  [PASS] " if ok else "  [FAIL] ") + what)
        if not ok:
            failures.append(what)

    r = run([str(cli), "--help"], cwd=tempfile.gettempdir())
    check(r.returncode == 0 and "--model" in r.stdout + r.stderr, "drex_cli starts from another folder")
    r = run([str(cli), "--help"], level="nonsense")
    check(r.returncode != 0 and "not a level" in r.stderr, "an unknown level is refused with a reason")
    with tempfile.TemporaryDirectory() as tmp:
        alone = Path(tmp) / cli.name
        shutil.copy2(cli, alone)
        r = run([str(alone), "--help"])
        check(r.returncode != 0 and "no engine" in r.stderr, "a starter without engines says so")

    ran = 0
    for level in levels:
        r = run([str(cli), "--help"], level=level)
        if "cannot run" in r.stderr:
            print(f"  [SKIP] {level}: not on this CPU")
            continue
        check(r.returncode == 0, f"{level}: starts")
        r = run([sys.executable, str(ROOT / "python" / "tests" / "test_shared_lib.py")], level=level, env={"DREX_SHARED_LIB": str(dist / lib)})
        check(r.returncode == 0, f"{level}: Python SDK suite" + ("" if r.returncode == 0 else "\n" + (r.stdout + r.stderr)[-1500:]))
        ran += 1
    check(ran > 0, f"{ran} of {len(levels)} engines ran on this CPU")

    if shutil.which("objdump") and not WIN:
        with ThreadPoolExecutor(os.cpu_count() or 1) as pool:
            for level, bad in zip(levels, pool.map(lambda l: scan(dist / f"drex_engine-{l}.so", l), levels)):
                check(not bad, f"{level}: no unguarded instructions above the level" + "".join(f"\n      {n} in {f[:150]}" for f, n in bad.most_common(8)))
    print("ALL-CPU BUILD: " + (f"{len(failures)} FAILED" if failures else "all checks passed"))
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
