#!/usr/bin/env python3
"""Repository hygiene checks, run in CI. Exit code 1 when any check fails.

  python3 scripts/tools/check_repo.py            # all checks
  python3 scripts/tools/check_repo.py --list-edges   # print today's cross-stage include edges

Checks
  readmes   every source folder documents itself (README.md: role, inputs/outputs, dependencies, how to extend)
  links     relative links in tracked markdown files point at files (and #headings) that exist
  stale     no references to pre-v5 paths (include/drex, src/backends, root scripts, legacy test names...)
  layering  #include "drex/<stage>/..." edges between pipeline stages stay within scripts/tools/layering.json:
            a new dependency between stages is a design decision; add it there with a reason, and update
            docs/architecture.md
  forward   drex/starter/c_api_forward.cpp matches what scripts/tools/gen_c_api_forward.py generates
  guide     docs/guide.md matches what scripts/tools/build_guide.py generates
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Set, Tuple

ROOT = Path(__file__).resolve().parents[2]
LAYERING = ROOT / "scripts" / "tools" / "layering.json"

# folders whose every subfolder needs a README.md (data-only folders are excluded below)
README_ROOTS = ["drex", "tools", "tests", "python", "scripts", "benchmarks", "cmake", "docs"]
README_SKIP_PARTS = {"__pycache__", "fixtures", "results", "shaders", "reports", "profiles", "extending",
                     "reference", "case-studies"}

STALE = [
    (r"include/drex/", "headers moved to drex/<stage>/"),
    (r"src/backends/", "backends moved to drex/kernels/{gpu,npu}/"),
    (r"hw_autotuner(_v[67])?\.hpp", "renamed drex/tuner/autotuner*.hpp"),
    (r"test_drex_v[34]", "legacy suites were ported into tests/<stage>/"),
    (r"test_v6_profile", "moved to tests/profiler/test_profile.cpp"),
    (r"\bBOOK_\d", "the books were merged into docs/"),
    (r"(?<![\w/])(chat_linux\.sh|chat_win\.bat|build-android\.(sh|bat)|bench_vs_llamacpp\.(bat|py)|bench_vs_vllm\.py)",
     "root scripts moved to scripts/{setup,build,run}/"),
    (r"(?<![\w/])(\./|\.\\)(build|build_lib|profile|bench|machine_setup)\.(sh|bat)", "root scripts moved to scripts/"),
    (r"scripts/(bench_models|synth_models|drex_io_helper|quantize_to_gguf|win_env)", "moved under python/ or scripts/setup/"),
    (r"(?<!python/)tests/run_all\.py", "moved to python/tests/run_all.py"),
    (r"tests/common/drex_test\.hpp", "moved to tests/framework/drex_test.hpp"),
]
STALE_EXEMPT = {"CHANGELOG.md", "scripts/tools/check_repo.py"}
TEXT_EXT = {".md", ".py", ".sh", ".bat", ".ps1", ".txt", ".cmake", ".hpp", ".cpp", ".h", ".json", ".yml", ".yaml",
            ".kts", ".kt", ".gradle", ".toml", ".cfg", ".in"}


def tracked() -> List[Path]:
    out = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True).stdout
    return [ROOT / p for p in out.splitlines() if (ROOT / p).exists()]


def rel(p: Path) -> str:
    return p.relative_to(ROOT).as_posix()


# --------------------------------------------------------------------------------------------- readmes
def check_readmes(files: List[Path]) -> List[str]:
    dirs: Set[Path] = set()
    for f in files:
        r = f.relative_to(ROOT)
        if r.parts[0] not in README_ROOTS:
            continue
        for i in range(1, len(r.parts)):
            d = r.parts[:i]
            if README_SKIP_PARTS & set(d[1:]):
                break
            dirs.add(ROOT.joinpath(*d))
    readmes = {f for f in files if f.name == "README.md"}      # tracked only: an ignored README does not count
    return [f"{rel(d)}/ has no tracked README.md" for d in sorted(dirs) if (d / "README.md") not in readmes]


# --------------------------------------------------------------------------------------------- links
_LINK = re.compile(r"(?<!\!)\[[^\]]*\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)")


def _slug(heading: str) -> str:
    """GitHub's anchor for a heading: rendered text, lower-cased, punctuation dropped, spaces -> '-'."""
    t = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", heading)      # [text](url) -> text
    t = re.sub(r"<[^>]+>", "", t).replace("`", "").replace("*", "").strip().lower()
    t = re.sub(r"[^\w\- ]", "", t)
    return t.replace(" ", "-")


_ANCHORS: Dict[Path, Set[str]] = {}


def anchors(md: Path) -> Set[str]:
    if md not in _ANCHORS:
        seen: Dict[str, int] = {}
        out: Set[str] = set()
        text = re.sub(r"```.*?```", "", md.read_text(encoding="utf-8", errors="replace"), flags=re.S)
        for m in re.finditer(r"^#{1,6}\s+(.+?)\s*#*\s*$", text, flags=re.M):
            base = _slug(m.group(1))
            n = seen.get(base, 0)
            seen[base] = n + 1
            out.add(base if n == 0 else f"{base}-{n}")
        out |= set(re.findall(r'<a\s+(?:name|id)="([^"]+)"', text))
        _ANCHORS[md] = out
    return _ANCHORS[md]


def check_links(files: List[Path]) -> List[str]:
    errs = []
    for f in files:
        if f.suffix != ".md":
            continue
        text = re.sub(r"```.*?```", "", f.read_text(encoding="utf-8", errors="replace"), flags=re.S)
        text = re.sub(r"`[^`\n]*`", "", text)
        for m in _LINK.finditer(text):
            target, _, frag = m.group(1).partition("#")
            if re.match(r"^[a-z]+:", target):
                continue
            dest = (f.parent / target) if target else f
            if not dest.exists():
                errs.append(f"{rel(f)}: broken link -> {m.group(1)}")
            elif frag and dest.suffix == ".md" and frag not in anchors(dest.resolve()):
                errs.append(f"{rel(f)}: no heading for anchor -> {m.group(1)}")
    return errs


# --------------------------------------------------------------------------------------------- stale
def check_stale(files: List[Path]) -> List[str]:
    errs = []
    pats = [(re.compile(p), why) for p, why in STALE]
    for f in files:
        r = rel(f)
        if r in STALE_EXEMPT or f.suffix.lower() not in TEXT_EXT or r.startswith("benchmarks/reports/"):
            continue
        for ln, line in enumerate(f.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
            for pat, why in pats:
                if pat.search(line):
                    errs.append(f"{r}:{ln}: stale path '{pat.search(line).group(0)}' ({why})")
    return errs


# --------------------------------------------------------------------------------------------- layering
def _stage(path: str) -> str:
    parts = Path(path).parts
    if len(parts) < 3:
        return "root"
    return f"kernels/{parts[2]}" if parts[1] == "kernels" and len(parts) > 3 else parts[1]


def include_edges() -> Dict[Tuple[str, str], List[str]]:
    edges: Dict[Tuple[str, str], List[str]] = {}
    for f in sorted((ROOT / "drex").rglob("*")):
        if f.suffix not in (".hpp", ".cpp", ".h", ".mm"):
            continue
        a = _stage(rel(f))
        for m in re.finditer(r'#\s*include\s*"(drex/[^"]+)"', f.read_text(encoding="utf-8", errors="replace")):
            b = _stage(m.group(1))
            if a != b and b != "root":
                edges.setdefault((a, b), []).append(f"{rel(f)} -> {m.group(1)}")
    return edges


def check_layering() -> List[str]:
    allowed = {tuple(e.split(" -> ")) for e in json.loads(LAYERING.read_text(encoding="utf-8"))["allowed"]}
    errs = []
    for (a, b), where in sorted(include_edges().items()):
        if (a, b) not in allowed:
            errs.append(f"new stage dependency {a} -> {b} (e.g. {where[0]}): add it to scripts/tools/layering.json "
                        f"with a reason and update docs/architecture.md, or move the code")
    return errs


# --------------------------------------------------------------------------------------------- guide
def check_guide() -> List[str]:
    gen = ROOT / "scripts" / "tools" / "build_guide.py"
    if not gen.exists():
        return []
    p = subprocess.run([sys.executable, str(gen), "--check"], cwd=ROOT, capture_output=True, text=True)
    return [] if p.returncode == 0 else [(p.stdout + p.stderr).strip() or "docs/guide.md is out of date"]


def check_forward() -> List[str]:
    sys.path.insert(0, str(ROOT / "scripts" / "tools"))
    import gen_c_api_forward as gen
    if gen.OUTPUT.read_text(encoding="utf-8") == gen.generate():
        return []
    return ["drex/starter/c_api_forward.cpp is out of date: run python3 scripts/tools/gen_c_api_forward.py"]


def main(argv: Iterable[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--list-edges", action="store_true")
    args = ap.parse_args(list(argv) if argv is not None else None)
    if args.list_edges:
        for (a, b), where in sorted(include_edges().items()):
            print(f"{a:14s} -> {b:14s} {len(where):3d}")
        return 0
    files = tracked()
    results = {"readmes": check_readmes(files), "links": check_links(files), "stale": check_stale(files),
               "layering": check_layering(), "forward": check_forward(), "guide": check_guide()}
    failed = 0
    for name, errs in results.items():
        print(f"[{'FAIL' if errs else ' OK '}] {name}" + (f" ({len(errs)})" if errs else ""))
        for e in errs[:200]:
            print(f"       {e}")
        failed += bool(errs)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
