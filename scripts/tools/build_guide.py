#!/usr/bin/env python3
"""Generate docs/guide.md: every page of docs/ and every folder README in one file, in pipeline order.

  python3 scripts/tools/build_guide.py           # rewrite docs/guide.md
  python3 scripts/tools/build_guide.py --check   # exit 1 if docs/guide.md is out of date (run by check_repo.py)

docs/guide.md is generated: edit the source pages, then rerun this script. To add a page to the guide, add
it to PARTS below (a page missing from PARTS is reported, so new docs are not silently left out).
"""

from __future__ import annotations

import argparse
import os
import re
import sys
from pathlib import Path
from typing import Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "docs" / "guide.md"

# (part title, [source files]) in reading order: use -> pipeline stages -> how-to -> reference -> background
PARTS: List[Tuple[str, List[str]]] = [
    ("Start", ["docs/getting-started.md", "docs/building.md", "docs/architecture.md"]),
    ("The pipeline, stage by stage", [
        "drex/README.md", "drex/common/README.md",
        "drex/profiler/README.md", "drex/tuner/README.md", "drex/planner/README.md",
        "drex/loader/README.md", "drex/loader/tokenizer/README.md",
        "drex/models/README.md", "drex/models/layers/README.md",
        "drex/kernels/README.md", "drex/kernels/cpu/README.md",
        "drex/kernels/gpu/README.md", "drex/kernels/gpu/cuda/README.md", "drex/kernels/gpu/rocm/README.md",
        "drex/kernels/gpu/opencl/README.md", "drex/kernels/gpu/vulkan/README.md", "drex/kernels/gpu/metal/README.md",
        "drex/kernels/npu/README.md", "drex/kernels/npu/qnn_htp/README.md", "drex/kernels/npu/directml/README.md",
        "drex/kernels/npu/openvino/README.md", "drex/kernels/npu/hailo/README.md",
        "drex/hal/README.md", "drex/execution/README.md",
    ]),
    ("Heterogeneous execution in depth", [
        "docs/heterogeneous-execution.md", "docs/memory-layouts.md", "docs/platforms.md",
    ]),
    ("Tools, Python, scripts, tests and benchmarks", [
        "tools/README.md", "python/README.md", "python/benchmarks/README.md", "scripts/README.md",
        "tests/README.md", "docs/testing.md", "docs/benchmarking.md", "benchmarks/README.md", "docs/android.md",
    ]),
    ("Extending DREX", [
        "docs/extending/README.md", "docs/extending/add-model.md", "docs/extending/add-cpu-kernel.md",
        "docs/extending/add-gpu-npu-backend.md", "docs/extending/add-weight-format.md",
        "docs/extending/add-c-api.md", "docs/extending/other.md",
    ]),
    ("Reference", [
        "docs/reference/models-formats-hardware.md", "docs/reference/cli.md", "docs/reference/environment.md",
        "docs/reference/c-api.md", "docs/reference/python-sdk.md", "docs/troubleshooting.md",
    ]),
    ("Background and case studies", [
        "docs/theory.md", "docs/case-studies/roofline-vs-llamacpp.md", "docs/case-studies/cuda-engine-vs-vllm.md",
    ]),
]
# docs/ pages deliberately not in the guide
NOT_IN_GUIDE = {"docs/README.md", "docs/guide.md"}

_LINK = re.compile(r"(?<!\!)(\[[^\]]*\])\(([^)\s]+)\)")
_FENCE = re.compile(r"^\s*(```|~~~)")


def anchor_id(src: str) -> str:
    return "guide-" + re.sub(r"[^a-z0-9]+", "-", src.lower()).strip("-")


def rewrite(src: str, text: str, included: Dict[str, str]) -> str:
    """Shift headings down one level and re-point relative links from src's folder to docs/."""
    src_dir = (ROOT / src).parent

    def fix_link(m: re.Match) -> str:
        label, target = m.group(1), m.group(2)
        path, _, frag = target.partition("#")
        if re.match(r"^[a-z]+:", path):
            return m.group(0)
        if not path:                                    # same-page anchor: the heading text is unchanged
            return m.group(0)
        dest = (src_dir / path).resolve()
        try:
            dest_rel = dest.relative_to(ROOT).as_posix()
        except ValueError:
            return m.group(0)
        if dest_rel in included and not frag:
            return f"{label}(#{included[dest_rel]})"
        new = os.path.relpath(dest, OUT.parent).replace(os.sep, "/")
        return f"{label}({new}{'#' + frag if frag else ''})"

    out, in_fence = [], False
    for line in text.splitlines():
        if _FENCE.match(line):
            in_fence = not in_fence
        elif not in_fence:
            if re.match(r"^#{1,5}\s", line):
                line = "#" + line
            line = _LINK.sub(fix_link, line)
        out.append(line)
    return "\n".join(out).strip() + "\n"


def build() -> str:
    included = {s: anchor_id(s) for _, files in PARTS for s in files}
    missing = [s for s in included if not (ROOT / s).exists()]
    if missing:
        raise SystemExit("build_guide: listed in PARTS but missing: " + ", ".join(missing))
    unlisted = sorted(p.relative_to(ROOT).as_posix() for p in (ROOT / "docs").rglob("*.md")
                      if p.relative_to(ROOT).as_posix() not in set(included) | NOT_IN_GUIDE)
    if unlisted:
        raise SystemExit("build_guide: add these pages to PARTS in scripts/tools/build_guide.py: " + ", ".join(unlisted))

    toc, body = [], []
    for title, files in PARTS:
        toc.append(f"- **{title}**")
        body.append(f"# {title}\n")
        for s in files:
            text = (ROOT / s).read_text(encoding="utf-8")
            h1 = re.search(r"^#\s+(.+)$", text, flags=re.M)
            toc.append(f"  - [{h1.group(1).replace('`', '') if h1 else s}](#{included[s]}) (`{s}`)")
            body.append(f'<a id="{included[s]}"></a>\n\n<sub>Source: [`{s}`]({os.path.relpath(ROOT / s, OUT.parent)})</sub>\n')
            body.append(rewrite(s, text, included))
    head = ("<!-- GENERATED by scripts/tools/build_guide.py from docs/ and the folder READMEs. Do not edit: edit the"
            " source page and rerun the script. -->\n\n# The DREX guide\n\nEverything in `docs/` and every folder"
            " README in one file, in reading order. Each section names its source page.\n\n## Contents\n\n")
    return head + "\n".join(toc) + "\n\n" + "\n".join(body)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="fail if docs/guide.md differs from the generated text")
    args = ap.parse_args()
    text = build()
    if args.check:
        if not OUT.exists() or OUT.read_text(encoding="utf-8") != text:
            print("docs/guide.md is out of date: run python3 scripts/tools/build_guide.py")
            return 1
        return 0
    OUT.write_text(text, encoding="utf-8")
    print(f"wrote {OUT.relative_to(ROOT)} ({len(text.splitlines())} lines)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
