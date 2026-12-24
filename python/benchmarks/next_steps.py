"""What to improve next: reads every recorded campaign, keeps the win matrix, ranks the open work.

  python -m python.benchmarks next                      # benchmarks/reports + benchmarks/win_matrix.json
  python -m python.benchmarks next --reports <folder>   # e.g. the output of `drex_cli --mode report`

A case is one machine x model x workload x device class. It compares dreX with
  * the best other engine on the same device class (class "best": on any device), and
  * for `--hw all`: the best of dreX's own single-device modes, because more devices must never be slower.

The spread of both sides decides what counts: a difference inside it is a tie, not a win or a loss.

Ranking: cases with the same cause (device, kind of work, batched or not, weight format) form one item.

  score = time a user would save x how common the case is / effort

Losses, to another engine or to dreX itself, always come before making a win larger.
"""

from __future__ import annotations

import json
import math
import re
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

from . import legacy
from .results import SCHEMA

MATRIX_SCHEMA = "drex-win-matrix/1"
MIN_SPREAD = 0.03           # two runs of the same engine differ by this much on a laptop even when their samples do not
TARGET = 1.15               # a win larger than this has no open work

# How often users meet the case. Chat: a prompt of some hundred tokens, then an answer that takes most of the time.
COMMON = {"tg": 1.0, "pg": 0.8, "pp": 0.6, "serve": 0.8, "ttft": 0.6}
# Relative effort (days). Unlisted: 3.
EFFORT = {("cpu", "tg"): 3, ("cpu", "pp"): 3, ("gpu", "tg"): 4, ("gpu", "pp"): 4, ("gpu", "serve"): 6, ("all", "tg"): 2,
          ("all", "pp"): 2, ("all", "pg"): 2}

_NAME = re.compile(r"^(pp|tg|pg|serve|ttft)(\d+)(?:,(\d+))?(?:@b(\d+))?$")


def parse_workload(name: str) -> Optional[Tuple[str, int, int, int]]:
    """'pg512,128@b4' -> ('pg', 512, 128, 4); tg64 -> ('tg', 1, 64, 1)."""
    m = _NAME.match(name)
    if not m:
        return None
    kind, a, b, batch = m.group(1), int(m.group(2)), int(m.group(3) or 0), int(m.group(4) or 1)
    return (kind, 1, a, batch) if kind == "tg" else (kind, a, b, batch)


def device_class(engine_id: str, family: str) -> str:
    """cpu | gpu | npu | all, from the engine ids of the harness, the C++ report and the older campaigns."""
    s = engine_id.lower()
    if family.startswith("drex"):
        s = s.split("-", 1)[-1]
        if s in ("cpu", "gpu", "npu"):
            return s
        return "gpu" if s in ("cuda", "vulkan", "opencl", "rocm", "metal") else "all"
    return "cpu" if s.endswith("-cpu") else "gpu"


def weight_format(model: str) -> str:
    m = re.search(r"(q\d(?:_[0-9a-z]+)*|bf16|f16|f32|fp8|int8)", model.lower())
    return m.group(1) if m else "auto"


@dataclass
class Case:
    machine: str
    model: str
    workload: str
    device: str                     # cpu | gpu | npu | all
    created: str
    drex: float
    drex_spread: float              # relative standard deviation
    rival: float = 0.0
    rival_name: str = ""
    rival_spread: float = 0.0
    own: float = 0.0                # best single-device mode of dreX (device "all" only)
    own_name: str = ""
    own_spread: float = 0.0
    source: str = ""

    def _verdict(self, other: float, spread: float) -> str:
        if other <= 0.0:
            return ""
        noise = max(MIN_SPREAD, math.hypot(self.drex_spread, spread))
        r = self.drex / other
        return "loss" if r < 1.0 - noise else "win" if r > 1.0 + noise else "tie"

    @property
    def against_rival(self) -> str:
        return self._verdict(self.rival, self.rival_spread)

    @property
    def against_own(self) -> str:
        return self._verdict(self.own, self.own_spread)

    @property
    def key(self) -> str:
        return " | ".join((self.machine, self.model, self.workload, self.device))


def _short_cpu(name: str) -> str:
    name = re.sub(r"\((?:R|TM)\)|CPU|Processor|\d+th Gen|@.*$", " ", name, flags=re.I)
    return re.sub(r"\s+", " ", name).strip() or "unknown CPU"


def machine_name(m: Dict[str, Any]) -> str:
    gpus: List[str] = []
    for a in m.get("accelerators") or []:
        n = re.sub(r"\((?:R|TM)\)|\(\d+ MiB\)|NVIDIA|GeForce|Intel|Laptop GPU|Graphics", " ", str(a.get("name", "")))
        n = re.sub(r"\s+", " ", n).strip()
        if n and n not in gpus:
            gpus.append(n)
    return " + ".join([_short_cpu(str(m.get("cpu", "")))] + gpus)


def load_campaigns(roots: Iterable[Path]) -> List[Tuple[str, Dict[str, Any]]]:
    """Every readable results file under the folders, older formats converted. Files of other kinds are skipped."""
    out = []
    for root in roots:
        files = [root] if root.is_file() else sorted(root.rglob("*.json"))
        for f in files:
            try:
                data = json.loads(f.read_text(encoding="utf-8"))
                items = [data] if data.get("schema") == SCHEMA else legacy.convert(data)
            except (ValueError, KeyError, AttributeError, TypeError, OSError):
                continue
            out += [(f.name if root.is_file() else f.relative_to(root).as_posix(), r) for r in items]
    return out


def _rate(e: Dict[str, Any], workload: str) -> Tuple[float, float]:
    r = e.get("results", {}).get(workload)
    if not r or not r.get("mean"):
        return 0.0, 0.0
    return float(r["mean"]), float(r.get("std", 0.0)) / float(r["mean"])


def cases_of(source: str, res: Dict[str, Any]) -> List[Case]:
    engines = {i: (e, device_class(i, e.get("family", ""))) for i, e in res.get("engines", {}).items()}
    names: Dict[str, None] = {}
    for e, _ in engines.values():
        for w in e.get("results", {}):
            names.setdefault(w)
    machine, model = machine_name(res.get("machine", {})), re.sub(r"\.gguf$", "", res.get("model", {}).get("name", "?"))
    out: List[Case] = []
    for w in names:
        if parse_workload(w) is None:
            continue
        for i, (e, dev) in engines.items():
            if e.get("family") != "drex":
                continue
            v, s = _rate(e, w)
            if v <= 0.0:
                continue
            c = Case(machine, model, w, dev, str(res.get("created", "")), v, s, source=source)
            for j, (o, odev) in engines.items():
                ov, os_ = _rate(o, w)
                fam = str(o.get("family", ""))
                if not fam.startswith("drex"):
                    if (odev == dev or dev == "all") and ov > c.rival:
                        c.rival, c.rival_spread, c.rival_name = ov, os_, str(o.get("label") or j)
                elif fam == "drex" and dev == "all" and odev != "all" and ov > c.own:
                    c.own, c.own_spread, c.own_name = ov, os_, str(o.get("label") or j)
            out.append(c)
    return out


def latest(cases: Iterable[Case]) -> List[Case]:
    """One entry per case: the newest measurement."""
    best: Dict[str, Case] = {}
    for c in cases:
        if c.key not in best or c.created >= best[c.key].created:
            best[c.key] = c
    return [best[k] for k in sorted(best)]


@dataclass
class Item:
    device: str
    kind: str
    batched: bool
    fmt: str
    reason: str                     # "loses to <engine>" | "`all` loses to a single device" | "win can be larger"
    cases: List[Case] = field(default_factory=list)
    score: float = 0.0
    saved: float = 0.0              # mean share of the time a user would save in these cases

    @property
    def loss(self) -> bool:
        return not self.reason.startswith("win")

    @property
    def title(self) -> str:
        what = {"tg": "generation", "pp": "prompts", "pg": "prompt + generation", "serve": "serving", "ttft": "first token"}[self.kind]
        return f"{self.device} {what}{', batched' if self.batched else ''}, {self.fmt}: {self.reason}"


def rank(cases: Iterable[Case]) -> List[Item]:
    items: Dict[Tuple, Item] = {}
    shares: Dict[Tuple, List[float]] = defaultdict(list)
    for c in cases:
        kind, _, _, batch = parse_workload(c.workload)  # type: ignore[misc]
        found: List[Tuple[str, float]] = []
        if c.against_rival == "loss":
            found.append((f"loses to {c.rival_name}", 1.0 - c.drex / c.rival))
        if c.against_own == "loss":
            found.append(("`all` loses to a single device", 1.0 - c.drex / c.own))
        if not found and c.rival > 0.0 and c.drex < TARGET * c.rival:
            found.append(("win can be larger", 1.0 - c.drex / (TARGET * c.rival)))
        for reason, saved in found:
            k = (c.device, kind, batch > 1, weight_format(c.model), reason)
            it = items.setdefault(k, Item(*k))
            it.cases.append(c)
            shares[k].append(saved)
    for k, it in items.items():
        it.saved = sum(shares[k]) / len(shares[k])
        # cases of one item share their cause: more of them make it more common, with diminishing returns
        common = COMMON[it.kind] * math.log2(1 + len(it.cases))
        it.score = it.saved * common / EFFORT.get((it.device, it.kind), 3)
    return sorted(items.values(), key=lambda i: (not i.loss, -i.score))


def matrix(cases: List[Case]) -> Dict[str, Any]:
    rows = []
    for c in cases:
        row: Dict[str, Any] = {"machine": c.machine, "model": c.model, "workload": c.workload, "device": c.device,
                               "measured": c.created[:10], "source": c.source, "drex": round(c.drex, 2), "spread": round(c.drex_spread, 4)}
        if c.rival > 0.0:
            row.update(rival=c.rival_name, rival_rate=round(c.rival, 2), ratio=round(c.drex / c.rival, 3), verdict=c.against_rival)
        if c.own > 0.0:
            row.update(best_own=c.own_name, best_own_rate=round(c.own, 2), own_ratio=round(c.drex / c.own, 3), own_verdict=c.against_own)
        rows.append(row)
    return {"schema": MATRIX_SCHEMA, "cases": rows}


def summary(cases: List[Case], items: List[Item], top: int = 12) -> str:
    n = defaultdict(lambda: defaultdict(int))
    for c in cases:
        if c.against_rival:
            n[c.machine, c.device][c.against_rival] += 1
        if c.against_own == "loss":
            n[c.machine, c.device]["own"] += 1
    lines = [f"{'machine':<44} {'device':<6} {'win':>4} {'tie':>4} {'loss':>5} {'slower than own single device':>30}"]
    for (machine, dev), v in sorted(n.items()):
        lines.append(f"{machine[:44]:<44} {dev:<6} {v['win']:>4} {v['tie']:>4} {v['loss']:>5} {v['own'] if dev == 'all' else '-':>30}")
    lines += ["", "Next, most useful first (losses before wins):"]
    for i, it in enumerate(items[:top], 1):
        worst = min(it.cases, key=lambda c: c.drex / (c.own if "single" in it.reason else c.rival))
        other = worst.own if "single" in it.reason else worst.rival
        lines.append(f"{i:>3}. {it.title}  [{len(it.cases)} case{'s' * (len(it.cases) != 1)}, {100 * it.saved:.0f}% of the time, score {it.score:.3f}]")
        lines.append(f"     worst: {worst.model} {worst.workload}: {worst.drex:.0f} vs {other:.0f} tok/s ({worst.machine})")
    if not items:
        lines.append("  nothing: every measured case is a clear win")
    return "\n".join(lines)
