"""Benchmark workloads: the grid of input (prompt) sizes, output (generated) sizes and batch sizes.

Three kinds, named like llama-bench so results line up across engines:

  ppP          prompt processing: prefill P tokens                     rate = B * P / t
  tgN          text generation: N decode steps after a 1-token prompt  rate = B * N / t
  pgP,N        prompt + generation: prefill P, then N decode steps      rate = B * (P + N) / t

A batch size B > 1 runs B independent sequences together and appends "@bB" to the name (pp512@b4).
Rates are total tokens per second across the batch.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List, Sequence

KINDS = ("pp", "tg", "pg")


@dataclass(frozen=True, order=True)
class Workload:
    batch: int
    kind: str          # "pp" | "tg" | "pg"
    input_len: int     # prompt tokens (1 for tg)
    output_len: int    # generated tokens (0 for pp)

    @property
    def name(self) -> str:
        if self.kind == "pp":
            base = f"pp{self.input_len}"
        elif self.kind == "tg":
            base = f"tg{self.output_len}"
        else:
            base = f"pg{self.input_len},{self.output_len}"
        return base if self.batch == 1 else f"{base}@b{self.batch}"

    @property
    def tokens(self) -> int:
        """Tokens counted in the rate (per run, whole batch)."""
        if self.kind == "pp":
            return self.batch * self.input_len
        if self.kind == "tg":
            return self.batch * self.output_len
        return self.batch * (self.input_len + self.output_len)

    @property
    def context(self) -> int:
        return self.input_len + self.output_len


def parse_sizes(spec: str | Sequence[int]) -> List[int]:
    """'128,512,2k' -> [128, 512, 2048]."""
    if not isinstance(spec, str):
        return [int(x) for x in spec]
    out = []
    for tok in spec.replace(" ", "").split(","):
        if not tok:
            continue
        mult = 1024 if tok.lower().endswith("k") else 1
        out.append(int(tok.rstrip("kK")) * mult)
    if any(v <= 0 for v in out):
        raise ValueError(f"sizes must be positive: {spec}")
    return out


def build_grid(input_sizes: Iterable[int], output_sizes: Iterable[int], batch_sizes: Iterable[int],
               kinds: Iterable[str] = KINDS) -> List[Workload]:
    """Every requested kind for every input / output / batch size, in llama-bench order per batch:
    all pp, then tg, then all pg."""
    kinds = [k for k in KINDS if k in set(kinds)]
    ins, outs = list(input_sizes), list(output_sizes)
    grid: List[Workload] = []
    for b in batch_sizes:
        if "pp" in kinds:
            grid += [Workload(b, "pp", p, 0) for p in ins]
        if "tg" in kinds:
            grid += [Workload(b, "tg", 1, n) for n in outs if n > 0]
        if "pg" in kinds:
            grid += [Workload(b, "pg", p, n) for n in outs if n > 0 for p in ins]
    return grid


def parse_name(name: str) -> Workload:
    """Inverse of Workload.name ('pg512,128@b4')."""
    base, _, b = name.partition("@b")
    batch = int(b) if b else 1
    if base.startswith("pp"):
        return Workload(batch, "pp", int(base[2:]), 0)
    if base.startswith("tg"):
        return Workload(batch, "tg", 1, int(base[2:]))
    if base.startswith("pg"):
        p, n = base[2:].split(",")
        return Workload(batch, "pg", int(p), int(n))
    raise ValueError(f"unknown workload name: {name}")
