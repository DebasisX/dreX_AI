#!/usr/bin/env python3
"""Win matrix and worklist (python/benchmarks/next_steps.py) on made-up campaigns whose right answer is known. Standard library only."""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from python.benchmarks import next_steps as ns  # noqa: E402


def engine(family: str, label: str, rates: dict, std: float = 0.01) -> dict:
    return {"family": family, "label": label, "results": {w: {"mean": v, "std": v * std, "samples": [v]} for w, v in rates.items()}}


def campaign(model: str, engines: dict, created: str = "2026-12-24T10:00:00Z", cpu: str = "Intel(R) Core(TM) i7-1 CPU @ 2GHz") -> dict:
    return {"schema": "drex-bench/1", "created": created, "machine": {"cpu": cpu, "accelerators": [{"name": "NVIDIA GeForce X"}]},
            "model": {"name": model}, "engines": engines}


def cases(*campaigns: dict) -> list:
    return ns.latest(c for i, r in enumerate(campaigns) for c in ns.cases_of(f"r{i}", r))


def check(ok: bool, what: str) -> None:
    if not ok:
        raise AssertionError(what)


def names() -> None:
    check(ns.parse_workload("pg512,128@b4") == ("pg", 512, 128, 4), "prompt + generation, batched")
    check(ns.parse_workload("tg64") == ("tg", 1, 64, 1), "generation")
    check(ns.parse_workload("nonsense") is None, "unknown names are skipped")
    check(ns.device_class("drex-cuda", "drex") == "gpu" and ns.device_class("drex-cpu+gpu", "drex") == "all", "dreX modes")
    check(ns.device_class("llamacpp-cpu", "llama.cpp") == "cpu" and ns.device_class("vllm", "vllm") == "gpu", "other engines")
    check(ns.weight_format("Qwen2.5-0.5B-Instruct-Q4_K_M") == "q4_k_m" and ns.weight_format("m-f16") == "f16", "weight format")


def verdicts() -> None:
    c = {x.device: x for x in cases(campaign("m-Q4_0.gguf", {
        "drex-cpu": engine("drex", "dreX cpu", {"tg64": 50.0}),
        "drex-gpu": engine("drex", "dreX gpu", {"tg64": 200.0}),
        "drex-all": engine("drex", "dreX all", {"tg64": 150.0}),
        "llamacpp-cpu": engine("llama.cpp", "llama.cpp CPU", {"tg64": 51.0}),
        "llamacpp-gpu": engine("llama.cpp", "llama.cpp CUDA", {"tg64": 100.0})}))}
    check(c["cpu"].against_rival == "tie", "a difference inside the spread is a tie")
    check(c["gpu"].against_rival == "win" and c["gpu"].rival == 100.0, "devices are compared with the same device")
    check(c["all"].against_rival == "win" and c["all"].rival_name == "llama.cpp CUDA", "`all` is compared with the best rival")
    check(c["all"].against_own == "loss" and c["all"].own_name == "dreX gpu", "`all` must not lose to a single device")
    noisy = cases(campaign("m-Q4_0.gguf", {"drex-cpu": engine("drex", "d", {"tg64": 90.0}, 0.2),
                                           "llamacpp-cpu": engine("llama.cpp", "l", {"tg64": 100.0})}))
    check(noisy[0].against_rival == "tie", "noisy runs prove nothing")


def order() -> None:
    items = ns.rank(cases(
        campaign("a-Q4_0.gguf", {"drex-cpu": engine("drex", "d", {"tg64": 50.0, "pp512": 1000.0}),
                                 "llamacpp-cpu": engine("llama.cpp", "l", {"tg64": 100.0, "pp512": 980.0})}),
        campaign("b-F16.gguf", {"drex-cpu": engine("drex", "d", {"pp128": 90.0, "tg64": 300.0}),
                                "llamacpp-cpu": engine("llama.cpp", "l", {"pp128": 100.0, "tg64": 100.0})})))
    check([i.title for i in items] == ["cpu generation, q4_0: loses to l", "cpu prompts, f16: loses to l", "cpu prompts, q4_0: win can be larger"],
          "large and common losses first, then small ones, then wins that can grow; a clear win is no work: " + str([i.title for i in items]))
    many = campaign("a-Q4_0.gguf", {"drex-cpu": engine("drex", "d", {f"pp{n}": 80.0 for n in (128, 256, 512, 1024)}),
                                    "llamacpp-cpu": engine("llama.cpp", "l", {f"pp{n}": 100.0 for n in (128, 256, 512, 1024)})})
    check(len(ns.rank(cases(many))) == 1 and len(ns.rank(cases(many))[0].cases) == 4, "cases with one cause form one item")


def newest_counts() -> None:
    old = campaign("a-Q4_0.gguf", {"drex-cpu": engine("drex", "d", {"tg64": 50.0}), "llamacpp-cpu": engine("llama.cpp", "l", {"tg64": 100.0})})
    new = campaign("a-Q4_0.gguf", {"drex-cpu": engine("drex", "d", {"tg64": 150.0}), "llamacpp-cpu": engine("llama.cpp", "l", {"tg64": 100.0})},
                   "2026-12-25T10:00:00Z")
    for pair in ((old, new), (new, old)):
        check([c.against_rival for c in cases(*pair)] == ["win"], "a newer measurement replaces the older one")


def files() -> None:
    from python.benchmarks.__main__ import main
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        (root / "r").mkdir()
        (root / "r" / "results.json").write_text(json.dumps(campaign("a-Q4_0.gguf", {
            "drex-cpu": engine("drex", "d", {"tg64": 50.0}), "llamacpp-cpu": engine("llama.cpp", "l", {"tg64": 100.0})})), encoding="utf-8")
        (root / "r" / "other.json").write_text('{"schema": "something else"}', encoding="utf-8")
        check(main(["next", "--reports", str(root / "r"), "--matrix", str(root / "m.json")]) == 0, "the command runs")
        m = json.loads((root / "m.json").read_text(encoding="utf-8"))
        check(m["cases"][0]["verdict"] == "loss" and m["cases"][0]["ratio"] == 0.5, "losses are written to the win matrix")
        check("Users" not in json.dumps(m) and str(root) not in json.dumps(m), "no folder of this machine in the win matrix")


if __name__ == "__main__":
    for t in (names, verdicts, order, newest_counts, files):
        t()
        print(f"[PASS] {t.__name__}")
