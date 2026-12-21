"""Convert the pre-v5 report JSON files into drex-bench/1 results so old campaigns render with the new report.

  * llama.cpp comparisons (scripts/bench_vs_llamacpp.py): {"drex": {"modes": ...}, "llamacpp": {"configs": ...}}
  * vLLM comparison (scripts/bench_vs_vllm.py): {"models": [...], "optimized_drex_mean": ..., "baseline_vllm": ...}
    holds several models; it becomes one results file per model.
"""

from __future__ import annotations

from typing import Any, Dict, List

from .results import new_results, summarize
from .workloads import parse_name


def _valid(name: str) -> bool:
    try:
        parse_name(name)
        return True
    except ValueError:
        return False  # derived keys such as tg128_after_512 (decode rate at a given context)


def _metrics(src: Dict[str, Any]) -> Dict[str, Any]:
    out = {}
    for key, m in src.items():
        if not _valid(key):
            continue
        samples = [float(x) for x in m.get("samples") or [m.get("avg_ts", 0.0)]]
        r = summarize(samples)
        r["mean"], r["std"] = float(m.get("avg_ts", r["mean"])), float(m.get("stddev_ts", r["std"]))
        out[key] = r
    return out


def from_llamacpp_report(d: Dict[str, Any]) -> Dict[str, Any]:
    machine = {"cpu": d.get("cpu_model", "?"), "cores_physical": d.get("physical_cores"),
               "cores_logical": d.get("logical_cores"), "os": "", "hw_profile": {"best_isa": d.get("best_isa")},
               "accelerators": [{"name": d.get("gpu_summary", "")}] if d.get("gpu_summary") else []}
    model = {"name": d.get("model_name", "?"), "path": d.get("model_path", "")}
    config = {"input_sizes": d.get("prompts", []), "output_sizes": [d.get("gen_tokens")], "batch_sizes": [1],
              "reps": d.get("reps"), "warmups": d.get("warmups"), "cooldown_s": d.get("cooldown"),
              "threads": d.get("threads"), "imported_from": "bench_vs_llamacpp"}
    res = new_results(f"{model['name']}: dreX vs llama.cpp", model, config, machine)
    res["created"] = d.get("timestamp", res["created"])
    for mode, m in d.get("drex", {}).get("modes", {}).items():
        meta = {"placement": m.get("placement", "")}
        extra = {k: v.get("avg_ts") for k, v in m.get("metrics", {}).items() if not _valid(k)}
        if extra:
            meta["extra_metrics"] = extra
        if m.get("strategy"):
            meta["strategy"] = m["strategy"]
        res["engines"][f"drex-{mode}"] = {"label": f"dreX {mode}", "family": "drex", "version": "",
                                          "meta": meta, "results": _metrics(m.get("metrics", {})), "errors": {}}
    for cfg, m in d.get("llamacpp", {}).get("configs", {}).items():
        meta = m.get("meta", {})
        res["engines"][f"llamacpp-{cfg}"] = {
            "label": "llama.cpp CPU" if cfg == "cpu" else f"llama.cpp {cfg.capitalize()}", "family": "llama.cpp",
            "version": f"b{meta.get('build_number')}" if meta.get("build_number") else "", "meta": meta,
            "results": _metrics(m.get("metrics", {})), "errors": {}}
    return res


def from_vllm_report(d: Dict[str, Any]) -> List[Dict[str, Any]]:
    hw = d.get("hardware", {})
    machine = {"cpu": hw.get("cpu", "?"), "os": hw.get("os", ""), "accelerators": [{"name": hw.get("gpu", "?")}],
               "driver": hw.get("driver", "")}
    out = []
    for m in d.get("models", []):
        k = m["key"]
        mean, std = d.get("optimized_drex_mean", {}).get(k, {}), d.get("optimized_drex_std", {}).get(k, {})
        names = [n for n in mean if _valid(n)]
        sizes = sorted({parse_name(n).input_len for n in names if parse_name(n).kind != "tg"})
        outs = sorted({parse_name(n).output_len for n in names if parse_name(n).output_len})
        config = {"input_sizes": sizes, "output_sizes": outs, "batch_sizes": [1], "imported_from": "bench_vs_vllm"}
        res = new_results(f"{m.get('title', k)}: dreX vs vLLM {hw.get('vllm_version', '')}".strip(),
                          {"name": m.get("short", k), "quant": m.get("quant", "")}, config, machine)
        res["created"] = d.get("generated_utc", res["created"])

        def eng(label: str, fam: str, vals: Dict[str, float], stds: Dict[str, float] | None = None, version: str = "") -> Dict[str, Any]:
            extra = {n: v for n, v in vals.items() if not _valid(n)}
            return {"label": label, "family": fam, "version": version, "meta": {"extra_metrics": extra} if extra else {},
                    "results": {n: {"samples": [v], "mean": v, "std": (stds or {}).get(n, 0.0)}
                                for n, v in vals.items() if _valid(n)},
                    "errors": {}}
        res["engines"]["drex-cuda"] = eng("dreX (tuned)", "drex", mean, std)
        res["engines"]["drex-baseline"] = eng("dreX (untuned)", "drex-untuned", d.get("baseline_drex", {}).get(k, {}))
        res["engines"]["vllm"] = eng("vLLM", "vllm", d.get("baseline_vllm", {}).get(k, {}), version=hw.get("vllm_version", ""))
        if m.get("parity"):
            res["engines"]["drex-cuda"]["meta"]["placement"] = f"parity: {m['parity']}"
        out.append(res)
    return out


def convert(d: Dict[str, Any]) -> List[Dict[str, Any]]:
    if "llamacpp" in d and "drex" in d:
        return [from_llamacpp_report(d)]
    if "models" in d and "optimized_drex_mean" in d:
        return from_vllm_report(d)
    raise ValueError("unrecognised legacy report format")
