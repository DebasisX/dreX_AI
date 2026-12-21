"""Results file (JSON, schema "drex-bench/1"): one benchmark campaign = one model on one machine.

{
  "schema": "drex-bench/1",
  "created": "2026-12-21T10:00:00Z",
  "title": "...",
  "machine": {"os", "cpu", "cores_physical", "cores_logical", "hw_profile": {...subset}},
  "model":   {"name", "path", "size_bytes"},
  "config":  {"input_sizes", "output_sizes", "batch_sizes", "kinds", "reps", "warmups", "cooldown_s", ...},
  "engines": {
     "<engine id>": {"label", "family": "drex|llama.cpp|vllm", "version", "meta": {...},
                     "results": {"<workload name>": {"samples": [tok/s...], "mean", "std"}},
                     "errors": {"<workload name>": "reason"}}
  }
}
"""

from __future__ import annotations

import datetime as dt
import json
import math
import os
import platform
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

SCHEMA = "drex-bench/1"


def mean_std(vals: List[float]) -> tuple[float, float]:
    if not vals:
        return 0.0, 0.0
    m = sum(vals) / len(vals)
    v = sum((x - m) ** 2 for x in vals) / (len(vals) - 1) if len(vals) > 1 else 0.0
    return m, math.sqrt(v)


def geomean(vals: Iterable[float]) -> float:
    vals = [v for v in vals if v > 0]
    return math.exp(sum(math.log(v) for v in vals) / len(vals)) if vals else 0.0


def summarize(samples: List[float]) -> Dict[str, Any]:
    m, s = mean_std(samples)
    return {"samples": samples, "mean": m, "std": s}


def machine_info(hw_profile: Optional[Path] = None) -> Dict[str, Any]:
    info: Dict[str, Any] = {
        "os": f"{platform.system()} {platform.release()}",
        "arch": platform.machine(),
        "cpu": platform.processor() or platform.machine(),
        "cores_logical": os.cpu_count() or 0,
        "python": platform.python_version(),
    }
    if hw_profile and Path(hw_profile).exists():
        try:
            p = json.loads(Path(hw_profile).read_text(encoding="utf-8"))
            info["cpu"] = p.get("cpu_model", info["cpu"])
            info["cores_physical"] = p.get("physical_cores")
            info["cores_logical"] = p.get("logical_cores", info["cores_logical"])
            keep = ("best_isa", "cpu_vendor", "cpu_model", "physical_cores", "logical_cores", "dram_bw_gbps",
                    "measured_bf16_gflops", "measured_vnni_gops")
            info["hw_profile"] = {k: p[k] for k in keep if k in p}
            info["accelerators"] = [
                {"name": a.get("caps", a).get("name", a.get("name", "?")), "backend": a.get("backend", a.get("caps", {}).get("backend", "?"))}
                for a in p.get("accelerators", []) if isinstance(a, dict)
            ]
        except Exception:  # noqa: BLE001 - a broken profile must not stop a benchmark
            pass
    return info


def new_results(title: str, model: Dict[str, Any], config: Dict[str, Any], machine: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "schema": SCHEMA,
        "created": dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z"),
        "title": title,
        "machine": machine,
        "model": model,
        "config": config,
        "engines": {},
    }


def save(results: Dict[str, Any], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(results, indent=1), encoding="utf-8")
    return path


def load(path: Path) -> Dict[str, Any]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if data.get("schema") != SCHEMA:
        raise ValueError(f"{path}: not a {SCHEMA} file (use `import-legacy` for pre-v5 reports)")
    return data


def workload_names(results: Dict[str, Any]) -> List[str]:
    """Union of measured workloads, in first-seen order."""
    seen: Dict[str, None] = {}
    for e in results["engines"].values():
        for k in list(e.get("results", {})) + list(e.get("errors", {})):
            seen.setdefault(k, None)
    return list(seen)
