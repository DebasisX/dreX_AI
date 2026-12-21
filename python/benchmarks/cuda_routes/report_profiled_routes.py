"""Export all requested campaign cells, including every omission, as a CSV."""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path

from check_profiled_routes import MODES, targets_in_order


def collect(campaign, directory, automatic=None):
    for model in ("q4", "q8", "f16"):
        base = json.loads((campaign / "results" / "reports" / f"benchmark_{model}.json").read_text())
        for mode in MODES:
            source = automatic if mode == "all" and automatic else directory
            path = source / f"{model}.{mode}.json"
            result = json.loads(path.read_text()) if path.exists() else {}
            if result.get("model", base["model"])[2] != base["model"][2]:
                raise ValueError(f"baseline mismatch in {path}")
            checks = result.get("stress_checks", [])
            separate = source / f"{model}.{mode}.checks.json"
            if not checks and separate.is_file() and result.get("active"):
                extra = json.loads(separate.read_text())
                if (extra.get("status") == "checked" and extra.get("model") == result.get("model") and
                        extra.get("active", {}).get("key") == result.get("active", {}).get("key") and
                        extra.get("active", {}).get("active", {}) == result.get("active", {}).get("active", {})):
                    checks = extra.get("stress_checks", [])
            stress = min((v["cosine"] for v in checks if v.get("cosine") is not None), default=None)
            reference = {"cpu": "cpu", "cuda": "cuda", "vulkan": "vulkan"}.get(mode)
            refs = {k: v["metrics"] for k, v in base["results"].items()
                    if k.startswith("llama-") and (not reference or k == "llama-" + reference)}
            targets = {k: max(m[k]["avg_ts"] for m in refs.values()) for k in set().union(*refs.values())}
            for key, target in targets_in_order(targets):
                row = result.get("measurements", {}).get(key, {})
                rate = row.get("rate")
                if rate and (len(checks) != 2 or stress is None or not stress >= 0.995):
                    raise ValueError(f"missing or failed stress check in {path}")
                if rate and (min(result["hits"], result["cpu_hits"]) < 6 or not result["cosine"] >= 0.995):
                    raise ValueError(f"unexpected ranked invalid sample in {path}")
                status = row.get("status", "not timed")
                route = result.get("status", "not attempted")
                if key == result.get("stage") and "timeout" in route:
                    status = route
                best = max(refs, key=lambda k: refs[k][key]["avg_ts"])
                check = result.get("checked", {})
                yield dict(model=model, mode=mode, workload=key, status=status, route_status=route,
                           kernel_revision=result.get("active", {}).get("active", {}).get("kernel_revision"),
                           route_requested=result.get("active", {}).get("requested_placement", ""),
                           backend=result.get("active", {}).get("active", {}).get("plan", {}).get("backend", ""),
                           min_stress_cosine=stress,
                           logits_placement=check.get("executed_placement", ""),
                           reason=result.get("reason") or result.get("tuning", {}).get("note", ""),
                           stage=result.get("stage", ""),
                           drex_ts=round(rate, 3) if rate else None, baseline=best, baseline_ts=round(target, 3),
                           ratio=round(rate / target, 5) if rate else None,
                           samples=json.dumps(row.get("samples", [])),
                           reference_samples=json.dumps(refs[best][key]["samples"]),
                           p_upper=max(row.get("p_upper", {}).values(), default=None) if rate and
                           all(x is not None for x in row.get("p_upper", {}).values()) else None,
                           oracle_hits=result.get("hits"), cpu_hits=result.get("cpu_hits"),
                           cosine=result.get("cosine"), placement=row.get("placement", ""),
                           model_sha256=base["model"][2])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign", type=Path)
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--automatic", type=Path, help="Separate final automatic run")
    args = parser.parse_args()
    rows = list(collect(args.campaign, args.directory, args.automatic))
    with args.output.open("w", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for mode in MODES:
        print(mode, dict(Counter(r["status"] for r in rows if r["mode"] == mode)))
