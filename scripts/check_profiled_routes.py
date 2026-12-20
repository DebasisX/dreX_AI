"""Check profiled text inference against an existing campaign. No llama.cpp runs."""
import argparse
import hashlib
import os
import subprocess
import threading
import array
import json
import math
from pathlib import Path
import statistics
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from python.drex import DrexRuntime, SamplingParams


PINS = {name: name + ":0:gpu_resident" for name in ("cuda", "vulkan", "opencl")}
PINS.update(hybrid="vulkan:0:gpu_prefill_cpu_decode", shared="vulkan:0:gpu_prefill_cpu_decode:shared")
MODES = ("all", "gpu", "cpu", *PINS)
LENGTHS = (1, *range(16, 129, 16), *(256 << i for i in range(6)))


def compare(samples, reference):
    # Conservative one-sided Welch test on log rates. With >=3 independent
    # observations per side, Welch df >=2. Use the exact t(2) tail as a bound.
    if min(len(samples), len(reference)) < 3 or min(*samples, *reference) <= 0:
        return None
    a, b = ([math.log(x) for x in row] for row in (samples, reference))
    se = math.sqrt(statistics.variance(a) / len(a) + statistics.variance(b) / len(b))
    if not se:
        return None
    t = (statistics.mean(a) - statistics.mean(b)) / se
    return (1 - t / math.hypot(t, math.sqrt(2))) / 2


def check(args, tag, mode, data, save):
    folder = args.campaign / "results"
    baseline = json.loads((folder / "reports" / f"benchmark_{tag}.json").read_text())
    model = args.campaign / baseline["model"][1]
    ref = array.array("f", (folder / tag / "cpu.logits").read_bytes())
    prompt = [100 + i % 50 for i in range(8192)]
    reference = {"cpu": "cpu", "cuda": "cuda", "vulkan": "vulkan"}.get(mode)
    refs = {k: v["metrics"] for k, v in baseline["results"].items()
            if k.startswith("llama-") and (not reference or k == "llama-" + reference)}
    targets = {k: max(m[k]["avg_ts"] for m in refs.values()) for k in set().union(*refs.values())}
    data.update(model=baseline["model"], targets=targets, stage="tuning",
                options=dict(budget=args.budget, slowdown=args.slowdown, call_limit=args.call_limit,
                             route_limit=args.route_limit, reps=args.reps, warmups=2, prepared=args.prepare))
    save()
    mask = 1 if mode == "cpu" else 7 if mode in ("all", "hybrid", "shared") else 2
    # Slow fixed routes get a bounded screen before any long-prompt work.
    prepare = args.prepare and not args.check_decode and mode in ("all", "gpu", "cuda")
    def runtime(tune):
        return DrexRuntime(hw_profile_json=str(args.campaign / "drex_hw_profile.json"),
                           max_seq_len=8384, hw_mask=mask, lib_path=str(args.lib.resolve()),
                           tune=tune, deep_budget_s=args.budget, startup_budget_s=min(args.budget, 6),
                           expected_decode_steps=128, benchmark_pin=PINS.get(mode),
                           validation_tokens=prompt[:32], validation_logits=ref,
                           prepare_lengths=LENGTHS if prepare and tune == "deep" else (),
                           cache_dir=str(args.output / "cache"))

    if not args.cached:
        with runtime("deep") as rt:
            try:
                rt.load_model(model)
            except RuntimeError:
                data["tuning"] = rt.strategy_report()
                raise
            data["tuning"] = rt.strategy_report()
            print(tag, mode, rt.strategy_summary(), flush=True)
            save()
            if not data["tuning"].get("active"):
                raise RuntimeError(data["tuning"].get("note", "no measured route"))
    # The accelerator-only mask cannot run an internal CPU comparison.
    # Isolate the reference outside both the strategy cache and timed region.
    stress = (list(range(32, 64)), [1] * 32)
    expected = []
    with DrexRuntime(hw_profile_json=str(args.campaign / "drex_hw_profile.json"),
                     max_seq_len=8384, hw_mask=1, lib_path=str(args.lib.resolve()), tune="off") as cpu_rt:
        cpu_rt.load_model(model)
        for ids in stress:
            cpu_rt.reset()
            expected.append(array.array("f", cpu_rt.forward_logits(ids)))
    data["stage"] = "validation"
    save()
    with runtime("offline" if prepare and mode != "all" else "auto") as rt:
        rt.load_model(model)
        data["active"] = rt.strategy_report()
        plan = data["active"].get("active", {}).get("plan", {})
        if not plan or data["active"]["active"]["status"] != "validated":
            raise RuntimeError("no validated plan: " + data["active"].get("note", ""))
        if mode in PINS:
            actual = (f"{plan['backend']}:{plan['device_index']}:{plan['placement']}"
                      + (":shared" if plan["shared_decode"] else ""))
            if actual != PINS[mode]:
                raise RuntimeError("pin mismatch " + actual)
        sp = SamplingParams(temperature=0.0)

        def prefill(n):
            rt.reset()
            return rt.prefill(prompt[:n], sampling=sp)

        oracle = folder / tag
        tokens = json.loads((oracle / "oracle-cpu.json").read_text())["tokens"]
        if len(tokens) != 8:
            raise ValueError("expected eight oracle tokens")
        actual = [prefill(n) for n in range(16, 129, 16)]
        cpu = json.loads((oracle / "cpu.check.json").read_text())["tokens"]
        if len(cpu) != len(tokens):
            raise ValueError("incomplete CPU reference")
        hits = sum(a == t for a, t in zip(actual, tokens))
        cpu_hits = sum(a == t for a, t in zip(actual, cpu))
        rt.reset()
        logits = rt.forward_logits(prompt[:32])
        if len(logits) != len(ref) or not logits or not all(map(math.isfinite, logits)):
            raise ValueError("invalid logits")
        cosine = sum(x*y for x, y in zip(logits, ref)) / math.sqrt(
            sum(x*x for x in logits) * sum(y*y for y in ref))
        data.update(tokens=actual, hits=hits, cpu_hits=cpu_hits, cosine=cosine if math.isfinite(cosine) else None)
        data["checked"] = rt.strategy_report()
        print(tag, mode, "32-token check", hits, cosine, rt.placement_summary(), flush=True)
        save()
        if mode in PINS and data["checked"]["executed_placement"] != plan["placement"]:
            raise RuntimeError("unexpected execution during validation")
        if not math.isfinite(cosine):
            raise ValueError("nonfinite reference comparison")
        if min(hits, cpu_hits) < 6 or not cosine >= 0.995 or data["checked"].get("fallback_reason"):
            data["status"] = "accuracy or fallback rejected"
            return

        data["stress_checks"] = []
        for ids, expected_logits in zip(stress, expected):
            rt.reset()
            got = rt.forward_logits(ids)
            if len(got) != len(expected_logits):
                raise RuntimeError("unexpected vocabulary size")
            similarity = sum(a*b for a, b in zip(got, expected_logits)) / math.sqrt(
                sum(a*a for a in got) * sum(b*b for b in expected_logits))
            report = rt.strategy_report()
            data["stress_checks"].append(dict(tokens=ids, cosine=similarity if math.isfinite(similarity) else None,
                                              executed=report["executed_placement"]))
            if (not similarity >= 0.995 or report.get("fallback_reason") or
                    (mode in PINS and report["executed_placement"] != plan["placement"])):
                data.update(status="accuracy or fallback rejected", reason="short prompt stress check")
                return
        save()
        if args.check_only and not args.check_decode:
            data["status"] = "checked"
            return
        if args.check_decode:
            comparisons = {}
            for n in (16, 17, 127, 128, 129, 511, 512, 513, 2048):
                prefill(n - 1)
                incremental = rt.decode_next(prompt[n - 1], sampling=sp)
                comparisons[n] = [incremental, prefill(n)]
            data["decode_checks"] = comparisons
            print(tag, "incremental matches", sum(a == b for a, b in comparisons.values()),
                  "of", len(comparisons), flush=True)
            save()
            if args.check_only:
                data["status"] = "checked"
                return
        for key, target in targets_in_order(targets):
            if args.only and key not in args.only:
                continue
            data["stage"] = key
            save()
            generation = key.startswith("tg")
            n = 1 if generation else int(key[2:].split(",")[0])
            steps = 128 if generation else 127 if "," in key else 0
            count = 128 if generation else n + (128 if steps else 0)
            if count / target > args.call_limit:
                data["measurements"][key] = dict(status="projected slow", samples=[], rate=None)
                save()
                continue
            samples = []
            for rep in range(args.reps + 2):
                rt.reset()
                ids = prompt[:n]
                # A blocked native call cannot be interrupted by the runtime.
                # Only this private worker can be terminated by the watchdog.
                watchdog = threading.Timer(args.call_limit,
                                           lambda: os._exit(74))
                watchdog.daemon = True
                watchdog.start()
                start = time.perf_counter()
                token = rt.prefill(ids, sampling=sp)
                if generation:
                    start = time.perf_counter()
                for i in range(steps):
                    if (time.perf_counter() - start) * target > count * args.slowdown:
                        break
                    token = rt.decode_next(token, sampling=sp)
                elapsed = time.perf_counter() - start
                watchdog.cancel()
                report = rt.strategy_report()
                if report.get("fallback_reason") or (mode in PINS and report["executed_placement"] != plan["placement"]):
                    raise RuntimeError("unexpected execution " + rt.placement_summary())
                # A new CUDA graph can be created during the first prefill.
                # Give setup one bounded pass, then enforce the speed limit.
                if not generation and not steps and not rep and elapsed * target <= count * 3:
                    continue
                if elapsed * target > count * args.slowdown:
                    samples = []
                    break
                if rep >= 2:
                    samples.append(count / elapsed)
            rate = statistics.mean(samples) if samples else None
            probs = {k: compare(samples, row[key]["samples"]) for k, row in refs.items()}
            reliable = all(p is not None and p < 0.05 / 45 for p in probs.values())
            data["measurements"][key] = dict(samples=samples, rate=rate, p_upper=probs,
                                             status="cut" if not rate else "win" if reliable and rate > target
                                             else "ahead" if rate > target else "behind",
                                             placement=rt.placement_summary(), executed=report["executed_placement"])
            print(tag, key, round(rate, 1) if rate else "cut", round(target, 1), flush=True)
            save()
            if not rate and (generation or key == "pp128"):
                data["status"] = "slow route stopped at " + key
                return
        data["status"] = "finished"
        data["final"] = rt.strategy_report()


def targets_in_order(targets):
    for key in ["tg128"] + [f"pp{128 << i}" for i in range(7)] + [
            f"pg{128 << i},128" for i in range(7)]:
        yield key, targets[key]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign", type=Path)
    parser.add_argument("lib", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("models", nargs="+", choices=["q4", "q8", "f16"])
    parser.add_argument("--reps", type=int, default=3)
    parser.add_argument("--slowdown", type=float, default=1.6)
    parser.add_argument("--budget", type=float, default=30.0)
    parser.add_argument("--check-decode", action="store_true")
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--cached", action="store_true")
    parser.add_argument("--prepare", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--only", nargs="+", help="Retime selected workload keys")
    parser.add_argument("--modes", nargs="+", choices=MODES, default=MODES)
    parser.add_argument("--call-limit", type=float, default=2.0)
    parser.add_argument("--route-limit", type=float, default=110)
    parser.add_argument("--worker", nargs=2, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.reps < 1 or min(args.budget, args.slowdown, args.call_limit, args.route_limit) <= 0:
        parser.error("reps, budget and slowdown must be positive")
    args.campaign = args.campaign.resolve()
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.only and not set(args.only).issubset({"tg128", *(f"pp{128 << i}" for i in range(7)),
                                                 *(f"pg{128 << i},128" for i in range(7))}):
        parser.error("unknown workload key")
    def path(tag, mode):
        suffix = ".checks" if args.check_only else ""
        return args.output / f"{tag}.{mode}{suffix}.json"

    if args.worker:
        tag, mode = args.worker
        if tag not in args.models or mode not in args.modes:
            parser.error("invalid worker")
        output = path(tag, mode)
        data = {"model_id": tag, "mode": mode, "status": "running", "measurements": {}}

        def save():
            tmp = output.with_suffix(".tmp")
            tmp.write_text(json.dumps(data, indent=2, allow_nan=False))
            tmp.replace(output)

        try:
            check(args, tag, mode, data, save)
        except Exception as exc:
            data.update(status="rejected", reason=str(exc))
            print(tag, mode, data["status"], exc, flush=True)
        save()
        sys.exit(0)

    for tag in args.models:
        base = args.campaign / "results" / "reports" / f"benchmark_{tag}.json"
        info = json.loads(base.read_text())["model"]
        with (args.campaign / info[1]).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != info[2]:
                raise ValueError("Model does not match saved reference " + tag)
        for mode in args.modes:
            output = path(tag, mode)
            if output.exists():
                output.replace(output.with_suffix(".previous"))
            try:
                code = subprocess.run([sys.executable, "-u", *sys.argv, "--worker", tag, mode],
                                      timeout=args.route_limit).returncode
            except subprocess.TimeoutExpired:
                code = 75
            if code or not output.exists():
                data = json.loads(output.read_text()) if output.exists() else {"measurements": {}}
                data.update(model_id=tag, mode=mode, status={74: "call timeout", 75: "route timeout"}.get(
                    code, f"worker failed {code}"))
                output.write_text(json.dumps(data, indent=2))
                print(tag, mode, data["status"], data.get("stage"), flush=True)
