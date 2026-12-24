"""Benchmark CLI: measure engines over an input/output/batch-size grid and render a LaTeX/PDF report.

  python -m python.benchmarks run --model models/qwen2.5-0.5b-q4_0.gguf \
      --engines drex,llamacpp --input-sizes 128,512,2k --output-sizes 128 --batch-sizes 1,4
  python -m python.benchmarks next                    # win matrix and ranked worklist from every recorded campaign
  python -m python.benchmarks render benchmarks/reports/<campaign>/results.json
  python -m python.benchmarks import-legacy old_report.json --out-dir benchmarks/reports/<campaign>

See python/benchmarks/README.md for every option and the methodology.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import platform
import re
import sys
import time
from pathlib import Path
from typing import List, Optional

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from python.benchmarks import legacy  # noqa: E402
from python.benchmarks.engines.base import Engine, RunConfig  # noqa: E402
from python.benchmarks.report.compile import compile_pdf  # noqa: E402
from python.benchmarks.report.latex import build_tex  # noqa: E402
from python.benchmarks.results import machine_info, new_results, save, summarize  # noqa: E402
from python.benchmarks.workloads import KINDS, build_grid, parse_sizes  # noqa: E402

DEFAULT_PROFILE = ROOT / "drex_hw_profile.json"


def _log(msg: str) -> None:
    print(msg, flush=True)


def _slug(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "-", s).strip("-").lower() or "model"


def resolve_model(spec: str, cache_dir: Path) -> Path:
    """A .gguf file, a safetensors directory, or synthetic:<family> (generated with python/models/synth_models.py)."""
    if spec.startswith("synthetic:"):
        from python.models.synth_models import generate_model
        return generate_model(spec.split(":", 1)[1], cache_dir / "synth_models")
    p = Path(spec)
    if not p.exists():
        raise SystemExit(f"model not found: {spec}")
    return p.resolve()


def auto_model() -> Optional[Path]:
    found = sorted((ROOT / "models").glob("**/*.gguf"), key=lambda p: p.stat().st_size) if (ROOT / "models").exists() else []
    return found[0] if found else None


def make_engines(args: argparse.Namespace, cfg: RunConfig) -> List[Engine]:
    engines: List[Engine] = []
    for name in [e.strip() for e in args.engines.split(",") if e.strip()]:
        if name == "drex":
            from python.benchmarks.engines.drex import DrexEngine
            for mode in [m.strip() for m in args.drex_modes.split(",") if m.strip()]:
                for dtype in [d.strip() for d in args.drex_dtypes.split(",") if d.strip()]:
                    engines.append(DrexEngine(mode, dtype))
        elif name == "llamacpp":
            from python.benchmarks.engines import llamacpp
            tools = llamacpp.find_or_fetch_tools(args.llama_bin, args.llama_tag, cfg.cache_dir / "llama.cpp", _log)
            engines += llamacpp.make_engines(args.llama_configs, tools)
        elif name == "vllm":
            from python.benchmarks.engines.vllm import VllmEngine
            engines.append(VllmEngine())
        else:
            raise SystemExit(f"unknown engine '{name}' (drex, llamacpp, vllm)")
    return engines


def cmd_run(args: argparse.Namespace) -> int:
    cache = (ROOT / args.cache_dir).resolve() if not Path(args.cache_dir).is_absolute() else Path(args.cache_dir)
    model_spec = args.model or (str(auto_model()) if auto_model() else None)
    if not model_spec:
        raise SystemExit("no --model given and no .gguf found under models/")
    model = resolve_model(model_spec, cache)
    kinds = [k.strip() for k in args.kinds.split(",") if k.strip()]
    if any(k not in KINDS for k in kinds):
        raise SystemExit(f"--kinds must be a subset of {','.join(KINDS)}")
    grid = build_grid(parse_sizes(args.input_sizes), parse_sizes(args.output_sizes), parse_sizes(args.batch_sizes), kinds)
    profile = Path(args.profile) if args.profile else DEFAULT_PROFILE
    cfg = RunConfig(reps=args.reps, warmups=args.warmups, cooldown=args.cooldown, threads=args.threads,
                    deep=args.deep, hw_profile=profile if profile.exists() else None, lib=args.lib, cache_dir=cache)

    model_name = model.stem if model.is_file() else model.name
    host = _slug(platform.node().split(".")[0] or "host")
    out_dir = Path(args.out_dir) if args.out_dir else ROOT / "benchmarks" / "reports" / f"{dt.date.today():%Y-%m-%d}_{host}_{_slug(model_name)}"
    config = {"input_sizes": parse_sizes(args.input_sizes), "output_sizes": parse_sizes(args.output_sizes),
              "batch_sizes": parse_sizes(args.batch_sizes), "kinds": kinds, "reps": args.reps, "warmups": args.warmups,
              "cooldown_s": args.cooldown, "threads": args.threads, "deep_tuning": args.deep}
    size = model.stat().st_size if model.is_file() else sum(p.stat().st_size for p in model.rglob("*") if p.is_file())
    res = new_results(args.title or f"{model_name}: {args.engines.replace(',', ' vs ')}",
                      {"name": model_name, "path": str(model), "size_bytes": size}, config, machine_info(cfg.hw_profile))

    engines = make_engines(args, cfg)
    _log(f"[bench] {len(grid)} workloads x {len(engines)} engines -> {out_dir}")
    for eng in engines:
        why = eng.unavailable_reason()
        entry = {"label": eng.label, "family": eng.family, "version": "", "meta": {}, "results": {}, "errors": {}}
        res["engines"][eng.id] = entry
        if why:
            _log(f"[bench] skip {eng.label}: {why}")
            entry["errors"] = {w.name: why for w in grid}
            continue
        _log(f"[bench] {eng.label}")
        t0 = time.time()
        try:
            eng.setup(model, grid, cfg, _log)
            samples, errors = eng.run_suite(grid, cfg, _log)
        except Exception as exc:  # noqa: BLE001 - keep the other engines' results
            samples, errors = {}, {w.name: f"setup failed: {exc}" for w in grid}
            _log(f"[bench] {eng.label} failed: {exc}")
        finally:
            eng.close()
        entry.update(version=eng.version, meta=eng.meta, errors=errors,
                     results={k: summarize(v) for k, v in samples.items()})
        entry["meta"]["wall_seconds"] = round(time.time() - t0, 1)
        save(res, out_dir / "results.json")  # checkpoint after every engine

    path = save(res, out_dir / "results.json")
    _log(f"[bench] results -> {path}")
    return 0 if args.no_report else _render(path, out_dir, args.no_pdf, cache)


def _render(results_path: Path, out_dir: Path, no_pdf: bool, cache: Path) -> int:
    from python.benchmarks.results import load
    tex = out_dir / "report.tex"
    tex.write_text(build_tex(load(results_path)), encoding="utf-8")
    _log(f"[bench] LaTeX -> {tex}")
    if no_pdf:
        return 0
    try:
        _log(f"[bench] PDF -> {compile_pdf(tex, cache)}")
    except Exception as exc:  # noqa: BLE001
        _log(f"[bench] PDF not built ({exc}); the .tex is complete and compiles with any TeX distribution")
        return 1
    return 0


def cmd_render(args: argparse.Namespace) -> int:
    p = Path(args.results)
    return _render(p, Path(args.out_dir) if args.out_dir else p.parent, args.no_pdf, ROOT / args.cache_dir)


def cmd_import(args: argparse.Namespace) -> int:
    src = Path(args.legacy)
    converted = legacy.convert(json.loads(src.read_text(encoding="utf-8")))
    out_root = Path(args.out_dir) if args.out_dir else src.parent
    rc = 0
    for res in converted:
        d = out_root if len(converted) == 1 else out_root / _slug(res["model"]["name"])
        path = save(res, d / "results.json")
        _log(f"[bench] {src.name} -> {path}")
        if not args.no_report:
            rc |= _render(path, d, args.no_pdf, ROOT / args.cache_dir)
    return rc


def cmd_next(args: argparse.Namespace) -> int:
    from python.benchmarks import next_steps as ns
    roots = [Path(p) for p in args.reports] or [ROOT / "benchmarks" / "reports"]
    cases = ns.latest(c for src, res in ns.load_campaigns(roots) for c in ns.cases_of(src, res))
    if not cases:
        _log("no recorded campaign with dreX results under " + ", ".join(str(r) for r in roots))
        return 1
    items = ns.rank(cases)
    _log(ns.summary(cases, items, args.top))
    if args.matrix:
        out = Path(args.matrix)
        out.write_text(json.dumps(ns.matrix(cases), indent=1) + "\n", encoding="utf-8", newline="\n")
        _log(f"\n[bench] win matrix ({len(cases)} cases) -> {out}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="python -m python.benchmarks", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--out-dir", default=None, help="Report folder (default: benchmarks/reports/<date>_<host>_<model>)")
    common.add_argument("--no-pdf", action="store_true", help="Write .tex only")
    common.add_argument("--cache-dir", default=".cache/benchmarks", help="Downloads, converted models, TeX (repo-relative)")

    r = sub.add_parser("run", parents=[common], help="Measure engines and write results.json + report")
    r.add_argument("--model", default=None, help=".gguf file, safetensors directory or synthetic:<family> "
                                                  "(default: smallest .gguf under models/)")
    r.add_argument("--engines", default="drex,llamacpp", help="Comma list of drex, llamacpp, vllm")
    r.add_argument("--input-sizes", default="128,512,2048", help="Prompt lengths (k suffix = x1024)")
    r.add_argument("--output-sizes", default="128", help="Generated-token counts")
    r.add_argument("--batch-sizes", default="1", help="Concurrent sequences per run")
    r.add_argument("--kinds", default="pp,tg,pg", help="Workload kinds: pp (prefill), tg (decode), pg (prefill+decode)")
    r.add_argument("--reps", type=int, default=3, help="Timed repetitions per workload")
    r.add_argument("--warmups", type=int, default=2, help="Untimed runs per workload before the timed ones")
    r.add_argument("--cooldown", type=float, default=0.0, help="Idle seconds before every workload (thermal fairness)")
    r.add_argument("--threads", type=int, default=0, help="CPU threads for llama.cpp (default: physical cores)")
    r.add_argument("--title", default=None)
    r.add_argument("--no-report", action="store_true", help="Write results.json only")
    g = r.add_argument_group("dreX")
    g.add_argument("--drex-modes", default="cpu,all", help="Hardware masks, one engine each (cpu, gpu, npu, all, cpu+gpu...)")
    g.add_argument("--drex-dtypes", default="auto", help="Weight dtypes, one engine each (auto, f32, bf16, q8_0, q4_0...)")
    g.add_argument("--deep", action="store_true", help="Run the explicit deep strategy search before measuring")
    g.add_argument("--lib", default=None, help="dreX shared library (default: repository build / DREX_SHARED_LIB)")
    g.add_argument("--profile", default=None, help="Hardware profile JSON (default: ./drex_hw_profile.json)")
    g = r.add_argument_group("llama.cpp")
    g.add_argument("--llama-bin", default=None, help="Folder or llama-bench path (default: download the release build)")
    g.add_argument("--llama-tag", default=None, help="llama.cpp release tag to download")
    g.add_argument("--llama-configs", default="auto", help="auto | cpu | gpu | cpu,gpu")
    r.set_defaults(fn=cmd_run)

    rr = sub.add_parser("render", parents=[common], help="Rebuild report.tex / report.pdf from results.json")
    rr.add_argument("results")
    rr.set_defaults(fn=cmd_render)

    nx = sub.add_parser("next", help="Win matrix and ranked worklist from every recorded campaign")
    nx.add_argument("--reports", action="append", default=[], help="Folder or results file (repeatable; default: benchmarks/reports)")
    nx.add_argument("--matrix", default=str(ROOT / "benchmarks" / "win_matrix.json"), help="Win matrix to write ('' = none)")
    nx.add_argument("--top", type=int, default=12, help="Items to print")
    nx.set_defaults(fn=cmd_next)

    im = sub.add_parser("import-legacy", parents=[common], help="Convert a pre-v5 report JSON and render it")
    im.add_argument("legacy")
    im.add_argument("--no-report", action="store_true")
    im.set_defaults(fn=cmd_import)
    return ap


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    if getattr(args, "llama_tag", "x") is None:
        from python.benchmarks.engines.llamacpp import DEFAULT_TAG
        args.llama_tag = DEFAULT_TAG
    return args.fn(args)


if __name__ == "__main__":
    raise SystemExit(main())
