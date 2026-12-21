#!/usr/bin/env python3
"""Run the DREX test suite end to end and write tests/results/REPORT.md.

  python3 python/tests/run_all.py                         # fixtures + every device profile available on this host
  python3 python/tests/run_all.py --profiles laptop-avx2,server-x86-amx
  python3 python/tests/run_all.py --profiles android-arm64-i8mm --adb   # run the android profile on a connected phone

Steps
  1. fixtures  : HF oracle models (python/models), kernel vectors + pre-tokenizer oracle + llama.cpp reference
                 vocabularies (python/tests/fixtures), all written to tests/fixtures/. Skipped with --no-fixtures.
  2. profiles  : for each device profile in tests/devices/profiles.json: configure + build with that ISA
                 (cross-compiled for AArch64), then run its suites with the profile's environment. Foreign-ISA
                 binaries run under QEMU user mode, or on a phone through adb with --adb.
  3. report    : tests/results/<profile>/<suite>.json + tests/results/summary.json + tests/results/REPORT.md
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TESTS = ROOT / "tests"
RESULTS = TESTS / "results"
TOOLCHAIN = TESTS / "devices" / "toolchain-aarch64-linux-gnu.cmake"

# suite name (tests/devices/profiles.json) -> test binary, relative to the build directory
BINARIES = {
    "common": "tests/common/drex_test_common",
    "profiler": "tests/profiler/drex_test_profiler",
    "tuner": "tests/tuner/drex_test_tuner",
    "planner": "tests/planner/drex_test_planner",
    "loader": "tests/loader/drex_test_loader",
    "kernels": "tests/kernels/cpu/drex_test_kernels_cpu",
    "models": "tests/models/drex_test_models",
    "models_peak": "tests/models/drex_test_models",
    "model_families": "tests/models/drex_test_model_families",
    "hal": "tests/hal/drex_test_hal",
    "execution": "tests/execution/drex_test_execution",
}


def log(msg: str) -> None:
    print(f"[run_all] {msg}", flush=True)


def run(cmd, env=None, timeout=3600, cwd=ROOT):
    t0 = time.time()
    try:
        p = subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True, timeout=timeout)
        return p.returncode, p.stdout + p.stderr, time.time() - t0
    except subprocess.TimeoutExpired as e:
        out = (e.stdout or b"").decode() if isinstance(e.stdout, bytes) else (e.stdout or "")
        return -999, out + f"\n[timeout after {timeout}s]", time.time() - t0


def ensure_fixtures(skip: bool) -> list:
    steps = []
    if skip:
        return steps
    for name, cmd in [
        ("model fixtures (HF oracle)", [sys.executable, "python/models/build_reference_models.py"]),
        ("kernel vectors", [sys.executable, "python/tests/fixtures/gen_kernel_vectors.py"]),
        ("pre-tokenizer oracle", [sys.executable, "python/tests/fixtures/gen_pretokenizer_vectors.py"]),
        ("llama.cpp vocabularies", ["bash", "python/tests/fixtures/fetch_vocabs.sh"]),
    ]:
        log(f"fixtures: {name}")
        rc, out, dt = run(cmd, timeout=3600)
        steps.append({"step": name, "rc": rc, "seconds": round(dt, 1), "tail": out.strip().splitlines()[-3:]})
        if rc != 0:
            log(f"  WARNING: {name} failed (rc={rc}); dependent tests will skip")
    return steps


def build(profile: str, spec: dict, jobs: int) -> tuple[Path, str]:
    bdir = ROOT / f"build-test-{spec.get('reuse_build', profile)}"
    args = ["cmake", "-S", ".", "-B", str(bdir), "-G", "Ninja", "-DCMAKE_BUILD_TYPE=Release"] + spec.get("cmake", [])
    if spec.get("cross") == "aarch64":
        if not shutil.which("aarch64-linux-gnu-g++"):
            return bdir, "aarch64 cross compiler (g++-aarch64-linux-gnu) not installed"
        args.append(f"-DCMAKE_TOOLCHAIN_FILE={TOOLCHAIN}")
    rc, out, _ = run(args, timeout=600)
    if rc != 0:
        return bdir, "configure failed: " + out.strip().splitlines()[-1]
    targets = sorted({BINARIES[s].split("/")[-1] for s in spec["suites"] if s in BINARIES})
    if "serve" in spec["suites"]:
        targets.append("drex_serve")
    if "hal" in spec["suites"] and not spec.get("cross"):
        targets.append("drex_probe")
    if "python_models" in spec["suites"] or "python_shared" in spec["suites"]:
        targets.append("drex_lib")
    rc, out, _ = run(["cmake", "--build", str(bdir), "-j", str(jobs), "--target"] + targets, timeout=3600)
    if rc != 0:
        errs = [l for l in out.splitlines() if "error" in l][:3]
        return bdir, "build failed: " + " | ".join(errs)
    return bdir, ""


def runner_prefix(spec: dict, adb: bool) -> list:
    if spec.get("cross") and not adb:
        emu = spec.get("emulator", [])
        if emu and not shutil.which(emu[0]):
            return None
        return emu + ["-L", "/usr/aarch64-linux-gnu"]
    return []


def adb_run(bdir: Path, rel_bin: str, env: dict, out_json: Path) -> tuple[int, str, float]:
    """Push binary + fixtures to /data/local/tmp/drex on a connected phone and run it there."""
    dev = "/data/local/tmp/drex"
    t0 = time.time()
    run(["adb", "shell", "mkdir", "-p", f"{dev}/fixtures"])
    for area in ("kernels", "tokenizer", "models"):
        run(["adb", "push", str(TESTS / "fixtures" / area), f"{dev}/fixtures/{area}"], timeout=3600)
    run(["adb", "push", str(bdir / rel_bin), f"{dev}/"])
    exe = f"{dev}/{Path(rel_bin).name}"
    envs = " ".join(f"{k}={v}" for k, v in env.items() if k.startswith("DREX_"))
    rc, out, _ = run(["adb", "shell", f"cd {dev} && chmod +x {exe} && DREX_TEST_FIXTURES={dev}/fixtures {envs} {exe} "
                                       f"--json {dev}/result.json"], timeout=7200)
    run(["adb", "pull", f"{dev}/result.json", str(out_json)])
    return rc, out, time.time() - t0


def run_profile(profile: str, spec: dict, args) -> dict:
    res = {"profile": profile, "class": spec["class"], "description": spec["description"], "suites": {}}
    bdir, err = build(profile, spec, args.jobs)
    if err:
        res["error"] = err
        log(f"{profile}: {err}")
        return res
    prefix = runner_prefix(spec, args.adb)
    if prefix is None:
        res["error"] = f"emulator {spec.get('emulator')} not installed"
        return res
    outdir = RESULTS / profile
    outdir.mkdir(parents=True, exist_ok=True)
    base_env = dict(os.environ)
    base_env.update(spec.get("env", {}))
    if "hal" in spec["suites"] and not spec.get("cross") and (bdir / "drex_probe").exists():
        # probed profile (incl. GPU/NPU accelerators) so the runtime actually offloads in the resident test
        prof = outdir / "hw_profile.json"
        rc, _, _ = run([str(bdir / "drex_probe"), "--quick", "--output", str(prof)], env=base_env, timeout=1800)
        if rc == 0 and prof.exists():
            base_env["DREX_TEST_HW_PROFILE"] = str(prof)
    for suite in spec["suites"]:
        out_json = outdir / f"{suite}.json"
        env = dict(base_env)
        if suite == "models_peak":
            env["DREX_E2E_PACK_B"] = "1"
        log(f"{profile}: {suite}")
        if suite in BINARIES:
            if args.adb and spec.get("cross"):
                rc, out, dt = adb_run(bdir, BINARIES[suite], env, out_json)
            else:
                rc, out, dt = run(prefix + [str(bdir / BINARIES[suite]), "--json", str(out_json)], env=env, timeout=7200)
        elif suite == "python_models":
            env["DREX_SHARED_LIB"] = str(ROOT / "lib" / "libdrex_lib.so")
            rc, out, dt = run([sys.executable, "python/models/validate.py", "--json", str(out_json)], env=env, timeout=7200)
        elif suite == "python_shared":
            rc, out, dt = run([sys.executable, "python/tests/test_shared_lib.py"], env=env, timeout=3600)
        elif suite == "serve":
            rc, out, dt = run([sys.executable, "python/tests/test_serve.py", "--serve", str(bdir / "drex_serve"),
                               "--kv-dtype", "bf16,int8,q4_0", "--json", str(out_json)], env=env, timeout=3600)
        else:
            continue
        (outdir / f"{suite}.log").write_text(out)
        entry = {"rc": rc, "seconds": round(dt, 1), "crashed": rc < 0 and rc != -999, "timeout": rc == -999}
        if out_json.exists():
            try:
                data = json.loads(out_json.read_text())
                tests = data["tests"] if isinstance(data, dict) else [
                    {"name": f"{r['family']}::{r['model']}::{r['dtype']}", "status": r["status"],
                     "detail": r.get("error") or ""} for r in data]
                entry["tests"] = [{"name": t["name"], "status": t["status"], "detail": t.get("detail", "")[:400]} for t in tests]
            except Exception as exc:  # noqa: BLE001
                entry["parse_error"] = str(exc)
        else:
            entry["tail"] = out.strip().splitlines()[-5:]
        res["suites"][suite] = entry

    # The runtime prefers Vulkan when both GPU APIs are present, so the GPU-resident model test would never reach
    # OpenCL (the Android-preferred path). Re-probe with Vulkan hidden and, if an OpenCL device shows up, run the
    # resident-model test against it as its own suite.
    if "hal" in spec["suites"] and not spec.get("cross") and (bdir / "drex_probe").exists():
        ocl_env = dict(base_env, VK_ICD_FILENAMES="/nonexistent", VK_DRIVER_FILES="/nonexistent")
        prof = outdir / "hw_profile_opencl.json"
        rc, _, _ = run([str(bdir / "drex_probe"), "--quick", "--output", str(prof)], env=ocl_env, timeout=1800)
        has_ocl = False
        if rc == 0 and prof.exists():
            try:
                has_ocl = any(a.get("backend") == "opencl" and a.get("available", True)
                              for a in json.loads(prof.read_text()).get("accelerators", []))
            except Exception:  # noqa: BLE001
                has_ocl = False
        if has_ocl:
            ocl_env["DREX_TEST_HW_PROFILE"] = str(prof)
            out_json = outdir / "hal_opencl.json"
            log(f"{profile}: hal_opencl")
            rc, out, dt = run([str(bdir / BINARIES["hal"]), "--filter", "resident", "--json", str(out_json)],
                              env=ocl_env, timeout=3600)
            (outdir / "hal_opencl.log").write_text(out)
            entry = {"rc": rc, "seconds": round(dt, 1), "crashed": rc < 0 and rc != -999, "timeout": rc == -999}
            if out_json.exists():
                data = json.loads(out_json.read_text())
                entry["tests"] = [{"name": t["name"] + "[opencl]", "status": t["status"],
                                   "detail": t.get("detail", "")[:400]} for t in data["tests"]]
            res["suites"]["hal_opencl"] = entry
    return res


def write_report(profiles: list, fixtures: list) -> Path:
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "summary.json").write_text(json.dumps({"fixtures": fixtures, "profiles": profiles}, indent=2))
    lines = ["# DREX test results", "", f"Generated {time.strftime('%Y-%m-%d %H:%M:%S')} by `python/tests/run_all.py`.", "",
             "| Profile | Class | Suite | Passed | Failed | Skipped | Time (s) |", "|---|---|---|---:|---:|---:|---:|"]
    fails = []
    for p in profiles:
        if "error" in p:
            lines.append(f"| {p['profile']} | {p['class']} | *(not run)* | | | | {p['error']} |")
            continue
        for suite, e in p["suites"].items():
            ts = e.get("tests", [])
            np_ = sum(t["status"] == "pass" for t in ts)
            nf = sum(t["status"] not in ("pass", "skip") for t in ts)
            ns = sum(t["status"] == "skip" for t in ts)
            if not ts:
                status = "crashed" if e.get("crashed") else ("timeout" if e.get("timeout") else ("ok" if e["rc"] == 0 else f"rc={e['rc']}"))
                lines.append(f"| {p['profile']} | {p['class']} | {suite} | {status} | | | {e['seconds']} |")
                if e["rc"] != 0:
                    fails.append((p["profile"], suite, status, " / ".join(e.get("tail", []))[:300]))
                continue
            lines.append(f"| {p['profile']} | {p['class']} | {suite} | {np_} | {nf} | {ns} | {e['seconds']} |")
            for t in ts:
                if t["status"] not in ("pass", "skip"):
                    fails.append((p["profile"], suite, t["name"], t["detail"]))
    lines += ["", "## Failures", ""]
    if not fails:
        lines.append("None.")
    for prof, suite, name, detail in fails:
        lines.append(f"- **{prof} / {suite}** `{name}` — {detail}")
    report = RESULTS / "REPORT.md"
    report.write_text("\n".join(lines) + "\n")
    return report


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--profiles", default="all", help="comma list from tests/devices/profiles.json")
    ap.add_argument("--no-fixtures", action="store_true", help="reuse existing fixtures")
    ap.add_argument("--adb", action="store_true", help="run android profiles on a connected device via adb")
    ap.add_argument("--jobs", type=int, default=os.cpu_count() or 4)
    args = ap.parse_args()
    specs = {k: v for k, v in json.loads((TESTS / "devices" / "profiles.json").read_text()).items() if not k.startswith("_")}
    names = list(specs) if args.profiles == "all" else [p.strip() for p in args.profiles.split(",")]
    fixtures = ensure_fixtures(args.no_fixtures)
    results = []
    for n in names:
        if n not in specs:
            log(f"unknown profile {n}")
            continue
        results.append(run_profile(n, specs[n], args))
    report = write_report(results, fixtures)
    log(f"report: {report}")
    any_fail = any("error" in p or any(any(t["status"] not in ("pass", "skip") for t in e.get("tests", [])) or
                                       (not e.get("tests") and e["rc"] != 0) for e in p["suites"].values())
                   for p in results)
    return 1 if any_fail else 0


if __name__ == "__main__":
    sys.exit(main())
