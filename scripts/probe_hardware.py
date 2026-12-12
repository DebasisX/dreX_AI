#!/usr/bin/env python3
"""
DREX v3 Hardware Probe & Autotuner Driver
========================================
Probes the host machine for:
  - CPU vendor, model, ISA capabilities (AVX2, FMA, AVX-VNNI, AVX-512F/BF16/VNNI, AMX, NEON)
  - Physical vs logical cores, hybrid P-core / E-core topology, NUMA node mapping
  - L1d, L2, L3 cache sizes and cache line size
  - System RAM
  - If the native `drex_probe` C++ binary is available, invokes it to empirically
    benchmark GEMM/GEMV microkernels (MR x NR), cache-blocking tiles (MC/NC/KC),
    prefetch distance, memory bandwidth, and P-core vs E-core throughput ratio!

Outputs `drex_hw_profile.json` which `drex_v3` loads at runtime to dynamically
configure optimal execution for ANY model on this exact machine.
"""

import argparse
import json
import os
import platform
import re
import subprocess
import sys
from pathlib import Path


def parse_cpu_list(spec: str) -> set[int]:
    out: set[int] = set()
    for part in spec.strip().split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            out.update(range(int(a), int(b) + 1))
        else:
            out.add(int(part))
    return out


def parse_size_str(s: str) -> int:
    s = s.strip().upper()
    if s.endswith("K"):
        return int(s[:-1]) * 1024
    if s.endswith("M"):
        return int(s[:-1]) * 1024 * 1024
    if s.endswith("G"):
        return int(s[:-1]) * 1024 * 1024 * 1024
    return int(s)


def probe_linux() -> dict:
    info = {
        "cpu_vendor": "Unknown",
        "cpu_model": "Unknown",
        "has_avx2": False,
        "has_fma": False,
        "has_avx_vnni": False,
        "has_avx512f": False,
        "has_avx512_bf16": False,
        "has_avx512_vnni": False,
        "has_amx_bf16": False,
        "has_neon": False,
        "physical_cores": 1,
        "logical_cores": os.cpu_count() or 1,
        "p_core_count": 1,
        "e_core_count": 0,
        "numa_nodes": 1,
        "ram_mb": 0,
        "l1d_bytes": 32768,
        "l2_bytes": 524288,
        "l3_bytes": 8388608,
        "cache_line_bytes": 64,
        "cores": [],
    }

    flags: set[str] = set()
    if Path("/proc/cpuinfo").exists():
        text = Path("/proc/cpuinfo").read_text(errors="ignore")
        for line in text.splitlines():
            if ":" not in line:
                continue
            k, v = [x.strip() for x in line.split(":", 1)]
            if k == "vendor_id" and info["cpu_vendor"] == "Unknown":
                info["cpu_vendor"] = v
            elif k == "model name" and info["cpu_model"] == "Unknown":
                info["cpu_model"] = v
            elif k in ("flags", "Features"):
                flags.update(v.split())

    info["has_avx2"] = "avx2" in flags
    info["has_fma"] = "fma" in flags
    info["has_avx_vnni"] = "avx_vnni" in flags
    info["has_avx512f"] = "avx512f" in flags
    info["has_avx512_bf16"] = "avx512_bf16" in flags
    info["has_avx512_vnni"] = "avx512_vnni" in flags
    info["has_amx_bf16"] = "amx_bf16" in flags
    info["has_neon"] = ("asimd" in flags) or ("neon" in flags) or (platform.machine().lower() in ("aarch64", "arm64"))

    # RAM
    if Path("/proc/meminfo").exists():
        for line in Path("/proc/meminfo").read_text(errors="ignore").splitlines():
            if line.startswith("MemTotal:"):
                kb = int(re.findall(r"\d+", line)[0])
                info["ram_mb"] = kb // 1024
                break

    # NUMA mapping
    cpu_to_numa: dict[int, int] = {}
    numa_root = Path("/sys/devices/system/node")
    numa_ids: set[int] = set()
    if numa_root.exists():
        for entry in numa_root.iterdir():
            m = re.fullmatch(r"node(\d+)", entry.name)
            if not m:
                continue
            nid = int(m.group(1))
            numa_ids.add(nid)
            for sub in entry.iterdir():
                cm = re.fullmatch(r"cpu(\d+)", sub.name)
                if cm:
                    cpu_to_numa[int(cm.group(1))] = nid
    info["numa_nodes"] = max(1, len(numa_ids))

    # Hybrid Atom/E-core list
    atom_cpus: set[int] = set()
    atom_file = Path("/sys/devices/cpu_atom/cpus")
    if atom_file.exists():
        atom_cpus = parse_cpu_list(atom_file.read_text(errors="ignore"))

    # Physical cores & max frequencies
    phys_map: dict[tuple[int, int], int] = {}
    max_freqs: dict[int, int] = {}
    cpu_root = Path("/sys/devices/system/cpu")
    if cpu_root.exists():
        for entry in cpu_root.iterdir():
            m = re.fullmatch(r"cpu(\d+)", entry.name)
            if not m:
                continue
            cid = int(m.group(1))
            pkg, core = 0, cid
            pkg_f = entry / "topology/physical_package_id"
            core_f = entry / "topology/core_id"
            if pkg_f.exists():
                pkg = int(pkg_f.read_text().strip())
            if core_f.exists():
                core = int(core_f.read_text().strip())
            key = (pkg, core)
            if key not in phys_map or cid < phys_map[key]:
                phys_map[key] = cid
            freq_f = entry / "cpufreq/cpuinfo_max_freq"
            if freq_f.exists():
                try:
                    max_freqs[cid] = int(freq_f.read_text().strip())
                except ValueError:
                    pass

    global_max_freq = max(max_freqs.values(), default=0)
    cores = []
    p_cnt, e_cnt = 0, 0
    for key in sorted(phys_map.keys()):
        cid = phys_map[key]
        is_e = cid in atom_cpus
        if not is_e and global_max_freq > 0 and cid in max_freqs:
            if max_freqs[cid] < 0.82 * global_max_freq:
                is_e = True
        if is_e:
            e_cnt += 1
        else:
            p_cnt += 1
        cores.append({
            "os_cpu_id": cid,
            "numa_node": cpu_to_numa.get(cid, 0),
            "kind": "E" if is_e else "P",
            "speed_weight": 0.6 if is_e else 1.0,
        })

    info["cores"] = cores
    info["physical_cores"] = max(1, len(cores))
    info["p_core_count"] = max(1, p_cnt)
    info["e_core_count"] = e_cnt

    # Cache hierarchy
    cache_root = Path("/sys/devices/system/cpu/cpu0/cache")
    if cache_root.exists():
        for idx_dir in cache_root.iterdir():
            if not idx_dir.name.startswith("index"):
                continue
            try:
                lvl = int((idx_dir / "level").read_text().strip())
                ctype = (idx_dir / "type").read_text().strip()
                csize = parse_size_str((idx_dir / "size").read_text().strip())
                if lvl == 1 and ctype in ("Data", "Unified"):
                    info["l1d_bytes"] = csize
                elif lvl == 2:
                    info["l2_bytes"] = csize
                elif lvl == 3:
                    info["l3_bytes"] = csize
                cl_f = idx_dir / "coherency_line_size"
                if cl_f.exists():
                    info["cache_line_bytes"] = int(cl_f.read_text().strip())
            except Exception:
                pass

    return info


def probe_windows() -> dict:
    info = {
        "cpu_vendor": "Unknown",
        "cpu_model": platform.processor() or "Unknown",
        "has_avx2": True,
        "has_fma": True,
        "has_avx_vnni": False,
        "has_avx512f": False,
        "has_avx512_bf16": False,
        "has_avx512_vnni": False,
        "has_amx_bf16": False,
        "has_neon": False,
        "physical_cores": max(1, (os.cpu_count() or 2) // 2),
        "logical_cores": os.cpu_count() or 1,
        "p_core_count": max(1, (os.cpu_count() or 2) // 2),
        "e_core_count": 0,
        "numa_nodes": 1,
        "ram_mb": 0,
        "l1d_bytes": 49152,
        "l2_bytes": 1310720,
        "l3_bytes": 12582912,
        "cache_line_bytes": 64,
        "cores": [],
    }
    try:
        ps = (
            "Get-CimInstance Win32_Processor | "
            "Select Name,Manufacturer,NumberOfCores,NumberOfLogicalProcessors,L2CacheSize,L3CacheSize | "
            "ConvertTo-Json"
        )
        out = subprocess.check_output(["powershell", "-NoProfile", "-Command", ps], text=True, timeout=10)
        data = json.loads(out)
        if isinstance(data, list):
            data = data[0]
        info["cpu_model"] = data.get("Name", info["cpu_model"]).strip()
        info["cpu_vendor"] = data.get("Manufacturer", info["cpu_vendor"]).strip()
        info["physical_cores"] = int(data.get("NumberOfCores", info["physical_cores"]))
        info["logical_cores"] = int(data.get("NumberOfLogicalProcessors", info["logical_cores"]))
        if data.get("L2CacheSize"):
            info["l2_bytes"] = (int(data["L2CacheSize"]) * 1024) // max(1, info["physical_cores"])
        if data.get("L3CacheSize"):
            info["l3_bytes"] = int(data["L3CacheSize"]) * 1024
    except Exception:
        pass

    info["p_core_count"] = info["physical_cores"]
    info["cores"] = [
        {"os_cpu_id": i, "numa_node": 0, "kind": "P", "speed_weight": 1.0}
        for i in range(info["physical_cores"])
    ]
    return info


def derive_analytical_config(info: dict) -> dict:
    if info["has_amx_bf16"]:
        isa = "amx_bf16"
        mr, nr, gemv_nr = 6, 4, 8
    elif info["has_avx512_bf16"]:
        isa = "avx512_bf16"
        mr, nr, gemv_nr = 6, 4, 8
    elif info["has_avx512f"]:
        isa = "avx512f"
        mr, nr, gemv_nr = 6, 4, 8
    elif info["has_avx2"] and info["has_fma"]:
        isa = "avx2_fma"
        mr, nr, gemv_nr = 4, 4, 4
    elif info["has_neon"]:
        isa = "neon"
        mr, nr, gemv_nr = 4, 4, 4
    else:
        isa = "scalar"
        mr, nr, gemv_nr = 4, 4, 4

    info["best_isa"] = isa
    info["gemm_mr"] = mr
    info["gemm_nr"] = nr
    info["gemv_nr"] = gemv_nr

    l1_budget = max(16384, info["l1d_bytes"] // 2)
    kc = max(128, min(1024, ((l1_budget // (mr * 4 + nr * 2)) // 64) * 64))
    l2_budget = max(65536, info["l2_bytes"] // 2)
    mc = max(32, min(256, ((l2_budget // (kc * 4)) // mr) * mr))
    l3_per_core = max(262144, info["l3_bytes"] // max(1, info["physical_cores"]))
    nc = max(64, min(512, (((l3_per_core // 2) // (kc * 2)) // 32) * 32))

    info["tile_mc"] = mc
    info["tile_nc"] = nc
    info["tile_kc"] = kc
    info["prefetch_distance_bytes"] = 256
    info["p_core_gflops"] = 0.0
    info["e_core_gflops"] = 0.0
    info["e_to_p_ratio"] = 0.6
    info["mem_bw_gbps"] = 0.0
    info["optimal_gemv_threads"] = info["physical_cores"]
    info["optimal_gemm_threads"] = info["physical_cores"]
    return info


def main():
    ap = argparse.ArgumentParser(description="DREX v3 Hardware Probe & Autotuner")
    ap.add_argument("-o", "--output", default="drex_hw_profile.json", help="Output profile JSON path")
    ap.add_argument("--probe-bin", default="", help="Path to native drex_probe binary for microkernel autotuning")
    args = ap.parse_args()

    out_path = Path(args.output).resolve()

    # If native drex_probe binary is available, run it directly for real microkernel + tile + P/E autotuning!
    candidates = []
    if args.probe_bin:
        candidates.append(Path(args.probe_bin))
    script_dir = Path(__file__).resolve().parent
    root_dir = script_dir.parent
    candidates += [
        root_dir / "build" / "drex_probe",
        root_dir / "build" / "drex_probe.exe",
        root_dir / "build" / "Release" / "drex_probe.exe",
    ]

    for cand in candidates:
        if cand.is_file():
            print(f"[drex_probe] Running native microkernel autotuner: {cand}")
            subprocess.check_call([str(cand), "--output", str(out_path)])
            return

    print("[drex_probe] Native drex_probe binary not found; running OS topology & analytical cache probe.")
    sys_name = platform.system().lower()
    if sys_name == "linux":
        info = probe_linux()
    elif sys_name == "windows":
        info = probe_windows()
    else:
        info = probe_linux()

    info = derive_analytical_config(info)
    out_path.write_text(json.dumps(info, indent=2) + "\n")
    print(f"[drex_probe] Saved hardware profile to {out_path}")
    print(f"  CPU: {info['cpu_model']} ({info['best_isa']})")
    print(f"  Cores: {info['physical_cores']} phys ({info['p_core_count']}P / {info['e_core_count']}E), NUMA: {info['numa_nodes']}")
    print(f"  Cache: L1d={info['l1d_bytes']//1024}KB, L2={info['l2_bytes']//1024}KB, L3={info['l3_bytes']//1024}KB")
    print(f"  Tiles: MC={info['tile_mc']}, NC={info['tile_nc']}, KC={info['tile_kc']}, MR={info['gemm_mr']}, NR={info['gemm_nr']}")


if __name__ == "__main__":
    main()
