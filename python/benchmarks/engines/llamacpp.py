"""llama.cpp, measured with its own tools so its numbers are the ones llama.cpp itself reports.

  batch 1   llama-bench          -p / -n / -pg in one process per configuration, samples_ts per run
  batch > 1 llama-batched-bench  -npp / -ntg / -npl, one process per repetition

Configurations: "cpu" (-ngl 0 -dev none) and "gpu" (-ngl 99 -fa 1, whichever GPU backend the build has: CUDA, Vulkan,
Metal, ...). "auto" picks cpu plus gpu when llama-bench lists a GPU device.

"-dev none" matters: with -ngl 0 alone, a build with a GPU backend still computes large products on the GPU, and its "CPU"
prompts come out many times too fast. Unless --threads is given, the CPU runs use the thread counts and the attention mode that
a short trial finds fastest, for prompts and generation apart.

The binaries come from --llama-bin (a directory or the llama-bench path), PATH, or the official GitHub
release for this OS / CPU (downloaded once into the cache directory).
"""

from __future__ import annotations

import json
import math
import os
import platform
import shutil
import subprocess
import tarfile
import time
import urllib.request
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from ..workloads import Workload
from .base import Engine, Log, RunConfig
from .gguf_compat import ensure_llamacpp_compatible_gguf

DEFAULT_TAG = "b13333"   # release used for the published comparisons; override with --llama-tag
_GPU_BACKENDS = ("CUDA", "Vulkan", "Metal", "ROCm", "HIP", "SYCL", "OpenCL")


def _exe(name: str) -> str:
    return name + (".exe" if platform.system() == "Windows" else "")


def _asset_patterns() -> List[str]:
    """Release asset name fragments for this machine, preferred first."""
    sysname, mach = platform.system(), platform.machine().lower()
    arm = mach in ("arm64", "aarch64")
    if sysname == "Windows":
        return ["bin-win-vulkan-arm64" if arm else "bin-win-vulkan-x64", "bin-win-cpu-arm64" if arm else "bin-win-cpu-x64"]
    if sysname == "Darwin":
        return ["bin-macos-arm64" if arm else "bin-macos-x64"]
    return ["bin-ubuntu-vulkan-arm64" if arm else "bin-ubuntu-vulkan-x64", "bin-ubuntu-arm64" if arm else "bin-ubuntu-x64"]


def _download(url: str, dst: Path) -> None:
    req = urllib.request.Request(url, headers={"User-Agent": "drex-bench"})
    with urllib.request.urlopen(req, timeout=300) as resp, open(dst, "wb") as out:
        shutil.copyfileobj(resp, out)


def find_or_fetch_tools(explicit: Optional[str], tag: str, cache_dir: Path, log: Log) -> Path:
    """Directory holding llama-bench (and llama-batched-bench when the release has it)."""
    if explicit:
        p = Path(explicit)
        p = p if p.is_dir() else p.parent
        if not (p / _exe("llama-bench")).exists():
            raise FileNotFoundError(f"llama-bench not found in {p}")
        return p
    on_path = shutil.which(_exe("llama-bench"))
    if on_path:
        return Path(on_path).parent
    root = cache_dir / f"llama.cpp-{tag}"
    found = list(root.rglob(_exe("llama-bench"))) if root.exists() else []
    if found:
        return found[0].parent
    api = f"https://api.github.com/repos/ggml-org/llama.cpp/releases/tags/{tag}"
    with urllib.request.urlopen(urllib.request.Request(api, headers={"User-Agent": "drex-bench"}), timeout=60) as r:
        assets = json.loads(r.read().decode())["assets"]
    asset = next((a for pat in _asset_patterns() for a in assets if pat in a["name"]), None)
    if asset is None:
        raise RuntimeError(f"no llama.cpp {tag} release asset for {platform.system()} {platform.machine()}; pass --llama-bin")
    root.mkdir(parents=True, exist_ok=True)
    archive = root / asset["name"]
    log(f"[llama.cpp] downloading {asset['name']} ...")
    _download(asset["browser_download_url"], archive)
    if archive.name.endswith(".zip"):
        with zipfile.ZipFile(archive) as zf:
            zf.extractall(root)
    else:
        with tarfile.open(archive) as tf:
            tf.extractall(root, filter="data")
    archive.unlink(missing_ok=True)
    for f in root.rglob("llama-*"):
        if f.is_file() and platform.system() != "Windows":
            f.chmod(0o755)
    found = list(root.rglob(_exe("llama-bench")))
    if not found:
        raise FileNotFoundError(f"llama-bench missing from {asset['name']}")
    return found[0].parent


def _json_rows(stdout: str) -> List[Dict[str, Any]]:
    """llama-bench -o json prints one array; jsonl tools print one object per line."""
    txt = stdout.strip()
    idx = txt.find("[")
    if idx >= 0:
        try:
            data = json.loads(txt[idx:])
            if isinstance(data, list):
                return data
        except ValueError:
            pass
    rows = []
    for ln in txt.splitlines():
        ln = ln.strip()
        if ln.startswith("{") and ln.endswith("}"):
            try:
                rows.append(json.loads(ln))
            except ValueError:
                pass
    return rows


def gpu_backend(tools: Path) -> Optional[str]:
    try:
        p = subprocess.run([str(tools / _exe("llama-bench")), "--list-devices"], capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.SubprocessError):
        return None
    txt = p.stdout + p.stderr
    return next((b for b in _GPU_BACKENDS if b in txt), None)


class LlamaCppEngine(Engine):
    family = "llama.cpp"

    def __init__(self, config: str, tools: Path, backend: Optional[str] = None) -> None:
        label = "llama.cpp CPU" if config == "cpu" else f"llama.cpp {backend or 'GPU'}"
        super().__init__(f"llamacpp-{config}", label)
        self.config, self.tools = config, tools
        self.ngl, self.fa = (0, 0) if config == "cpu" else (99, 1)
        self.device = ["-dev", "none"] if config == "cpu" else []
        self._model: Optional[Path] = None
        self._best: Dict[str, int] = {}     # threads by kind of work, from _tune()

    def setup(self, model: Path, workloads: List[Workload], cfg: RunConfig, log: Log) -> None:
        self._model = ensure_llamacpp_compatible_gguf(model, cfg.cache_dir / "gguf")

    def _threads(self, cfg: RunConfig, kind: str = "tg") -> int:
        return cfg.threads or self._best.get(kind) or max(1, (os.cpu_count() or 2) // 2)

    def _tune(self, cfg: RunConfig, log: Log) -> None:
        """Best thread counts and attention mode of the CPU runs."""
        if self.config != "cpu" or cfg.threads or self._best:
            return
        n = os.cpu_count() or 2
        counts = sorted({max(1, n * k // 24) for k in (4, 6, 8, 12, 16, 24)})

        def trial(*args: str) -> List[Dict[str, Any]]:
            cmd = [str(self.tools / _exe("llama-bench")), "-m", str(self._model), "-ngl", "0", *self.device, "-r", "1", "-o", "json", *args]
            return _json_rows(subprocess.run(cmd, capture_output=True, text=True, timeout=3600).stdout)

        # Every trial runs forwards and backwards: a laptop gets slower as it warms up, and the first setting would win
        fa = {0: 0.0, 1: 0.0}
        for order in ("0,1", "1,0"):
            for row in trial("-fa", order, "-p", "1024", "-n", "0", "-t", str(max(1, n // 3))):
                fa[int(row["flash_attn"])] += float(row["avg_ts"])
        self.fa = int(fa[1] > fa[0])
        rates: Dict[str, Dict[int, float]] = {"pp": {}, "tg": {}}
        for order in (counts, counts[::-1]):
            for row in trial("-fa", str(self.fa), "-p", "512", "-n", "32", "-t", ",".join(map(str, order))):
                kind = rates["tg" if row.get("n_gen") else "pp"]
                kind[int(row["n_threads"])] = kind.get(int(row["n_threads"]), 0.0) + float(row["avg_ts"])
        both = {t: 1.0 / (512 / rates["pp"][t] + 128 / rates["tg"][t]) for t in rates["pp"] if t in rates["tg"]}
        if not both:
            return
        self._best = {k: max(v, key=v.__getitem__) for k, v in {**rates, "pg": both}.items()}
        log(f"[llama.cpp] {self.label}: threads {self._best}, flash attention {self.fa}")

    def run_suite(self, workloads: List[Workload], cfg: RunConfig, log: Log) -> Tuple[Dict[str, List[float]], Dict[str, str]]:
        samples: Dict[str, List[float]] = {}
        errors: Dict[str, str] = {}
        self._tune(cfg, log)
        single = [w for w in workloads if w.batch == 1]
        batched = [w for w in workloads if w.batch > 1]
        if single:
            try:
                groups: Dict[int, List[Workload]] = {}
                for w in single:
                    groups.setdefault(self._threads(cfg, w.kind), []).append(w)
                for threads, ws in groups.items():
                    samples.update(self._bench(ws, threads, cfg, log))
            except Exception as exc:  # noqa: BLE001
                errors.update({w.name: str(exc) for w in single})
        if batched:
            tool = self.tools / _exe("llama-batched-bench")
            if not tool.exists():
                errors.update({w.name: "llama-batched-bench not in this llama.cpp build" for w in batched})
            else:
                try:
                    samples.update(self._batched(batched, cfg, log))
                except Exception as exc:  # noqa: BLE001
                    errors.update({w.name: str(exc) for w in batched})
        for w in workloads:
            if w.name not in samples and w.name not in errors:
                errors[w.name] = "not reported by llama.cpp"
            elif w.name in samples:
                log(f"  {self.label:<22} {w.name:<16} {sum(samples[w.name]) / len(samples[w.name]):>12,.2f} tok/s")
        return samples, errors

    def _bench(self, ws: List[Workload], threads: int, cfg: RunConfig, log: Log) -> Dict[str, List[float]]:
        pps = sorted({w.input_len for w in ws if w.kind == "pp"})
        tgs = sorted({w.output_len for w in ws if w.kind == "tg"})
        pgs = [(w.input_len, w.output_len) for w in ws if w.kind == "pg"]
        cmd = [str(self.tools / _exe("llama-bench")), "-m", str(self._model), "-ngl", str(self.ngl), *self.device,
               "-t", str(threads), "-fa", str(self.fa),
               "-p", ",".join(map(str, pps)) if pps else "0", "-n", ",".join(map(str, tgs)) if tgs else "0"]
        for p, n in pgs:
            cmd += ["-pg", f"{p},{n}"]
        # warm-ups are full runs of each test whose samples are dropped; llama-bench's own warm-up is off
        cmd += ["-r", str(cfg.warmups + cfg.reps), "--no-warmup", "--delay", str(math.ceil(cfg.cooldown)), "-o", "json"]
        log(f"[llama.cpp] {self.label}: {' '.join(cmd[1:])}")
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=6 * 3600)
        if proc.returncode != 0:
            raise RuntimeError(f"llama-bench exited {proc.returncode}: {proc.stderr.strip()[-400:]}")
        out: Dict[str, List[float]] = {}
        for row in _json_rows(proc.stdout):
            if not self.version:
                self.version = f"{row.get('build_commit', '')} (build {row.get('build_number', '?')})"
                self.meta = {k: row.get(k) for k in ("backends", "cpu_info", "gpu_info", "n_threads", "n_gpu_layers",
                                                     "flash_attn", "model_type", "model_size")}
            p, n = int(row.get("n_prompt") or 0), int(row.get("n_gen") or 0)
            vals = [float(x) for x in row.get("samples_ts") or []][cfg.warmups:]
            kind = "pp" if n == 0 else "tg" if p == 0 else "pg"
            w = Workload(1, kind, p if kind != "tg" else 1, n)
            if vals:
                out[w.name] = vals
        return out

    def _batched(self, ws: List[Workload], cfg: RunConfig, log: Log) -> Dict[str, List[float]]:
        npp = sorted({w.input_len for w in ws if w.kind in ("pp", "pg")} | ({1} if any(w.kind == "tg" for w in ws) else set()))
        ntg = sorted({max(w.output_len, 1) for w in ws})
        npl = sorted({w.batch for w in ws})
        ctx = max(npl) * (max(npp) + max(ntg)) + 64
        cmd = [str(self.tools / _exe("llama-batched-bench")), "-m", str(self._model), "-c", str(ctx),
               "-ngl", str(self.ngl), *self.device, "-t", str(self._threads(cfg)), "-tb", str(self._threads(cfg, "pp")),
               "-fa", "on" if self.fa else "off",
               # On a GPU each batch size runs twice in one process and the second time counts: Vulkan compiles its shaders in the first
               "-npp", ",".join(map(str, npp)), "-ntg", ",".join(map(str, ntg)), "-npl", ",".join(map(str, npl * (1 if self.config == "cpu" else 2))),
               "--output-format", "jsonl"]
        out: Dict[str, List[float]] = {}
        log(f"[llama.cpp] {self.label}: {' '.join(cmd[1:])}")
        for rep in range(cfg.warmups + cfg.reps):
            if cfg.cooldown > 0:
                time.sleep(cfg.cooldown)
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=6 * 3600)
            if proc.returncode != 0:
                raise RuntimeError(f"llama-batched-bench exited {proc.returncode}: {proc.stderr.strip()[-400:]}")
            if rep < cfg.warmups:
                continue
            rows = _json_rows(proc.stdout + "\n" + proc.stderr)  # llama.cpp's LOG() stream varies by build
            for w in ws:
                speed: Optional[float] = None
                for r in rows:
                    if int(r.get("pl", 0)) != w.batch:
                        continue
                    if w.kind == "pp" and int(r["pp"]) == w.input_len and int(r["tg"]) == ntg[0]:
                        speed = float(r["speed_pp"])
                    elif w.kind == "tg" and int(r["pp"]) == 1 and int(r["tg"]) == w.output_len:
                        speed = float(r["speed_tg"])
                    elif w.kind == "pg" and int(r["pp"]) == w.input_len and int(r["tg"]) == w.output_len:
                        speed = float(r["speed"])
                if speed is not None:
                    out.setdefault(w.name, []).append(speed)
        return out


def make_engines(spec: str, tools: Path) -> List[LlamaCppEngine]:
    """'auto' | 'cpu' | 'gpu' | 'cpu,gpu'."""
    backend = gpu_backend(tools)
    configs = ["cpu"] + (["gpu"] if backend else []) if spec == "auto" else [c.strip() for c in spec.split(",") if c.strip()]
    return [LlamaCppEngine(c, tools, backend) for c in configs]
