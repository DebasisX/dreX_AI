"""DREX through the Python SDK (python/drex), one engine per hardware mode (cpu, gpu, npu, all, cpu+gpu...).

Before measuring, the engine starts the runtime until the per-model strategy search has settled, so no
timed run includes tuning (same protocol as the published llama.cpp comparisons). Batch size 1 uses
prefill / decode_next; larger batches use prefill_batch / decode_batch on a runtime sized for that batch.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from python.drex import DrexRuntime, SamplingParams, parse_hw_mask

from ..workloads import Workload
from .base import Engine, Log, RunConfig, prompt_tokens

_GREEDY = SamplingParams(temperature=0.0)


class DrexEngine(Engine):
    family = "drex"

    def __init__(self, mode: str = "all", dtype: str = "auto") -> None:
        super().__init__(f"drex-{mode}" + ("" if dtype == "auto" else f"-{dtype}"),
                         f"dreX {mode}" + ("" if dtype == "auto" else f" {dtype}"))
        self.mode, self.dtype = mode, dtype
        self.mask = parse_hw_mask(mode)
        self._rt: Optional[DrexRuntime] = None
        self._rt_batch = 0
        self._model: Optional[Path] = None
        self._cfg: Optional[RunConfig] = None
        self._max_seq = 2048

    def unavailable_reason(self) -> Optional[str]:
        try:
            from python.drex import get_clib
            get_clib(self._cfg.lib if self._cfg else None)
        except Exception as exc:  # noqa: BLE001
            return f"shared library not found ({exc})"
        return None

    def _runtime(self, batch: int, tune: Optional[str] = None) -> DrexRuntime:
        prof = self._cfg.hw_profile if self._cfg and self._cfg.hw_profile and Path(self._cfg.hw_profile).exists() else None
        return DrexRuntime(hw_profile_json=prof, max_seq_len=self._max_seq, max_batch_size=batch, dtype=self.dtype,
                           hw_mask=self.mask, lib_path=self._cfg.lib if self._cfg else None, tune=tune)

    def setup(self, model: Path, workloads: List[Workload], cfg: RunConfig, log: Log) -> None:
        self._model, self._cfg = model, cfg
        self._max_seq = max(2048, max(w.context for w in workloads) + 64)
        # Settle the strategy search (each start spends at most its startup budget).
        starts: List[Dict[str, Any]] = []
        for i in range(12):
            tune = "deep" if cfg.deep and i == 0 else None
            with self._runtime(1, tune) as rt:
                rt.load_model(model)
                if not rt.strategy_summary():
                    break
                rep = rt.strategy_report()
                starts.append({"mode": tune or "auto", "seconds": rep.get("seconds", 0.0),
                               "measured": rep.get("measured", False), "note": rep.get("note", "")})
                log(f"  {self.label}: start {i + 1} ({starts[-1]['mode']}) {rep.get('seconds', 0.0):.1f} s - "
                    f"{rt.strategy_summary()}")
                if not rep.get("measured"):
                    break  # served from the cache, or tuning is off: nothing left to settle
        self.meta["tuning_starts"] = [s for s in starts if s["measured"]]
        self.meta["mode"], self.meta["dtype"] = self.mode, self.dtype

    def _ensure(self, batch: int) -> DrexRuntime:
        if self._rt is None or self._rt_batch != batch:
            if self._rt is not None:
                self._rt.close()
            self._rt = self._runtime(batch)
            self._rt.load_model(self._model)
            self._rt_batch = batch
            if "placement" not in self.meta:
                self.meta["placement"] = self._rt.placement_summary()
                if self._rt.strategy_summary():
                    self.meta["strategy"] = {"summary": self._rt.strategy_summary(), "report": self._rt.strategy_report()}
        return self._rt

    def run_once(self, w: Workload) -> float:
        rt = self._ensure(w.batch)
        rt.reset()
        if w.kind == "tg":
            # decode rate after a 1-token prompt: the clock starts after the prompt
            first = rt.prefill([100], sampling=_GREEDY) if w.batch == 1 else \
                rt.prefill_batch([[100 + b] for b in range(w.batch)], sampling=_GREEDY)
            t0 = time.perf_counter()
            self._decode(rt, first, w.batch, w.output_len)
            return w.tokens / (time.perf_counter() - t0)
        prompts = [prompt_tokens(w.input_len, b) for b in range(w.batch)]
        t0 = time.perf_counter()
        first = rt.prefill(prompts[0], sampling=_GREEDY) if w.batch == 1 else rt.prefill_batch(prompts, sampling=_GREEDY)
        if w.kind == "pg":
            # the prefill already produced the first generated token
            self._decode(rt, first, w.batch, w.output_len - 1)
        return w.tokens / (time.perf_counter() - t0)

    @staticmethod
    def _decode(rt: DrexRuntime, tok: Any, batch: int, steps: int) -> None:
        if batch == 1:
            for _ in range(steps):
                tok = rt.decode_next(tok, sampling=_GREEDY)
        else:
            for _ in range(steps):
                tok = rt.decode_batch(tok, sampling=_GREEDY)

    def run_suite(self, workloads: List[Workload], cfg: RunConfig, log: Log) -> Tuple[Dict[str, List[float]], Dict[str, str]]:
        # one runtime per batch size, so batch-1 numbers use the same runtime shape as before
        samples, errors = super().run_suite(sorted(workloads, key=lambda w: w.batch), cfg, log)
        if self._rt is not None:
            self.version = _library_version(self._rt)
        return samples, errors

    def close(self) -> None:
        if self._rt is not None:
            self._rt.close()
            self._rt = None


def _library_version(rt: DrexRuntime) -> str:
    fn = getattr(rt._clib.lib, "drex_version", None)  # noqa: SLF001 - optional symbol (v5+)
    if fn is None:
        return ""
    import ctypes
    fn.restype = ctypes.c_char_p
    return (fn() or b"").decode()
