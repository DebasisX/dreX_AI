"""Engine interface: every backend the harness can measure (DREX in each hardware mode, llama.cpp, vLLM).

An engine measures one workload per call of `run_once` and returns tokens per second. Engines whose
tool measures a whole suite in one process (llama-bench) override `run_suite` instead.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from ..workloads import Workload

Log = Callable[[str], None]


@dataclass
class RunConfig:
    reps: int = 3                 # timed repetitions per workload
    warmups: int = 2              # untimed runs per workload before the timed ones
    cooldown: float = 0.0         # seconds of idle before every workload
    threads: int = 0              # CPU threads for engines that take a count (0 = engine default)
    deep: bool = False            # DREX: run the explicit deep strategy search first
    hw_profile: Optional[Path] = None
    lib: Optional[str] = None     # DREX shared library (default: repository build)
    cache_dir: Path = Path(".cache/benchmarks")
    extra: Dict[str, Any] = field(default_factory=dict)


class Engine:
    family = "engine"

    def __init__(self, engine_id: str, label: str) -> None:
        self.id = engine_id
        self.label = label
        self.meta: Dict[str, Any] = {}
        self.version = ""

    # -- lifecycle -----------------------------------------------------------------------------
    def unavailable_reason(self) -> Optional[str]:
        """None when the engine can run on this machine, else why not."""
        return None

    def setup(self, model: Path, workloads: List[Workload], cfg: RunConfig, log: Log) -> None:
        """Load / prepare once before measuring."""

    def close(self) -> None:
        pass

    # -- measuring -----------------------------------------------------------------------------
    def run_once(self, w: Workload) -> float:
        raise NotImplementedError

    def run_suite(self, workloads: List[Workload], cfg: RunConfig, log: Log) -> Tuple[Dict[str, List[float]], Dict[str, str]]:
        samples: Dict[str, List[float]] = {}
        errors: Dict[str, str] = {}
        for w in workloads:
            if cfg.cooldown > 0:
                time.sleep(cfg.cooldown)
            try:
                for _ in range(cfg.warmups):
                    self.run_once(w)
                samples[w.name] = [self.run_once(w) for _ in range(cfg.reps)]
                log(f"  {self.label:<22} {w.name:<16} {sum(samples[w.name]) / len(samples[w.name]):>12,.2f} tok/s")
            except Exception as exc:  # noqa: BLE001 - record and continue with the next workload
                errors[w.name] = str(exc)
                log(f"  {self.label:<22} {w.name:<16} failed: {exc}")
        return samples, errors


def prompt_tokens(length: int, seq: int = 0) -> List[int]:
    """Deterministic synthetic prompt (ids 100..149, shifted per sequence of a batch)."""
    return [100 + ((i + 7 * seq) % 50) for i in range(length)]
