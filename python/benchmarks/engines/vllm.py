"""vLLM through its offline Python API (only when `import vllm` works, i.e. on a CUDA / ROCm machine).

Rates are measured around LLM.generate with token-id prompts, greedy sampling and ignore_eos, so every
sequence produces exactly the requested number of tokens:

  ppP@bB   max_tokens=1 (prefill plus one sampled token)      B * P / t
  tgN@bB   1-token prompts, max_tokens=N                      B * N / t
  pgP,N@bB prompts of P tokens, max_tokens=N                  B * (P + N) / t
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, List, Optional

from ..workloads import Workload
from .base import Engine, Log, RunConfig, prompt_tokens


class VllmEngine(Engine):
    family = "vllm"

    def __init__(self) -> None:
        super().__init__("vllm", "vLLM")
        self._llm: Any = None
        self._sp: Any = None

    def unavailable_reason(self) -> Optional[str]:
        try:
            import vllm  # noqa: F401
        except Exception as exc:  # noqa: BLE001
            return f"vllm is not installed ({exc.__class__.__name__})"
        return None

    def setup(self, model: Path, workloads: List[Workload], cfg: RunConfig, log: Log) -> None:
        import vllm
        from vllm import LLM, SamplingParams

        self.version = getattr(vllm, "__version__", "")
        ctx = max(w.context for w in workloads) + 16
        self._llm = LLM(model=str(model), max_model_len=ctx, max_num_seqs=max(w.batch for w in workloads),
                        enable_prefix_caching=False, **cfg.extra.get("vllm_args", {}))
        self._sp = SamplingParams
        self.meta = {"max_model_len": ctx, "enable_prefix_caching": False}

    def run_once(self, w: Workload) -> float:
        n = 1 if w.kind == "pp" else w.output_len
        sp = self._sp(temperature=0.0, max_tokens=n, ignore_eos=True)
        length = 1 if w.kind == "tg" else w.input_len
        prompts = [{"prompt_token_ids": prompt_tokens(length, b)} for b in range(w.batch)]
        t0 = time.perf_counter()
        self._llm.generate(prompts, sp, use_tqdm=False)
        return w.tokens / (time.perf_counter() - t0)
