"""DREX Python Shared Library SDK (`ctypes` over `drex_lib.dll` / `libdrex_lib.so`)."""

from __future__ import annotations

import ctypes
import json
import os
import platform
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, List, Optional, Sequence


HW_CPU = 1
HW_GPU = 2
HW_NPU = 4
HW_ALL = 7


def hw_mask_name(mask: int) -> str:
    mask = int(mask) & HW_ALL
    if mask == 0:
        mask = HW_CPU
    if mask == HW_ALL:
        return "all"
    parts = []
    if mask & HW_CPU:
        parts.append("cpu")
    if mask & HW_GPU:
        parts.append("gpu")
    if mask & HW_NPU:
        parts.append("npu")
    return "+".join(parts)


def parse_hw_mask(spec: str | int) -> int:
    if isinstance(spec, int):
        m = spec & HW_ALL
        return m if m != 0 else HW_CPU
    low = (spec or "").strip().lower().replace(",", "+").replace("|", "+").replace(" ", "+")
    if not low or low in ("all", "auto"):
        return HW_ALL
    mask = 0
    for tok in low.split("+"):
        if not tok:
            continue
        if tok in ("all", "auto"):
            return HW_ALL
        if tok == "cpu":
            mask |= HW_CPU
        elif tok in ("gpu", "cuda", "vulkan", "opencl", "metal"):
            mask |= HW_GPU
        elif tok in ("npu", "qnn", "hailo", "directml"):
            mask |= HW_NPU
    return mask if mask != 0 else HW_CPU


def _find_shared_lib(lib_path: Optional[str | os.PathLike[str]] = None) -> Path:
    is_win = platform.system() == "Windows"
    if lib_path:
        p = Path(lib_path)
        if p.exists():
            return p
        if is_win and p.name == "drex_lib.dll":
            alt = p.with_name("libdrex_lib.dll")
            if alt.exists():
                return alt
        raise FileNotFoundError(f"DREX shared library not found at: {p}")

    env_p = os.environ.get("DREX_SHARED_LIB")
    if env_p and Path(env_p).exists():
        return Path(env_p)

    repo_root = Path(__file__).resolve().parents[2]
    names = ["drex_lib.dll", "libdrex_lib.dll"] if is_win else ["libdrex_lib.so", "libdrex_lib.dylib"]

    env_build = os.environ.get("DREX_BUILD_DIR")
    search_dirs = [
        repo_root / "lib",
        Path.cwd() / "lib",
        *( [Path(env_build)] if env_build else [] ),
        repo_root / "build",
        repo_root / "build" / "Release",
        Path.cwd() / "build",
        repo_root / "build-portable" / "dist",
        Path.cwd(),
    ]
    for d in search_dirs:
        for nm in names:
            cand = d / nm
            if cand.exists():
                return cand
    raise FileNotFoundError(
        f"Could not locate {names[0]} in {[str(d) for d in search_dirs]}. "
        "Run scripts/build/build_lib.sh (Linux/macOS) or scripts\\build\\build_lib.bat (Windows) first."
    )


class _DrexSamplingStruct(ctypes.Structure):
    _fields_ = [
        ("temperature", ctypes.c_float),
        ("top_k", ctypes.c_uint32),
        ("top_p", ctypes.c_float),
        ("min_p", ctypes.c_float),
        ("repeat_penalty", ctypes.c_float),
        ("repeat_last_n", ctypes.c_uint32),
        ("seed", ctypes.c_uint64),
        ("presence_penalty", ctypes.c_float),
        ("frequency_penalty", ctypes.c_float),
    ]


@dataclass
class SamplingParams:
    temperature: float = 0.0
    top_k: int = 40
    top_p: float = 0.9
    min_p: float = 0.0
    repeat_penalty: float = 1.0
    repeat_last_n: int = 64
    seed: int = 42
    presence_penalty: float = 0.0
    frequency_penalty: float = 0.0

    def to_c(self) -> _DrexSamplingStruct:
        return _DrexSamplingStruct(
            temperature=float(self.temperature),
            top_k=int(self.top_k),
            top_p=float(self.top_p),
            min_p=float(self.min_p),
            repeat_penalty=float(self.repeat_penalty),
            repeat_last_n=int(self.repeat_last_n),
            seed=int(self.seed),
            presence_penalty=float(self.presence_penalty),
            frequency_penalty=float(self.frequency_penalty),
        )


def _coerce_sampling(sampling: Optional[SamplingParams], temperature: float) -> _DrexSamplingStruct:
    if sampling is not None:
        return sampling.to_c()
    return SamplingParams(temperature=temperature).to_c()


class DrexStats(ctypes.Structure):
    _fields_ = [
        ("prompt_tokens", ctypes.c_uint64),
        ("generated_tokens", ctypes.c_uint64),
        ("prefill_ms", ctypes.c_double),
        ("decode_ms", ctypes.c_double),
        ("prefill_tok_s", ctypes.c_double),
        ("decode_tok_s", ctypes.c_double),
        ("gpu_ops", ctypes.c_uint64),
        ("total_ops", ctypes.c_uint64),
        ("gpu_row_pct", ctypes.c_double),
        ("itl_p50_ms", ctypes.c_double),
        ("itl_p95_ms", ctypes.c_double),
        ("active_hw_mask", ctypes.c_uint8),
    ]


class _DrexTuneOptions(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_size_t),
        ("mode", ctypes.c_char_p),
        ("startup_budget_s", ctypes.c_double),
        ("deep_budget_s", ctypes.c_double),
        ("prompt_tokens", ctypes.c_size_t),
        ("cache_dir", ctypes.c_char_p),
        ("expected_decode_steps", ctypes.c_size_t),
        ("prepare_lengths", ctypes.POINTER(ctypes.c_size_t)),
        ("prepare_count", ctypes.c_size_t),
        ("benchmark_pin", ctypes.c_char_p),
        ("validation_tokens", ctypes.POINTER(ctypes.c_size_t)),
        ("validation_count", ctypes.c_size_t),
        ("validation_logits", ctypes.POINTER(ctypes.c_float)),
        ("validation_vocab", ctypes.c_size_t),
    ]


@dataclass
class StatsSummary:
    prompt_tokens: int
    generated_tokens: int
    prefill_ms: float
    decode_ms: float
    prefill_tok_s: float
    decode_tok_s: float
    gpu_ops: int = 0
    total_ops: int = 0
    gpu_row_pct: float = 0.0
    itl_p50_ms: float = 0.0
    itl_p95_ms: float = 0.0
    active_hw_mask: int = HW_ALL


_TOKEN_CB_TYPE = ctypes.CFUNCTYPE(None, ctypes.c_uint64, ctypes.c_void_p)


class _DrexCLib:
    _instance: Optional["_DrexCLib"] = None

    def __init__(self, lib_path: Optional[str | os.PathLike[str]] = None) -> None:
        self.path = _find_shared_lib(lib_path)
        self._dll_dirs = []
        if platform.system() == "Windows":
            candidate_dirs = [
                self.path.parent.resolve(),
                Path(r"C:\Program Files (x86)\Intel\oneAPI\compiler\latest\bin"),
                Path(r"C:\mingw64\bin"),
                Path(r"C:\msys64\ucrt64\bin"),
            ]
            for entry in os.environ.get("PATH", "").split(os.pathsep):
                if not entry:
                    continue
                dp = Path(entry)
                # Python does not search PATH for DLLs. The CUDA backend loads NVIDIA's compiler and BLAS at run time: without their
                # folder it is not available, and the engine would quietly use a slower API.
                names = ("libwinpthread-1.dll", "libstdc++-6.dll", "nvrtc64_*.dll", "cublas64_*.dll")
                try:
                    if any(next(dp.glob(n), None) is not None for n in names):
                        candidate_dirs.append(dp)
                except OSError:  # a folder that does not exist or may not be read
                    continue
            seen = set()
            for d in candidate_dirs:
                key = str(d).lower()
                if key not in seen and d.is_dir():
                    seen.add(key)
                    self._dll_dirs.append(os.add_dll_directory(str(d)))
        lib = ctypes.CDLL(str(self.path))
        self.lib = lib

        vp = ctypes.c_void_p
        cp = ctypes.c_char_p
        u64p = ctypes.POINTER(ctypes.c_uint64)
        szp = ctypes.POINTER(ctypes.c_size_t)
        i64p = ctypes.POINTER(ctypes.c_int64)
        fp = ctypes.POINTER(ctypes.c_float)
        u8p = ctypes.POINTER(ctypes.c_uint8)
        spp = ctypes.POINTER(_DrexSamplingStruct)

        lib.drex_sampling_default.argtypes = []
        lib.drex_sampling_default.restype = _DrexSamplingStruct

        lib.drex_create.argtypes = [cp, ctypes.c_size_t]
        lib.drex_create.restype = vp

        lib.drex_create_ex.argtypes = [cp, ctypes.c_size_t, ctypes.c_size_t, cp, ctypes.c_int]
        lib.drex_create_ex.restype = vp

        lib.drex_create_v2.argtypes = [cp, ctypes.c_size_t, ctypes.c_size_t, cp, ctypes.c_int, ctypes.c_uint8]
        lib.drex_create_v2.restype = vp

        lib.drex_destroy.argtypes = [vp]
        lib.drex_destroy.restype = None

        lib.drex_set_hw_mask.argtypes = [vp, ctypes.c_uint8]
        lib.drex_set_hw_mask.restype = ctypes.c_int

        lib.drex_get_hw_mask.argtypes = [vp]
        lib.drex_get_hw_mask.restype = ctypes.c_uint8

        lib.drex_get_placement_summary.argtypes = [vp, ctypes.c_char_p, ctypes.c_size_t]
        lib.drex_get_placement_summary.restype = ctypes.c_int

        # Absent from libraries built before execution strategies existed
        self.has_strategy = hasattr(lib, "drex_tune")
        if self.has_strategy:
            lib.drex_set_tune_options.argtypes = [vp, ctypes.POINTER(_DrexTuneOptions)]
            lib.drex_set_tune_options.restype = ctypes.c_int
            lib.drex_tune.argtypes = [vp, cp]
            lib.drex_tune.restype = ctypes.c_int
            lib.drex_cancel_tuning.argtypes = [vp]
            lib.drex_cancel_tuning.restype = ctypes.c_int
            for fn in (lib.drex_get_strategy_summary, lib.drex_get_strategy_report):
                fn.argtypes = [vp, ctypes.c_char_p, ctypes.c_size_t]
                fn.restype = ctypes.c_int

        lib.drex_vocab_size.argtypes = [vp]
        lib.drex_vocab_size.restype = ctypes.c_size_t

        lib.drex_load_model.argtypes = [vp, cp]
        lib.drex_load_model.restype = ctypes.c_int

        lib.drex_load_draft_model.argtypes = [vp, cp]
        lib.drex_load_draft_model.restype = ctypes.c_int

        lib.drex_prefill.argtypes = [vp, u64p, ctypes.c_size_t, ctypes.c_float]
        lib.drex_prefill.restype = ctypes.c_int64

        lib.drex_decode_next.argtypes = [vp, ctypes.c_uint64, ctypes.c_float]
        lib.drex_decode_next.restype = ctypes.c_int64

        lib.drex_prefill_ex.argtypes = [vp, u64p, ctypes.c_size_t, spp]
        lib.drex_prefill_ex.restype = ctypes.c_int64

        lib.drex_decode_next_ex.argtypes = [vp, ctypes.c_uint64, spp]
        lib.drex_decode_next_ex.restype = ctypes.c_int64

        lib.drex_generate_stream.argtypes = [
            vp, u64p, ctypes.c_size_t, ctypes.c_size_t, spp, _TOKEN_CB_TYPE, vp, u64p, szp
        ]
        lib.drex_generate_stream.restype = ctypes.c_int

        lib.drex_generate_speculative.argtypes = [
            vp, u64p, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t, spp, _TOKEN_CB_TYPE, vp, u64p, szp
        ]
        lib.drex_generate_speculative.restype = ctypes.c_int

        lib.drex_forward_logits.argtypes = [vp, u64p, ctypes.c_size_t, fp, ctypes.c_size_t]
        lib.drex_forward_logits.restype = ctypes.c_int

        lib.drex_prefill_batch.argtypes = [vp, u64p, szp, ctypes.c_size_t, ctypes.c_float, i64p]
        lib.drex_prefill_batch.restype = ctypes.c_int

        lib.drex_decode_batch.argtypes = [vp, u64p, ctypes.c_size_t, ctypes.c_float, i64p]
        lib.drex_decode_batch.restype = ctypes.c_int

        lib.drex_generate_batch.argtypes = [
            vp, u64p, szp, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_float, u64p, szp
        ]
        lib.drex_generate_batch.restype = ctypes.c_int

        lib.drex_prefill_batch_ex.argtypes = [vp, u64p, szp, ctypes.c_size_t, spp, i64p]
        lib.drex_prefill_batch_ex.restype = ctypes.c_int

        lib.drex_decode_batch_ex.argtypes = [vp, u64p, ctypes.c_size_t, spp, i64p]
        lib.drex_decode_batch_ex.restype = ctypes.c_int

        lib.drex_generate_batch_ex.argtypes = [
            vp, u64p, szp, ctypes.c_size_t, ctypes.c_size_t, spp, u64p, szp
        ]
        lib.drex_generate_batch_ex.restype = ctypes.c_int

        lib.drex_reset.argtypes = [vp]
        lib.drex_reset.restype = None

        lib.drex_is_eos.argtypes = [vp, ctypes.c_uint64]
        lib.drex_is_eos.restype = ctypes.c_int

        lib.drex_get_stats.argtypes = [vp, ctypes.POINTER(DrexStats)]
        lib.drex_get_stats.restype = ctypes.c_int

        lib.drex_get_compiled_config.argtypes = [ctypes.c_char_p, ctypes.c_size_t]
        lib.drex_get_compiled_config.restype = ctypes.c_int

        lib.drex_last_error.argtypes = [vp]
        lib.drex_last_error.restype = cp

        if hasattr(lib, "drex_version"):  # v5.0+
            lib.drex_version.argtypes = []
            lib.drex_version.restype = cp

        lib.drex_image_create.argtypes = [cp, cp, cp, cp, cp, cp, ctypes.c_int]
        lib.drex_image_create.restype = vp

        lib.drex_image_create_ex.argtypes = [cp, cp, cp, cp, cp, cp, ctypes.c_int, ctypes.c_uint8]
        lib.drex_image_create_ex.restype = vp

        lib.drex_image_t2i_batch.argtypes = [
            vp, fp, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t,
            ctypes.c_size_t, ctypes.c_size_t, ctypes.c_uint64, u8p
        ]
        lib.drex_image_t2i_batch.restype = ctypes.c_int

        lib.drex_image_destroy.argtypes = [vp]
        lib.drex_image_destroy.restype = None

        lib.drex_image_last_error.argtypes = [vp]
        lib.drex_image_last_error.restype = cp


def get_clib(lib_path: Optional[str | os.PathLike[str]] = None) -> _DrexCLib:
    if lib_path is None:
        if _DrexCLib._instance is None:
            _DrexCLib._instance = _DrexCLib(None)
        return _DrexCLib._instance
    return _DrexCLib(lib_path)


def library_version(lib_path: Optional[str | os.PathLike[str]] = None) -> str:
    """Version of the loaded shared library ("5.0.0"); "" for libraries older than v5."""
    lib = get_clib(lib_path).lib
    if not hasattr(lib, "drex_version"):
        return ""
    return (lib.drex_version() or b"").decode()


def compiled_config(lib_path: Optional[str | os.PathLike[str]] = None) -> dict:
    clib = get_clib(lib_path)
    buf = ctypes.create_string_buffer(2048)
    n = clib.lib.drex_get_compiled_config(buf, len(buf))
    if n <= 0:
        return {}
    return json.loads(buf.raw[:n].decode("utf-8"))


class DrexRuntime:
    """High-level Python interface to `drex_lib.dll` / `libdrex_lib.so`."""

    def __init__(
        self,
        hw_profile_json: Optional[str | os.PathLike[str]] = None,
        max_seq_len: int = 2048,
        max_batch_size: int = 1,
        dtype: str = "auto",
        pack_b: Optional[bool] = None,
        hw_mask: str | int = HW_ALL,
        lib_path: Optional[str | os.PathLike[str]] = None,
        tune: Optional[str] = None,
        startup_budget_s: float = 0.0,
        deep_budget_s: float = 0.0,
        prompt_tokens_hint: int = 0,
        cache_dir: Optional[str | os.PathLike[str]] = None,
        expected_decode_steps: int = 0,
        prepare_lengths: tuple[int, ...] = (),
        benchmark_pin: Optional[str] = None,
        validation_tokens: Sequence[int] = (),
        validation_logits: Sequence[float] = (),
    ) -> None:
        """`tune`: auto, quick, deep, offline, verify or off (None: DREX_TUNE, else auto). Zeros keep the defaults."""
        self._clib = get_clib(lib_path)
        if expected_decode_steps < 0 or any(n <= 0 for n in prepare_lengths):
            raise ValueError("Invalid workload length")
        if bool(len(validation_tokens)) != bool(len(validation_logits)) or any(i < 0 for i in validation_tokens):
            raise ValueError("Provide both trusted token IDs and reference logits")
        pb_flag = -1 if pack_b is None else (1 if pack_b else 0)
        prof = str(hw_profile_json).encode("utf-8") if hw_profile_json else b""
        dt = dtype.encode("utf-8") if dtype else b""
        mask_int = parse_hw_mask(hw_mask)
        self._handle = self._clib.lib.drex_create_v2(
            prof, max_seq_len, max_batch_size, dt, pb_flag, mask_int
        )
        if not self._handle:
            raise RuntimeError("drex_create_v2 failed")
        if (tune or startup_budget_s or deep_budget_s or prompt_tokens_hint or cache_dir
                or expected_decode_steps or prepare_lengths or benchmark_pin or len(validation_tokens)):
            self._need_strategy()
            opts = _DrexTuneOptions(
                struct_size=ctypes.sizeof(_DrexTuneOptions),
                mode=tune.encode("utf-8") if tune else None,
                startup_budget_s=float(startup_budget_s),
                deep_budget_s=float(deep_budget_s),
                prompt_tokens=int(prompt_tokens_hint),
                cache_dir=str(cache_dir).encode("utf-8") if cache_dir else None,
                expected_decode_steps=expected_decode_steps,
                prepare_lengths=(ctypes.c_size_t * len(prepare_lengths))(*prepare_lengths),
                prepare_count=len(prepare_lengths),
                benchmark_pin=benchmark_pin.encode() if benchmark_pin else None,
                validation_tokens=(ctypes.c_size_t * len(validation_tokens))(*validation_tokens),
                validation_count=len(validation_tokens),
                validation_logits=(ctypes.c_float * len(validation_logits))(*validation_logits),
                validation_vocab=len(validation_logits),
            )
            if self._clib.lib.drex_set_tune_options(self._handle, ctypes.byref(opts)) != 0:
                raise ValueError(self.last_error())

    def _need_strategy(self) -> None:
        if not self._clib.has_strategy:
            raise RuntimeError(f"{self._clib.path} was built without execution strategies; rebuild it")

    def _text(self, fn) -> str:
        n = fn(self._handle, None, 0)
        if n <= 0:
            return ""
        buf = ctypes.create_string_buffer(n + 1)
        fn(self._handle, buf, len(buf))
        return buf.value.decode("utf-8", errors="replace")

    def tune(self, mode: str = "quick") -> dict:
        """Tune (quick, deep) or verify the loaded model now; returns the strategy report."""
        self._need_strategy()
        if self._clib.lib.drex_tune(self._handle, mode.encode("utf-8")) != 0:
            raise RuntimeError(f"drex_tune failed: {self.last_error()}")
        return self.strategy_report()

    def cancel_tuning(self) -> None:
        """Stop a tune() running in another thread; its progress is kept."""
        self._need_strategy()
        self._clib.lib.drex_cancel_tuning(self._handle)

    def strategy_summary(self) -> str:
        return self._text(self._clib.lib.drex_get_strategy_summary) if self._clib.has_strategy else ""

    def strategy_report(self) -> dict:
        self._need_strategy()
        return json.loads(self._text(self._clib.lib.drex_get_strategy_report) or "{}")

    def __del__(self) -> None:
        self.close()

    def close(self) -> None:
        h = getattr(self, "_handle", None)
        if h:
            self._clib.lib.drex_destroy(h)
            self._handle = None

    def __enter__(self) -> "DrexRuntime":
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def last_error(self) -> str:
        msg = self._clib.lib.drex_last_error(self._handle)
        return msg.decode("utf-8", errors="replace") if msg else ""

    def set_hw_mask(self, hw_mask: str | int) -> None:
        rc = self._clib.lib.drex_set_hw_mask(self._handle, parse_hw_mask(hw_mask))
        if rc != 0:
            raise RuntimeError(f"drex_set_hw_mask failed: {self.last_error()}")

    def hw_mask(self) -> int:
        return int(self._clib.lib.drex_get_hw_mask(self._handle))

    def placement_summary(self) -> str:
        buf = ctypes.create_string_buffer(512)
        n = self._clib.lib.drex_get_placement_summary(self._handle, buf, len(buf))
        if n <= 0:
            return ""
        return buf.raw[:n].decode("utf-8", errors="replace")

    def vocab_size(self) -> int:
        return int(self._clib.lib.drex_vocab_size(self._handle))

    def load_model(self, model_path: str | os.PathLike[str]) -> None:
        rc = self._clib.lib.drex_load_model(self._handle, str(model_path).encode("utf-8"))
        if rc != 0:
            raise RuntimeError(f"drex_load_model failed: {self.last_error()}")

    def load_draft_model(self, draft_path: str | os.PathLike[str]) -> None:
        rc = self._clib.lib.drex_load_draft_model(self._handle, str(draft_path).encode("utf-8"))
        if rc != 0:
            raise RuntimeError(f"drex_load_draft_model failed: {self.last_error()}")

    def prefill(
        self,
        tokens: Sequence[int],
        temperature: float = 0.0,
        sampling: Optional[SamplingParams] = None,
    ) -> int:
        arr = (ctypes.c_uint64 * len(tokens))(*tokens)
        sp = _coerce_sampling(sampling, temperature)
        tok = self._clib.lib.drex_prefill_ex(self._handle, arr, len(tokens), ctypes.byref(sp))
        if tok < 0:
            raise RuntimeError(f"drex_prefill_ex failed: {self.last_error()}")
        return int(tok)

    def decode_next(
        self,
        token_id: int,
        temperature: float = 0.0,
        sampling: Optional[SamplingParams] = None,
    ) -> int:
        sp = _coerce_sampling(sampling, temperature)
        tok = self._clib.lib.drex_decode_next_ex(self._handle, int(token_id), ctypes.byref(sp))
        if tok < 0:
            raise RuntimeError(f"drex_decode_next_ex failed: {self.last_error()}")
        return int(tok)

    def generate(
        self,
        prompt_tokens: Sequence[int],
        max_new_tokens: int = 32,
        temperature: float = 0.0,
        sampling: Optional[SamplingParams] = None,
        on_token: Optional[Callable[[int], None]] = None,
    ) -> List[int]:
        c_in = (ctypes.c_uint64 * len(prompt_tokens))(*prompt_tokens)
        c_out = (ctypes.c_uint64 * max_new_tokens)()
        c_len = ctypes.c_size_t(0)
        sp = _coerce_sampling(sampling, temperature)
        cb = _TOKEN_CB_TYPE(lambda tok, _ud: on_token(int(tok))) if on_token else _TOKEN_CB_TYPE()
        rc = self._clib.lib.drex_generate_stream(
            self._handle, c_in, len(prompt_tokens), max_new_tokens, ctypes.byref(sp), cb, None, c_out, ctypes.byref(c_len)
        )
        if rc != 0:
            raise RuntimeError(f"drex_generate_stream failed: {self.last_error()}")
        return [int(c_out[i]) for i in range(int(c_len.value))]

    def generate_speculative(
        self,
        prompt_tokens: Sequence[int],
        max_new_tokens: int = 32,
        draft_k: int = 0,  # most guesses per step; 0 = as many as pay off
        temperature: float = 0.0,
        sampling: Optional[SamplingParams] = None,
        on_token: Optional[Callable[[int], None]] = None,
    ) -> List[int]:
        c_in = (ctypes.c_uint64 * len(prompt_tokens))(*prompt_tokens)
        c_out = (ctypes.c_uint64 * max_new_tokens)()
        c_len = ctypes.c_size_t(0)
        sp = _coerce_sampling(sampling, temperature)
        cb = _TOKEN_CB_TYPE(lambda tok, _ud: on_token(int(tok))) if on_token else _TOKEN_CB_TYPE()
        rc = self._clib.lib.drex_generate_speculative(
            self._handle, c_in, len(prompt_tokens), max_new_tokens, int(draft_k),
            ctypes.byref(sp), cb, None, c_out, ctypes.byref(c_len)
        )
        if rc != 0:
            raise RuntimeError(f"drex_generate_speculative failed: {self.last_error()}")
        return [int(c_out[i]) for i in range(int(c_len.value))]

    def forward_logits(self, tokens: Sequence[int]) -> List[float]:
        v = self.vocab_size()
        if v <= 0:
            raise RuntimeError("vocab_size is 0; load a model first")
        c_in = (ctypes.c_uint64 * len(tokens))(*tokens)
        c_out = (ctypes.c_float * v)()
        n = self._clib.lib.drex_forward_logits(self._handle, c_in, len(tokens), c_out, v)
        if n < 0:
            raise RuntimeError(f"drex_forward_logits failed: {self.last_error()}")
        return [float(c_out[i]) for i in range(int(n))]

    def prefill_batch(
        self,
        sequences: Sequence[Sequence[int]],
        temperature: float = 0.0,
        sampling: Optional[SamplingParams] = None,
    ) -> List[int]:
        bsz = len(sequences)
        flat: List[int] = []
        lens = [len(s) for s in sequences]
        for s in sequences:
            flat.extend(s)
        c_flat = (ctypes.c_uint64 * len(flat))(*flat)
        c_lens = (ctypes.c_size_t * bsz)(*lens)
        c_out = (ctypes.c_int64 * bsz)()
        sp = _coerce_sampling(sampling, temperature)
        rc = self._clib.lib.drex_prefill_batch_ex(self._handle, c_flat, c_lens, bsz, ctypes.byref(sp), c_out)
        if rc != 0:
            raise RuntimeError(f"drex_prefill_batch_ex failed: {self.last_error()}")
        return [int(c_out[i]) for i in range(bsz)]

    def decode_batch(
        self,
        tokens: Sequence[int],
        temperature: float = 0.0,
        sampling: Optional[SamplingParams] = None,
    ) -> List[int]:
        bsz = len(tokens)
        c_in = (ctypes.c_uint64 * bsz)(*tokens)
        c_out = (ctypes.c_int64 * bsz)()
        sp = _coerce_sampling(sampling, temperature)
        rc = self._clib.lib.drex_decode_batch_ex(self._handle, c_in, bsz, ctypes.byref(sp), c_out)
        if rc != 0:
            raise RuntimeError(f"drex_decode_batch_ex failed: {self.last_error()}")
        return [int(c_out[i]) for i in range(bsz)]

    def generate_batch(
        self,
        prompts: Sequence[Sequence[int]],
        max_new_tokens: int = 32,
        temperature: float = 0.0,
        sampling: Optional[SamplingParams] = None,
    ) -> List[List[int]]:
        bsz = len(prompts)
        flat: List[int] = []
        lens = [len(p) for p in prompts]
        for p in prompts:
            flat.extend(p)
        c_flat = (ctypes.c_uint64 * len(flat))(*flat)
        c_plens = (ctypes.c_size_t * bsz)(*lens)
        c_out = (ctypes.c_uint64 * (bsz * max_new_tokens))()
        c_olens = (ctypes.c_size_t * bsz)()
        sp = _coerce_sampling(sampling, temperature)
        rc = self._clib.lib.drex_generate_batch_ex(
            self._handle, c_flat, c_plens, bsz, max_new_tokens, ctypes.byref(sp), c_out, c_olens
        )
        if rc != 0:
            raise RuntimeError(f"drex_generate_batch_ex failed: {self.last_error()}")
        res: List[List[int]] = []
        for b in range(bsz):
            n = int(c_olens[b])
            res.append([int(c_out[b * max_new_tokens + i]) for i in range(n)])
        return res

    def reset(self) -> None:
        self._clib.lib.drex_reset(self._handle)

    def is_eos(self, token_id: int) -> bool:
        return bool(self._clib.lib.drex_is_eos(self._handle, int(token_id)))

    def stats(self) -> StatsSummary:
        st = DrexStats()
        self._clib.lib.drex_get_stats(self._handle, ctypes.byref(st))
        return StatsSummary(
            prompt_tokens=int(st.prompt_tokens),
            generated_tokens=int(st.generated_tokens),
            prefill_ms=float(st.prefill_ms),
            decode_ms=float(st.decode_ms),
            prefill_tok_s=float(st.prefill_tok_s),
            decode_tok_s=float(st.decode_tok_s),
            gpu_ops=int(st.gpu_ops),
            total_ops=int(st.total_ops),
            gpu_row_pct=float(st.gpu_row_pct),
            itl_p50_ms=float(st.itl_p50_ms),
            itl_p95_ms=float(st.itl_p95_ms),
            active_hw_mask=int(st.active_hw_mask),
        )


class DrexImagePipeline:
    """High-level Python interface to batched Qwen-Image-2.1 via shared library."""

    def __init__(
        self,
        dit_path: str | os.PathLike[str],
        vae_dir: str | os.PathLike[str],
        dit_config: Optional[str | os.PathLike[str]] = None,
        text_encoder_dir: Optional[str | os.PathLike[str]] = None,
        hw_profile_json: Optional[str | os.PathLike[str]] = None,
        dtype: str = "auto",
        pack_b: Optional[bool] = None,
        hw_mask: str | int = HW_ALL,
        lib_path: Optional[str | os.PathLike[str]] = None,
    ) -> None:
        self._clib = get_clib(lib_path)
        pb = -1 if pack_b is None else (1 if pack_b else 0)
        h = self._clib.lib.drex_image_create_ex(
            str(hw_profile_json).encode("utf-8") if hw_profile_json else b"",
            str(dit_path).encode("utf-8"),
            str(dit_config).encode("utf-8") if dit_config else b"",
            str(vae_dir).encode("utf-8"),
            str(text_encoder_dir).encode("utf-8") if text_encoder_dir else b"",
            dtype.encode("utf-8") if dtype else b"",
            pb,
            parse_hw_mask(hw_mask),
        )
        self._handle = h
        if not h:
            raise RuntimeError("drex_image_create_ex returned null")
        err = self._clib.lib.drex_image_last_error(h)
        if err:
            msg = err.decode("utf-8", errors="replace")
            if msg:
                self.close()
                raise RuntimeError(f"drex_image_create_ex failed: {msg}")

    def __enter__(self) -> "DrexImagePipeline":
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()

    def close(self) -> None:
        h = getattr(self, "_handle", None)
        if h:
            self._clib.lib.drex_image_destroy(h)
            self._handle = None

    def t2i_batch(
        self,
        text_embeds_flat: Iterable[float],
        text_len: int,
        text_dim: int,
        width: int = 32,
        height: int = 32,
        steps: int = 4,
        batch_size: int = 1,
        seed: int = 42,
    ) -> bytes:
        embeds_list = list(text_embeds_flat)
        c_emb = (ctypes.c_float * len(embeds_list))(*embeds_list)
        out_bytes = batch_size * width * height * 4
        c_out = (ctypes.c_uint8 * out_bytes)()
        rc = self._clib.lib.drex_image_t2i_batch(
            self._handle, c_emb, text_len, text_dim, width, height, steps, batch_size, seed, c_out
        )
        if rc != 0:
            raw = self._clib.lib.drex_image_last_error(self._handle)
            err = raw.decode("utf-8", errors="replace") if raw else f"rc={rc}"
            raise RuntimeError(f"drex_image_t2i_batch failed: {err}")
        return bytes(c_out)
