"""DREX v3 Python Shared Library Bindings (`ctypes` over `drex_v3.dll` / `libdrex_v3.so`)."""

from __future__ import annotations

import ctypes
import json
import os
import platform
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Optional, Sequence


def _find_shared_lib(lib_path: Optional[str | os.PathLike[str]] = None) -> Path:
    is_win = platform.system() == "Windows"
    if lib_path:
        p = Path(lib_path)
        if p.exists():
            return p
        if is_win and p.name == "drex_v3.dll":
            alt = p.with_name("libdrex_v3.dll")
            if alt.exists():
                return alt
        raise FileNotFoundError(f"DREX shared library not found at: {p}")

    env_p = os.environ.get("DREX_SHARED_LIB")
    if env_p and Path(env_p).exists():
        return Path(env_p)

    repo_root = Path(__file__).resolve().parent.parent
    names = ["drex_v3.dll", "libdrex_v3.dll"] if is_win else ["libdrex_v3.so", "libdrex_v3.dylib"]

    search_dirs = [
        repo_root / "lib",
        Path.cwd() / "lib",
        repo_root / "build",
        repo_root / "build-intel",
        repo_root / "build-v4",
        repo_root / "build-linux",
        repo_root / "build" / "Release",
        repo_root / "build-intel" / "Release",
        repo_root / "build-v4" / "Release",
        Path.cwd() / "build",
        Path.cwd() / "build-intel",
        Path.cwd() / "build-v4",
    ]
    for d in search_dirs:
        for nm in names:
            cand = d / nm
            if cand.exists():
                return cand
    raise FileNotFoundError(
        f"Could not locate {names[0]} in {[str(d) for d in search_dirs]}. "
        "Run ./build.sh shared (Linux) or .\\build.bat shared (Windows) first."
    )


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
                if (dp / "libwinpthread-1.dll").exists() or (dp / "libstdc++-6.dll").exists():
                    candidate_dirs.append(dp)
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

        lib.drex_create.argtypes = [cp, ctypes.c_size_t]
        lib.drex_create.restype = vp

        lib.drex_create_ex.argtypes = [cp, ctypes.c_size_t, ctypes.c_size_t, cp, ctypes.c_int]
        lib.drex_create_ex.restype = vp

        lib.drex_destroy.argtypes = [vp]
        lib.drex_destroy.restype = None

        lib.drex_load_model.argtypes = [vp, cp]
        lib.drex_load_model.restype = ctypes.c_int

        lib.drex_load_draft_model.argtypes = [vp, cp]
        lib.drex_load_draft_model.restype = ctypes.c_int

        lib.drex_prefill.argtypes = [vp, u64p, ctypes.c_size_t, ctypes.c_float]
        lib.drex_prefill.restype = ctypes.c_int64

        lib.drex_decode_next.argtypes = [vp, ctypes.c_uint64, ctypes.c_float]
        lib.drex_decode_next.restype = ctypes.c_int64

        lib.drex_prefill_batch.argtypes = [vp, u64p, szp, ctypes.c_size_t, ctypes.c_float, i64p]
        lib.drex_prefill_batch.restype = ctypes.c_int

        lib.drex_decode_batch.argtypes = [vp, u64p, ctypes.c_size_t, ctypes.c_float, i64p]
        lib.drex_decode_batch.restype = ctypes.c_int

        lib.drex_generate_batch.argtypes = [
            vp, u64p, szp, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_float, u64p, szp
        ]
        lib.drex_generate_batch.restype = ctypes.c_int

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

        lib.drex_image_create.argtypes = [cp, cp, cp, cp, cp, cp, ctypes.c_int]
        lib.drex_image_create.restype = vp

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


def compiled_config(lib_path: Optional[str | os.PathLike[str]] = None) -> dict:
    clib = get_clib(lib_path)
    buf = ctypes.create_string_buffer(1024)
    n = clib.lib.drex_get_compiled_config(buf, len(buf))
    if n <= 0:
        return {}
    return json.loads(buf.raw[:n].decode("utf-8"))


class DrexRuntime:
    """High-level Python interface to `drex_v3.dll` / `libdrex_v3.so`."""

    def __init__(
        self,
        hw_profile_json: Optional[str | os.PathLike[str]] = None,
        max_seq_len: int = 2048,
        max_batch_size: int = 1,
        dtype: str = "auto",
        pack_b: Optional[bool] = None,
        lib_path: Optional[str | os.PathLike[str]] = None,
    ) -> None:
        self._clib = get_clib(lib_path)
        pb_flag = -1 if pack_b is None else (1 if pack_b else 0)
        prof = str(hw_profile_json).encode("utf-8") if hw_profile_json else b""
        dt = dtype.encode("utf-8") if dtype else b""
        self._handle = self._clib.lib.drex_create_ex(prof, max_seq_len, max_batch_size, dt, pb_flag)
        if not self._handle:
            raise RuntimeError("drex_create_ex failed")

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

    def load_model(self, model_path: str | os.PathLike[str]) -> None:
        rc = self._clib.lib.drex_load_model(self._handle, str(model_path).encode("utf-8"))
        if rc != 0:
            raise RuntimeError(f"drex_load_model failed: {self.last_error()}")

    def load_draft_model(self, draft_path: str | os.PathLike[str]) -> None:
        rc = self._clib.lib.drex_load_draft_model(self._handle, str(draft_path).encode("utf-8"))
        if rc != 0:
            raise RuntimeError(f"drex_load_draft_model failed: {self.last_error()}")

    def prefill(self, tokens: Sequence[int], temperature: float = 0.0) -> int:
        arr = (ctypes.c_uint64 * len(tokens))(*tokens)
        tok = self._clib.lib.drex_prefill(self._handle, arr, len(tokens), float(temperature))
        if tok < 0:
            raise RuntimeError(f"drex_prefill failed: {self.last_error()}")
        return int(tok)

    def decode_next(self, token_id: int, temperature: float = 0.0) -> int:
        tok = self._clib.lib.drex_decode_next(self._handle, int(token_id), float(temperature))
        if tok < 0:
            raise RuntimeError(f"drex_decode_next failed: {self.last_error()}")
        return int(tok)

    def prefill_batch(self, sequences: Sequence[Sequence[int]], temperature: float = 0.0) -> List[int]:
        bsz = len(sequences)
        flat: List[int] = []
        lens = [len(s) for s in sequences]
        for s in sequences:
            flat.extend(s)
        c_flat = (ctypes.c_uint64 * len(flat))(*flat)
        c_lens = (ctypes.c_size_t * bsz)(*lens)
        c_out = (ctypes.c_int64 * bsz)()
        rc = self._clib.lib.drex_prefill_batch(self._handle, c_flat, c_lens, bsz, float(temperature), c_out)
        if rc != 0:
            raise RuntimeError(f"drex_prefill_batch failed: {self.last_error()}")
        return [int(c_out[i]) for i in range(bsz)]

    def decode_batch(self, tokens: Sequence[int], temperature: float = 0.0) -> List[int]:
        bsz = len(tokens)
        c_in = (ctypes.c_uint64 * bsz)(*tokens)
        c_out = (ctypes.c_int64 * bsz)()
        rc = self._clib.lib.drex_decode_batch(self._handle, c_in, bsz, float(temperature), c_out)
        if rc != 0:
            raise RuntimeError(f"drex_decode_batch failed: {self.last_error()}")
        return [int(c_out[i]) for i in range(bsz)]

    def generate_batch(
        self,
        prompts: Sequence[Sequence[int]],
        max_new_tokens: int = 32,
        temperature: float = 0.0,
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
        rc = self._clib.lib.drex_generate_batch(
            self._handle, c_flat, c_plens, bsz, max_new_tokens, float(temperature), c_out, c_olens
        )
        if rc != 0:
            raise RuntimeError(f"drex_generate_batch failed: {self.last_error()}")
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
        lib_path: Optional[str | os.PathLike[str]] = None,
    ) -> None:
        self._clib = get_clib(lib_path)
        pb = -1 if pack_b is None else (1 if pack_b else 0)
        h = self._clib.lib.drex_image_create(
            str(hw_profile_json).encode("utf-8") if hw_profile_json else b"",
            str(dit_path).encode("utf-8"),
            str(dit_config).encode("utf-8") if dit_config else b"",
            str(vae_dir).encode("utf-8"),
            str(text_encoder_dir).encode("utf-8") if text_encoder_dir else b"",
            dtype.encode("utf-8") if dtype else b"",
            pb,
        )
        self._handle = h
        if not h:
            raise RuntimeError("drex_image_create returned null")
        err = self._clib.lib.drex_image_last_error(h)
        if err:
            msg = err.decode("utf-8", errors="replace")
            if msg:
                self.close()
                raise RuntimeError(f"drex_image_create failed: {msg}")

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
            err = self._clib.lib.drex_image_last_error(self._handle).decode("utf-8", errors="replace")
            raise RuntimeError(f"drex_image_t2i_batch failed: {err}")
        return bytes(c_out)
