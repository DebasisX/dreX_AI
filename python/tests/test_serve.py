#!/usr/bin/env python3
"""Server-class test: drex_serve (OpenAI-compatible HTTP + SSE, continuous batching, PagedAttention).

Starts `drex_serve` on a fixture GGUF and checks /health, /v1/models, /v1/completions and /v1/chat/completions
(JSON + SSE streaming), greedy determinism, that N concurrent requests (continuous batching over a paged KV cache)
return exactly what each request returns when run alone, quantised KV caches, Prometheus /metrics and error
handling. Usage: test_serve.py --serve build/drex_serve [--model ...] [--kv-dtype bf16,int8] [--json out.json]
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT_MODEL = HERE.parents[1] / "tests" / "fixtures" / "models" / "qwen2" / "model-q4_k.gguf"


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def http(method: str, url: str, body: dict | None = None, timeout: float = 120.0, raw: bytes | None = None):
    data = raw if raw is not None else (json.dumps(body).encode() if body is not None else None)
    req = urllib.request.Request(url, data=data, method=method, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, r.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode("utf-8", "replace")


class Server:
    def __init__(self, exe: str, model: Path, kv: str, max_batch: int = 8):
        self.port = free_port()
        self.base = f"http://127.0.0.1:{self.port}"
        self.log = open(os.devnull, "w")
        self.proc = subprocess.Popen([exe, "--model", str(model), "--port", str(self.port), "--host", "127.0.0.1",
                                      "--max-batch", str(max_batch), "--max-seq", "256", "--kv-dtype", kv, "--hw", "cpu"],
                                     stdout=self.log, stderr=subprocess.STDOUT)
        deadline = time.time() + 120
        while time.time() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError(f"drex_serve exited with code {self.proc.returncode}")
            try:
                if http("GET", self.base + "/health", timeout=2)[0] == 200:
                    return
            except Exception:
                time.sleep(0.25)
        raise RuntimeError("drex_serve did not become healthy within 120 s")

    def close(self):
        self.proc.terminate()
        try:
            self.proc.wait(10)
        except subprocess.TimeoutExpired:
            self.proc.kill()
        self.log.close()


def completion(base: str, prompt: str, n: int = 12, stream: bool = False, chat: bool = False) -> str:
    body = {"max_tokens": n, "temperature": 0.0, "stream": stream}
    if chat:
        body["messages"] = [{"role": "user", "content": prompt}]
        url = base + "/v1/chat/completions"
    else:
        body["prompt"] = prompt
        url = base + "/v1/completions"
    code, txt = http("POST", url, body)
    if code != 200:
        raise RuntimeError(f"HTTP {code}: {txt[:200]}")
    if not stream:
        obj = json.loads(txt)
        ch = obj["choices"][0]
        return ch["message"]["content"] if chat else ch["text"]
    out, done = [], False
    for line in txt.splitlines():
        if not line.startswith("data: "):
            continue
        payload = line[6:]
        if payload == "[DONE]":
            done = True
            continue
        ch = json.loads(payload)["choices"][0]
        out.append(ch.get("delta", {}).get("content", "") if chat else ch.get("text", ""))
    if not done:
        raise RuntimeError("SSE stream did not end with [DONE]")
    return "".join(out)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--serve", required=True)
    ap.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    ap.add_argument("--kv-dtype", default="bf16,int8")
    ap.add_argument("--concurrency", type=int, default=6)
    ap.add_argument("--json", type=Path)
    args = ap.parse_args()
    results = []

    def record(name, ok, detail=""):
        results.append({"name": name, "status": "pass" if ok else "fail", "detail": detail})
        print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  -- {detail}" if detail and not ok else ""), flush=True)

    if not Path(args.serve).exists():
        print(f"[SKIP] drex_serve binary not found at {args.serve}")
        return 0
    if not args.model.exists():
        print(f"[SKIP] model fixture {args.model} missing (python/models/build_reference_models.py)")
        return 0

    prompts = ["hello world", "The quick brown fox", "1 2 3 4 5", "def f(x):", "naïve café", "zzz", "abc abc abc",
               "Once upon a time"]
    for kv in [k for k in args.kv_dtype.split(",") if k]:
        tag = f"serve[kv={kv}]"
        try:
            srv = Server(args.serve, args.model, kv)
        except Exception as exc:
            record(f"{tag} startup", False, str(exc))
            continue
        try:
            code, body = http("GET", srv.base + "/health")
            record(f"{tag} /health", code == 200, body[:120])
            code, body = http("GET", srv.base + "/v1/models")
            record(f"{tag} /v1/models", code == 200 and '"data"' in body, body[:120])

            seq = {p: completion(srv.base, p) for p in prompts}
            record(f"{tag} completions produce text", all(len(v) > 0 for v in seq.values()),
                   json.dumps({k: v[:20] for k, v in seq.items()}))
            again = {p: completion(srv.base, p) for p in prompts[:3]}
            record(f"{tag} greedy determinism", all(again[p] == seq[p] for p in again))
            streamed = completion(srv.base, prompts[0], stream=True)
            record(f"{tag} SSE stream == JSON result", streamed == seq[prompts[0]], f"{streamed!r} vs {seq[prompts[0]]!r}")
            chat = completion(srv.base, "hi there", chat=True)
            chat_s = completion(srv.base, "hi there", chat=True, stream=True)
            record(f"{tag} chat completions (JSON + SSE agree)", len(chat) > 0 and chat == chat_s, f"{chat!r} vs {chat_s!r}")

            with cf.ThreadPoolExecutor(max_workers=args.concurrency) as ex:
                futs = {ex.submit(completion, srv.base, p): p for p in prompts[: args.concurrency]}
                conc = {futs[f]: f.result() for f in cf.as_completed(futs)}
            mism = {p: (conc[p], seq[p]) for p in conc if conc[p] != seq[p]}
            record(f"{tag} continuous batching: {len(conc)} concurrent == sequential", not mism, json.dumps(mism)[:300])

            code, body = http("GET", srv.base + "/metrics")
            record(f"{tag} /metrics (Prometheus)", code == 200 and ("# TYPE" in body or "drex_" in body), body[:120])
            code, body = http("POST", srv.base + "/v1/completions", raw=b"{not json")
            record(f"{tag} malformed JSON -> 400", code == 400, f"got {code}")
        except Exception as exc:
            record(f"{tag} request flow", False, f"{type(exc).__name__}: {exc}")
        finally:
            srv.close()

    if args.json:
        args.json.write_text(json.dumps({"suite": "drex_serve", "tests": results}, indent=2))
    n_fail = sum(r["status"] == "fail" for r in results)
    print(f"--- drex_serve: {len(results) - n_fail} passed, {n_fail} failed ---")
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
