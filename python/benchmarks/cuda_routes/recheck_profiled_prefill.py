"""Repeat only close CUDA prefill comparisons, without changing the original campaign."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import statistics
import subprocess


def repeat(campaign, run, tag, margin, reps, timeout):
    saved = json.loads((campaign / "results" / tag / "llama-cuda.raw.json").read_text())
    local = json.loads((run / f"{tag}.all.json").read_text())
    if local["status"] != "finished":
        raise ValueError(f"{tag} has no finished automatic run")
    old = {int(v["n_prompt"]): v for v in saved["rows"] if not v["n_gen"]}
    selected = []
    for key, row in local["measurements"].items():
        if not key.startswith("pp") or not row["rate"] or row["status"] == "win":
            continue
        n = int(key[2:])
        if abs(row["rate"] / local["targets"][key] - 1) < margin and n in old:
            selected.append(n)
    if not selected:
        return
    model = campaign / local["model"][1]
    with model.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != local["model"][2]:
            raise ValueError(f"{model} changed since the campaign")
    ref = old[selected[0]]
    exe = campaign / "results" / "cuda" / "llama-bench.exe"
    command = [str(exe), "-m", str(model), "-ngl", str(ref["n_gpu_layers"]),
               "-t", str(ref["n_threads"]), "-p", ",".join(map(str, selected)), "-n", "0",
               "-fa", str(int(ref["flash_attn"])), "-r", str(reps + 2), "--no-warmup",
               "--delay", "0", "-o", "json", "--device", ref["devices"]]
    raw = subprocess.run(command, text=True, capture_output=True, check=True, timeout=timeout)
    rows = json.loads(raw.stdout)
    if len(rows) != len(selected) or {int(x["n_prompt"]) for x in rows} != set(selected):
        raise ValueError("unexpected workload set")
    fields = ("devices", "n_threads", "flash_attn", "n_gpu_layers", "build_number", "model_size")
    for row in rows:
        n = int(row["n_prompt"])
        if row["n_gen"] or any(row[k] != old[n][k] for k in fields):
            raise ValueError(f"reference settings changed for {tag} at {n}")
        samples = row["samples_ts"][2:]
        if len(samples) != reps or min(samples) <= 0:
            raise ValueError("missing or invalid samples")
        yield [tag, f"pp{n}", statistics.mean(samples), json.dumps(samples), row["build_number"]]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign", type=Path)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("models", nargs="+", choices=("q4", "q8", "f16"))
    parser.add_argument("--margin", type=float, default=0.08)
    parser.add_argument("--reps", type=int, default=7)
    parser.add_argument("--timeout", type=float, default=26)
    args = parser.parse_args()
    if not 0 < args.margin < 1 or args.reps < 3 or args.timeout <= 0:
        parser.error("invalid margin, repetitions or timeout")
    with args.output.open("x", newline="", encoding="utf-8") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(["model", "workload", "llama_cuda_mean_ts", "samples", "build"])
        for tag in args.models:
            writer.writerows(repeat(args.campaign.resolve(), args.run, tag, args.margin, args.reps, args.timeout))
