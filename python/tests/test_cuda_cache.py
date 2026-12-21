#!/usr/bin/env python3
"""Exercise the real CUDA tuner and offline replay with a local text model."""

import argparse
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from python.drex import DrexRuntime, SamplingParams


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lib", type=Path, required=True)
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--length", type=int, default=1024)
    args = parser.parse_args()
    if not 128 < args.length < 8500:
        parser.error("choose an unseen length between 129 and 8499")
    ids = [(i * 97 + 13) % 10000 + 100 for i in range(args.length)]
    greedy = SamplingParams(temperature=0.0)

    def sample(rt):
        rt.reset()
        first = rt.prefill(ids, sampling=greedy)
        second = rt.decode_next(first, sampling=greedy)
        report = rt.strategy_report()
        assert report["executed_placement"] == "gpu_resident" and not report["fallback_reason"]
        return (first, second), report

    with tempfile.TemporaryDirectory() as cache:
        options = dict(hw_profile_json=str(args.profile.resolve()), lib_path=str(args.lib.resolve()),
                       max_seq_len=8500, hw_mask="cuda", cache_dir=cache)
        for step, mode in enumerate(("auto", "offline", "auto", "deep", "offline")):
            with DrexRuntime(**options, tune=mode) as rt:
                rt.load_model(args.model.resolve())
                start = rt.strategy_report()
                tokens, first = sample(rt)
                again, repeat = sample(rt)
                print(mode, start["backend_trials"], first["backend_trials"], repeat["backend_trials"],
                      first["snapshot_revision"], tokens, flush=True)
                assert again == tokens and repeat["backend_trials"] == first["backend_trials"]
                assert repeat["snapshot_revision"] == first["snapshot_revision"]
                if step == 0:
                    assert first["backend_trials"] > start["backend_trials"]
                    assert first["snapshot_revision"] > start["snapshot_revision"]
                    expected, revision = tokens, first["snapshot_revision"]
                elif mode == "deep":
                    assert start["backend_trials"] > 0 and start["snapshot_revision"] > revision
                    assert first["backend_trials"] == start["backend_trials"]
                    assert tokens == expected
                    revision = first["snapshot_revision"]
                    rt.tune("offline")
                    replay, report = sample(rt)
                    assert replay == expected and report["backend_trials"] == 0
                else:
                    assert tokens == expected and first["snapshot_revision"] == revision
                    assert first["backend_trials"] == 0 and first["backend_reused"] > 0


if __name__ == "__main__":
    main()
