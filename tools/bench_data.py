#!/usr/bin/env python3
"""Time MSST's training data loader on real data: random-mix loading, FLAC decoding and the
config's augmentations (TRAINING_PLAN.md Stage 0, data loader check).

If the loader is slower than the GPU, the GPU idles. Compare the s/batch printed here with the
s/step of the same micro-batch from tools/profile_model.py. During real training the same thing
shows up as `data_sec_per_step` in train_log.jsonl (time spent waiting for data).

  python tools/bench_data.py --config_path configs/dr_roformer/config_vocals_dr_roformer_S.yaml \
      --data_path /kaggle/input/vocals2stem/train --batch_size 8 --num_workers 2 4 --batches 30

Two runs sharing one Kaggle machine (T4 x2, 4 vCPUs) each get about half of the CPU: add
--concurrent 2 to time two loaders running at once.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
import tempfile
import time

PROJECT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _time_loader(cfg_path, data_path, msst_root, dataset_type, batch_size, workers, batches, warmup, cache_dir, q=None):
    sys.path.insert(0, msst_root)
    os.chdir(msst_root)
    import yaml
    from ml_collections import ConfigDict
    from utils.dataset import prepare_data
    from utils.settings import parse_args_train

    with open(cfg_path) as f:
        config = ConfigDict(yaml.load(f, Loader=yaml.FullLoader))
    args = parse_args_train({"model_type": "dr_roformer", "config_path": cfg_path, "data_path": data_path,
                             "results_path": cache_dir, "dataset_type": dataset_type, "num_workers": workers,
                             "persistent_workers": workers > 0, "pin_memory": False})
    it = iter(prepare_data(config, args, batch_size))
    for _ in range(warmup):
        next(it)
    t = time.time()
    for _ in range(batches):
        next(it)
    sec = (time.time() - t) / batches
    if q is not None:
        q.put(sec)
    return sec


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--msst_root", default=os.environ.get("MSST_ROOT", os.path.join(PROJECT, "external", "Music-Source-Separation-Training")))
    p.add_argument("--config_path", required=True)
    p.add_argument("--data_path", nargs="+", required=True)
    p.add_argument("--dataset_type", type=int, default=1)
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--num_workers", type=int, nargs="+", default=[2])
    p.add_argument("--batches", type=int, default=30)
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--concurrent", type=int, default=1, help="loaders running at once (2 = two parallel runs)")
    p.add_argument("--json", default=None)
    a = p.parse_args()
    cfg = os.path.abspath(a.config_path)
    data = [os.path.abspath(d) for d in a.data_path]
    msst = os.path.abspath(a.msst_root)
    print(f"cpus: {os.cpu_count()} | batch {a.batch_size} | {a.batches} batches after {a.warmup} warm-up | "
          f"{a.concurrent} loader(s) at once")
    out = {"cpus": os.cpu_count(), "batch_size": a.batch_size, "concurrent": a.concurrent, "sec_per_batch": {}}
    with tempfile.TemporaryDirectory() as cache:
        # build MSST's metadata cache once, outside the timing
        _time_loader(cfg, data, msst, a.dataset_type, a.batch_size, 0, 1, 0, cache)
        for w in a.num_workers:
            if a.concurrent == 1:
                secs = [_time_loader(cfg, data, msst, a.dataset_type, a.batch_size, w, a.batches, a.warmup, cache)]
            else:
                ctx = mp.get_context("spawn")
                q = ctx.Queue()
                procs = [ctx.Process(target=_time_loader, args=(cfg, data, msst, a.dataset_type, a.batch_size, w,
                                                                a.batches, a.warmup, cache, q))
                         for _ in range(a.concurrent)]
                for pr in procs:
                    pr.start()
                secs = [q.get() for _ in procs]
                for pr in procs:
                    pr.join()
            worst = max(secs)
            out["sec_per_batch"][str(w)] = worst
            print(f"num_workers {w}: {worst:.3f} s/batch per loader ({a.batch_size / worst:.1f} examples/s)")
    print("Compare with the s/step of the same micro-batch from profile_model.py: if s/batch is larger, "
          "the GPU waits for data (more workers, or lower pitch_shift p for both models).")
    if a.json:
        with open(a.json, "w") as f:
            json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
