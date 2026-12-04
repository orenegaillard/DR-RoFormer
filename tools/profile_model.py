#!/usr/bin/env python3
"""Profile a model config: parameters, MACs per second of audio, peak training memory, step time.

  python tools/profile_model.py --model_type dr_roformer --config_path configs/dr_roformer/config_vocals_dr_roformer_M.yaml \
         --chunk_seconds 8 --batch_size 4 --precision fp16 --device cuda

MACs are counted with torch.utils.flop_counter.FlopCounterMode on one forward pass (MACs = FLOPs / 2;
matmuls, convolutions and attention are counted; elementwise ops and the STFT are not).
Peak memory is measured on CUDA (max_memory_allocated over one forward+backward training step);
on MPS the driver-allocated memory is reported; on CPU it is skipped.
"""
import argparse
import json
import os
import sys
import time

import torch

PROJECT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def build(model_type, config_path, msst_root, overrides):
    import yaml
    sys.path.insert(0, msst_root)
    from utils.settings import get_model_from_config
    cfg_path = os.path.abspath(config_path)
    if overrides:
        with open(cfg_path) as f:
            raw = yaml.load(f, Loader=yaml.FullLoader)
        raw["model"].update(overrides)
        cfg_path = os.path.join(os.path.dirname(cfg_path), ".profile_tmp.yaml")
        with open(cfg_path, "w") as f:
            yaml.dump(raw, f)
    cwd = os.getcwd()
    os.chdir(msst_root)
    try:
        return get_model_from_config(model_type, cfg_path)
    finally:
        os.chdir(cwd)
        if overrides:
            os.remove(cfg_path)


def count_macs(model, seconds, sr=44100, device="cpu"):
    from torch.utils.flop_counter import FlopCounterMode
    x = torch.randn(1, 2, int(seconds * sr), device=device) * 0.1
    model.eval()
    with torch.no_grad(), FlopCounterMode(display=False) as fc:
        model(x)
    return fc.get_total_flops() / 2 / seconds


def train_step_profile(model, batch, seconds, precision, device, steps=3, sr=44100):
    model.train().to(device)
    x = torch.randn(batch, 2, int(seconds * sr), device=device) * 0.1
    y = x.unsqueeze(1) * 0.5
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    dtype = {"fp16": torch.float16, "bf16": torch.bfloat16}.get(precision)
    scaler = torch.amp.GradScaler(device.type, enabled=precision == "fp16")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
    times = []
    for i in range(steps):
        t = time.time()
        with torch.autocast(device_type=device.type, dtype=dtype, enabled=dtype is not None):
            loss = model(x, y)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        opt.zero_grad(set_to_none=True)
        if device.type == "cuda":
            torch.cuda.synchronize()
        elif device.type == "mps":
            torch.mps.synchronize()
        times.append(time.time() - t)
    peak = None
    if device.type == "cuda":
        peak = torch.cuda.max_memory_allocated() / 1e9
    elif device.type == "mps":
        peak = torch.mps.driver_allocated_memory() / 1e9
    return {"loss": float(loss), "sec_per_step": min(times[1:] or times), "peak_mem_gb": peak}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model_type", required=True)
    p.add_argument("--config_path", required=True)
    p.add_argument("--msst_root", default=os.environ.get("MSST_ROOT", os.path.join(PROJECT, "external", "Music-Source-Separation-Training")))
    p.add_argument("--chunk_seconds", type=float, default=8.0)
    p.add_argument("--mac_seconds", type=float, default=None, help="audio length for MAC counting (default: chunk)")
    p.add_argument("--batch_size", type=int, default=1)
    p.add_argument("--precision", choices=["fp16", "bf16", "fp32"], default="fp32")
    p.add_argument("--device", default="cpu")
    p.add_argument("--skip_train", action="store_true")
    p.add_argument("--set", nargs="*", default=[], help="model overrides key=value (YAML-parsed)")
    p.add_argument("--json", default=None)
    a = p.parse_args()
    import yaml
    overrides = {kv.split("=", 1)[0]: yaml.safe_load(kv.split("=", 1)[1]) for kv in a.set}
    model, config = build(a.model_type, a.config_path, a.msst_root, overrides)
    dev = torch.device(a.device)
    n = sum(p.numel() for p in model.parameters())
    top = {}
    for name, prm in model.named_parameters():
        top[name.split(".")[0]] = top.get(name.split(".")[0], 0) + prm.numel()
    res = {"model_type": a.model_type, "config": os.path.basename(a.config_path), "params_M": n / 1e6,
           "params_by_module_M": {k: round(v / 1e6, 3) for k, v in sorted(top.items(), key=lambda kv: -kv[1])}}
    res["gmacs_per_second_audio"] = count_macs(model, a.mac_seconds or a.chunk_seconds) / 1e9
    if not a.skip_train:
        res.update(train_step_profile(model, a.batch_size, a.chunk_seconds, a.precision, dev))
        res.update({"device": str(dev), "precision": a.precision, "batch_size": a.batch_size, "chunk_seconds": a.chunk_seconds})
        if dev.type == "cuda":
            res["gpu"] = torch.cuda.get_device_name(0)
    print(json.dumps(res, indent=2))
    if a.json:
        with open(a.json, "w") as f:
            json.dump(res, f, indent=2)


if __name__ == "__main__":
    main()
