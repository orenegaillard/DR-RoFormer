#!/usr/bin/env python3
"""Where does a training step spend its time? Per-stage forward / forward+backward timing,
peak memory, and the top GPU kernels of one full training step.

  python tools/module_timing.py --model_type dr_roformer \
      --config_path configs/dr_roformer/config_vocals_dr_roformer_S.yaml \
      --batch_size 8 --precision fp16 --device cuda --sfc_attn manual sdpa --json out.json

DR-RoFormer stages (inputs of each stage come from running the previous ones once; the stage is
then timed alone, with the config's activation checkpointing):
  prep     STFT + input scaling (no parameters, forward only)
  encoder  tokenizer (SFC-CA or mel band-split)
  fine_pre fine-rate conv mixer + time layer + band layer (100 fps)
  body     patch -> L x (time, band) layers at 100/P fps -> un-patch
  post     gated fusion + fine-rate time layer + band layer
  decoder  de-tokenizer to the complex-mask channels
  output   mask x mixture, iSTFT, loss
  full     the whole training step as the trainer runs it (model(x, y) + backward)
For other model types (the MSST Mel-RoFormer baseline) only `full` and the kernel table are
reported. With several --sfc_attn values the same weights are timed with each implementation and
the outputs and gradients are compared.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import torch
import torch.nn.functional as F

PROJECT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT, "tools"))
sys.path.insert(0, PROJECT)
from profile_model import build  # noqa: E402


def sync(dev):
    if dev.type == "cuda":
        torch.cuda.synchronize()
    elif dev.type == "mps":
        torch.mps.synchronize()


def timed(fn, dev, reps):
    """min wall time over reps (after one warm-up call), in ms; peak CUDA memory in GB."""
    fn()
    sync(dev)
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    best = math.inf
    for _ in range(reps):
        t = time.perf_counter()
        fn()
        sync(dev)
        best = min(best, time.perf_counter() - t)
    peak = torch.cuda.max_memory_allocated() / 1e9 if dev.type == "cuda" else None
    return best * 1e3, peak


def _leaf(t):
    return t.detach().requires_grad_(t.is_floating_point())


def dr_stages(m, x, y, autocast):
    """Closures (forward_only, forward_backward) per stage of DRRoFormer, mirroring its forward."""
    from dr_roformer.tokenizers import BandMaskHeads, BandSplitEncoder
    B, C, L = x.shape

    def prep():
        with torch.autocast(device_type=x.device.type, enabled=False):
            xf = x.float()
            scale = xf.std(dim=(1, 2), keepdim=True).clamp_min(1e-5)
            X = m._stft((xf / scale).reshape(B * C, L))
            Fb, T = X.shape[-2:]
            X = X.reshape(B, C, Fb, T)
            xr = torch.view_as_real(X).permute(0, 1, 4, 2, 3).reshape(B, 2 * C, Fb, T) / math.sqrt(m.n_fft)
        return X, xr, scale

    def encoder(xr):
        if isinstance(m.encoder, BandSplitEncoder):
            return m._ck(m.encoder, xr)
        return m.encoder(xr)

    def fine_pre(tok):
        h = tok
        if m.fine_mixer is not None:
            h = m._time_layer(m.fine_mixer, h)
        if m.fine_pre_time is not None:
            h = m._time_layer(m.fine_pre_time, h)
        return m._band_layer(m.fine_pre_band, h)

    def body(h):
        B_, K, T, Df = h.shape
        P = m.patch
        Tp = math.ceil(T / P) * P
        if Tp != T:
            h = F.pad(h, (0, 0, 0, Tp - T))
        z = m._body(m.patch_in(h.reshape(B_, K, Tp // P, P * Df)))
        return m.patch_out(z).reshape(B_, K, Tp, Df)[:, :, :T]

    def post(skip, z):
        h = m._ck(m.fusion, skip, z)
        if m.fine_post_time is not None:
            h = m._time_layer(m.fine_post_time, h)
        return m._band_layer(m.fine_post_band, h)

    def decoder(h):
        if isinstance(m.decoder, BandMaskHeads):
            return m._ck(m.decoder, h)
        return m.decoder(h)

    def output(mask, X, scale):
        with torch.autocast(device_type=x.device.type, enabled=False):
            Fb, T = X.shape[-2:]
            M = torch.view_as_complex(mask.float().reshape(B, 1, C, 2, Fb, T).permute(0, 1, 2, 4, 5, 3).contiguous())
            V = M * X.unsqueeze(1)
            v = m._istft(V.reshape(B * C, Fb, T), L).reshape(B, 1, C, L) * scale.unsqueeze(1)
            return m._loss([v], y, x, False)

    # one pass to build realistic stage inputs
    with torch.no_grad(), autocast():
        X, xr, scale = prep()
        tok = encoder(xr)
        skip = fine_pre(tok)
        z = body(skip)
        h = post(skip, z)
        mask = decoder(h)

    def fb(fn, *args):
        def run():
            leaves = [_leaf(a) for a in args]
            with autocast():
                out = fn(*leaves)
            out.float().mean().backward()
        return run

    def fo(fn, *args):
        def run():
            with torch.no_grad(), autocast():
                fn(*args)
        return run

    return {
        "prep": (fo(prep), None),
        "encoder": (fo(encoder, xr), fb(encoder, xr)),
        "fine_pre": (fo(fine_pre, tok), fb(fine_pre, tok)),
        "body": (fo(body, skip), fb(body, skip)),
        "post": (fo(post, skip, z), fb(post, skip, z)),
        "decoder": (fo(decoder, h), fb(decoder, h)),
        "output": (fo(output, mask, X, scale), fb(lambda mk: output(mk, X, scale), mask)),
    }


def kernel_table(step, dev, rows):
    from torch.profiler import ProfilerActivity, profile
    acts = [ProfilerActivity.CPU] + ([ProfilerActivity.CUDA] if dev.type == "cuda" else [])
    with profile(activities=acts) as prof:
        step()
        sync(dev)
    ka = prof.key_averages()
    keys = ("self_device_time_total", "self_cuda_time_total") if dev.type == "cuda" else ()
    for key in keys + ("self_cpu_time_total",):
        try:
            return ka.table(sort_by=key, row_limit=rows)
        except Exception:
            continue
    return ""


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model_type", required=True)
    p.add_argument("--config_path", required=True)
    p.add_argument("--msst_root", default=os.environ.get("MSST_ROOT", os.path.join(PROJECT, "external", "Music-Source-Separation-Training")))
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--chunk_seconds", type=float, default=8.0)
    p.add_argument("--precision", choices=["fp16", "bf16", "fp32"], default="fp16")
    p.add_argument("--device", default="cuda")
    p.add_argument("--reps", type=int, default=3)
    p.add_argument("--sfc_attn", nargs="+", default=None, help="DR-RoFormer: SFC attention impls to time (manual sdpa)")
    p.add_argument("--set", nargs="*", default=[], help="model overrides key=value (YAML-parsed)")
    p.add_argument("--kernel_rows", type=int, default=25)
    p.add_argument("--json", default=None)
    p.add_argument("--kernels_txt", default=None)
    a = p.parse_args()
    import yaml
    overrides = {kv.split("=", 1)[0]: yaml.safe_load(kv.split("=", 1)[1]) for kv in a.set}
    model, _ = build(a.model_type, a.config_path, a.msst_root, overrides)
    dev = torch.device(a.device)
    model.train().to(dev)
    dtype = {"fp16": torch.float16, "bf16": torch.bfloat16}.get(a.precision)

    def autocast():
        return torch.autocast(device_type=dev.type, dtype=dtype, enabled=dtype is not None)

    torch.manual_seed(0)
    L = int(a.chunk_seconds * 44100)
    x = torch.randn(a.batch_size, 2, L, device=dev) * 0.1
    y = (x * 0.5).unsqueeze(1)
    res = {"model_type": a.model_type, "config": os.path.basename(a.config_path), "batch_size": a.batch_size,
           "chunk_seconds": a.chunk_seconds, "precision": a.precision, "device": str(dev),
           "params_M": sum(q.numel() for q in model.parameters()) / 1e6, "variants": {}}
    if dev.type == "cuda":
        res["gpu"] = torch.cuda.get_device_name(0)
    res["torch"] = torch.__version__

    def full_step():
        model.zero_grad(set_to_none=True)
        with autocast():
            loss = model(x, y)
        loss.backward()
        return loss

    is_dr = a.model_type == "dr_roformer"
    variants = a.sfc_attn if (is_dr and a.sfc_attn) else [None]
    grads = {}
    tables = []
    for var in variants:
        if var is not None:
            model.encoder.attn_impl = model.decoder.attn_impl = var
        name = var or "default"
        out = {}
        try:
            if is_dr:
                for stage, (f_only, f_back) in dr_stages(model, x, y, autocast).items():
                    fwd_ms, _ = timed(f_only, dev, a.reps)
                    rec = {"fwd_ms": round(fwd_ms, 1)}
                    if f_back is not None:
                        fb_ms, peak = timed(f_back, dev, a.reps)
                        rec.update(fwd_bwd_ms=round(fb_ms, 1), peak_gb=None if peak is None else round(peak, 2))
                    out[stage] = rec
                    print(f"[{name}] {stage:9s} {rec}", flush=True)
            fb_ms, peak = timed(full_step, dev, a.reps)
            out["full"] = {"fwd_bwd_ms": round(fb_ms, 1), "peak_gb": None if peak is None else round(peak, 2)}
            print(f"[{name}] full      {out['full']}", flush=True)
            loss = full_step()
            out["loss"] = float(loss)
            out["finite"] = bool(torch.isfinite(loss) and all(torch.isfinite(q.grad).all()
                                                               for q in model.parameters() if q.grad is not None))
            print(f"[{name}] loss {out['loss']:.4f}, loss and gradients finite: {out['finite']}", flush=True)
            grads[name] = {k: q.grad.detach().float().clone() for k, q in model.named_parameters()
                           if q.grad is not None and any(s in k for s in ("encoder.", "decoder."))}
            tables.append(f"==== {name}\n" + kernel_table(full_step, dev, a.kernel_rows))
        except Exception as e:  # report and continue with the next variant
            out["error"] = f"{type(e).__name__}: {str(e).splitlines()[0][:300]}"
            print(f"[{name}] FAILED {out['error']}", flush=True)
        res["variants"][name] = out
        if dev.type == "cuda":
            torch.cuda.empty_cache()
    if len(grads) > 1:
        names = list(grads)
        ref, other = grads[names[0]], grads[names[1]]
        worst = max(((ref[k] - other[k]).abs().max() / ref[k].abs().max().clamp_min(1e-12)).item()
                    for k in ref if k in other)
        res["grad_max_rel_diff"] = worst
        print(f"gradient agreement {names[0]} vs {names[1]}: max rel diff {worst:.2e} (encoder/decoder params)")
    print(json.dumps(res, indent=2))
    if a.json:
        with open(a.json, "w") as f:
            json.dump(res, f, indent=2)
    if a.kernels_txt:
        with open(a.kernels_txt, "w") as f:
            f.write("\n\n".join(tables))
    elif tables:
        print("\n\n".join(tables))


if __name__ == "__main__":
    main()
