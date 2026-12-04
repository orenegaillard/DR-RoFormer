#!/usr/bin/env python3
"""Do sfc_attn=manual and sfc_attn=sdpa give the same gradients on this GPU? (~3 min on a T4)

The T4 speed check (2026-11-27) found identical losses but max relative gradient differences of
1.0 (DR-S) and 0.46 (DR-M) on encoder/decoder parameters, measured in fp16 WITHOUT loss scaling.
This separates the possible causes, per parameter:
  fp32          autocast off: tests the kernel's math (should agree to ~1e-3)
  fp16          fp16 autocast, loss unscaled (what the speed check measured)
  fp16_scaled   fp16 autocast, loss x 4096 then grads / 4096 (what GradScaler does in training)
and two sdpa variants: the shipped broadcast bias (`sdpa`) and a materialized bias (`sdpa_dense`).
Prints, per case and variant, the worst parameters by relative max difference and cosine similarity.

  python tools/sfc_grad_check.py --json sfc_grad.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import torch
import torch.nn.functional as F

PROJECT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT, "tools"))
sys.path.insert(0, PROJECT)
from profile_model import build  # noqa: E402

_shipped = None     # the model's own _biased_cross_attention (MSST imports the model under its own package path)


def _dense(q, k, v, bias, impl):
    """sdpa with the bias expanded to a real [N, h, Lq, Lk] tensor (no stride-0 broadcast)."""
    if impl != "sdpa_dense":
        return _shipped(q, k, v, bias, impl)
    N, dh = k.shape[0], k.shape[-1]
    dt = v.dtype
    pad = (-dh) % 8
    q = q.to(dt)
    if pad:
        q, k, v = (F.pad(t, (0, pad)) for t in (q, k, v))
    Lk = bias.shape[-1]
    lk_pad = (-Lk) % 16
    b = F.pad(bias.to(dt).unsqueeze(0).expand(N, *bias.shape), (0, lk_pad)).contiguous()[..., :Lk]
    out = F.scaled_dot_product_attention(q.unsqueeze(0).expand(N, *q.shape).contiguous(), k, v,
                                         attn_mask=b, scale=dh ** -0.5)
    return out[..., :dh] if pad else out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config_path", default=os.path.join(PROJECT, "configs/dr_roformer/config_vocals_dr_roformer_S.yaml"))
    p.add_argument("--msst_root", default=os.environ.get("MSST_ROOT", os.path.join(PROJECT, "external", "Music-Source-Separation-Training")))
    p.add_argument("--batch_size", type=int, default=2)
    p.add_argument("--chunk_seconds", type=float, default=8.0)
    p.add_argument("--device", default="cuda")
    p.add_argument("--cases", nargs="+", default=["fp32", "fp16", "fp16_scaled"])
    p.add_argument("--variants", nargs="+", default=["sdpa", "sdpa_dense"])
    p.add_argument("--top", type=int, default=6)
    p.add_argument("--json", default=None)
    a = p.parse_args()
    global _shipped
    model, _ = build("dr_roformer", a.config_path, a.msst_root, {})
    mod = sys.modules[type(model.encoder).__module__]
    _shipped, mod._biased_cross_attention = mod._biased_cross_attention, _dense
    dev = torch.device(a.device)
    model.train().to(dev)
    torch.manual_seed(0)
    L = int(a.chunk_seconds * 44100)
    x = torch.randn(a.batch_size, 2, L, device=dev) * 0.1
    y = (x * 0.5).unsqueeze(1)
    res = {"config": os.path.basename(a.config_path), "batch_size": a.batch_size, "torch": torch.__version__,
           "gpu": torch.cuda.get_device_name(0) if dev.type == "cuda" else str(dev), "cases": {}}
    print(res["gpu"], res["torch"], flush=True)

    def grads(impl, case):
        model.encoder.attn_impl = model.decoder.attn_impl = impl
        model.zero_grad(set_to_none=True)
        scale = 4096.0 if case == "fp16_scaled" else 1.0
        with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=case != "fp32"):
            loss = model(x, y)
        (loss * scale).backward()
        g = {k: q.grad.detach().float() / scale for k, q in model.named_parameters()
             if q.grad is not None and ("encoder." in k or "decoder." in k)}
        return float(loss), g

    for case in a.cases:
        loss_ref, ref = grads("manual", case)
        res["cases"][case] = {"loss_manual": loss_ref}
        for var in a.variants:
            try:
                loss_v, other = grads(var, case)
            except Exception as e:
                res["cases"][case][var] = {"error": f"{type(e).__name__}: {str(e).splitlines()[0][:200]}"}
                print(f"[{case}] {var} FAILED {res['cases'][case][var]['error']}", flush=True)
                continue
            rows = []
            for k in ref:
                r, o = ref[k], other[k]
                rel = float((r - o).abs().max() / r.abs().max().clamp_min(1e-30))
                cos = float(F.cosine_similarity(r.flatten(), o.flatten(), dim=0, eps=1e-30))
                rows.append({"param": k, "rel_max": rel, "cos": cos, "ref_absmax": float(r.abs().max()),
                             "other_absmax": float(o.abs().max()), "zero_frac_other": float((o == 0).float().mean())})
            rows.sort(key=lambda d: -d["rel_max"])
            res["cases"][case][var] = {"loss": loss_v, "worst": rows[:a.top], "min_cos": min(d["cos"] for d in rows),
                                       "n_params": len(rows)}
            print(f"[{case}] {var}: loss {loss_v:.5f} (manual {loss_ref:.5f}), min cosine {res['cases'][case][var]['min_cos']:.4f}", flush=True)
            for d in rows[:a.top]:
                print(f"    {d['param']:45s} rel_max {d['rel_max']:.2e} cos {d['cos']:.4f} |ref| {d['ref_absmax']:.2e} "
                      f"|sdpa| {d['other_absmax']:.2e} zeros {d['zero_frac_other']:.2f}", flush=True)
        if dev.type == "cuda":
            torch.cuda.empty_cache()
    if a.json:
        with open(a.json, "w") as f:
            json.dump(res, f, indent=2)


if __name__ == "__main__":
    main()
