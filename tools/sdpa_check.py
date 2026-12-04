#!/usr/bin/env python3
"""Which PyTorch SDPA attention kernels run on this GPU, per precision, at DR-RoFormer's shapes.

The brief asks to verify, not assume, which attention kernels run on the T4 (sm_75) and the G4
(sm_120). For each backend (flash, efficient, cudnn, math) and precision (fp16; bf16 only on
sm >= 8.0), this runs forward + backward of one attention call at each shape below and compares
the output with an fp32 reference. Use the result to pick `--attn_backend` (DR-RoFormer) and to
know whether MSST's baseline, which forces flash on sm >= 8.0 during training, can run.

  python tools/sdpa_check.py --json gpu_check/sdpa.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import warnings

import torch

PROJECT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT)
from dr_roformer.layers import _BACKENDS, attention  # noqa: E402
from dr_roformer.tokenizers import _biased_cross_attention  # noqa: E402

# [batch*sequences, heads, tokens, dim_head] at 8 s chunks (small batch: kernels, not throughput)
SHAPES = {
    "body time axis (25 fps, 200 tokens)": (16, 8, 200, 64),
    "body band axis (60 tokens)": (16, 8, 60, 64),
    "fine time axis (100 fps, 800 tokens)": (8, 4, 800, 64),
}


# SFC-CA cross-attention (sfc_attn=sdpa): shared learned queries, a learnable additive bias, dh = 12
# (S) padded to 16. Rows = frames x batch in one chunk (smaller than in training).
SFC_SHAPES = {
    "SFC encoder (60 band queries -> 1025 bins)": (64, 4, 60, 1025, 12),
    "SFC decoder (1025 bin queries -> 60 tokens)": (64, 4, 1025, 60, 12),
}


def check_sfc(backend: str, dtype: torch.dtype, shape) -> dict:
    from torch.nn.attention import SDPBackend, sdpa_kernel
    N, h, Lq, Lk, dh = shape
    g = torch.Generator(device="cuda").manual_seed(0)
    q = torch.randn(h, Lq, dh, device="cuda", generator=g).to(dtype).requires_grad_()
    k, v = (torch.randn(N, h, Lk, dh, device="cuda", generator=g).to(dtype).requires_grad_() for _ in range(2))
    bias = (torch.randn(h, Lq, Lk, device="cuda", generator=g) - 3.0).requires_grad_()
    try:
        ctx = sdpa_kernel([getattr(SDPBackend, _BACKENDS[backend])]) if backend != "auto" else torch.enable_grad()
        with warnings.catch_warnings(), ctx:
            warnings.simplefilter("ignore")
            out = _biased_cross_attention(q, k, v, bias, "sdpa")
            out.float().square().mean().backward()
        torch.cuda.synchronize()
    except RuntimeError as e:
        return {"ok": False, "why": str(e).strip().splitlines()[0][:120]}
    ref = _biased_cross_attention(q.detach().float(), k.detach().float(), v.detach().float(), bias.detach(), "manual")
    err = float((out.float() - ref).abs().max())
    finite = bool(torch.isfinite(out).all() and all(torch.isfinite(t.grad).all() for t in (q, k, v, bias)))
    return {"ok": finite and err < 5e-2, "max_abs_err": err, "finite": finite}


def check(backend: str, dtype: torch.dtype, shape) -> dict:
    g = torch.Generator(device="cuda").manual_seed(0)
    q, k, v = (torch.randn(shape, device="cuda", generator=g).to(dtype).requires_grad_() for _ in range(3))
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            out = attention(q, k, v, backend=backend)
            out.float().square().mean().backward()
        torch.cuda.synchronize()
    except RuntimeError as e:
        return {"ok": False, "why": str(e).strip().splitlines()[0][:120]}
    ref = attention(q.detach().float(), k.detach().float(), v.detach().float(), backend="math_fp32")
    err = float((out.float() - ref).abs().max())
    finite = bool(torch.isfinite(out).all() and all(torch.isfinite(t.grad).all() for t in (q, k, v)))
    return {"ok": finite and err < 5e-2, "max_abs_err": err, "finite": finite}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--json", default=None)
    a = p.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("no CUDA device")
    major, minor = torch.cuda.get_device_capability(0)
    info = {"gpu": torch.cuda.get_device_name(0), "capability": f"sm_{major}{minor}", "torch": torch.__version__,
            "cuda": torch.version.cuda, "results": {}}
    print(f"{info['gpu']} ({info['capability']}), torch {info['torch']}, CUDA {info['cuda']}")
    precisions = {"fp16": torch.float16}
    if major >= 8:
        precisions["bf16"] = torch.bfloat16
    for prec, dtype in precisions.items():
        for backend in ("auto", "flash", "efficient", "cudnn", "math"):
            per_shape = {name: check(backend, dtype, shape) for name, shape in SHAPES.items()}
            ok = all(r["ok"] for r in per_shape.values())
            why = next((r.get("why") for r in per_shape.values() if not r["ok"]), None)
            info["results"][f"{prec}/{backend}"] = {"ok": ok, "shapes": per_shape}
            print(f"  {prec:4s} {backend:9s} {'OK' if ok else 'FAILS'}" + (f"  ({why})" if why else ""))
    print("  SFC cross-attention with a learnable bias (sfc_attn=sdpa; flash cannot take a bias):")
    for prec, dtype in precisions.items():
        for backend in ("auto", "efficient", "cudnn", "math"):
            per_shape = {name: check_sfc(backend, dtype, shape) for name, shape in SFC_SHAPES.items()}
            ok = all(r["ok"] for r in per_shape.values())
            why = next((r.get("why") for r in per_shape.values() if not r["ok"]), None)
            info["results"][f"sfc/{prec}/{backend}"] = {"ok": ok, "shapes": per_shape}
            print(f"  sfc {prec:4s} {backend:9s} {'OK' if ok else 'FAILS'}" + (f"  ({why})" if why else ""))
    if a.json:
        with open(a.json, "w") as f:
            json.dump(info, f, indent=2)


if __name__ == "__main__":
    main()
