#!/usr/bin/env python3
"""Capacity ceiling of the tokenizer -> de-tokenizer pair, with the body removed.

The front-end test (138.7 dB) applies an identity mask straight to the STFT, so it never passes
through the SFC tokenizer and decoder. Here the encoder is given the answer as well: mixture AND
true vocals spectra (an "oracle" input), the body is the identity, and the decoder must output the
complex vocals mask, applied to the mixture as in DR-RoFormer. Whatever SDR this pair cannot reach
even with the answer in hand is an upper bound on every model built on it.

Pairs compared (each at the widths actually used):
  sfc       SFCEncoder (60 queries, sfc_dim) -> tokens [K, T, D] -> SFCDecoder         (DR-RoFormer)
  bandsplit mel band-split (Linear per band) -> tokens [K, T, D] -> per-band MLP heads (Mel-RoFormer / B1)
SDR is reported overall and per frequency region (error energy per region of the STFT), because the
risk named in DESIGN.md §4.6 is detail in the wide high mel bands.

  python tools/bottleneck_test.py --synthetic --steps 1500                 # quick, CPU/MPS
  python tools/bottleneck_test.py --data_path /kaggle/input/vocals2stem/train --steps 3000 --device cuda
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import random
import sys
import time

import numpy as np
import torch

PROJECT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT)
from dr_roformer.bands import mel_band_ranges  # noqa: E402
from dr_roformer.tokenizers import BandMaskHeads, BandSplitEncoder, SFCDecoder, SFCEncoder  # noqa: E402

SR, N_FFT, HOP = 44100, 2048, 441
REGIONS = {"0-1k": (0, 1000), "1-4k": (1000, 4000), "4-11k": (4000, 11000), "11-22k": (11000, 22051)}

CONFIGS = {   # name: (kind, sfc_dim, token dim D)
    "sfc_S": ("sfc", 48, 128),             # DR-RoFormer-S
    "sfc_M": ("sfc", 64, 256),             # DR-RoFormer-M
    "sfc_wide": ("sfc", 128, 256),         # candidate fix if the SFC ceiling is low
    "bandsplit_B1S": ("bandsplit", 0, 128),   # ablation B1 at S width
    "bandsplit_melS": ("bandsplit", 0, 192),  # Mel-RoFormer-S token width
    "bandsplit_melM": ("bandsplit", 0, 384),  # Mel-RoFormer-M token width
}


class Pair(torch.nn.Module):
    def __init__(self, kind, sfc_dim, D, C=2):
        super().__init__()
        ranges = mel_band_ranges(60, SR, N_FFT)
        F = N_FFT // 2 + 1
        in_ch, out_ch = 2 * 2 * C, 2 * C                  # oracle input: mixture + vocals (re, im)
        if kind == "sfc":
            self.enc = SFCEncoder(in_ch, ranges, F, sfc_dim, 4, D, 32)
            self.dec = SFCDecoder(D, ranges, F, out_ch, sfc_dim, 4, 32)
        else:
            self.enc = BandSplitEncoder(ranges, in_ch, D)
            self.dec = BandMaskHeads(ranges, D, out_ch, F, 4)
        self.C = C

    def forward(self, X, V):                               # complex [B, C, F, T] each
        B, C, F, T = X.shape
        s = 1.0 / math.sqrt(N_FFT)
        feats = torch.cat([torch.view_as_real(X), torch.view_as_real(V)], dim=1)   # [B, 2C, F, T, 2]
        xin = feats.permute(0, 1, 4, 2, 3).reshape(B, 4 * C, F, T) * s
        m = self.dec(self.enc(xin)).float()               # [B, 2C, F, T]
        M = torch.view_as_complex(m.reshape(B, C, 2, F, T).permute(0, 1, 3, 4, 2).contiguous())
        return M * X


def stft(x):                                               # [B, C, L] -> [B, C, F, T]
    B, C, L = x.shape
    X = torch.stft(x.reshape(B * C, L), N_FFT, HOP, N_FFT, window=torch.hann_window(N_FFT, device=x.device),
                   return_complex=True)
    return X.reshape(B, C, *X.shape[-2:])


# ---------------------------------------------------------------------------------------------
def synthetic_pair(L, rng):
    """Stress case for in-band detail: harmonic 'voice' up to 16 kHz with vibrato + sibilant bursts,
    over interleaved harmonic instruments, noise and clicks."""
    t = np.arange(L) / SR
    f0 = rng.uniform(110, 400)
    vib = 1 + 0.012 * np.sin(2 * np.pi * rng.uniform(4.5, 6.5) * t + rng.uniform(0, 6))
    phase = 2 * np.pi * np.cumsum(f0 * vib) / SR
    nh = int(16000 / f0)
    env = rng.uniform(0.3, 1.0, size=6)
    voc = sum((env[min(k * 6 // nh, 5)] / k ** 0.8) * np.sin(k * phase + rng.uniform(0, 6)) for k in range(1, nh + 1))
    voc *= (np.sin(2 * np.pi * rng.uniform(0.3, 0.8) * t + rng.uniform(0, 6)) > -0.4)      # phrases / gaps
    noise = rng.standard_normal(L)
    sib = np.fft.irfft(np.fft.rfft(noise) * ((np.fft.rfftfreq(L, 1 / SR) > 4500) & (np.fft.rfftfreq(L, 1 / SR) < 12000)), L)
    sib *= (np.sin(2 * np.pi * 1.3 * t + rng.uniform(0, 6)) > 0.85) * 3
    voc = voc / (np.abs(voc).max() + 1e-6) * 0.3 + 0.05 * sib
    acc = np.zeros(L)
    for _ in range(3):
        g0 = rng.uniform(55, 700)
        ph = 2 * np.pi * g0 * t + rng.uniform(0, 6)
        acc += sum(np.sin(k * ph) / k for k in range(1, int(10000 / g0) + 1)) * rng.uniform(0.1, 0.3)
    acc += 0.03 * rng.standard_normal(L)
    clicks = np.zeros(L); clicks[rng.integers(0, L, 8)] = 1.0
    acc += np.convolve(clicks, np.exp(-np.arange(2000) / 200) * rng.standard_normal(2000), "same") * 0.3
    pan = rng.uniform(0.6, 1.0)
    v = np.stack([voc, pan * voc]); a = np.stack([acc * pan, acc])
    return v.astype(np.float32), (v + a).astype(np.float32)


def real_songs(data_path):
    songs = []
    for p in data_path:
        for d in sorted(glob.glob(os.path.join(p, "*"))):
            fs = {s: next(iter(glob.glob(os.path.join(d, f"{s}.*"))), None) for s in ("vocals", "other")}
            if all(fs.values()):
                songs.append(fs)
    if not songs:
        raise SystemExit("no <song>/{vocals,other}.* folders found")
    return songs


def cache_excerpts(songs, seconds=30.0, seed=0):
    """One excerpt per song (vocals, other as int16 in RAM), read once: random seeks into FLAC files
    on network storage (Kaggle inputs) made per-step reading take > 1 h for 1500 steps."""
    import soundfile as sf
    rng = np.random.default_rng(seed)
    E = int(seconds * SR)
    cache, t0 = [], time.time()
    for i, s in enumerate(songs):
        n = sf.info(s["vocals"]).frames
        best = None
        for _ in range(3):                                 # prefer an excerpt with audible vocals
            st = int(rng.integers(0, max(1, n - E)))
            v = sf.read(s["vocals"], start=st, frames=E, dtype="int16", always_2d=True)[0][:, :2]
            if best is None or np.abs(v).mean() > np.abs(best[0]).mean():
                best = (v, st)
            if np.abs(v).mean() > 0.01 * 32767:
                break
        v, st = best
        o = sf.read(s["other"], start=st, frames=len(v), dtype="int16", always_2d=True)[0][:, :2]
        m = min(len(v), len(o))
        cache.append((v[:m].T.copy(), o[:m].T.copy()))
        if (i + 1) % 50 == 0 or i + 1 == len(songs):
            print(f"  cached {i + 1}/{len(songs)} songs ({time.time() - t0:.0f} s)", flush=True)
    return cache


def real_pair(cache, L, rng):
    for _ in range(50):                                    # a chunk with audible vocals
        vi, oi = cache[rng.integers(len(cache))]
        st = int(rng.integers(0, max(1, vi.shape[1] - L)))
        v = vi[:, st:st + L].astype(np.float32) / 32768
        o = oi[:, st:st + L].astype(np.float32) / 32768
        if v.shape[1] == L and np.abs(v).mean() > 0.01:
            return v, v + o
    return v, v + o


def batch(gen, B, L, rng, device):
    vs, xs = zip(*(gen(L, rng) for _ in range(B)))
    return torch.from_numpy(np.stack(vs)).to(device), torch.from_numpy(np.stack(xs)).to(device)


def region_sdr(Vh, V):
    """SDR per frequency region from STFT error energy (whole batch), plus overall waveform-free SDR."""
    freqs = torch.arange(V.shape[-2], device=V.device) * SR / N_FFT
    out = {}
    for name, (lo, hi) in REGIONS.items():
        sel = (freqs >= lo) & (freqs < hi)
        num = V[..., sel, :].abs().pow(2).sum()
        den = (Vh - V)[..., sel, :].abs().pow(2).sum().clamp_min(1e-12)
        out[name] = float(10 * torch.log10(num / den))
    out["all"] = float(10 * torch.log10(V.abs().pow(2).sum() / (Vh - V).abs().pow(2).sum().clamp_min(1e-12)))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--synthetic", action="store_true")
    p.add_argument("--data_path", nargs="+", default=None)
    p.add_argument("--configs", nargs="+", default=list(CONFIGS))
    p.add_argument("--steps", type=int, default=1500)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--seconds", type=float, default=2.0)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--eval_batches", type=int, default=8)
    p.add_argument("--device", default="auto")
    p.add_argument("--excerpt_seconds", type=float, default=30.0, help="real data: excerpt cached per song")
    p.add_argument("--json", default=None)
    a = p.parse_args()
    dev = torch.device(a.device if a.device != "auto" else
                       ("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"))
    if a.synthetic:
        gen = synthetic_pair
    else:
        songs = real_songs(a.data_path)
        print(f"{len(songs)} songs; caching one {a.excerpt_seconds:.0f}-s excerpt each", flush=True)
        cache = cache_excerpts(songs, a.excerpt_seconds)
        gen = lambda L, rng: real_pair(cache, L, rng)  # noqa: E731
    L = int(a.seconds * SR)
    rng_eval = np.random.default_rng(1234)
    evalset = [batch(gen, a.batch, L, rng_eval, "cpu") for _ in range(a.eval_batches)]
    results = {}
    for name in a.configs:
        kind, sd, D = CONFIGS[name]
        torch.manual_seed(0)
        model = Pair(kind, sd, D).to(dev)
        opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.0)
        warm = max(1, a.steps // 20)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: min(1.0, (i + 1) / warm) *
                                                  0.5 * (1 + math.cos(math.pi * min(1.0, i / a.steps))))
        rng = np.random.default_rng(0)
        t0 = time.time()
        for step in range(a.steps):
            v, x = batch(gen, a.batch, L, rng, dev)
            X, V = stft(x), stft(v)
            loss = (model(X, V) - V).abs().mean() / (V.abs().mean() + 1e-8)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()
            if (step + 1) % 250 == 0:
                print(f"  {name}: step {step + 1}/{a.steps}, loss {loss.item():.4f}, {time.time() - t0:.0f} s", flush=True)
        model.eval()
        Vh_all, V_all = [], []
        with torch.no_grad():
            for v, x in evalset:
                X, V = stft(x.to(dev)), stft(v.to(dev))
                Vh_all.append(model(X, V).cpu()); V_all.append(V.cpu())
        r = region_sdr(torch.cat(Vh_all), torch.cat(V_all))
        r["params_M"] = sum(q.numel() for q in model.parameters()) / 1e6
        r["minutes"] = (time.time() - t0) / 60
        results[name] = r
        print(f"{name:15s} " + "  ".join(f"{k} {v:6.2f}" for k, v in r.items()), flush=True)
    if a.json:
        with open(a.json, "w") as f:
            json.dump({"args": vars(a), "results": results}, f, indent=2)


if __name__ == "__main__":
    main()
