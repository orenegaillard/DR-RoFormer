#!/usr/bin/env python3
"""Per-song evaluation of vocals / instrumental estimates, and paired comparison of two systems.

  python tools/evaluate.py --ref_dir data/test_musdb --est_dir out/dr --name dr \
         [--est_dir_b out/baseline --name_b baseline] --out results/test_dr_vs_base.json [--workers 8]

ref_dir: <song>/{mixture,vocals,other}.(wav|flac)   (tools/prepare_data.py layout)
est_dir: per song, a vocals estimate found as <song>/vocals.*, <song>_vocals.* or <song>/*vocals*;
         the instrumental estimate is <song>/other.* / *instrumental* if present, else mixture - vocals.

Metrics per song and stem (vocals, instrumental):
  csdr      museval BSS-Eval v4 SDR, 1 s frames, median over frames (needs `pip install museval`;
            skipped otherwise). Aggregated over songs by the median = the SiSEC18 / paper convention.
  usdr      whole-track SDR = 10 log10(sum s^2 / sum (s - s_hat)^2) (MSST validation, MDX'21 global SDR)
  si_sdr    scale-invariant SDR (Le Roux et al.)
  fullness, bleedless   MSST utils/metrics.py bleed_full formula (mel 4096/1024/512, dB, top_db 80)
  hf_usdr   whole-track SDR on the STFT bins at or above 8 kHz only (n_fft 4096, hop 1024, Hann; energy ratio
            in the STFT domain): how well the high band ("air", sibilance, cymbals) is separated
  leak_db   vocals only: estimate energy over mixture energy in vocal-absent 1 s segments
            (reference vocal energy < -40 dB re mixture), dB; lower = less bleed (MIMO 2609.07226 LPR idea)
Paired comparison (if --est_dir_b): per-song differences A - B, median, mean, bootstrap 95 % CI of the
median (10,000 resamples), and the number of songs where A wins.
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
import soundfile as sf
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dr_roformer.bands import mel_filterbank  # noqa: E402

SR = 44100
_MEL = None


def load(path):
    x, sr = sf.read(path, dtype="float32", always_2d=True)
    assert sr == SR, f"{path}: {sr} Hz"
    return x.T                                   # [C, L]


def find(d, song, stem):
    e = glob.escape(song)                                  # song names may contain [ ] (glob patterns)
    for pat in (f"{e}/{stem}.*", f"{e}_{stem}.*", f"{e}/*{stem}*"):
        hits = sorted(glob.glob(os.path.join(glob.escape(d), pat)))
        if hits:
            return hits[0]
    return None


def usdr(ref, est):
    return float(10 * np.log10((np.sum(ref ** 2) + 1e-8) / (np.sum((ref - est) ** 2) + 1e-8)))


def si_sdr(ref, est):
    r, e = ref.reshape(-1), est.reshape(-1)
    a = np.dot(e, r) / (np.dot(r, r) + 1e-8)
    return float(10 * np.log10((np.sum((a * r) ** 2) + 1e-8) / (np.sum((a * r - e) ** 2) + 1e-8)))


def bleed_full(ref, est):
    global _MEL
    if _MEL is None:
        _MEL = mel_filterbank(SR, 4096, 512)
    win = torch.hann_window(4096)

    def mel_db(x):
        S = torch.stft(torch.from_numpy(x), 4096, 1024, window=win, return_complex=True, pad_mode="constant").abs()
        db = 20 * torch.log10(torch.matmul(_MEL, S).clamp_min(1e-10))
        return torch.maximum(db, db.max() - 80)
    d = mel_db(est) - mel_db(ref)
    pos, neg = d[d > 0], d[d < 0]
    bleedless = 100 / (1 + (pos.mean().item() if pos.numel() else 0.0))
    fullness = 100 / (1 + (-neg.mean().item() if neg.numel() else 0.0))
    return float(fullness), float(bleedless)


def hf_usdr(ref, est, cutoff_hz=8000.0):
    win = torch.hann_window(4096)
    k0 = int(np.ceil(cutoff_hz * 4096 / SR))

    def hf(x):
        return torch.stft(torch.from_numpy(np.ascontiguousarray(x)), 4096, 1024, window=win,
                          return_complex=True, pad_mode="constant")[:, k0:]
    R, E = hf(ref), hf(est)
    num = float((R.abs() ** 2).sum()) + 1e-8
    den = float(((R - E).abs() ** 2).sum()) + 1e-8
    return float(10 * np.log10(num / den))


def leak_db(ref_v, est_v, mix, thresh_db=-40.0):
    n = mix.shape[-1] // SR
    e_est, e_mix = 0.0, 0.0
    for i in range(n):
        sl = slice(i * SR, (i + 1) * SR)
        em = np.sum(mix[:, sl] ** 2) + 1e-12
        if 10 * np.log10(np.sum(ref_v[:, sl] ** 2) / em + 1e-12) < thresh_db:
            e_est += np.sum(est_v[:, sl] ** 2)
            e_mix += em
    return float(10 * np.log10(e_est / e_mix + 1e-12)) if e_mix > 0 else None


def csdr(refs, ests):
    try:
        import museval
    except ImportError:
        return None
    try:
        sdr, _, _, _ = museval.evaluate(np.stack([r.T for r in refs]), np.stack([e.T for e in ests]), win=SR, hop=SR)
    except Exception as e:                      # keep the other metrics if museval fails on one song
        print(f"WARNING: museval failed ({type(e).__name__}: {e}); csdr skipped for this song", flush=True)
        return None
    return [float(np.nanmedian(s)) for s in sdr]


def _eval_song(ref_dir, est_dir, song):
    torch.set_num_threads(1)
    mix = load(find(ref_dir, song, "mixture"))
    rv, ri = load(find(ref_dir, song, "vocals")), load(find(ref_dir, song, "other"))
    pv = find(est_dir, song, "vocals")
    if pv is None:
        print(f"skip {song}: no vocals estimate in {est_dir}")
        return song, None
    ev = load(pv)[:, :mix.shape[1]]
    pi = find(est_dir, song, "other") or find(est_dir, song, "instrumental")
    ei = load(pi)[:, :mix.shape[1]] if pi else mix[:, :ev.shape[1]] - ev
    L = min(mix.shape[1], ev.shape[1], ei.shape[1])
    mix, rv, ri, ev, ei = mix[:, :L], rv[:, :L], ri[:, :L], ev[:, :L], ei[:, :L]
    res = {}
    cs = csdr([rv, ri], [ev, ei])
    for k, (name, (ref, est)) in enumerate((("vocals", (rv, ev)), ("instrumental", (ri, ei)))):
        f, b = bleed_full(ref, est)
        res[name] = {"usdr": usdr(ref, est), "si_sdr": si_sdr(ref, est), "fullness": f, "bleedless": b,
                     "hf_usdr": hf_usdr(ref, est), "csdr": cs[k] if cs else None}
    res["vocals"]["leak_db"] = leak_db(rv, ev, mix)
    print(song, json.dumps({s: {m: (round(v, 2) if isinstance(v, float) else v) for m, v in d.items()}
                            for s, d in res.items()}), flush=True)
    return song, res


def evaluate(ref_dir, est_dir, workers=1):
    """Per-song metrics. workers > 1 scores songs in parallel processes (same numbers, faster)."""
    songs = [os.path.basename(d) for d in sorted(glob.glob(os.path.join(glob.escape(ref_dir), "*"))) if os.path.isdir(d)]
    if workers > 1:
        import multiprocessing as mp
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn")) as ex:
            results = list(ex.map(_eval_song, [ref_dir] * len(songs), [est_dir] * len(songs), songs))
    else:
        results = [_eval_song(ref_dir, est_dir, s) for s in songs]
    return {song: res for song, res in results if res is not None}


def aggregate(per_song):
    agg = {}
    for stem in ("vocals", "instrumental"):
        for m in ("csdr", "usdr", "si_sdr", "fullness", "bleedless", "hf_usdr", "leak_db"):
            vals = [v[stem].get(m) for v in per_song.values() if v[stem].get(m) is not None]
            if vals:
                agg[f"{stem}/{m}"] = {"median": float(np.median(vals)), "mean": float(np.mean(vals)), "n": len(vals)}
    return agg


def paired(a, b, seed=0):
    rng = np.random.default_rng(seed)
    res = {}
    songs = sorted(set(a) & set(b))
    for stem in ("vocals", "instrumental"):
        for m in ("csdr", "usdr", "si_sdr", "fullness", "bleedless", "hf_usdr", "leak_db"):
            d = [a[s][stem][m] - b[s][stem][m] for s in songs
                 if a[s][stem].get(m) is not None and b[s][stem].get(m) is not None]
            if not d:
                continue
            d = np.array(d)
            boots = np.median(rng.choice(d, size=(10000, len(d)), replace=True), axis=1)
            better = (d < 0) if m == "leak_db" else (d > 0)
            res[f"{stem}/{m}"] = {"median_diff": float(np.median(d)), "mean_diff": float(d.mean()),
                                  "ci95_median": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
                                  "a_wins": int(better.sum()), "n": int(len(d))}
    return res


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ref_dir", required=True)
    p.add_argument("--est_dir", required=True)
    p.add_argument("--name", default="A")
    p.add_argument("--est_dir_b", default=None)
    p.add_argument("--name_b", default="B")
    p.add_argument("--out", required=True)
    p.add_argument("--workers", type=int, default=1, help="songs scored in parallel (e.g. the number of CPU cores)")
    a = p.parse_args()
    res = {a.name: {"per_song": evaluate(a.ref_dir, a.est_dir, a.workers)}}
    res[a.name]["aggregate"] = aggregate(res[a.name]["per_song"])
    if a.est_dir_b:
        res[a.name_b] = {"per_song": evaluate(a.ref_dir, a.est_dir_b, a.workers)}
        res[a.name_b]["aggregate"] = aggregate(res[a.name_b]["per_song"])
        res[f"{a.name}_minus_{a.name_b}"] = paired(res[a.name]["per_song"], res[a.name_b]["per_song"])
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)
    for name in [a.name] + ([a.name_b] if a.est_dir_b else []):
        for k, v in res[name]["aggregate"].items():
            print(f"{name} {k}: median {v['median']:.2f} mean {v['mean']:.2f} (n={v['n']})")
    if a.est_dir_b:
        for k, v in res[f"{a.name}_minus_{a.name_b}"].items():
            print(f"{a.name}-{a.name_b} {k}: median diff {v['median_diff']:+.3f} CI95 [{v['ci95_median'][0]:+.3f}, "
                  f"{v['ci95_median'][1]:+.3f}] wins {v['a_wins']}/{v['n']}")


if __name__ == "__main__":
    main()
