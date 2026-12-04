# Reference numbers (published baselines and their conditions)

Compiled from the Tier-1 notes. Use this to judge **baseline strength** in other papers: when a paper reports a baseline, compare it with the row below that has the same conditions. Every row cites the note it comes from; those notes cite page and table.

Metric reminders:
- **cSDR** = museval / BSS-Eval v4 SDR per 1 s frame, median over frames, then **median over tracks** (SiSEC18). Most MUSDB18-HQ papers.
- **uSDR / global SDR** = whole-track SDR, **mean over tracks** (MDX21 / SDX23). MSST's validation "SDR" is this kind of whole-signal power ratio (`notes/2607.23395.md`).
- cSDR and uSDR are not interchangeable. Neither is comparable to SI-SDR(i) or SDRi.
- MSST **fullness / bleedless**: no formula in the MSST paper; must be read from the MSST code before reporting (`notes/2607.23395.md`).

## MUSDB18-HQ test (50 tracks), cSDR, vocals

| Model | Vocals | 4-stem avg | Params | Scope | Training data | Compute / recipe | Source |
|---|---|---|---|---|---|---|---|
| BS-RoFormer L=6 (OA) | **10.66** | 9.80 | 72.2M | dedicated per-stem | MUSDB18-HQ train only | 16×V100 ~1 week/stem, eff. batch 64, 8 s chunks | `2309.02612.md` |
| BS-RoFormer L=6 (TC) | 10.68 | 9.76 | 72.2M | dedicated | MUSDB only | same | `2309.02612.md` |
| BS-RoFormer L=6, as re-reported in the Mel-RoFormer paper | 10.78 | 9.92 | 72.2M | dedicated | MUSDB only | 16×V100, eff. batch 96 (every stem +0.12 dB vs BS-RoFormer's own Tab. 2, unexplained) | `2310.01809.md` |
| BS-RoFormer L=9 (trained by the Mel-RoFormer authors) | 11.02 | 10.02 | 82.8M | dedicated | MUSDB only | 16×V100, eff. batch 96, OA inference | `2310.01809.md` |
| Mel-Band RoFormer L=6 | 11.21 | – | 84.2M | dedicated | MUSDB only | 16×V100, eff. batch 96 | `2310.01809.md` |
| Mel-Band RoFormer L=9 | 11.60 | – (bass not reported) | 94.8M | dedicated | MUSDB only | same | `2310.01809.md` |
| BS-RoFormer L=6, retrained by the MIMO authors (`BS-R(rep)`) | **11.40** | – | 72.2M | dedicated | MUSDB only | 1M steps, batch 96, 8 s, bf16 — the strongest MUSDB-only L=6 reproduction in the set | `2609.07226.md` |
| MIMO BS-RoFormer (3 weight-shared passes + stem discriminator) | 11.62 | – | 71.4M (+1.0M disc.) | dedicated | MUSDB only | same recipe; 3× Transformer compute | `2609.07226.md` |
| BS-RoFormer L=12, vocals-only, MUSDB only (matched pair from the Mel-RoFormer vocals+melody paper) | 11.49 | – | – | dedicated vocals | MUSDB only | ~7.7k A100-hours (per the paper) | `2409.04702.md` |
| Mel-Band RoFormer L=12, vocals-only, MUSDB only (same matched pair) | **12.08** | – | ≈ +12% params vs BS | dedicated vocals | MUSDB only | same | `2409.04702.md` |
| BS-RoFormer / Mel-RoFormer L=12, vocals-only, all data | 12.82 / **13.29** | – | – | dedicated vocals | MUSDB + MoisesDB + 1,433 in-house songs | same | `2409.04702.md` |
| BSMamba2 (bidirectional Mamba2 replaces RoPE Transformer) | 11.03 (uSDR 10.70) | – | 48.1M | dedicated vocals | 86 MUSDB songs | 8 s chunks, bf16, steps not stated; authors' BS-RoFormer baseline only 10.47 | `2508.14556.md` |
| TS-BSMamba2 | 10.57 (uSDR 10.60) | 9.56 | 35.5M | one 4-stem model | MUSDB only (validation = last 15% of each training song) | 212 GMACs/s | `2409.06245.md` |
| DTTNet | 10.12 | – | ≈5M per stem | dedicated | 86 MUSDB songs | ~826k steps, 2×A40; cuts > ~14.7 kHz | `2309.08684.md` |
| TFC-TDF-UNet v3 (MDX23C) | 9.59 | – | 70M | one 4-stem model | MUSDB only | 3 days on 2×RTX 3090 | `2306.09382.md` |
| BS-RoFormer L=12 (SDX'23 system) | **12.72** | 11.99 | 93.4M | dedicated | MUSDB + 450 in-house songs | 16×A100-80GB × 4 weeks/stem, batch 128 | `2309.02612.md` |
| BSRNN | 10.01 | 8.24 | – | dedicated | MUSDB only | – | `2309.02612.md` (copied from BSRNN Tab. III) |
| BSRNN, semi-supervised | 10.47 | 8.97 | – | dedicated | + 1,750 unlabelled songs | – | same |
| SCNet | 9.89 | 9.00 | 10.08M | one 4-stem model | MUSDB only | 8×V100, 130 epochs, 11 s chunks | `2401.13276.md` |
| SCNet-large | 10.86 | 9.69 | 41.2M | one 4-stem model | MUSDB only | same, AMP | `2401.13276.md` |
| SCNet / SCNet-large + MoisesDB | 10.17 / 11.1 | 9.25 / 9.92 | 10.08M / 41.2M | 4-stem | + 235 MoisesDB songs | – | `2401.13276.md` |
| Moises-Light | 10.92 | – | ≈5M per stem | dedicated per-stem | 86 MUSDB songs (14 val) | 9 s chunks; MACs not stated | `2510.06785.md` |
| Moises-Light + MoisesDB | 11.10 | – | ≈5M per stem | dedicated | + 235 MoisesDB songs | same | `2510.06785.md` |
| DTTNet (reproduced by the Moises-Light authors) | 10.01 | – | ≈5M | dedicated | MUSDB only | – | `2510.06785.md` |
| HTDemucs | 7.93 | 7.52 | – | 4-stem | MUSDB only | – | `2401.13276.md` (copied from HTDemucs Tab. 1) |
| Sparse HT Demucs, fine-tuned | 9.37 | 9.20 | – | 4-stem + per-source fine-tune | + 800 songs | – | `2309.02612.md`, `2401.13276.md` |
| SubRoFormer-B single-stem | 12.63 (aggregation ambiguous: may not be museval cSDR) | 10.63 | 97.2M | dedicated | MUSDB only, audio resampled to 48 kHz | 6×RTX 5090, 1M updates, 2 s crops | `2611.08130.md` |
| SubRoFormer-S single-stem | 11.34 | 9.82 | 22.5M | dedicated | MUSDB only | 1×RTX 4090, 1M updates | `2611.08130.md` |
| SubRoFormer-B multi-stem + 500 internal songs | 12.69 | 11.59 | 97.2M | one 4-stem model | + 500 songs | 8×4090, 1.4M updates | `2611.08130.md` |
| SFC-CA Locoformer M | 9.94 (uSDR 10.18) | 9.95 | 16.0M | one 4-stem model | 86 MUSDB songs | 99k steps, batch 32, 6 s, bf16 | `2602.08671.md` |
| BS-Locoformer M (authors' matched baseline for SFC) | 9.44 (uSDR 9.59) | 9.42 | 55.5M | 4-stem | 86 MUSDB songs | same | `2602.08671.md` |
| ResUNet (Kong et al.) | 8.98 | 6.73 | – | – | **MUSDB18 (not HQ)** | – | `2309.02612.md` |

**Reproductions that fell short of the published numbers** (signals of weak baselines):
- SubRoformer's in-house BS-RoFormer L6* = 10.18 and Mel-RoFormer L6* = 10.08 vocals, vs published 10.66–10.78 / 11.21 (`2611.08130.md`).
- Dynamic Band Splitting's 4-stem MSST baselines: BS-RoFormer 5.14 and Mel-RoFormer 9.20 vocals (mean over tracks), vs published 10.66 / 11.21 (`2610.14993.md`).
- The Mel-RoFormer paper's HDemucs row (vocals 8.04) is the non-HQ MUSDB18 number although labelled HQ (`2310.01809.md`).
- TF-MoE's down-scaled BSRNN (speech): 13.9 dB vs 17.38 SDRi in TIGER's table (`2606.29575.md`).

## Other evaluation sets

| Model | Vocals | Metric | Set | Source |
|---|---|---|---|---|
| BS-RoFormer L=12 (SAMI-ByteDance, 1st place) | 11.36 | global SDR (uSDR-style, mean over songs) | SDX'23 leaderboard C hidden set | `2309.02612.md` |
| ZFTurbo (2nd) / kimberley_jensen (3rd) / kuielab (4th) | 10.51 / 10.40 / 10.01 | same | same | `2309.02612.md` |
| Community Mel-Band RoFormer vocal checkpoint (KimberleyJensen), 8 s inference | 12.12 full-song SDR (median over tracks); fullness 18.50, bleedless 41.00 | full-song SDR, median; MSST fullness/bleedless | MUSDB18-HQ test; **teacher training data unknown** | `2510.25745.md` |
| Same model, windowed-sink-attention student | 11.17; fullness 18.85, bleedless 30.14 | same | same | `2510.25745.md` |
| MSST-trained BS-RoFormer vocals / Mel-RoFormer vocals | 12.33 / 11.30 (Tab. 3) and 11.24 / 11.23 (Tab. 4) | MSST SDR; set not stated | unknown | `2607.23395.md` |

## Data notes
- MoisesDB licence: **non-commercial research use only** (`2307.15913.md`). This affects sharing trained weights (e.g. with MVSep): flag to the user.
- SDX'23's label-noise / bleeding test sets were built from MoisesDB songs (`2308.06979.md`): never mix SDXDB23 evaluation with MoisesDB training.
- MDX'21 global SDR: 10·log10((Σ‖s‖²+ε)/(Σ‖s−ŝ‖²+ε)), ε = 1e-7, mean over songs; breaks on silent targets (`2108.13559.md`).

## Notes on comparability
- The published BS-/Mel-RoFormer numbers rest on very large compute (≥ 16 V100 × ~1 week per stem even without extra data). Our matched baseline will not reach them; compare only against our own matched baseline.
- "One 4-stem model" vs "dedicated vocals model" matters: dedicated models usually score higher on vocals.
- MUSDB18 (non-HQ) numbers are not comparable with MUSDB18-HQ numbers.
- Speech papers report SI-SDRi / SDRi on 8-16 kHz data; never compare them with music cSDR.
