# Band-SCNet: A Causal, Lightweight Model for High-Performance Real-Time Music Source Separation

- **File:** `yang25d_interspeech.pdf` · **arXiv:** none · **Tier:** 2
- **Year / venue:** 2025, Interspeech 2025 (Rotterdam), pp. 4973-4977
- **Authors:** Junqi Yang … Cedar Lin (NERCMS Wuhan University; OPPO)
- **Code:** none given · **License:** not stated in paper — check the repo before adapting any code
- **Relevance to our 2-stem vocal model:** low-medium — a causal 4-stem model far below offline SOTA; useful only as a source of cheap blocks (cross-band/narrow-band, compressed-attention fusion) on top of SCNet's sparse compression.

## Core idea
Make SCNet (note `2401.13276.md`) causal ("Online SCNet"), then recover quality while shrinking it. Three changes: (1) a 4096-pt STFT window / 1024 hop (about 92 ms latency, 23 ms hop) instead of the 23 ms windows of earlier real-time MSS models, so low-frequency resolution is adequate; (2) the DPRNN separation network is replaced by L groups of alternating SpatialNet-style Cross-band blocks (frequency-axis grouped convs + full-band linear) and Narrow-band blocks (per-frequency MHSA along time + time-convolutional FFN); (3) SCNet's conv fusion modules are replaced with a Compressed Self-Attention (CSA) fusion module (attention across encoder skip + decoder features).

## Pipeline slot(s)
- **Front-end:** STFT, real/imag stacked (2M x T x F). SCNet's Sparse Compression kept: frequency split low/mid/high = 17.5/39.2/43.3 %, downsampled with conv stride 1/4/16; 3/2/1 conv modules per part.
- **Sequence model:** Cross-band + Narrow-band blocks (SpatialNet [20] hyperparameters); unidirectional/causal here. Narrow-band MHSA works per frequency bin along time, so cost is cheap after compression.
- **Fusion:** CSA fusion. S_i + G_i -> three Conv2D+PReLU+LN give Q, K, V; channels compressed (C_d = ceil(C_a / F_i)); heads attend over time with (C x F) as feature; a Linear Gate (freq-axis linear + sigmoid) compensates for the compression and multiplies the attention output; then Conv2D -> GLU -> pointwise conv.
- **Output head:** 4 complex spectrograms (mapping, not mask) from the decoder; loss is RMSE on complex spectrogram.
- **Real-time changes:** causal convs, cumulative LN, unidirectional LSTM; SCNet's Fourier transforms between DPRNN layers removed (they act on the whole sequence).

## Reported results
All MUSDB18-HQ test (50 songs), museval SDR (aggregation not spelled out; "museval" suggests cSDR), **no extra training data**, 4-stem single model, 11 s segments (Tab. 1, p. 4). Training steps, GPU time, optimizer: not stated. FLOPs are for 11 s segments, reported per second; RTF on one core of an i7-13700H.

| Model | Causal | All | Vocals | Params (M) | GFLOPs/s | RTF |
|---|---|---|---|---|---|---|
| SCNet (offline) | no | 9.00 | 9.89 | 10.08 | - | - |
| SCNet-large | no | 9.69 | 10.86 | 42.18 | - | - |
| BS-RoFormer (values copied) | no | 9.80 | 10.66 | 72.2 x 3 | - | - |
| HS-TasNet (copied) | yes | 4.65 | 5.13 | 42 | - | - |
| Wave-U-Net (Kim & Kang, copied) | yes | 6.47 | 6.91 | 5.7 | - | - |
| Online SCNet | yes | 7.09 | 8.53 | 4.36 | 12.25 | 0.428 |
| **Band-SCNet** | yes | **7.79** | **8.74** | **2.59** | 17.59 | 0.478 |

Ablation (Tab. 2, p. 4): SCNet 9.00 / vocals 9.89 -> Online SCNet 7.09 / 8.53 (causality costs -1.9 dB overall, -1.36 vocals; drums and bass suffer most) -> +CNB (cross/narrow-band instead of DPRNN) 7.51 / 8.51, params 2.64M, 17.7 GFLOPs/s -> +CSA fusion 7.79 / 8.74, params 2.59M, 17.59 GFLOPs/s.

## Evidence quality
Moderate-weak. Ablation is clean and sequential (same recipe), so the two block swaps are credibly isolated, but: single seed, no variance; vocals gain from CNB is -0.02 dB (no gain), CSA +0.23 dB; the larger gains are on drums/bass. Offline and other real-time rows are copied from papers, not retrained (not matched). Training recipe not described beyond "following SCNet": remixing and scaling augmentation only, 11 s segments. Not usable as evidence about offline vocal quality.

## Transferable idea(s) for a vocal/instrumental model
- **Cross-band + narrow-band blocks after SCNet-style sparse compression** as a cheap alternative sequence model: the frequency axis is already shortened (F_3 small), so frequency-conv/linear and per-bin time attention are inexpensive. Vocals show no gain from this swap in the causal setting, so treat as a cost lever, not a quality lever (my reading).
- **CSA fusion** (cross-attention-like merge of skip and decoder features with a frequency-axis linear gate) as an upgrade to U-Net skip fusion: +0.23 dB vocals for fewer params. Weak evidence, cheap to ablate.
- Params fall from 4.36M to 2.59M while quality rises, which suggests DPRNN/LSTM bottlenecks are parameter-heavy compared to conv/attention blocks.
- Claim that long STFT windows (92 ms vs 23 ms) matter for low frequencies is consistent with HS-TasNet's results (`2402.17701.md`) but is not isolated here.

## Cost on a T4 (16 GB, sm_75, fp16 + GradScaler, no bf16, no FlashAttention-2)
- Tiny: 2.59M params, 17.6 GFLOPs per second of audio (as reported). Estimate: trains easily on a T4 even at large batch; memory is dominated by STFT activations at 4096-pt, not params.
- No custom kernels; plain SDPA MHSA, grouped convs, GLU. Complex spectrogram is handled as stacked real/imag (no complex dtype). Norm choices: LN, cLN, GN; fp16 stability not discussed.
- Per-frequency MHSA over T (reshaping F into batch) is memory-heavy for long T if F is not compressed (estimate); here F_3 is small.

## Red flags and open questions
- Causal 4-stem only; zero evidence on offline/bidirectional vocals quality; vocals 8.74 vs offline SCNet 9.89.
- Training budget, optimizer, steps not stated; no code link; no seeds.
- Comparison rows (HS-TasNet 5.13, Wave-U-Net 6.91) come from different latency regimes (23 ms vs 92 ms), so Band-SCNet "beats" them partly by relaxing latency.
- The fixed 17.5/39.2/43.3 % split is inherited from SCNet; no band-allocation ablation.

## Implementation details worth keeping
STFT 4096 window / 1024 hop, 44.1 kHz; feature dims C = {4, 32, 64, 128}; Separation: SpatialNet hyperparameters, F-GConv1d kernel 3, T-GConv1d kernel 5, 8 groups, 4 heads, C' = 8, C'' = 256; CSA: H = 4, C_a = 1024, linear-gate Conv2D kernel 2 stride 2 (only the optional first Conv2D used); L (number of groups) not stated in text. 11 s segments, remix + scaling augmentation, complex RMSE loss.
