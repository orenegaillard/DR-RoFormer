# DESIGN: a 2-stem vocals / instrumental separator

> Written before the model was implemented and trained. The paper (`paper/`) describes the code as it was run; where this document differs (recipe length, chunked SFC attention, fp32 residual stream, some layer widths), the code and the paper are authoritative.

_Phase 2 output, 2026-11-25. Status: **awaiting approval. No model code has been written.**_

Sources:
- Every design choice cites the note(s) behind it (`<id>` = `notes/<id>.md`) and carries an evidence rating: **strong / moderate / weak / speculative**, defined as in `LIT_SUMMARY.md`.
- Cost figures come from `tools/estimate_costs.py`, an analytical estimator (pure Python, no torch). Treat its params as ±5% and its memory as ±40%. The Phase-3 profiler will replace them with measurements.
- No claim of SOTA is made anywhere here. All "wins" below are hypotheses to be tested against our own matched baseline.

---

## 1. Summary

- **Primary design: Candidate B, "DR-RoFormer" (Dual-Rate RoFormer).** It has four parts:
  1. **Tokenizer:** an STFT front-end whose frequency axis is compressed by an input-adaptive cross-attention tokenizer (SFC-CA) with a mel-band prior.
  2. **Fine-rate path:** a short path at 100 frames/s that keeps local detail.
  3. **Deep body:** an axial RoPE Transformer on 4× time-patched tokens (25 frames/s) that carries long context cheaply.
  4. **Output:** a gated fusion back to the fine rate, then a single complex vocals mask. The instrumental is the exact residual, mixture − vocals.
- **Matched comparison:** at about 87M parameters it matches the reference Mel-Band RoFormer (D=384, L=6, about 87M) on parameters and costs about 7% fewer MACs per second of audio.
- **Core hypothesis:** at equal parameters and compute, moving about 60M parameters out of Mel-RoFormer's per-band output MLPs into a twice-as-deep, wider body that runs at a quarter of the frame rate improves vocals SDR and bleedless.
- **Containment:** every new component is a config switch, so it can be ablated back to the baseline.
- **Conservative fallback:** Candidate A, Mel-RoFormer with only the tokenizer swapped.
- **Ambitious extension:** Candidate C adds fixed band-group experts, an additive residual head, a second refinement pass and global tokens on top of B.

---

## 2. Fixed decisions shared by all candidates

| Decision | Choice | Evidence |
|---|---|---|
| Representation | STFT, n_fft 2048, Hann 2048, hop 441 (100 frames/s), F = 1025 bins, computed in fp32. Stereo as 4 real channels (re/im × L/R). | **strong**: near-perfect reconstruction (138.6 dB vs 26.8 dB for SubRoformer's subband bank, `2611.08130`); all top models use it (`2309.02612`, `2409.04702`); codec / VAE latents capped below current vocal SDRs (`2511.20470`, `2509.11717`, `2608.30913`). |
| Band prior | 60 overlapping mel bands (librosa Slaney mel, binarised, DC and Nyquist bins forced into the first and last band as in MSST's implementation), 1,979 bin slots (1.93× overlap). | **moderate-strong**: Mel > BS-RoFormer by 0.4-0.6 dB vocals in 4 matched pairs (`2310.01809`, `2409.04702`); overlapping psychoacoustic layouts best in BandIt (`2309.02539`). DC coverage: `2310.01809`. |
| Output | One complex ratio mask for vocals (unbounded, per channel), V̂ = M ⊙ X in fp32. **Instrumental = mixture − vocals** in the time domain, so V̂ + Î = X exactly. | Unbounded cIRM: **strong** (a bounded magnitude mask cannot exceed about 10 dB vocals even with an oracle; 20% of vocal bins need \|M\| > 1, `2109.05418`). Residual instrumental: **moderate** (single-pass output formats within 0.05 dB on vocals and two heads cost accompaniment SDR, `2609.07226`; subtraction stem won at SDX'23, `2309.02612`; instrumental SDR tracks vocals SDR, `2305.07489`). MUSDB18-HQ and MoisesDB mixtures are sums of stems (`2307.15913`), so exact consistency matches the data. |
| Loss | L1(waveform) + Σ over 5 resolutions of L1(complex STFT), windows 4096…256, hop 147, equal weights. This is MSST's RoFormer loss. Computed on vocals; the instrumental loss is identical under exact consistency. | **moderate** (`2309.02612`, `2409.04702`, `2611.08130`; the multi-resolution term was the largest vocals gain in `2510.06785`). |
| Positional encoding | RoPE on the time axis and on the band index. | **moderate**: absolute PE failed in BS-RoFormer (`2309.02612`). |
| FFN | SwiGLU, hidden = 8D/3 (parameter-matched to a 4× GELU MLP). | **moderate-weak**: +0.33 dB vocals (`2611.08130`, ablation A6), +0.6 dB in speech (`2408.03440`). |
| Normalisation | RMSNorm only (statistics in fp32); **no BatchNorm or other batch-statistics layer**, so gradient accumulation is exactly equivalent across micro-batch sizes on T4 and G4. | engineering (brief requirement) |
| Input scaling | Divide the mixture by its std (fp32, per example) before the STFT; rescale outputs. Same for the baseline. | **weak**: peak normalisation credited for part of MIMO's strong baseline (`2609.07226`); MSST offers mixture-statistic normalisation (`2607.23395`). Main purpose: fp16 range. |
| Precision | Autocast fp16 + GradScaler on T4, bf16 on G4. Kept in fp32: STFT/iSTFT, input scaling, RMSNorm statistics, the SFC attention bias, mask multiply, loss. fp32 master weights and fp32 checkpoints. | BS-/Mel-RoFormer trained in fp16 with fp32 STFT (`2309.02612`, `2409.04702`). Overflow risk points named in `2309.02612` (RMSNorm on raw STFT), `2602.08671` (bias), `2610.07047` (\|X\|² > fp16 max). |
| Attention kernel | `torch.nn.functional.scaled_dot_product_attention` with a config option for the backend (`auto` / `efficient` / `math` / `flash`). Fallback: a pure-PyTorch attention with fp32 softmax. **No FlexAttention, no Mamba/Triton, no custom CUDA in A or B.** | FlashAttention-2 is unavailable on sm_75; FlexAttention and `mamba_ssm` need fallbacks (`2510.25745`, `2508.14556`, `LIT_SUMMARY` §13). |

**Reference baseline:** the MSST Mel-Band RoFormer, as in the community vocal configs.
- Settings: D=384, L=6, 60 bands, 8 heads × 64, mask-estimator depth 2, GELU FFN, 1 stem (vocals), instrumental by subtraction.
- Size: 86.6M parameters, 180 GMAC/s at 8 s (estimate; Phase 3 measures the real model).
- Recipe: identical to the new model's, as the brief requires.
- Choice of baseline: Mel-RoFormer, not BS-RoFormer, because it is the stronger matched model (`2409.04702`).

---

## 3. Candidate A (conservative): "SFC-Mel-RoFormer"

**Change versus the baseline:** only the tokenizer and output head (plus SwiGLU).
- Mel-RoFormer's per-band RMSNorm + Linear split and its 60 per-band MLP mask heads (59.8M of 86.6M parameters, `LIT_SUMMARY` §1) are replaced by **SFC-CA**: one shared cross-attention encoder with K = 60 learnable queries over the 1,025 bins of each frame, with a learnable additive bias initialised from the mel layout, and a mirrored decoder with 1,025 learnable queries (`2602.08671`).
- The separator is unchanged: D=384, L=6 axial RoPE Transformer.

```mermaid
flowchart LR
  x[stereo wave] --> S[STFT fp32] --> E[SFC-CA encoder<br/>1025 bins to 60 tokens/frame<br/>mel-prior bias] --> T[6 x time+band RoPE layers<br/>D=384, 100 fps] --> Dd[SFC-CA decoder<br/>60 tokens to 1025 bins] --> M[complex mask x X] --> I[iSTFT] --> v[vocals]
  x --> sub((-)) ; v --> sub --> inst[instrumental = x - vocals]
```

**Shapes** (8 s chunk = 352,800 samples, batch B):
- Input: wave `[B,2,352800]` → STFT `[B,4,1025,801]`.
- Encoder: conv → `[B,64,1025,801]`; per-frame cross-attention with 4 heads → `[B,64,60,801]`; conv → tokens `[B,60,801,384]`.
- Separator: 6 × (time layer on `[B·60,801,384]` + band layer on `[B·801,60,384]`).
- Decoder: deconv → `[B,64,60,801]`; cross-attention → `[B,64,1025,801]`; deconv → mask `[B,4,1025,801]`.
- Output: vocals `[B,2,352800]`; instrumental `[B,2,352800]`.

**Cost:**
- **22.3M params, 160 GMAC/s** (baseline: 86.6M, 180).
- Memory: T4 micro-batch 4 × 8 s ≈ 9 GB; G4 batch 32 × 8 s ≈ 61 GB (estimate).
- It is matched to the baseline on separator and MACs, **not** on parameters (−74%).

**Sources:** SFC-CA (`2602.08671`); separator, mel prior and loss (`2310.01809`, `2409.04702`); SwiGLU (`2611.08130`).

**Hypothesis:** the matched +0.5 dB vocals gain of SFC-CA over band-split, seen at 5-16M parameters (`2602.08671`), holds at RoFormer width on a dedicated vocals model.

**Main risk:** the gain does not scale, since all SFC evidence comes from small 4-stem models trained for 99k steps. A param-matched comparison is impossible without changing the separator.

---

## 4. Candidate B (balanced, **primary**): "DR-RoFormer"

### 4.1 Block diagram

```mermaid
flowchart TB
  x["mixture wave [B,2,L]"] --> N["std-normalise (fp32)"] --> S["STFT 2048/441 (fp32)<br/>[B,4,1025,T]"]
  S --> E["SFC-CA encoder (mel-prior bias)<br/>→ tokens [B,60,T,256]"]
  E --> P1["FINE PRE-BLOCK @100 fps, D_f=256<br/>depthwise-conv temporal mixer (k=7) + SwiGLU<br/>time-attn layer + band-attn layer"]
  P1 -->|skip X'| G
  P1 --> PT["patch ×4 along time<br/>Linear(4·256→512)<br/>[B,60,T/4,512]"]
  PT --> BODY["BODY @25 fps, D_b=512<br/>13 × (time-attn layer + band-attn layer)<br/>RoPE, full attention, SwiGLU"]
  BODY --> UP["un-patch<br/>Linear(512→4·256)<br/>[B,60,T,256]"]
  UP --> G["GEGLU gated fusion<br/>Y' + W_o(GELU(W_g U) ⊙ W_v U), U=[X';Y']"]
  G --> P2["FINE POST-BLOCK @100 fps<br/>time-attn layer + band-attn layer"]
  P2 --> D["SFC-CA decoder<br/>1025 learnable bin queries<br/>→ mask [B,4,1025,T]"]
  D --> MUL["V = M ⊙ X (fp32)"] --> IS["iSTFT, de-normalise"] --> v["vocals [B,2,L]"]
  x --> SUB(("−")) 
  v --> SUB --> i["instrumental = x − vocals"]
```

### 4.2 Tensor shapes for one training chunk
44.1 kHz stereo, 8 s = 352,800 samples, batch B. T = 801 STFT frames; T_b = 201 body frames (T padded to 804).

| Stage | Operation | Output shape | Precision |
|---|---|---|---|
| Input | mixture | `[B, 2, 352800]` | fp32 |
| Scale | x / std(x) | `[B, 2, 352800]` | fp32 |
| STFT | n_fft 2048, hop 441, Hann, centred | complex `[B, 2, 1025, 801]` → real `[B, 4, 1025, 801]` | fp32 |
| SFC enc. 1 | Conv2D(4→64, k3) + RMSNorm | `[B, 64, 1025, 801]` | autocast |
| SFC enc. 2 | per frame: 60 learnable queries × 1025 keys, 4 heads, + bias γP (P ∈ ℝ^{4×60×1025}, init from mel bands, Eq. 14 of `2602.08671`); run in 4 time-chunks under checkpointing | `[B, 64, 60, 801]` | logits + bias in fp32 |
| SFC enc. 3 | SwiGLU FFN (residual), Conv2D(64→256, k3 over band×time) + RMSNorm | tokens `[B, 60, 801, 256]` | autocast |
| Fine pre 1 | depthwise Conv1d over time (k=7) per band + RMSNorm + SwiGLU, residual | `[B, 60, 801, 256]` | autocast |
| Fine pre 2 | time-attention layer: sequences `[B·60, 801, 256]`, 4 heads × 64, RoPE(time) + SwiGLU | `[B, 60, 801, 256]` | autocast |
| Fine pre 3 | band-attention layer: sequences `[B·801, 60, 256]`, RoPE(band) + SwiGLU | X′ `[B, 60, 801, 256]` (kept as skip) | autocast |
| Patch | pad T → 804; group 4 frames: `[B, 60, 201, 1024]`; Linear(1024→512) | `[B, 60, 201, 512]` | autocast |
| Body ×13 | time layer: `[B·60, 201, 512]`, 8 heads × 64, RoPE(time at 25 fps) + SwiGLU(1344); band layer: `[B·201, 60, 512]`, RoPE(band) + SwiGLU | `[B, 60, 201, 512]` | autocast |
| Un-patch | Linear(512→1024), reshape, crop to 801 | Y′ `[B, 60, 801, 256]` | autocast |
| Fusion | U = concat(X′, Y′) `[.., 512]`; Y′ + W_o(GELU(W_g U) ⊙ W_v U); W_g, W_v: 512→512, W_o: 512→256 | `[B, 60, 801, 256]` | autocast |
| Fine post | time layer + band layer (as in pre) | `[B, 60, 801, 256]` | autocast |
| SFC dec. 1 | Deconv2D(256→64, k3) | `[B, 64, 60, 801]` | autocast |
| SFC dec. 2 | per frame: 1025 learnable bin queries attend to the 60 tokens, bias Pᵀ; 4 time-chunks | `[B, 64, 1025, 801]` | logits + bias in fp32 |
| SFC dec. 3 | SwiGLU FFN per bin (residual), Deconv2D(64→4, k3) | mask `[B, 4, 1025, 801]` | autocast → fp32 |
| Output | V̂ = M ⊙ X (complex); iSTFT; × std | vocals `[B, 2, 352800]` | fp32 |
| Residual | Î = x − v̂ | instrumental `[B, 2, 352800]` | fp32 |

Arbitrary lengths: the model pads T to a multiple of 4 internally and crops back, so any input length works (a Phase-3 test).

### 4.3 Cost (estimates from `tools/estimate_costs.py`)

| Part | Params | GMAC / s of audio (8 s chunk) |
|---|---|---|
| SFC-CA encoder | 0.44 M | 2.9 |
| Fine pre-block | 2.15 M | 15.5 |
| Patch + un-patch | 1.05 M | 1.6 |
| Body 13 × (time + band), D=512 | 80.96 M | 126.6 |
| GEGLU fusion | 0.66 M | 3.9 |
| Fine post-block | 1.61 M | 12.3 |
| SFC-CA decoder | 0.50 M | 4.9 |
| **Total (B-M)** | **87.4 M** | **167.8** |
| Baseline Mel-RoFormer D384 L6 | 86.6 M | 179.6 (of which per-band heads: 59.8 M params, 6.0 GMAC/s) |

The body depth L_b (12-13) is the knob for matching the baseline's *measured* parameter count within ±3% in Phase 3.

### 4.4 Training memory (estimate, gradient checkpointing per layer)
- **T4 16 GB:** micro-batch 4 × 8 s, about 10-11 GB. The maximum by the estimator is 5 (11.8 GB); 4 leaves margin.
- **G4 96 GB:** batch 32 × 8 s, about 60 GB (maximum about 47); 16 × 16 s for the long-context stage.
- **Effective batch:** identical on both machines through accumulation, e.g. 32 = T4 4 × 8 steps = G4 32 × 1 (or 16 × 2). Valid because there are no batch-statistics layers.
- **Time per 8 s sample** (forward + backward + recompute, assuming 15 TFLOPS sustained on a T4 and 100 TFLOPS on a G4; to be measured): about 0.72 s on a T4 and about 0.11 s on a G4.
  - So one 32-sample step takes about 23 s on a T4 and about 3.4 s on a G4.
  - **Full-size runs therefore belong on the G4**, and the T4 runs the proxy (S) configs (§7).
  - The baseline costs about the same (0.77 / 0.115 s).

### 4.5 Components, sources and evidence

| Component | Source | Evidence | What it tests / why |
|---|---|---|---|
| STFT + 60 overlapping mel-band prior | `2310.01809`, `2409.04702` | moderate-strong | the best-controlled front-end result in the set |
| SFC-CA tokenizer and decoder (learnable queries, band-prior bias, γ=1 fixed, P learnable) | `2602.08671` | moderate (matched, but small models) | input-adaptive pooling; frees about 60M head parameters for the body |
| Fine pre/post blocks at 100 fps (conv mixer, 1 time + 1 band layer each) | `2611.08130` (pre/post design); local conv: `2408.03440` | moderate-weak | keeps the 10 ms detail that patching removes; trained time attention is mostly local (±50-100 ms, `2510.25745`) |
| ×4 temporal patching of the body | `2611.08130` (patch 4 vs 1: −0.14 dB vocals, 4× fewer body tokens) | moderate-weak (single-seed ablation) | makes a deep, wide body affordable |
| GEGLU gated fusion of the fine skip | `2611.08130` (no skip −0.43 dB; additive −0.11) | moderate-weak | — |
| Body: axial RoPE Transformer, **full** attention on both axes | `2309.02612`, `2409.04702`; global context: `2510.25745` | moderate | local-only time attention costs about 1 dB and about 11 bleedless points (`2510.25745`); at 25 fps full attention over 8-30 s is cheap (201-750 frames) |
| Parameter re-allocation: per-band heads → body | `2611.08130` Tab. III, `2602.08671`, `2610.14993` | weak-moderate (always confounded in those papers) | the core architectural bet of B |
| Vocals cIRM + residual instrumental | see §2 | strong / moderate | — |

### 4.6 Hypothesis and main risks

**Hypothesis:** with the identical recipe on our ~400 songs, B-M beats the param-matched Mel-RoFormer on vocals cSDR and on bleedless, without losing fullness, at about 7% fewer MACs.

| Risk | Why | Mitigation built into the design |
|---|---|---|
| SFC's gain does not scale, or interacts badly with patching | evidence only from 5-16M-parameter models | `tokenizer: {sfc, mel_bandsplit}` switch; ablation B1 (§8) |
| Patching blurs onsets (consonants, transients) | the 25 fps body cannot place energy at 10 ms | fine pre/post path + gated skip; ablation B2 (patch ×2) |
| The SFC full-resolution path dominates activation memory | 64 × 1025 × T tensors and the T × H × K × F attention scores | frame-wise, so run in T-chunks under checkpointing (exact); D′=64 |
| fp16 overflow | raw STFT magnitudes > 256; bias logits; GLU growth | fp32 islands (§2); input std-normalisation; optional QK-norm switch if NaNs appear |
| High-frequency detail ("air", sibilance) without per-band heads | the decoder rebuilds every bin from 60 tokens | per-bin SwiGLU FFN in the decoder; watch fullness and an HF-band SNR |
| Overfitting: an 81M-parameter body on ~400 songs | — | random cross-song remixing (no overfitting up to 1M steps in `2409.04702`); proxies check train/valid gaps |

---

## 5. Candidate C (ambitious): "DR-RoFormer-X"

**What C adds to B:**
1. **Band-group expert FFNs** in the 13 body time layers: E = 4 experts, one per contiguous group of 15 bands, chosen by band index with no router. A learned top-1 band-sequence router is a follow-up ablation. Inspired by TF-MoE's T-MoE (`2606.29575`) and SEAL's finding that most MoE gain came from stored parameters with fixed assignment (`2610.07047`). **weak** (speech, tiny models).
2. **A bounded additive residual** on the vocals estimate: V̂ = M ⊙ X + R with \|R\| ≤ α·L_local, where α = 0.5·σ(η) is learned, L_local = sqrt of the 3×3-pooled \|X\|², and R comes from a tiny zero-initialised conv branch. The instrumental stays x − v̂, so consistency is exact. This is SEAL's mixture-closed head for K=2 (`2610.07047`). **weak** (speech; tested against a bounded mask).
3. **A second, weight-shared refinement pass** (MIMO-style): pass 2 encodes [X, V̂₁] (8 input channels, pass embedding), and the per-pass loss weights are 1 and 2 (`2609.07226`). **weak-moderate** (+0.22 dB vocals over a strong baseline at 3× compute; the discriminator gave about half of it).
4. **4 global register tokens** in the body time attention: the sink idea of `2510.25745`, but trained from scratch and exempt from RoPE. **speculative.**
5. **A 16 s training chunk** on the G4 (body: 401 frames).

**Shapes:** as in B, with SFC encoder input `[B, 8, 1025, T]` on pass 2, body time sequences `[B·60, 201+4, 512]` and the expert FFN gathered by band group `[B·15, 201, 512]` per expert. The whole network runs twice.

**Cost:**
- **155M params, 316 GMAC/s** at 8 s (333 at 16 s): about 2× B.
- Memory: T4 micro-batch 2 × 8 s about 10 GB (maximum 3); G4 batch 24 × 8 s about 70 GB, or 12 × 16 s.
- About 1.35 s per 8 s sample on a T4, 0.2 s on a G4.

**Hypothesis:** at fixed per-pass compute, extra expert capacity plus one refinement pass and an additive residual improve vocals, especially bleedless and cancelled-bin detail, beyond B.

**Main risks:**
- Overfitting with ~400 songs: twice the parameters.
- 2× training and inference cost.
- All four additions rest on speech-only or confounded evidence, and stacking them makes attribution impossible without ablations.
- Chunk-dependent routing if the learned router is used (`2606.29575`).

C is not a standalone bet: it is B plus four switches, each tested on B at proxy scale first.

---

## 6. Choice of the primary design and the brief's trade-offs

**Why B is primary.**
- **Against A:**
  - A is the minimal, well-evidenced change, but it gives up about 74% of the parameters, so it cannot be param-matched.
  - It leaves Mel-RoFormer's most expensive structure untouched: all 12 layers at 100 fps × 60 bands.
  - B is the only candidate matched to the baseline on **both** parameters and MACs, so a B-vs-baseline result is the cleanest test the brief asks for.
  - A is kept as ablation B1-inverse: B without dual-rate is A.
- **Against C:**
  - C doubles compute and adds four weakly evidenced mechanisms.
  - On our budget (§4.4) the full-size run of one model already needs the G4. A 2× model halves the steps we can afford, against the clearest lesson in the set: training length and data matter (`2409.04702`, `2609.07226`).
  - C's pieces become ablations on B.

**The brief's trade-offs, one by one.**

1. **Front-end: subband waveform (SubRoformer) vs STFT band-split vs dynamic band splitting → STFT with an SFC-CA tokenizer and mel prior.**
   - SubRoformer's subband bank:
     - It is lossy: 26.8 dB vocals identity reconstruction, which costs about 0.2-0.3 dB at 12-15 dB SDR.
     - It is 48 kHz-specific and about 17× redundant.
     - Its win over STFT used an under-engineered linear-projection baseline (`2611.08130`). **weak.**
     - Near-perfect-reconstruction subband banks exist (93.7 dB at 4 bands, `2112.04685`), but there is no quality evidence at our level.
   - Dynamic band splitting:
     - Its music gains are against broken baselines (BS-RoFormer at 5.14 dB vocals).
     - Its partitions change per window, a risk for overlap-add, and its window summary depends on chunk length (`2610.14993`). **weak.**
   - SFC-CA:
     - It delivers the "input-adaptive band allocation" DBS aims for, with a soft band prior.
     - It has the only matched front-end evidence in the set (+0.5 dB, replicated, `2602.08671`).
   - Fallback: the plain mel band-split, kept as a switch.
2. **Fine-rate path + temporally patched long-context path, and fusion → yes, SubRoformer-style.**
   - Fine pre/post blocks at 100 fps, a ×4 patched body, and a GEGLU gated fusion of the fine skip (`2611.08130`, A3/A4, moderate-weak).
   - The two paths are serial (fine → coarse → fine), not parallel, as in the source. A parallel-stream variant is untested anywhere and is not proposed.
3. **Windowed attention with sinks vs full attention vs Mamba2 vs convolutional FFNs → full attention in the body; convolution for locality in the fine path.**
   - After ×4 patching the body sees 201 frames per 8 s chunk (401 at 16 s). Full attention there is cheap, and the time-attention scores are <4% of body MACs.
   - Local-only attention lost about 1 dB and about 11 bleedless points (`2510.25745`). Windowed attention buys nothing at these lengths, and it needs FlexAttention or a fallback.
   - Mamba2:
     - Its length robustness is attractive (`2508.14556`).
     - But its evidence uses a weak baseline (10.47 dB).
     - It needs `mamba_ssm` Triton kernels with no fallback in either paper.
     - Patching already removes its cost advantage at our chunk lengths.
     - Not adopted; low-priority ablation.
   - Convolution: a depthwise temporal conv mixer in the fine path (`2611.08130`; conv locality +1.6 dB in speech, `2408.03440`). A conv-FFN in the body is ablation B5.
4. **Sparse MoE feed-forward layers → not in B.**
   - All evidence is speech with 0.6-7M-parameter models (`2606.29575`, `2610.07047`).
   - Most of the gain came from stored parameters with fixed assignment, and E=24 was worse than E=12.
   - With about 400 songs the extra parameters are more likely to overfit (speculative).
   - Tested in C as fixed band-group experts first, then a learned router.
5. **Complex masks vs mixture-consistent outputs → both.**
   - An unbounded complex mask for vocals (oracle argument, strong, `2109.05418`), and exact consistency by computing the instrumental as the residual.
   - The SEAL-style bounded additive residual (C2) is the test of "mask + mapping".
6. **Vocals head with instrumental as the residual vs two heads → vocals head + residual.**
   - Single-pass output format barely matters for vocals, two heads cost accompaniment SDR (`2609.07226`), and the subtraction stem won SDX'23 (`2309.02612`).
   - Consistency also ties our two goals together: every bit of vocal the model misses (low fullness) appears in the instrumental, and vice versa.
   - Two heads with a MIMO projection appear only inside C3.
7. **Iterative / MIMO refinement → not in B; C3 tests a 2-pass version.**
   - The best evidence is +0.22 dB vocals over a strong baseline at 3× compute, with half the gain from a discriminator (`2609.07226`).
   - A 2× cost must beat spending the same compute on training steps, which is testable at proxy scale.
8. **Length extrapolation for full songs → don't extrapolate; overlap-add at the training length, then validate.**
   - RoPE models lost 0.8-1.2 dB at 1.5-2× the training length without overlap (`2508.14556`), but barely degraded with 50% overlap-add up to about 1.75× (`2504.19605`).
   - Inference default: chunk = training chunk (8 s), 50% overlap (MSST `num_overlap: 2`) with crossfade.
   - Phase-4 evaluation sweeps chunk ∈ {4, 8, 12, 16} s.
   - The 16 s long-context stage on the G4 and a NoPE-on-time ablation (B6) test whether longer context helps; NoPE extrapolated best in `2504.19605`.
   - SFC is frame-wise, so the front-end itself has no length dependence.

---

## 7. Model sizes

| Config | Use | Params | GMAC/s (8 s) | T4 micro-batch × 8 s (est. GB) | G4 batch × 8 s (est. GB) |
|---|---|---|---|---|---|
| Baseline-M: Mel-RoFormer D384 L6 | reference, full size | 86.6 M | 180 | 4 (≈10.5) | 32 (≈62) |
| **B-M: DR-RoFormer D_f 256, D_b 512, L_b 13** | **primary, full size** | **87.4 M** | **168** | 4 (≈10) | 32 (≈59) |
| A-M: SFC-Mel-RoFormer D384 L6 | conservative | 22.3 M | 160 | 4 (≈9) | 32 (≈61) |
| C-M: B-M + C1-C4 | ambitious | 155 M | 316 | 2 (≈10) | 24 (≈70) |
| Baseline-S: Mel-RoFormer D192 L4 | proxy reference | 26.2 M | 31 | 12 (≈11) | – |
| B-S: DR-RoFormer D_f 128, D_b 256, L_b 8, D′ 48 | proxy (MAC-matched to Baseline-S) | 14.9 M | 35 | 10 (≈11) | – |
| A-S: SFC-Mel-RoFormer D192 L4 | proxy | 4.3 M | 34 | 10 (≈11) | – |

**Comparison rules:**
- At full size, B-M vs Baseline-M is matched on parameters and approximately on MACs, as the brief requires.
- At proxy size, the per-band heads make parameter matching impossible without changing MACs. Proxies are therefore matched on MACs, and parameters are reported. What a proxy result can and cannot show is set out in `TRAINING_PLAN.md` (Phase 4).

---

## 8. What isolates each claim (ablations planned on B; ranked and costed in Phase 4)

| ID | Change relative to B | Claim tested |
|---|---|---|
| B0 | Baseline-S / Baseline-M | the whole design |
| B1 | tokenizer = mel band-split + per-band heads | SFC-CA vs band-split at scale |
| B2 | patch ×2 (and ×1 at proxy scale) | cost of patching on vocals detail |
| B3 | fusion: additive skip / no skip | GEGLU gated fusion |
| B4 | drop the fine time-attention layers (conv mixer + band layers only) | whether locality is enough in the fine path |
| B5 | ConvSwiGLU FFN on the body time layers | conv FFN in the body (`2408.03440`) |
| B6 | NoPE on the time axis | length extrapolation (`2504.19605`) |
| C1-C4 | each C addition alone on B | experts / additive residual / 2nd pass / registers |
| L1 | loss: + zero-reference silence term; masked loss (q) | bleedless on silent passages (`2602.08671`); label noise (`2306.09382`, `2308.06979`) |

**Fullness and bleedless fine-tunes:** these are loss changes from the balanced checkpoint, not architecture changes; recipes in `TRAINING_PLAN.md`.
- "Fullness": penalise missing vocal energy more, i.e. vocal residue left in the instrumental.
- "Bleedless": penalise vocal-estimate energy where the target is quiet, plus the zero-reference term.
- A stem-wise STFT discriminator (`2609.07226`) is an option for either.

---

## 9. MSST integration (to verify in Phase 3; the MSST paper does not document the interface, `2607.23395`)
- A new `model_type` (e.g. `dr_roformer`) in MSST's model factory, with a YAML config mirroring the Mel-RoFormer config sections (`audio`, `model`, `training`, `augmentations`, `inference`). Waveform in, waveform out, shapes matched to MSST's RoFormer convention.
- **To check in the MSST code:**
  - whether vocals-only models return 1 stem, with MSST's `extract_instrumental` computing the residual, or 2 stems;
  - how gradient checkpointing, AMP dtype, GradScaler and EMA are configured;
  - what a checkpoint stores, so that scheduler, scaler and EMA state can be added for T4↔G4 resume;
  - the fullness/bleedless formulas.
- The baseline uses MSST's own Mel-Band RoFormer code unchanged, apart from switches the new model also uses: precision, checkpointing and input normalisation.
- **Licence:** MSST is MIT (`2607.23395`). SFC's repo licence is not stated in the paper (`2602.08671`); if any SFC code is adapted, check and record it first. No other repository code is planned to be copied.

---

## 10. Questions for you before Phase 3
1. **Approve B (DR-RoFormer) as the primary design?** Or do you prefer A (smaller change) or C (bigger bet)? C's additions run as ablations on B either way.
2. **G4 budget:** a full-size run of B-M and of the baseline costs very roughly 50-200 G4-hours each for about 100k steps at batch 32 × 8 s, depending on the G4's real throughput, which Phase 3 measures. If that's too much, the main comparison can move to a mid size (about 40M params). Roughly how many G4 hours can this project use?
3. **Phase 3 requires cloning MSST** (github.com/ZFTurbo/Music-Source-Separation-Training) and **installing PyTorch** (+ MSST requirements) locally for CPU/MPS tests. May I do both when Phase 3 starts?

---

## 11. Decisions and measured facts after approval (2026-11-26)

1. **Approved.** You chose candidate B (DR-RoFormer) as the primary design. It is implemented in `dr_roformer/`, with every ablation switch from §8 and every C switch from §5.
2. **Baseline head depth.** MSST's community Mel-Band RoFormer vocal configs use `mask_estimator_depth: 2`, which gives MSST's MLP two hidden layers.
   - At D=384, L=6 that model has **228M parameters, 201M of them in the per-band heads.**
   - The Mel-RoFormer paper's head (one hidden layer) is `mask_estimator_depth: 1`, giving **86.55M**.
   - The reference baseline uses depth 1 for the parameter match. It is still MSST's own code, unchanged apart from the bf16 fix in item 4.
   - A second reference (community depth-2 config, MAC-matched rather than param-matched) is optional if budget allows.
3. **Measured sizes** (MSST factory + `tools/profile_model.py`, FLOP counter, 8 s chunk). They agree with the §4.3/§7 estimates to within 1%:

   | Config | Params | GMAC / s |
   |---|---|---|
   | DR-RoFormer-M (L_b 13) | 87.37 M | 168.4 |
   | Mel-Band RoFormer-M (D384 L6, head depth 1) | 86.55 M | 180.0 |
   | DR-RoFormer-S | 14.86 M | 34.7 |
   | Mel-Band RoFormer-S (D192 L4) | 26.16 M | 31.5 |
4. **bf16 bug in MSST's Mel-Band RoFormer.** `torch.view_as_complex` rejects bfloat16, so the baseline crashed under bf16 autocast (MSST itself only uses fp16). `install_into_msst.py` adds a one-line fp32 upcast before that call; this is numerically a no-op because the next line casts to complex64. A test covers it.
5. **Front-end check.** STFT analysis → synthesis through the real forward path with an identity mask: **138.7 dB SDR**, so the front-end imposes no quality ceiling.
6. **Budget forces smaller main runs.**
   - Available: ≤4.5 G4-h until Dec 5 and ≤20 G4-h after; Kaggle T4 (2 GPUs per session); optional cheap vast.ai.
   - A full-size (M) pair at about 100k steps is therefore unaffordable (§4.4: about 3.4 s per step on a G4 for each model).
   - The matched comparison moves to the S size, with two seeds. M-size training becomes an optional release run with no comparative claim. See `TRAINING_PLAN.md`.
7. **Fine-tune losses.** The fullness / bleedless losses are re-implemented inside DR-RoFormer's loss from MSST's `BleedFullPenaltyLoss` (`fullness_penalty_weight`, `bleedless_penalty_weight`; both 0 in the balanced model).
8. **Tokenizer ceiling on real songs (T4, 2026-11-27; `results/data_check_t4/`).** Oracle input, body removed, 1500 steps each, SDR overall | 0-1k | 1-4k | 4-11k | 11-22k: SFC at S width (0.71 M params) 8.99 | 9.30 | 8.41 | 7.91 | 9.51; mel band-split + per-band heads at Mel-S width (24.1 M params) 10.50 | 10.84 | 10.02 | 8.22 | 8.49. Gap 1.5 dB overall and 0.3 dB at 4-11k, so the pre-registered rule (raise `sfc_dim` only if > 3 dB below overall or at 4-11k) says keep `sfc_dim` 48 for Stage 1. Caveats: neither pair converged (losses still falling at 1500 steps, cosine LR), so this measures early learnability as much as capacity; SFC is weakest at 0-4 kHz (-1.5 to -1.6 dB, where vocal energy is) and best at 11-22 kHz (+1.0 dB). If DR-S loses Stage 1, the first follow-up is the same test for sfc_M / sfc_wide (does width close the 0-4 kHz gap?), noting that a wider SFC also slows DR further.
