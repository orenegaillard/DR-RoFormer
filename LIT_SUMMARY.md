# LIT_SUMMARY: design-space map for a 2-stem vocals / instrumental separator

_Phase 1 output, 2026-11-25. Built only from the 89 notes in `notes/` (one per PDF). Each claim cites the note it comes from (`notes/<id>.md`, shortened here to `<id>`). Numbers are the vocals numbers unless stated, with their conditions, because cross-paper numbers are rarely comparable. Published baselines and their exact conditions are collected in `notes/_REFERENCE_NUMBERS.md`._

**Evidence ratings used below**
- **strong:** matched comparison (same data, recipe, budget), replicated across settings or by more than one paper.
- **moderate:** matched within one paper, single seeds, or a consistent cross-paper pattern.
- **weak:** unmatched or copied baselines, confounded changes, speech-only or tiny-model evidence.
- **speculative:** our own inference, untested anywhere.

Almost every paper in the set reports single runs. Treat any difference under about 0.3 dB as noise unless it replicates.

---

## 0. What "beating the best open models" means here

| Reference (MUSDB18-HQ test, museval cSDR, vocals) | Vocals | Conditions | Note |
|---|---|---|---|
| BS-RoFormer L=6, published | 10.66 | dedicated vocals model, MUSDB only, 16×V100 ≈ 1 week | `2309.02612` |
| BS-RoFormer L=6, retrained by the MIMO authors | 11.40 | MUSDB only, 1M steps, batch 96, bf16 | `2609.07226` |
| Mel-Band RoFormer L=6 / L=9 | 11.21 / 11.60 | MUSDB only, 16×V100, batch 96 | `2310.01809` |
| BS-RoFormer vs Mel-RoFormer L=12, vocals-only, matched pair | 11.49 vs **12.08** | MUSDB only, ≈7.7k A100-hours | `2409.04702` |
| Same pair, all data (+MoisesDB +1,433 in-house songs) | 12.82 vs **13.29** | same | `2409.04702` |
| BS-RoFormer L=12, SDX'23 system | 12.72 | +450 in-house songs, 16×A100 × 4 weeks | `2309.02612` |
| SCNet / SCNet-large (one 4-stem model) | 9.89 / 10.86 (11.1 with +235 MoisesDB songs) | MUSDB only | `2401.13276` |
| SubRoFormer-B single-stem | 12.63 (aggregation ambiguous) | MUSDB only, 48 kHz, 1M updates, 2 s crops | `2611.08130` |

**Implications**
- **The published targets rest on budgets 2-3 orders of magnitude above ours.** BS-RoFormer L=6 used ≈2.7k V100-hours per stem; Mel-RoFormer L=12 ≈7.7k A100-hours. We have about 50 T4-hours a month (`2309.02612`, `2409.04702`). So "beating them" can only be shown against **our own matched baseline** (same data, steps, chunk, recipe), as the brief requires. Absolute published numbers are context only.
- **The strongest controlled architectural result in the set** is Mel-RoFormer over BS-RoFormer on vocals: about +0.4-0.6 dB in at least 4 matched pairs (`2310.01809`, `2409.04702`). It is confounded with about 12% more parameters. Our reference baseline should therefore be **Mel-Band RoFormer**, not BS-RoFormer (`2409.04702`).
- **Several papers' "SOTA" claims rest on weak baselines.**
  - Dynamic Band Splitting's BS-RoFormer reaches 5.14 dB vocals (`2610.14993`).
  - SubRoformer's reproductions reach 10.18 / 10.08 (`2611.08130`).
  - BSMamba2's BS-RoFormer reaches 10.47 (`2508.14556`).
  - A well-trained MUSDB-only BS-RoFormer L=6 reaches 11.40 (`2609.07226`). Our baseline must be trained seriously, or the comparison will flatter the new model.

---

## 1. Front-end representation

**Options and evidence**
1. **STFT + non-overlapping band-split** (BSRNN → BS-RoFormer): 62 bands, per-band RMSNorm + Linear in, per-band MLP + GLU complex-mask out (`2209.15174`, `2309.02612`). This is the default lineage. About 51 of BS-RoFormer's 93.4M parameters sit in the per-band input/output MLPs, which cost only about 1.6% of MACs (`2309.02612`, author's derivation in the note).
2. **STFT + overlapping mel bands** (Mel-RoFormer): 60 binarised Slaney-mel bands with about 50% overlap; masks averaged in the overlaps. +0.4-0.6 dB vocals over BS-RoFormer, matched (`2310.01809`, `2409.04702`). **Rating: moderate-strong** (consistent sign in every pair; capacity confound).
   - Bin 0 (DC) is covered by no band in this mapping (`2310.01809`).
   - The mel layout is coarser below 2 kHz than BS-RoFormer's (25 vs 36 bands), so the gain is not from finer low-frequency resolution (`2310.01809`).
   - BandIt also finds overlapping psychoacoustic layouts best, but on cinematic audio (`2309.02539`, weak for music).
3. **Learned shared compression, SFC-CA.**
   - How it works: K learnable queries cross-attend over the F bins of each frame. An additive positional bias initialised from the band layout keeps a band prior. A mirrored decoder with F queries restores full resolution and emits complex masks.
   - Result: **+0.5 dB vocals cSDR over band-split** at a matched separator and recipe. This replicated across 2 model sizes, 2 backbones (TF-Locoformer and dual-path GRU) and 3 values of K; paired t-test p ≈ 0.001 over tracks.
   - It needs about 28M fewer encoder/decoder parameters and about 10-12% more FLOPs. SFC-CA at K=32 roughly matches band-split at K=64.
   - The band prior is mandatory: without it, −3 to −6 dB.
   - Source: `2602.08671`. **Rating: moderate** (strong internal design; small models of 5-16M, 99k steps, single seeds, 4-stem).
4. **Dynamic (input-dependent) band splitting.**
   - Hard Top-K edges inside 4 fixed frequency blocks, recomputed per window, plus a frequency-shared decoder.
   - The MUSDB gains are against broken baselines (BS-RoFormer 5.14, Mel-RoFormer 9.20 vs published 10.66 / 11.21), and the head swap is confounded with the band change (BS-RoFormer heads 378.5M → 33.9M).
   - The only clean win is +1.07 dB SI-SDR on DnR (cinematic) against a retrained uniform 128-band model. Without the block scaffold, the score drops from 9.07 to 6.30.
   - Source: `2610.14993`. **Rating: weak for music.**
5. **Subband waveform front-end (SubRoformer).**
   - A fixed, oversampled, complex-modulated FIR bank: 128 triangular bands at 48 kHz, decimated 60×. A 32-point local STFT per subband gives the tokens; masks are complex on the local spectra.
   - **Lossy:** identity reconstruction is 26.8 dB SDR on vocals (STFT: 138.6 dB).
   - Its ablation (STFT band-split −1.45 dB) uses an under-engineered linear-projection STFT baseline. The headline 12.63 dB is against copied baselines. 4.27× real-coefficient redundancy (about 17× after the local STFT).
   - Source: `2611.08130`. **Rating: weak** for the front-end itself; see §4 for its stronger temporal ideas.
6. **Channel-wise subband input (uniform FIR / PQMF-like bands stacked as channels):**
   - 4 bands cut FLOPs about 4× on weak U-Nets (`2008.05216`).
   - Measured reconstruction SDR: 102.3 / 93.7 / 79.9 dB for 2 / 4 / 8 bands (`2112.04685`). Near-perfect-reconstruction filterbanks are achievable, unlike SubRoformer's bank.
   - **Rating: weak** for quality (all evidence from about 3-9 dB-vocals models).
7. **Strided-conv sparse compression (SCNet):**
   - Low / mid / high bands compressed 1× / 4× / 16× per block.
   - Strong over uniform compression, but that control is a strawman.
   - By the note's arithmetic the bottleneck keeps only about 5 frequency positions above 1.1 kHz, which may explain why SCNet's gains are on drums and bass, not vocals (`2401.13276`).
   - Moises-Light folds 4 equal subbands into channels; the authors admit audible artefacts and the vocals ablation preferred 2 bands (`2510.06785`).
   - **Rating: weak** for vocals.
8. **Waveform / hybrid (Demucs family):** vocals lag the spectral band-split models (HTDemucs 7.93 MUSDB-only; hybrid gave no vocal gain over time-only in the Hybrid Demucs bag comparison) (`2211.08553`, `2111.03600`). **Rating: moderate** (against, for vocals).
9. **Codec / VAE latents:** the fidelity ceiling is below current vocal SDRs.
   - EnCodec round-trip on MUSDB vocals: 10.81 dB (`2511.20470`).
   - 16 kHz DAC oracle on music stems: 6.8 dB SI-SDR (`2509.11717`).
   - VAE ground-truth round-trip: 8.79 dB (`2608.30913`).
   - **Rating: strong** (against).

**Cost on a T4**
- Band-split and mel-split are plain PyTorch.
- SFC-CA's encoder/decoder attention scores are about T×H×K×F, roughly 0.5 GB per 6 s sample each in fp16 on the math path; they can be chunked over T (`2602.08671`). Verify that the memory-efficient SDPA backend accepts a learnable additive bias with gradients on sm_75 and sm_120.
- Subband banks need FFT/polyphase convolution in fp32 (cuFFT half precision supports only power-of-two sizes) (`2611.08130`).

**Open questions**
- Does SFC-CA's +0.5 dB survive at RoFormer width and depth, on a dedicated 2-stem model?
- Is Mel-RoFormer's gain due to overlap, band density or parameters? (Ablatable: overlap on/off at a fixed count.)
- Would a near-perfect-reconstruction subband bank at 44.1 kHz keep SubRoformer's gains? Untested anywhere.

---

## 2. Band allocation

**Evidence**
- **Finer bands below about 1 kHz were the biggest single vocal lever in BSRNN:** V3 → V4 +1.45 dB, V1 → V7 8.15 → 10.04 dB uSDR (`2209.15174`). Single runs, chosen on the test set: **moderate**.
- **Overlapping mel beats non-overlapping hand-designed bands** despite coarser lows (`2310.01809`, `2409.04702`): **moderate-strong**. More bands help: 64 > 48 for every scale in BandIt (`2309.02539`); the scale choice itself (mel / Bark / ERB / 12-TET) moves results only 0.1-0.3 dB: **weak**.
- **SCNet's vocals optimum kept a 15% low-band share** (vs 17.5% for the 4-stem optimum) (`2401.13276`): **weak**.
- **DBS's learned layouts (DnR only):**
  - They are near-static in mid blocks and fine at block edges; most input-dependence sits at 12-17 kHz.
  - The scaffold of half the tokens below about 2.8 kHz and a quarter above 12 kHz was needed (`2610.14993`).
  - **Weak/speculative** for vocals.
- **Compute lever:** SFC-CA at K=32 ≈ band-split at K=64 (`2602.08671`). Halving K halves time-axis sequences and cuts band-axis attention about 4×.

**Open questions**
- Optimal K for a 2-stem vocal model at our budget (32 / 48 / 64).
- Whether to reserve explicit tokens above 16 kHz (vocal "air" matters for fullness; DTTNet and Moises-Light cut above about 14.7 kHz, `2309.08684`, `2510.06785`).

---

## 3. Sequence model

**Options and evidence**
1. **Axial RoPE Transformer** (time layer then band layer per block; BS/Mel-RoFormer).
   - RoPE is essential. Learnable absolute PE gives a 5.78 vs 9.80 average and 9.15 vs 10.66 vocals, with apparent training failure (`2309.02612`). **Moderate.**
   - Trained in fp16, with STFT/iSTFT in fp32, at scale (`2309.02612`, `2409.04702`). A good sign for the T4.
2. **Windowed sink attention, time axis only** (W=10 frames, 8 sinks; distilled from a full-attention Mel-RoFormer).
   - Time attention in trained checkpoints is mostly local (±50-100 ms), but removing global context cost **−0.95 dB full-song SDR and −10.9 bleedless points**, concentrated in vocal-absent regions.
   - Zero-shot, W=200 (±1 s) already costs −1.02 dB.
   - Source: `2510.25745`. **Weak-moderate.** Conclusion: local attention alone is not enough for bleedless; keep a long-context path.
3. **Convolutional FFN (ConvSwiGLU, macaron; TF-Locoformer).**
   - The conv contributes about +1.6 dB SI-SNRi in speech (`2408.03440`). **Weak for music** (speech-only).
   - At D=384, copying its proportions costs about 5× the FFN compute. A parameter-matched version narrows the hidden width to 128; a depthwise K=3-4 conv inside a standard SwiGLU is a cheap untested alternative (`2408.03440`; speculative).
   - The conv's 50-70 ms receptive field matches the measured attention locality (cross-paper reading, `2408.03440` + `2510.25745`).
4. **SwiGLU FFN** instead of GELU MLP: +0.33 dB vocals in SubRoformer's ablation (`2611.08130`); +0.6 dB in speech (`2408.03440`). **Moderate-weak**, cheap.
5. **Bidirectional Mamba2.**
   - BSMamba2: 11.03 cSDR vocals vs the authors' own BS-RoFormer at 10.47 (a weak baseline); flat when inference chunks grow from 8 to 16 s, while BS-RoFormer fell to 9.26 (`2508.14556`).
   - TS-BSMamba2: 10.57, with a non-held-out validation split (`2409.06245`).
   - Both depend on `mamba_ssm` Triton kernels; neither paper describes a pure-PyTorch fallback, so a fallback would be an engineering risk on T4/MPS.
   - **Weak-moderate.**
6. **(Bi)LSTM dual-path** (BSRNN, SCNet, DTTNet, TF-GridNet): competitive but sequential and slow; TF-GridNet is very compute-heavy (`2209.15174`, `2401.13276`, `2309.08684`, `2211.12433`). Moises-Light found replacing the RNN with RoPE attention gave +0.20 dB vocals (`2510.06785`). **Weak.**
7. **Linear attention:** −0.4 to −1.4 dB in speech for O(N) cost (`2508.19528`). **Weak** (against).
8. **Sparse MoE FFNs.**
   - TF-MoE (speech, 2.3-7M params): +1.3 dB at matched MACs with E=12 top-1, but only +0.2 at E=24. The gain comes almost entirely from band-routed time-axis FFNs, whose routing looks roughly static per frequency region. There is no matched-total-parameter dense control (`2606.29575`).
   - SEAL (speech, 0.59M): dense → coordinate-hashed experts +0.58 dB, hashed → learned routing +0.32 dB (`2610.07047`). Most of the gain is extra stored parameters, not routing.
   - **Weak for music**; plausible overfitting risk on about 400 songs (speculative).
   - The cheapest test is static per-band-group FFNs vs routed vs dense-wide (`2606.29575`).
   - Sequence-level routing depends on chunk statistics, a risk for overlap-add and full-song inference (`2606.29575`).
9. **Weight sharing:** Subformer's sandwich sharing (NLP, `2101.00234`), TIGER's shared blocks (`2410.01469`) and SEAL's weight-shared iterative cell (`2610.07047`) save parameters, not compute. **Weak.**

**Cost on a T4**
- Full time attention at 8 s is 801 frames × about 60 bands per sample; it needs the memory-efficient SDPA backend (FlashAttention is unavailable on sm_75).
- Time-attention scores are about 17% of transformer FLOPs at 8 s and dominate only beyond about 1 minute (`2510.25745`). Windowed attention therefore saves little at 8 s chunks.
- FlexAttention (`2510.25745`) and Mamba2 kernels need fallbacks.
- Gradient checkpointing is mandatory for RoFormer-size models on 16 GB (`2309.02612`).

**Open questions**
- Conv-FFN on the time axis inside a band-split RoFormer at matched parameters: vocals and bleedless?
- Do global summary/sink tokens recover the bleedless loss of local attention?
- MoE vs static per-band FFNs vs dense at matched total parameters, on music.

---

## 4. Temporal resolution and patching

**Evidence**
- **SubRoformer's design:** fine-rate (100 fps) pre/post blocks, a learned ×4 temporal patching (25 fps) for the main body, and learned un-patching.
  - Patch factor 4 vs 1 costs only −0.14 dB vocals, with 4× fewer body time tokens.
  - The fine-rate skip is worth +0.43 dB (A4).
  - Source: `2611.08130`. **Moderate** (single-seed, directional ablations from a 400k-step reference, but internally consistent). This is the best-supported "fine path + long-context path" design in the set, and it does not depend on the subband front-end.
- **Chunk length:**
  - 8 s training ≫ 3 s (`2504.19605`).
  - FasTUSS found no gain beyond 6 s for a small model (`2507.11435`).
  - SubRoformer used only 2 s (`2611.08130`); SCNet 11 s; HTDemucs 12 s with sparse attention (`2401.13276`, `2211.08553`).
  - The global-context evidence of `2510.25745` argues for long chunks for the bleed/silence decision. **Moderate.**
- **Frame rate:** BS/Mel-RoFormer 100 fps (hop 441); SCNet about 43 fps (hop 1024); SFC hop 512 (`2309.02612`, `2401.13276`, `2602.08671`).

**Open questions**
- Patched body at 8-20 s chunks (SubRoformer never went beyond 2 s).
- Patch ×2 vs ×4 for vocals.
- Whether patching hurts transients (consonants, sibilants) that the fine path must recover.

---

## 5. Fusion (fine path ↔ coarse path; skips)

**Evidence**
- **SubRoformer A4.** GEGLU gated residual fusion of a fine-rate skip with the upsampled coarse output, Y_fuse = Y′ + W_o(GELU(W_g Y) ⊙ W_v Y), is best. Alternatives: no skip −0.43, additive −0.11, multiplicative −0.32, linear-concat −0.31 dB (`2611.08130`). **Moderate-weak.**
- **Compressed-self-attention fusion** in Band-SCNet: +0.23 dB vocals over SCNet's conv-GLU fusion (`yang25d_interspeech`). **Weak.**
- **SCNet's skip fusion** (sum, duplicate, Conv2D + GLU) is unablated (`2401.13276`).
- **HTDemucs's cross-domain attention** between time and spectral branches did not help vocals without 800 extra songs (`2211.08553`). **Weak.**

---

## 6. Output parametrisation

**Options and evidence**
1. **Unbounded complex mask (cIRM) from per-band MLP + GLU:** the RoFormer default (`2309.02612`).
   - Oracle bounds on MUSDB18: a bounded, mixture-phase magnitude mask cannot exceed about 10 dB vocals (IRM 10.04), while cIRM oracles exceed 19 dB (`2109.05418`).
   - 20.3% of vocal bins need |M| > 1 (`2109.05418`).
   - So bounded real masks are out. **Strong** (oracle analysis).
2. **Decoupled magnitude mask + phase rotation + direct-magnitude residual Q:** +0.45 to +1.19 dB vocals over mask-only, but only +0.08 dB over a plain cIRM, on MUSDB18 non-HQ with U-Nets (`2109.05418`). **Weak** (vs cIRM).
3. **Mapping vs masking:**
   - Complex spectral mapping beats complex masking by about 0.4 dB in speech (`2211.12433`). **Weak** for music.
   - SCNet maps directly; no music comparison exists.
   - MIMO found single-pass SISO / SIMO / MIMO output formats within 0.05 dB on vocals (`2609.07226`).
4. **Mixture-consistent 2-stem heads** (V + I = X exactly):
   - (a) Instrumental = mixture − vocals. BS-RoFormer's subtracted "other" stem scored best of the top 5 at SDX'23 (`2309.02612`).
   - (b) Mask-sum-to-one: M̃_k = M_k − (ΣM − 1)/K (`2610.14993`).
   - (c) MIMO's projection ŝ_k += (x − Σŝ)/K after each pass (`2609.07226`).
   - (d) SEAL's mixture-closed bounded complex mask plus a **bounded zero-sum additive residual**, tied to local mixture amplitude, from a zero-initialised tiny conv branch.
     - +1.04 dB SI-SDRi vs the same head without the residual. It reduces error at bins where vocals and accompaniment cancel (NMSE 0.89 → 0.55).
     - This is speech, and the comparison is against a bounded mask (|A| ≤ 1.1), not an unbounded cIRM (`2610.07047`). **Weak for music.**
   - Two-head single-pass prediction cost accompaniment SDR in MIMO (`2609.07226`).
   - With instrumental = mixture − vocals, instrumental SDR ≈ vocals SDR + about 6.2 dB across MVSep models, so instrumental SDR adds little independent information (`2305.07489`, the agent's observation).
   - FLOMSS found hard consistency inside a generative flow hurt SDR (`2610.17821`); that does not apply to discriminative heads.
   - **Data condition:** MUSDB18-HQ and MoisesDB mixtures are sums of (unmastered) stems (`2307.15913`), so exact consistency is consistent with our data. Real mastered mixes are not sums (`2505.21827`, `2510.10995`). No paper tests consistency against non-sum data.
5. **Shared decoder vs per-band heads:** SFC-CA, DBS and SubRoformer all remove per-band MLP heads (tens of millions of parameters), and all report gains, but always confounded with another change (`2602.08671`, `2610.14993`, `2611.08130`). **Weak-moderate**; worth a clean ablation.
6. **Observation adapter:** re-inject log-magnitude and magnitude-weighted mixture phase before the head; cheap, unablated (`2610.07047`). **Speculative.**

**Open questions**
- Unbounded cIRM vs mixture-closed cIRM vs mixture-closed cIRM + bounded residual on music vocals.
- How common are cancelled bins between vocals and accompaniment in MUSDB18-HQ? (A cheap diagnostic, `2610.07047`.)

---

## 7. Iterative and multi-stage refinement

**Evidence**
- **MIMO iterative separation** (weight-shared, pass-indexed, previous estimates fed back, mixture projection, weighted per-pass losses):
  - +0.22 dB vocals over a strong retrained BS-RoFormer (11.40 → 11.62, MUSDB only); +0.29 on MoisesDB as an unseen test set.
  - It costs 3× Transformer compute, and the stem-wise adversarial loss accounts for about half the gain.
  - Pass 2 captures most of the gain; no deeper single-pass equal-compute control (`2609.07226`). **Weak-moderate.**
- **Two-stage mask → residual mapping (TS-BSMamba2):** +0.8 dB between two outputs of one model, with +15M parameters in stage 2 (`2409.06245`). **Weak.**
- **Training-free multistep:** gains rely on oracle selection with the ground-truth stem, so they are unusable as published. A fixed blend ratio is untested (`2505.19534`). **Weak / speculative.**
- **Smaller refinements:** KUIELab's "Mixer" refines all stems jointly (+0.1 dB vocals, `2111.12203`); HTDemucs per-source fine-tuning +0.25 dB (`2211.08553`).

**Cost:** each pass multiplies separator compute. On a T4 that competes directly with depth and width.

**Open question:** is a 2nd pass better than spending the same compute on depth or chunk length, at our scale?

---

## 8. Generative refinement

**Evidence**
- **DiCoSe:**
  - A refiner initialised from the separator's estimate with tiny noise, consistency-distilled to 1 step, on a public 131M BS-RoFormer.
  - Vocals 10.55 → 11.02 cSDR (+0.47) at +180M parameters and +265 ms per stem per 11 s chunk. A "stack a second deterministic model" control gave no gain, so the effect is not just parameters.
  - No listening test or perceptual metric; training compute not stated (`2412.06965`). **Weak-moderate.**
- **Standalone generative separators all trail discriminative ones on SDR, even at 44.1 kHz stereo:**
  - Diff-VS: 10.12 (MUSDB) / 10.88 (+MoisesDB), below BS-RoFormer and SCNet-L at matched data (`2604.01120`).
  - FLOMSS-M: 6.21 vs SCNet 10.9 (`2610.17821`).
  - Diff-DMX: 5.38 MUSDB-only (`2511.21342`).
  - MSDM: 6.83 SI-SDRi on MUSDB (`2302.02257`).
  - Latent / codec / token models are capped by codec fidelity (`2511.20470`, `2604.09371`, `2503.23762`).
  - Prompted foundation models (SAM Audio 0.5-3B, Soloist 5.4B) give no SDR and are not trainable on our budget (`2512.18099`, `2610.19716`).
  - **Strong** (against standalone generation for our setting).
- **Perceptual side:** generative outputs can rate better than their SDR suggests. In FLOMSS a 16M generative model lost 1.8 dB SDR to its discriminative twin but won the listening test (`2610.17821`). BSS-Eval and SI-SDR barely track ratings of generative separators (Spearman about 0.1-0.2) (`2507.11427`). **Moderate.**
- **One-step flows** (MeanFlow) work in speech target extraction (`2512.18572`). **Weak** for music.

**Verdict:** not in the primary design. A possible later add-on for the "fullness" variant, evaluated by listening and MERT-based metrics, not SDR.

---

## 9. Losses

**Evidence**
- **Default and well-supported:** L1 on the waveform + L1 on 5-resolution complex STFTs, equal weights (`2309.02612`, `2409.04702`, `2611.08130`; MSST default `2607.23395`). The multi-resolution term was Moises-Light's largest vocals gain (+0.33 dB) (`2510.06785`). **Moderate.**
- **L1-SNR:** beat L1 by 0.8 dB average in BandIt (cinematic) (`2309.02539`). **Weak** for music vocals.
- **SNR loss with a zero-reference branch** for silent targets (`2602.08671`) pushes outputs to silence when vocals are absent. It matches our bleedless goal. **Speculative** benefit (unablated).
- **Robustness to label noise and bleed:**
  - Loss masking / truncation (drop the highest-loss samples, and for bleed the highest-loss frames): +1.46 dB vocals on label noise and +0.54 on bleed for TFC-TDF v3 (`2306.09382`). kuielab 6.12 → 7.58 and 6.87 → 7.41; CCOM 5.85 → 8.37 with two rounds of dataset filtering (`2308.06979`). Already in MSST as `masked_loss` (`2607.23395`).
  - The corruptions were synthetic and harsh. Filtering a *clean* set slightly hurt vocals (5.00 → 4.86) (`2308.06979`).
  - **Moderate** for synthetic noise; unknown for MoisesDB's mild real bleed.
- **Adversarial:** a stem-wise multi-band STFT discriminator (λ=0.01) contributed about half of MIMO's gain (`2609.07226`). The MSR challenge's top teams used no GAN (`2601.04343`). **Weak.**
- **Perceptual alignment:** listeners preferred L2 / log-L1 magnitude losses despite about 0.1 dB SDR differences; spectrogram-domain metrics track ratings best (weak Open-Unmix model, `2202.07968`). SI-SDR ignores gain errors, so pair it with a level-sensitive term (`1811.02508`). **Weak-moderate.**
- **Regularisers:**
  - Hybrid Demucs's SVD (Lipschitz) penalty was worth about +0.7 dB vocals in its ablation; EMA about +0.2 (`2111.03600`). **Weak** (old architecture).
  - Mask-level distillation from a teacher (`2510.25745`) would count as extra knowledge in any comparison.
- **Auxiliary tasks:** pitch supervision helped by only +0.27 dB and needs labels (`2501.03689`). Vocal-activity or phoneme conditioning needs labels at inference (`2609.06488`). **Not usable**, except a label-free vocal-activity head from stem energy (speculative).

---

## 10. Augmentation and data

**Evidence**
- **Cross-song random remixing is essential:**
  - Removing it costs 0.7 dB even at 950 songs (HTDemucs ablation, `2211.08553`).
  - Mel-RoFormer showed no overfitting up to 1M steps with remixing (`2409.04702`).
  - **Strong.**
- **Gain, channel swap, polarity flip and per-stem silence/dropout (about 10%)** are standard (`2309.02612`, `2209.15174`, `2602.08671`, `1911.13254`). Stem dropout creates "target absent" examples, relevant to sparse vocals and bleedless. **Moderate** (rarely isolated).
- **Pitch / tempo shift:** about +0.5 dB on a large model with 84 songs (`1911.13254`), about neutral at about 1,000 songs (`2211.08553`). With our ~400 songs it is probably worth keeping. **Moderate-weak.**
- **Chroma-matched remix partners** (pick an accompaniment segment whose chroma matches): +1.0 dB vocals on a weak 16 kHz model; cheap if chroma is cached (`2203.15092`). **Weak**, but well-targeted at small data.
- **Degradation / effects augmentation** (EQ, compression, limiter, distortion, reverb, MP3 via Pedalboard) is defined for music restoration (`2505.21827`); MSST offers many per-stem chains (`2607.23395`). Gains for separation are unquantified. **Speculative.**
- **Data hygiene:**
  - Silence/activity filtering: −50 dB loudness gate (`2309.02612`); SAD (`2602.08671`); active-stem rule RMS ≥ −50 dBFS and within 35 dB of the mixture (`2609.30912`).
  - Two papers dropped bleed-affected MoisesDB tracks (`2408.03588`, `2609.30912`).
  - Curated data beat 4× more uncurated data (instrumental-only model, `2401.12068`).
  - MoisesDB has "minuscule" bleed in some tracks, and its vocals stem includes lead, background and "other" vocals (`2307.15913`).
- **Extra data:**
  - +235 MoisesDB songs: +0.24-0.28 dB vocals (`2401.13276`); +0.18 (`2510.06785`).
  - +MoisesDB and 1,433 in-house songs: +1.2 dB for Mel-RoFormer L=12 (`2409.04702`).
  - Self-training on unlabelled music (+0.46, `2209.15174`) and MixIT pre-training (+0.17 to +0.34, `2505.07631`) need extra audio and compute. Defer until the private set arrives.
- **Licensing:** MoisesDB is **non-commercial research only** (`2307.15913`). SDX'23's corrupted test sets were built from MoisesDB songs, so never evaluate on them after training on MoisesDB (`2308.06979`).

---

## 11. Inference tricks and length extrapolation

**Evidence**
- **Overlap-add:** BSRNN +0.3 dB from 0 to 83% overlap, saturating at about 50% (`2209.15174`); FasTUSS +0.3 at 50% (`2507.11435`). OA vs truncate-and-concatenate ≤ 0.08 dB (`2309.02612`). **Moderate.**
- **Chunk length vs training length:**
  - RoPE BS-RoFormer lost 0.8 dB (12 s) and 1.2 dB (16 s) vocals cSDR after 8 s training, with non-overlapping chunks (10.47 → 9.70 → 9.26) (`2508.14556`).
  - With 50% overlap-add and conv layers, RoPE barely degraded up to 14 s, and NoPE extrapolated best (`2504.19605`).
  - Recommendation from `2504.19605`: run overlap-add at 1-1.5× the training length and validate. **Moderate.**
  - Pure sliding-window attention only sees bounded relative offsets, so it should extrapolate by construction (speculative, `2510.25745`).
  - Mamba2 was flat up to 16 s (`2508.14556`).
- **TTA** (channel swap + polarity): ≤ +0.06 dB vocals, and it slightly lowers bleedless (`2607.23395`). **Weak.**
- **Ensembling:** +0.37 dB vocals (`2607.23395`). EMA and checkpoint averaging (`2111.03600`, `2408.03440`). Ensembling is irrelevant to architecture claims and must be applied equally to baseline and new model or to neither.
- **fp16 inference:** post-training fp16 cost nothing measurable in RT-STT (`2511.13146`).

---

## 12. Evaluation

**Evidence**
- **Primary metric:** museval BSS-Eval v4 SDR, median of medians (cSDR), for MUSDB18-HQ comparability. It was the best vocals predictor of listener ratings in the Bake-Off, but with τ = 0.316 only; every metric correlates weakly. FAD with any embedding failed for vocals (`2507.06917`). **Moderate.**
- **Validation / MVSep metric:** whole-track SDR, mean over tracks (MDX global SDR, MSST validation SDR). It breaks on silent targets (`2108.13559`, `2607.23395`). MVSep Multisong is 100 one-minute songs with hidden stems; models are ranked by mean global SDR (`2305.07489`).
- **Small validation sets are noisy:** MDX'21 vocals ±1.41 dB across 9-song splits (`2108.13559`). Our ~24-song MoisesDB validation split will need per-track paired comparisons, not just means.
- **Secondary metrics:**
  - SI-SDR plus SD-SDR, since SI-SDR ignores gain (`1811.02508`).
  - SI-SAR, the best average Bake-Off predictor (`2507.06917`).
  - MERT-L12 embedding MSE: Spearman 0.78 vs 0.69-0.70 for SDR on vocals; blind above 12 kHz; untested for ranking close checkpoints (`2604.20270`, `2507.11427`).
  - Multi-resolution STFT distance (`2507.11427`).
- **Fullness / bleedless:**
  - No formula exists in any paper in the set. It must be read from the MSST code and quoted before use (`2607.23395`, `2305.07489`).
  - They are sensitive in practice: windowed attention −0.95 dB SDR but −10.9 bleedless (`2510.25745`); TTA trades bleedless for fullness (`2607.23395`).
  - Their link to perception is unvalidated (`2507.06917`).
- **Leakage-specific measures:**
  - MIMO's leakage power ratio in vocal-absent regions (`2609.07226`).
  - A "sparse / intermittent vocals" stratum (`2508.14556`, `2510.25745`).
- **Listening protocol:**
  - The Bake-Off's webMUSHRA design: hidden reference, low-pass anchor, QC rules, about 30 ratings per item (`2507.06917`).
  - SAM Audio's judge axes (recall / precision / faithfulness / overall), which map onto fullness / bleedless (`2512.18099`).
  - Soloist's judge hygiene: an order-flip consistency check (`2610.19716`).
  - SDX'23's listening test ranked the SDR winner below the next two teams, though ratings were near ties (`2308.06979`). That is direct evidence that listening is required.

---

## 13. Hardware and precision facts gathered (to verify on the machines)
- **fp16 has trained these models before:**
  - BS-RoFormer and Mel-RoFormer were trained in fp16 with STFT/iSTFT in fp32 (`2309.02612`, `2409.04702`).
  - SCNet-large used AMP on V100s, i.e. fp16 (`2401.13276`).
- **Several newer models were bf16-only, so their fp16 behaviour is unknown:** SubRoformer, SFC, BSMamba2, MIMO (`2611.08130`, `2602.08671`, `2508.14556`, `2609.07226`).
- **fp16 risk points named across notes:**
  - RMSNorm on raw STFT coefficients (|x| > 256 overflows x² in fp16).
  - The complex mask multiply and the loss: keep them in fp32.
  - Router logits and pooled statistics (MoE).
  - The learnable attention bias in SFC: add it in fp32.
  - Sources: `2309.02612`, `2602.08671`, `2606.29575`, `2610.07047`.
- **Kernels needing fallbacks:** FlexAttention (`2510.25745`), Mamba2 / `mamba_ssm` (`2508.14556`, `2409.06245`). Pure PyTorch already covers RoPE, RMSNorm, SwiGLU / GEGLU, SFC-CA, band-split, mixture-consistent heads and static MoE.
- **SDPA on sm_75:** FlashAttention is unavailable; the memory-efficient backend must be checked for fp16, dropout and additive-bias gradients. MSST's precision switch and resume state (scheduler, GradScaler, EMA) must be checked in code (`2607.23395`).

---

## 14. Summary table: best-supported option per axis

| Axis | Best-supported choice for us | Rating | Main alternative to ablate |
|---|---|---|---|
| Front-end | STFT (n_fft 2048, hop 441), overlapping mel-style band prior | moderate-strong | SFC-CA shared encoder/decoder (moderate); subband bank (weak) |
| Band allocation | about 60-64 overlapping bands, mel-like density, cover DC and > 16 kHz | moderate | K = 32 with SFC (compute lever) |
| Sequence model | axial RoPE Transformer, SwiGLU FFN | moderate | conv-FFN on time; Mamba2 (kernel risk); static / MoE FFN (weak) |
| Temporal resolution | fine-rate pre/post blocks + ×4 time-patched body | moderate-weak | patch ×2; local-window fine path |
| Fusion | GEGLU gated residual of fine skip + coarse output | moderate-weak | additive skip |
| Output | unbounded cIRM for vocals; instrumental = mixture − vocals (exact consistency) | moderate | + bounded zero-sum additive residual (weak) |
| Iterative | none in v1 | – | 2-pass MIMO-style (weak-moderate, 2× compute) |
| Generative | none in v1 | strong (against standalone) | one-step refiner for the fullness variant (later) |
| Loss | L1 waveform + multi-resolution complex STFT L1; masked-loss option | moderate | zero-reference SNR term for silence; stem discriminator (fine-tunes) |
| Augmentation | random cross-song remix, gain, channel swap, polarity, stem dropout, pitch/tempo | strong / moderate | chroma-matched partners; effects chains |
| Inference | 50% overlap-add, chunk ≈ 1-1.5× training length | moderate | longer chunks if the model extrapolates |
| Evaluation | cSDR + uSDR + SI-SDR + fullness / bleedless + leakage in silent regions + MERT-MSE + listening set | moderate | – |

## 15. Biggest gaps in the evidence (what our experiments must answer)
1. **Untested combinations:** no paper combines a learned shared front-end (SFC-CA), overlapping mel priors and SubRoformer-style temporal patching. Each piece was tested in a different model, data regime and scale.
2. **No matched test on a large dedicated 2-stem model** for the front-end changes (SFC-CA, subband bank, dynamic splitting).
3. **Fullness / bleedless are unvalidated** against listeners and are defined only in code.
4. **Length extrapolation evidence conflicts** (`2508.14556` vs `2504.19605`); test it on our own models.
5. **No music evidence for MoE or additive-residual heads.** These are speech-only, tiny-model results.
6. **Seeds:** almost nothing in the set reports variance. Our ablation plan needs at least 2 seeds for decisions near 0.3 dB.

## 16. Paper index by relevance (from each note's relevance line)
- **High:**
  - Baselines and lineage: `2309.02612` BS-RoFormer · `2310.01809` Mel-Band RoFormer · `2409.04702` Mel-RoFormer vocals+melody · `2209.15174` BSRNN · `2401.13276` SCNet
  - Front-end and band layout: `2611.08130` SubRoformer · `2602.08671` SFC · `2610.14993` Dynamic Band Splitting
  - Sequence model and length: `2510.25745` Windowed Sink Attention · `2408.03440` TF-Locoformer (block design, speech) · `2508.14556` BSMamba2 · `2504.19605` positional encoding
  - Refinement: `2609.07226` MIMO · `2412.06965` DiCoSe
  - Data, framework and evaluation: `2307.15913` MoisesDB · `2308.06979` SDX'23 · `2607.23395` MSST · `2305.07489` MVSep benchmarks
  - Design reference: `2410.01469` TIGER
- **Medium:**
  - Lineage and baselines: `2510.06785` Moises-Light · `2309.08684` DTTNet · `2306.09382` MDX23C / loss masking · `2309.02539` BandIt
  - Output and blocks: `2109.05418` ResUNet mask/phase · `2211.12433` TF-GridNet · `2406.05983` SepReformer · `2409.06245` TS-BSMamba2
  - Capacity / MoE: `2606.29575` TF-MoE · `2610.07047` SEAL
  - Data, augmentation and training: `2211.08553` HTDemucs · `1911.13254` Demucs · `2111.03600` Hybrid Demucs · `2111.12203` KUIELab · `2203.15092` pitch-aware remixing · `2505.07631` MixIT · `2505.19534` training-free multistep · `2108.13559` MDX'21
  - Evaluation and losses: `2507.06917` Bake-Off · `2507.11427` generative-SVS metrics · `2604.20270` MERT metrics · `1811.02508` SI-SDR · `2202.07968` loss functions
  - Subband front-ends: `2008.05216` CWS · `2112.04685` CWS-PResUNet
  - Generative and restoration: `2604.01120` Diff-VS · `2610.17821` FLOMSS · `2505.21827` music source restoration · `2601.04343` MSR challenge · `2602.09042` X-LANCE MSR · `2603.04032` CP-JKU MSR · `2609.11092` Downstream-TUSS (loss-switching tokens)
- **Low or low-medium:** all others: speech one-offs, real-time / causal models, codec / token / latent generators, query-based and universal models, video- / enrollment- / lyrics-conditioned vocal models, metrics for binaural audio, the survey, and two filing errors:
  - `2101.00234` is an NLP weight-sharing paper filed under subband front-ends.
  - `2509.14128` is an ASR report filed as a flow-matching separation paper; the intended paper is missing.
