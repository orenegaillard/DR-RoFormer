# TRAINING_PLAN: DR-RoFormer vs a matched Mel-Band RoFormer

> Written before the training runs. The runs actually done (two matched pairs, S on Kaggle T4s and M on one RTX PRO 6000) and their results are described in the paper (`paper/`).

_Phase 4, 2026-11-26. Basis: `DESIGN.md` (approved candidate B, with §11 amendments), `LIT_SUMMARY.md`, `README.md` (commands). Every time below is an estimate until Stage 0 measures the machines._

## 0. Budget and what it can prove

| Resource | Amount | Precision | Notes |
|---|---|---|---|
| Kaggle | about 50 session-hours / month, ≤ 12 h per session | fp16 | "GPU T4 ×2" gives 2 GPUs per session, so 2 runs train in parallel for the price of 1 |
| Colab G4 (RTX PRO 6000 Blackwell, 96 GB) | ≤ 4.5 h until Dec 5, then ≤ 20 h | bf16 | scarce |
| vast.ai (optional) | RTX 3090 from about $0.09/h (median $0.20), 4090 from $0.27/h (median $0.50) in a Nov 16 2026 snapshot; check live prices | bf16 | interruptible instances are fine: runs save every 250 steps and resume |

**Measured speeds (Stage 0, 2026-11-26)** replace the estimates below, which were 3-6× too optimistic. Seconds per optimizer step at effective batch 16 × 8 s (micro-batch 8 × accumulation 2), synthetic data, `sfc_attn: manual`:

| Model | T4 fp16 | L4 bf16 | per micro-batch of 8 (profile, T4) | peak memory (T4) |
|---|---|---|---|---|
| DR-RoFormer-S (14.9M) | 17.15 s | 13.64 s | 8.36 s | 13.1 GB |
| Mel-RoFormer-S (26.2M) | 9.44 s | 7.45 s | 4.50 s | 8.7 GB |
| DR-RoFormer-M (87.4M), batch 4 | – | – | 8.47 s | 10.4 GB |
| Mel-RoFormer-M (86.6M), batch 4 | – | – | 7.76 s | 10.5 GB |

- DR-S is 1.8× slower than Mel-S on both GPUs, at similar MACs (30.5 vs 23.5 GMAC/s); at M size the gap is only 1.09×. The overhead is in the parts whose cost does not shrink with width: the SFC encoder/decoder work on all 1025 bins × 801 frames, whose cross-attention stores [frames × heads × 60 × 1025] logits in fp32 (several GB per pass).
- **Fix measured and switched on (2026-11-27):** `sfc_attn: auto` (= sdpa on CUDA) computes the same attention with PyTorch's fused kernel, so the logits never reach memory. T4, batch 8, 8 s: DR-S 8322 → 7014 ms per micro-batch (−16%; base Mel-S 4705 ms, ratio 1.77× → 1.49×), peak memory unchanged; DR-M (batch 4) 8864 → 7938 ms. Gradients: fp32 match to 1e-6; fp16 with loss scaling (as GradScaler does in training) match to 1.4e-3 with cosine 1.0000 on every encoder/decoder parameter; without loss scaling, fp16 underflow in the fused kernel's score gradients gives up to 22% differences on tiny gradients (≈1e-6), which is why the first speed check flagged them. Raw files: `results/speed_check_t4/`, `results/sfc_grad_t4.txt`. Still open: ≈ 1.5× slower per step than Mel-S.
- The data loader is not the bottleneck (0.2-0.4 s per step of loader wait, synthetic data; to re-check on real FLAC).
- The G4 is not measured yet (none was available; the bf16 check ran on an L4). Its first session starts with `gpu_check.sh bf16 16`.

**Original estimates** (about 15 TFLOPS sustained on a T4 and about 7× that on a G4), kept for the record:

| Model | T4, per 8 s sample | G4, per 8 s sample | T4 step (batch 16) | G4 step (batch 16) |
|---|---|---|---|---|
| DR-RoFormer-S | 0.15 s | 0.022 s | ~2.4-3 s | ~0.35-0.5 s |
| Mel-RoFormer-S | 0.13 s | 0.020 s | ~2.1-2.6 s | ~0.3-0.45 s |
| DR-RoFormer-M | 0.72 s | 0.107 s | – | ~3.4 s (batch 32) |

**What the budget allows:**
- A matched S-size comparison (DR-RoFormer-S vs Mel-RoFormer-S, about 15-26M params), with **two seeds**.
- A ranked set of S-size ablations.
- Short fullness / bleedless fine-tunes.

**What it does not allow:** a matched full-size (87M) pair. One M model at 100k steps costs about 95 G4-hours.

**What a proxy result can show:** whether the dual-rate design with the SFC tokenizer beats the standard Mel-RoFormer **at equal compute, data and steps**, at 15-26M params, about 30k steps and 8 s chunks.

**What it cannot show:**
- **The core hypothesis.** `DESIGN.md` bets on moving about 60M parameters from Mel-RoFormer's per-band heads into a deep body, and that bet only exists at full size. At S size the pair is matched on compute, not parameters (DR-S 14.9M vs Mel-RoFormer-S 26.2M). An S win therefore means "better per unit of compute at proxy scale", and is reported as exactly that, never as evidence for the M-scale reallocation.
- That the gap holds at 87M+ params or 500k-1M steps. Rankings can flip with scale, and SFC's own evidence is small-scale (`notes/2602.08671.md`).
- That we beat public community models (BS-/Mel-RoFormer vocal checkpoints trained for weeks on large private data). Those are reported for context only, never as a matched comparison.

## 1. Stages

### Stage 0: machine qualification and data (≈ 2 Kaggle-h, ≈ 0.7 G4-h of the 4.5 h)
**Status 2026-11-27:** steps 2 and 4 done (T4 fp16 + L4 bf16, checkpoint moved; PROGRESS.md session 8). Steps 1, 3, 5, 6 and the speed fix are open.
1. **Data:** prepared inside **Kaggle CPU notebooks** (no GPU quota, Internet on), straight from the download links with `tools/prepare_data.py` (HTTP range requests, one song at a time; the 149 GB MoisesDB archive is never stored). Two outputs, each under Kaggle's 20 GB notebook-output limit, 16-bit FLAC (the sources' own resolution):
   - `musdb2stem` (≈ 7 GB): MUSDB18-HQ from Zenodo (open, 22.7 GB zip): `train/` (100 songs) + `test_musdb/` (50, final evaluation only).
   - `moisesdb2stem` (≈ 9 GB): MoisesDB from the emailed link: `train/` (216) + `valid/` (24, seed 0).
   - Attach both notebook outputs to training notebooks; `DATA="<musdb path> <moisesdb path>"` (run_pair.sh / gpu_check.sh find every `train/` and `valid/` below them).
   - Songs whose stems would clip are scaled down as a whole (gain in `split.json`).
   - On Colab, pull them with the Kaggle API (`kaggle kernels output` / `kaggle datasets download`) to local disk; free Drive is 15 GB, too small.
2. **Kaggle T4 checks:**
   - Run `pytest tests -q` on the T4.
   - Profile 4 configs with `tools/profile_model.py --device cuda --precision fp16`: DR-RoFormer-S at batch 8, Mel-RoFormer-S at batch 8, DR-RoFormer-M at batch 4, Mel-RoFormer-M at batch 4.
   - Record s/step, peak memory and which SDPA backend ran.
3. **Data loader check:** `DATA=/kaggle/input/<data> bash tools/gpu_check.sh fp16 8` adds `tools/bench_data.py` (s/batch at `num_workers` 2 and 4). Kaggle has 4 vCPUs, and the pitch-shift augmentation might bottleneck.
   - For the two-runs-per-machine case, run `python tools/bench_data.py ... --concurrent 2`.
   - During training, `data_sec_per_step` in `train_log.jsonl` shows the same thing.
   - If the loader is slower than the GPU, drop `pitch_shift` to p = 0.05 or move it to a pre-augmented copy.
   - Apply the same change to both models.
4. **Definition-of-done run:**
   - `bash tools/gpu_check.sh fp16 8` on the T4 trains both S models for 300 synthetic steps.
   - Copy its `gpu_check/<host>_fp16` folder to the G4 and run `FROM=<that folder> bash tools/gpu_check.sh bf16 16`. This resumes both models in bf16 for 300 more steps.
   - Optionally copy back and repeat on the T4 in fp16. The summary printed at the end shows the step, loss, non-finite count and the "resumed from" line for each run.
   - Pass: no NaNs, no OOM, continuous loss curve.
5. **Tokenizer bottleneck ceiling** (`tools/bottleneck_test.py --data_path <data>/train --device cuda`, about 20-30 min on a T4).
   - **Why:** the 138.7 dB front-end test never passes through the SFC tokenizer and decoder. Each frame is squeezed into 60 tokens × `sfc_dim` (48 at S, 64 at M), against 192 or 384 per band in Mel-RoFormer's heads.
   - **How:** the encoder gets the answer (mixture + true vocals) and the body is removed, so the SDR it reaches is an upper bound for any model built on that tokenizer. The SFC pair is compared with the band-split + per-band-head pair at the widths actually used, with SDR overall and per frequency region (0-1k, 1-4k, 4-11k, 11-22k).
   - **Rule (before Stage 1):** if the SFC ceiling at S width is more than 3 dB below the band-split ceiling overall, or in the 4-11k region, raise `sfc_dim` for both S and M before Stage 1 (re-measure MACs; the baseline stays as is). Record the result in `DESIGN.md` §11.
   - **Result (2026-11-27):** SFC-S 8.99 dB vs band-split Mel-S 10.50 dB overall (4-11k: 7.91 vs 8.22). Within the rule, so `sfc_dim` stays 48. Details and caveats in `DESIGN.md` §11.
6. **G4 profiling:** profile the same 4 configs in bf16. If the `auto` attention backend fails on sm_120, set `--attn_backend efficient`. The baseline's MSST `Attend` forces flash on sm≥8.0: if that fails, patch `flash_attn: false` in the baseline config for the G4 only, and record it.

### Stage 1: main matched comparison at S size, seed 0 (Kaggle T4 ×2, ≈ 2 sessions ≈ 22 Kaggle-h)
> **Superseded numbers (2026-11-27).** At the measured T4 speed, 30k steps at batch 16 would take ≈ 143 h for DR-S and ≈ 79 h for Mel-S: far beyond 22 Kaggle-h. The re-plan is fixed after `speed_check.sh`, with this rule: pick the effective batch and step count so that DR-S finishes within 2 Kaggle sessions (≈ 22 h), and give Mel-S the **same steps and data** (it finishes earlier). **Fixed (2026-11-27, in both S configs): effective batch 8 (micro 8 × accum 1), total_steps 10000, warmup 500, lr 3e-4 unchanged**, 8 s chunks (the long context is what the design is about, so chunks are not shortened), same LR schedule scaled to the new step count. With `sfc_attn: auto` (≈ 7.0 s per micro-batch of 8 measured, ≈ 7.3 s with optimizer and data) that is **≈ 10k steps** for DR-S in ≈ 21 h, and ≈ 14-17 h for Mel-S at the same 10k steps. `tools/run_pair.sh` runs both at once on Kaggle's T4 x2 (one per GPU), so the pair costs ≈ 21-22 h of quota (two sessions), set by DR-S. Data loader (measured 2026-11-27, 4 vCPUs, 316 songs): 6.2 s per batch of 8 with 2 workers, 3.1 s with 4 workers. In the pair each run has 2 workers: enough for DR-S (7.0 s GPU step), while Mel-S becomes data-bound at ≈ 6.2 s per step (it still finishes first). Check `data_sec_per_step` in train_log.jsonl. Curves are also read against GPU-hours, not only steps, since DR-S costs more wall-clock per step.
- **Setup:** DR-RoFormer-S and Mel-RoFormer-S run simultaneously, one per GPU (`CUDA_VISIBLE_DEVICES=0` / `1`), with the same seed and the identical recipe:
  - 30,000 steps, effective batch 16 × 8 s, AdamW 3e-4, 1k-step warmup then cosine to 5%;
  - EMA 0.999, gradient clip 1.0, vocal-drop p = 0.1;
  - augmentations as in the configs.
- **Validation:** every 2,000 steps on the MoisesDB validation split (about 24 songs), EMA weights, `sdr si_sdr fullness bleedless`. The best checkpoint is chosen by validation vocals SDR. **Never select on MUSDB18-HQ test.**
- **Command** (`tools/run_pair.sh` starts one run per GPU, with its own log in `/kaggle/working/runs/`, and waits for both). Its defaults are fp16, 8 × 2, `--save_every 250`, `--valid_every 2000` and `--time_budget_min 680`:
  ```bash
  bash tools/setup_env.sh      # every new session: pinned MSST + packages (about 1-2 min)
  WANDB_RUN_GROUP=stage1 DATA=/kaggle/input/vocals2stem SEED=0 bash tools/run_pair.sh \
    "dr_roformer configs/dr_roformer/config_vocals_dr_roformer_S.yaml drS_seed0" \
    "mel_band_roformer configs/baseline/config_vocals_mel_band_roformer_S.yaml baseS_seed0"
  ```
- **Between sessions:**
  1. The session's output (`/kaggle/working/runs`) is saved by "Save & Run All". Otherwise, download `last.ckpt` + logs.
  2. Attach it to the next session as a dataset.
  3. Run the same command with `PREV=/kaggle/input/<previous-output>/runs` added in front.
     - Each run is copied from `PREV/<name>` (`--init_from`) and resumed.
     - The copy drops the read-only permissions of `/kaggle/input`.

### Stage 2: seed-1 replication of Stage 1 (G4, ≈ 6-8 G4-h after Dec 5)
- Same pair, seed 1, bf16, batch 16 × 1.
- This tests both seed variance and whether the conclusion survives a precision change; both models share the precision.
- If G4 hours are needed elsewhere, a vast.ai RTX 3090/4090 does this for roughly $3-8 (estimate).
- **Priority for the ≤ 24.5 G4-hours**, in this order:
  1. Stage 0 checks (≈ 0.7 h).
  2. This seed-1 S pair.
  3. If hours remain: a seed-2 S pair, or the B1 run, whichever Stage 1 + 2 leave more uncertain.
- **No G4 hours go to an M release run** (Stage 4a) before the S comparison says "keep". Even then, prefer vast.ai or Kaggle for it, because it cannot prove anything comparative.
- These priorities rest on estimated speeds. Re-plan with the step times measured in Stage 0.

### Stage 3: ablations at proxy scale (Kaggle T4 ×2, 2 runs per session)
- **Recipe:** each ablation changes **one** switch relative to DR-RoFormer-S and uses a short 12k-step schedule (`--total_steps 12000`; the "about 9-10 h per T4" estimate is superseded: ≈ 57 h at batch 16 and today's speed, so ablation length is re-set together with Stage 1), with a matching DR-RoFormer-S reference run.
- **Pairing:** run them in pairs within a session, with the switch as `--set`, for example:
  ```bash
  DATA=... SEED=0 EXTRA="--total_steps 12000" bash tools/run_pair.sh \
    "dr_roformer configs/dr_roformer/config_vocals_dr_roformer_S.yaml REF_12k" \
    "dr_roformer configs/dr_roformer/config_vocals_dr_roformer_S.yaml B1_12k --set tokenizer=mel_bandsplit"
  ```
  The script saves the effective config and refuses a later session that forgets the `--set`.
- **Ranking:** expected gain per GPU-hour, highest first.

| Rank | ID | Change (config switch) | Why this rank | Cost |
|---|---|---|---|---|
| – | REF | DR-RoFormer-S, 12k steps | needed for all comparisons below | 1 run |
| 1 | B1 | `tokenizer: mel_bandsplit` | Tests the best-evidenced and most important component. Isolates SFC-CA vs band-split inside our design (`notes/2602.08671.md`). | 1 run |
| 2 | C2 | `additive_residual: true` | Near-zero compute; targets the mask ceiling and cancelled bins (`notes/2610.07047.md`). | 1 run |
| 3 | L1 | `silence_loss_weight: 0.1` | Bleed in vocal-absent passages was the failure mode of local-only attention (`notes/2510.25745.md`). Read `leak_db` and bleedless. | 1 run |
| 4 | B2 | `patch: 2` | Price of ×4 patching; runs about 1.5× slower. | 1 run (×1.5) |
| 5 | B4 | `fine_time_attn: false` | About 20% cheaper if quality holds. | 1 run (×0.8) |
| 6 | B6 | `time_pos: none` | Length extrapolation (`notes/2504.19605.md`); read with the inference-length sweep. | 1 run |
| 7 | B3 | `fusion: add` | Fusion ablation was only −0.11 dB in SubRoformer. | 1 run |
| 8 | B5 | `body_ffn_conv_kernel: 3` | Speech-only evidence. | 1 run |
| 9 | C3 | `passes: 2` | Weak evidence at 2× cost. | 1 run (×2) |
| 10 | C1 | `body_time_experts: 4` | Speech-only evidence; overfit risk on 400 songs. | 1 run |

**Free ablations** (no training; run them on Stage 1 checkpoints):
- inference chunk 4 / 8 / 12 / 16 s;
- `num_overlap` 2 vs 4;
- TTA on / off.

The same settings must apply to both models.

**Month 1 fit:** after Stage 0 and Stage 1, about 26 Kaggle-h remain.
- **Required:** REF + B1 (1 session). B1 is the one ablation that must run: SFC is the least-proven part at scale, and B1 says whether the tokenizer is the reason B wins or loses.
- **Optional:** C2 and L1 only if Kaggle hours are left over. They use free Kaggle hours, never G4.
- **Later:** ranks 4-10 move to month 2, and are dropped if earlier results already settle the question.
- **Parked:** candidate C as a whole stays parked until B beats the baseline.

### Stage 4: scale-up (only if Stage 1 and Stage 2 say "keep", §3)
- **No matched M pair is affordable.** Choose one of:
  - **(a) Release run:** the best DR-RoFormer config at M size, 8 s chunks, batch 32. It continues on whatever is available: remaining G4 hours, Kaggle T4 at micro-batch 4 × accum 8, or vast.ai, about $10-40 for 30-100k steps at the snapshot prices (estimate).
  - No comparative claim is made for (a). It is compared on MVSep Multisong and MUSDB18-HQ against public models **for context only**.
- **(b) Optional matched mid-size pair:** if a funding opportunity appears, about 40M params each, with the same rules as Stage 1.

### Stage 5: fullness and bleedless fine-tunes (T4, ≈ 1 session for both)
- **Start:** the selected balanced checkpoint (S, or M if Stage 4 ran). Fine-tune for 3k steps at constant LR 3e-5 (MSST suggests about 1e-5 for fine-tuning, `notes/2607.23395.md`).
- **Fullness variant:** `fullness_penalty_weight` ∈ {0.02, 0.05}. Missed vocals become vocal residue in the instrumental, so this targets both.
- **Bleedless variant:** `bleedless_penalty_weight` ∈ {0.02, 0.05} + `silence_loss_weight: 0.1`.
- **Selection:** pick the weight that gives the largest fullness (or bleedless) gain on validation for at most a 0.3 dB vocals SDR drop.
- **Check:** confirm by listening (§2.3). The Bake-Off found listeners penalise artifacts more than bleed (`notes/2507.06917.md`).

## 2. Evaluation protocol

### 2.1 Every run (validation, MoisesDB held-out split)
- **Metrics:** MSST `valid.py` metrics on EMA weights: SDR (whole-track, mean over songs as MSST reports), SI-SDR, fullness and bleedless.
  - **Vocals only:** with `target_instrument: vocals`, MSST scores only the target stem (`prefer_target_instrument`).
  - **Instrumental SDR:** the instrumental is mixture − vocals, so its error is exactly minus the vocal error, and its SDR moves with the vocal SDR.
  - **Instrumental fullness and bleedless** are not implied by the vocal ones. Get them with `tools/separate_songs.py` (MSST `inference.py` with `--extract_instrumental`) followed by `tools/evaluate.py`: on the validation split for the candidate checkpoints, and on the test set only at the end.
  - **Medians:** `tools/evaluate.py` also gives medians; MSST reports means.
- **Formulas:** as in `README.md` / `DESIGN.md` §11.
- **Logged:** learning curves, the non-finite step count and the loss scale, in `train_log.jsonl`.
  - The same values are streamed live to wandb.ai: README, "Live progress on wandb.ai".
  - At each validation, wandb also gets one validation excerpt separated by the EMA weights, for quick listening.
  - The excerpt is for listening only: it is not the fixed listening set of §2.3 and is not used for selection.

### 2.2 Final test (once per finished model, MUSDB18-HQ test, 50 songs: never used before this point)
1. **Separate:** run MSST `inference.py` through `tools/separate_songs.py --songs data/test_musdb --out out/dr ...` (chunk 8 s, `num_overlap 2`, no TTA, same for all systems).
   - Plain `inference.py` on the song-folder layout would also separate the reference stems, and would name every song "mixture".
2. **Score:** `python tools/evaluate.py --ref_dir data/test_musdb --est_dir out/dr --name dr --est_dir_b out/base --name_b base --out results/test.json` (`pip install museval` for cSDR). It reports:
   - **cSDR (museval, median over songs):** the papers' convention; the primary number.
   - **uSDR and SI-SDR:** mean and median over songs.
   - **fullness, bleedless, and `leak_db`:** leak_db is vocal-estimate energy in vocal-absent seconds.
   - **Paired comparison:** per-song DR − baseline differences with a bootstrap 95% CI of the median and a win count.
3. **MVSep Multisong:** upload the vocals of the final models to MVSep's quality checker. Report its SDR, fullness and bleedless next to public models, clearly labelled **not matched** (different data and compute).

### 2.3 Listening set (fixed before any results are seen)
- **Songs:** pick 10-12 excerpts of about 20 s from the **validation** split, plus your own songs (not from the test set), covering:
  - heavy vocal reverb / delay;
  - dense backing vocals and harmonies;
  - distorted guitars;
  - sparse or intermittent vocals;
  - rap / spoken;
  - breathy or whispered vocals;
  - vocal effects (auto-tune, distortion);
  - low male voice over bass;
  - bright sibilant female voice.
- **Write the list down** in `listening/set.json` before Stage 1 ends.
- **Protocol:**
  - Blind, level-matched A/B of DR vs baseline vocals and instrumentals, rating vocals for bleed, missing parts and artifacts, and instrumentals for vocal residue.
  - Use SAM Audio judge-style axes (`notes/2512.18099.md`): recall, precision, faithfulness, overall.
  - Log the ratings with the checkpoint names.
- **Role:** SDR correlates weakly with perceived vocal quality (Kendall τ ≤ 0.32, `notes/2507.06917.md`). Listening can veto an SDR win; it cannot replace the SDR comparison.

## 3. Decision rules (written before results)

| Situation after Stage 1 + Stage 2 (validation, best-by-validation checkpoints, both seeds) | Decision |
|---|---|
| DR-RoFormer-S ≥ Mel-RoFormer-S + 0.3 dB vocals SDR in **both** seeds, fullness and bleedless not worse by > 1 point, and listening does not prefer the baseline | **Keep → scale up** (Stage 4a). Confirm on MUSDB18-HQ test: paired median cSDR difference > 0 with the bootstrap CI excluding 0. |
| Gap between −0.1 and +0.3 dB, or the two seeds disagree in sign | **Inconclusive.** Compare learning-curve slopes at 20k-30k steps: if DR's curve is still rising faster, extend both runs by 15k steps (same rule for both). Otherwise treat as no win and look at the ablations: a component that helps (e.g. B1) can still move into a Mel-RoFormer-style model. |
| DR-RoFormer-S < Mel-RoFormer-S − 0.1 dB in both seeds | **Drop the dual-rate bet.** Fall back to candidate A (`DESIGN.md` §3): the SFC tokenizer on a single-rate Mel-RoFormer body. It needs a small config/code addition (a single-rate body with no fine path). B1 will already have tested the tokenizer on its own. |
| Any run: > 1% non-finite steps or a loss spike that EMA can't absorb | Stop the run; switch on `qk_norm`; check the fp32 islands. Re-run **both** models if the fix touches shared code. |

**Read curves, not just end points.** Short runs favour whichever model learns fastest early. Every comparison above is made on the validation curves (SDR, fullness, bleedless every 2k steps, live on wandb), not only on the final number. A model whose curve is still rising faster at the end is "inconclusive / extend", not "lost".

**Ablation rules (Stage 3, vs the 12k reference):**
- **Keep** a component if removing it costs ≥ 0.15 dB vocals SDR, or ≥ 1 bleedless/fullness point, at ≤ 10% compute.
- **Remove** it if it saves ≥ 20% compute at ≤ 0.1 dB.
- **Single-seed caveat:** decisions under 0.3 dB are re-run with a second seed before they change the main config.

## 4. Checkpoint and resume strategy for time-limited sessions
- **Session limit:** `--time_budget_min 680` on Kaggle (12 h limit) or about 20 min under the Colab limit. The script saves and exits cleanly, and also saves on SIGTERM.
- **Regular saves:** `--save_every 250` (at most about 12 min of lost work).
- **Checkpoint contents:** `last.ckpt` holds model, EMA, AdamW, scheduler, GradScaler, RNG and step, with all tensors in fp32. A resume reproduces the exact LR schedule position.
- **Moving between machines:** copy the run folder and pass it as `--init_from` (or copy it to `--results_path`). Set `--precision` for the target machine and a `--batch_size` × `--grad_accum` with the same product:

| Config | Effective batch | Kaggle T4 (fp16) | Colab G4 (bf16) | vast.ai 24 GB (bf16) |
|---|---|---|---|---|
| S | 16 | 8 × 2 | 16 × 1 | 16 × 1 (or 8 × 2) |
| M | 32 | 4 × 8 | 32 × 1 | 4 × 8 |

- **Safety checks:**
  - The script refuses a resume whose effective batch differs, unless `--allow_batch_change` is given.
  - It also refuses a resume whose model config section differs from the checkpoint's, unless `--allow_config_change` is given. Speed-only keys are exempt: `attn_backend`, `use_torch_checkpoint`, `flash_attn` and `sfc_chunk_frames`.
  - It warns when the training section differs.
- **Pinned framework:** `tools/gpu_check.sh` checks out MSST commit `1523206d`, and `install_into_msst.py` warns on any other commit. The baseline's code must not change between sessions.
- **No batch-statistics layers:** accumulation is exactly equivalent across these splits.

## 5. Risks to the plan
- **Throughput unknown until Stage 0.** If the T4 is slower than assumed, cut Stage 1 to 20k steps (both models) rather than dropping seed 1.
- **Kaggle CPU bottleneck** with two runs sharing 4 vCPUs: see Stage 0, step 3.
- **Flash attention on Blackwell:** the baseline's MSST `Attend` forces flash on sm≥8.0 Linux. If PyTorch lacks sm_120 flash kernels, apply the workaround in Stage 0, step 6.
- **MoisesDB bleed:** stems with mild bleed are kept. If validation curves look noisy, add MSST-style loss truncation as an ablation, applied to both models (`notes/2306.09382.md`, `notes/2308.06979.md`).
- **Licences:** MoisesDB is non-commercial research only (accepted by you).
