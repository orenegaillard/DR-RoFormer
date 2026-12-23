# DR-RoFormer: a vocals / instrumental separator for MSST

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24891525.svg)](https://doi.org/10.5281/zenodo.24891525)

DR-RoFormer (Dual-Rate RoFormer) is a 2-stem (vocals / instrumental) music source separation model, built as a plug-in for ZFTurbo's [Music-Source-Separation-Training](https://github.com/ZFTurbo/Music-Source-Separation-Training) (MSST). It is compared against a Mel-Band RoFormer trained in the same code, on the same data, with the same recipe and number of steps.

**Paper:** Orène Gaillard, *DR-RoFormer: A Dual-Rate RoPE Transformer for Vocal/Instrumental Separation, with Matched Short-Schedule Comparisons to Mel-Band RoFormer*, preprint, version 2, Zenodo, 2026. [doi:10.5281/zenodo.25565823](https://doi.org/10.5281/zenodo.25565823) (tag `paper-v2`; all versions: [10.5281/zenodo.24891525](https://doi.org/10.5281/zenodo.24891525)). PDF and LaTeX source: `paper/`.

## Results (MUSDB18-HQ test set, 50 songs)

| Pair | Params | Steps × batch | Vocal cSDR (median) | Paired difference [95% CI] | Better on |
|---|---|---|---|---|---|
| S, seed 0: DR-S vs Mel-S | 14.9M vs 26.2M (MAC-matched) | 10k × 8, fp16 | 6.16 vs 3.62 dB | +2.18 dB [1.85, 2.56] | 49/50 songs |
| S, seed 1 | same | same | 6.25 vs 3.53 dB | +2.32 dB [1.97, 2.76] | 50/50 songs |
| S-40k, MUSDB18-HQ only | same | 40k × 8, bf16 | 8.47 vs 6.47 dB | +2.06 dB [1.81, 2.23] | 48/50 songs |
| M: DR-M vs Mel-M | 87.4M vs 86.6M | 12k × 32, bf16 | 8.23 vs 7.38 dB | +0.69 dB [0.62, 0.79] | 46/50 songs |

The paired difference is the median of the per-song differences, with a percentile bootstrap interval over songs. Instrumental cSDR: +2.15 and +2.28 dB (S, two seeds), +2.07 dB (S-40k) and +0.72 dB (M). Per-song scores of all models are in `results/`, and the M validation curves in `results/valid_curves_M.dat`.

What these numbers do not show (details in the paper, Section 6):
- **Few training runs.** Two seeds for the 10k S pair, one for the others. The intervals describe variation over songs, not over training runs.
- **Several components differ at once** (tokenizer, dual-rate body, input scaling, mixer, fusion), and only short runs separate them: after 4k steps, the tokenizer alone (A-S, 4.4M params) gives about three quarters of the S gain on validation. Every component is a switch in the config.
- **The lead shrinks with training.** In the S-40k pair the validation gap went from 2.39 dB at 10k steps to 1.75 dB at 40k. In the M pair the validation gap went from about 1.5 dB to 0.42 dB over training while data were added, and DR-M equalled Mel-M's final validation score at step 7,000 of 12,000.
- **Small data and short training.** Absolute scores are far below those of public community models trained on much more data for much longer. **This is not a state-of-the-art claim.**
- One test song with very quiet vocals (PR - Happy Daze) is a clear failure of DR-M: its vocal estimate is almost silent.

## Weights: v0.1 preview (vocals, M size)

A research checkpoint, not a finished model. Download `dr_roformer_M_vocals_v0.1.ckpt` (354 MB) from the [v0.1 release](https://github.com/orenegaillard/DR-RoFormer/releases/tag/v0.1); its config is `configs/dr_roformer/config_vocals_dr_roformer_M_v0.1.yaml`.

- **Model:** DR-RoFormer M, 88.4M params. Its body layers are BS-RoFormer-style (GELU feed-forward, attention gates), so the body could start from viperx's BS-RoFormer (ep 317) weights.
- **Training:**
  - body initialised from viperx's BS-RoFormer ep 317;
  - 12k steps, then 10k more (effective batch 32, bf16);
  - the last run used ~11.5k songs: public multitrack sets (MUSDB18-HQ train, MoisesDB, MedleyDB, Cambridge MT, ccMixter), community-shared and web-collected stems, and Jamendo songs pseudo-labelled with unwa's BS-Roformer Leap Xe (passages kept where it agrees with becruily's deux);
  - MUSDB18-HQ test songs were removed by audio fingerprint;
  - EMA weights at step 10,000 of that last run.
- **Scores:**
  - [MVSep Multisong](https://mvsep.com/quality_checker/entry/11498): vocals SDR 9.54 (fullness 14.64, bleedless 33.85), instrumental 15.85 (fullness 24.65, bleedless 42.82);
  - for context, viperx's BS-RoFormer ep 317 scores 10.87 there, so this checkpoint is **below the best public models**;
  - 10.82 SDR on our 24-song MoisesDB validation set.

Use it like any MSST model, after `install_into_msst.py` (see Setup):
```bash
python inference.py --model_type dr_roformer --config_path configs/dr_project/dr_roformer/config_vocals_dr_roformer_M_v0.1.yaml \
  --start_check_point dr_roformer_M_vocals_v0.1.ckpt --input_folder songs/ --store_dir out/ --extract_instrumental
```

| Document | What it is |
|---|---|
| `paper/` | The paper (PDF, LaTeX source, bibliography, validation-curve data) |
| `DESIGN.md` | The design written before implementation: three candidate architectures, the choice of DR-RoFormer, and the evidence behind each component |
| `TRAINING_PLAN.md` | The training and ablation plan written before the runs (the runs actually done are described in the paper) |
| `LIT_SUMMARY.md`, `notes/` | The literature review behind the design: a design-space map and one note per paper |

## The model in one paragraph

The mixture's STFT (n_fft 2048, hop 441) is compressed to 60 tokens per frame by a learned cross-attention tokenizer (SFC-CA) with a mel-band prior. A short fine path at 100 frames/s keeps local detail. A deep axial RoPE Transformer runs on 4×-time-patched tokens (25 frames/s), where full attention over long context is cheap. A gated (GEGLU) fusion merges the two paths, and a decoder predicts one complex mask for the vocals. The instrumental is `mixture − vocals`, so the two outputs always sum exactly to the mixture.

The full-size model (`configs/dr_roformer/config_vocals_dr_roformer_M.yaml`) has 87.4M parameters, matched to the 86.6M Mel-Band RoFormer baseline (`configs/baseline/config_vocals_mel_band_roformer_M.yaml`).

## Repository layout

```
dr_roformer/            model code (MSST model_type "dr_roformer")
  model.py              DRRoFormer: MSST interface, ablation switches
  tokenizers.py         SFC-CA encoder/decoder; mel band-split + per-band heads (ablation B1)
  layers.py             RMSNorm (fp32 stats), RoPE, attention backends, SwiGLU, fusion
  bands.py              mel band layout (= MSST's), SFC band-prior bias
msst_integration/
  install_into_msst.py  registers the model in an MSST checkout (+ bf16 fix for MSST's Mel-RoFormer)
  train_resumable.py    training with fp16/bf16 switch, full-state checkpoints, session time budget
  resumable.py          checkpoint / EMA / optimiser / schedule helpers
  wandb_logger.py       live curves, metrics and audio excerpts on wandb.ai (optional, never fatal)
configs/
  dr_roformer/          DR-RoFormer S (proxy) and M (full size); A-S (tokenizer only, paper v2)
  baseline/             Mel-Band RoFormer S and M with the identical recipe; S variants of paper v2 (learning rates, band level)
  pools.py              unpaired source pools (e.g. solo singing) mixed into MSST's random-mixing dataset
configs/pools/          the vocal pools of the M runs (paths are placeholders)
tests/                  pytest suite (CPU / MPS)
results/                per-song MUSDB18-HQ test scores of the paper's models; M validation curves; valid_logs/: validation scores of the S runs
data_lists/             song lists: MUSDB18-HQ and MoisesDB splits, Cambridge-MT and MedleyDB songs kept after screening
data_sources/           Cambridge-MT download list; MUSDB18-HQ test songs (excluded from every training source)
paper/                  LaTeX source of the paper
tools/
  prepare_data.py       MUSDB18-HQ + MoisesDB -> MSST 2-stem layout (FLAC); folders, zips or zip URLs
  profile_model.py      params, MACs per second of audio, peak memory, step time
  module_timing.py      per-stage forward/backward time + top GPU kernels; compares sfc_attn impls
  speed_check.sh        GPU run of module_timing for DR-S/M (manual vs sdpa) and Mel-S, + kernel check
  sdpa_check.py         which attention kernels run on this GPU, per precision
  bottleneck_test.py    capacity ceiling of the SFC vs band-split tokenizer/decoder (oracle input, no body)
  bench_data.py         data loader speed (s/batch) with the config's augmentations
  setup_env.sh          GPU machine setup: pinned MSST, tested package versions, model registration
  gpu_check.sh          Stage-0 machine check (tests, kernels, profiles, 300-step runs, checkpoint move)
  run_pair.sh           two training runs at once, one per GPU (Kaggle T4 x2)
  data_dirs.sh          finds the train/ and valid/ folders of the dataset(s) named in DATA
  separate_songs.py     MSST inference.py on <song>/mixture.* folders -> <song>/{vocals,instrumental}.flac
  evaluate.py           MUSDB18-HQ test metrics (cSDR, uSDR, SI-SDR, fullness, bleedless, HF SDR, leak) + paired bootstrap
  build_stems.py        multitrack songs (Cambridge-MT, MedleyDB) -> 2-stem songs, with stem labelling
  build_medleydb.py     MedleyDB v1/v2 -> 2-stem songs, without the songs that are also in MUSDB18
  clean_check.py        bleed screening of added songs and pools with a trained model (thresholds from clean songs)
  build_pool.py         audio files -> a pool for msst_integration/pools.py
  stem_levels.py        per-stem loudness of song folders
  mvsep_pack.py         packs separated songs for upload to MVSep's quality checker
  sfc_grad_check.py     fused vs explicit SFC attention: gradient agreement
external/               MSST checkout (not part of this repo)
```

## Setup

1. Create the environment. Python 3.10–3.12 is required, because PyTorch has no wheels for newer versions; a local Mac M1 setup works for tests and CPU/MPS smoke runs.
   ```bash
   uv venv --python 3.12 .venv && source .venv/bin/activate
   uv pip install torch torchaudio numpy scipy soundfile "librosa<1.0" einops rotary_embedding_torch==0.3.5 \
       beartype==0.14.1 ml_collections pyyaml omegaconf==2.2.3 tqdm auraloss pytest pandas \
       audiomentations==0.43.1 pedalboard==0.9.26 matplotlib wandb
   ```
   MSST's data loader imports `audiomentations` and `pedalboard`, and its validation imports `matplotlib`. `wandb` is optional and used for live logging.
2. Clone MSST at the commit the tests were run against. Every session of a comparison must use the same baseline code.
   ```bash
   git clone https://github.com/ZFTurbo/Music-Source-Separation-Training external/Music-Source-Separation-Training
   git -C external/Music-Source-Separation-Training checkout 1523206d12a521bdb20673726562524cf0f9635b
   ```
3. Register DR-RoFormer in MSST. This adds the model to the factory and the internal-loss list, copies the configs, and makes MSST's Mel-RoFormer bf16-safe.
   ```bash
   python msst_integration/install_into_msst.py            # use --symlink while developing
   ```
4. Run the tests: 106 tests, about 5 minutes on an M1 (`MSST_ROOT` points them to another MSST checkout).
   ```bash
   python -m pytest tests -q
   ```

On a GPU machine (Kaggle, Colab, vast.ai), run `bash tools/setup_env.sh` from a writable copy of the project. It does steps 2-3 and installs the packages above into the Python that will train, in about 1-2 minutes. It does not install MSST's full `requirements.txt`: that pins `audiomentations==0.24.0`, which forces `librosa` 0.9.2, and it pulls in GUI packages.

### What the tests check

- **Shapes:** output shapes are correct for any input length, including lengths never seen in training.
- **Ablation switches:** every switch runs forward and backward.
- **Front-end reconstruction:** analysis → synthesis with an identity mask gives **138.7 dB SDR**, so the front-end loses nothing.
- **Mixture consistency:** vocals + instrumental = mixture.
- **Precision safety:** fp16 and bf16 forward and backward produce no NaN or inf, on CPU and MPS, at normal, clipped-loud and −80 dB levels.
- **Cross-precision resume:** a checkpoint saved under fp16 resumes under bf16, and vice versa, with identical fp32 loss.
- **Overfitting:** one batch overfits (loss drops to about 3% of its start in 300 steps).
- **MSST integration:**
  - the MSST factory builds all four configs;
  - the DR-RoFormer and baseline configs have identical recipe sections;
  - MSST's chunked overlap-add inference runs the model;
  - the baseline trains under both fp16 and bf16.
- **Training script end to end:**
  - both models train on a tiny on-disk FLAC dataset, through MSST's own data loader, augmentations and validation;
  - a run continues from a read-only copy of an earlier session (`--init_from`);
  - a bad dataset layout fails at startup;
  - a model switch forgotten on resume is refused.
- **Final evaluation path:** `separate_songs.py` (MSST inference) followed by `evaluate.py` scores two systems on song folders, for vocals and instrumental.

## Data

```bash
python tools/prepare_data.py --musdb_root /path/musdb18hq --moisesdb_root /path/moisesdb_v0.1 --out /path/vocals2stem
```

Each source can also be the downloaded `.zip`, or its **URL**: the archive is then read with HTTP range requests one song at a time and never stored, so the data can be prepared inside a **Kaggle CPU notebook** (no GPU quota; Internet on). Songs already written are skipped, so a rerun continues. `--workers` (default 4) sets how many songs download in parallel.

```bash
# Kaggle CPU notebook, then "Save Version -> Save & Run All"; attach its output to training notebooks
python tools/prepare_data.py --musdb_root "https://zenodo.org/records/3338373/files/musdb18hq.zip?download=1" \
    --out /kaggle/working/musdb2stem --workers 8                      # ~7 GB: train/ + test_musdb/
python tools/prepare_data.py --moisesdb_root "<link from the MoisesDB email>" \
    --out /kaggle/working/moisesdb2stem --workers 8                   # ~9 GB: train/ + valid/
```
MUSDB18-HQ is open on Zenodo; MoisesDB needs a (free, non-commercial) request at music.ai's research page, which emails a download link. Keep the two in separate notebooks: each output stays under Kaggle's 20 GB limit. Training scripts take both: `DATA="/kaggle/input/<musdb output> /kaggle/input/<moisesdb output>"`.

**Folders written:**
- `train/<song>/{vocals,other}.flac`: all 100 MUSDB18-HQ training songs plus about 90% of MoisesDB.
- `valid/<song>/{mixture,vocals,other}.flac`: about 10% of MoisesDB, chosen by a seeded split.
- `test_musdb/`: the 50 MUSDB18-HQ test songs, **for final evaluation only**.

**Stem mapping:**
- Vocals are lead + backing + other vocals.
- Instrumental ("other") is everything else.

The exact song lists are saved in `split.json`. A future private dataset can be added with `--extra_root` (one folder per song, `vocals*.wav` plus the other stems).

**Size:** about 16 GB in total as 16-bit FLAC (the default `--bits 16`, the resolution of both sources).

**Clipping:** a song whose vocals, other or their sum would exceed full scale is scaled down as a whole (same gain on every stem, so vocals + other = mixture still holds); the gains are listed in `split.json`.

**Licences:** MoisesDB is licensed for non-commercial research only (`notes/2307.15913.md`). Never evaluate on the SDX'23 label-noise or bleed sets, because they are built from MoisesDB songs.

## Training

The same command trains either model; only `--model_type` and `--config_path` change. The recipe lives in the YAML `training` section and is identical for DR-RoFormer and the baseline. The tests check this.

**Kaggle T4** (fp16, 16 GB):
```bash
python msst_integration/train_resumable.py --model_type dr_roformer \
  --config_path configs/dr_roformer/config_vocals_dr_roformer_S.yaml \
  --data_path /kaggle/input/vocals2stem/train --valid_path /kaggle/input/vocals2stem/valid \
  --results_path /kaggle/working/runs/drS --precision fp16 --batch_size 8 --grad_accum 1 \
  --time_budget_min 690 --save_every 250 --valid_every 2000 --num_workers 2 --resume auto
```

**Colab G4 or a vast.ai GPU** (bf16):
```bash
python msst_integration/train_resumable.py ... --precision bf16 --batch_size 8 --grad_accum 1 \
  --results_path /content/drive/MyDrive/runs/drS --resume auto
```

**Key options:**
- `--precision fp16|bf16|fp32`: fp16 uses a GradScaler; bf16 needs compute capability 8.0 or newer (refused on a T4, where torch only emulates it).
- `--batch_size × --grad_accum` must equal `training.effective_batch_size`. The script refuses to resume with a different effective batch.
- `--time_budget_min`: the script saves and exits before the session limit. It also saves on SIGTERM.
- `--resume auto`: continues from `results_path/last.ckpt`.
- `--init_from DIR`: copies an earlier session's run folder into `results_path` first, if `results_path` has no `last.ckpt` yet. DIR may be read-only, such as a Kaggle input.
- `--set key=value ...`: model overrides for ablations, for example `--set fusion=add patch=2`.
  - Typos are rejected.
  - The effective config is saved as `results_path/config_effective.yaml`.
  - Resuming with a different model section is refused, unless you pass `--allow_config_change`.
- `--attn_backend auto|efficient|math|flash|cudnn|math_fp32`: on a T4, `auto` picks memory-efficient SDPA. If a G4 build lacks flash kernels for sm_120, use `efficient` (`tools/sdpa_check.py` shows which kernels run).
- `--valid_smoke 1` (default): before training, validates on one song, so a broken validation setup fails within minutes rather than at the first `--valid_every` step.
- `--synthetic`: runs on synthetic mixtures, to test a machine before the data is ready.

**Startup checks:** before touching the GPU, the script checks that every training folder holds every stem and every validation folder holds `mixture` plus the target. A stray folder, such as `__MACOSX` from a zip made on a Mac, stops the run with its name. Inside MSST it would crash mid-training instead.

**What gets written to `results_path`:**
- `last.ckpt`: the full training state, all fp32: model, EMA, optimiser, scheduler, GradScaler, RNG, step, and the model and training config sections.
- `<model>_ema_last.ckpt` and `<model>_ema_best.ckpt`: plain EMA weights that stock MSST can load. `best.json` records the best validation SDR and its step.
- `train_log.jsonl`:
  - loss, learning rate, gradient norm, loss scale and non-finite count;
  - seconds per step, peak memory and ETA;
  - `data_sec_per_step`, the time spent waiting for the data loader (well above 0 means the CPU is the bottleneck);
  - each validation result. A failed validation is logged and training continues; the final weights are always validated once.

### Free Colab: MUSDB18-HQ-only comparison

[`notebooks/colab_musdb_only.ipynb`](notebooks/colab_musdb_only.ipynb) ([open in Colab](https://colab.research.google.com/github/orenegaillard/DR-RoFormer/blob/main/notebooks/colab_musdb_only.ipynb)) trains DR-RoFormer S and Mel-RoFormer S with the paper protocol:
- training data: MUSDB18-HQ train only, with the official 14 validation songs held out;
- one score on MUSDB18-HQ test at the end.

It runs on a free T4, one time-limited session after another, and keeps everything in a Google Drive folder:
- the data is built once and stored as a zip;
- each run is copied to Drive every 30 min;
- a lock stops the same model from training in two sessions.

Each session is: pick the model, then Run all. The notebook's first cell explains the Drive setup.

### Kaggle in practice

1. **Notebook settings:** "GPU T4 ×2" and Internet on (needs a phone-verified account). Attach the code and data datasets.
2. **Copy the code somewhere writable**, because `/kaggle/input` is read-only. Run `ls /kaggle/input` to see the dataset names.
   ```bash
   cp -r /kaggle/input/<code-dataset> /kaggle/working/dr && cd /kaggle/working/dr
   ```
3. **Stage 0:** `bash tools/gpu_check.sh fp16 8`. Add `DATA="/kaggle/input/<musdb output> /kaggle/input/<moisesdb output>"` in front to also time the real data loader.
   - **Speed check:** `bash tools/speed_check.sh fp16 8` (≈ 20 min) times each stage of DR-RoFormer, with the SFC attention computed explicitly (`sfc_attn: manual`) and through PyTorch's fused kernel (`sfc_attn: sdpa`, same math, no stored logits), next to Mel-RoFormer-S. `sfc_attn` is a speed-only key, so it may differ between machines and sessions.
4. **Two runs at once, one per T4**, each with its own log in `/kaggle/working/runs/`. `setup_env.sh` prepares a fresh session; `gpu_check.sh` already runs it.
   ```bash
   bash tools/setup_env.sh && DATA="/kaggle/input/<musdb output> /kaggle/input/<moisesdb output>" SEED=0 bash tools/run_pair.sh \
     "dr_roformer configs/dr_roformer/config_vocals_dr_roformer_S.yaml drS_seed0" \
     "mel_band_roformer configs/baseline/config_vocals_mel_band_roformer_S.yaml baseS_seed0"
   ```
5. **Next session:**
   - Attach the previous session's output as a dataset.
   - Run the same command with `PREV=/kaggle/input/<previous-output>/runs` added in front. Each run continues from its own folder.

### Live progress on wandb.ai

Every training run streams to [Weights & Biases](https://wandb.ai) when an API key is available. Nothing else needs configuring.

1. **API key:** make a free account and copy the key from https://wandb.ai/authorize.
   - **Kaggle:** Add-ons → Secrets → add `WANDB_API_KEY` and attach it to the notebook. The script finds the secret itself. To be safe, also put it in the environment in a Python cell before starting the runs:
     ```python
     import os
     from kaggle_secrets import UserSecretsClient
     os.environ["WANDB_API_KEY"] = UserSecretsClient().get_secret("WANDB_API_KEY")
     ```
   - **Colab:** add the secret `WANDB_API_KEY` (key icon in the left bar), then in a cell: `import os; from google.colab import userdata; os.environ["WANDB_API_KEY"] = userdata.get("WANDB_API_KEY")`.
   - **vast.ai or your own machine:** `export WANDB_API_KEY=...` or `wandb login`.
2. **What you see:** project `dr-roformer`, one run per results folder (e.g. `drS_seed0`).
   - `train/*`, every `--log_every` steps: loss, learning rate, gradient norm, loss scale, non-finite count, s/step, `data_sec_per_step` (loader stall), `eta_h`, peak memory.
   - `valid/*` at each validation: SDR, SI-SDR, fullness, bleedless. `best/sdr` and `best/step` are in the run summary.
   - `audio/*`: the same 8-s excerpt of one validation song (its loudest-vocal part), separated by the EMA weights at every validation, as vocals and instrumental. The mixture and the true vocals are logged once for comparison.
   - W&B's own panels: GPU utilisation and memory (System), and the console output (Logs).
3. **Sessions and machines:** the run id is stored in `<results_path>/wandb_run.json`. The next session, on either machine (`--init_from`, `PREV=`), continues the same W&B run. The x-axis is the training step.
4. **Options:**
   - `--wandb auto|online|offline|off`. The default, `auto`, logs online when a key is found and otherwise switches logging off; it never prompts.
   - `--wandb_project`, `--wandb_name`, `--wandb_audio 0` (no excerpts).
   - `--wandb_group`, or `WANDB_RUN_GROUP=stage1` in front of `run_pair.sh`.
   - `gpu_check.sh` logs to group `gpu_check`.
5. **No network:** logging problems never stop training. If the server can't be reached, the run logs to `<results_path>/wandb/` instead. Upload it later with `wandb sync <results_path>/wandb/offline-run-*`.

**Moving a run between machines:**
1. Copy the run folder (or just `last.ckpt`) to the other machine.
2. Run the same command, with `--init_from <copied folder>`, `--precision` set for that machine and a matching `--batch_size`/`--grad_accum`.

For the Stage-0 check, `FROM=<copied gpu_check folder> bash tools/gpu_check.sh bf16 8` does this for both S models.

Weights, optimiser and EMA state are fp32, so nothing is lost. The GradScaler is kept for fp16 → fp16, re-initialised for bf16 → fp16, and dropped for fp16 → bf16.

**Stock MSST training:** DR-RoFormer also works with MSST's own `train.py`, which is fp16-only and does not save EMA or scaler state:

```bash
cd external/Music-Source-Separation-Training
python train.py --model_type dr_roformer --config_path configs/dr_project/dr_roformer/config_vocals_dr_roformer_S.yaml ...
```

## Evaluation and inference

These commands use stock MSST, run from `external/Music-Source-Separation-Training`.

**Validation set: SDR, SI-SDR, fullness and bleedless**
```bash
python valid.py --model_type dr_roformer --config_path configs/dr_project/dr_roformer/config_vocals_dr_roformer_S.yaml \
  --start_check_point /path/dr_roformer_ema_best.ckpt --valid_path /path/vocals2stem/valid \
  --metrics sdr si_sdr fullness bleedless
```

**Score a test or validation split** (song folders as written by `tools/prepare_data.py`). Run from the project root:
```bash
python tools/separate_songs.py --model_type dr_roformer --config_path configs/dr_roformer/config_vocals_dr_roformer_S.yaml \
  --checkpoint runs/drS_seed0/dr_roformer_ema_best.ckpt --songs /path/vocals2stem/test_musdb --out out/drS
python tools/evaluate.py --ref_dir /path/vocals2stem/test_musdb --est_dir out/drS --name drS \
  --est_dir_b out/baseS --name_b baseS --out results/test_drS_vs_baseS.json
```
`separate_songs.py` runs MSST's `inference.py` on the mixtures only, and writes `<song>/vocals.flac` + `<song>/instrumental.flac`. Plain `inference.py` on this layout would also separate the stem files and name every song "mixture".

**Separate your own songs** (a flat folder of audio files; `--extract_instrumental` also writes mixture − vocals)
```bash
python inference.py --model_type dr_roformer --config_path ... --start_check_point ... \
  --input_folder songs/ --store_dir out/ --extract_instrumental
```

**Metric definitions** (from MSST's code, `utils/metrics.py`):
- **SDR:** whole-track power ratio (uSDR-style).
- **Fullness / bleedless:** computed on a mel spectrogram (n_fft 4096, hop 1024, 512 mels) in dB with an 80 dB floor, from the difference d = estimate − reference.
  - bleedless = 100 / (1 + mean of the positive d);
  - fullness = 100 / (1 + mean |negative d|).
- **museval cSDR on MUSDB18-HQ test** (the papers' convention) needs `pip install museval`; see `TRAINING_PLAN.md`.

## Reproducing the M runs

Both M models were trained on one RTX PRO 6000 (96 GB) in bf16, micro-batch 16 × accumulation 2 (effective batch 32), 12,000 steps, seed 0, with data added on the same schedule for both (paper, Table 3):

| Steps | Training data |
|---|---|
| 0 - 2,648 | MUSDB18-HQ train + MoisesDB train (316 songs) |
| 2,648 - 3,551 | + Cambridge-MT songs kept after screening (442 songs in total) |
| 3,551 - 8,892 | + MedleyDB songs kept after screening (594 songs in total) |
| 8,892 - 12,000 | + unpaired vocal pools (`configs/pools/vocal_pools_M.yaml`) |

Each stage is one `train_resumable.py` call that resumes from `last.ckpt` and stops with `--stop_at_step <end of stage>`:

```bash
python msst_integration/train_resumable.py --model_type dr_roformer \
  --config_path configs/dr_roformer/config_vocals_dr_roformer_M.yaml \
  --data_path /data/musdb2stem/train /data/moisesdb2stem/train /data/cambridge2stem /data/medleydb2stem \
  --valid_path /data/moisesdb2stem/valid --results_path runs/drM_seed0 \
  --precision bf16 --batch_size 16 --grad_accum 2 --valid_every 250 --save_every 100 \
  --pools configs/pools/vocal_pools_M.yaml --resume auto --stop_at_step 12000
```

The baseline uses `--model_type mel_band_roformer --config_path configs/baseline/config_vocals_mel_band_roformer_M.yaml`. The song lists of every source are in `data_lists/`; the vocal sample pool is private, so an exact replay of the last stage is not possible.

## Profiling

```bash
python tools/profile_model.py --model_type dr_roformer --config_path configs/dr_roformer/config_vocals_dr_roformer_M.yaml \
  --chunk_seconds 8 --batch_size 4 --precision fp16 --device cuda --json prof_M_t4.json
```

It reports:
- parameters, total and per module;
- MACs per second of audio, counted with `torch.utils.flop_counter`;
- peak training memory and seconds per step for the given batch, chunk and precision.

Run it once on every new machine type before planning steps. `tools/gpu_check.sh` runs all of the following on a new machine:
- `tools/sdpa_check.py`: which SDPA attention kernels (flash, efficient, cuDNN, math) run on this GPU in fp16 and bf16, and how close each is to an fp32 reference.
- `tools/bench_data.py`: seconds per batch of MSST's data loader with the config's augmentations. Add `--concurrent 2` for two runs sharing one Kaggle machine.

## Ablation switches (`model:` section)

| Key | Values | Ablation (DESIGN.md §8) |
|---|---|---|
| `tokenizer` | `sfc` / `mel_bandsplit` | B1: SFC-CA vs band-split + per-band heads |
| `patch` | 4 / 2 / 1 | B2: temporal patching |
| `fusion` | `geglu` / `add` / `none` | B3: gated fusion |
| `fine_time_attn` | true / false | B4: time attention in the fine path |
| `body_ffn_conv_kernel` | 0 / k | B5: depthwise conv in body FFNs |
| `time_pos` | `rope` / `none` | B6: NoPE on the time axis |
| `body_time_experts`, `additive_residual`, `passes`, `registers` | | C1–C4 (DESIGN.md §5) |
| `qk_norm` | false / true | fp16-safety switch, if NaNs ever appear |

Each switch can be set in the YAML or on the command line with `--set`, for example `--set fusion=add`.

## Citation

```bibtex
@misc{gaillard2026drroformer,
  title     = {{DR-RoFormer}: A Dual-Rate {RoPE} Transformer for Vocal/Instrumental Separation,
               with Matched Short-Schedule Comparisons to {Mel-Band RoFormer}},
  author    = {Gaillard, Or{\`e}ne},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.25565823},
  url       = {https://doi.org/10.5281/zenodo.25565823},
  note      = {Preprint, version 2}
}
```

## Licences

- This project's code is MIT-licensed (`LICENSE`).
- The SFC-CA tokenizer is re-implemented from the paper (Saijo et al., arXiv 2602.08671); no code was copied.
- MSST is MIT (Roman Solovyev / ZFTurbo); `install_into_msst.py` adds four lines to its factory and changes one line in its Mel-Band RoFormer.
- Datasets keep their own licences (paper, Section 4.3); several are for non-commercial use only. No audio is included in this repository.

## Acknowledgements

Thanks to Nicolas Oulianov (Neural Analog) for the Google Cloud compute used for the 87M experiments.
