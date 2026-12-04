#!/usr/bin/env bash
# Stage-0 machine qualification (TRAINING_PLAN.md §1). Run from a WRITABLE copy of the project:
#   bash tools/gpu_check.sh fp16 8                          # Kaggle T4: precision, S micro-batch
#   bash tools/gpu_check.sh bf16 8                          # Colab G4 / vast.ai
#   DATA="/kaggle/input/musdb2stem /kaggle/input/moisesdb2stem" bash tools/gpu_check.sh fp16 8   # + real data loader
#   FROM=/path/to/gpu_check/<other-host>_fp16 bash tools/gpu_check.sh bf16 8
#       ^ definition-of-done move: resumes the other machine's 300-step checkpoints in this precision
# Writes gpu_check/<host>_<precision>/: GPU info, pytest log, SDPA kernel check, profiles, training logs.
set -euo pipefail
PREC="${1:-fp16}"
MB_S="${2:-8}"
EFF=${EFF:-8}; ACC=$((EFF / MB_S))       # effective batch (S configs: 8 since Stage 1) on every machine
[ "$ACC" -ge 1 ] && [ $((ACC * MB_S)) = "$EFF" ] || { echo "micro-batch $MB_S must divide EFF=$EFF"; exit 2; }
bash tools/setup_env.sh                  # pinned MSST + packages + registration (refuses a read-only folder)
OUT="gpu_check/$(hostname)_${PREC}"
mkdir -p "$OUT"
nvidia-smi --query-gpu=name,compute_cap,memory.total,driver_version --format=csv | tee "$OUT/gpu.txt"
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.version.cuda, 'capability', torch.cuda.get_device_capability(0), 'arch_list', torch.cuda.get_arch_list())" | tee -a "$OUT/gpu.txt"
echo "cpus $(nproc 2>/dev/null || echo '?')" | tee -a "$OUT/gpu.txt"

python -m pytest tests -q -rs -p no:warnings > "$OUT/pytest.txt" 2>&1 && echo "pytest passed" || echo "PYTEST FAILED (see $OUT/pytest.txt)"
tail -3 "$OUT/pytest.txt"
python tools/sdpa_check.py --json "$OUT/sdpa.json" 2>&1 | tee "$OUT/sdpa.txt" || echo "SDPA CHECK FAILED"

set +u                                   # bash: word splitting of the spec strings below
for spec in "dr_roformer configs/dr_roformer/config_vocals_dr_roformer_S.yaml $MB_S drS" \
            "mel_band_roformer configs/baseline/config_vocals_mel_band_roformer_S.yaml $MB_S baseS" \
            "dr_roformer configs/dr_roformer/config_vocals_dr_roformer_M.yaml 4 drM" \
            "mel_band_roformer configs/baseline/config_vocals_mel_band_roformer_M.yaml 4 baseM"; do
  set -- $spec
  python tools/profile_model.py --model_type "$1" --config_path "$2" --batch_size "$3" --chunk_seconds 8 \
    --precision "$PREC" --device cuda --json "$OUT/profile_$4.json" > "$OUT/profile_$4.log" 2>&1 \
    && echo "profiled $4" || echo "PROFILE FAILED $4 (see $OUT/profile_$4.log)"
done

if [ -n "${DATA:-}" ]; then
  source tools/data_dirs.sh
  data_dirs "$DATA"
  python tools/bench_data.py --config_path configs/dr_roformer/config_vocals_dr_roformer_S.yaml \
    --data_path "${TRAIN_DIRS[@]}" --batch_size "$MB_S" --num_workers 2 4 --batches 30 --json "$OUT/data_bench.json" \
    > "$OUT/data_bench.log" 2>&1 && grep "num_workers" "$OUT/data_bench.log" || echo "DATA BENCH FAILED (see $OUT/data_bench.log)"
  # tokenizer capacity ceiling on real songs (TRAINING_PLAN Stage 0, step 5)
  python tools/bottleneck_test.py --data_path "${TRAIN_DIRS[@]}" --device cuda --steps 1500 --batch 4 --seconds 2 \
    --json "$OUT/bottleneck.json" > "$OUT/bottleneck.log" 2>&1 && cat "$OUT/bottleneck.log" \
    || echo "BOTTLENECK TEST FAILED (see $OUT/bottleneck.log)"
fi

# two 12-s synthetic songs, so validation (MSST valid.py, its CUDA inference path) also runs on this GPU
python - "$OUT/synth_valid" <<'EOF'
import os, sys
import numpy as np, soundfile as sf
root, sr = sys.argv[1], 44100
for i in range(2):
    d = os.path.join(root, f"synth{i}")
    os.makedirs(d, exist_ok=True)
    t = np.arange(12 * sr) / sr
    v = 0.2 * sum(np.sin(2 * np.pi * (180 + 60 * i) * k * t) / k for k in range(1, 6)) * (np.sin(2 * np.pi * 0.3 * t) > -0.3)
    v = np.stack([v, 0.9 * v], 1).astype(np.float32)
    o = (0.05 * np.random.default_rng(i).standard_normal(v.shape)).astype(np.float32)
    for name, x in (("vocals", v), ("other", o), ("mixture", v + o)):
        sf.write(os.path.join(d, f"{name}.flac"), x, sr, subtype="PCM_24")
EOF

for spec in "dr_roformer configs/dr_roformer/config_vocals_dr_roformer_S.yaml drS" \
            "mel_band_roformer configs/baseline/config_vocals_mel_band_roformer_S.yaml baseS"; do
  set -- $spec
  INIT=""
  if [ -n "${FROM:-}" ]; then INIT="--init_from $FROM/run_$3"; fi
  python msst_integration/train_resumable.py --model_type "$1" --config_path "$2" --synthetic $INIT \
    --valid_path "$OUT/synth_valid" --valid_every 150 --metrics sdr fullness bleedless \
    --wandb_group gpu_check --wandb_name "check_$3" \
    --results_path "$OUT/run_$3" --precision "$PREC" --batch_size "$MB_S" --grad_accum "$ACC" \
    --total_steps 30000 --max_steps_this_session 300 --save_every 100 --log_every 50 --resume auto \
    > "$OUT/train_$3.log" 2>&1 && echo "trained $3 (300 steps)" || echo "TRAIN FAILED $3 (see $OUT/train_$3.log)"
done
set -u

python - "$OUT" <<'EOF'
import glob, json, os, sys
out = sys.argv[1]
print("\n==== summary:", out)
for f in sorted(glob.glob(os.path.join(out, "profile_*.json"))):
    r = json.load(open(f))
    print(f"  {os.path.basename(f)[8:-5]:6s} {r['params_M']:6.1f}M  {r['gmacs_per_second_audio']:6.1f} GMAC/s  "
          f"batch {r.get('batch_size')}: {r.get('sec_per_step', float('nan')):.3f} s/step, peak {r.get('peak_mem_gb') or 0:.1f} GB")
for name in ("drS", "baseS"):
    log = os.path.join(out, f"run_{name}", "train_log.jsonl")
    if not os.path.isfile(log):
        print(f"  {name}: no training log"); continue
    rows = [json.loads(l) for l in open(log) if l.strip()]
    recs = [r for r in rows if "loss" in r]
    valids = [r["valid"] for r in rows if "valid" in r]
    text = open(os.path.join(out, f"train_{name}.log")).read().splitlines()
    resumed = [l.strip() for l in text if l.startswith("resumed from")]
    smoke = [l.strip() for l in text if l.startswith("[valid-smoke]")]
    last = recs[-1] if recs else {}
    print(f"  {name}: step {last.get('step')}, loss {last.get('loss', float('nan')):.3f}, non-finite {last.get('nonfinite')}, "
          f"{last.get('sec_per_step', float('nan')):.3f} s/step, peak {last.get('max_mem_gb') or 0:.1f} GB"
          + (f" | {resumed[-1]}" if resumed else ""))
    print(f"         validation: {'smoke OK' if smoke else 'NO smoke line'}; last {valids[-1] if valids else 'none'}")
print(f"Next: copy {out} to the other machine and run there with FROM=<that copy> (other precision).")
EOF
