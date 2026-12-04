#!/usr/bin/env bash
# Two training runs at once, one per GPU (Kaggle "GPU T4 x2"), each with its own log; waits for both.
# TRAINING_PLAN.md Stage 1 (DR-RoFormer-S vs Mel-RoFormer-S) and Stage 3 (ablation pairs).
#
#   DATA="/kaggle/input/musdb2stem /kaggle/input/moisesdb2stem" SEED=0 bash tools/run_pair.sh \
#     "dr_roformer configs/dr_roformer/config_vocals_dr_roformer_S.yaml drS_seed0" \
#     "mel_band_roformer configs/baseline/config_vocals_mel_band_roformer_S.yaml baseS_seed0"
#
# Each argument: "<model_type> <config> <run name> [more train_resumable.py args, e.g. --set fusion=add]".
# Next session: PREV=<folder holding the previous session's runs> continues every run from PREV/<run name>.
# Env (defaults): RUNS (/kaggle/working/runs), PREC (fp16), MB (8), ACCUM (1), SEED (0), WORKERS (2),
#   GPU_A (0) and GPU_B (1): the GPU of each run (one big GPU: GPU_B=0 runs both on it at once),
#   BUDGET_MIN (680), VALID_EVERY (2000), SAVE_EVERY (250), EXTRA (added to both runs, e.g. "--total_steps 12000").
# Live curves: with WANDB_API_KEY set (or a Kaggle secret of that name) both runs stream to wandb.ai,
#   one W&B run per run name; WANDB_RUN_GROUP=stage1 groups them (README, "Live progress on wandb.ai").
set -uo pipefail
export PYTHONUNBUFFERED=1   # training logs reach the files (and the 10-min progress lines) immediately
DATA=${DATA:?set DATA to the prepared dataset folder(s) holding train/ and valid/}
source "$(dirname "$0")/data_dirs.sh"
data_dirs "$DATA" || exit 2
[ ${#VALID_DIRS[@]} -gt 0 ] || { echo "no valid/ folder under DATA (the MoisesDB dataset holds it)"; exit 2; }
RUNS=${RUNS:-/kaggle/working/runs}
PREC=${PREC:-fp16}; MB=${MB:-8}; ACCUM=${ACCUM:-1}; SEED=${SEED:-0}; WORKERS=${WORKERS:-2}
BUDGET_MIN=${BUDGET_MIN:-680}; VALID_EVERY=${VALID_EVERY:-2000}; SAVE_EVERY=${SAVE_EVERY:-250}; EXTRA=${EXTRA:-}
[ $# -ge 1 ] && [ $# -le 2 ] || { echo "usage: bash tools/run_pair.sh \"<model_type> <config> <name> [args]\" [\"...\"]  (1 or 2 runs)"; exit 2; }
mkdir -p "$RUNS"
PIDS=(); NAMES=()

launch() {  # <gpu> "<model_type> <config> <name> [args...]"
  local gpu=$1
  set -- $2
  local mt=$1 cfg=$2 name=$3
  shift 3
  local init=""
  if [ -n "${PREV:-}" ] && [ -f "$PREV/$name/last.ckpt" ]; then init="--init_from $PREV/$name"; fi
  echo "GPU $gpu: $name ($mt, $cfg) $init $* $EXTRA -> $RUNS/$name.log"
  CUDA_VISIBLE_DEVICES=$gpu python msst_integration/train_resumable.py --model_type "$mt" --config_path "$cfg" \
    --data_path "${TRAIN_DIRS[@]}" --valid_path "${VALID_DIRS[@]}" --results_path "$RUNS/$name" $init \
    --precision "$PREC" --batch_size "$MB" --grad_accum "$ACCUM" --seed "$SEED" --num_workers "$WORKERS" \
    --save_every "$SAVE_EVERY" --valid_every "$VALID_EVERY" --time_budget_min "$BUDGET_MIN" --resume auto "$@" $EXTRA \
    >> "$RUNS/$name.log" 2>&1 &   # append: a relaunch after a preemption keeps the previous session's log
  PIDS+=($!); NAMES+=("$name")
}

launch "${GPU_A:-0}" "$1"
[ $# -lt 2 ] || launch "${GPU_B:-1}" "$2"

# GCE Spot: the metadata flag "preempted" turns TRUE at the preemption notice, ~30 s before power-off. SIGTERM the two
# trainers right then (they save last.ckpt and exit) instead of relying on the OS shutdown's signals, which killed both
# runs unsaved twice on 2026-12-01. Not on GCE (no metadata server): nothing happens.
preempt_watch() {
  local url=http://metadata.google.internal/computeMetadata/v1/instance/preempted v
  curl -s -m 3 -H "Metadata-Flavor: Google" "$url" >/dev/null 2>&1 || return 0
  echo "preemption watcher on (GCE metadata)"
  while :; do
    v=$(curl -s -m 3700 -H "Metadata-Flavor: Google" "$url?wait_for_change=true&timeout_sec=3600" 2>/dev/null) || { sleep 5; continue; }
    if [ "$v" = TRUE ]; then
      echo "$(date -u +%FT%T) preemption notice: SIGTERM to the trainers ${PIDS[*]}"
      kill -TERM "${PIDS[@]}" 2>/dev/null
      return 0
    fi
  done
}
preempt_watch &
WATCH=$!
tick=0
while :; do
  alive=0
  for p in "${PIDS[@]}"; do kill -0 "$p" 2>/dev/null && alive=1; done
  [ $alive = 1 ] || break
  sleep 60; tick=$((tick + 1))
  if [ $((tick % 10)) = 0 ]; then         # progress every 10 minutes
    for n in "${NAMES[@]}"; do echo "[$n] $(grep -ah '^{"step"\|^\[valid\]' "$RUNS/$n.log" | tail -n 1)"; done
  fi
done
kill "$WATCH" 2>/dev/null; wait "$WATCH" 2>/dev/null
rc=0
for i in "${!PIDS[@]}"; do
  wait "${PIDS[$i]}"; s=$?
  echo "${NAMES[$i]}: exit $s; last lines:"; tail -n 3 "$RUNS/${NAMES[$i]}.log"
  [ $s = 0 ] || rc=1
done
exit $rc
