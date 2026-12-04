#!/usr/bin/env bash
# Data checks on Kaggle, with a time stamp on every line group and a hard time limit on every step.
#   bash tools/data_check.sh cpu   # notebook with Accelerator: None (costs no GPU quota)
#                                  # = data loader speed + song-excerpt caching speed
#   bash tools/data_check.sh gpu   # GPU notebook: front-end ceiling test, sfc_S vs bandsplit_melS (max 45 min)
#   bash tools/data_check.sh all   # GPU notebook: loader speed, then the ceiling test (max ~80 min with setup)
# Launch it from a Python cell that streams the output (a %%bash cell shows nothing until it ends):
#   import subprocess; p = subprocess.Popen(["bash", "tools/data_check.sh", "cpu"], cwd="/kaggle/working/dr",
#       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
#   for line in p.stdout: print(line, end="", flush=True)
# Inputs: every attached dataset/notebook output that contains a split.json (tools/prepare_data.py output).
# Results: /kaggle/working/data_check/*.txt and *.json
set -uo pipefail
MODE="${1:-cpu}"
OUT="${OUT:-/kaggle/working/data_check}"
mkdir -p "$OUT"
T0=$(date +%s)
stamp() { echo "[$(( $(date +%s) - T0 )) s] $*"; }
export PYTHONUNBUFFERED=1

INPUT="${INPUT:-/kaggle/input}"
if [ -z "${SKIP_SETUP:-}" ]; then
stamp "setup (max 15 min)"
timeout 15m bash tools/setup_env.sh > "$OUT/setup.log" 2>&1 || { stamp "SETUP FAILED"; tail -20 "$OUT/setup.log"; exit 1; }
tail -1 "$OUT/setup.log"
fi
echo "cpus: $(nproc) | RAM: $(free -g | awk '/Mem:/ {print $2 " GB"}')"
source tools/data_dirs.sh
DATA="$(find "$INPUT" -maxdepth 6 -name split.json -exec dirname {} \; 2>/dev/null | tr '\n' ' ')"
stamp "DATA = $DATA"
data_dirs "$DATA" || exit 1
for d in "${TRAIN_DIRS[@]}"; do echo "  $(ls "$d" | wc -l) songs in $d"; done

loader_speed() {
  stamp "data loader speed, MSST loader with the DR-S config (max 20 min)"
  timeout 20m python tools/bench_data.py --config_path configs/dr_roformer/config_vocals_dr_roformer_S.yaml \
    --data_path "${TRAIN_DIRS[@]}" --batch_size 8 --num_workers 2 4 --batches 20 --json "$OUT/data_bench.json" 2>&1 \
    | grep -v -i -E "warning|warn\(" | tee "$OUT/data_bench.txt"
  [ "${PIPESTATUS[0]}" = 124 ] && stamp "DATA LOADER CHECK TIMED OUT after 20 min (too slow: tell Claude)"
}
ceiling_gpu() {
  stamp "front-end ceiling test: sfc_S vs bandsplit_melS, 1500 steps each (max 45 min)"
  timeout 45m python tools/bottleneck_test.py --data_path "${TRAIN_DIRS[@]}" --configs sfc_S bandsplit_melS \
    --device ${CEIL_DEVICE:-cuda} --steps ${CEIL_STEPS:-1500} --batch 4 --seconds 2 --json "$OUT/bottleneck.json" 2>&1 \
    | grep -v -i -E "warning|warn\(" | tee "$OUT/bottleneck.txt"
  [ "${PIPESTATUS[0]}" = 124 ] && stamp "CEILING TEST TIMED OUT after 45 min (tell Claude)"
}
case "$MODE" in
  cpu)
    loader_speed
    stamp "song-excerpt caching used by the ceiling test (max 15 min)"
    timeout 15m python tools/bottleneck_test.py --data_path "${TRAIN_DIRS[@]}" --configs sfc_S --steps 1 --batch 1 \
      --seconds 2 --eval_batches 1 --device cpu 2>&1 | grep -v -i -E "warning|warn\(" | tee "$OUT/excerpt_cache.txt"
    [ "${PIPESTATUS[0]}" = 124 ] && stamp "CACHING TIMED OUT after 15 min (too slow: tell Claude)" ;;
  gpu) ceiling_gpu ;;
  all) loader_speed; ceiling_gpu ;;
  *) echo "usage: bash tools/data_check.sh cpu|gpu|all"; exit 2 ;;
esac
stamp "done. Results in $OUT"
