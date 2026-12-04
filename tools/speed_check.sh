#!/usr/bin/env bash
# Where does DR-RoFormer's training time go, and does sfc_attn=sdpa fix it? (~15-20 min on a T4)
# Run from a WRITABLE copy of the project:
#   bash tools/speed_check.sh fp16 8          # Kaggle T4
#   bash tools/speed_check.sh bf16 16         # G4 / A100 / L4 (bf16)
# Writes speed_check/<host>_<precision>/: SDPA kernel check (incl. SFC attention), per-stage
# timings (JSON) and top GPU kernels (TXT) for DR-S (manual vs sdpa; sdpa with 256-frame SFC chunks),
# base-S, DR-M (manual vs sdpa).
set -euo pipefail
PREC="${1:-fp16}"
MB_S="${2:-8}"
MB_M=$(( MB_S / 2 ))
bash tools/setup_env.sh
OUT="speed_check/$(hostname)_${PREC}"
mkdir -p "$OUT"
nvidia-smi --query-gpu=name,compute_cap,memory.total --format=csv | tee "$OUT/gpu.txt"
python tools/sdpa_check.py --json "$OUT/sdpa.json" 2>&1 | grep -v Warning | tee "$OUT/sdpa.txt" || echo "SDPA CHECK FAILED"

set +u
for spec in "dr_roformer configs/dr_roformer/config_vocals_dr_roformer_S.yaml $MB_S drS --sfc_attn manual sdpa" \
            "dr_roformer configs/dr_roformer/config_vocals_dr_roformer_S.yaml $MB_S drS_chunk256 --sfc_attn sdpa --set sfc_chunk_frames=256" \
            "mel_band_roformer configs/baseline/config_vocals_mel_band_roformer_S.yaml $MB_S baseS" \
            "dr_roformer configs/dr_roformer/config_vocals_dr_roformer_M.yaml $MB_M drM --sfc_attn manual sdpa"; do
  set -- $spec
  mt=$1 cfg=$2 mb=$3 name=$4
  shift 4
  python tools/module_timing.py --model_type "$mt" --config_path "$cfg" --batch_size "$mb" --precision "$PREC" \
    --device cuda "$@" --json "$OUT/timing_$name.json" --kernels_txt "$OUT/kernels_$name.txt" \
    > "$OUT/timing_$name.log" 2>&1 && echo "timed $name" || echo "TIMING FAILED $name (see $OUT/timing_$name.log)"
done
set -u

python - "$OUT" <<'EOF'
import glob, json, os, sys
out = sys.argv[1]
print("\n==== speed summary:", out, "(ms per micro-batch, forward+backward)")
for f in sorted(glob.glob(os.path.join(out, "timing_*.json"))):
    r = json.load(open(f))
    name = os.path.basename(f)[7:-5]
    print(f"  -- {name}: {r['params_M']:.1f}M params, batch {r['batch_size']}, {r.get('gpu', r['device'])}")
    for var, st in r["variants"].items():
        if "error" in st:
            print(f"  {name:6s} {var:8s} FAILED: {st['error']}"); continue
        stages = "  ".join(f"{k} {v.get('fwd_bwd_ms', v.get('fwd_ms'))}" for k, v in st.items()
                           if isinstance(v, dict) and k != "full")
        print(f"  {name:6s} {var:8s} full {st['full']['fwd_bwd_ms']:8.1f} ms, peak {st['full']['peak_gb']} GB, "
              f"finite {st.get('finite')} | {stages}")
    if "grad_max_rel_diff" in r:
        print(f"  {name:6s} manual vs sdpa gradients: max rel diff {r['grad_max_rel_diff']:.2e}")
print(f"Send back the whole {out} folder (zip it).")
EOF
