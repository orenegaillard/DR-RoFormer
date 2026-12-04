# Sourced by run_pair.sh / gpu_check.sh. DATA may name several prepared datasets (space-separated),
# e.g. DATA="/kaggle/input/musdb2stem /kaggle/input/moisesdb2stem"; every train/ and valid/ folder
# found up to 3 levels below each of them is used (Kaggle nests notebook outputs one level deeper).
data_dirs() {
  TRAIN_DIRS=(); VALID_DIRS=()
  local d x
  for d in $1; do
    [ -d "$d" ] || { echo "DATA: no folder $d" >&2; return 1; }
    while IFS= read -r x; do TRAIN_DIRS+=("$x"); done < <(find "$d" -maxdepth 3 -type d -name train | sort)
    while IFS= read -r x; do VALID_DIRS+=("$x"); done < <(find "$d" -maxdepth 3 -type d -name valid | sort)
  done
  [ ${#TRAIN_DIRS[@]} -gt 0 ] || { echo "DATA: no train/ folder under: $1" >&2; return 1; }
  echo "train: ${TRAIN_DIRS[*]}"
  echo "valid: ${VALID_DIRS[*]:-(none)}"
}
