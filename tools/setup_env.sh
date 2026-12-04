#!/usr/bin/env bash
# Prepare a GPU machine (Kaggle, Colab, vast.ai) for training: MSST at the pinned commit, the Python
# packages MSST's loader / validation need (versions tested locally), and DR-RoFormer registered in MSST.
# Run from a WRITABLE copy of the project; takes about 1-2 minutes. Idempotent.
#   bash tools/setup_env.sh
set -euo pipefail
if ! touch .setup_write_test 2>/dev/null; then
  echo "This folder is read-only (e.g. /kaggle/input). Copy the project somewhere writable first:"
  echo "  cp -r \"$(pwd)\" /kaggle/working/dr && cd /kaggle/working/dr"
  exit 1
fi
rm -f .setup_write_test
MSST="${MSST_ROOT:-external/Music-Source-Separation-Training}"
MSST_COMMIT=1523206d12a521bdb20673726562524cf0f9635b     # the MSST commit the tests were run against

if [ ! -f "$MSST/utils/settings.py" ]; then  # pinned: the baseline must not change between sessions
  rm -rf "$MSST"; mkdir -p "$MSST"
  git -C "$MSST" init -q
  git -C "$MSST" remote add origin https://github.com/ZFTurbo/Music-Source-Separation-Training
  git -C "$MSST" fetch -q --depth 1 origin "$MSST_COMMIT" && git -C "$MSST" checkout -q FETCH_HEAD \
    || { rm -rf "$MSST"; git clone -q https://github.com/ZFTurbo/Music-Source-Separation-Training "$MSST" \
         && git -C "$MSST" checkout -q "$MSST_COMMIT"; }
fi
if [ -n "${SKIP_PIP:-}" ]; then
  echo "packages: from uv.lock (uv sync), pip step skipped"
else
  # Install into the Python that will train: a bare `pip` can belong to another Python (uv venvs have no pip).
  if python -m pip --version >/dev/null 2>&1; then PIP="python -m pip"
  elif command -v uv >/dev/null 2>&1; then PIP="uv pip"
  else echo "no pip for $(command -v python)"; exit 1; fi
  # audiomentations caps librosa below 1.0; MSST's own pin (audiomentations 0.24.0) would force librosa 0.9.2
  # tqdm / torch_log_wmse are imported at file level by MSST (valid.py, utils/losses.py); Kaggle and Colab ship some of these,
  # a bare uv venv (GCP) does not
  $PIP install -q einops rotary_embedding_torch==0.3.5 beartype==0.14.1 ml_collections omegaconf==2.2.3 auraloss \
    tqdm pandas scipy "torch_log_wmse>=0.3.1" "torch_l1_snr>=0.1.2" \
    soundfile "librosa<1.0" audiomentations==0.43.1 pedalboard==0.9.26 matplotlib pytest wandb==0.31.2 2>&1 | tail -3 || true
fi
python msst_integration/install_into_msst.py
python -c "import torch, audiomentations, pedalboard, matplotlib; print('setup OK | torch', torch.__version__, '| cuda', torch.version.cuda, '| GPUs', torch.cuda.device_count())"
python -c "import sys; sys.path.insert(0, 'msst_integration'); from wandb_logger import find_api_key; k = find_api_key(); print('wandb: API key from ' + k if k else 'wandb: no API key found, live logging off (see README: Live progress on wandb.ai)')"
