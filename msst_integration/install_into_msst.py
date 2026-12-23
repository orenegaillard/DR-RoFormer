#!/usr/bin/env python3
"""Register DR-RoFormer in an MSST checkout (idempotent).

  * copies (or symlinks, --symlink) ./dr_roformer -> <msst>/models/dr_roformer
  * adds `model_type: dr_roformer` to utils/settings.py:get_model_from_config
  * adds 'dr_roformer' to INTERNAL_LOSS_MODELS (the model computes its own L1 + multi-STFT loss,
    exactly like MSST's mel_band_roformer)
  * adds `model_type: mel_roformer_official_loss` (baseline #2: MSST's official Mel-RoFormer + the same loss,
    dr_roformer/official_mel.py) to the factory and INTERNAL_LOSS_MODELS
  * copies ./configs/* -> <msst>/configs/dr_project/
  * makes MSST's Mel-Band RoFormer and BS-RoFormer bf16-safe (one-line upcast before view_as_complex; see BF16_*)

Usage: python msst_integration/install_into_msst.py [--msst_root PATH] [--symlink]
"""
import argparse
import os
import shutil
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.dirname(HERE)

FACTORY_ANCHOR = "    elif model_type == 'mel_band_roformer':\n"
FACTORY_ENTRY = ("    elif model_type == 'dr_roformer':\n"
                 "        from models.dr_roformer import DRRoFormer\n"
                 "        model = DRRoFormer(**dict(config.model))\n")
LOSS_ANCHOR = "        'mel_band_roformer',\n"
OFFICIAL_FACTORY_ENTRY = ("    elif model_type == 'mel_roformer_official_loss':\n"
                          "        from models.dr_roformer.official_mel import MelRoFormerOfficialLoss\n"
                          "        model = MelRoFormerOfficialLoss(**dict(config.model))\n")
OFFICIAL_LOSS_ENTRY = "        'mel_roformer_official_loss',\n"
LEVEL_FACTORY_ENTRY = ("    elif model_type == 'mel_band_roformer_level':\n"
                       "        from models.dr_roformer.level_mel import MelBandRoformerLevelAware\n"
                       "        model = MelBandRoformerLevelAware(**dict(config.model))\n")
LEVEL_LOSS_ENTRY = "        'mel_band_roformer_level',\n"
# bf16 fix for the baseline: torch.view_as_complex rejects bfloat16, so MSST's Mel-Band RoFormer
# crashes under bf16 autocast (MSST itself only uses fp16 AMP). Upcasting the masks to fp32 first
# is numerically a no-op here: the next line casts them to complex64 anyway.
BF16_FILE = os.path.join("models", "bs_roformer", "mel_band_roformer.py")
BF16_OLD = "        masks = torch.view_as_complex(masks)\n"
BF16_NEW = "        masks = torch.view_as_complex(masks.float())  # dr_project: bf16-safe (view_as_complex rejects bf16)\n"
# Same one-line upcast for MSST's BS-RoFormer (baseline 2, configs/baseline/config_vocals_bs_roformer_S30.yaml): it hit
# the same crash on the first bf16 run, 2026-12-15 (variable named `mask` there).
BF16_BS_FILE = os.path.join("models", "bs_roformer", "bs_roformer.py")
BF16_BS_OLD = "        mask = torch.view_as_complex(mask)\n"
BF16_BS_NEW = "        mask = torch.view_as_complex(mask.float())  # dr_project: bf16-safe (view_as_complex rejects bf16)\n"
LOSS_ENTRY = "        'dr_roformer',\n"
# The MSST commit every test ran against. Matched comparisons need the same baseline code in every
# session, so a different checkout gets a loud warning (tools/gpu_check.sh pins this commit).
TESTED_MSST_COMMIT = "1523206d12a521bdb20673726562524cf0f9635b"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--msst_root", default=os.environ.get("MSST_ROOT", os.path.join(PROJECT, "external", "Music-Source-Separation-Training")))
    p.add_argument("--symlink", action="store_true", help="symlink the package instead of copying (local development)")
    a = p.parse_args()
    root = os.path.abspath(a.msst_root)
    settings = os.path.join(root, "utils", "settings.py")
    assert os.path.exists(settings), f"not an MSST checkout: {root}"
    try:
        head = subprocess.run(["git", "-C", root, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    except OSError:
        head = ""
    if head != TESTED_MSST_COMMIT:
        print(f"WARNING: MSST checkout is at {head or 'an unknown commit'}, not the tested {TESTED_MSST_COMMIT[:8]}. "
              f"Keep one commit for a whole comparison: git -C {root} checkout {TESTED_MSST_COMMIT}")

    dst = os.path.join(root, "models", "dr_roformer")
    if os.path.islink(dst) or os.path.isfile(dst):
        os.remove(dst)
    elif os.path.isdir(dst):
        shutil.rmtree(dst)
    src = os.path.join(PROJECT, "dr_roformer")
    if a.symlink:
        os.symlink(src, dst)
    else:
        shutil.copytree(src, dst, ignore=shutil.ignore_patterns("__pycache__"))

    s = open(settings).read()
    if "model_type == 'dr_roformer'" not in s:
        assert FACTORY_ANCHOR in s, "factory anchor not found: MSST changed, patch by hand"
        s = s.replace(FACTORY_ANCHOR, FACTORY_ENTRY + FACTORY_ANCHOR, 1)
    if LOSS_ENTRY not in s:
        assert LOSS_ANCHOR in s, "INTERNAL_LOSS_MODELS anchor not found"
        s = s.replace(LOSS_ANCHOR, LOSS_ANCHOR + LOSS_ENTRY, 1)
    if "model_type == 'mel_roformer_official_loss'" not in s:
        s = s.replace(FACTORY_ANCHOR, OFFICIAL_FACTORY_ENTRY + FACTORY_ANCHOR, 1)
    if OFFICIAL_LOSS_ENTRY not in s:
        s = s.replace(LOSS_ANCHOR, LOSS_ANCHOR + OFFICIAL_LOSS_ENTRY, 1)
    if "model_type == 'mel_band_roformer_level'" not in s:
        s = s.replace(FACTORY_ANCHOR, LEVEL_FACTORY_ENTRY + FACTORY_ANCHOR, 1)
    if LEVEL_LOSS_ENTRY not in s:
        s = s.replace(LOSS_ANCHOR, LOSS_ANCHOR + LEVEL_LOSS_ENTRY, 1)
    open(settings, "w").write(s)

    mb = os.path.join(root, BF16_FILE)
    t = open(mb).read()
    if BF16_NEW not in t:
        assert BF16_OLD in t, f"bf16 patch anchor not found in {BF16_FILE}"
        open(mb, "w").write(t.replace(BF16_OLD, BF16_NEW, 1))
    bs = os.path.join(root, BF16_BS_FILE)
    t = open(bs).read()
    if BF16_BS_NEW not in t:
        assert BF16_BS_OLD in t, f"bf16 patch anchor not found in {BF16_BS_FILE}"
        open(bs, "w").write(t.replace(BF16_BS_OLD, BF16_BS_NEW, 1))

    cfg_dst = os.path.join(root, "configs", "dr_project")
    if os.path.isdir(os.path.join(PROJECT, "configs")):
        shutil.copytree(os.path.join(PROJECT, "configs"), cfg_dst, dirs_exist_ok=True)
    print(f"DR-RoFormer installed into {root} ({'symlink' if a.symlink else 'copy'}); configs in {cfg_dst}")


if __name__ == "__main__":
    main()
