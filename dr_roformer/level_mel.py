# Level-aware Mel-Band RoFormer (paper v2, experiment E3 of results/claude_credits/paper_review/meta.md). Original code, MIT.
# MSST's mel_band_roformer (MIT) is imported unchanged; only its BandSplit is replaced.
#
# Why: MSST's BandSplit RMS-normalises every band of every frame before its Linear, so the network never sees how loud
# a band is, only its shape. DR-RoFormer's SFC tokenizer keeps the level (input_norm std over the whole chunk). E3 asks
# whether that alone explains part of the DR-S vs Mel-S gap (bleedless / leakage especially).
# Change: each band token gets  + v_band * log10(rms_band + 1e-5)  (rms over that band's inputs in this frame, computed in
# fp32), i.e. the log band RMS appended to the band's input as one more feature. v_band starts at zero, so at step 0 the
# network computes exactly the stock Mel-RoFormer's function; everything else (config, loss, recipe) is the baseline's.
# Importing it needs the MSST root on sys.path (as dr_roformer/official_mel.py).
from __future__ import annotations

import torch
from torch import nn

from models.bs_roformer.mel_band_roformer import BandSplit, MelBandRoformer


class LevelAwareBandSplit(nn.Module):
    def __init__(self, base: BandSplit, dim: int):
        super().__init__()
        self.dim_inputs = base.dim_inputs
        self.to_features = base.to_features            # same modules, same state-dict keys as the stock BandSplit
        self.level_proj = nn.Parameter(torch.zeros(len(self.dim_inputs), dim))

    def forward(self, x):
        outs = []
        for i, (part, to_feature) in enumerate(zip(x.split(self.dim_inputs, dim=-1), self.to_features)):
            level = torch.log10(part.float().pow(2).mean(-1, keepdim=True).sqrt() + 1e-5)   # [..., 1], about -5..1
            y = to_feature(part)
            outs.append(y + (level * self.level_proj[i].float()).to(y.dtype))
        return torch.stack(outs, dim=-2)


class MelBandRoformerLevelAware(MelBandRoformer):
    """MSST mel_band_roformer + one log band RMS feature per band token (zero-initialised). Same constructor and
    forward as the parent; registered in MSST as model_type 'mel_band_roformer_level' (install_into_msst.py)."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        dim = kwargs.get("dim", args[0] if args else None)
        self.band_split = LevelAwareBandSplit(self.band_split, dim)
