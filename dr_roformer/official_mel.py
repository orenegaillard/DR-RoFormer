# MSST's "official" Mel-RoFormer with the training loss of MSST's mel_band_roformer.
# Original code (MIT). The network itself is MSST's models/BSRoFormer_official/melroformer.py (MIT, MSST PR #269),
# imported unchanged; only forward() is restated here so it can (a) take a target and return the loss and
# (b) checkpoint the transformer blocks. The maths of forward() is identical to the parent's (tested).
#
# Why (session 15, 2026-12-05): the first matched baseline was MSST's lucidrains-derived `mel_band_roformer`.
# Community reports (becruily) say the official implementation trains better, so the long matched run uses
# this one. It lives inside the dr_roformer package only so the MSST factory can import it; importing it needs
# the MSST root on sys.path (dr_roformer/__init__.py does not import it).
#
# State-dict keys are those of the stock MelRoFormer, so exported weights load with MSST's `mel_roformer_official`
# once the extra keys below (multi_stft_*, use_torch_checkpoint) are removed from the model section.
from __future__ import annotations

from typing import Optional, Sequence

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from models.BSRoFormer_official.melroformer import MelRoFormer


class MelRoFormerOfficialLoss(MelRoFormer):
    """forward(mix) -> separated [B, C, L]; forward(mix, target) -> loss.

    Loss = L1(wave) + w * sum_r L1(complex STFT_r), exactly as MSST's mel_band_roformer and DR-RoFormer
    (n_fft = max(r, window_size), hann(r), hop multi_stft_hop_size), computed in fp32.
    target: [B, 1, C, L] (MSST with training.target_instrument) or [B, C, L]."""

    def __init__(self, *, input_channels: int = 2, output_channels: int = 2, depth: int, num_feature: int,
                 window_size: int, hop_size: int, mel_bands: int,
                 multi_stft_resolution_loss_weight: float = 1.0,
                 multi_stft_resolutions_window_sizes: Sequence[int] = (4096, 2048, 1024, 512, 256),
                 multi_stft_hop_size: int = 147, multi_stft_normalized: bool = False,
                 use_torch_checkpoint: bool = False):
        super().__init__(input_channels=input_channels, output_channels=output_channels, depth=depth,
                         num_feature=num_feature, window_size=window_size, hop_size=hop_size, mel_bands=mel_bands)
        self.window_size = window_size
        self.mr_weight = float(multi_stft_resolution_loss_weight)
        self.mr_windows = tuple(int(w) for w in multi_stft_resolutions_window_sizes)
        self.mr_hop, self.mr_normalized = int(multi_stft_hop_size), bool(multi_stft_normalized)
        self.use_torch_checkpoint = bool(use_torch_checkpoint)

    @staticmethod
    def _block(block, x, rot_t, rot_k, b: int, t: int, k: int, d: int):
        # same reshapes as MelRoFormer.forward
        x = block.transform_t(x.permute(0, 2, 1, 3).contiguous().reshape(b * k, t, d), rot_t)
        x = block.transform_k(x.view(b, k, t, d).permute(0, 2, 1, 3).contiguous().reshape(b * t, k, d), rot_k)
        return x.view(b, t, k, d)

    def separate(self, mix: torch.Tensor) -> torch.Tensor:
        dev = mix.device.type            # the parent hard-codes "cuda"; identical there, also correct on CPU/MPS
        batch_size = mix.shape[0]
        with torch.autocast(device_type=dev, enabled=False):
            complex_spec = self.stft(mix.float())
        real = complex_spec.real.transpose(2, 3)
        imag = complex_spec.imag.transpose(2, 3)
        band_input = torch.cat((real, imag), dim=1)[..., :-1]
        x = self.multi_band_transform(band_input)
        b, t, k, d = batch_size, *x.shape[1:]
        for block in self.transformer_stack:
            if self.use_torch_checkpoint and self.training and torch.is_grad_enabled():
                x = checkpoint(self._block, block, x, self.rotary_emb_t, self.rotary_emb_k, b, t, k, d,
                               use_reentrant=False)
            else:
                x = self._block(block, x, self.rotary_emb_t, self.rotary_emb_k, b, t, k, d)
        complex_mask = F.pad(self.mask_estimation(x), (0, 1))
        mask_real = complex_mask[:, :self.output_channels]
        mask_imag = complex_mask[:, self.output_channels:]
        with torch.autocast(device_type=dev, enabled=False):
            sr = real.float() * mask_real.float() - imag.float() * mask_imag.float()
            si = real.float() * mask_imag.float() + imag.float() * mask_real.float()
            audio = self.istft(torch.complex(sr.transpose(2, 3).contiguous(), si.transpose(2, 3).contiguous()),
                               length=mix.shape[-1])
        return audio.to(mix.dtype)

    def forward(self, mix: torch.Tensor, target: Optional[torch.Tensor] = None,
                return_loss_breakdown: bool = False):
        est = self.separate(mix)
        if target is None:
            return est
        return self.loss(est, target, return_loss_breakdown)

    def loss(self, est: torch.Tensor, target: torch.Tensor, return_breakdown: bool = False):
        if target.ndim == 4:                       # [B, 1, C, L]: the target stem
            target = target[:, 0]
        dev = est.device.type
        with torch.autocast(device_type=dev, enabled=False):
            v = est.float()
            tgt = target[..., :v.shape[-1]].float()
            l1 = F.l1_loss(v, tgt)
            mr = 0.0
            for ws in self.mr_windows:
                kw = dict(n_fft=max(ws, self.window_size), win_length=ws, hop_length=self.mr_hop,
                          window=torch.hann_window(ws, device=v.device), normalized=self.mr_normalized,
                          return_complex=True)
                mr = mr + F.l1_loss(torch.stft(v.reshape(-1, v.shape[-1]), **kw),
                                    torch.stft(tgt.reshape(-1, tgt.shape[-1]), **kw))
            total = l1 + self.mr_weight * mr
        if return_breakdown:
            return total, (l1, mr)
        return total
