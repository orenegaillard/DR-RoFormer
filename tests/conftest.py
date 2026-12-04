import os
import sys

import pytest
import torch

PROJECT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT)
sys.path.insert(0, os.path.join(PROJECT, "msst_integration"))
MSST_ROOT = os.environ.get("MSST_ROOT", os.path.join(PROJECT, "external", "Music-Source-Separation-Training"))
# Tests never log to a real W&B account: train_resumable.py (and its subprocesses) default to --wandb off.
# The W&B tests pass --wandb offline, or point at an unreachable local server.
os.environ["DR_WANDB"] = "off"
os.environ["WANDB_ERROR_REPORTING"] = "false"

SR = 44100

# Tiny DR-RoFormer for fast CPU tests: same code paths as the full model, small widths.
TINY = dict(fine_dim=32, fine_heads=2, body_dim=64, body_depth=2, body_heads=2, dim_head=16,
            sfc_dim=16, sfc_heads=2, sfc_chunk_frames=16)


def make_tiny(**overrides):
    from dr_roformer import DRRoFormer
    cfg = dict(TINY)
    cfg.update(overrides)
    return DRRoFormer(**cfg)


def sdr(ref: torch.Tensor, est: torch.Tensor) -> float:
    ref, est = ref.double(), est.double()
    return float(10 * torch.log10(ref.pow(2).sum() / (ref - est).pow(2).sum().clamp_min(1e-30)))


def accel_device():
    """MPS if available (and not disabled with DR_TEST_CPU=1), else CPU."""
    if os.environ.get("DR_TEST_CPU") != "1" and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def synthetic_pair(seconds: float, batch: int = 1, seed: int = 0):
    """(vocals [B,1,2,L], mixture [B,2,L]): harmonic 'voice' with vibrato + noisy chords."""
    g = torch.Generator().manual_seed(seed)
    L = int(seconds * SR)
    t = torch.arange(L) / SR
    vs, xs = [], []
    for _ in range(batch):
        f0 = 150 + 200 * torch.rand(1, generator=g)
        vib = 1 + 0.01 * torch.sin(2 * torch.pi * 5 * t)
        v = sum(torch.sin(2 * torch.pi * f0 * k * vib * t) / k for k in range(1, 6))
        v = 0.2 * torch.stack([v, 0.8 * v])
        a = sum(torch.sin(2 * torch.pi * (100 + 500 * torch.rand(1, generator=g)) * t) for _ in range(3))
        a = 0.1 * torch.stack([a, a]) + 0.02 * torch.randn(2, L, generator=g)
        vs.append(v)
        xs.append(v + a)
    v = torch.stack(vs).unsqueeze(1)
    return v, v.sum(1) + (torch.stack(xs) - torch.stack(vs))


@pytest.fixture(autouse=True)
def _seed():
    torch.manual_seed(0)
    yield
