# Resumable-training utilities shared by train_resumable.py and the tests.
# Original code (MIT). Everything needed to move a run between machines with different
# precisions (T4: fp16 + GradScaler; G4: bf16) is stored in one fp32 checkpoint.
from __future__ import annotations

import math
import os
import random
from typing import Any, Dict, Optional

import numpy as np
import torch
from torch import nn

CKPT_FORMAT = "dr-resumable-v1"


# ---------------------------------------------------------------------------------------------
# Precision
# ---------------------------------------------------------------------------------------------
def autocast_ctx(device: torch.device, precision: str):
    if precision == "fp32":
        return torch.autocast(device_type=device.type, enabled=False)
    dtype = torch.float16 if precision == "fp16" else torch.bfloat16
    return torch.autocast(device_type=device.type, dtype=dtype)


def make_scaler(device: torch.device, precision: str, init_scale: float = 2.0 ** 12):
    """GradScaler only for fp16. A lower init scale than the default 2^16 avoids a burst of
    skipped steps right after a bf16 -> fp16 machine switch."""
    enabled = precision == "fp16"
    return torch.amp.GradScaler(device.type, init_scale=init_scale, enabled=enabled)


def check_device_precision(device: torch.device, precision: str) -> None:
    """bf16 needs compute capability >= 8.0 (Ampere+). torch.cuda.is_bf16_supported() is not enough:
    since torch 2.4 it also returns True on a T4, where bf16 is only emulated (slowly)."""
    if device.type == "cuda" and precision == "bf16":
        major, minor = torch.cuda.get_device_capability(device)
        if major < 8:
            raise RuntimeError(f"bf16 requested but {torch.cuda.get_device_name(device)} (sm_{major}{minor}) has no "
                               "native bf16: use --precision fp16")


# ---------------------------------------------------------------------------------------------
# EMA of the weights (fp32 shadow copy)
# ---------------------------------------------------------------------------------------------
class EMA:
    """Exponential moving average of the weights (validation and exported weights use it).

    warmup=True: decay_t = min(decay, (1 + t) / (10 + t)) at optimizer step t. Without it the shadow starts as the random
    initial weights and keeps decay**t of them: 0.999**500 = 61 % at step 500, 37 % at 1000, so early validations mostly
    score the random init (seen on the M runs, 2026-12-01). With it the average follows the model early and reaches the
    full decay after ~9k steps; it also washes an already-contaminated shadow out within a few hundred steps."""

    def __init__(self, model: nn.Module, decay: float, warmup: bool = False):
        self.decay = decay
        self.warmup = warmup
        self.shadow = {k: v.detach().float().clone() for k, v in model.state_dict().items()}

    def decay_at(self, step: Optional[int]) -> float:
        if not self.warmup or step is None:
            return self.decay
        return min(self.decay, (1.0 + step) / (10.0 + step))

    @torch.no_grad()
    def update(self, model: nn.Module, step: Optional[int] = None) -> None:
        d = self.decay_at(step)
        for k, v in model.state_dict().items():
            s = self.shadow[k]
            if v.dtype.is_floating_point:
                s.mul_(d).add_(v.detach().float(), alpha=1.0 - d)
            else:
                s.copy_(v)

    def state_dict(self) -> Dict[str, torch.Tensor]:
        return {k: v.cpu() for k, v in self.shadow.items()}

    def load_state_dict(self, sd: Dict[str, torch.Tensor], device) -> None:
        self.shadow = {k: v.float().to(device) for k, v in sd.items()}

    def copy_to(self, model: nn.Module) -> None:
        sd = model.state_dict()
        model.load_state_dict({k: v.to(dtype=sd[k].dtype) for k, v in self.shadow.items()})


# ---------------------------------------------------------------------------------------------
# Optimiser and step-based schedule (same for the new model and the baseline)
# ---------------------------------------------------------------------------------------------
def make_optimizer(model: nn.Module, tcfg) -> torch.optim.Optimizer:
    lr = float(tcfg.get("lr", 3e-4))
    betas = tuple(tcfg.get("betas", (0.9, 0.95)))
    wd = float(tcfg.get("weight_decay", 0.0))
    decay, no_decay = [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (no_decay if p.ndim < 2 or n.endswith(".bias") else decay).append(p)
    groups = [{"params": decay, "weight_decay": wd}, {"params": no_decay, "weight_decay": 0.0}]
    return torch.optim.AdamW(groups, lr=lr, betas=betas, eps=float(tcfg.get("adam_eps", 1e-8)))


def make_scheduler(opt: torch.optim.Optimizer, tcfg) -> torch.optim.lr_scheduler.LambdaLR:
    total = int(tcfg.get("total_steps", 100000))
    warm = int(tcfg.get("warmup_steps", 1000))
    floor = float(tcfg.get("min_lr_ratio", 0.0))

    def f(step: int) -> float:
        if step < warm:
            return (step + 1) / max(1, warm)
        prog = min(1.0, (step - warm) / max(1, total - warm))
        return floor + (1.0 - floor) * 0.5 * (1.0 + math.cos(math.pi * prog))
    return torch.optim.lr_scheduler.LambdaLR(opt, f)


# ---------------------------------------------------------------------------------------------
# RNG state
# ---------------------------------------------------------------------------------------------
def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def rng_state() -> Dict[str, Any]:
    st = {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state()}
    if torch.cuda.is_available():
        st["cuda"] = torch.cuda.get_rng_state_all()
    return st


def set_rng_state(st: Dict[str, Any]) -> None:
    random.setstate(st["python"])
    np.random.set_state(st["numpy"])
    torch.set_rng_state(st["torch"])
    if "cuda" in st and torch.cuda.is_available() and len(st["cuda"]) == torch.cuda.device_count():
        torch.cuda.set_rng_state_all(st["cuda"])


# ---------------------------------------------------------------------------------------------
# Checkpoints
# ---------------------------------------------------------------------------------------------
def _unwrap(model: nn.Module) -> nn.Module:
    model = getattr(model, "_orig_mod", model)
    return model.module if hasattr(model, "module") else model


def worker_ignore_sigterm(prev_init, worker_id: int) -> None:
    """DataLoader worker_init_fn: ignore SIGTERM in the loader's worker processes.

    An OS shutdown (Spot preemption, the VM's 24-h stop, `shutdown`) or a `pkill` sends SIGTERM to every process. A worker
    that dies of it makes the main process raise "DataLoader worker ... killed by signal: Terminated" before it can save
    (seen on GCP 2026-12-01: both runs lost their steps). With this, only the main process reacts: it saves last.ckpt and
    exits, and its workers stop through the DataLoader's own shutdown (or a later SIGKILL)."""
    import signal
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    signal.signal(signal.SIGHUP, signal.SIG_IGN)     # tmux dying at shutdown hangs up its panes (2026-12-01 preemption)
    if prev_init is not None:
        prev_init(worker_id)


def save_checkpoint(path: str, model: nn.Module, opt, sched, scaler, ema: Optional[EMA], *, step: int,
                    precision: str, effective_batch: int, extra: Optional[Dict[str, Any]] = None) -> None:
    """Atomic save; model weights are stored in fp32 whatever the training precision."""
    m = _unwrap(model)
    ckpt = {
        "format": CKPT_FORMAT,
        "model_state_dict": {k: (v.float() if v.dtype.is_floating_point else v).cpu()
                             for k, v in m.state_dict().items()},
        "ema_state_dict": ema.state_dict() if ema is not None else None,
        "optimizer_state_dict": opt.state_dict(),
        "scheduler_state_dict": sched.state_dict(),
        "scaler_state_dict": scaler.state_dict() if (scaler is not None and scaler.is_enabled()) else None,
        "step": step,
        "precision": precision,
        "effective_batch": effective_batch,
        "rng": rng_state(),
        "torch_version": torch.__version__,
    }
    if extra:
        ckpt.update(extra)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    torch.save(ckpt, tmp)
    os.replace(tmp, path)


def read_checkpoint(path: str) -> Dict[str, Any]:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)   # holds RNG state: not weights-only
    if ckpt.get("format") != CKPT_FORMAT:
        raise ValueError(f"{path} is not a {CKPT_FORMAT} checkpoint")
    return ckpt


def load_checkpoint(path, model: nn.Module, opt, sched, scaler, ema: Optional[EMA], *, precision: str,
                    effective_batch: int, device, strict_batch: bool = True) -> Dict[str, Any]:
    """path: a checkpoint file, or a dict already returned by read_checkpoint."""
    ckpt = path if isinstance(path, dict) else read_checkpoint(path)
    m = _unwrap(model)
    m.load_state_dict(ckpt["model_state_dict"], strict=True)       # strict: no silent re-initialisation
    opt.load_state_dict(ckpt["optimizer_state_dict"])
    sched.load_state_dict(ckpt["scheduler_state_dict"])
    if ema is not None and ckpt.get("ema_state_dict") is not None:
        ema.load_state_dict(ckpt["ema_state_dict"], device)
    prev = ckpt.get("precision")
    if scaler is not None and scaler.is_enabled() and prev == "fp16" and ckpt.get("scaler_state_dict"):
        scaler.load_state_dict(ckpt["scaler_state_dict"])            # fp16 -> fp16: keep the scale
    if ckpt.get("effective_batch") != effective_batch:
        msg = (f"effective batch differs from the checkpoint ({ckpt.get('effective_batch')} vs {effective_batch}); "
               f"set batch_size x grad_accum to match")
        if strict_batch:
            raise ValueError(msg)
        print("WARNING:", msg)
    if "rng" in ckpt:
        set_rng_state(ckpt["rng"])
    if prev != precision:
        print(f"[resume] precision switch {prev} -> {precision}: weights/optimizer/EMA are fp32, "
              f"GradScaler {'re-initialised' if precision == 'fp16' else 'not used'}")
    return ckpt


def export_inference_weights(path: str, ema: Optional[EMA], model: nn.Module) -> None:
    """Plain state dict (EMA weights if available), loadable by stock MSST inference/valid."""
    sd = ema.state_dict() if ema is not None else {k: v.float().cpu() for k, v in _unwrap(model).state_dict().items()}
    tmp = path + ".tmp"
    torch.save(sd, tmp)
    os.replace(tmp, path)
