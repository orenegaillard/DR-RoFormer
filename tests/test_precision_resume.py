"""fp16 / bf16 forward + backward safety, and cross-precision checkpoint resume."""
import os

import pytest
import torch

from conftest import accel_device, make_tiny, synthetic_pair
from resumable import (EMA, autocast_ctx, load_checkpoint, make_optimizer, make_scaler, make_scheduler,
                       save_checkpoint)

TCFG = dict(lr=1e-3, betas=(0.9, 0.95), weight_decay=0.0, total_steps=100, warmup_steps=2, min_lr_ratio=0.1)


def _devices():
    devs = [torch.device("cpu")]
    if torch.backends.mps.is_available():
        devs.append(torch.device("mps"))
    if torch.cuda.is_available():
        devs.append(torch.device("cuda"))
    return devs


def _precisions(dev):
    if dev.type == "cuda" and torch.cuda.get_device_capability(dev)[0] < 8:   # T4: bf16 only emulated
        return ["fp16"]
    return ["fp16", "bf16"]


@pytest.mark.parametrize("dev", _devices(), ids=str)
@pytest.mark.parametrize("level", ["normal", "loud", "quiet"])
def test_forward_backward_no_nan(dev, level):
    gain = {"normal": 1.0, "loud": 4.0, "quiet": 1e-4}[level]   # loud: clipped full scale; quiet: -80 dB
    for prec in _precisions(dev):
        torch.manual_seed(0)
        m = make_tiny().to(dev).train()
        v, x = synthetic_pair(0.8, batch=2)
        v, x = (v * gain).to(dev), (x * gain).to(dev)
        scaler = make_scaler(dev, prec)
        with autocast_ctx(dev, prec):
            loss = m(x, v)
        assert torch.isfinite(loss), f"{prec} {level} loss {loss}"
        scaler.scale(loss).backward()
        for n, p in m.named_parameters():
            if p.grad is not None:
                assert torch.isfinite(p.grad).all(), f"{prec} {level}: non-finite grad in {n}"
        with torch.no_grad(), autocast_ctx(dev, prec):
            y = m.eval()(x)
        assert torch.isfinite(y).all()


def _train_steps(m, opt, sched, scaler, ema, dev, prec, n, seed):
    for i in range(n):
        v, x = synthetic_pair(0.6, batch=2, seed=seed + i)
        v, x = v.to(dev), x.to(dev)
        with autocast_ctx(dev, prec):
            loss = m(x, v)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        opt.zero_grad(set_to_none=True)
        sched.step()
        ema.update(m)
    return float(loss)


@pytest.mark.parametrize("src,dst", [("fp16", "bf16"), ("bf16", "fp16")])
def test_checkpoint_moves_between_precisions(tmp_path, src, dst):
    dev = torch.device("cpu")
    torch.manual_seed(0)
    m = make_tiny().to(dev).train()
    opt, sched = make_optimizer(m, TCFG), None
    sched = make_scheduler(opt, TCFG)
    scaler, ema = make_scaler(dev, src), EMA(m, 0.99)
    _train_steps(m, opt, sched, scaler, ema, dev, src, 3, seed=10)
    path = os.path.join(tmp_path, "last.ckpt")
    save_checkpoint(path, m, opt, sched, scaler, ema, step=3, precision=src, effective_batch=2)

    # reference losses of the original model on a fixed batch
    v, x = synthetic_pair(0.6, batch=2, seed=99)
    m.eval()
    with torch.no_grad():
        ref32 = float(m(x, v))
        with autocast_ctx(dev, dst):
            ref_dst = float(m(x, v))

    # fresh process-like state, resumed under the other precision
    torch.manual_seed(1234)
    m2 = make_tiny().to(dev)
    opt2 = make_optimizer(m2, TCFG)
    sched2 = make_scheduler(opt2, TCFG)
    scaler2, ema2 = make_scaler(dev, dst), EMA(m2, 0.99)
    ck = load_checkpoint(path, m2, opt2, sched2, scaler2, ema2, precision=dst, effective_batch=2, device=dev)
    assert ck["step"] == 3 and ck["precision"] == src
    assert all(torch.equal(a, b) for a, b in zip(m.state_dict().values(), m2.state_dict().values()))
    assert sched2.last_epoch == sched.last_epoch
    m2.eval()
    with torch.no_grad():
        got32 = float(m2(x, v))
        with autocast_ctx(dev, dst):
            got_dst = float(m2(x, v))
    assert got32 == pytest.approx(ref32, rel=1e-6)            # identical fp32 weights -> identical loss
    assert got_dst == pytest.approx(ref_dst, rel=1e-6)        # same precision on both sides -> identical
    assert got_dst == pytest.approx(ref32, rel=0.05)          # low precision stays close to fp32

    # training continues under the new precision without NaNs
    m2.train()
    last = _train_steps(m2, opt2, sched2, scaler2, ema2, dev, dst, 2, seed=20)
    assert torch.isfinite(torch.tensor(last))


def test_effective_batch_mismatch_is_rejected(tmp_path):
    dev = torch.device("cpu")
    m = make_tiny()
    opt = make_optimizer(m, TCFG)
    sched = make_scheduler(opt, TCFG)
    path = os.path.join(tmp_path, "c.ckpt")
    save_checkpoint(path, m, opt, sched, make_scaler(dev, "bf16"), None, step=0, precision="bf16", effective_batch=32)
    with pytest.raises(ValueError):
        load_checkpoint(path, m, opt, sched, make_scaler(dev, "fp16"), None, precision="fp16",
                        effective_batch=16, device=dev)


def test_checkpoint_weights_are_fp32(tmp_path):
    dev = torch.device("cpu")
    m = make_tiny().to(dev).half()
    opt = make_optimizer(m, TCFG)
    sched = make_scheduler(opt, TCFG)
    path = os.path.join(tmp_path, "h.ckpt")
    save_checkpoint(path, m, opt, sched, make_scaler(dev, "fp16"), None, step=0, precision="fp16", effective_batch=1)
    sd = torch.load(path, weights_only=False)["model_state_dict"]
    assert all(v.dtype == torch.float32 for v in sd.values() if v.dtype.is_floating_point)


# ---------------------------------------------------------------------------------------------
# Overfit one short batch (CPU or MPS): the loss must collapse
# ---------------------------------------------------------------------------------------------
def test_overfit_one_batch(capsys):
    dev = accel_device()
    torch.manual_seed(0)
    m = make_tiny().to(dev).train()
    v, x = synthetic_pair(0.5, batch=1, seed=5)
    v, x = v.to(dev), x.to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3, betas=(0.9, 0.95))
    first = None
    for i in range(300):
        loss = m(x, v)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        first = float(loss) if first is None else first
    final = float(loss)
    with capsys.disabled():
        print(f"\n[overfit] device {dev}: loss {first:.3f} -> {final:.3f} after 300 steps ({final / first:.1%})")
    assert final < 0.15 * first


def test_ema_warmup_follows_the_model_early_and_reaches_full_decay():
    """Without warmup the EMA keeps decay**t of the random init (61 % at step 500 with 0.999); with warmup it follows."""
    import torch.nn as nn
    from resumable import EMA

    m = nn.Linear(4, 4, bias=False)
    with torch.no_grad():
        m.weight.zero_()
    plain, warm = EMA(m, 0.999), EMA(m, 0.999, warmup=True)
    with torch.no_grad():
        m.weight.fill_(1.0)                                   # the "trained" weights
    for t in range(500):
        plain.update(m, step=t)
        warm.update(m, step=t)
    assert abs(plain.shadow["weight"].mean().item() - (1 - 0.999 ** 500)) < 1e-4      # ~0.39: mostly the init
    assert warm.shadow["weight"].mean().item() > 0.99                                    # follows the model
    assert warm.decay_at(0) == pytest.approx(0.1) and warm.decay_at(100_000) == 0.999
    assert plain.decay_at(5) == 0.999
