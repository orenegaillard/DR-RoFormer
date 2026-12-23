"""Paper v2 variants: level-aware Mel-S (E3, dr_roformer/level_mel.py) and A-S (E5, DR with fine_band_layers false)."""
import os
import sys

import pytest
import torch
import yaml

PROJECT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MSST = os.environ.get("MSST_ROOT", os.path.join(PROJECT, "external", "Music-Source-Separation-Training"))


def _cfg(path):
    return yaml.load(open(os.path.join(PROJECT, path)), Loader=yaml.FullLoader)


@pytest.fixture(scope="module")
def msst_path():
    if not os.path.isdir(MSST):
        pytest.skip("no MSST checkout")
    sys.path.insert(0, MSST)
    yield
    sys.path.remove(MSST)


def test_level_mel_starts_as_the_stock_model_and_learns_the_level(msst_path):
    from models.bs_roformer.mel_band_roformer import MelBandRoformer
    from dr_roformer.level_mel import MelBandRoformerLevelAware
    m = dict(_cfg("configs/baseline/config_vocals_mel_band_roformer_S_level.yaml")["model"])
    m.update(depth=1, use_torch_checkpoint=False)
    torch.manual_seed(0)
    base = MelBandRoformer(**m).eval()
    lvl = MelBandRoformerLevelAware(**m).eval()
    missing, unexpected = lvl.load_state_dict(base.state_dict(), strict=False)
    assert missing == ["band_split.level_proj"] and not unexpected      # stock keys unchanged
    x = torch.randn(1, 2, 44100)
    with torch.no_grad():
        assert torch.allclose(base(x), lvl(x), atol=1e-6)               # zero init: same function at step 0
    lvl.train()
    loss = lvl(x, torch.randn(1, 1, 2, 44100))
    loss.backward()
    g = lvl.band_split.level_proj.grad
    assert torch.isfinite(loss) and g is not None and g.abs().sum() > 0   # the level feature gets gradient
    extra = sum(p.numel() for p in lvl.parameters()) - sum(p.numel() for p in base.parameters())
    assert extra == len(lvl.band_split.dim_inputs) * m["dim"]


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_level_mel_half_precision_finite(msst_path, dtype):
    from dr_roformer.level_mel import MelBandRoformerLevelAware
    m = dict(_cfg("configs/baseline/config_vocals_mel_band_roformer_S_level.yaml")["model"])
    m.update(depth=1, use_torch_checkpoint=False)
    model = MelBandRoformerLevelAware(**m)
    with torch.no_grad():
        model.band_split.level_proj.normal_(0, 0.1)
    x = torch.randn(1, 2, 44100) * 0.1
    x[..., :22050] = 0                                                  # silence: log10(0 + 1e-5) path
    with torch.autocast("cpu", dtype=dtype):
        loss = model(x, torch.randn(1, 1, 2, 44100) * 0.1)
    loss.backward()
    assert torch.isfinite(loss)
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)


def test_a_s_has_no_fine_path_and_trains():
    from dr_roformer import DRRoFormer
    m = dict(_cfg("configs/dr_roformer/config_vocals_A_S_sfc_roformer.yaml")["model"])
    m.update(use_torch_checkpoint=False)
    model = DRRoFormer(**m)
    assert model.fine_pre_band is None and model.fine_post_band is None
    assert model.fine_pre_time is None and model.fine_post_time is None and model.fine_mixer is None
    assert len(model.body_time) == 4
    x = torch.randn(1, 2, 44100)
    loss = model(x, torch.randn(1, 2, 44100))
    loss.backward()
    assert torch.isfinite(loss)
    model.eval()
    with torch.no_grad():
        assert model(torch.randn(1, 2, 3 * 44100 + 17)).shape[-1] == 3 * 44100 + 17
