"""DR-RoFormer inside MSST: factory registration, configs, chunked overlap-add inference."""
import os
import sys

import pytest
import torch

from conftest import MSST_ROOT, PROJECT, TINY, synthetic_pair

pytestmark = pytest.mark.skipif(not os.path.isdir(MSST_ROOT), reason="MSST checkout not found")


@pytest.fixture(scope="module")
def msst():
    sys.path.insert(0, MSST_ROOT)
    cwd = os.getcwd()
    os.chdir(MSST_ROOT)
    from utils import settings, model_utils
    if "model_type == 'dr_roformer'" not in open(os.path.join(MSST_ROOT, "utils", "settings.py")).read():
        pytest.skip("run msst_integration/install_into_msst.py first")
    yield settings, model_utils
    os.chdir(cwd)


@pytest.mark.parametrize("cfg,mt,lo,hi", [
    ("configs/dr_roformer/config_vocals_dr_roformer_S.yaml", "dr_roformer", 14e6, 16e6),
    ("configs/baseline/config_vocals_mel_band_roformer_S.yaml", "mel_band_roformer", 25e6, 27e6),
    ("configs/dr_roformer/config_vocals_dr_roformer_M.yaml", "dr_roformer", 86e6, 89e6),
    ("configs/baseline/config_vocals_mel_band_roformer_M.yaml", "mel_band_roformer", 85e6, 88e6),
])
def test_factory_builds_project_configs(msst, cfg, mt, lo, hi):
    settings, _ = msst
    model, config = settings.get_model_from_config(mt, os.path.join(PROJECT, cfg))
    n = sum(p.numel() for p in model.parameters())
    assert lo < n < hi, n
    assert mt in settings.INTERNAL_LOSS_MODELS
    assert config.training.target_instrument == "vocals"


def test_identical_recipe_between_model_and_baseline():
    import yaml
    for size in ("S", "M"):
        a = yaml.load(open(os.path.join(PROJECT, f"configs/dr_roformer/config_vocals_dr_roformer_{size}.yaml")), Loader=yaml.FullLoader)
        b = yaml.load(open(os.path.join(PROJECT, f"configs/baseline/config_vocals_mel_band_roformer_{size}.yaml")), Loader=yaml.FullLoader)
        for sec in ("audio", "training", "augmentations", "inference"):
            assert a[sec] == b[sec], f"{size}: section {sec} differs"


def test_msst_chunked_overlap_add_inference(msst):
    """MSST's demix (chunking, crossfade window, reflect padding) runs the model end to end."""
    _, model_utils = msst
    from ml_collections import ConfigDict
    from dr_roformer import DRRoFormer
    m = DRRoFormer(**TINY).eval()
    cfg = ConfigDict({"audio": {"chunk_size": 44100, "num_channels": 2, "sample_rate": 44100},
                      "inference": {"batch_size": 2, "num_overlap": 2},
                      "training": {"instruments": ["vocals", "other"], "target_instrument": "vocals", "use_amp": False}})
    _, x = synthetic_pair(3.3, batch=1)
    out = model_utils.demix(cfg, m, x[0], torch.device("cpu"), model_type="dr_roformer")
    arr = out["vocals"] if isinstance(out, dict) else out
    assert arr.shape[-1] == x.shape[-1] and arr.shape[-2] == 2


@pytest.mark.parametrize("prec", ["fp16", "bf16"])
def test_baseline_mel_roformer_trains_under_both_precisions(msst, prec):
    """The patched MSST Mel-Band RoFormer must run fp16 and bf16 autocast (bf16 failed before the
    view_as_complex upcast added by install_into_msst.py)."""
    from models.bs_roformer.mel_band_roformer import MelBandRoformer
    torch.manual_seed(0)
    m = MelBandRoformer(dim=32, depth=1, stereo=True, num_stems=1, time_transformer_depth=1,
                        freq_transformer_depth=1, num_bands=60, dim_head=16, heads=2, flash_attn=True,
                        sample_rate=44100, stft_n_fft=2048, stft_hop_length=441, stft_win_length=2048,
                        mask_estimator_depth=1).train()
    v, x = synthetic_pair(0.5, batch=2)
    dtype = torch.float16 if prec == "fp16" else torch.bfloat16
    with torch.autocast("cpu", dtype=dtype):
        loss = m(x, v)
    loss.backward()
    assert torch.isfinite(loss)
