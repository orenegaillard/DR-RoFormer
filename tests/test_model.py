"""Shapes, front-end reconstruction, mixture consistency, determinism, band layout."""
import math

import pytest
import torch

from conftest import SR, make_tiny, sdr, synthetic_pair


# ---------------------------------------------------------------------------------------------
# Output shapes, including lengths never seen in training (training chunk is 8 s = 352800)
# ---------------------------------------------------------------------------------------------
@pytest.mark.parametrize("n_samples", [4410, 22050, 44101, 104857, 2 * SR + 333])
def test_output_shapes_any_length(n_samples):
    m = make_tiny().eval()
    x = torch.randn(2, 2, n_samples) * 0.1
    with torch.no_grad():
        y = m(x)
    assert y.shape == (2, 2, n_samples)
    assert torch.isfinite(y).all()


def test_mono_input_promoted_and_instrumental_output():
    m = make_tiny(return_instrumental=True).eval()
    x = torch.randn(1, 2, SR) * 0.1
    with torch.no_grad():
        y = m(x)
    assert y.shape == (1, 2, 2, SR)          # [B, (vocals, instrumental), C, L]


@pytest.mark.parametrize("overrides", [
    dict(tokenizer="mel_bandsplit"),          # B1
    dict(patch=1), dict(patch=2),             # B2
    dict(fusion="add"), dict(fusion="none"),  # B3
    dict(fine_time_attn=False),               # B4
    dict(body_ffn_conv_kernel=3),             # B5
    dict(time_pos="none"),                    # B6
    dict(qk_norm=True),
    dict(registers=2), dict(body_time_experts=2), dict(additive_residual=True), dict(passes=2),  # C1-C4
    dict(attn_backend="math_fp32"),
    dict(use_torch_checkpoint=True),
    dict(sfc_attn="sdpa"), dict(sfc_attn="sdpa", use_torch_checkpoint=True),
])
def test_switches_forward_backward(overrides):
    m = make_tiny(**overrides).train()
    v, x = synthetic_pair(0.6, batch=2)
    loss = m(x, v)
    loss.backward()
    assert torch.isfinite(loss)
    assert all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None)
    with torch.no_grad():
        assert m.eval()(x).shape == (2, 2, x.shape[-1])


# ---------------------------------------------------------------------------------------------
# Front-end analysis -> synthesis with an identity mask (through the real forward path)
# ---------------------------------------------------------------------------------------------
def test_frontend_identity_reconstruction_sdr(monkeypatch, capsys):
    m = make_tiny().eval()
    C = m.audio_channels

    def identity_mask(xin, p):
        B, _, F, T = xin.shape
        mask = torch.zeros(B, 1 * C * 2, F, T)
        mask[:, 0::2] = 1.0                    # real part 1, imaginary part 0
        return mask
    monkeypatch.setattr(m, "_separate", identity_mask)
    _, x = synthetic_pair(3.0, batch=1)
    with torch.no_grad():
        y = m(x)
    val = sdr(x, y)
    with capsys.disabled():
        print(f"\n[front-end] STFT 2048/441 analysis->synthesis, identity mask: reconstruction SDR = {val:.1f} dB")
    assert val > 100.0


# ---------------------------------------------------------------------------------------------
# Mixture consistency: vocals + instrumental == mixture
# ---------------------------------------------------------------------------------------------
@pytest.mark.parametrize("overrides", [dict(), dict(additive_residual=True), dict(passes=2)])
def test_mixture_consistency(overrides):
    m = make_tiny(return_instrumental=True, **overrides).eval()
    _, x = synthetic_pair(1.3, batch=2)
    with torch.no_grad():
        y = m(x)
    err = (y[:, 0] + y[:, 1] - x).abs().max().item()
    assert err < 1e-5, err


def test_additive_residual_is_bounded():
    m = make_tiny(additive_residual=True).eval()
    # with the residual branch zero-initialised, the output equals pure masking at init
    assert torch.count_nonzero(m.decoder.conv_out.weight[m.decoder.conv_out.weight.shape[0] // 2:]) == 0


# ---------------------------------------------------------------------------------------------
# Seeding / determinism
# ---------------------------------------------------------------------------------------------
def test_seeded_construction_and_forward_are_deterministic():
    torch.manual_seed(123)
    a = make_tiny().eval()
    torch.manual_seed(123)
    b = make_tiny().eval()
    _, x = synthetic_pair(0.5)
    with torch.no_grad():
        assert torch.equal(a(x), b(x))


def test_attention_backends_agree_in_fp32():
    torch.manual_seed(1)
    a = make_tiny(attn_backend="auto").eval()
    b = make_tiny(attn_backend="math_fp32").eval()
    b.load_state_dict(a.state_dict())
    _, x = synthetic_pair(0.5)
    with torch.no_grad():
        ya, yb = a(x), b(x)
    assert sdr(ya, yb) > 60


def test_sfc_attention_impls_agree_with_gradients():
    """sfc_attn=sdpa is a speed switch: same parameters, same outputs and gradients as manual."""
    torch.manual_seed(2)
    a = make_tiny(sfc_attn="manual").train()
    b = make_tiny(sfc_attn="sdpa").train()
    b.load_state_dict(a.state_dict())
    with torch.no_grad():                       # move the learnable prior away from its init
        for m in (a, b):
            m.encoder.bias.add_(0.3 * torch.sin(torch.arange(m.encoder.bias.numel()).reshape(m.encoder.bias.shape)))
            m.decoder.bias.add_(0.3 * torch.cos(torch.arange(m.decoder.bias.numel()).reshape(m.decoder.bias.shape)))
    v, x = synthetic_pair(0.5, batch=2)
    la, lb = a(x, v), b(x, v)
    la.backward()
    lb.backward()
    assert abs(float(la) - float(lb)) < 1e-5 * max(1.0, abs(float(la)))
    ga, gb = dict(a.named_parameters()), dict(b.named_parameters())
    for name in ("encoder.bias", "decoder.bias", "encoder.queries", "decoder.queries", "encoder.to_kv.weight"):
        g1, g2 = ga[name].grad, gb[name].grad
        assert (g1 - g2).abs().max() <= 1e-4 * g1.abs().max() + 1e-12, name


# ---------------------------------------------------------------------------------------------
# Band layout and SFC prior
# ---------------------------------------------------------------------------------------------
def test_mel_band_layout_matches_librosa_msst():
    librosa = pytest.importorskip("librosa")
    from dr_roformer.bands import mel_band_ranges
    fb = librosa.filters.mel(sr=SR, n_fft=2048, n_mels=60)
    fb[0][0] = 1.0
    fb[-1][-1] = 1.0
    ref = [(int(r.nonzero()[0].min()), int(r.nonzero()[0].max())) for r in fb]
    assert mel_band_ranges(60) == ref


def test_band_prior_bias():
    from dr_roformer.bands import band_prior_bias, mel_band_ranges
    r = mel_band_ranges(60)
    P = band_prior_bias(r, 1025)
    for k, (s, e) in enumerate(r):
        assert P[k, s:e + 1].max() <= 0 and P[k, s:e + 1].min() >= -0.5
        if e + 1 < 1025:
            assert P[k, e + 1] == -1
        if s > 0:
            assert P[k, s - 1] == -1


def test_mel_filterbank_matches_librosa():
    librosa = pytest.importorskip("librosa")
    from dr_roformer.bands import mel_filterbank
    ref = torch.from_numpy(librosa.filters.mel(sr=SR, n_fft=4096, n_mels=512)).float()
    assert torch.allclose(mel_filterbank(SR, 4096, 512), ref, atol=1e-6, rtol=1e-4)


def test_fullness_bleedless_penalties_react_to_missing_and_extra_content():
    m = make_tiny(fullness_penalty_weight=1.0, bleedless_penalty_weight=1.0)
    v, x = synthetic_pair(1.0)
    ref = v[:, 0]
    full_q, bleed_q = m._bleed_full_penalties(0.1 * ref, ref)        # quiet estimate: missing content
    full_l, bleed_l = m._bleed_full_penalties(ref + (x - ref) * 0.5, ref)  # added accompaniment: bleed
    assert full_q > full_l and bleed_l > bleed_q
    loss = m.train()(x, v)
    loss.backward()
    assert torch.isfinite(loss)
