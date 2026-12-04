"""tools/mvsep_pack.py: separated stems -> MVSep quality-checker upload zip."""
import io
import os
import sys
import zipfile

import numpy as np
import pytest

sf = pytest.importorskip("soundfile")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools"))
import mvsep_pack as mp  # noqa: E402

SR = 44100


def _est(root, peak_extra=0.0, n_over=0):
    rng = np.random.default_rng(0)
    for i in range(3):
        d = root / f"song_{i:03d}"
        os.makedirs(d)
        v = (0.3 * rng.standard_normal((SR, 2))).clip(-0.9, 0.9).astype(np.float32)
        o = (0.3 * rng.standard_normal((SR, 2))).clip(-0.9, 0.9).astype(np.float32)
        if n_over:
            o[:n_over, 0] = 1.0 + peak_extra
        sf.write(d / "vocals.wav", v, SR, subtype="FLOAT")
        sf.write(d / "instrumental.wav", o, SR, subtype="FLOAT")


def _read(z, name):
    return sf.read(io.BytesIO(z.read(name)), dtype="float32", always_2d=True)[0]


def test_names_and_exact_flac(tmp_path):
    _est(tmp_path / "est")
    out = str(tmp_path / "up.zip")
    info = mp.pack(str(tmp_path / "est"), out, expect=3)
    z = zipfile.ZipFile(out)
    assert sorted(z.namelist()) == sorted(f"song_{i:03d}_{s}.flac" for i in range(3) for s in ("vocals", "instrum"))
    assert info["format"] == "flac24" and info["files_over_full_scale"] == 0
    ref, _ = sf.read(tmp_path / "est" / "song_001" / "instrumental.wav", dtype="float32")
    assert np.abs(_read(z, "song_001_instrum.flac") - ref).max() < 2e-7   # 24-bit quantisation only


def test_tiny_overshoot_is_clipped_not_wrapped(tmp_path):
    _est(tmp_path / "est", peak_extra=0.05, n_over=3)
    out = str(tmp_path / "up.zip")
    info = mp.pack(str(tmp_path / "est"), out)
    assert info["format"] == "flac24" and info["files_over_full_scale"] == 3
    x = _read(zipfile.ZipFile(out), "song_000_instrum.flac")
    assert x[:3, 0].min() > 0.999                              # clipped at +full scale, no wrap to negative


def test_heavy_clipping_switches_to_float_wav(tmp_path):
    _est(tmp_path / "est", peak_extra=0.5, n_over=SR // 4)
    out = str(tmp_path / "up.zip")
    info = mp.pack(str(tmp_path / "est"), out)
    z = zipfile.ZipFile(out)
    assert info["format"] == "wav_float" and all(n.endswith(".wav") for n in z.namelist())
    assert abs(_read(z, "song_002_instrum.wav")[0, 0] - 1.5) < 1e-6   # exact, unclipped


def test_expect_count(tmp_path):
    _est(tmp_path / "est")
    with pytest.raises(SystemExit):
        mp.pack(str(tmp_path / "est"), str(tmp_path / "up.zip"), expect=100)
