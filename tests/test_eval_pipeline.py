"""Final-evaluation path: tools/separate_songs.py (MSST inference.py on the song-folder layout) ->
tools/evaluate.py (per-song metrics for vocals and instrumental, paired comparison of two systems)."""
import json
import os
import subprocess
import sys

import numpy as np
import pytest
import yaml

from conftest import MSST_ROOT, PROJECT, SR, TINY

sf = pytest.importorskip("soundfile")
pytestmark = pytest.mark.skipif(not os.path.isdir(MSST_ROOT), reason="MSST checkout not found")


def _songs(root, n=2, seconds=2.2):
    for i in range(n):
        d = os.path.join(root, f"song {i}.x [v{i}]")  # spaces, dots and [ ] in names (MUSDB, downloads)
        os.makedirs(d)
        rng = np.random.default_rng(i)
        t = np.arange(int(seconds * SR)) / SR
        v = np.stack([0.2 * np.sin(2 * np.pi * 220 * t)] * 2, 1).astype(np.float32)
        o = (0.05 * rng.standard_normal(v.shape)).astype(np.float32)
        for name, x in (("vocals", v), ("other", o), ("mixture", v + o)):
            sf.write(os.path.join(d, f"{name}.flac"), x, SR, subtype="PCM_24")


def test_separate_then_evaluate_two_systems(tmp_path):
    import torch

    sys.path.insert(0, PROJECT)
    from dr_roformer import DRRoFormer

    songs = str(tmp_path / "songs")
    _songs(songs)
    with open(os.path.join(PROJECT, "configs/dr_roformer/config_vocals_dr_roformer_S.yaml")) as f:
        cfg = yaml.load(f, Loader=yaml.FullLoader)
    cfg["model"].update(TINY)
    cfg["audio"]["chunk_size"] = SR
    cfg["inference"]["batch_size"] = 1
    cfg_path = str(tmp_path / "tiny.yaml")
    with open(cfg_path, "w") as f:
        yaml.dump(cfg, f)

    outs = {}
    for seed in (0, 1):                               # two "systems": two random initialisations
        torch.manual_seed(seed)
        ckpt = str(tmp_path / f"w{seed}.ckpt")
        torch.save(DRRoFormer(**cfg["model"]).state_dict(), ckpt)
        outs[seed] = str(tmp_path / f"out{seed}")
        r = subprocess.run([sys.executable, os.path.join(PROJECT, "tools", "separate_songs.py"),
                            "--model_type", "dr_roformer", "--config_path", cfg_path, "--checkpoint", ckpt,
                            "--songs", songs, "--out", outs[seed], "--force_cpu"],
                           capture_output=True, text=True, timeout=600,
                           env=dict(os.environ, MSST_ROOT=MSST_ROOT, PYTHONWARNINGS="ignore"))
        assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
        for i in range(2):                            # only the mixtures were separated, one folder per song
            assert sorted(os.listdir(os.path.join(outs[seed], f"song {i}.x [v{i}]"))) == ["instrumental.wav", "vocals.wav"]
        assert sorted(os.listdir(outs[seed])) == ["song 0.x [v0]", "song 1.x [v1]"]

    res_path = str(tmp_path / "eval.json")
    r = subprocess.run([sys.executable, os.path.join(PROJECT, "tools", "evaluate.py"), "--ref_dir", songs,
                        "--est_dir", outs[0], "--name", "a", "--est_dir_b", outs[1], "--name_b", "b",
                        "--out", res_path], capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    with open(res_path) as f:
        res = json.load(f)
    for name in ("a", "b"):
        assert len(res[name]["per_song"]) == 2
        for song in res[name]["per_song"].values():
            for stem in ("vocals", "instrumental"):
                assert all(np.isfinite(song[stem][k]) for k in ("usdr", "si_sdr", "fullness", "bleedless", "hf_usdr"))
    # parallel scoring (--workers) gives the same per-song numbers as the serial run
    res_par = str(tmp_path / "eval_par.json")
    r = subprocess.run([sys.executable, os.path.join(PROJECT, "tools", "evaluate.py"), "--ref_dir", songs,
                        "--est_dir", outs[0], "--name", "a", "--out", res_par, "--workers", "2"],
                       capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    with open(res_par) as f:
        par = json.load(f)
    assert par["a"]["per_song"].keys() == res["a"]["per_song"].keys()
    for song, d in res["a"]["per_song"].items():
        for stem, m in d.items():
            for k, v in m.items():
                if v is not None:
                    assert abs(par["a"]["per_song"][song][stem][k] - v) < 1e-6, (song, stem, k)
