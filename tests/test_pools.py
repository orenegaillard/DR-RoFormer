"""Unpaired source pools (msst_integration/pools.py) on MSST's real type-1 dataset class."""
import os
import pickle
import random
import subprocess
import sys

import numpy as np
import pytest
import yaml

from conftest import MSST_ROOT, PROJECT, SR, TINY

pytest.importorskip("audiomentations", reason="MSST's utils/dataset.py imports audiomentations")
pytest.importorskip("pedalboard", reason="MSST's utils/dataset.py imports pedalboard")
pytest.importorskip("ml_collections")
sf = pytest.importorskip("soundfile")

import pools as P  # noqa: E402  (msst_integration is on sys.path via conftest)

SCRIPT = os.path.join(PROJECT, "msst_integration", "train_resumable.py")
CHUNK = SR // 2                                   # 0.5 s chunks keep the tests fast
SONG_LEVEL, VOC_POOL_LEVEL, INS_POOL_LEVEL = 0.05, 0.5, 0.3


def _write(path, x, sr=SR):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    sf.write(path, x.astype(np.float32), sr, subtype="PCM_24")


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    root = tmp_path_factory.mktemp("pooldata")
    rng = np.random.default_rng(0)
    for i in range(3):                            # songs: both stems, quiet noise (std 0.05)
        n = int(2.0 * SR)
        _write(str(root / "train" / f"song{i}" / "vocals.flac"), SONG_LEVEL * rng.standard_normal((n, 2)))
        _write(str(root / "train" / f"song{i}" / "other.flac"), SONG_LEVEL * rng.standard_normal((n, 2)))
    for i in range(4):                            # vocal pool: mono clips, nested folders, louder (std 0.5)
        n = int((0.6 + i) * SR)
        _write(str(root / "voc_pool" / f"singer{i % 2}" / f"clip{i}.wav"), VOC_POOL_LEVEL * rng.standard_normal(n))
    for i in range(3):                            # instrument pool: short stereo loops (std 0.3)
        _write(str(root / "ins_pool" / f"loop{i}.flac"), INS_POOL_LEVEL * rng.standard_normal((int(0.2 * SR), 2)))
    _write(str(root / "ins_pool" / "tiny.flac"), INS_POOL_LEVEL * rng.standard_normal((100, 2)))
    _write(str(root / "pool48k" / "a.wav"), 0.3 * rng.standard_normal(48000), sr=48000)
    return root


def _config(tmp_path, aug=False):
    with open(os.path.join(PROJECT, "configs/dr_roformer/config_vocals_dr_roformer_S.yaml")) as f:
        cfg = yaml.load(f, Loader=yaml.FullLoader)
    cfg["model"].update(TINY)
    cfg["audio"]["chunk_size"] = CHUNK
    cfg["training"].update(batch_size=2, gradient_accumulation_steps=1, effective_batch_size=2, num_steps=4,
                           warmup_steps=1, read_metadata_procs=1)
    cfg["inference"]["batch_size"] = 1
    cfg["augmentations"]["enable"] = aug
    path = tmp_path / "tiny.yaml"
    with open(path, "w") as f:
        yaml.dump(cfg, f)
    return str(path)


def _dataset(tmp_path, data, aug=False):
    sys.path.insert(0, MSST_ROOT)
    from ml_collections import ConfigDict
    from utils.dataset import MSSDataset
    with open(_config(tmp_path, aug)) as f:
        config = ConfigDict(yaml.load(f, Loader=yaml.FullLoader))
    ds = MSSDataset(config, [str(data / "train")], metadata_path=str(tmp_path / "meta.pkl"), dataset_type=1,
                    verbose=False)
    return ds


def test_spec_validation():
    with pytest.raises(ValueError, match="not one of the training instruments"):
        P.parse_spec({"drums": [{"path": "x", "p": 0.1}]}, ["vocals", "other"])
    with pytest.raises(ValueError, match="sum to"):
        P.parse_spec({"vocals": [{"path": "a", "p": 0.7}, {"path": "b", "p": 0.4}]}, ["vocals", "other"])
    with pytest.raises(ValueError, match="unknown keys"):
        P.parse_spec({"vocals": [{"path": "a", "p": 0.1, "prob": 1}]}, ["vocals", "other"])
    with pytest.raises(ValueError, match="layers"):
        P.parse_spec({"other": [{"path": "a", "p": 0.1, "layers": [3, 1]}]}, ["vocals", "other"])
    out = P.parse_spec({"other": [{"path": "a", "p": 0.2, "layers": 2, "tile": True}]}, ["vocals", "other"])
    assert out["other"][0].layers == (2, 2) and out["other"][0].tile


def test_read_chunk_shapes_tiling_and_padding(tmp_path):
    rng = random.Random(0)
    x = np.linspace(-0.5, 0.5, 1000, dtype=np.float32)
    _write(str(tmp_path / "m.wav"), x)                               # mono, shorter than the chunk
    tiled = P.read_chunk(str(tmp_path / "m.wav"), 1000, 4410, True, rng)
    assert tiled.shape == (2, 4410) and np.allclose(tiled[0], tiled[1])
    assert np.abs(tiled).mean() > 0.2                                # filled everywhere, no silent tail
    padded = P.read_chunk(str(tmp_path / "m.wav"), 1000, 4410, False, rng)
    assert padded.shape == (2, 4410) and np.count_nonzero(padded[0]) <= 1000
    long = P.read_chunk(str(tmp_path / "m.wav"), 1000, 300, False, rng)
    assert long.shape == (2, 300)


def test_pool_draws_follow_p_and_use_pool_audio(tmp_path, data):
    ds = _dataset(tmp_path, data)
    spec = {"vocals": [{"path": str(data / "voc_pool"), "p": 0.5}],
            "other": [{"path": str(data / "ins_pool"), "p": 1.0, "tile": True, "min_sec": 0.1, "layers": [1, 2]}]}
    P.attach_pools(ds, spec, cache_dir=str(tmp_path), verbose=False)
    assert type(ds).__name__ == "PooledMSSDataset"
    assert len(ds.pools["other"][0].files) == 3                      # tiny.flac (100 frames) below min_sec
    from_pool, n = 0, 200
    for _ in range(n):
        res = ds.load_random_mix()                                   # [2 stems, 2 ch, CHUNK]
        assert res.shape == (2, 2, CHUNK)
        v_std, o_std = float(res[0].std()), float(res[1].std())
        assert o_std > 0.2                                           # p = 1: always the (tiled) instrument pool
        assert v_std < 0.1 or v_std > 0.35                           # a song stem or a pool clip, nothing else
        from_pool += v_std > 0.35
    assert 0.35 < from_pool / n < 0.65                               # p = 0.5
    assert sum(ds.pool_draws.values()) >= n
    ds.aug = True                                                    # augmentations + mixup run on pool chunks too
    for _ in range(20):
        res = ds.load_random_mix()
        assert res.shape == (2, 2, CHUNK) and bool(np.isfinite(res.numpy()).all())


def test_index_cache_and_sample_rate_check(tmp_path, data):
    pool = P.Pool(path=str(data / "voc_pool"), p=0.1)                 # clips of 0.6, 1.6, 2.6, 3.6 s
    P.index_pool(pool, SR, 2 * SR, cache_dir=str(tmp_path), verbose=False)
    assert len(pool.files) == 4 and len(list(tmp_path.glob("pool_*.pkl"))) == 1
    w = np.diff(np.concatenate([[0], pool.cum]))
    assert sorted(w) == [int(0.6 * SR), int(1.6 * SR), 2 * SR, 2 * SR]   # draw weight = length, capped at a chunk
    again = P.index_pool(P.Pool(path=str(data / "voc_pool"), p=0.1), SR, 2 * SR, cache_dir=str(tmp_path), verbose=False)
    assert again.files == pool.files                                 # from the cache
    with pytest.raises(ValueError, match="build_pool"):
        P.index_pool(P.Pool(path=str(data / "pool48k"), p=0.1), SR, CHUNK, verbose=False)


def test_pooled_dataset_pickles_into_spawned_workers(tmp_path, data):
    """macOS DataLoader workers are spawned: the dataset (with its swapped class) must pickle by name."""
    import torch
    ds = _dataset(tmp_path, data)
    P.attach_pools(ds, {"vocals": [{"path": str(data / "voc_pool"), "p": 1.0}]}, verbose=False)
    clone = pickle.loads(pickle.dumps(ds))
    assert type(clone) is type(ds) and clone.pools["vocals"][0].files == ds.pools["vocals"][0].files
    loader = torch.utils.data.DataLoader(ds, batch_size=2, num_workers=1, multiprocessing_context="spawn")
    y, x = next(iter(loader))
    assert y.shape == (2, 1, 2, CHUNK) and x.shape == (2, 2, CHUNK) and torch.isfinite(y).all()
    assert float(y.std()) > 0.2                                      # vocals came from the pool in the worker


def test_train_script_with_pools(tmp_path, data):
    pools_yaml = tmp_path / "pools.yaml"
    pools_yaml.write_text(yaml.dump({"vocals": [{"path": str(data / "voc_pool"), "p": 0.3}],
                                     "other": [{"path": str(data / "ins_pool"), "p": 0.3, "tile": True}]}))
    args = ["--model_type", "dr_roformer", "--config_path", _config(tmp_path), "--data_path", str(data / "train"),
            "--results_path", str(tmp_path / "run"), "--device", "cpu", "--precision", "fp32", "--num_workers", "0",
            "--total_steps", "2", "--log_every", "1", "--pools", str(pools_yaml)]
    env = dict(os.environ, MSST_ROOT=MSST_ROOT, PYTHONWARNINGS="ignore")
    r = subprocess.run([sys.executable, SCRIPT] + args, capture_output=True, text=True, env=env, timeout=600)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    assert "[pools] vocals: songs 0.70" in r.stdout and "[pools] other: songs 0.70" in r.stdout
    bad = tmp_path / "bad.yaml"
    bad.write_text(yaml.dump({"vocals": [{"path": str(tmp_path / "missing"), "p": 0.3}]}))
    r = subprocess.run([sys.executable, SCRIPT] + args[:-1] + [str(bad)], capture_output=True, text=True, env=env,
                       timeout=600)
    assert r.returncode != 0 and "is not a folder" in (r.stdout + r.stderr)
