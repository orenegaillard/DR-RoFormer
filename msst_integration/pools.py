# Unpaired source pools for MSST dataset type 1 (random mixing). Original code (MIT).
#
# MSST's type-1 loader draws every stem of a training example from a random song folder that holds ALL the stems.
# Material that has only one side (solo singing such as VocalSet / GTSinger, instrument samples and loops) cannot
# live there: a folder without other.* makes load_source raise FileNotFoundError. A pool is a folder tree of plain
# audio files (any names, any depth) that stands in for one stem with a given probability:
#
#   vocals:                                    # pools.yaml, passed with train_resumable.py --pools
#     - {path: /data/pools/gtsinger, p: 0.08}
#     - {path: /data/pools/vocalset, p: 0.04}
#   other:
#     - {path: /data/pools/samples_instr, p: 0.15, layers: [1, 3], tile: true, min_sec: 2.0}
#
# For each stem draw, pool i is used with probability p_i (sum <= 1); otherwise the song folders are used as before.
# So the paired songs keep (1 - sum p) of the draws whatever the pool sizes (MSST picks a FILE uniformly, so 28k
# GTSinger clips in the song list would have swamped the 500 songs). Inside a pool, files are drawn with probability
# proportional to their length (min(len, chunk)), so short clips are not over-sampled.
#   layers [a, b]  sum a..b files drawn at random (instrument beds from single-instrument samples)
#   tile           a file shorter than the chunk is repeated to fill it (loops), else zero-padded (MSST default)
#   min_sec        files shorter than this are not indexed
# Each drawn chunk obeys the same quiet-chunk rule (audio.min_mean_abs) and the same per-stem augmentations as a
# song stem; mixup may combine pool and song sources. Pool files must be at the training sample rate (checked).
from __future__ import annotations

import hashlib
import os
import pickle
import random
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import numpy as np

AUDIO_EXT = (".wav", ".flac")


@dataclass
class Pool:
    path: str
    p: float
    layers: Tuple[int, int] = (1, 1)
    tile: bool = False
    min_sec: float = 0.0
    files: List[Tuple[str, int]] = field(default_factory=list)   # (path, frames)
    cum: np.ndarray = None                                        # cumulative draw weights

    def pick(self, rng: random.Random) -> Tuple[str, int]:
        i = int(np.searchsorted(self.cum, rng.random() * self.cum[-1], side="right"))
        return self.files[min(i, len(self.files) - 1)]


def parse_spec(spec: dict, instruments) -> Dict[str, List[Pool]]:
    """{'vocals': [{path, p, ...}], ...} -> {instr: [Pool]}; validates keys and probabilities."""
    out: Dict[str, List[Pool]] = {}
    for instr, entries in (spec or {}).items():
        if instr not in instruments:
            raise ValueError(f"pools: '{instr}' is not one of the training instruments {list(instruments)}")
        pools = []
        for e in entries or []:
            unknown = set(e) - {"path", "p", "layers", "tile", "min_sec"}
            if unknown:
                raise ValueError(f"pools.{instr}: unknown keys {sorted(unknown)}")
            lay = e.get("layers", [1, 1])
            lay = (int(lay), int(lay)) if isinstance(lay, (int, float)) else (int(lay[0]), int(lay[1]))
            if not (1 <= lay[0] <= lay[1]):
                raise ValueError(f"pools.{instr}: layers must be [a, b] with 1 <= a <= b, got {lay}")
            p = float(e["p"])
            if not 0.0 < p <= 1.0:
                raise ValueError(f"pools.{instr}: p must be in (0, 1], got {p}")
            pools.append(Pool(path=os.path.abspath(e["path"]), p=p, layers=lay, tile=bool(e.get("tile", False)),
                              min_sec=float(e.get("min_sec", 0.0))))
        total = sum(q.p for q in pools)
        if total > 1.0 + 1e-9:
            raise ValueError(f"pools.{instr}: probabilities sum to {total:.3f} > 1")
        if pools:
            out[instr] = pools
    return out


def load_spec(path: str) -> dict:
    import yaml
    with open(path) as f:
        return yaml.safe_load(f) or {}


def _info(path):
    import soundfile as sf
    try:
        i = sf.info(path)
        return path, int(i.frames), int(i.samplerate)
    except Exception:
        return path, 0, 0


def index_pool(pool: Pool, sr: int, chunk: int, cache_dir: str = None, workers: int = 16, verbose: bool = True) -> Pool:
    """Fills pool.files / pool.cum. Cached in cache_dir (keyed by the pool path, file list and settings)."""
    files = sorted(os.path.join(r, f) for r, _, fs in os.walk(pool.path) for f in fs
                   if f.lower().endswith(AUDIO_EXT) and not f.startswith("."))
    if not files:
        raise ValueError(f"pool {pool.path}: no .wav/.flac files")
    key = hashlib.sha1(("\n".join(files) + f"|{sr}|{pool.min_sec}").encode()).hexdigest()[:16]
    cache = os.path.join(cache_dir, f"pool_{key}.pkl") if cache_dir else None
    rows = None
    if cache and os.path.isfile(cache):
        try:
            with open(cache, "rb") as f:
                rows = pickle.load(f)
        except Exception:
            rows = None
    if rows is None:
        with ThreadPoolExecutor(max(1, workers)) as ex:
            rows = list(ex.map(_info, files))
        if cache:
            tmp = cache + ".tmp"
            with open(tmp, "wb") as f:
                pickle.dump(rows, f)
            os.replace(tmp, cache)
    bad_sr = [p for p, n, s in rows if n > 0 and s != sr]
    unreadable = [p for p, n, s in rows if n == 0]
    if bad_sr:
        raise ValueError(f"pool {pool.path}: {len(bad_sr)} files are not at {sr} Hz (e.g. {bad_sr[0]}): "
                         f"convert them first (tools/build_pool.py)")
    min_frames = int(pool.min_sec * sr)
    pool.files = [(p, n) for p, n, s in rows if n > 0 and n >= min_frames]
    if not pool.files:
        raise ValueError(f"pool {pool.path}: no usable file (min_sec {pool.min_sec})")
    w = np.array([min(n, chunk) for _, n in pool.files], dtype=np.float64)
    pool.cum = np.cumsum(w)
    if verbose:
        hours = sum(n for _, n in pool.files) / sr / 3600
        print(f"[pools] {pool.path}: {len(pool.files)} files, {hours:.1f} h, p={pool.p}, layers={list(pool.layers)}, "
              f"tile={pool.tile}" + (f" ({len(unreadable)} unreadable skipped)" if unreadable else ""))
    return pool


def read_chunk(path: str, frames: int, chunk: int, tile: bool, rng: random.Random) -> np.ndarray:
    """[2, chunk] float32. Longer files: a random window. Shorter: tiled (loops) or zero-padded at a random place."""
    import soundfile as sf
    if frames >= chunk:
        start = rng.randrange(frames - chunk + 1)
        x = sf.read(path, dtype="float32", start=start, frames=chunk, always_2d=True)[0]
    else:
        x = sf.read(path, dtype="float32", always_2d=True)[0]
        if len(x) == 0:
            return np.zeros((2, chunk), np.float32)
        if tile:
            reps = -(-chunk // len(x)) + 1
            x = np.tile(x, (reps, 1))
            off = rng.randrange(len(x) - chunk + 1)
            x = x[off: off + chunk]
        else:
            pad_before = rng.randrange(chunk - len(x) + 1)
            x = np.pad(x, ((pad_before, chunk - len(x) - pad_before), (0, 0)))
    if x.shape[0] < chunk:                      # a file shorter than its header said
        x = np.pad(x, ((0, chunk - x.shape[0]), (0, 0)))
    x = x[:chunk]
    if x.shape[1] == 1:
        x = np.repeat(x, 2, axis=1)
    elif x.shape[1] > 2:
        x = x[:, :2]
    return np.ascontiguousarray(x.T, dtype=np.float32)


def draw(pool: Pool, chunk: int, min_mean_abs: float, rng: random.Random, tries: int = 50):
    """One pool chunk ([2, chunk]) above the quiet threshold, or None after `tries` quiet draws."""
    for _ in range(tries):
        n = rng.randint(pool.layers[0], pool.layers[1])
        acc = None
        for k in range(n):
            path, frames = pool.pick(rng)
            try:
                x = read_chunk(path, frames, chunk, pool.tile, rng)
            except Exception as e:                # a broken file must not stop training
                print(f"[pools] read error {path}: {e}")
                x = np.zeros((2, chunk), np.float32)
            if k > 0:
                x *= rng.uniform(0.5, 1.0)        # layers at different levels
            acc = x if acc is None else acc + x
        if np.abs(acc).mean() >= min_mean_abs:
            return acc
    return None


def make_pooled_class(base):
    """Subclass of MSST's MSSDataset whose load_source draws from the pools first (type 1 only)."""

    class PooledMSSDataset(base):
        def load_source(self, metadata, instr):
            import torch
            pools = getattr(self, "pools", {}).get(instr)
            if pools and self.dataset_type == 1:
                rng = self._pool_rng()
                r, acc = rng.random(), 0.0
                for pool in pools:
                    acc += pool.p
                    if r < acc:
                        x = draw(pool, self.chunk_size, float(self.min_mean_abs), rng)
                        if x is None:
                            break                 # only quiet chunks in that pool: use a song instead
                        self.pool_draws[pool.path] = self.pool_draws.get(pool.path, 0) + 1
                        if self.aug:
                            x = self.augm_data(x, instr)
                        return torch.tensor(x, dtype=torch.float32)
            return super().load_source(metadata, instr)

        def _pool_rng(self):
            # One generator per process: DataLoader workers are forked with the same state, so it is re-seeded from
            # the worker's torch seed (unique per worker and epoch) the first time each worker uses it.
            import torch
            info = torch.utils.data.get_worker_info()
            wid = info.seed if info is not None else -1
            if getattr(self, "_pool_rng_owner", None) != wid:
                self._pool_rng_obj = random.Random(wid if wid != -1 else random.random())
                self._pool_rng_owner = wid
            return self._pool_rng_obj

    PooledMSSDataset.__name__ = PooledMSSDataset.__qualname__ = "PooledMSSDataset"
    return PooledMSSDataset


_CLASSES = {}


def _pooled_class(base=None):
    """One PooledMSSDataset per base class, importable as pools.PooledMSSDataset (module __getattr__ below), so a
    dataset can be pickled into spawned DataLoader workers (macOS) and the class found again by name."""
    if base is None:
        from utils.dataset import MSSDataset as base
    if base not in _CLASSES:
        cls = make_pooled_class(base)
        cls.__module__ = __name__
        _CLASSES[base] = cls
    return _CLASSES[base]


def __getattr__(name):
    if name == "PooledMSSDataset":
        return _pooled_class()
    raise AttributeError(name)


def attach_pools(dataset, spec: dict, cache_dir: str = None, verbose: bool = True):
    """Turns an MSSDataset (type 1) into a PooledMSSDataset in place and indexes the pools. Returns the dataset."""
    if not spec:
        return dataset
    if dataset.dataset_type != 1:
        raise ValueError(f"pools need dataset_type 1 (random mixing), not {dataset.dataset_type}")
    pools = parse_spec(spec, list(dataset.instruments))
    sr = int(dataset.config.audio.sample_rate)
    for plist in pools.values():
        for pool in plist:
            index_pool(pool, sr, int(dataset.chunk_size), cache_dir=cache_dir, verbose=verbose)
    if type(dataset).__name__ != "PooledMSSDataset":
        dataset.__class__ = _pooled_class(type(dataset))
    dataset.pools = pools
    dataset.pool_draws = {}
    if verbose:
        for instr, plist in pools.items():
            print(f"[pools] {instr}: songs {1 - sum(q.p for q in plist):.2f}, "
                  + ", ".join(f"{os.path.basename(q.path)} {q.p:.2f}" for q in plist))
    return dataset
