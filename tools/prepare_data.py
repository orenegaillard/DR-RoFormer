#!/usr/bin/env python3
"""Build the 2-stem (vocals / other) dataset in MSST layout from MUSDB18-HQ and MoisesDB.

Output (FLAC by default, 44.1 kHz stereo):
  <out>/train/<song>/vocals.flac, other.flac           (MSST dataset_type 1)
  <out>/valid/<song>/mixture.flac, vocals.flac, other.flac   (MSST valid.py; ~10 % of MoisesDB)
  <out>/test_musdb/<song>/mixture.flac, vocals.flac, other.flac  (MUSDB18-HQ test: final evaluation ONLY)
  <out>/split.json                                       (exact song lists, seed, per-song gain)

Stem mapping:
  MUSDB18-HQ: vocals = vocals.wav; other = drums + bass + other.
  MoisesDB:   vocals = every file in the 'vocals' stem folder (lead, background, other vocals);
              other  = every file in all other stem folders. Mixture = vocals + other (MoisesDB is
              unmastered, the mix is the sum of stems; notes/2307.15913.md).
Never puts MUSDB18-HQ test songs in train/valid. Add a private dataset later with --extra_root
(same layout as MUSDB18-HQ: <song>/<stem>.wav with a vocals file; every other file counts as other).

Levels of --extra_root songs (default --extra_level moisesdb): multitrack sessions are raw sums at the session's
recording levels (tools/build_stems.py), so their stems can sit far from the rest of the data (a vocal 20 dB under
its instrumental, a summed multi-mic drum kit 10 dB too loud). Training draws each stem from a random song
(dataset_type 1), so what matters is each stem's level relative to the other sources: every extra vocals and other
stem is scaled so the median of its active 1-s RMS frames equals the MoisesDB train median for that stem (vocals
-29.2 dBFS over frames above -45; other -24.6 dBFS over frames above -60; measured 2026-11-30 on 100 MoisesDB
train songs), gain limited to +-12 dB, no gain if fewer than 6 active frames (instrumentals' silent vocals).
Gains are recorded in split.json 'extra_level_gain_db'. MUSDB18-HQ and MoisesDB themselves are never changed.
--extra_level off keeps the extra songs' own levels.

Clipping: FLAC stores integers, so a song whose vocals, other or their sum peaks above full scale
is scaled down to 0.999 as a whole (every stem by the same gain, so vocals + other = mixture still holds). The
gain is recorded in split.json.

Sources can be extracted folders or the downloaded .zip archives, local or by URL. A URL is read
with HTTP range requests, one song at a time, so the archive is never stored: this is how the data
is prepared inside a Kaggle CPU notebook (MoisesDB is ~149 GB, more than a Kaggle disk). Songs whose
output already exists are skipped, so an interrupted run can be repeated.

Usage:
  python tools/prepare_data.py --musdb_root /data/musdb18hq --moisesdb_root /data/moisesdb/moisesdb_v0.1 \\
         --out /data/vocals2stem --valid_fraction 0.1 --seed 0
  python tools/prepare_data.py --musdb_root "https://zenodo.org/records/3338373/files/musdb18hq.zip?download=1" \\
         --out /kaggle/working/musdb2stem
  python tools/prepare_data.py --moisesdb_root "<download link from the MoisesDB email>" --out /kaggle/working/moisesdb2stem
"""
import argparse
import glob
import io
import json
import os
import random
import re
import shutil
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
import urllib.request
import zipfile
from contextlib import contextmanager

import numpy as np
import soundfile as sf

SR = 44100
PEAK = 0.999
MUSDB_OTHER = ("drums", "bass", "other")


# ---------------------------------------------------------------------------------------------
# Audio
# ---------------------------------------------------------------------------------------------
def read(path):
    x, sr = sf.read(path, dtype="float32", always_2d=True)
    if sr != SR:
        raise ValueError(f"{path}: sample rate {sr} != {SR}")
    if x.shape[1] == 1:
        x = np.repeat(x, 2, axis=1)
    return x[:, :2]


def sum_files(paths, length=None):
    acc = None
    for p in paths:
        x = read(p)
        if acc is None:
            acc = x.copy()
        else:
            n = max(len(acc), len(x))
            acc = np.pad(acc, ((0, n - len(acc)), (0, 0)))
            acc[:len(x)] += x
    if acc is None:
        acc = np.zeros((length or 0, 2), dtype=np.float32)
    return acc


# (target median dBFS of active 1-s frames, activity floor dBFS); MoisesDB train medians, see the docstring
EXTRA_LEVELS = {"moisesdb": {"vocals": (-29.2, -45.0), "other": (-24.6, -60.0)}}
MAX_LEVEL_GAIN_DB = 12.0


def match_level(x, target_db, floor_db, max_gain_db=MAX_LEVEL_GAIN_DB):
    """Scale x so the median RMS of its active 1-s frames (> floor_db) is target_db. Returns (x, gain_db)."""
    n = len(x) // SR
    if n == 0:
        return x, 0.0
    fr = 10 * np.log10(np.mean(x[:n * SR].astype(np.float64).reshape(n, SR, -1) ** 2, axis=(1, 2)) + 1e-12)
    act = fr[fr > floor_db]
    if len(act) < 6:
        return x, 0.0
    g = float(np.clip(target_db - np.median(act), -max_gain_db, max_gain_db))
    return (x * np.float32(10 ** (g / 20))).astype(np.float32), round(g, 2)


def write_song(dst, vocals, other, with_mix, fmt, bits=16):
    """Writes vocals / other (and the mixture); returns (seconds, gain applied against clipping)."""
    n = max(len(vocals), len(other))
    vocals = np.pad(vocals, ((0, n - len(vocals)), (0, 0)))
    other = np.pad(other, ((0, n - len(other)), (0, 0)))
    mix = vocals + other
    peak = max(float(np.abs(a).max()) if n else 0.0 for a in (vocals, other, mix))
    gain = PEAK / peak if peak > 1.0 else 1.0
    if gain != 1.0:
        vocals, other, mix = vocals * gain, other * gain, mix * gain
    sub = {16: "PCM_16", 24: "PCM_24"}[bits] if fmt == "flac" else "FLOAT"
    tmp = dst + ".partial"
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp)
    sf.write(os.path.join(tmp, f"vocals.{fmt}"), vocals, SR, subtype=sub)
    sf.write(os.path.join(tmp, f"other.{fmt}"), other, SR, subtype=sub)
    if with_mix:
        sf.write(os.path.join(tmp, f"mixture.{fmt}"), mix, SR, subtype=sub)
    shutil.rmtree(dst, ignore_errors=True)
    os.replace(tmp, dst)                 # a song folder only appears once it is complete
    return n / SR, gain


# ---------------------------------------------------------------------------------------------
# Sources: folders, local zips, zips by URL (HTTP range requests)
# ---------------------------------------------------------------------------------------------
class HttpRangeFile(io.RawIOBase):
    """Seekable read-only file over HTTP(S) range requests (for zipfile on a remote archive)."""

    def __init__(self, url, retries=6):
        self.url, self.pos, self.retries = url, 0, retries
        self.size = self._size()

    def _open(self, start, end):
        req = urllib.request.Request(self.url, headers={"Range": f"bytes={start}-{end}",
                                                        "User-Agent": "dataset-prep/1.0"})
        return urllib.request.urlopen(req, timeout=120)

    def _size(self):
        with self._open(0, 0) as r:
            cr = r.headers.get("Content-Range")
            if r.status != 206 or not cr:
                raise SystemExit(f"{self.url[:80]}...: the server does not support range requests; "
                                 "download the archive first and pass its local path")
            return int(cr.split("/")[-1])

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=io.SEEK_SET):
        self.pos = {io.SEEK_SET: offset, io.SEEK_CUR: self.pos + offset, io.SEEK_END: self.size + offset}[whence]
        return self.pos

    def readinto(self, b):
        n = min(len(b), self.size - self.pos)
        if n <= 0:
            return 0
        for attempt in range(self.retries):
            try:
                with self._open(self.pos, self.pos + n - 1) as r:
                    data = r.read()
                if len(data) != n:
                    raise IOError(f"short read {len(data)} of {n}")
                b[:n] = data
                self.pos += n
                return n
            except Exception as e:  # network hiccup: back off and retry
                if attempt == self.retries - 1:
                    raise
                wait = 2 ** attempt
                print(f"  [http] {type(e).__name__}: {e}; retrying in {wait} s", flush=True)
                time.sleep(wait)
        return 0


def open_zip(src):
    if re.match(r"https?://", src):
        return zipfile.ZipFile(io.BufferedReader(HttpRangeFile(src), buffer_size=16 << 20))
    return zipfile.ZipFile(src)


class FolderSongs:
    """Songs as folders: key -> folder; `local(key)` yields the folder itself."""

    def __init__(self, songs):
        self.songs = songs

    def keys(self):
        return sorted(self.songs)

    @contextmanager
    def local(self, key):
        yield self.songs[key]


class ZipSongs:
    """Songs inside a zip: key -> member prefix; `local(key)` extracts that song to a temp folder.
    Each worker thread opens its own handle on the archive (one HTTP connection per worker)."""

    def __init__(self, src, zf, prefixes, skip=None):
        self.src, self.prefixes = src, prefixes
        self.names = [n for n in zf.namelist() if not (skip and re.search(skip, n))]
        self._tls = threading.local()
        self._tls.zf = zf

    @property
    def zf(self):
        if getattr(self._tls, "zf", None) is None:
            self._tls.zf = open_zip(self.src)
        return self._tls.zf

    def keys(self):
        return sorted(self.prefixes)

    @contextmanager
    def local(self, key):
        prefix = self.prefixes[key]
        tmp = tempfile.mkdtemp(prefix="song_")
        try:
            for name in self.names:
                if name.startswith(prefix) and not name.endswith("/"):
                    dst = os.path.join(tmp, name[len(prefix):])
                    os.makedirs(os.path.dirname(dst), exist_ok=True)
                    with self.zf.open(name) as fi, open(dst, "wb") as fo:
                        shutil.copyfileobj(fi, fo, 16 << 20)
            yield tmp
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


def musdb_sources(src):
    """{"train": songs, "test": songs}, keys = song names (MUSDB18-HQ layout <split>/<song>/<stem>.wav)."""
    if os.path.isdir(src):
        return {split: FolderSongs({os.path.basename(d): d for d in glob.glob(os.path.join(glob.escape(src), split, "*"))
                                    if os.path.isdir(d)}) for split in ("train", "test")}
    zf = open_zip(src)
    pat = re.compile(r"^(.*?)(train|test)/([^/]+)/vocals\.wav$")
    out = {"train": {}, "test": {}}
    for name in zf.namelist():
        m = pat.match(name)
        if m:
            out[m.group(2)][m.group(3)] = name[:-len("vocals.wav")]
    if not out["train"]:
        raise SystemExit(f"{src}: no train/<song>/vocals.wav entries; is this the MUSDB18-HQ archive?")
    return {split: ZipSongs(src, zf, songs, skip=r"/mixture\.wav$") for split, songs in out.items()}  # mixture unused


def moises_sources(src):
    """Songs keyed by their folder name (track UUID); each holds data.json and <stem>/<file>.wav."""
    if os.path.isdir(src):
        return FolderSongs({os.path.basename(d): d for d in glob.glob(os.path.join(glob.escape(src), "*"))
                            if os.path.isdir(d) and os.path.exists(os.path.join(d, "data.json"))})
    zf = open_zip(src)
    songs = {}
    for name in zf.namelist():
        if name.endswith("/data.json"):
            prefix = name[:-len("data.json")]
            songs[os.path.basename(prefix.rstrip("/"))] = prefix
    if not songs:
        raise SystemExit(f"{src}: no <track>/data.json entries; is this the MoisesDB archive?")
    return ZipSongs(src, zf, songs)


def moises_stems(song):
    voc, oth = [], []
    for stem_dir in sorted(glob.glob(os.path.join(glob.escape(song), "*"))):
        if not os.path.isdir(stem_dir):
            continue
        files = sorted(glob.glob(os.path.join(glob.escape(stem_dir), "*.wav")))
        (voc if os.path.basename(stem_dir).lower() == "vocals" else oth).extend(files)
    return voc, oth


# ---------------------------------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--musdb_root", default=None, help="MUSDB18-HQ folder, .zip, or .zip URL")
    p.add_argument("--moisesdb_root", default=None, help="moisesdb_v0.1 folder, .zip, or .zip URL")
    p.add_argument("--extra_root", default=None, help="future private data, MUSDB-like layout")
    p.add_argument("--extra_level", choices=["moisesdb", "off"], default="moisesdb",
                   help="per-stem level match of --extra_root songs (see the docstring)")
    p.add_argument("--out", required=True)
    p.add_argument("--valid_fraction", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--format", choices=["flac", "wav"], default="flac")
    p.add_argument("--bits", type=int, choices=[16, 24], default=16,
                   help="FLAC sample format (16: the sources' own resolution; fits Kaggle's 20 GB output)")
    p.add_argument("--skip_test", action="store_true")
    p.add_argument("--max_songs", type=int, default=None, help="per source, for a quick trial")
    p.add_argument("--workers", type=int, default=4, help="songs processed in parallel (one connection each)")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    split_path = os.path.join(a.out, "split.json")
    split = {"seed": a.seed, "valid_fraction": a.valid_fraction, "train": [], "valid": [], "test_musdb": [],
             "gain": {}}
    level_gain = {}                  # extra songs: name -> [vocals dB, other dB]
    try:                             # a re-run skips finished songs: keep the gains recorded for them
        old = json.load(open(split_path))
    except (OSError, ValueError):
        old = {}
    t0, done, lock = time.time(), [0], threading.Lock()
    jobs = []        # (part, name, dst, make, with_mix, label, meta); processed in parallel, recorded in order

    def song(job):
        """make() -> (vocals, other) arrays; skips songs already written."""
        part, name, dst, make, with_mix, label, meta = job
        if os.path.isfile(os.path.join(dst, f"other.{a.format}")):
            print(f"  skip (exists) {label}", flush=True)
            return None
        v, o = make()
        sec, gain = write_song(dst, v, o, with_mix, a.format, a.bits)
        with lock:
            done[0] += 1
            print(f"  [{done[0]}/{len(jobs)}] {label}: {sec / 60:.1f} min" + (f", gain {gain:.3f}" if gain != 1 else "")
                  + f"  ({(time.time() - t0) / 60:.1f} min elapsed)", flush=True)
        return sec, gain

    if a.musdb_root:
        src = musdb_sources(a.musdb_root)
        parts = [("train", "train", False)] + ([] if a.skip_test else [("test", "test_musdb", True)])
        for mus_split, part, with_mix in parts:
            for key in src[mus_split].keys()[:a.max_songs]:
                name = ("musdb_" + key) if part == "train" else key
                dst = os.path.join(a.out, part, name)

                def make(key=key, s=src[mus_split]):
                    with s.local(key) as d:
                        return read(os.path.join(d, "vocals.wav")), sum_files([os.path.join(d, f"{x}.wav") for x in MUSDB_OTHER])
                jobs.append((part, name, dst, make, with_mix, f"MUSDB {mus_split}/{key}", None))

    if a.moisesdb_root:
        src = moises_sources(a.moisesdb_root)
        songs = src.keys()
        rng = random.Random(a.seed)
        order = songs[:]
        rng.shuffle(order)
        n_valid = max(1, round(a.valid_fraction * len(songs)))
        valid = set(order[:n_valid])
        for key in songs[:a.max_songs]:
            name = "moises_" + key
            part = "valid" if key in valid else "train"
            meta = {"name": name}

            def make(key=key, meta=meta):
                with src.local(key) as d:
                    info = json.load(open(os.path.join(d, "data.json")))
                    meta.update({k: info.get(k) for k in ("artist", "song", "genre")})
                    voc, oth = moises_stems(d)
                    meta["has_vocals"] = bool(voc)
                    o = sum_files(oth)
                    return sum_files(voc, length=len(o)), o
            jobs.append((part, name, os.path.join(a.out, part, name), make, part == "valid", f"MoisesDB {part}/{key}", meta))

    if a.extra_root:
        for d in sorted(x for x in glob.glob(os.path.join(glob.escape(a.extra_root), "*")) if os.path.isdir(x)):
            files = sorted(glob.glob(os.path.join(glob.escape(d), "*.wav")) + glob.glob(os.path.join(glob.escape(d), "*.flac")))
            voc = [f for f in files if os.path.basename(f).lower().startswith("vocals")]
            oth = [f for f in files if f not in voc and not os.path.basename(f).lower().startswith("mixture")]
            name = "extra_" + os.path.basename(d)

            def make(voc=voc, oth=oth, name=name):
                o = sum_files(oth)
                v = sum_files(voc, len(o))
                if a.extra_level != "off":
                    lv = EXTRA_LEVELS[a.extra_level]
                    v, gv = match_level(v, *lv["vocals"])
                    o, go = match_level(o, *lv["other"])
                    level_gain[name] = [gv, go]
                return v, o
            jobs.append(("train", name, os.path.join(a.out, "train", name), make, False, f"extra/{name}", None))

    with ThreadPoolExecutor(max(1, a.workers)) as ex:
        results = list(ex.map(song, jobs))
    for (part, name, _, _, _, _, meta), res in zip(jobs, results):
        split[part].append(meta if meta is not None else name)
        if res is None:
            if name in old.get("gain", {}):
                split["gain"][name] = old["gain"][name]
            if name in old.get("extra_level_gain_db", {}):
                level_gain[name] = old["extra_level_gain_db"][name]
        elif res[1] != 1.0:
            split["gain"][name] = res[1]
    if a.extra_root:
        split["extra_level"] = a.extra_level
        split["extra_level_gain_db"] = {k: level_gain[k] for k in sorted(level_gain)}

    with open(split_path, "w") as f:
        json.dump(split, f, indent=1)
    print(f"train songs {len(split['train'])}, valid songs {len(split['valid'])}, test songs {len(split['test_musdb'])}; "
          f"{done[0]} written this run in {(time.time() - t0) / 60:.1f} min; {len(split['gain'])} songs scaled "
          f"down against clipping (see split.json 'gain'). Output: {a.out}")


if __name__ == "__main__":
    sys.exit(main())
