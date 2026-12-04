#!/usr/bin/env python3
"""Audio files (a folder or a .zip, read in place) -> a training pool for msst_integration/pools.py. Original code (MIT).

Every file is decoded, resampled to --sr (soxr), and written as FLAC under --out, keeping the relative folders.
  --concat MIN   join the files of each folder (in name order, 0.3 s of silence between them) into files of at most
                 MIN minutes: thousands of short clips (GTSinger, VocalSet) become a few hundred files that give full
                 training chunks instead of mostly zero padding. 0 (default): one output per input (samples, loops).
  --include / --exclude   fnmatch patterns on the path inside --src (e.g. 'Sample-categories/DRUMS/*')
  --min_sec      skip inputs shorter than this (one-shots)
Channels are kept (mono stays mono; the loader duplicates it). Resumable: finished outputs are skipped, each one is
written to a temporary name first. Writes <out>/pool_manifest.csv (output, inputs, seconds, source sample rates).

  python tools/build_pool.py --src /mnt/datasets/dr_raw/gtsinger --out /mnt/datasets/dr_data/pools/gtsinger --concat 5
  python tools/build_pool.py --src Sample-categories.zip --include 'Sample-categories/DRUMS/*' --min_sec 2 \\
      --out /mnt/datasets/dr_data/pools/samples
"""
from __future__ import annotations

import argparse
import csv
import fnmatch
import io
import os
import sys
import time
import zipfile
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import soundfile as sf

EXT = (".wav", ".flac", ".aif", ".aiff", ".ogg")
GAP_SEC = 0.3
_ZIP = {}


def list_inputs(src, include, exclude):
    if zipfile.is_zipfile(src):
        with zipfile.ZipFile(src) as z:
            names = [i.filename for i in z.infolist() if not i.is_dir()]
    else:
        names = [os.path.relpath(os.path.join(r, f), src) for r, _, fs in os.walk(src) for f in fs]
    out = []
    for n in names:
        base = os.path.basename(n)
        if not n.lower().endswith(EXT) or base.startswith(".") or "__MACOSX" in n or "/.cache/" in "/" + n:
            continue
        if include and not any(fnmatch.fnmatch(n, p) for p in include):
            continue
        if exclude and any(fnmatch.fnmatch(n, p) for p in exclude):
            continue
        out.append(n)
    return sorted(out)


def read(src, name):
    if zipfile.is_zipfile(src):
        z = _ZIP.get(src)
        if z is None:
            z = _ZIP[src] = zipfile.ZipFile(src)
        data = io.BytesIO(z.read(name))
        return sf.read(data, dtype="float32", always_2d=True)
    return sf.read(os.path.join(src, name), dtype="float32", always_2d=True)


def resample(x, sr_in, sr_out):
    if sr_in == sr_out:
        return x
    import soxr
    return soxr.resample(x, sr_in, sr_out, quality="HQ").astype(np.float32)


def out_name(name, concat):
    stem = os.path.dirname(name) if concat else os.path.splitext(name)[0]
    return (stem or "root").replace(os.sep, "/")


def job(args):
    src, out_dir, key, names, sr, min_sec, concat_min, subtype = args
    rows, written, cur, cur_len, srcs = [], [], [], 0, set()
    limit = int(concat_min * 60 * sr) if concat_min else 0
    gap = np.zeros((int(GAP_SEC * sr), 1), np.float32)

    def flush(idx):
        nonlocal cur, cur_len
        if not cur:
            return
        ch = max(c.shape[1] for c, _ in cur)
        pieces = []
        for c, _ in cur:
            if c.shape[1] != ch:
                c = np.repeat(c, ch, axis=1)
            pieces += [c, np.repeat(gap, ch, axis=1)]
        y = np.concatenate(pieces[:-1]) if len(pieces) > 1 else pieces[0]
        peak = float(np.abs(y).max())
        if peak > 1.0:                                  # resampling can overshoot full-scale files
            y = y / peak * 0.999
        path = os.path.join(out_dir, key + (f"_{idx:02d}" if concat_min and idx else "") + ".flac")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp = path + ".part"
        sf.write(tmp, y, sr, subtype=subtype, format="FLAC")
        written.append((tmp, path))
        rows.append({"output": os.path.relpath(path, out_dir), "inputs": len(cur), "seconds": round(len(y) / sr, 2),
                     "source_sr": " ".join(sorted(srcs))})
        cur, cur_len = [], 0

    idx = 0
    for n in names:
        try:
            x, s = read(src, n)
        except Exception as e:
            rows.append({"output": "", "inputs": 0, "seconds": 0, "source_sr": f"error {n}: {e}"})
            continue
        if len(x) < min_sec * s or len(x) == 0:
            continue
        srcs.add(str(s))
        x = resample(x, s, sr)
        if limit and cur and cur_len + len(x) > limit:
            flush(idx)
            idx += 1
        cur.append((x, n))
        cur_len += len(x) + len(gap)
        if not concat_min:
            flush(0)
    flush(idx)
    for tmp, path in written[1:] + written[:1]:         # the first part last: its name marks the group as done
        os.replace(tmp, path)
    return rows


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--src", required=True, help="folder or .zip")
    p.add_argument("--out", required=True)
    p.add_argument("--include", nargs="*", default=[])
    p.add_argument("--exclude", nargs="*", default=[])
    p.add_argument("--sr", type=int, default=44100)
    p.add_argument("--min_sec", type=float, default=0.0)
    p.add_argument("--concat", type=float, default=0.0, help="minutes per output file when joining a folder's clips")
    p.add_argument("--subtype", default="PCM_16", choices=["PCM_16", "PCM_24"])
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    p.add_argument("--limit", type=int, default=0, help="only the first N groups (tests)")
    a = p.parse_args(argv)

    names = list_inputs(a.src, a.include, a.exclude)
    if not names:
        raise SystemExit(f"no audio files in {a.src} matching {a.include or '*'}")
    groups = defaultdict(list)
    for n in names:
        groups[out_name(n, a.concat)].append(n)
    keys = sorted(groups)[: a.limit or None]
    done = lambda k: os.path.isfile(os.path.join(a.out, k + ".flac")) or os.path.isfile(os.path.join(a.out, k + "_01.flac"))  # noqa: E731
    todo = [k for k in keys if not done(k)]
    print(f"{len(names)} files in {len(keys)} groups; {len(keys) - len(todo)} already built; {len(todo)} to build "
          f"with {a.workers} workers", flush=True)
    os.makedirs(a.out, exist_ok=True)
    rows, t0 = [], time.time()
    with ProcessPoolExecutor(a.workers) as ex:
        futs = [ex.submit(job, (a.src, a.out, k, groups[k], a.sr, a.min_sec, a.concat, a.subtype)) for k in todo]
        for i, f in enumerate(as_completed(futs), 1):
            rows += f.result()
            if i % 200 == 0 or i == len(futs):
                el = time.time() - t0
                print(f"{i}/{len(futs)} groups, {sum(r['seconds'] for r in rows) / 3600:.1f} h written, "
                      f"{el / 60:.1f} min, eta {el / i * (len(futs) - i) / 60:.0f} min", flush=True)
    man = os.path.join(a.out, "pool_manifest.csv")
    new = not os.path.isfile(man)
    with open(man, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["output", "inputs", "seconds", "source_sr"])
        if new:
            w.writeheader()
        w.writerows(rows)
    errors = [r for r in rows if r["source_sr"].startswith("error")]
    print(f"done: {sum(1 for r in rows if r['output'])} files, {sum(r['seconds'] for r in rows) / 3600:.2f} h, "
          f"{len(errors)} read errors -> {a.out}", flush=True)
    for r in errors[:10]:
        print("  " + r["source_sr"], file=sys.stderr)


if __name__ == "__main__":
    main()
