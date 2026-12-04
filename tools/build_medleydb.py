#!/usr/bin/env python3
"""MedleyDB (stems-only FLAC release) -> <out>/<song>/{vocals,instrumental}.flac, like tools/build_stems.py does for
Cambridge-MT. Original code (MIT). MedleyDB: CC BY-NC-SA 4.0 (Bittner et al., ISMIR 2014 / 2016).

Input: <root>/<Artist - Title>_STEMS/STEM_NN_<instrument>.flac (the instrument is MedleyDB's own label).
  vocals        male/female singer, vocalists (backing), male/female rapper, male/female speaker, choir
  skipped       Main_System (a stereo room pair: the whole band, singer included), fx-processed_sound, sampler, scratches
                (may hide vocal samples): "unsure -> skip", so a skipped stem is in neither file and
                vocals + instrumental stays an exact pair
  instrumental  every other instrument
Songs that are in MUSDB18 (--musdb_names: folders or text files listing MUSDB song names, train and test) are dropped:
test songs are the final evaluation, train songs are already in training. Names are compared lowercased, letters and
digits only ("A Classic Education - Night Owl" == "A Classic Education - NightOwl").
A song whose summed stems would clip is scaled down as a whole (same gain on both files). Writes build_report.csv.

  python tools/build_medleydb.py --root medleydb_v1 --out medleydb_v1_stems \
      --musdb_names /mnt/datasets/dr_data/musdb2stem/train /mnt/datasets/dr_data/musdb2stem/test_musdb
"""
from __future__ import annotations

import argparse
import csv
import glob
import os
import re
import shutil
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import soundfile as sf

VOCALS = {"male_singer", "female_singer", "vocalists", "male_rapper", "female_rapper", "male_speaker", "female_speaker",
          "choir"}
SKIP = {"main_system", "fx-processed_sound", "sampler", "scratches"}
PEAK = 0.99


PREFIXES = ("musdb_", "moises_", "extra_")   # tools/prepare_data.py folder prefixes (its MUSDB train folders are musdb_<name>)


def key(name: str) -> str:
    low = name.lower()
    for pre in PREFIXES:
        if low.startswith(pre):
            low = low[len(pre):]
    return re.sub(r"[^a-z0-9]", "", low)


def instrument(path: str) -> str:
    return re.sub(r"^STEM_\d+_", "", os.path.basename(path)).rsplit(".", 1)[0].lower()


def musdb_keys(sources) -> set:
    keys = set()
    for s in sources:
        if os.path.isdir(s):
            keys |= {key(d) for d in os.listdir(s)}
        elif os.path.isfile(s):
            keys |= {key(line.strip()) for line in open(s) if line.strip() and not line.startswith("#")}
    return keys


def build(job):
    song_dir, out_dir = job
    name = os.path.basename(song_dir.rstrip("/"))
    name = name[: -len("_STEMS")] if name.endswith("_STEMS") else name
    stems = sorted(glob.glob(os.path.join(glob.escape(song_dir), "*.flac")) + glob.glob(os.path.join(glob.escape(song_dir), "*.wav")))
    groups = {"vocals": [], "instrumental": [], "skipped": []}
    for p in stems:
        ins = instrument(p)
        groups["skipped" if ins in SKIP else "vocals" if ins in VOCALS else "instrumental"].append(p)
    row = {"song": name, "n_vocals": len(groups["vocals"]), "n_instrumental": len(groups["instrumental"]),
           "skipped": " ".join(instrument(p) for p in groups["skipped"]), "status": "ok", "gain_db": 0.0, "minutes": 0.0}
    if not groups["instrumental"] and not groups["vocals"]:
        row["status"] = "no usable stems"
        return row
    sums, sr0 = {}, None
    for part in ("vocals", "instrumental"):
        acc = None
        for p in groups[part]:
            x, sr = sf.read(p, dtype="float32", always_2d=True)
            if sr0 is None:
                sr0 = sr
            if sr != sr0:
                row["status"] = f"sample rate {sr} != {sr0}"
                return row
            if x.shape[1] == 1:
                x = np.repeat(x, 2, axis=1)
            if acc is None:
                acc = x
            else:
                n = max(len(acc), len(x))
                acc = np.pad(acc, ((0, n - len(acc)), (0, 0))) + np.pad(x, ((0, n - len(x)), (0, 0)))
        sums[part] = acc
    n = max(len(v) for v in sums.values() if v is not None)
    for part in sums:
        sums[part] = np.zeros((n, 2), np.float32) if sums[part] is None else np.pad(sums[part], ((0, n - len(sums[part])), (0, 0)))
    peak = float(max(np.abs(sums["vocals"] + sums["instrumental"]).max(), np.abs(sums["vocals"]).max(), np.abs(sums["instrumental"]).max()))
    g = PEAK / peak if peak > PEAK else 1.0
    os.makedirs(os.path.join(out_dir, name), exist_ok=True)
    for part in ("vocals", "instrumental"):
        sf.write(os.path.join(out_dir, name, part + ".flac"), (sums[part] * g).astype(np.float32), sr0, subtype="PCM_24")
    row["gain_db"] = round(20 * np.log10(g), 2)
    row["minutes"] = round(n / sr0 / 60, 2)
    return row


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--musdb_names", nargs="*", default=[], help="MUSDB18 song folders or name lists (train and test)")
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args(argv)
    mk = musdb_keys(a.musdb_names)
    if a.musdb_names and not mk:
        raise SystemExit("--musdb_names given but no MUSDB song name found: refusing to build without the overlap check")
    songs = sorted(d for d in glob.glob(os.path.join(glob.escape(a.root), "*")) if os.path.isdir(d))
    rows, jobs = [], []
    for d in songs:
        name = os.path.basename(d)[: -len("_STEMS")] if os.path.basename(d).endswith("_STEMS") else os.path.basename(d)
        if key(name) in mk:
            built = os.path.join(a.out, name)
            if os.path.isdir(built):                # built by an earlier run before the overlap check matched it
                shutil.rmtree(built)
            rows.append({"song": name, "status": "in MUSDB18: dropped"})
        elif os.path.isfile(os.path.join(a.out, name, "instrumental.flac")):
            rows.append({"song": name, "status": "already built"})
        else:
            jobs.append((d, a.out))
    os.makedirs(a.out, exist_ok=True)
    with ProcessPoolExecutor(max(1, a.workers)) as ex:
        for r in ex.map(build, jobs):
            rows.append(r)
            print(f"{r['status']:>16}  {r['song'][:50]:50} vocals {r.get('n_vocals', '-')}, instrumental "
                  f"{r.get('n_instrumental', '-')}, skipped [{r.get('skipped', '')}]  {r.get('minutes', '')} min", flush=True)
    fields = ["song", "status", "n_vocals", "n_instrumental", "skipped", "gain_db", "minutes"]
    with open(os.path.join(a.out, "build_report.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(sorted(rows, key=lambda r: r["song"]))
    ok = [r for r in rows if r["status"] == "ok"]
    print(f"built {len(ok)} songs ({sum(r['minutes'] for r in ok) / 60:.1f} h; {sum(1 for r in ok if r['n_vocals'] == 0)} "
          f"without vocals); dropped as MUSDB18 songs: {sum(1 for r in rows if r['status'].startswith('in MUSDB'))}; "
          f"other statuses: {sorted(set(r['status'] for r in rows) - {'ok', 'in MUSDB18: dropped'})}")


if __name__ == "__main__":
    main()
