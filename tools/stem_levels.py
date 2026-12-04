#!/usr/bin/env python3
"""Level check of built stems (tools/build_stems.py output): one row per song in a CSV.

  python -I tools/stem_levels.py <stems folder> <out.csv>

Per 1-s frame RMS: minutes, vocal_active (share of frames with vocals above -45 dBFS), vox_minus_inst_db (median
vocals minus instrumental level over vocal frames; real mixes are around -8..-3 dB), inst_db, vox_peak_db, inst_silent
(share of instrumental frames below -60 dBFS). Use it to spot mislabelled or silent stems before training."""
import numpy as np, soundfile as sf
from concurrent.futures import ProcessPoolExecutor

def frames_db(path, sr=44100):
    out = []
    for b in sf.blocks(path, blocksize=sr, dtype="float32", always_2d=True):
        out.append(10 * np.log10(np.mean(b ** 2) + 1e-12))
    return np.array(out)

def one(d):
    song = os.path.basename(d.rstrip("/"))
    v, o = frames_db(os.path.join(d, "vocals.flac")), frames_db(os.path.join(d, "instrumental.flac"))
    n = min(len(v), len(o))
    v, o = v[:n], o[:n]
    act = v > -45
    ratio = float(np.median(v[act] - o[act])) if act.sum() > 5 else float("nan")
    return dict(song=song, minutes=round(n / 60, 2), vocal_active=round(float(act.mean()), 3),
                vox_minus_inst_db=round(ratio, 1), inst_db=round(float(np.median(o)), 1),
                vox_peak_db=round(float(v.max()), 1), inst_silent=round(float((o < -60).mean()), 3))

if __name__ == "__main__":
    dirs = sorted(glob.glob(os.path.join(glob.escape(sys.argv[1]), "*/")))
    with ProcessPoolExecutor(3) as ex:
        rows = list(ex.map(one, dirs))
    with open(sys.argv[2], "w", newline="") as f:
        w = csv.DictWriter(f, rows[0].keys()); w.writeheader(); w.writerows(rows)
    print("songs", len(rows), "hours", round(sum(r["minutes"] for r in rows) / 60, 1))
