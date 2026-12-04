#!/usr/bin/env python3
"""Pack separated stems into an upload zip for MVSep's quality checker (https://mvsep.com/en/quality_checker).

  python -I tools/mvsep_pack.py --est_dir out/new/multisong --out multisong_new.zip --expect 100

<est_dir>/<name>/vocals.* and instrumental.* (tools/separate_songs.py output, float WAV) become, flat in the zip:
<name>_vocals.flac and <name>_instrum.flac  (the checker's naming: song_086_mixture.wav -> song_086_vocals.wav +
song_086_instrum.wav; melody_086_... the same; .wav / .flac / .mp3 accepted). Nothing else goes into the zip (no model
name, no tags).

Format: SDR is not scale-invariant, so stems are never rescaled. 24-bit FLAC can't hold values above full scale, so
samples beyond +-1 would be clipped. The clipping error is measured per file (clip_snr = signal energy / clipping-error
energy, dB). If every file has clip_snr >= --min_clip_snr (default 60 dB: changes SDR by < 0.01 dB at SDR <= 20 dB),
the zip holds 24-bit FLAC (about half the size); otherwise the whole zip is float WAV (exact, bigger), one format per
zip.
"""
from __future__ import annotations

import argparse
import glob
import io
import json
import os
import zipfile

import numpy as np
import soundfile as sf

STEMS = (("vocals", "vocals"), ("instrumental", "instrum"))   # (separate_songs.py name, checker suffix)
FULL = 1.0 - 2.0 ** -23                                       # largest 24-bit value; explicit clip, never wrap-around


def _stem_file(song_dir, stem):
    hits = sorted(glob.glob(os.path.join(glob.escape(song_dir), stem + ".*")))
    if not hits:
        raise SystemExit(f"missing {stem} in {song_dir}")
    return hits[0]


def clip_snr(x):
    err = x - np.clip(x, -FULL, FULL)
    e = float(np.sum(err.astype(np.float64) ** 2))
    return float("inf") if e == 0 else 10 * np.log10(float(np.sum(x.astype(np.float64) ** 2)) / e)


def pack(est_dir, out_zip, expect=None, min_clip_snr=60.0):
    songs = sorted(d for d in glob.glob(os.path.join(glob.escape(est_dir), "*")) if os.path.isdir(d))
    if expect is not None and len(songs) != expect:
        raise SystemExit(f"{est_dir}: {len(songs)} songs, expected {expect}")
    stats = []                                              # pass 1: peaks and clipping error, nothing written
    for d in songs:
        for stem, _ in STEMS:
            x, sr = sf.read(_stem_file(d, stem), dtype="float32", always_2d=True)
            if sr != 44100:
                raise SystemExit(f"{d}/{stem}: {sr} Hz, the checker wants 44100")
            stats.append((float(np.abs(x).max()), clip_snr(x)))
    worst = min(s for _, s in stats) if stats else float("inf")
    fmt = "flac24" if worst >= min_clip_snr else "wav_float"
    tmp = out_zip + ".partial"
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_STORED) as z:   # audio is already compressed / incompressible
        for d in songs:
            name = os.path.basename(d.rstrip("/"))
            for stem, suffix in STEMS:
                x, sr = sf.read(_stem_file(d, stem), dtype="float32", always_2d=True)
                buf = io.BytesIO()
                if fmt == "flac24":
                    sf.write(buf, np.clip(x, -FULL, FULL), sr, format="FLAC", subtype="PCM_24")
                    z.writestr(f"{name}_{suffix}.flac", buf.getvalue())
                else:
                    sf.write(buf, x, sr, format="WAV", subtype="FLOAT")
                    z.writestr(f"{name}_{suffix}.wav", buf.getvalue())
    os.replace(tmp, out_zip)
    info = dict(zip=os.path.basename(out_zip), songs=len(songs), files=2 * len(songs), format=fmt,
                max_peak=round(max((p for p, _ in stats), default=0.0), 4),
                files_over_full_scale=sum(p > FULL for p, _ in stats),
                worst_clip_snr_db=(round(worst, 1) if np.isfinite(worst) else "no clipping"),
                size_gb=round(os.path.getsize(out_zip) / 1e9, 2))
    print(json.dumps(info))
    return info


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--est_dir", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--expect", type=int, default=None, help="number of songs that must be there (100)")
    p.add_argument("--min_clip_snr", type=float, default=60.0)
    a = p.parse_args(argv)
    pack(a.est_dir, a.out, a.expect, a.min_clip_snr)


if __name__ == "__main__":
    main()
