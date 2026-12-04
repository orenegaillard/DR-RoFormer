#!/usr/bin/env python3
"""Separate a song-folder dataset with MSST's own inference.py:
    <songs>/<song>/mixture.*  ->  <out>/<song>/{vocals,instrumental}.wav (float32)   (input for tools/evaluate.py)

Why a wrapper: MSST's inference.py separates every audio file under --input_folder, recursively, and
names the outputs after the input file. On the tools/prepare_data.py layout
(<song>/{mixture,vocals,other}.flac) it would also separate the reference stems and call every song
"mixture". This script links each <song>/mixture.* into a temporary flat folder as <song>.<ext> and
runs inference.py on it unchanged (same chunking, overlap and TTA options for every system), with
--extract_instrumental (instrumental = mixture - vocals). Output is float WAV: with --flac_file / PCM, MSST
writes any stem peaking above 1.0 as a clipped PCM WAV instead.

  python tools/separate_songs.py --model_type dr_roformer \
      --config_path configs/dr_roformer/config_vocals_dr_roformer_S.yaml \
      --checkpoint runs/drS_seed0/dr_roformer_ema_best.ckpt --songs data/test_musdb --out out/drS
  python tools/evaluate.py --ref_dir data/test_musdb --est_dir out/drS --name drS ...

Arguments after `--` go to inference.py unchanged, e.g. `-- --use_tta`.
"""
from __future__ import annotations

import argparse
import glob
import os
import shutil
import subprocess
import sys
import tempfile

PROJECT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--msst_root", default=os.environ.get("MSST_ROOT", os.path.join(PROJECT, "external", "Music-Source-Separation-Training")))
    p.add_argument("--model_type", required=True)
    p.add_argument("--config_path", required=True)
    p.add_argument("--checkpoint", required=True, help="weights MSST can load, e.g. <run>/<model>_ema_best.ckpt")
    p.add_argument("--songs", required=True, help="folder of <song>/mixture.* folders")
    p.add_argument("--out", required=True)
    p.add_argument("--force_cpu", action="store_true")
    argv = sys.argv[1:] if argv is None else argv
    extra = argv[argv.index("--") + 1:] if "--" in argv else []
    a = p.parse_args(argv[:argv.index("--")] if "--" in argv else argv)

    songs = sorted(d for d in glob.glob(os.path.join(glob.escape(a.songs), "*")) if os.path.isdir(d))
    with tempfile.TemporaryDirectory() as flat:
        n = 0
        for d in songs:
            mix = sorted(glob.glob(os.path.join(glob.escape(d), "mixture.*")))
            if not mix:
                print(f"skip {os.path.basename(d)}: no mixture file")
                continue
            dst = os.path.join(flat, os.path.basename(d) + os.path.splitext(mix[0])[1])
            try:
                os.symlink(os.path.abspath(mix[0]), dst)
            except OSError:
                shutil.copyfile(mix[0], dst)
            n += 1
        if n == 0:
            raise SystemExit(f"no <song>/mixture.* under {a.songs}")
        cmd = [sys.executable, "inference.py", "--model_type", a.model_type,
               "--config_path", os.path.abspath(a.config_path), "--start_check_point", os.path.abspath(a.checkpoint),
               "--input_folder", flat, "--store_dir", os.path.abspath(a.out), "--extract_instrumental",
               "--pcm_type", "FLOAT", "--disable_detailed_pbar"]   # float WAV: never clipped (MSST clips PCM above 1.0)
        cmd += (["--force_cpu"] if a.force_cpu else []) + extra
        print(f"{n} songs -> {a.out}")
        subprocess.run(cmd, cwd=os.path.abspath(a.msst_root), check=True)
    missing = [os.path.basename(d) for d in songs
               if not glob.glob(os.path.join(glob.escape(os.path.join(a.out, os.path.basename(d))), "vocals.*"))]
    if missing:
        raise SystemExit(f"no vocals estimate written for {missing}")


if __name__ == "__main__":
    main()
