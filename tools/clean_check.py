#!/usr/bin/env python3
"""Model-based cleanliness check for multitrack-derived training songs (Cambridge-MT, MedleyDB, ...). Original code (MIT).

Live multitrack sessions leak: room / overhead mics hear the singer (voice in the "instrumental") and the vocal mic hears
the band (band in the "vocals"). Training on that teaches the model that some voice in the instrumental is normal. For
every <song>/ folder holding vocals.* and instrumental.* (or other.*), a trained separator measures, in memory:

  leak_instr_db  energy of the vocals the model finds IN the instrumental stem, relative to the song's vocal stem
                 (songs without vocals: relative to the instrumental itself)
  leak_voc_db    energy of the non-vocal part the model finds IN the vocal stem, relative to the vocal stem

The model is imperfect, so --reference folders (clean studio stems, e.g. the MoisesDB validation songs, never trained on)
give its own false-alarm level; a song is flagged when a leak exceeds the reference's 95th percentile + --margin_db.
Nothing is written but the CSV and a printed summary (separated audio stays in memory).

Pools (--pool, for msst_integration/pools.py): folders of single audio files of one kind (--pool_kind).
  instrumental  voice_db = vocals the model finds in the file, relative to the file; threshold from the reference
                instrumental stems measured the same way (leak_instr_self_db)
  vocals        band_db  = non-vocal part the model finds in the file, relative to the file; threshold = voc<-band
--move_flagged DIR moves flagged pool files there (same relative path), out of the pool.

  python tools/clean_check.py --model_type dr_roformer --config_path configs/dr_roformer/config_vocals_dr_roformer_M.yaml \
      --weights <run>/dr_roformer_ema_best.ckpt --songs /mnt/datasets/dr_raw/cambridge_mt_stems \
      --reference /mnt/datasets/dr_data/moisesdb2stem/moisesdb2stem/valid --out cambridge_clean_check.csv
"""
from __future__ import annotations

import argparse
import csv
import glob
import os
import sys
import time

import numpy as np

PROJECT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def find_stem(song_dir, names):
    for n in names:
        hits = sorted(glob.glob(os.path.join(glob.escape(song_dir), n + ".*")))
        if hits:
            return hits[0]
    return None


def song_dirs(root):
    return sorted(d for d in glob.glob(os.path.join(glob.escape(root), "*")) if os.path.isdir(d)
                  and find_stem(d, ["vocals"]) and find_stem(d, ["instrumental", "other"]))


def energy(x):
    return float(np.mean(np.square(x, dtype=np.float64)))


def db(a, b):
    return 10.0 * np.log10((a + 1e-12) / (b + 1e-12))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model_type", required=True)
    p.add_argument("--config_path", required=True)
    p.add_argument("--weights", required=True, help="plain state dict, e.g. <run>/<model>_ema_best.ckpt")
    p.add_argument("--songs", nargs="*", default=[], help="folders of <song>/{vocals,instrumental|other}.*")
    p.add_argument("--pool", nargs="*", default=[], help="folders of single audio files (any depth), one kind")
    p.add_argument("--pool_kind", choices=["instrumental", "vocals"], default="instrumental")
    p.add_argument("--move_flagged", default=None, help="move flagged pool files to this folder")
    p.add_argument("--pool_batch", type=int, default=16, help="chunk-long pool segments per model call (0: every file through demix)")
    p.add_argument("--reference", nargs="*", default=[], help="clean folders of the same layout (false-alarm level)")
    p.add_argument("--out", required=True, help="CSV")
    p.add_argument("--margin_db", type=float, default=6.0)
    p.add_argument("--novocal_db", type=float, default=-60.0, help="vocal stem below this (dBFS mean power): no-vocal song")
    p.add_argument("--precision", choices=["bf16", "fp16", "fp32"], default="bf16")
    p.add_argument("--device", default="cuda")
    p.add_argument("--limit", type=int, default=0, help="only the first N songs per folder (tests)")
    p.add_argument("--msst_root", default=os.environ.get("MSST_ROOT", os.path.join(PROJECT, "external", "Music-Source-Separation-Training")))
    a = p.parse_args(argv)
    if not a.songs and not a.pool:
        p.error("give --songs and/or --pool")

    import soundfile as sf
    import torch
    sys.path[:0] = [a.msst_root, os.path.join(PROJECT, "msst_integration")]
    from utils.settings import get_model_from_config
    from utils.model_utils import demix

    model, config = get_model_from_config(a.model_type, a.config_path)
    sd = torch.load(a.weights, map_location="cpu", weights_only=True)
    model.load_state_dict(sd)
    device = torch.device(a.device if (a.device != "cuda" or torch.cuda.is_available()) else "cpu")
    model = model.to(device).eval()
    sr = int(config.audio.sample_rate)
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": None}[a.precision]

    def vocals_of(x):                               # x: [channels, time] float32 -> model's vocal estimate, same shape
        with torch.inference_mode():
            if dtype is not None and device.type == "cuda":
                with torch.autocast("cuda", dtype=dtype):
                    out = demix(config, model, torch.from_numpy(x), device, model_type=a.model_type)
            else:
                out = demix(config, model, torch.from_numpy(x), device, model_type=a.model_type)
        v = out["vocals"] if isinstance(out, dict) else (out[0] if out.ndim == 3 else out)
        return np.asarray(v, dtype=np.float32)[:, : x.shape[1]]

    def load(path):
        x, s = sf.read(path, dtype="float32", always_2d=True)
        if s != sr:
            raise SystemExit(f"{path}: {s} Hz, the model expects {sr} Hz")
        x = x.T
        return np.concatenate([x, x]) if x.shape[0] == 1 else x

    rows, t0 = [], time.time()
    nan = float("nan")
    jobs = [(d, "reference") for r in a.reference for d in song_dirs(r)[: a.limit or None]]
    jobs += [(d, "check") for s in a.songs for d in song_dirs(s)[: a.limit or None]]
    for root in a.pool:
        files = sorted(os.path.join(r, f) for r, _, fs in os.walk(root) for f in fs
                       if f.lower().endswith((".wav", ".flac")) and not f.startswith("."))
        jobs += [((root, f), "pool") for f in files[: a.limit or None]]
    pool_jobs = []
    for i, (d, kind) in enumerate(jobs, 1):
        if kind == "pool":
            pool_jobs.append(d)
            continue
        voc, ins = load(find_stem(d, ["vocals"])), load(find_stem(d, ["instrumental", "other"]))
        e_v, e_i = energy(voc), energy(ins)
        novocal = 10 * np.log10(e_v + 1e-12) < a.novocal_db
        v_in_ins = vocals_of(ins)
        e_vi = energy(v_in_ins)
        leak_instr = db(e_vi, e_i if novocal else e_v)
        leak_voc = nan if novocal else db(energy(voc - vocals_of(voc)), e_v)
        rows.append(dict(song=os.path.basename(d), set=kind, minutes=round(voc.shape[1] / sr / 60, 2),
                         vocal_dbfs=round(10 * np.log10(e_v + 1e-12), 1), novocal=int(novocal),
                         leak_instr_db=round(leak_instr, 2), leak_instr_self_db=round(db(e_vi, e_i), 2),
                         leak_voc_db=round(leak_voc, 2), path=d, root=""))
        print(f"[{i}/{len(jobs)}] {kind:9} {rows[-1]['song'][:40]:40} instr<-voice {leak_instr:7.1f} dB   "
              f"voc<-band {leak_voc:7.1f} dB{'   (no vocals)' if novocal else ''}   {(time.time() - t0) / 60:.1f} min",
              flush=True)

    # ---- pools resume: every measured pool file is appended to <out>.pool_partial.csv at once, so a run cut short
    # (Spot preemption) continues where it stopped; the file is deleted when the run completes.
    POOL_COLS = ["song", "set", "minutes", "vocal_dbfs", "novocal", "leak_instr_db", "leak_instr_self_db",
                 "leak_voc_db", "path", "root"]
    partial = a.out + ".pool_partial.csv"
    if pool_jobs and os.path.isfile(partial):
        done = {}
        with open(partial, newline="") as f:
            for r in csv.DictReader(f):
                for k in ("minutes", "vocal_dbfs", "leak_instr_db", "leak_instr_self_db", "leak_voc_db"):
                    r[k] = float(r[k])
                r["novocal"] = int(r["novocal"])
                done[r["path"]] = r
        rows += done.values()
        pool_jobs = [(root, f) for root, f in pool_jobs if f not in done]
        print(f"[pool] resuming: {len(done)} files already measured ({partial}), {len(pool_jobs)} to go", flush=True)
    part_f = None
    if pool_jobs:
        new_part = not os.path.isfile(partial)
        part_f = open(partial, "a", newline="", buffering=1)
        part_w = csv.DictWriter(part_f, fieldnames=POOL_COLS)
        if new_part:
            part_w.writeheader()

    # ---- pools: every file is cut into chunk-long segments (the last one zero-padded) that go through the model
    # --pool_batch segments per forward, whatever file they come from; files are read ahead by a thread pool.
    # --pool_batch 0: every file through demix (overlap-add), slower.
    chunk = int(config.audio.chunk_size)

    def pool_row(root, f, x, v):
        e = energy(x)
        dbfs = 10 * np.log10(e + 1e-12)
        silent = dbfs < a.novocal_db
        li = lv = nan
        if not silent and a.pool_kind == "instrumental":
            li = db(energy(v), e)
        elif not silent:
            lv = db(energy(x - v), e)
        rows.append(dict(song=os.path.relpath(f, root), set="pool", minutes=round(x.shape[1] / sr / 60, 3),
                         vocal_dbfs=round(dbfs, 1), novocal=int(silent), leak_instr_db=nan,
                         leak_instr_self_db=round(li, 2), leak_voc_db=round(lv, 2), path=f, root=root))
        if part_f is not None:
            part_w.writerow(rows[-1])

    def run_batch(batch):                               # batch: [(file entry, start), ...]; entry = [root, f, x, v, left]
        arr = np.zeros((len(batch), 2, chunk), np.float32)
        for j, (ent, st) in enumerate(batch):
            seg = ent[2][:, st: st + chunk]
            arr[j, :, : seg.shape[1]] = seg
        with torch.inference_mode():
            t = torch.from_numpy(arr).to(device)
            if dtype is not None and device.type == "cuda":
                with torch.autocast("cuda", dtype=dtype):
                    out = model(t)
            else:
                out = model(t)
        out = out.float()
        if out.ndim == 4:                               # [B, stems, C, T]: the target stem is the first
            out = out[:, 0]
        out = out.cpu().numpy()
        for j, (ent, st) in enumerate(batch):
            n = min(chunk, ent[2].shape[1] - st)
            ent[3][:, st: st + n] = out[j, :, :n]
            ent[4] -= 1
            if ent[4] == 0:
                pool_row(ent[0], ent[1], ent[2], ent[3])
                ent[2] = ent[3] = None                  # free the file as soon as its last segment is done

    if pool_jobs:
        from collections import deque
        from concurrent.futures import ThreadPoolExecutor

        def read_ahead(ex, ahead=64):                   # bounded: Executor.map would read every file into RAM
            q, it = deque(), iter(pool_jobs)
            for j in it:
                q.append((j, ex.submit(load, j[1])))
                if len(q) >= ahead:
                    break
            while q:
                j, fut = q.popleft()
                nxt = next(it, None)
                if nxt is not None:
                    q.append((nxt, ex.submit(load, nxt[1])))
                yield j, fut.result()

        batch, n_done, t1 = [], 0, time.time()
        with ThreadPoolExecutor(8) as ex:
            for (root, f), x in read_ahead(ex):
                if a.pool_batch > 0:
                    starts = range(0, max(1, x.shape[1]), chunk)
                    ent = [root, f, x, np.zeros_like(x), len(starts)]
                    for st in starts:
                        batch.append((ent, st))
                        if len(batch) >= a.pool_batch:
                            run_batch(batch)
                            batch = []
                else:
                    pool_row(root, f, x, vocals_of(x))
                n_done += 1
                if n_done % 500 == 0:
                    print(f"[pool {n_done}/{len(pool_jobs)}] {(time.time() - t1) / 60:.1f} min", flush=True)
            if batch:
                run_batch(batch)
        print(f"[pool {len(pool_jobs)}/{len(pool_jobs)}] {(time.time() - t1) / 60:.1f} min", flush=True)

    ref = [r for r in rows if r["set"] == "reference" and not r["novocal"]]
    thr_i = thr_v = thr_is = None
    if ref:
        thr_i = float(np.percentile([r["leak_instr_db"] for r in ref], 95)) + a.margin_db
        thr_v = float(np.percentile([r["leak_voc_db"] for r in ref], 95)) + a.margin_db
        thr_is = float(np.percentile([r["leak_instr_self_db"] for r in ref], 95)) + a.margin_db
    elif a.pool:
        print("warning: no --reference: pool files are measured but not flagged")
    for r in rows:
        flag = []
        if thr_i is not None and r["set"] == "check":
            if r["leak_instr_db"] > thr_i and not r["novocal"]:
                flag.append("voice_in_instrumental")
            if not r["novocal"] and r["leak_voc_db"] > thr_v:
                flag.append("band_in_vocals")
        if thr_is is not None and r["set"] == "pool" and not r["novocal"]:
            if a.pool_kind == "instrumental" and r["leak_instr_self_db"] > thr_is:
                flag.append("voice_in_instrumental")
            if a.pool_kind == "vocals" and r["leak_voc_db"] > thr_v:
                flag.append("band_in_vocals")
        r["flag"] = "+".join(flag)
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    pct = lambda v, q: float(np.percentile(v, q)) if v else float("nan")  # noqa: E731
    pool_rows = [r for r in rows if r["set"] == "pool"]
    if pool_rows:
        col = "leak_instr_self_db" if a.pool_kind == "instrumental" else "leak_voc_db"
        vals = [r[col] for r in pool_rows if not r["novocal"]]
        flagged = [r for r in pool_rows if r["flag"]]
        thr = thr_is if a.pool_kind == "instrumental" else thr_v
        print(f"pool ({a.pool_kind}) n={len(pool_rows)}: {col} median {pct(vals, 50):.1f} p95 {pct(vals, 95):.1f} dB; "
              f"threshold {thr if thr is None else round(thr, 1)}; flagged {len(flagged)} "
              f"({sum(r['minutes'] for r in flagged) / 60:.2f} h of {sum(r['minutes'] for r in pool_rows) / 60:.2f} h); "
              f"silent {sum(r['novocal'] for r in pool_rows)}")
        if a.move_flagged:
            import shutil
            for r in flagged:
                dst = os.path.join(a.move_flagged, os.path.basename(r["root"].rstrip("/")), r["song"])
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                if os.path.exists(r["path"]):          # a resumed run may find some already moved
                    shutil.move(r["path"], dst)
            print(f"moved {len(flagged)} flagged files to {a.move_flagged}")
    if part_f is not None:
        part_f.close()
    if os.path.isfile(partial):                         # complete: the CSV holds everything
        os.remove(partial)
    chk = [r for r in rows if r["set"] == "check"]
    for name, rs in (("reference", ref), ("check", [r for r in chk if not r["novocal"]])):
        li, lv = [r["leak_instr_db"] for r in rs], [r["leak_voc_db"] for r in rs]
        print(f"{name:9} n={len(rs):3}  instr<-voice median {pct(li, 50):6.1f} p95 {pct(li, 95):6.1f} dB | "
              f"voc<-band median {pct(lv, 50):6.1f} p95 {pct(lv, 95):6.1f} dB")
    if thr_i is not None:
        flagged = [r for r in chk if r["flag"]]
        print(f"thresholds (reference p95 + {a.margin_db} dB): instr<-voice {thr_i:.1f} dB, voc<-band {thr_v:.1f} dB")
        print(f"flagged {len(flagged)} of {len(chk)} songs ({sum(r['novocal'] for r in chk)} without vocals):")
        for r in sorted(flagged, key=lambda r: -max(r["leak_instr_db"], r["leak_voc_db"] if r["leak_voc_db"] == r["leak_voc_db"] else -99)):
            print(f"  {r['song'][:50]:50} {r['flag']:34} instr<-voice {r['leak_instr_db']:6.1f}  voc<-band {r['leak_voc_db']:6.1f}")
    print(f"CSV: {a.out}  ({(time.time() - t0) / 60:.1f} min)")


if __name__ == "__main__":
    main()
