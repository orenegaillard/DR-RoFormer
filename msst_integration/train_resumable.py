#!/usr/bin/env python3
"""Resumable training for DR-RoFormer and the Mel-Band RoFormer baseline, on top of MSST.

Reuses MSST's model factory, data pipeline + augmentations (utils/dataset.py) and validation
(valid.py: SDR, SI-SDR, fullness, bleedless, ...). Adds what moving runs between Kaggle T4
(fp16) and Colab G4 (bf16) needs:
  * --precision fp16 | bf16 | fp32 (GradScaler only for fp16);
  * one fp32 checkpoint with model, EMA, optimiser, scheduler, scaler and RNG state;
  * step-based saving, a session time budget (save and exit before the session dies), SIGTERM save;
  * the effective batch (micro-batch x accumulation) is stored and checked on resume;
  * --init_from: continue a run whose files sit in a read-only folder (Kaggle /kaggle/input);
  * fail-fast checks: data layout, validation imports, and a one-song validation before training.
Both models get the identical recipe from the YAML `training` section.

Example (Kaggle T4):
  python msst_integration/train_resumable.py --model_type dr_roformer \
      --config_path configs/dr_roformer/config_vocals_dr_roformer_S.yaml \
      --data_path /kaggle/input/.../train --valid_path /kaggle/input/.../valid \
      --results_path /kaggle/working/runs/drS --precision fp16 --batch_size 8 --grad_accum 2 \
      --time_budget_min 690 --resume auto
"""
from __future__ import annotations

import argparse
import functools
import glob
import json
import math
import os
import shutil
import signal
import sys
import time
import traceback

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from resumable import (EMA, autocast_ctx, check_device_precision, export_inference_weights,  # noqa: E402
                       load_checkpoint, make_optimizer, make_scaler, make_scheduler, read_checkpoint, worker_ignore_sigterm,
                       save_checkpoint, seed_everything)

AUDIO_EXT = ("wav", "flac")
# Model keys that change speed or memory but not the function computed: may differ between machines.
MODEL_KEYS_NO_MATH = {"attn_backend", "use_torch_checkpoint", "flash_attn", "sfc_chunk_frames", "sfc_attn"}
# Training keys that legitimately differ between machines (the effective batch is checked separately).
TRAINING_KEYS_PER_MACHINE = {"batch_size", "gradient_accumulation_steps"}


def config_diff(old, new, ignore=()):
    """Readable list of keys whose values differ (tuples and lists compare equal)."""
    if not old:
        return []
    norm = lambda v: json.dumps(v, sort_keys=True, default=str)  # noqa: E731
    keys = (set(old) | set(new)) - set(ignore)
    return [f"{k}: {old.get(k)!r} -> {new.get(k)!r}" for k in sorted(keys) if norm(old.get(k)) != norm(new.get(k))]


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--msst_root", default=os.environ.get("MSST_ROOT", os.path.join(PROJECT, "external", "Music-Source-Separation-Training")))
    p.add_argument("--model_type", required=True)
    p.add_argument("--config_path", required=True)
    p.add_argument("--data_path", nargs="+", default=None)
    p.add_argument("--dataset_type", type=int, default=1)
    p.add_argument("--pools", default=None,
                   help="YAML of unpaired source pools (vocal-only / instrument-only audio) mixed into type-1 "
                        "training with fixed probabilities; see msst_integration/pools.py")
    p.add_argument("--valid_path", nargs="+", default=None)
    p.add_argument("--results_path", required=True)
    p.add_argument("--precision", choices=["fp16", "bf16", "fp32"], default="fp16")
    p.add_argument("--attn_backend", default=None, help="override model.attn_backend (DR-RoFormer)")
    p.add_argument("--grad_checkpoint", action="store_true", help="set model.use_torch_checkpoint=True")
    p.add_argument("--set", nargs="+", default=[], metavar="KEY=VALUE",
                   help="model overrides for ablations, YAML-parsed (e.g. --set fusion=add patch=2); "
                        "saved in results_path/config_effective.yaml and checked on resume")
    p.add_argument("--allow_config_change", action="store_true",
                   help="resume even if the model section differs from the checkpoint's")
    p.add_argument("--batch_size", type=int, default=None, help="micro-batch (overrides training.batch_size)")
    p.add_argument("--grad_accum", type=int, default=None, help="accumulation (overrides training.gradient_accumulation_steps)")
    p.add_argument("--total_steps", type=int, default=None)
    p.add_argument("--time_budget_min", type=float, default=0.0, help="save and exit after this many minutes")
    p.add_argument("--max_steps_this_session", type=int, default=0)
    p.add_argument("--stop_at_step", type=int, default=0,
                   help="save and exit at this absolute optimizer step (data-schedule stages); "
                        "the LR schedule still follows total_steps; ignored when >= total_steps")
    p.add_argument("--save_every", type=int, default=250)
    p.add_argument("--valid_every", type=int, default=0)
    p.add_argument("--valid_smoke", type=int, default=1,
                   help="1 (default): validate on one song before training, so a broken validation setup "
                        "fails in minutes instead of at the first --valid_every step; 0: skip")
    p.add_argument("--metrics", nargs="+", default=["sdr", "si_sdr", "fullness", "bleedless"])
    p.add_argument("--resume", default="auto", help="'auto' (results_path/last.ckpt if present), 'none', or a path")
    p.add_argument("--init_from", default=None,
                   help="folder of an earlier session's run (may be read-only, e.g. /kaggle/input/...): copied "
                        "into --results_path if that has no last.ckpt yet, then resumed with --resume auto")
    p.add_argument("--allow_batch_change", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--num_workers", type=int, default=2)
    p.add_argument("--device", default="auto")
    p.add_argument("--synthetic", action="store_true", help="synthetic mixtures instead of a dataset (smoke tests)")
    p.add_argument("--compile", action="store_true")
    p.add_argument("--log_every", type=int, default=25)
    w = p.add_argument_group("live logging on wandb.ai (msst_integration/wandb_logger.py)")
    w.add_argument("--wandb", choices=["auto", "online", "offline", "off"], default=os.environ.get("DR_WANDB", "auto"),
                   help="auto (default): online if an API key is found (WANDB_API_KEY, a Kaggle secret WANDB_API_KEY, "
                        "or `wandb login`), otherwise off. Logging problems never stop training.")
    w.add_argument("--wandb_project", default=os.environ.get("WANDB_PROJECT", "dr-roformer"))
    w.add_argument("--wandb_entity", default=os.environ.get("WANDB_ENTITY"))
    w.add_argument("--wandb_name", default=None, help="default: the results folder name, e.g. drS_seed0")
    w.add_argument("--wandb_group", default=os.environ.get("WANDB_RUN_GROUP"), help="e.g. stage1, ablations")
    w.add_argument("--wandb_audio", type=int, default=1,
                   help="1: at each validation, log one validation song's excerpt separated by the EMA weights")
    w.add_argument("--wandb_init_timeout", type=float, default=90.0)
    return p.parse_args(argv)


# ---------------------------------------------------------------------------------------------
def synthetic_batches(batch: int, chunk: int, sr: int, seed: int):
    """Endless (target, mixture) batches: harmonic 'voice' with vibrato and gaps + noisy chords."""
    g = torch.Generator().manual_seed(seed)
    t = torch.arange(chunk) / sr
    while True:
        voc, acc = [], []
        for _ in range(batch):
            f0 = 120 + 300 * torch.rand(1, generator=g)
            vib = 1 + 0.01 * torch.sin(2 * math.pi * 5.5 * t)
            v = sum(torch.sin(2 * math.pi * f0 * k * vib * t) / k for k in range(1, 8))
            gate = (torch.sin(2 * math.pi * 0.4 * t + 6 * torch.rand(1, generator=g)) > -0.3).float()
            v = (v * gate).unsqueeze(0).repeat(2, 1) * torch.tensor([[1.0], [0.9]])
            a = sum(torch.sin(2 * math.pi * (80 + 400 * torch.rand(1, generator=g)) * t) for _ in range(4))
            a = a.unsqueeze(0).repeat(2, 1) + 0.3 * torch.randn(2, chunk, generator=g)
            voc.append(0.2 * v)
            acc.append(0.15 * a)
        voc, acc = torch.stack(voc), torch.stack(acc)
        yield voc.unsqueeze(1), voc + acc


def song_dirs_with(paths, stems, exts):
    """Song folders (one level below each path) that contain every stem as <stem>.<ext>."""
    out = []
    for p in paths:
        for d in sorted(glob.glob(os.path.join(p, "*"))):
            if os.path.isdir(d) and all(any(os.path.isfile(os.path.join(d, f"{s}.{e}")) for e in exts) for s in stems):
                out.append(d)
    return out


def check_layout(paths, stems, exts, what):
    """Fail now with a clear message rather than inside MSST: it exits with status 0 when it finds no
    training tracks, and its random-mix loader raises mid-training when it draws a folder that lacks a
    stem (e.g. a stray __MACOSX folder from a zip made on a Mac)."""
    for p in paths:
        if not os.path.isdir(p):
            raise SystemExit(f"{what} folder not found: {p}")
        dirs = sorted(d for d in glob.glob(os.path.join(p, "*")) if os.path.isdir(d))
        ok = set(song_dirs_with([p], stems, exts))
        bad = [os.path.basename(d) for d in dirs if d not in ok]
        if not ok or bad:
            raise SystemExit(f"{what} folder {p}: {len(bad)} of {len(dirs)} folders lack one of "
                             f"{stems} as .{'/.'.join(exts)} (e.g. {bad[:5]}); remove or fix them")
        print(f"{what}: {len(ok)} songs in {p}")


def copy_tree_contents(src, dst, skip=("_valid_smoke", "wandb")):
    """Copy files without their permission bits. /kaggle/input is read-only, and shutil.copytree
    (copy2 + copystat) would make the copied run folder read-only as well."""
    for root, dirs, files in os.walk(src):
        dirs[:] = [d for d in dirs if d not in skip]
        out = os.path.join(dst, os.path.relpath(root, src))
        os.makedirs(out, exist_ok=True)
        for name in files:
            if not name.endswith(".tmp"):
                shutil.copyfile(os.path.join(root, name), os.path.join(out, name))


def build_msst(args):
    sys.path.insert(0, args.msst_root)
    os.chdir(args.msst_root)        # MSST resolves some resources relative to its root
    from utils.settings import get_model_from_config, parse_args_train, parse_args_valid, INTERNAL_LOSS_MODELS
    model, config = get_model_from_config(args.model_type, args.config_path)
    return model, config, parse_args_train, parse_args_valid, INTERNAL_LOSS_MODELS


def main(argv=None):
    args = parse_args(argv)
    # MSST is imported from its own root (os.chdir below), so every user path becomes absolute first.
    args.config_path = os.path.abspath(args.config_path)
    args.results_path = os.path.abspath(args.results_path)
    args.msst_root = os.path.abspath(args.msst_root)
    if args.data_path:
        args.data_path = [os.path.abspath(p) for p in args.data_path]
    if args.valid_path:
        args.valid_path = [os.path.abspath(p) for p in args.valid_path]
    if args.pools:
        args.pools = os.path.abspath(args.pools)
    if args.resume not in ("auto", "none"):
        args.resume = os.path.abspath(args.resume)
    os.makedirs(args.results_path, exist_ok=True)
    last_path = os.path.join(args.results_path, "last.ckpt")
    best_json = os.path.join(args.results_path, "best.json")

    if args.init_from and not os.path.exists(last_path):
        src = os.path.abspath(args.init_from)
        if not os.path.isfile(os.path.join(src, "last.ckpt")):
            raise SystemExit(f"--init_from {src}: no last.ckpt in that folder")
        copy_tree_contents(src, args.results_path)
        print(f"[init_from] copied {src} -> {args.results_path}")
    seed_everything(args.seed)

    # ---- config-level overrides that change the model must happen before it is built --------
    import yaml
    with open(args.config_path) as f:
        raw_cfg = yaml.load(f, Loader=yaml.FullLoader)
    changed = False
    if args.attn_backend and args.model_type == "dr_roformer":
        raw_cfg["model"]["attn_backend"] = args.attn_backend; changed = True
    if args.grad_checkpoint:
        raw_cfg["model"]["use_torch_checkpoint"] = True; changed = True
    known = set(raw_cfg["model"])
    if args.set and args.model_type == "dr_roformer":      # DRRoFormer only warns on unknown keys
        import inspect
        sys.path.insert(0, PROJECT)
        from dr_roformer import DRRoFormer
        known |= {n for n, q in inspect.signature(DRRoFormer.__init__).parameters.items()
                  if q.kind in (q.POSITIONAL_OR_KEYWORD, q.KEYWORD_ONLY)} - {"self"}
    for kv in args.set:
        if "=" not in kv:
            raise SystemExit(f"--set expects KEY=VALUE, got {kv!r}")
        key, val = kv.split("=", 1)
        if key not in known:
            raise SystemExit(f"--set {key}: not a parameter of {args.model_type} (typo?)")
        raw_cfg["model"][key] = yaml.safe_load(val); changed = True
        print(f"[set] model.{key} = {raw_cfg['model'][key]!r}")
    if changed:
        args.config_path = os.path.join(args.results_path, "config_effective.yaml")
        with open(args.config_path, "w") as f:
            yaml.dump(raw_cfg, f)

    # ---- fail-fast data checks (before any model or GPU work) -----------------------------------
    rt = raw_cfg["training"]
    valid_ext = (raw_cfg.get("inference", {}).get("extension", "wav"),)
    target = rt.get("target_instrument")
    if not args.synthetic:
        if not args.data_path:
            raise SystemExit("--data_path is required (or use --synthetic)")
        if args.dataset_type in (1, 4):                 # one folder per song, one file per stem
            check_layout(args.data_path, list(rt["instruments"]), AUDIO_EXT, "train")
    pool_spec = None
    if args.pools:
        from pools import load_spec, parse_spec
        if args.dataset_type != 1 or args.synthetic:
            raise SystemExit("--pools needs --dataset_type 1 (random mixing) and real data")
        pool_spec = load_spec(args.pools)
        for plist in parse_spec(pool_spec, list(rt["instruments"])).values():   # fail fast on typos / bad p
            for q in plist:
                if not os.path.isdir(q.path):
                    raise SystemExit(f"--pools: {q.path} is not a folder")
    if args.valid_path:
        check_layout(args.valid_path, ["mixture"] + ([target] if target else list(rt["instruments"])),
                     valid_ext, "valid")

    model, config, parse_args_train, parse_args_valid, INTERNAL_LOSS_MODELS = build_msst(args)
    if args.valid_path:
        from valid import valid as msst_valid           # import now: a missing package fails here, not hours later
    if args.model_type not in INTERNAL_LOSS_MODELS:
        raise SystemExit(f"{args.model_type}: only internal-loss models (RoFormers, dr_roformer) are wired in this script")
    tcfg = dict(config.training)
    if args.total_steps:
        tcfg["total_steps"] = args.total_steps
    micro = args.batch_size or int(tcfg["batch_size"])
    accum = args.grad_accum or int(tcfg.get("gradient_accumulation_steps", 1))
    effective = micro * accum
    target_eff = int(tcfg.get("effective_batch_size", effective))
    if effective != target_eff and not args.allow_batch_change:
        raise SystemExit(f"micro-batch {micro} x accum {accum} = {effective} != training.effective_batch_size {target_eff}")

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    else:
        device = torch.device(args.device)
    check_device_precision(device, args.precision)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        print("GPU:", torch.cuda.get_device_name(0), "capability", torch.cuda.get_device_capability(0),
              "| torch", torch.__version__, "cuda", torch.version.cuda)
    model.to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"model {args.model_type}: {n_params / 1e6:.2f} M params | precision {args.precision} | "
          f"micro-batch {micro} x accum {accum} = effective {effective}")

    opt = make_optimizer(model, tcfg)
    sched = make_scheduler(opt, tcfg)
    scaler = make_scaler(device, args.precision)
    ema = (EMA(model, float(tcfg.get("ema_momentum", 0.999)), warmup=bool(tcfg.get("ema_warmup", False)))
           if float(tcfg.get("ema_momentum", 0)) > 0 else None)
    if ema is not None:
        ema.shadow = {k: v.to(device) for k, v in ema.shadow.items()}

    state = {"step": 0, "best": -1e9, "last_valid": None}
    history = []
    resume = last_path if args.resume == "auto" else (None if args.resume == "none" else args.resume)
    if resume and os.path.exists(resume):
        ck = read_checkpoint(resume)
        diff = config_diff(ck.get("model_cfg"), raw_cfg["model"], ignore=MODEL_KEYS_NO_MATH)
        if diff:                                        # e.g. a --set forgotten in a later session
            msg = f"model section differs from the checkpoint's: {'; '.join(diff)}"
            if not args.allow_config_change:
                raise SystemExit(msg + "\nuse the same config and --set as the first session (or --allow_config_change)")
            print("WARNING:", msg)
        tdiff = config_diff(ck.get("training_cfg"), raw_cfg["training"], ignore=TRAINING_KEYS_PER_MACHINE)
        if tdiff:
            print(f"WARNING: training section differs from the checkpoint's (recipe no longer matched?): {'; '.join(tdiff)}")
        ck = load_checkpoint(ck, model, opt, sched, scaler, ema, precision=args.precision,
                             effective_batch=effective, device=device, strict_batch=not args.allow_batch_change)
        state["step"], state["best"], history = ck["step"], ck.get("best_metric", -1e9), ck.get("history", [])
        print(f"resumed from {resume} at step {state['step']} (trained in {ck['precision']} on torch {ck['torch_version']})")
    elif args.resume not in ("auto", "none"):
        raise SystemExit(f"--resume {args.resume} not found")
    if os.path.isfile(best_json):                       # written with ema_best, so never older than it
        with open(best_json) as f:
            state["best"] = max(state["best"], float(json.load(f)["value"]))

    total = int(tcfg.get("total_steps", 100000))
    stop_at = args.stop_at_step if 0 < args.stop_at_step < total else 0
    if stop_at and state["step"] >= stop_at:
        print(f"already at step {state['step']} >= --stop_at_step {stop_at}: nothing to train")
        return
    train_model = torch.compile(model) if args.compile else model
    grad_clip = float(tcfg.get("grad_clip", 1.0))
    vocal_drop = float(tcfg.get("vocal_drop_prob", 0.0))

    # ---- live logging (wandb.ai): one run per results folder, continued across sessions/machines --
    from wandb_logger import WandbLogger, pick_excerpt
    wb = WandbLogger(
        args.wandb, args.results_path, project=args.wandb_project, entity=args.wandb_entity,
        name=args.wandb_name or os.path.basename(args.results_path), group=args.wandb_group,
        tags=[args.model_type], init_timeout=args.wandb_init_timeout,
        config={"model_type": args.model_type, "params_M": round(n_params / 1e6, 3), "effective_batch": effective,
                "seed": args.seed, "total_steps": total, "set": args.set, "model": raw_cfg["model"],
                "training": raw_cfg["training"], "augmentations": raw_cfg.get("augmentations"),
                "pools": pool_spec},
        session={"precision": args.precision, "micro_batch": micro, "grad_accum": accum, "start_step": state["step"],
                 "device": torch.cuda.get_device_name(0) if device.type == "cuda" else device.type,
                 "torch": torch.__version__})
    tgt = target or "vocals"
    excerpt = None                                      # [1, C, L] mixture excerpt of one validation song
    if wb.active and args.wandb_audio and args.valid_path:
        try:
            song = song_dirs_with(args.valid_path, ["mixture", tgt], valid_ext)[0]
            mix_np, ref_np, ex_sr = pick_excerpt(song, tgt, valid_ext[0], int(config.audio.chunk_size))
            excerpt = torch.from_numpy(mix_np)[None]
            if wb.new_run:
                wb.log_audio(state["step"], {"mixture": mix_np, f"{tgt}_reference": ref_np}, ex_sr,
                             caption=os.path.basename(song))
        except Exception as e:
            print(f"[wandb] no audio excerpt: {type(e).__name__}: {e}")

    # ---- validation (MSST valid.py), always on the EMA weights if EMA is on --------------------
    def run_valid(paths=None, with_excerpt=False):
        vargs = parse_args_valid({"model_type": args.model_type, "config_path": args.config_path,
                                  "valid_path": paths or args.valid_path, "metrics": args.metrics, "num_workers": 0})
        backup, sep = None, None
        if ema is not None:
            backup = {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}
            ema.copy_to(model)
        try:
            metrics_avg, _ = msst_valid(model, vargs, config, device, verbose=False)
            if with_excerpt and excerpt is not None:    # same EMA weights, one chunk, for listening on wandb
                try:
                    with torch.no_grad(), autocast_ctx(device, args.precision):
                        out = model.eval()(excerpt.to(device))
                    sep = (out[:, 0] if out.ndim == 4 else out)[0].float().cpu().numpy()
                except Exception as e:
                    print(f"[wandb] excerpt separation failed: {type(e).__name__}: {e}")
        finally:                                        # the training weights come back even if validation fails
            if backup is not None:
                model.load_state_dict(backup)
            model.train()
            if device.type == "cuda":
                torch.cuda.empty_cache()
        return {k: float(v) for k, v in metrics_avg.items()}, sep

    def validate(log_f):
        step = state["step"]
        t = time.time()
        try:
            m, sep = run_valid(with_excerpt=True)
        except Exception:                               # do not lose a 12-h session to a validation error
            traceback.print_exc()
            print(f"[valid] FAILED at step {step}; training continues, checkpoints are still saved")
            log_f.write(json.dumps({"valid_failed": step}) + "\n"); log_f.flush()
            wb.log(step, {"failed": 1}, "valid")
            return
        m["step"], m["valid_sec"] = step, round(time.time() - t, 1)
        state["last_valid"] = step
        print("[valid]", json.dumps(m))
        log_f.write(json.dumps({"valid": m}) + "\n"); log_f.flush()
        history.append({"valid": m})
        wb.log(step, m, "valid")
        if sep is not None:
            wb.log_audio(step, {f"{tgt}_estimate": sep, "instrumental_estimate": excerpt[0].numpy() - sep},
                         int(config.audio.sample_rate))
        key = "sdr" if "sdr" in m else next(iter(m))
        if m[key] > state["best"]:
            state["best"] = m[key]
            export_inference_weights(os.path.join(args.results_path, f"{args.model_type}_ema_best.ckpt"), ema, model)
            tmp = best_json + ".tmp"
            with open(tmp, "w") as f:
                json.dump({"metric": key, "value": m[key], "step": step}, f)
            os.replace(tmp, best_json)
            wb.summary(**{f"best/{key}": m[key], "best/step": step})

    if args.valid_path and args.valid_smoke:
        first = song_dirs_with(args.valid_path, ["mixture"], valid_ext)[0]
        smoke = os.path.join(args.results_path, "_valid_smoke")
        shutil.rmtree(smoke, ignore_errors=True)
        copy_tree_contents(first, os.path.join(smoke, os.path.basename(first)))  # MSST's rglob skips symlinks
        t = time.time()
        m, _ = run_valid([smoke])                       # errors propagate: better to stop now than in hours
        shutil.rmtree(smoke, ignore_errors=True)
        if not m or not all(math.isfinite(v) for v in m.values()):
            raise SystemExit(f"[valid-smoke] validation on {first} gave {m}: no song was scored; check --valid_path")
        print(f"[valid-smoke] 1 song in {time.time() - t:.0f} s: {json.dumps(m)}")

    # ---- data -------------------------------------------------------------------------------
    if args.synthetic:
        loader = synthetic_batches(micro, int(config.audio.chunk_size), int(config.audio.sample_rate), args.seed + state["step"])
    else:
        from utils.dataset import prepare_data
        msst_args = parse_args_train({"model_type": args.model_type, "config_path": args.config_path,
                                      "data_path": args.data_path, "results_path": args.results_path,
                                      "dataset_type": args.dataset_type, "num_workers": args.num_workers,
                                      "persistent_workers": args.num_workers > 0,
                                      "seed": args.seed + state["step"], "pin_memory": device.type == "cuda"})
        loader = prepare_data(config, msst_args, micro)
        if pool_spec:                            # before the workers start (they copy the dataset)
            from pools import attach_pools
            attach_pools(loader.dataset, pool_spec, cache_dir=args.results_path)
        if args.num_workers > 0:                 # workers ignore SIGTERM; the main process saves first (resumable.py)
            loader.worker_init_fn = functools.partial(worker_ignore_sigterm, loader.worker_init_fn)

    def batches():
        while True:
            for b in (loader if not args.synthetic else [next(loader)]):
                yield b

    def save(tag="last", export=True):
        t_save = time.time()
        extra = {"best_metric": state["best"], "history": history[-2000:], "model_type": args.model_type,
                 "config_path": args.config_path, "micro_batch": micro, "grad_accum": accum,
                 "model_cfg": raw_cfg["model"], "training_cfg": raw_cfg["training"]}
        save_checkpoint(last_path, model, opt, sched, scaler, ema, step=state["step"], precision=args.precision,
                        effective_batch=effective, extra=extra)
        if export:                               # skipped on a preemption: ~30 s from notice to power-off; can be redone
            export_inference_weights(os.path.join(args.results_path, f"{args.model_type}_ema_last.ckpt"), ema, model)
        print(f"[save] step {state['step']} -> {last_path} ({time.time() - t_save:.1f} s)")

    stop = {"flag": False}
    # SIGTERM: Spot preemption / OS shutdown / stop-pair. SIGHUP: at shutdown the tmux server dies too and hangs up its
    # panes; unhandled, that killed both runs before they could save (GCP preemption 2026-12-01 07:06). Both: save, exit.
    def _on_stop_signal(signum, _frame):
        stop.update(flag=True)
        try:                                     # evidence for preemption post-mortems (the system journal is root-only)
            with open(os.path.join(args.results_path, "signals.log"), "a") as f:
                f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {signal.Signals(signum).name} at step {state['step']}\n")
                f.flush()
                os.fsync(f.fileno())
        except OSError:
            pass

    for _sig in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(_sig, _on_stop_signal)

    # ---- training loop -------------------------------------------------------------------------
    model.train()
    t0, session_steps, micro_i, data_wait = time.time(), 0, 0, 0.0
    run_loss, run_n, nonfinite, consecutive_bad = 0.0, 0, 0, 0
    gnorm, skipped = torch.tensor(0.0), False
    log_f = open(os.path.join(args.results_path, "train_log.jsonl"), "a")
    it = batches()
    opt.zero_grad(set_to_none=True)
    while state["step"] < total:
        if stop["flag"]:                         # SIGTERM between micro-batches: a Spot VM gives ~30 s, a full step takes
            opt.zero_grad(set_to_none=True)      # longer. Drop the partial accumulation (the weights are those of the last
            micro_i = 0                          # optimizer step) and save now.
            save("last", export=False)
            print("stopping this session (SIGTERM); resume with --resume auto")
            break
        td = time.time()
        y, x = next(it)[:2]
        data_wait += time.time() - td
        x, y = x.to(device, non_blocking=True).float(), y.to(device, non_blocking=True).float()
        if vocal_drop > 0:                       # target-absent examples (BS-RoFormer / SFC recipes)
            drop = torch.rand(x.shape[0], device=device) < vocal_drop
            if drop.any():
                x = torch.where(drop[:, None, None], x - y.sum(1), x)
                y = torch.where(drop[:, None, None, None], torch.zeros_like(y), y)
        with autocast_ctx(device, args.precision):
            loss = train_model(x, y)
        loss_val = float(loss.detach())
        if not math.isfinite(loss_val):
            nonfinite += 1
            consecutive_bad += 1
            opt.zero_grad(set_to_none=True)
            micro_i = 0
            if consecutive_bad >= 20:
                save("last")
                wb.log(state["step"], {"nonfinite": nonfinite, "stopped_nonfinite": 1}, "train")
                wb.finish(exit_code=1)
                raise SystemExit("20 consecutive non-finite losses: stopping (checkpoint saved)")
            continue
        scaler.scale(loss / accum).backward()
        micro_i += 1
        run_loss += loss_val
        run_n += 1
        if micro_i < accum:
            continue
        micro_i = 0
        scaler.unscale_(opt)
        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip if grad_clip > 0 else float("inf"))
        prev_scale = scaler.get_scale() if scaler.is_enabled() else 1.0
        scaler.step(opt)
        scaler.update()
        opt.zero_grad(set_to_none=True)
        skipped = scaler.is_enabled() and scaler.get_scale() < prev_scale
        if not skipped:
            sched.step()
            if ema is not None:
                ema.update(model, step=state["step"])
            state["step"] += 1
            session_steps += 1
            consecutive_bad = 0
        if not math.isfinite(float(gnorm)):
            nonfinite += 1
        step = state["step"]

        if step % args.log_every == 0 and not skipped:
            el = time.time() - t0
            sps = el / max(1, session_steps)
            rec = {"step": step, "loss": run_loss / max(1, run_n), "lr": sched.get_last_lr()[0],
                   "grad_norm": float(gnorm), "scale": scaler.get_scale() if scaler.is_enabled() else None,
                   "nonfinite": nonfinite, "sec_per_step": sps,
                   "data_sec_per_step": data_wait / max(1, session_steps),   # loader stall; near 0 when the GPU is the bottleneck
                   "eta_h": round((total - step) * sps / 3600, 2), "precision": args.precision}
            if device.type == "cuda":
                rec["max_mem_gb"] = torch.cuda.max_memory_allocated() / 1e9
            print(json.dumps(rec))
            log_f.write(json.dumps(rec) + "\n"); log_f.flush()
            history.append(rec)
            wb.log(step, rec, "train")
            run_loss, run_n = 0.0, 0
        budget_hit = args.time_budget_min and (time.time() - t0) / 60 >= args.time_budget_min
        session_hit = args.max_steps_this_session and session_steps >= args.max_steps_this_session
        stage_end = stop_at and step >= stop_at and not skipped
        stopping = bool(budget_hit or session_hit or stage_end or stop["flag"])
        if (step % args.save_every == 0 and not skipped) or stopping:
            save("last", export=not stop["flag"])   # before validation, so a validation crash cannot lose steps
        if args.valid_path and args.valid_every and step % args.valid_every == 0 and not skipped:
            validate(log_f)
        if stopping:
            why = "--stop_at_step" if stage_end else "budget / step limit / SIGTERM"
            print(f"stopping this session ({why}) at step {step}; resume with --resume auto")
            break
    else:
        save("last")
        if args.valid_path and state["last_valid"] != state["step"]:
            validate(log_f)                      # the final weights are always validated once
        wb.summary(**{"finished_step": state["step"]})
    log_f.close()
    wb.finish()


if __name__ == "__main__":
    main()
