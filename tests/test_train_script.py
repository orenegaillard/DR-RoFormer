"""End-to-end check of msst_integration/train_resumable.py on real files.

The other tests use synthetic tensors. This one writes a tiny FLAC dataset in the layout of
tools/prepare_data.py and runs the training script through MSST's own data pipeline
(utils/dataset.py: metadata scan, random-mix loading, augmentations) and validation (valid.py:
SDR, fullness, bleedless), then resumes the run from last.ckpt in a second process.
"""
import json
import os
import subprocess
import sys

import numpy as np
import pytest
import yaml

from conftest import MSST_ROOT, PROJECT, SR, TINY

pytest.importorskip("audiomentations", reason="MSST's utils/dataset.py imports audiomentations")
pytest.importorskip("pedalboard", reason="MSST's utils/dataset.py imports pedalboard")
sf = pytest.importorskip("soundfile")

SCRIPT = os.path.join(PROJECT, "msst_integration", "train_resumable.py")
TINY_BASELINE = dict(dim=32, depth=1, heads=2, dim_head=16, use_torch_checkpoint=False)


def _write_song(folder, seconds, seed, with_mixture):
    rng = np.random.default_rng(seed)
    n = int(seconds * SR)
    t = np.arange(n) / SR
    f0 = 150 + 200 * rng.random()
    v = 0.2 * sum(np.sin(2 * np.pi * f0 * k * t) / k for k in range(1, 6))
    vocals = np.stack([v, 0.8 * v], 1).astype(np.float32)
    other = (0.05 * rng.standard_normal((n, 2))).astype(np.float32)
    os.makedirs(folder, exist_ok=True)
    sf.write(os.path.join(folder, "vocals.flac"), vocals, SR, subtype="PCM_24")
    sf.write(os.path.join(folder, "other.flac"), other, SR, subtype="PCM_24")
    if with_mixture:
        sf.write(os.path.join(folder, "mixture.flac"), vocals + other, SR, subtype="PCM_24")


@pytest.fixture(scope="module")
def tiny_dataset(tmp_path_factory):
    root = tmp_path_factory.mktemp("vocals2stem")
    for i in range(3):
        _write_song(str(root / "train" / f"song{i}"), 2.5, seed=i, with_mixture=False)
    for i in range(2):
        _write_song(str(root / "valid" / f"val{i}"), 2.2, seed=100 + i, with_mixture=True)
    return root


def _tiny_config(tmp_path, model_type):
    src = {"dr_roformer": "configs/dr_roformer/config_vocals_dr_roformer_S.yaml",
           "mel_band_roformer": "configs/baseline/config_vocals_mel_band_roformer_S.yaml"}[model_type]
    with open(os.path.join(PROJECT, src)) as f:
        cfg = yaml.load(f, Loader=yaml.FullLoader)
    cfg["model"].update(TINY if model_type == "dr_roformer" else TINY_BASELINE)
    cfg["audio"]["chunk_size"] = SR                          # 1 s chunks
    cfg["training"].update(batch_size=2, gradient_accumulation_steps=1, effective_batch_size=2,
                           num_steps=8, warmup_steps=1)
    cfg["inference"]["batch_size"] = 1
    path = tmp_path / f"tiny_{model_type}.yaml"
    with open(path, "w") as f:
        yaml.dump(cfg, f)
    return str(path)


def _run(args):
    env = dict(os.environ, MSST_ROOT=MSST_ROOT, PYTHONWARNINGS="ignore")
    return subprocess.run([sys.executable, SCRIPT] + args, capture_output=True, text=True, env=env,
                          timeout=900)


def _log(results):
    with open(os.path.join(results, "train_log.jsonl")) as f:
        return [json.loads(line) for line in f if line.strip()]


@pytest.mark.parametrize("model_type", ["dr_roformer", "mel_band_roformer"])
def test_train_validate_resume_on_real_files(tmp_path, tiny_dataset, model_type):
    """Session 1 stops at a step limit; its folder is made read-only (like a Kaggle /kaggle/input
    dataset) and session 2 continues from it into a new results folder with --init_from."""
    import shutil
    import stat

    import torch

    cfg = _tiny_config(tmp_path, model_type)
    common = ["--model_type", model_type, "--config_path", cfg,
              "--data_path", str(tiny_dataset / "train"), "--valid_path", str(tiny_dataset / "valid"),
              "--device", "cpu", "--precision", "fp32", "--num_workers", "0",
              "--save_every", "2", "--valid_every", "2", "--log_every", "1", "--metrics", "sdr", "fullness",
              "bleedless"]

    prev = str(tmp_path / "session1")
    first = _run(common + ["--results_path", prev, "--total_steps", "4", "--max_steps_this_session", "3"])
    assert first.returncode == 0, first.stdout[-3000:] + first.stderr[-3000:]
    assert "[valid-smoke] 1 song" in first.stdout
    ck = torch.load(os.path.join(prev, "last.ckpt"), map_location="cpu", weights_only=False)
    assert ck["step"] == 3                                     # session limit honoured, state saved
    smoke = [line for line in first.stdout.splitlines() if line.startswith("[valid-smoke]")][0]
    assert "NaN" not in smoke, smoke                           # the smoke song was really scored

    def set_mode(top, file_mode, dir_mode):
        for root, dirs, files in os.walk(top, topdown=False):
            for name in files:
                os.chmod(os.path.join(root, name), file_mode)
            os.chmod(root, dir_mode)

    set_mode(prev, stat.S_IRUSR, stat.S_IRUSR | stat.S_IXUSR)  # read-only files and folders, like /kaggle/input
    try:
        results = str(tmp_path / "session2")
        second = _run(common + ["--results_path", results, "--init_from", prev, "--total_steps", "4"])
    finally:
        set_mode(prev, stat.S_IRWXU, stat.S_IRWXU)
        shutil.rmtree(prev, ignore_errors=True)
    assert second.returncode == 0, second.stdout[-3000:] + second.stderr[-3000:]
    assert "[init_from] copied" in second.stdout
    assert "resumed from" in second.stdout and "at step 3" in second.stdout

    log = _log(results)
    train = [r for r in log if "loss" in r]
    valid = [r["valid"] for r in log if "valid" in r]
    assert [r["step"] for r in train] == [1, 2, 3, 4]
    assert all(np.isfinite(r["loss"]) for r in train)
    assert [v["step"] for v in valid] == [2, 4]
    for v in valid:                                            # fullness and bleedless reported every time
        assert {"sdr", "fullness", "bleedless"} <= set(v) and all(np.isfinite(v[k]) for k in ("sdr", "fullness", "bleedless"))
    ck = torch.load(os.path.join(results, "last.ckpt"), map_location="cpu", weights_only=False)
    assert ck["step"] == 4
    for name in (f"{model_type}_ema_last.ckpt", f"{model_type}_ema_best.ckpt"):
        sd = torch.load(os.path.join(results, name), map_location="cpu", weights_only=True)
        assert all(v.dtype == torch.float32 for v in sd.values() if v.is_floating_point())


def test_bad_layout_fails_fast_with_a_clear_message(tmp_path, tiny_dataset):
    """A song folder without the stems (here a __MACOSX folder from a zip made on a Mac) must stop
    the run before any model or GPU work; inside MSST it would crash mid-training instead."""
    import shutil

    train = tmp_path / "train"
    shutil.copytree(tiny_dataset / "train", train)
    (train / "__MACOSX").mkdir()
    res = _run(["--model_type", "dr_roformer", "--config_path", _tiny_config(tmp_path, "dr_roformer"),
                "--data_path", str(train), "--results_path", str(tmp_path / "run"), "--device", "cpu",
                "--precision", "fp32"])
    assert res.returncode != 0
    assert "__MACOSX" in res.stdout + res.stderr and "lack one of" in res.stdout + res.stderr


def test_relative_resume_path(tmp_path, tiny_dataset):
    """--resume with a relative path must survive the script's chdir into the MSST checkout."""
    cfg = _tiny_config(tmp_path, "dr_roformer")
    base = ["--model_type", "dr_roformer", "--config_path", cfg, "--synthetic", "--device", "cpu",
            "--precision", "fp32", "--total_steps", "3", "--log_every", "1"]
    first = _run(base + ["--results_path", str(tmp_path / "a"), "--max_steps_this_session", "2"])
    assert first.returncode == 0, first.stderr[-2000:]
    env = dict(os.environ, MSST_ROOT=MSST_ROOT, PYTHONWARNINGS="ignore")
    second = subprocess.run([sys.executable, SCRIPT] + base + ["--results_path", str(tmp_path / "b"),
                            "--resume", os.path.join("a", "last.ckpt")],
                            capture_output=True, text=True, env=env, cwd=str(tmp_path), timeout=600)
    assert second.returncode == 0, second.stdout[-2000:] + second.stderr[-2000:]
    assert "at step 2" in second.stdout


def test_stop_at_step_stages(tmp_path):
    """--stop_at_step (data-schedule stages): saves and exits at that absolute step with the LR
    schedule of total_steps; a relaunch already there trains nothing; a value >= total_steps is ignored (the run ends
    normally, final validation and all)."""
    cfg = _tiny_config(tmp_path, "dr_roformer")
    results = str(tmp_path / "staged")
    base = ["--model_type", "dr_roformer", "--config_path", cfg, "--synthetic", "--device", "cpu",
            "--precision", "fp32", "--total_steps", "5", "--log_every", "1", "--results_path", results]
    first = _run(base + ["--stop_at_step", "2"])
    assert first.returncode == 0, first.stdout[-2000:] + first.stderr[-2000:]
    assert "stopping this session (--stop_at_step) at step 2" in first.stdout
    lr2 = _log(results)[-1]["lr"]
    again = _run(base + ["--stop_at_step", "2"])
    assert again.returncode == 0 and "nothing to train" in again.stdout, again.stdout[-2000:]
    assert len(_log(results)) == 2
    last = _run(base + ["--stop_at_step", "5"])
    assert last.returncode == 0, last.stdout[-2000:] + last.stderr[-2000:]
    assert "at step 2" in last.stdout and "stopping this session" not in last.stdout
    log = _log(results)
    assert [r["step"] for r in log] == [1, 2, 3, 4, 5]
    assert log[1]["lr"] == lr2 and log[2]["lr"] < lr2        # one cosine over total_steps, not restarted per stage


def test_set_overrides_and_config_guard_on_resume(tmp_path):
    """--set changes the model for an ablation; a typo is rejected; resuming without the same --set
    (a switch with no parameters, so the strict weight load alone would not notice) is refused."""
    cfg = _tiny_config(tmp_path, "dr_roformer")
    results = str(tmp_path / "abl")
    base = ["--model_type", "dr_roformer", "--config_path", cfg, "--synthetic", "--device", "cpu",
            "--precision", "fp32", "--total_steps", "3", "--log_every", "1", "--results_path", results]

    typo = _run(base + ["--set", "fuson=add"])
    assert typo.returncode != 0 and "fuson" in typo.stdout + typo.stderr

    first = _run(base + ["--set", "time_pos=none", "--max_steps_this_session", "2"])
    assert first.returncode == 0, first.stdout[-2000:] + first.stderr[-2000:]
    with open(os.path.join(results, "config_effective.yaml")) as f:
        assert yaml.load(f, Loader=yaml.FullLoader)["model"]["time_pos"] == "none"

    forgot = _run(base)                                        # same folder, --set forgotten
    assert forgot.returncode != 0 and "time_pos" in forgot.stdout + forgot.stderr

    again = _run(base + ["--set", "time_pos=none"])
    assert again.returncode == 0, again.stdout[-2000:] + again.stderr[-2000:]
    assert "at step 2" in again.stdout


def _wandb_cmd(cfg, tiny_dataset, results, *extra):
    return ["--model_type", "dr_roformer", "--config_path", cfg, "--synthetic", "--device", "cpu",
            "--precision", "fp32", "--valid_path", str(tiny_dataset / "valid"), "--valid_every", "2",
            "--metrics", "sdr", "fullness", "bleedless", "--log_every", "1", "--results_path", results] + list(extra)


def test_wandb_offline_run_continues_across_sessions(tmp_path, tiny_dataset):
    """Offline W&B: curves, validation metrics and audio excerpts are written; the second session
    continues the same W&B run id (kept in wandb_run.json)."""
    pytest.importorskip("wandb")
    cfg = _tiny_config(tmp_path, "dr_roformer")
    results = str(tmp_path / "wb")
    first = _run(_wandb_cmd(cfg, tiny_dataset, results, "--wandb", "offline", "--total_steps", "4",
                            "--max_steps_this_session", "2"))
    assert first.returncode == 0, first.stdout[-3000:] + first.stderr[-3000:]
    assert "[wandb] new run" in first.stdout
    with open(os.path.join(results, "wandb_run.json")) as f:
        run_id = json.load(f)["id"]
    runs = [d for d in os.listdir(os.path.join(results, "wandb")) if d.startswith("offline-run-")]
    assert len(runs) == 1 and runs[0].endswith(run_id)
    audio = [n for _, _, files in os.walk(os.path.join(results, "wandb")) for n in files if n.endswith(".wav")]
    assert len(audio) >= 4, audio            # mixture + reference once, then vocals + instrumental per validation

    second = _run(_wandb_cmd(cfg, tiny_dataset, results, "--wandb", "offline", "--total_steps", "4"))
    assert second.returncode == 0, second.stdout[-3000:] + second.stderr[-3000:]
    assert f"[wandb] continuing run {run_id}" in second.stdout
    with open(os.path.join(results, "wandb_run.json")) as f:
        assert json.load(f)["id"] == run_id


def test_wandb_unreachable_server_does_not_stop_training(tmp_path, tiny_dataset):
    """No network (here a dead local port): the run falls back to offline logging and trains to the end."""
    pytest.importorskip("wandb")
    import torch

    cfg = _tiny_config(tmp_path, "dr_roformer")
    results = str(tmp_path / "wb_down")
    env = dict(os.environ, MSST_ROOT=MSST_ROOT, PYTHONWARNINGS="ignore", WANDB_API_KEY="x" * 40,
               WANDB_BASE_URL="http://127.0.0.1:9", WANDB_ERROR_REPORTING="false")
    r = subprocess.run([sys.executable, SCRIPT] + _wandb_cmd(cfg, tiny_dataset, results, "--wandb", "online",
                                                             "--wandb_init_timeout", "5", "--total_steps", "3"),
                       capture_output=True, text=True, env=env, timeout=900)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    assert "logging offline instead" in r.stdout, r.stdout[-3000:]
    assert "[wandb] new run" in r.stdout, r.stdout[-3000:]      # the offline fallback really started
    assert any(d.startswith("offline-run-") for d in os.listdir(os.path.join(results, "wandb")))
    ck = torch.load(os.path.join(results, "last.ckpt"), map_location="cpu", weights_only=False)
    assert ck["step"] == 3


@pytest.mark.parametrize("sig", ["SIGTERM", "SIGHUP"])
def test_sigterm_to_every_process_saves_and_resumes(tmp_path, tiny_dataset, sig):
    """An OS shutdown / Spot preemption SIGTERMs every process, DataLoader workers included. Before the fix the workers died
    first and the trainer crashed ("DataLoader worker ... killed by signal: Terminated") without saving (GCP, 2026-12-01).
    Now the workers ignore SIGTERM and the main process saves (even mid-accumulation) and exits cleanly; the run resumes."""
    import signal
    import time

    import torch

    cfg = _tiny_config(tmp_path, "dr_roformer")
    with open(cfg) as f:
        c = yaml.load(f, Loader=yaml.FullLoader)
    c["training"].update(batch_size=1, gradient_accumulation_steps=2, effective_batch_size=2)
    with open(cfg, "w") as f:
        yaml.dump(c, f)
    results = str(tmp_path / "run")
    cmd = [sys.executable, SCRIPT, "--model_type", "dr_roformer", "--config_path", cfg,
           "--data_path", str(tiny_dataset / "train"), "--results_path", results, "--device", "cpu",
           "--precision", "fp32", "--num_workers", "2", "--total_steps", "100000", "--save_every", "100000",
           "--log_every", "1", "--valid_every", "0", "--wandb", "off"]
    env = dict(os.environ, MSST_ROOT=MSST_ROOT, PYTHONWARNINGS="ignore", PYTHONUNBUFFERED="1")
    log_path = tmp_path / "out.txt"
    with open(log_path, "w") as out:
        p = subprocess.Popen(cmd, stdout=out, stderr=subprocess.STDOUT, env=env, start_new_session=True)
        try:
            t = time.time()
            while '{"step": 2' not in log_path.read_text() and p.poll() is None and time.time() - t < 600:
                time.sleep(0.5)
            assert p.poll() is None, log_path.read_text()[-3000:]
            os.killpg(p.pid, getattr(signal, sig))              # like systemd / a dying tmux: every process of the group
            rc = p.wait(timeout=300)
        finally:
            if p.poll() is None:
                os.killpg(p.pid, signal.SIGKILL)
    text = log_path.read_text()
    assert rc == 0, text[-3000:]
    assert "killed by signal" not in text, text[-3000:]
    assert "stopping this session" in text
    with open(os.path.join(results, "signals.log")) as f:      # evidence for preemption post-mortems
        assert sig in f.read()
    ck = torch.load(os.path.join(results, "last.ckpt"), map_location="cpu", weights_only=False)
    assert ck["step"] >= 2
    again = _run(cmd[2:] + ["--max_steps_this_session", "1", "--num_workers", "0"])   # it resumes from the saved step
    assert again.returncode == 0, again.stdout[-3000:] + again.stderr[-3000:]
    assert f"at step {ck['step']}" in again.stdout
