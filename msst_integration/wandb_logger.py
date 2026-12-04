# Optional Weights & Biases logging for train_resumable.py. Original code (MIT).
"""Live training curves on wandb.ai.

* One W&B run per training run, continued across sessions and machines: the run id is kept in
  <results_path>/wandb_run.json (copied by --init_from) and the run is resumed with it.
* Every chart uses the training step (`trainer/step`) as its x-axis. A session that repeats a few
  steps after a crash overlaps itself instead of being dropped by W&B's monotonic-step rule.
* Logged: train/* every --log_every steps; valid/* (SDR, SI-SDR, fullness, bleedless) at each
  validation; an excerpt of one validation song separated by the EMA weights (vocals + instrumental);
  best/*. W&B adds GPU utilisation, memory and the console output by itself.
* Never stops training. No package, no API key or no network gives a one-line message and training
  goes on; an unreachable server falls back to offline files (upload later with `wandb sync`).

Modes (--wandb): auto (default: online if an API key is found, otherwise off; never prompts),
online, offline (files under <results_path>/wandb), off.
API key: the WANDB_API_KEY environment variable, a Kaggle secret named WANDB_API_KEY, or `wandb login`.
"""
from __future__ import annotations

import json
import os
import secrets
import string
from typing import Dict, Optional

import numpy as np

RUN_FILE = "wandb_run.json"


def find_api_key() -> str:
    """Where an API key is available ('' if nowhere). The key itself is never printed or saved."""
    if os.environ.get("WANDB_API_KEY"):
        return "WANDB_API_KEY"
    try:                                          # Kaggle: Add-ons -> Secrets -> WANDB_API_KEY
        from kaggle_secrets import UserSecretsClient
        key = UserSecretsClient().get_secret("WANDB_API_KEY")
        if key:
            os.environ["WANDB_API_KEY"] = key     # this process (and its data-loader workers) only
            return "Kaggle secret"
    except Exception:
        pass
    try:                                          # `wandb login` stores the key in ~/.netrc
        import netrc
        from urllib.parse import urlparse
        host = urlparse(os.environ.get("WANDB_BASE_URL", "https://api.wandb.ai")).hostname
        if netrc.netrc().authenticators(host):
            return "~/.netrc"
    except Exception:
        pass
    return ""


def _server_reachable(timeout: float = 5.0) -> bool:
    """TCP connect to the W&B server (WANDB_BASE_URL or api.wandb.ai) within `timeout` seconds."""
    import socket
    from urllib.parse import urlparse
    u = urlparse(os.environ.get("WANDB_BASE_URL", "https://api.wandb.ai"))
    try:
        with socket.create_connection((u.hostname, u.port or (80 if u.scheme == "http" else 443)), timeout=timeout):
            return True
    except OSError:
        return False


class WandbLogger:
    def __init__(self, mode: str, results_path: str, *, project: str, entity: Optional[str] = None,
                 name: Optional[str] = None, group: Optional[str] = None, tags=(), config: Optional[dict] = None,
                 session: Optional[dict] = None, init_timeout: float = 90.0):
        self.run, self.wandb, self.errors, self.new_run = None, None, 0, False
        if mode == "off":
            return
        if mode == "auto":
            if not find_api_key():
                print("[wandb] off: no API key (set WANDB_API_KEY, add a Kaggle secret WANDB_API_KEY, or run "
                      "`wandb login`)")
                return
            mode = "online"
        os.environ.setdefault("WANDB_ERROR_REPORTING", "false")   # no crash reports to W&B's Sentry
        try:
            import wandb
        except ImportError:
            print("[wandb] off: the wandb package is not installed (pip install wandb)")
            return
        self.wandb = wandb
        path = os.path.join(results_path, RUN_FILE)
        prev = {}
        if os.path.isfile(path):
            try:
                with open(path) as f:
                    prev = json.load(f)
            except (OSError, ValueError):
                prev = {}
        if prev and prev.get("project") and prev["project"] != project:
            print(f"[wandb] continuing run {prev['id']} in its project {prev['project']!r} (not {project!r})")
        run_id = prev.get("id") or "".join(secrets.choice(string.ascii_lowercase + string.digits) for _ in range(10))
        kwargs = dict(project=prev.get("project") or project, entity=prev.get("entity") or entity, name=name,
                      group=group, tags=list(tags), id=run_id, resume="allow", dir=results_path, config=config,
                      allow_val_change=True, settings=wandb.Settings(init_timeout=init_timeout, disable_git=True))
        modes = [mode, "offline"] if mode == "online" else [mode]
        if mode == "online" and not _server_reachable():
            # some wandb versions (0.28 on Kaggle) hang in init on a dead server despite init_timeout
            print("[wandb] server unreachable; logging offline instead")
            modes = ["offline"]
        for m in modes:
            try:
                self.run = wandb.init(mode=m, **kwargs)
                mode = m
                break
            except Exception as e:                # network, auth, server: never fatal
                first = str(e).strip().splitlines()[0][:160] if str(e).strip() else ""
                print(f"[wandb] {m} start failed ({type(e).__name__}: {first})"
                      + ("; logging offline instead" if m == "online" else "; not logging"))
                try:                              # a failed start keeps the run id "in use" until teardown
                    wandb.teardown()
                except Exception:
                    pass
        if self.run is None:
            return
        self.new_run = not prev
        self._safe(self.run.define_metric, "trainer/step")
        self._safe(self.run.define_metric, "*", step_metric="trainer/step")
        if session:
            self._safe(self.run.config.update, {"session": session}, allow_val_change=True)
        url = None
        try:
            url = self.run.url
        except Exception:
            pass
        try:
            with open(path + ".tmp", "w") as f:
                json.dump({"id": run_id, "project": kwargs["project"], "entity": kwargs["entity"], "url": url}, f)
            os.replace(path + ".tmp", path)
        except OSError as e:
            print(f"[wandb] could not write {path}: {e}")
        where = url if (mode == "online" and url) else os.path.join(results_path, "wandb") + " (offline; `wandb sync` it later)"
        print(f"[wandb] {'new run' if self.new_run else 'continuing run'} {run_id}: {where}")

    # -------------------------------------------------------------------------------------------
    @property
    def active(self) -> bool:
        return self.run is not None

    def _safe(self, fn, *args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except Exception as e:                    # logging must never stop training
            self.errors += 1
            if self.errors <= 3:
                print(f"[wandb] {type(e).__name__}: {e} (training continues)")
            if self.errors >= 20:
                print("[wandb] too many errors: logging switched off for this session")
                self.run = None

    def log(self, step: int, metrics: Dict, prefix: str) -> None:
        if self.run is None:
            return
        data = {"trainer/step": step}
        for k, v in metrics.items():
            if k != "step" and isinstance(v, (int, float)) and not isinstance(v, bool):
                data[f"{prefix}/{k}"] = v
        self._safe(self.run.log, data)

    def log_audio(self, step: int, clips: Dict[str, np.ndarray], sample_rate: int, caption: str = "") -> None:
        """clips: name -> [channels, samples] float array."""
        if self.run is None:
            return

        def build():
            return {"trainer/step": step,
                    **{f"audio/{k}": self.wandb.Audio(np.ascontiguousarray(np.clip(v, -1, 1).T), sample_rate=sample_rate,
                                                      caption=caption or f"step {step}") for k, v in clips.items()}}
        data = self._safe(build)
        if data:
            self._safe(self.run.log, data)

    def summary(self, **values) -> None:
        if self.run is None:
            return

        def put():
            for k, v in values.items():
                self.run.summary[k] = v
        self._safe(put)

    def finish(self, exit_code: int = 0) -> None:
        if self.run is not None:
            self._safe(self.run.finish, exit_code=exit_code)
        self.run = None


def pick_excerpt(song_dir: str, target: str, ext: str, length: int):
    """(mixture, reference) excerpts [channels, length] of the window with the most target energy."""
    import soundfile as sf
    ref, sr = sf.read(os.path.join(song_dir, f"{target}.{ext}"), dtype="float32", always_2d=True)
    hop = max(1, sr // 2)
    energy = np.concatenate([[0.0], np.cumsum((ref.astype(np.float64) ** 2).sum(1))])
    starts = np.arange(0, max(1, len(ref) - length + 1), hop)
    start = int(starts[np.argmax(energy[np.minimum(starts + length, len(ref))] - energy[starts])])
    mix = sf.read(os.path.join(song_dir, f"mixture.{ext}"), start=start, frames=length, dtype="float32", always_2d=True)[0]
    ref = ref[start:start + length]

    def fit(x):                                   # pad short songs, make stereo
        if len(x) < length:
            x = np.concatenate([x, np.zeros((length - len(x), x.shape[1]), np.float32)])
        if x.shape[1] == 1:
            x = np.repeat(x, 2, axis=1)
        return np.ascontiguousarray(x[:, :2].T)
    return fit(mix), fit(ref), sr
