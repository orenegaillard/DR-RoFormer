"""tools/clean_check.py end to end with a tiny random model: song mode and pool mode (flag + move)."""
import csv
import os
import subprocess
import sys

import numpy as np
import pytest
import yaml

from conftest import MSST_ROOT, PROJECT, SR, TINY, make_tiny

sf = pytest.importorskip("soundfile")
torch = pytest.importorskip("torch")
SCRIPT = os.path.join(PROJECT, "tools", "clean_check.py")


def _w(path, x):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    sf.write(path, x.astype(np.float32), SR, subtype="PCM_24")


@pytest.fixture(scope="module")
def setup(tmp_path_factory):
    root = tmp_path_factory.mktemp("cc")
    rng = np.random.default_rng(0)
    for name in ("ref", "songs"):
        for i in range(3):
            _w(str(root / name / f"s{i}" / "vocals.flac"), 0.1 * rng.standard_normal((SR, 2)))
            _w(str(root / name / f"s{i}" / "instrumental.flac"), 0.1 * rng.standard_normal((SR, 2)))
    for i in range(3):
        _w(str(root / "pool" / "DRUMS" / f"loop{i}.flac"), 0.2 * rng.standard_normal(SR // 2))   # mono, short
    _w(str(root / "pool" / "silent.flac"), np.zeros(SR // 2))
    _w(str(root / "pool" / "long.flac"), 0.2 * rng.standard_normal((int(1.7 * SR), 2)))        # > 1 chunk: 2 segments
    with open(os.path.join(PROJECT, "configs/dr_roformer/config_vocals_dr_roformer_S.yaml")) as f:
        cfg = yaml.load(f, Loader=yaml.FullLoader)
    cfg["model"].update(TINY)
    cfg["audio"]["chunk_size"] = SR // 2
    cfg["inference"]["batch_size"] = 1
    with open(root / "tiny.yaml", "w") as f:
        yaml.dump(cfg, f)
    torch.manual_seed(0)
    torch.save(make_tiny().state_dict(), str(root / "w.ckpt"))
    return root


def _run(setup, *extra):
    args = [sys.executable, SCRIPT, "--model_type", "dr_roformer", "--config_path", str(setup / "tiny.yaml"),
            "--weights", str(setup / "w.ckpt"), "--reference", str(setup / "ref"), "--device", "cpu",
            "--precision", "fp32", "--msst_root", MSST_ROOT] + list(extra)
    r = subprocess.run(args, capture_output=True, text=True, timeout=600, env=dict(os.environ, PYTHONWARNINGS="ignore"))
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    return r.stdout


def test_songs_and_pool_modes(setup, tmp_path):
    out = _run(setup, "--songs", str(setup / "songs"), "--out", str(tmp_path / "a.csv"))
    assert "flagged" in out
    with open(tmp_path / "a.csv") as f:
        rows = list(csv.DictReader(f))
    assert {r["set"] for r in rows} == {"reference", "check"} and all(r["leak_instr_self_db"] for r in rows)

    out = _run(setup, "--pool", str(setup / "pool"), "--out", str(tmp_path / "b.csv"), "--margin_db", "100")
    assert "flagged 0" in out and "silent 1" in out                     # nothing above p95 + 100 dB
    _run(setup, "--pool", str(setup / "pool"), "--out", str(tmp_path / "b0.csv"), "--pool_batch", "0")
    _run(setup, "--pool", str(setup / "pool"), "--out", str(tmp_path / "b3.csv"), "--pool_batch", "3")

    def pool_vals(path):
        with open(path) as f:
            return {r["song"]: float(r["leak_instr_self_db"]) for r in csv.DictReader(f) if r["set"] == "pool"
                    and r["novocal"] == "0"}
    batched, single = pool_vals(tmp_path / "b.csv"), pool_vals(tmp_path / "b0.csv")
    small = pool_vals(tmp_path / "b3.csv")      # segments of one file split across batches: same numbers
    assert set(small) == set(batched) and all(abs(small[k] - batched[k]) < 0.05 for k in small), (small, batched)
    assert set(batched) == set(single) == {"DRUMS/loop0.flac", "DRUMS/loop1.flac", "DRUMS/loop2.flac", "long.flac"}
    for k in batched:      # close to demix (which adds a 2nd, half-empty overlapping chunk: not bit-identical)
        assert abs(batched[k] - single[k]) < 1.5, (k, batched[k], single[k])

    # resume: a run cut short leaves <out>.pool_partial.csv; the next run measures only the missing files
    with open(tmp_path / "b.csv") as f:
        prow = [r for r in csv.DictReader(f) if r["set"] == "pool"]
    cols = ["song", "set", "minutes", "vocal_dbfs", "novocal", "leak_instr_db", "leak_instr_self_db", "leak_voc_db",
            "path", "root"]
    with open(tmp_path / "r.csv.pool_partial.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(prow[:2])
    out = _run(setup, "--pool", str(setup / "pool"), "--out", str(tmp_path / "r.csv"))
    assert "resuming: 2 files already measured" in out and f"{len(prow) - 2} to go" in out
    assert not (tmp_path / "r.csv.pool_partial.csv").exists()
    resumed = pool_vals(tmp_path / "r.csv")
    assert set(resumed) == set(batched) and all(abs(resumed[k] - batched[k]) < 0.05 for k in resumed)

    moved = tmp_path / "flagged"
    out = _run(setup, "--pool", str(setup / "pool"), "--out", str(tmp_path / "c.csv"), "--margin_db", "-200",
               "--move_flagged", str(moved))
    assert "flagged 4" in out                                           # all but the silent file
    assert sorted(p.name for p in moved.rglob("*.flac")) == ["long.flac", "loop0.flac", "loop1.flac", "loop2.flac"]
    assert (moved / "pool" / "DRUMS").is_dir() and (setup / "pool" / "silent.flac").is_file()
    assert not list((setup / "pool" / "DRUMS").glob("*.flac"))
