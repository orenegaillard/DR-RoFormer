"""tools/prepare_data.py: folders, local zips and zips served over HTTP range requests give the
same 2-stem dataset; the MoisesDB validation split is reproducible; loud songs are scaled, never clipped."""
import functools
import http.server
import json
import os
import subprocess
import sys
import threading
import zipfile

import numpy as np
import pytest
import soundfile as sf

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPT = os.path.join(ROOT, "tools", "prepare_data.py")
SR = 44100


def _wav(path, x):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    sf.write(path, x.astype(np.float32), SR, subtype="PCM_16")


def _make_sources(base):
    rng = np.random.default_rng(0)
    mus = os.path.join(base, "musdb18hq")
    for split, songs in (("train", ["Alpha - One", "Beta - Two"]), ("test", ["Gamma - Three"])):
        for s in songs:
            stems = {k: 0.2 * rng.standard_normal((SR // 2, 2)) for k in ("vocals", "drums", "bass", "other")}
            for k, x in stems.items():
                _wav(os.path.join(mus, split, s, f"{k}.wav"), np.clip(x, -1, 1))
            _wav(os.path.join(mus, split, s, "mixture.wav"), np.clip(sum(stems.values()), -1, 1))
    moi = os.path.join(base, "moisesdb", "moisesdb_v0.1")
    for i in range(10):
        d = os.path.join(moi, f"{i:02d}aa-uuid")
        os.makedirs(d)
        json.dump({"artist": f"a{i}", "song": f"s{i}", "genre": "pop"}, open(os.path.join(d, "data.json"), "w"))
        loud = 0.9 if i == 3 else 0.2              # song 3: vocals + guitar sum above full scale
        _wav(os.path.join(d, "vocals", "lead.wav"), np.full((SR // 4, 2), loud))
        _wav(os.path.join(d, "guitar", "g1.wav"), np.full((SR // 4, 2), loud))
        _wav(os.path.join(d, "bass", "b.wav"), 0.1 * rng.standard_normal((SR // 5, 2)))   # shorter stem
    return mus, moi


def _zip(src_dir, zpath, arc_root=""):
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        for dp, _, fs in os.walk(src_dir):
            for f in fs:
                full = os.path.join(dp, f)
                z.write(full, os.path.join(arc_root, os.path.relpath(full, src_dir)))
    return zpath


class _RangeHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        path = self.translate_path(self.path.split("?")[0])
        size = os.path.getsize(path)
        rng = self.headers.get("Range")
        start, end = 0, size - 1
        if rng:
            s, e = rng.split("=")[1].split("-")
            start, end = int(s), min(int(e), size - 1)
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        else:
            self.send_response(200)
        self.send_header("Content-Length", str(end - start + 1))
        self.end_headers()
        with open(path, "rb") as f:
            f.seek(start)
            self.wfile.write(f.read(end - start + 1))


def _run(*args):
    r = subprocess.run([sys.executable, SCRIPT, *args, "--workers", "2"], capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stdout + r.stderr
    return r.stdout


def _tree(out):
    files = {}
    for dp, _, fs in os.walk(out):
        for f in fs:
            if f.endswith(".flac"):
                files[os.path.relpath(os.path.join(dp, f), out)] = sf.read(os.path.join(dp, f), dtype="int16")[0]
    return files


@pytest.fixture(scope="module")
def sources(tmp_path_factory):
    base = tmp_path_factory.mktemp("raw")
    mus, moi = _make_sources(str(base))
    mus_zip = _zip(mus, os.path.join(base, "musdb18hq.zip"))
    moi_zip = _zip(os.path.dirname(moi), os.path.join(base, "moisesdb.zip"))      # unzips to moisesdb_v0.1/
    return base, mus, moi, mus_zip, moi_zip


def test_folders_zips_and_http_give_the_same_dataset(sources, tmp_path):
    base, mus, moi, mus_zip, moi_zip = sources
    a, b, c = (str(tmp_path / n) for n in ("from_dirs", "from_zips", "from_http"))
    _run("--musdb_root", mus, "--moisesdb_root", moi, "--out", a)
    _run("--musdb_root", mus_zip, "--moisesdb_root", moi_zip, "--out", b)
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(_RangeHandler, directory=str(base)))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        url = f"http://127.0.0.1:{srv.server_address[1]}"
        _run("--musdb_root", f"{url}/musdb18hq.zip?download=1", "--moisesdb_root", f"{url}/moisesdb.zip", "--out", c)
    finally:
        srv.shutdown()
    ta, tb, tc = _tree(a), _tree(b), _tree(c)
    assert sorted(ta) == sorted(tb) == sorted(tc)
    for k in ta:
        assert np.array_equal(ta[k], tb[k]) and np.array_equal(ta[k], tc[k]), k
    sa, sb = (json.load(open(os.path.join(d, "split.json"))) for d in (a, b))
    assert sa == sb
    assert len(sa["valid"]) == 1 and len(sa["train"]) == 2 + 9 and sa["test_musdb"] == ["Gamma - Three"]
    assert set(ta) >= {"test_musdb/Gamma - Three/mixture.flac", "train/musdb_Alpha - One/vocals.flac"}


def test_loud_song_is_scaled_not_clipped_and_rerun_skips(sources, tmp_path):
    _, _, moi, _, _ = sources
    out = str(tmp_path / "o")
    _run("--moisesdb_root", moi, "--out", out, "--valid_fraction", "0.5")
    split = json.load(open(os.path.join(out, "split.json")))
    assert list(split["gain"]) == ["moises_03aa-uuid"]
    part = "valid" if any(e["name"] == "moises_03aa-uuid" for e in split["valid"]) else "train"
    d = os.path.join(out, part, "moises_03aa-uuid")
    v, o = (sf.read(os.path.join(d, f"{s}.flac"))[0] for s in ("vocals", "other"))
    assert np.abs(v + o).max() <= 1.0 and np.abs(v + o).max() > 0.99
    assert np.allclose(v[:100], 0.9 * split["gain"]["moises_03aa-uuid"], atol=1e-4)   # recorded gain applied
    log = _run("--moisesdb_root", moi, "--out", out, "--valid_fraction", "0.5")
    assert log.count("skip (exists)") == 10


def _active_median_db(x, floor):
    n = len(x) // SR
    fr = 10 * np.log10(np.mean(x[:n * SR].astype(np.float64).reshape(n, SR, -1) ** 2, axis=(1, 2)) + 1e-12)
    return float(np.median(fr[fr > floor]))


def test_match_level_unit():
    sys.path.insert(0, os.path.join(ROOT, "tools"))
    import prepare_data as pd
    rng = np.random.default_rng(1)
    x = (10 ** (-40 / 20) * rng.standard_normal((10 * SR, 2))).astype(np.float32)       # -40 dBFS
    y, g = pd.match_level(x, -29.2, -45.0)
    assert abs(g - 10.8) < 0.1 and abs(_active_median_db(y, -45) + 29.2) < 0.1
    quiet = (10 ** (-60 / 20) * rng.standard_normal((10 * SR, 2))).astype(np.float32)   # below the floor
    assert pd.match_level(quiet, -29.2, -45.0)[1] == 0.0                                  # silent vocals: untouched
    assert pd.match_level(x, -10.0, -45.0)[1] == 12.0                                     # gain capped


def test_extra_root_levels(tmp_path):
    """Extra songs: each stem moved to the MoisesDB median level (recorded in split.json, kept on re-run);
    an instrumental's silent vocals stay silent; --extra_level off keeps the original levels."""
    rng = np.random.default_rng(2)
    extra = tmp_path / "extra"
    n = 8 * SR
    _wav(str(extra / "Song A" / "vocals.flac"), 10 ** (-40 / 20) * rng.standard_normal((n, 2)))   # quiet vocal (+10.8 dB, under the cap)
    _wav(str(extra / "Song A" / "instrumental.flac"), 10 ** (-16 / 20) * rng.standard_normal((n, 2)))
    _wav(str(extra / "Song A" / "mixture.flac"), np.zeros((n, 2)))                                  # never read
    _wav(str(extra / "Inst B" / "vocals.flac"), np.zeros((n, 2)))
    _wav(str(extra / "Inst B" / "instrumental.flac"), 10 ** (-24 / 20) * rng.standard_normal((n, 2)))
    out = tmp_path / "out"
    _run("--extra_root", str(extra), "--out", str(out), "--bits", "24")
    v = sf.read(out / "train" / "extra_Song A" / "vocals.flac")[0]
    o = sf.read(out / "train" / "extra_Song A" / "other.flac")[0]
    assert abs(_active_median_db(v, -45) + 29.2) < 0.2 and abs(_active_median_db(o, -60) + 24.6) < 0.2
    assert np.abs(sf.read(out / "train" / "extra_Inst B" / "vocals.flac")[0]).max() == 0
    sp = json.load(open(out / "split.json"))
    assert sp["extra_level"] == "moisesdb" and sp["extra_level_gain_db"]["extra_Inst B"][0] == 0.0
    gains = sp["extra_level_gain_db"]
    _run("--extra_root", str(extra), "--out", str(out), "--bits", "24")                             # re-run: all skipped
    assert json.load(open(out / "split.json"))["extra_level_gain_db"] == gains
    off = tmp_path / "off"
    _run("--extra_root", str(extra), "--out", str(off), "--bits", "24", "--extra_level", "off")
    v = sf.read(off / "train" / "extra_Song A" / "vocals.flac")[0]
    assert abs(_active_median_db(v, -60) + 40) < 0.3
