"""tools/build_pool.py: folder and zip sources, resampling, concatenation, filters, resume."""
import csv
import os
import sys
import zipfile

import numpy as np
import pytest

from conftest import PROJECT

sf = pytest.importorskip("soundfile")
pytest.importorskip("soxr")
sys.path.insert(0, os.path.join(PROJECT, "tools"))
import build_pool  # noqa: E402


def _w(path, sec, sr, ch=1, amp=0.3):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    n = int(sec * sr)
    x = amp * np.sin(2 * np.pi * 440 * np.arange(n) / sr)
    sf.write(path, np.stack([x] * ch, 1) if ch > 1 else x, sr, subtype="PCM_24")


def test_folder_concat_resample_and_resume(tmp_path):
    src = tmp_path / "src"
    for i in range(5):                                          # singer A: 5 x 2 s at 48 kHz
        _w(str(src / "A" / "song1" / f"{i:04d}.wav"), 2.0, 48000)
    _w(str(src / "B" / "x.wav"), 1.0, 44100, ch=2)
    out = tmp_path / "out"
    build_pool.main(["--src", str(src), "--out", str(out), "--concat", str(5.0 / 60), "--workers", "2"])
    files = sorted(str(p.relative_to(out)) for p in out.rglob("*.flac"))
    assert files == ["A/song1.flac", "A/song1_01.flac", "A/song1_02.flac", "B.flac"]  # 2 + 2 + 1 clips (<= 5 s each)
    for f in files:
        info = sf.info(str(out / f))
        assert info.samplerate == 44100
    assert sf.info(str(out / "B.flac")).channels == 2 and sf.info(str(out / "A/song1.flac")).channels == 1
    total = sum(sf.info(str(out / f)).frames for f in files if f.startswith("A/"))
    assert abs(total - int((5 * 2.0 + 2 * 0.3) * 44100)) < 100   # 5 clips, gaps only inside each output file
    with open(out / "pool_manifest.csv") as f:
        assert len(list(csv.DictReader(f))) == 4
    assert not list(out.rglob("*.part"))
    os.remove(out / "B.flac")                                     # resume: only the missing group is rebuilt
    mtime = os.path.getmtime(out / "A/song1.flac")
    build_pool.main(["--src", str(src), "--out", str(out), "--concat", str(5.0 / 60), "--workers", "1"])
    assert (out / "B.flac").is_file() and os.path.getmtime(out / "A/song1.flac") == mtime


def test_zip_include_exclude_and_min_sec(tmp_path):
    raw = tmp_path / "raw"
    _w(str(raw / "lib" / "DRUMS" / "loop.flac"), 3.0, 44100, ch=2)
    _w(str(raw / "lib" / "DRUMS" / "hit.flac"), 0.4, 44100, ch=2)   # one-shot: below --min_sec
    _w(str(raw / "lib" / "BASS" / "b.wav"), 3.0, 22050)
    _w(str(raw / "lib" / "FX" / "riser.wav"), 3.0, 44100)
    zp = tmp_path / "lib.zip"
    with zipfile.ZipFile(zp, "w") as z:
        for p in raw.rglob("*.*"):
            z.write(p, str(p.relative_to(raw)))
        z.writestr("__MACOSX/lib/._junk.wav", b"xx")
    out = tmp_path / "pool"
    build_pool.main(["--src", str(zp), "--out", str(out), "--include", "lib/*", "--exclude", "lib/FX/*",
                     "--min_sec", "1.0", "--workers", "2"])
    files = sorted(str(p.relative_to(out)) for p in out.rglob("*.flac"))
    assert files == ["lib/BASS/b.flac", "lib/DRUMS/loop.flac"]
    x, sr = sf.read(str(out / "lib/BASS/b.flac"))
    assert sr == 44100 and abs(len(x) - 3 * 44100) < 50              # 22.05 kHz -> 44.1 kHz
