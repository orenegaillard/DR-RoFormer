"""tools/build_stems.py: multitrack sessions -> vocals / instrumental / mixture."""
import csv
import os
import sys
import zipfile

import numpy as np
import pytest

sf = pytest.importorskip("soundfile")
pytest.importorskip("scipy")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools"))
import build_stems as bs  # noqa: E402

SR = 44100


@pytest.mark.parametrize("path,label,check", [
    ("Lead Vox.wav", "vocals", 0),
    ("Audio Files/LeadVocal_02.wav", "vocals", 0),
    ("BGV 3.aif", "vocals", 0),
    ("Harmony Hi.wav", "vocals", 0),
    ("Harmonica.wav", "other", 0),
    ("Kick In.wav", "other", 0),
    ("Lead Gtr.wav", "other", 0),
    ("Snr Top.wav", "other", 0),
    ("Click.wav", "skip", 1),
    ("Guide Vox.wav", "skip", 1),
    ("Rough Mix.wav", "skip", 0),
    ("Bounces/Song Title.wav", "skip", 0),
    ("Vocoder.wav", "other", 1),
    ("Audio 3.wav", "other", 1),
    ("Sarah.wav", "other", 1),
    ("Vocals/Sarah.wav", "vocals", 1),
    ("01_Linkin_Park_Papercut_Drums_Kick_Rob_Master.wav", "other", 1),
    ("15_Linkin_Park_Papercut_Vocals_Lead_Chester.wav", "vocals", 0),
    ("12_Linkin_Park_Papercut_Synth_Pad_Choir_Joe.wav", "other", 1),
    ("Linkin Park - Papercut (Full Mix by someone).wav", "skip", 0),
])
def test_guess(path, label, check):
    got = bs.guess(path, "Linkin Park - Papercut")
    assert (got[0], got[2]) == (label, check), got


def _tone(f, sec, sr, amp=0.2, seed=0):
    t = np.arange(int(sec * sr)) / sr
    rng = np.random.default_rng(seed)
    env = (np.sin(2 * np.pi * 0.5 * t + rng.uniform(0, 6)) > 0).astype(np.float32)
    return (amp * env * np.sin(2 * np.pi * f * t)).astype(np.float32)


def _session(d, sr=48000, sec=12.0, with_hidden_mix=True):
    os.makedirs(d)
    rng = np.random.default_rng(0)
    vox = _tone(440, sec, sr, seed=1)
    bgv = _tone(660, sec, sr, 0.1, seed=2)
    kick = (0.3 * rng.standard_normal(int(sec * sr)) * (np.arange(int(sec * sr)) % (sr // 2) < sr // 20)).astype(np.float32)
    bass = _tone(55, sec, sr, 0.3, seed=3)
    pad = np.stack([_tone(220, sec, sr, 0.1, 4), _tone(330, sec, sr, 0.1, 5)], 1)
    sf.write(os.path.join(d, "Lead Vox.wav"), vox, sr)
    sf.write(os.path.join(d, "BGV L.wav"), bgv, sr)
    sf.write(os.path.join(d, "Kick In.wav"), kick, sr)
    sf.write(os.path.join(d, "Bass DI.wav"), bass, sr)
    sf.write(os.path.join(d, "Synth Pad.wav"), pad, sr)
    sf.write(os.path.join(d, "Click.wav"), np.ones(int(sec * sr), np.float32) * 0.5, sr)
    if with_hidden_mix:                                    # the reference mix, named like a track
        mix = 0.8 * (np.stack([vox + bgv + kick + bass] * 2, 1) + pad)
        sf.write(os.path.join(d, "My Song Title.wav"), mix, sr)


def test_plan_build_folder_and_zip(tmp_path):
    src = tmp_path / "src [downloads]"                          # [ ] in folder names (glob patterns)
    _session(str(src / "Song A [WAV 24-bit]"))
    _session(str(tmp_path / "b"), sr=44100, with_hidden_mix=False)
    with zipfile.ZipFile(src / "Song B.zip", "w") as z:           # a zipped session with macOS junk
        for f in os.listdir(tmp_path / "b"):
            z.write(tmp_path / "b" / f, f"Song B/{f}")
        z.writestr("__MACOSX/Song B/._Kick In.wav", b"junk")
    labels = str(tmp_path / "labels.csv")
    bs.main(["plan", "--src", str(src), "--labels", labels])
    rows = list(csv.DictReader(open(labels)))
    assert {r["song"] for r in rows} == {"Song A [WAV 24-bit]", "Song B"}
    assert not any("__MACOSX" in r["file"] for r in rows)
    lab = {(r["song"], os.path.basename(r["file"])): r["label"] for r in rows}
    assert lab[("Song A [WAV 24-bit]", "Lead Vox.wav")] == "vocals" and lab[("Song A [WAV 24-bit]", "Click.wav")] == "skip"
    assert lab[("Song A [WAV 24-bit]", "My Song Title.wav")] == "other"           # not detectable by name...

    out = str(tmp_path / "out")
    bs.main(["build", "--src", str(src), "--labels", labels, "--out", out, "--workers", "1"])
    rep = {r["song"]: r for r in csv.DictReader(open(os.path.join(out, "build_report.csv")))}
    assert rep["Song A [WAV 24-bit]"]["status"] == "ok" and "My Song Title.wav" in rep["Song A [WAV 24-bit]"]["warning"]   # ...but by audio
    assert "hidden mix" not in rep["Song B"]["warning"]
    for song in ("Song A [WAV 24-bit]", "Song B"):
        v, sr = sf.read(os.path.join(out, song, "vocals.flac"))
        o, _ = sf.read(os.path.join(out, song, "instrumental.flac"))
        m, _ = sf.read(os.path.join(out, song, "mixture.flac"))
        assert sr == SR and v.shape == o.shape == m.shape and v.shape[1] == 2
        assert abs(len(v) - 12 * SR) <= 2                         # 48 kHz resampled to 44.1 kHz
        assert np.abs(m - (v + o)).max() < 1e-4                   # mixture = vocals + instrumental
        assert np.abs(o.mean(axis=0)).max() < 0.02                # the click (constant 0.5) was left out
        spec = lambda x: np.abs(np.fft.rfft(x.mean(axis=1)))
        k = int(round(440 * len(v) / SR))                         # lead vocal tone
        assert spec(o)[k - 2:k + 3].max() < 0.05 * spec(v)[k - 2:k + 3].max()   # no vocals in the instrumental
        bgv_side = np.abs(v[:, 0]).sum() > np.abs(v[:, 1]).sum()  # "BGV L" panned hard left
        assert bgv_side
    # re-running skips finished songs
    bs.main(["build", "--src", str(src), "--labels", labels, "--out", out, "--workers", "1"])
    rep = {r["song"]: r for r in csv.DictReader(open(os.path.join(out, "build_report.csv")))}
    assert rep["Song A [WAV 24-bit]"]["status"] == "exists"
    assert not os.path.isdir(os.path.join(out, ".tmp"))


def test_labels_with_semicolons(tmp_path):
    p = tmp_path / "l.csv"
    p.write_text("song;file;label;reason;check\nS;Lead Vox.wav;Vocals ;x;0\n", encoding="utf-8")
    assert bs.read_labels(str(p))[0]["label"] == "vocals"


def test_quoted_names_and_broken_song(tmp_path):
    """File names with quotes survive the labels CSV; one broken song is reported and the others still build."""
    src = tmp_path / "src"
    os.makedirs(src)
    sec, sr = 3.0, SR
    with zipfile.ZipFile(src / "Good.zip", "w") as z:
        for name, x in (("Lead Vox.wav", _tone(440, sec, sr)), ("Bass DI.wav", _tone(55, sec, sr, 0.3, 3))):
            p = tmp_path / name
            sf.write(p, x, sr)
            z.write(p, f'AUDIO FILES "Good"/{name}')
    with zipfile.ZipFile(src / "Broken.zip", "w") as z:
        z.write(tmp_path / "Lead Vox.wav", "Lead Vox.wav")
    labels = str(tmp_path / "labels.csv")
    bs.main(["plan", "--src", str(src), "--labels", labels])
    with open(labels, "a", encoding="utf-8") as f:                 # a row whose file is not in the zip
        f.write("Broken,Missing Kick.wav,other,x,0\n")
    assert any(r["file"] == 'AUDIO FILES "Good"/Lead Vox.wav' for r in bs.read_labels(labels))
    out = str(tmp_path / "out")
    bs.main(["build", "--src", str(src), "--labels", labels, "--out", out, "--workers", "1"])
    rep = {r["song"]: r for r in csv.DictReader(open(os.path.join(out, "build_report.csv")))}
    assert rep["Good"]["status"] == "ok" and rep["Broken"]["status"] == "error"
    assert not os.path.isdir(os.path.join(out, "Broken")) and not os.path.isdir(os.path.join(out, "Broken.partial"))
