#!/usr/bin/env python3
"""Turn multitrack sessions (one folder or .zip per song, any nesting) into training stems:
<out>/<song>/vocals.flac, instrumental.flac, mixture.flac (44.1 kHz stereo, 24-bit; mixture = vocals + instrumental).

--src can also be a CSV with columns artist, title, url (zips on a web server that allows range requests, e.g.
data_sources/cambridge_mt_download_list.csv): plan then reads only each zip's file list (no download), and build
downloads only the tracks it uses, one song at a time, and deletes them after use. Use --workers 1-2 for URLs.

Two steps, so a person checks the doubtful tracks before anything is summed:

  1. plan   python tools/build_stems.py plan --src /Volumes/DRIVE/puremix --labels /Volumes/DRIVE/puremix_labels.csv
            One row per audio file: song, file, label (vocals / other / skip), reason, check.
            Labels come from the file and folder names. check=1 marks rows worth a look (ambiguous names,
            generic names like "Audio 3", takes / guides, songs without any vocal track).
  2. edit   Open the CSV, filter check = 1, change `label` where the guess is wrong (vocals / other / skip). Save as CSV.
  3. build  python tools/build_stems.py build --src ... --labels ...csv --out /Volumes/DRIVE/puremix_stems --workers 4
            Sums the tracks per label and writes the three files per song, plus <out>/build_report.csv (length
            mismatches = tracks maybe not consolidated, sample rates, clipping gain). Re-running skips finished songs.

Then add the songs to the training data with: python tools/prepare_data.py ... --extra_root <out>
(it reads vocals* as vocals and every other file except mixture* as other).

Choices (documented, change with flags):
  - Sample rates other than 44.1 kHz are resampled (scipy resample_poly). Mono files become stereo.
  - Mono files named ...L / ...R / left / right are panned hard left / right (split stereo pairs).
    Other mono files: vocals with lead / main / ld in the name (or the only vocal file) stay centred, the rest get a
    random constant-power pan (instrumental within +-0.7, vocals within +-0.5), seeded by song and file name.
    --no_pan keeps every mono file centred.
  - Track levels are the session's raw levels (no mixing). If a sum clips, all three files get the same gain.
  - Files are assumed to start together (consolidated exports). Different lengths are reported, not fixed.
  - Hidden mix check: a full-length stereo "other" file whose log spectrogram correlates >= --mix_corr (0.93) with the
    sum of all the other tracks is removed and reported (a reference mix named like a track would otherwise put the
    vocals into the instrumental). build_report.csv shows the highest correlation per song, to tune the threshold.
    Measured on a real 18-track session: its full mix 0.989; real tracks up to 0.795 (electronic beat, room mics,
    kick), so 0.8 would have been too close.
  - Temporary files (unzipped sessions) go to --tmp (default <out>/.tmp), never to the system disk.
"""
from __future__ import annotations

import argparse
import csv
import glob
import hashlib
import math
import os
import re
import shutil
import sys
import zipfile
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import soundfile as sf

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prepare_data import open_zip  # noqa: E402  (zip over HTTP range requests)

SR = 44100
PEAK = 0.999
AUDIO_EXT = (".wav", ".wave", ".aif", ".aiff", ".flac", ".mp3")
FIELDS = ["song", "file", "label", "reason", "check"]

# --- name rules (lower-case, non-alphanumerics -> spaces) ------------------------------------------------
VOCAL_SUB = ("vox", "vocal", "vocl", "voice", "bgv", "acapella", "acappella", "a cappella", "harmony", "harmonies", "choir",
             "adlib", "ad lib", "backing v", "bkg v", "lead v", "ld v", "singer")
VOCAL_TOK = {"bv", "bvs", "bgvs", "lv", "ldv", "vx", "voc", "vocs", "harm", "harms", "ooh", "oohs", "aah", "aahs",
             "rap", "gang", "shout", "shouts", "whisper", "spoken", "chant", "chants", "hum", "hums", "scream",
             "screams", "screaming", "yell", "yells", "growl", "growls", "grunt", "grunts", "scat", "beatbox",
             "speech", "talk", "talking", "narration", "dialogue", "whispers", "whispered"}
AMBIG_TOK = {"vocoder", "talkbox", "chorus", "dbl", "double", "doubles", "crowd", "lead", "fx", "verb", "reverb",
             "delay", "throw", "throws", "bounce", "print"}
INSTR_SUB = ("guitar", "gtr", "bass", "kick", "snare", "drum", "overhead", "room", "tom", "hat", "cymbal", "ride",
             "crash", "perc", "piano", "pno", "keys", "synth", "organ", "rhodes", "wurli", "string", "violin", "viola",
             "cello", "horn", "sax", "trumpet", "trombone", "brass", "flute", "pad", "bell", "clap", "loop", "808",
             "shaker", "tamb", "conga", "bongo", "mellotron", "arp", "pluck", "banjo", "mandolin", "uke", "harp",
             "harmonica", "accordion", "clav", "marimba", "vibes", "glock", "timpani", "orchestra", "ambience",
             "hammond", "leslie", "gong", "taiko", "daiko", "vibraslap", "tuba", "chime", "bombo", "cununo", "cunono",
             "paliteo", "guasa", "fiddle", "djembe", "maraca", "cabasa", "woodblock", "cajon", "triangle", "timbale",
             "whistle", "pandeiro", "xylophone", "woodwind", "clarinet", "oboe", "piccolo", "bassoon", "didgeridoo",
             "psaltery", "recorder", "rimshot", "cymb", "decks", "turntable", "blumlein", "metal hit", "metalhit",
             "fills", "sitar", "tabla", "dulcimer", "zither", "kalimba", "steel pan", "cowbell", "guiro", "agogo")
INSTR_TOK = {"oh", "ohs", "ovh", "kik", "kck", "kd", "sn", "snr", "bd", "hh", "hat", "rm", "flr", "rack", "ac", "elec",
             "di", "amp", "sub", "bs", "bss", "ag", "eg", "ab", "eb", "kb", "kbd", "syn", "str", "strs", "vln", "vla",
             "vc", "hrn", "tpt", "tbn", "fl", "cl", "ob", "shkr", "cga", "bgo", "mic", "dist", "fuzz", "gtrs",
             "hit", "hits", "pizz", "arco", "spicc", "legato", "staccato", "tremolo"}
NEUTRAL_TOK = {"sfx", "fx", "noise", "foley", "riser", "sweep", "impact", "impacts", "drone", "reverse", "rev",
               "traffic", "radio", "ambient", "atmos", "dry", "wet", "pair", "ms", "xy", "ortf"}   # effects / mic setups
SKIP_TOK = {"click", "clk", "metronome", "cue", "cues", "talkback", "tb", "slate", "timecode", "smpte", "tone",
            "countin", "count", "guide", "scratch", "alt", "alts", "take", "tk", "unused", "old", "spare", "backup",
            "muted", "inactive", "playlist"}
MIX_TOK = {"mix", "mixdown", "master", "mastered", "premaster", "ref", "reference", "rough", "2mix", "2 mix", "preview",
           "previews",
           "stereo mix", "full mix", "mp3 mix", "final mix"}
MIX_FOLDERS = {"mix", "mixes", "master", "masters", "mastered", "reference", "references", "ref", "refs",
               "bounce", "bounces", "mixdown", "mixdowns", "rough mixes", "stems", "printed stems", "mix stems"}
GENERIC = re.compile(r"^(audio|track|untitled|new track|clip|region|bus|aux|st|mono|stereo|inst|instrument)?\s*\d*$")
LEFT = re.compile(r"(^|\s)(l|left|lt)$")
RIGHT = re.compile(r"(^|\s)(r|right|rt)$")
LEAD = re.compile(r"(^|\s)(lead|main|ld|lv|ldv)(\s|$)")


def norm(s):
    s = re.sub(r"([a-z])([A-Z])", r"\1 \2", s)                      # LeadVox -> Lead Vox
    s = re.sub(r"([A-Za-z])(\d)|(\d)([A-Za-z])", lambda m: " ".join(g for g in m.groups() if g), s)  # SFX1 -> SFX 1
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9]+", " ", s.lower())).strip()


def _has(name, subs, toks):
    words = set(name.split())
    return any(s in name for s in subs) or bool(words & toks) or any(t in name for t in toks if " " in t)


CHOIRISH = {"choir", "ooh", "oohs", "aah", "aahs"}
SYNTHISH = ("synth", "pad", "keys", "organ", "mellotron", "string", "patch")


def guess(relpath, song=""):
    """(label, reason, check) from the file name and its folders. Words of the song name (artist, title) are
    ignored in the file name: 'Linkin_Park_Papercut_Vocals' must not match 'perc' inside 'Papercut'."""
    parts = relpath.replace("\\", "/").split("/")
    drop = set(norm(song).split())
    stem = " ".join(w for w in norm(os.path.splitext(parts[-1])[0]).split() if w not in drop) or "untitled"
    words = set(stem.split())
    folders = [norm(p) for p in parts[:-1]]
    parent = folders[-1] if folders else ""
    voc = _has(stem, VOCAL_SUB, VOCAL_TOK)
    ins = _has(stem, INSTR_SUB, INSTR_TOK)
    if any(f in MIX_FOLDERS for f in folders):
        return "skip", "in a mix / master / stems folder", 0
    if words & MIX_TOK or any(t in stem for t in MIX_TOK if " " in t):
        if ins and not voc:                               # 'Kick Master', 'Drum Mix': a track (or submix)
            return "other", "instrument name + mix/master word", 1
        return "skip", "looks like a mix / master / reference", 1 if voc else 0
    if words & SKIP_TOK:
        return "skip", "click / cue / guide / take / alt", 1
    if voc and ins:
        if words & CHOIRISH and any(x in stem for x in SYNTHISH) and not _has(stem, ("vox", "vocal"), {"voc", "bv"}):
            return "other", "synth choir / pad", 1                 # 'Synth Pad Choir' = a synth patch
        return "vocals", "vocal and instrument words", 1
    if voc:
        return "vocals", "vocal name", 0
    if ins:
        return "other", "instrument name", 0
    if words & NEUTRAL_TOK:
        return "other", "effects / noise name", 0
    if _has(parent, VOCAL_SUB, VOCAL_TOK):
        return "vocals", f"in vocal folder '{parent}'", 1
    if words & AMBIG_TOK:
        return "other", "ambiguous name", 1
    if GENERIC.match(stem) or len(stem) <= 2:
        return "other", "generic name", 1
    return "other", "unknown name (a singer's name?)", 1


# --- sessions ---------------------------------------------------------------------------------------------
def _safe(name):
    return re.sub(r"\s+", " ", re.sub(r'[\\/:*?"<>|]+', " ", name)).strip()


def is_url(path):
    return bool(re.match(r"https?://", str(path)))


def sessions(src):
    """{song name: folder, .zip path or zip URL}. src = a folder (one subfolder or .zip per song), or a CSV with
    columns artist, title, url (e.g. data_sources/cambridge_mt_download_list.csv): zips are then read over HTTP
    (the plan step only fetches each zip's file list; build downloads one song's tracks at a time)."""
    if str(src).lower().endswith(".csv"):
        with open(src, newline="", encoding="utf-8-sig") as f:
            return {_safe(f"{r['artist']} - {r['title']}"): r["url"] for r in csv.DictReader(f) if r.get("url")}
    out = {}
    for p in sorted(glob.glob(os.path.join(glob.escape(src), "*"))):
        name = os.path.basename(p)
        if name.startswith("."):
            continue
        if os.path.isdir(p) or p.lower().endswith(".zip"):
            out[re.sub(r"\.zip$", "", name, flags=re.I)] = p
    return out


def _is_audio(rel):
    base = os.path.basename(rel)
    return (rel.lower().endswith(AUDIO_EXT) and not base.startswith(".") and "__MACOSX" not in rel)


def list_audio(path):
    if os.path.isdir(path):
        rels = [os.path.relpath(f, path) for f in glob.glob(os.path.join(glob.escape(path), "**", "*"), recursive=True)]
    else:
        try:
            z = open_zip(path) if is_url(path) else zipfile.ZipFile(path)
        except SystemExit as e:                           # prepare_data raises SystemExit: no range support
            raise RuntimeError(str(e)) from None
        with z:
            rels = [n for n in z.namelist() if not n.endswith("/")]
    return sorted(r for r in rels if _is_audio(r))


def plan_song(song, files):
    rows = [dict(song=song, file=f, **dict(zip(("label", "reason", "check"), guess(f, song)))) for f in files]
    if rows and all(r["label"] == "skip" and r["reason"] == "in a mix / master / stems folder" for r in rows):
        for r in rows:                                   # only printed stems: use them (but never the mix itself)
            r["label"], r["reason"], r["check"] = guess(os.path.basename(r["file"]), song)
            r["reason"] += " (only stems in this session)"
    if rows and not any(r["label"] == "vocals" for r in rows):
        for r in rows:
            if r["label"] != "skip" and r["reason"].split(" (")[0] not in ("instrument name", "effects / noise name"):
                r["check"] = 1
                r["reason"] += "; NO VOCAL TRACK FOUND in this song"
    return rows


# --- audio ------------------------------------------------------------------------------------------------
def load(path):
    x, sr = sf.read(path, dtype="float32", always_2d=True)
    if sr != SR:
        from scipy.signal import resample_poly
        g = math.gcd(SR, sr)
        x = resample_poly(x, SR // g, sr // g, axis=0).astype(np.float32)
    return x[:, :2], sr


def pan(rel, label, n_vocals, song, no_pan):
    """Gains (left, right) for a mono file."""
    stem = norm(os.path.splitext(os.path.basename(rel))[0])
    words = set(stem.split())
    if LEFT.search(stem) or "left" in words:
        return 1.0, 0.0
    if RIGHT.search(stem) or "right" in words:
        return 0.0, 1.0
    if no_pan or (label == "vocals" and (LEAD.search(stem) or n_vocals == 1)):
        return 1.0, 1.0
    width = 0.5 if label == "vocals" else 0.7
    u = int(hashlib.md5(f"{song}/{rel}".encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    p = (2 * u - 1) * width                               # -width .. +width
    a = (p + 1) * math.pi / 4                             # constant power
    return math.cos(a) * math.sqrt(2), math.sin(a) * math.sqrt(2)


def _logspec(x, hop=2048):
    """Log magnitude spectrogram of the mono downmix (frames x bins), for the hidden-mix check."""
    m = x.mean(axis=1)
    n = len(m) // hop
    if n < 4:
        return None
    S = np.abs(np.fft.rfft(m[:n * hop].reshape(n, hop) * np.hanning(hop), axis=1))
    return np.log10(S + 1e-4)


def _corr(a, b):
    a, b = a - a.mean(), b - b.mean()
    return float((a * b).sum() / (math.sqrt(float((a * a).sum()) * float((b * b).sum())) + 1e-12))


def _pad(a, n):
    return np.pad(a, ((0, n - len(a)), (0, 0))) if len(a) < n else a[:n]


def build_song(args):
    song, path, rows, out, tmp, no_pan, mix_corr = args
    dst = os.path.join(out, song)
    if os.path.isfile(os.path.join(dst, "mixture.flac")):
        return dict(song=song, status="exists")
    use = [r for r in rows if r["label"] in ("vocals", "other")]
    if not use:
        return dict(song=song, status="no tracks")
    work = path
    if not os.path.isdir(path):
        work = os.path.join(tmp, song)
        shutil.rmtree(work, ignore_errors=True)
        with (open_zip(path) if is_url(path) else zipfile.ZipFile(path)) as z:
            for r in use:                                  # only the tracks we use (no mixes / clicks)
                z.extract(r["file"], work)
    n_voc = sum(r["label"] == "vocals" for r in use)
    acc = {"vocals": np.zeros((0, 2), np.float32), "other": np.zeros((0, 2), np.float32)}
    lengths, rates, bad, stereo_other = [], set(), [], []
    excluded, best = [], (None, -1.0)
    try:
        for r in use:                                      # pass 1: sum per label
            try:
                x, sr = load(os.path.join(work, r["file"]))
            except Exception as e:                        # unreadable file: report, keep going
                bad.append(f"{r['file']} ({type(e).__name__})")
                continue
            rates.add(sr)
            if x.shape[1] == 1:
                gl, gr = pan(r["file"], r["label"], n_voc, song, no_pan)
                x = np.concatenate([x * gl, x * gr], axis=1)
            elif r["label"] == "other":
                stereo_other.append((r["file"], len(x)))
            lengths.append(len(x))
            n = max(len(acc[r["label"]]), len(x))
            acc[r["label"]] = _pad(acc[r["label"]], n)
            acc[r["label"]][:len(x)] += x
        n = max(lengths) if lengths else 0
        if n == 0:
            return dict(song=song, status="nothing readable", unreadable="; ".join(bad))
        v, o = _pad(acc["vocals"], n), _pad(acc["other"], n)
        # pass 2: a full-length stereo "other" file that looks like the sum of all the rest is a hidden mix
        # (e.g. "Song Title.wav"); left in, it would put the vocals into the instrumental. Remove it.
        cands = [f for f, L in stereo_other if L >= 0.9 * n and len(stereo_other) + n_voc > 1]
        while cands and mix_corr < 1.0:
            total = v + o
            scores = []
            for f in cands:
                x = _pad(load(os.path.join(work, f))[0], n)
                a, b = _logspec(x), _logspec(total - x)
                scores.append((_corr(a, b) if a is not None else -1.0, f, x))
            c, f, x = max(scores, key=lambda t: t[0])
            if c > best[1]:
                best = (f, c)
            if c < mix_corr:
                break
            o = o - x
            excluded.append(f"{f} (corr {c:.2f})")
            cands.remove(f)
    finally:
        if work != path:
            shutil.rmtree(work, ignore_errors=True)
    mix = v + o
    peak = max(float(np.abs(a).max()) for a in (v, o, mix))
    gain = PEAK / peak if peak > 1.0 else 1.0
    part = dst + ".partial"
    shutil.rmtree(part, ignore_errors=True)
    os.makedirs(part)
    for name, a in (("vocals", v), ("instrumental", o), ("mixture", mix)):
        sf.write(os.path.join(part, f"{name}.flac"), a * gain, SR, subtype="PCM_24")
    shutil.rmtree(dst, ignore_errors=True)
    os.replace(part, dst)                                  # a song folder appears only when complete
    spread = (max(lengths) - min(lengths)) / SR
    warn = []
    if spread > 1.0:
        warn.append(f"tracks differ in length by {spread:.1f} s: maybe not consolidated, listen to the mixture")
    if n_voc == 0:
        warn.append("no vocal track")
    if excluded:
        warn.append("removed as hidden mix: " + ", ".join(excluded))
    return dict(song=song, status="ok", minutes=round(n / SR / 60, 2), vocal_files=n_voc,
                other_files=len(use) - n_voc - len(excluded), sample_rates=" ".join(str(r) for r in sorted(rates)),
                gain_db=round(20 * math.log10(gain), 2), length_spread_s=round(spread, 2),
                top_mix_corr=(f"{best[1]:.2f} {best[0]}" if best[0] else ""),
                warning="; ".join(warn), unreadable="; ".join(bad))


# --- commands ---------------------------------------------------------------------------------------------
def cmd_plan(a):
    rows, failed = [], []
    src = sessions(a.src)
    for i, (song, path) in enumerate(src.items(), 1):
        try:
            rows += plan_song(song, list_audio(path))
        except Exception as e:                            # e.g. a dead link: report, keep going
            failed.append(f"{song} ({type(e).__name__}: {e})")
        if is_url(path) and i % 25 == 0:
            print(f"  listed {i}/{len(src)}", flush=True)
    for f_ in failed:
        print("  could not list:", f_)
    with open(a.labels, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, FIELDS)
        w.writeheader()
        w.writerows(rows)
    songs = {r["song"] for r in rows}
    lab = lambda k: sum(r["label"] == k for r in rows)
    print(f"{len(songs)} songs, {len(rows)} audio files: vocals {lab('vocals')}, other {lab('other')}, "
          f"skip {lab('skip')}; rows to check: {sum(int(r['check']) for r in rows)}")
    print(f"labels -> {a.labels}  (edit `label` where check = 1, then run `build`)")


def cmd_relabel(a):
    """Re-apply the name rules to an existing labels CSV (no network). Overwrites labels: use before editing."""
    by = {}
    for r in read_labels(a.labels):
        by.setdefault(r["song"], []).append(r["file"])
    rows = []
    for song, files in by.items():
        rows += plan_song(song, files)
    with open(a.labels, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, FIELDS)
        w.writeheader()
        w.writerows(rows)
    print(f"{len(by)} songs relabelled; rows to check: {sum(int(r['check']) for r in rows)}")


def _build_safe(args):
    """One broken song is reported in build_report.csv and the build goes on."""
    try:
        return build_song(args)
    except Exception as e:
        shutil.rmtree(os.path.join(args[3], args[0]) + ".partial", ignore_errors=True)
        return dict(song=args[0], status="error", warning=f"{type(e).__name__}: {e}"[:300])


def read_labels(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        sample = f.read(4096)
        f.seek(0)
        # Excel / Numbers may save with ';'. Take only the delimiter from the sniffer: its guessed quoting rules
        # can break names that contain quotes (AUDIO FILES "Song"/...), the standard rules read them back exactly.
        delim = csv.Sniffer().sniff(sample, delimiters=",;\t").delimiter
        rows = list(csv.DictReader(f, delimiter=delim))
    for r in rows:
        r["label"] = r["label"].strip().lower()
        if r["label"] not in ("vocals", "other", "skip"):
            raise SystemExit(f"bad label {r['label']!r} for {r['song']}/{r['file']} (use vocals / other / skip)")
    return rows


def cmd_build(a):
    rows = read_labels(a.labels)
    by_song = {}
    for r in rows:
        by_song.setdefault(r["song"], []).append(r)
    src = sessions(a.src)
    missing = sorted(set(by_song) - set(src))
    if missing:
        print(f"WARNING: {len(missing)} songs in the CSV are not in --src: {missing[:5]}...")
    new = sorted(set(src) - set(by_song))
    if new:
        print(f"WARNING: {len(new)} songs in --src are not in the CSV (run plan again to include them): {new[:5]}...")
    tmp = a.tmp or os.path.join(a.out, ".tmp")
    os.makedirs(tmp, exist_ok=True)
    os.makedirs(a.out, exist_ok=True)
    jobs = [(s, src[s], by_song[s], a.out, tmp, a.no_pan, a.mix_corr) for s in sorted(by_song) if s in src]
    report = []
    with ProcessPoolExecutor(max(1, a.workers)) as ex:
        for i, res in enumerate(ex.map(_build_safe, jobs), 1):
            report.append(res)
            print(f"[{i}/{len(jobs)}] {res['song']}: {res['status']}"
                  + (f"  WARNING {res['warning']}" if res.get("warning") else "")
                  + (f"  unreadable: {res['unreadable']}" if res.get("unreadable") else ""), flush=True)
    keys = ["song", "status", "minutes", "vocal_files", "other_files", "sample_rates", "gain_db", "length_spread_s",
            "top_mix_corr", "warning", "unreadable"]
    with open(os.path.join(a.out, "build_report.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(report)
    shutil.rmtree(tmp, ignore_errors=True)
    print(f"done: {sum(r['status'] == 'ok' for r in report)} built, report -> {os.path.join(a.out, 'build_report.csv')}")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    pp = sub.add_parser("plan")
    pp.add_argument("--src", required=True)
    pp.add_argument("--labels", required=True)
    pr = sub.add_parser("relabel")
    pr.add_argument("--labels", required=True)
    pb = sub.add_parser("build")
    pb.add_argument("--src", required=True)
    pb.add_argument("--labels", required=True)
    pb.add_argument("--out", required=True)
    pb.add_argument("--tmp", default=None, help="for unzipped sessions; default <out>/.tmp (keep it on the data drive)")
    pb.add_argument("--workers", type=int, default=2)
    pb.add_argument("--no_pan", action="store_true", help="keep every mono file centred")
    pb.add_argument("--mix_corr", type=float, default=0.93,
                    help="remove a full-length stereo 'other' file whose log-spectrogram correlates at least this much "
                         "with the sum of all other tracks (a hidden mix); 1.0 turns the check off")
    a = p.parse_args(argv)
    {"plan": cmd_plan, "relabel": cmd_relabel, "build": cmd_build}[a.cmd](a)


if __name__ == "__main__":
    main()
