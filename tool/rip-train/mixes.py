#!/usr/bin/env python3
"""Recorded takes of different sets laid over each other, each at a level of its own about equal sounding loudness, on a
cut of 20 to 40 s that every take but a singer's covers whole from a frame where nothing of it still sounds, a kit under a
guitar downbeat on downbeat: one whose label's tempo and meter agree with the guitar's, else one of its meter within
`--bring` of its tempo run slower or faster to it, else one laid free; a piano laid free. `lists`
writes a truth list of held-out takes, each part alone and each mix a recording beside its label; `corpus` writes mixes of
training takes, each part playing throughout its cut, through `corpus <dir> from`, a batch at a time, each WAV gone once
its frames are written. A guitar take's other recordings (`--sound`, a list line by line with the guitar's) are laid where
its own is: in a list beside it on the same cut, in a corpus drawn in its place. A corpus's mix may hold two of a kind, its
letter standing twice in `--combos` (gkvv, ggk): each singer another one with takes of their own, each other player another
recording laid free, every one at a level of its own.

    python3 mixes.py lists <out> --name <list> --guitar <list> | --piano <list> --kit <list> [--voice <list>] [--sound <name>=<list>] [--apart <takes.tsv>] [--bring 0.02] [--seed 1]
    python3 mixes.py corpus <dir> --guitar <list> --kit <list> --voice <list> [--piano <list>] [--other <list>] [--bass <list>] [--sound <name>=<list>] --stapes <binary> [--codec] [--mixes 0] [--bring 0.02] [--seed 1]
"""
from __future__ import annotations

import argparse
import copy
import itertools
import json
import math
import os
import random
import re
import shlex
import subprocess
import tempfile
import wave

import numpy as np

RATE, HOP = 44100, 512  # a take's samples a second, and a band frame's there: every place is in whole frames
FRAME = HOP / RATE
SPREAD = 6.0  # a part's level is drawn this many dB either side of equal sounding loudness
UNDER = 8.0  # a draw's levels are drawn again while a part but a kit lies this many dB or more under the loudest
SHORTEST, LONGEST = 20.0, 40.0  # a cut's seconds
AGREE, TOL = 0.002, 3  # two tempos agree within this share, and a kit's beat lies within this many frames of a guitar's
BRING, TAPS = 0.02, 16  # a kit is run slower or faster by up to this share, read through this many samples either side
BLOCK = 8 * HOP  # samples of sound worked on at a time, so that they stay in a core's cache
FIRST, GAP, LEAST = (0.0, 2.0), (0.5, 2.0), 2.0  # a singer's first take starts, the gap between takes, the shortest laid
STRUCK = 4  # frames a hit is heard as struck: a cut begins no nearer after one
# a pitched take's cut begins where its sound over HEARD frames stands within QUIET dB of its floor, the FLOOR percentile of
# its windows of HEARD frames, and BELOW dB or more under its loudness, so a take that never falls silent begins at its
# first frame: a label can end a note before its string, its room or a pad's release has
HEARD, QUIET, FLOOR, BELOW = 9, 6.0, 5, 25.0
# a corpus's part plays throughout its cut: its first note within EDGE s of the start, its last ended within EDGE s of the
# end and no rest over REST s, each player apart where its label names who plays; a mix is drawn up to TRIES times
EDGE, REST, TRIES = 2.5, 8.0, 20
PARTS = {"g": "guitar", "n": "piano", "o": "other", "b": "bass", "k": "kit", "v": "voice"}  # a condition's letters stand in this order
OTHERS = "ob"  # the parts whose takes name their own players: each note's family is its label's
# a list's recordings a draw: each part alone, then the mixes, a piano's beside a guitar's last
COMBOS = ("g", "n", "k", "v", "gk", "nk", "gv", "nv", "gkv", "nkv", "gn", "gnk", "gnv", "gnkv")
# a mix against one part's label: that part's notes found under the rest
SCORED = (("gkv", "g"), ("gkv", "v"), ("nkv", "n"), ("gnk", "g"), ("gnk", "n"))
# a part's MIDI channel and program, its family by stapes' programFamilies; another player's or a bass's by the family its label gives a note
PROGRAMS = {"g": (0, 25), "n": (2, 0), "v": (1, 52), "o0": (3, 0), "o1": (8, 25), "o3": (4, 33), "o4": (5, 48), "o5": (6, 65), "o6": (12, 81),
            "b3": (7, 33), "b4": (10, 48), "b5": (11, 65)}
SPARE = (2, 3, 4, 5, 6, 7, 8, 10, 11, 12, 13, 14, 15)  # channels a note goes to where its key still sounds on its part's
LINE_KEYS = (36, 38, 42)  # a kick's, a snare's and a hihat's key where a label names none
# a guitar take's other recordings: the word its part's label says, and the letter a list's condition puts in the guitar's
SOUNDS = {"pickup": "p", "driven": "d", "effects": "e"}
DRAWN = ("drive", "room", "codec")  # what a take's label says its sound was heard through, carried into a mix's label


def part(e: dict) -> str:
    """a mix's note's part as PROGRAMS names it: another player's with its family"""
    p = next(p for p in PARTS if PARTS[p] == e["instr"])
    return f"{p}{e['family']}" if p in OTHERS else p


def named(combo: str) -> list[str]:
    """a condition's parts by their letters, one that stands again with its number: gkvv's are g, k, v and v2"""
    return [p + (str(n) if (n := combo[:i].count(p) + 1) > 1 else "") for i, p in enumerate(combo)]


def mono(b: bytes, channels: int) -> np.ndarray:
    """16-bit samples as one channel, the channels' mean: added a channel at a time, a mean over each frame's own few
    samples costing several times as much"""
    x = np.frombuffer(b, "<i2").reshape(-1, channels)
    y = x[:, 0].astype(np.float64)
    for c in range(1, channels):
        y += x[:, c]
    y /= channels
    y /= 32768
    return y


class Take:
    """a recording and its lab label, as a truth list's line names them, and the sound it is where not its own"""

    def __init__(self, wav: str, label: str, cond: str = ""):
        self.wav, self.label, self.sound, self.sounds, self.quiet, self.time, self.by = wav, label, None, {}, None, None, 1.0
        with open(label) as f:
            self.lab = json.load(f)
        with wave.open(wav) as w:
            if (w.getframerate(), w.getsampwidth()) != (RATE, 2):
                raise SystemExit(f"{wav}: {w.getframerate()} Hz of {8 * w.getsampwidth()} bits, want {RATE} Hz of 16")
            self.frames = w.getnframes() // HOP
        self.singer = cond.split("|")[1] if cond.count("|") == 2 else os.path.basename(wav).split("_")[0]  # set|who|take

    def brought(self, by: float) -> "Take":
        """a kit's take run slower or faster, `by` times as long: its hits, those its label leaves out, its beats and
        its bar lines move with its sound, and a drum's pitch as a tape's"""
        t = copy.copy(self)
        t.by, t.quiet, t.time, t.frames = by, None, None, int(self.frames * by)
        move = lambda x: min(round(x * by), t.frames - 1)
        t.lab = dict(self.lab, frames=t.frames)
        for key in ("events", "left"):
            if key in self.lab:
                t.lab[key] = [dict(e, frame=move(e["frame"]), **({"end": move(e["end"])} if "end" in e else {})) for e in self.lab[key]]
        t.lab.update(brought_beats(self.lab, by))
        return t

    def grid(self):
        """its label's grid(), worked out once: a kit is tried under every guitar"""
        if self.time is None:
            self.time = (grid(self.lab),)
        return self.time[0]

    def audio(self, src: int, n: int) -> np.ndarray:
        """its n frames from frame src, one channel: a long take is read no further, and a take brought between its
        samples, each through a windowed sinc of TAPS samples either side"""
        at = (src * HOP + np.arange(n * HOP)) / self.by if self.by != 1 else None
        lo, hi = (src * HOP, (src + n) * HOP) if at is None else (max(int(at[0]) - TAPS, 0), int(at[-1]) + TAPS + 1)
        with wave.open(self.wav) as w:
            w.setpos(lo)
            x = mono(w.readframes(hi - lo), w.getnchannels())
        if at is None:
            return x
        x = np.concatenate([np.zeros(TAPS), x, np.zeros(max(int(at[-1]) + TAPS + 1 - lo - len(x), 0))])  # silence past either end
        out = np.empty(len(at))
        for a in range(0, len(at), BLOCK):
            s = at[a:a + BLOCK]
            i = np.floor(s).astype(int)
            y, total = np.zeros(len(s)), np.zeros(len(s))
            for j in range(1 - TAPS, TAPS + 1):
                u = i + j - s
                h = np.sinc(u) * (0.5 + 0.5 * np.cos(np.pi * u / TAPS))
                y += x[i + (j - lo + TAPS)] * h
                total += h
            out[a:a + BLOCK] = y / total
        return out

    def died(self) -> np.ndarray:
        """whether the HEARD frames from each frame sound within QUIET dB of the take's floor and BELOW dB under its
        loudness (loudness()'s, over its whole), read a block at a time"""
        p = []
        with wave.open(self.wav) as w:
            while len(b := w.readframes(8 * BLOCK)):
                x = mono(b, w.getnchannels()) ** 2
                p.append(x[:len(x) // HOP * HOP].reshape(-1, HOP).mean(1))
        p = np.concatenate(p)[:self.frames]
        c = np.concatenate([[0.0], np.cumsum(p)])
        db = lambda power: 10 * np.log10(power + 1e-12)
        floor = np.percentile(db(np.diff(c[::HEARD]) / HEARD), FLOOR)
        blocks = p[:len(p) // 4 * 4].reshape(-1, 4).mean(1)  # loudness()'s blocks of 2048 samples
        loud = db(blocks[blocks >= blocks.max() * 1e-3].mean()) if blocks.max() > 0 else floor
        at = np.arange(self.frames)
        end = np.minimum(at + HEARD, self.frames)
        return db((c[end] - c[at]) / (end - at)) <= min(floor + QUIET, loud - BELOW)

    def starts(self, lo: int, hi: int) -> np.ndarray:
        """the frames from lo to hi that no note of its label sounds across, its end where the damper falls, and that no
        hit was struck within STRUCK frames before, and where a pitched take's sound has died, each of its recordings':
        a cut begun on one hears nothing its label leaves out; the first frame always is one"""
        if self.quiet is None:
            on = np.zeros(self.frames + 1, int)
            for e in self.lab["events"]:
                a = e["frame"] + 1
                z = e["end"] if e["drum"] < 0 and e.get("midi", 0) > 0 else a + STRUCK
                if z > a:
                    on[min(a, self.frames)] += 1
                    on[min(z, self.frames)] -= 1
            quiet = np.cumsum(on)[:self.frames] == 0
            if any(e["drum"] < 0 and e.get("midi", 0) > 0 for e in self.lab["events"]):
                for t in (self, *self.sounds.values()):
                    quiet[1:] &= t.died()[1:]
            self.quiet = np.flatnonzero(quiet)
        return self.quiet[(self.quiet >= lo) & (self.quiet <= hi)]

    def start(self, hi: int, rng: random.Random) -> int:
        """one of starts(0, hi), drawn: the take's first frame always is one"""
        at = self.starts(0, hi)
        return int(at[rng.randrange(len(at))])


class Sounding(ValueError):
    """a draw refused: wherever the cut of a guitar and a kit laid in time could begin, one of them still sounds"""


def refused(paths) -> None:
    """stops before anything is read or written where the check RIP_CHECK names turns away a list or a corpus of paths: a
    command run on each beside the others, its exit 0 a yes; without RIP_CHECK nothing is asked"""
    check = shlex.split(os.environ.get("RIP_CHECK", ""))
    if not check:
        return
    runs = [(p, subprocess.Popen(check + [os.path.abspath(p)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True))
            for p in dict.fromkeys(filter(None, paths))]
    said = [(p, r.communicate()[0].strip(), r.returncode) for p, r in runs]
    if any(code for *_, code in said):
        raise SystemExit("\n".join(f"{p}: refused by RIP_CHECK: {out}" for p, out, code in said if code))


ENDING = re.compile(r"\.(?:wav|flac|mid|json)$", re.I)  # a recording is the same with its file's ending or without
NAMED = ("set", "name", "from s", "to s", "wrong or doubtful", "why")  # a blacklist's columns
PLAYS = ("set", "name", "from s", "to s", "from frame", "to frame")  # a plays table's after its first, the loop or the take


def number(x: str) -> float | None:
    """a table's number, None for a `-`"""
    if x == "-":
        return None
    if not (v := float(x)) >= 0:
        raise ValueError(f"{x} is under 0")
    return v


def table(path: str, columns: tuple) -> list[tuple]:
    """a table's rows, each its line's number and its cells by the names its first line gives them, a line that begins with
    `#` a comment; one that is not there, cannot be read or lacks a column or a cell stops: nothing passes by it"""
    try:
        with open(path, encoding="utf-8") as f:
            rows = [(n, x.split("\t")) for n, x in enumerate(f.read().split("\n"), 1) if x.strip() and x[0] != "#"]
    except (OSError, UnicodeDecodeError) as e:
        raise SystemExit(f"{path}: unread, so nothing passes by it: {e}")
    head = rows[0][1] if rows else []
    if lacks := [k for k in columns if k not in head]:
        raise SystemExit(f"{path}: unread, so nothing passes by it: its first line names no {', no '.join(lacks)}")
    if short := [n for n, x in rows if len(x) != len(head)]:
        raise SystemExit(f"{path}: line {short[0]}: unread, so nothing passes by it: not the {len(head)} cells of its first line")
    return [(n, [x[head.index(k)] for k in columns]) for n, x in rows[1:]]


class Blacklist:
    """the recordings a list names as known to be wrong or doubtful, a row each, whole or some seconds of one, set beside
    what a corpus or a list of takes says it plays in a table of its own: by a set and a name on both sides, a name of the
    list that ends in `*` every one that begins so. Nothing is followed from a label or a file"""

    def __init__(self, path: str):
        self.rows: dict[tuple, list] = {}  # by set and name
        self.starts: dict[tuple, list] = {}  # by set and what a name begins with
        self.known: dict[tuple, list] = {}
        self.none: set[str] = set()  # the sets something plays that the list has no row of
        rows = table(path, NAMED)
        for n, (s, name, a, z, kind, why) in rows:
            a, z = self.span(path, n, a, z)
            if not (s and name.rstrip("*") and why):
                raise SystemExit(f"{path}: line {n}: unread, so nothing passes by it: no set, name or reason")
            into, key = (self.starts, name[:-1]) if name[-1] == "*" else (self.rows, ENDING.sub("", name))
            into.setdefault((s, key), []).append((s, name, a, z, kind, why))
        if not rows:
            raise SystemExit(f"{path}: names no recording, so it is no blacklist")
        self.named, self.sets = len(rows), {s for s, _ in (*self.rows, *self.starts)}

    @staticmethod
    def span(path: str, n: int, a: str, z: str) -> tuple:
        """two cells of line n, from and to, or None for both; else the table stops"""
        try:
            a, z = number(a), number(z)
            if (a is None) != (z is None) or a is not None and a >= z:
                raise ValueError(f"from {a} to {z}")
        except ValueError as e:
            raise SystemExit(f"{path}: line {n}: unread, so nothing passes by it: {e}")
        return a, z

    def met(self, s: str, name: str) -> list:
        """the rows of a set's recording"""
        name = ENDING.sub("", name)
        self.none |= {s} - self.sets - {"-"}
        if (s, name) not in self.known:
            self.known[s, name] = self.rows.get((s, name), []) + [r for k in range(1, len(name) + 1) for r in self.starts.get((s, name[:k]), ())]
        return self.known[s, name]

    def plays(self, path: str, of: str) -> dict:
        """a plays table by its first column, of: what each loop or take plays, a row a recording, `-` its set and name for
        one that plays none"""
        out = {}
        for n, (x, s, name, a, z, lo, hi) in table(path, (of, *PLAYS)):
            if not (x and s and name) or (s == "-") != (name == "-"):
                raise SystemExit(f"{path}: line {n}: unread, so nothing passes by it: no {of}, set or name")
            out.setdefault(x, []).append((s, name, *self.span(path, n, a, z), *self.span(path, n, lo, hi)))
        return out

    def corpus(self, d: str, blank: dict) -> list[str]:
        """what a corpus's loops play that the list names, each but those on its skip.txt: whole, or in seconds that fall on
        frames blank, the stretches its unasked.tsv names, does not cover; and each loop its plays.tsv says nothing of"""
        with open(os.path.join(d, "corpus.json")) as f:
            loops = json.load(f)["loops"]
        at, out, skip = os.path.join(d, "skip.txt"), [], set()
        if os.path.exists(at):
            with open(at) as f:
                skip = set(f.read().split())
        plays = self.plays(os.path.join(d, "plays.tsv"), "loop")
        if strange := sorted(plays.keys() - {f"loop_{i:03d}" for i in range(loops)}):
            out.append(f"{d}: {strange[0]}: unread: its plays.tsv names it, and it is no loop of the corpus")
        for loop in (x for i in range(loops) if (x := f"loop_{i:03d}") not in skip):
            if loop not in plays:
                out.append(f"{d}: {loop}: unread: no row of its plays.tsv says what it plays")
            for s, name, a, z, lo, hi in plays.get(loop, ()):
                for r in self.met(s, name):
                    if a is not None and r[2] is not None:
                        if lo is None:
                            with open(os.path.join(d, loop + ".json")) as g:
                                lo, hi = 0, json.load(g)["frames"]
                        x, y = (lo + (t - a) * (hi - lo) / (z - a) for t in r[2:4])  # its seconds as the loop's frames
                        if x >= hi - 1 or y <= lo + 1:  # a frame at a stretch's edge is none
                            continue
                        x, y = max(x, lo), min(y, hi)
                        x, y = min(x + 1, (x + y) / 2), max(y - 1, (x + y) / 2)
                        if all(any(u <= t < v for u, v in blank.get(loop, ())) for t in range(math.floor(x), max(math.ceil(y), math.floor(x) + 1))):
                            continue
                    out.append(self.said(f"{d}: {loop}", r))
        return out

    def listed(self, path: str) -> list[str]:
        """what a list's takes play that the list names, at any second, since a take may be laid at any; and each take the
        table beside it, its own name before `.plays.tsv`, says nothing of"""
        plays, out = self.plays(os.path.splitext(path)[0] + ".plays.tsv", "take"), []
        with open(path) as f:
            wavs = dict.fromkeys(line.rstrip("\n").split("\t")[0] for line in f if line.strip())
        for wav in wavs:
            if wav not in plays:
                out.append(f"{path}: {wav}: unread: no row of the table beside it says what it plays")
            out += [self.said(f"{path}: {wav}", r) for s, name, a, z, *_ in plays.get(wav, ()) for r in self.met(s, name)
                    if r[2] is None or a is None or r[2] < z - FRAME and r[3] > a + FRAME]
        return out

    @staticmethod
    def said(where: str, r: tuple) -> str:
        return f"{where} plays {r[0]} {r[1]}{'' if r[2] is None else f', {r[2]:g} to {r[3]:g} s of it'}, {r[4]}: {r[5]}"


def clean(blacklist: str, corpora: dict, lists=()) -> None:
    """stops before anything else is read where a corpus, given with the stretches it asks nothing of, or a list of takes
    plays what the blacklist names, or does not say what it plays; without a blacklist says that none was asked"""
    if not blacklist:
        print("no blacklist asked: none is given (--blacklist)", flush=True)
        return
    b = Blacklist(blacklist)
    out = [x for d, blank in corpora.items() for x in b.corpus(d, blank())] + [x for p in lists for x in b.listed(p)]
    if out := list(dict.fromkeys(out)):
        more = f"\nand {len(out) - 20} more" if len(out) > 20 else ""
        raise SystemExit(f"refused by {blacklist}:\n" + "\n".join(out[:20]) + more)
    print(f"{blacklist}: {b.named} rows, and none is met in {len(corpora) + len(lists)} corpora or lists" +
          (f"; it has no row of {', '.join(sorted(b.none))}" if b.none else ""), flush=True)


def takes(path: str | None) -> list[Take]:
    """a list's takes, a line `wav<TAB>label[<TAB>set|who|take...]`, who a singer whose takes a voice part strings"""
    if not path:
        return []
    with open(path) as f:
        return [Take(*line.rstrip("\n").split("\t")[:3]) for line in f if line.strip()]


def sounded(guitars: list[Take], specs: list[str] | None) -> list[str]:
    """each guitar take given its other recordings, `<name>=<list>` a sound, its list's lines the guitar's in order, a
    take refused unless its label holds the guitar take's frames, notes and beats; the sounds' letters"""
    notes = lambda lab: sorted((e["frame"], e["end"], e["midi"]) for e in lab["events"] if e["drum"] < 0 and e.get("midi", 0) > 0)
    same = lambda a, b: (a["frames"], notes(a), a.get("beats"), a.get("downbeats")) == (b["frames"], notes(b), b.get("beats"), b.get("downbeats"))
    letters = []
    for spec in specs or []:
        name, _, path = spec.partition("=")
        if name not in SOUNDS or not path:
            raise SystemExit(f"--sound {spec}: want <name>=<list>, a name of {', '.join(SOUNDS)}")
        other = takes(path)
        if len(other) != len(guitars):
            raise SystemExit(f"{path}: {len(other)} takes, want the guitar's {len(guitars)}, line by line")
        for g, t in zip(guitars, other):
            if not same(g.lab, t.lab):
                raise SystemExit(f"{path}: {t.wav} is not {g.wav}: its label's frames, notes or beats are another's")
            t.sound, g.sounds[SOUNDS[name]] = name, t
        letters.append(SOUNDS[name])
    return letters


def heard(d: "Draw", s: str, p: str = "g") -> "Draw":
    """the draw with its guitar, or the guitar p of two, heard as its sound s, on the same cut at the same level"""
    out = Draw(d.name, d.frames, d.timed, d.spread, d.under)
    out.parts, out.levels = dict(d.parts), d.levels
    out.parts[p] = [(t.sounds[s], *rest) for t, *rest in d.parts[p]]
    return out


def brought_beats(lab: dict, by: float) -> dict:
    """a label's beats and bar lines with its take run `by` times as long"""
    return {key: [round(x * by) for x in lab[key]] for key in ("beats", "downbeats") if key in lab}


def grid(lab: dict):
    """a label's beats and bar lines in frames, its frames a beat by least squares and its beats a bar, or None for
    too few to tell"""
    b, d = np.array(lab.get("beats", []), float), np.array(lab.get("downbeats", []), float)
    if len(b) < 8 or len(d) < 3:
        return None
    period = np.polyfit(np.arange(len(b)), b, 1)[0]
    return b, d, period, int(round(np.median(np.diff(d)) / period))


def places(gg, g_frames: int, kg, k_frames: int, shortest: int) -> list[int]:
    """the guitar's frames a kit take's first frame can fall on, downbeat on downbeat, by the two's grids: none where
    their tempos or meters are apart; of the places that keep every beat and bar line within TOL over a shortest cut,
    those that last most"""
    if gg is None or kg is None or abs(kg[2] / gg[2] - 1) > AGREE or gg[3] != kg[3]:
        return []
    off = np.unique((gg[1][:, None] - kg[1][None, :]).astype(int))
    lasts = np.minimum(g_frames, off + k_frames) - np.maximum(0, off)
    off, lasts = off[lasts >= shortest], lasts[lasts >= shortest]
    for of_kit, of_guitar in ((kg[1], np.sort(gg[1])), (kg[0], np.sort(gg[0]))):  # the bar lines first, being fewer
        x = off[:, None] + of_kit[None, :]
        at = np.searchsorted(of_guitar, x)
        apart = np.minimum(np.abs(x - of_guitar[np.maximum(at - 1, 0)]), np.abs(x - of_guitar[np.minimum(at, len(of_guitar) - 1)]))
        both = (x >= np.maximum(0, off)[:, None]) & (x < np.minimum(g_frames, off + k_frames)[:, None])
        keep = ~(both & (apart > TOL)).any(1)
        off, lasts = off[keep], lasts[keep]
    return off[lasts == lasts.max()].tolist() if len(off) else []


def laid(g: Take, k: Take, shortest: int, rng: random.Random) -> int | None:
    """the guitar's frame a kit take's first frame falls on, laid downbeat on downbeat, or None where it has no place
    (places); of its places one drawn, moved up to TOL frames to where its beats lie nearest the guitar's: beats rounded
    to frames give places a frame apart"""
    gg, kg = g.grid(), k.grid()
    at = places(gg, g.frames, kg, k.frames, shortest)
    if not at:
        return None

    def rides(off: int) -> float | None:
        """the kit's beats less the guitar's nearest, their mean with the kit laid at off, or None where that is no place"""
        lo, hi = max(0, off), min(g.frames, off + k.frames)
        apart = [x[(x >= lo) & (x < hi), None] - y[None, :] for x, y in ((kg[0] + off, gg[0]), (kg[1] + off, gg[1]))]
        apart = [a[np.arange(len(a)), np.abs(a).argmin(1)] for a in apart]
        if hi - lo < shortest or any(len(a) and np.abs(a).max() > TOL for a in apart):
            return None
        return float(apart[0].mean()) if len(apart[0]) else 0.0

    off = rng.choice(at)
    near = {o: rides(o) for o in range(off - TOL, off + TOL + 1)}
    return min((o for o in near if near[o] is not None), key=lambda o: abs(near[o]))


def fits(g: Take, kits: list[Take], shortest: int, bring: float) -> tuple[list[Take], list[tuple[Take, float]]]:
    """the kits laid() places under a guitar take as recorded, and of the others those of its meter, no further than
    `bring` from its tempo, that laid() places once brought to it, each with the share its length is multiplied by"""
    asis, moved, gg = [], [], g.grid()
    for k in kits if gg else []:
        kg = k.grid()
        if kg is None or kg[3] != gg[3]:
            continue
        by = round(gg[2] / kg[2], 6)
        if places(gg, g.frames, kg, k.frames, shortest):
            asis.append(k)
        elif by != 1 and abs(by - 1) <= bring and places(gg, g.frames, grid(brought_beats(k.lab, by)), int(k.frames * by), shortest):
            moved.append((k, by))
    return asis, moved


class Draw:
    """takes laid on a cut of frames: each part's segments (take, its first frame, the cut's frame it starts at,
    frames) and its level in dB over equal sounding loudness, a part by its letter, a second of a kind numbered (named)"""

    def __init__(self, name: str, frames: int, timed: bool, spread: float, under: float):
        self.name, self.frames, self.timed, self.spread, self.under = name, frames, timed, spread, under
        self.parts: dict[str, list] = {}
        self.levels: dict[str, float] = {}


def strung(takes: list[Take], at: int, n: int, rng: random.Random) -> list:
    """one singer's takes one after another on a cut of n frames, the first from frame at, a rest between two"""
    segs = []
    for t in takes:
        if (n - at) * FRAME < LEAST:
            break
        if t.frames * FRAME < LEAST:
            continue
        m = min(t.frames, n - at)
        segs.append((t, 0, at, m))
        at += t.frames + round(rng.uniform(*GAP) / FRAME)
    if not segs:
        raise ValueError(f"{takes[0].wav}: no singer's take fits")
    return segs


def draw(name: str, rng: random.Random, g: Take | None, k: Take | None, voice: list[Take], spread: float, under: float,
         shortest: float, longest: float, piano: Take | None = None, others: dict | None = None) -> Draw:
    """a draw of the takes given, a part given none left out, each but the singer's a window of its take over the whole
    cut, begun where nothing of its take still sounds (Take.starts): the cut within the guitar's take, else the piano's,
    else the kit's, and no longer than a take laid free, a take under the shortest cut refused; a piano laid free beside a
    guitar; the kit under the guitar in time where laid finds a place, on a frame where neither still sounds or the draw
    refused, else free; then the singer's takes one after another from near the start, each singer's own where the takes
    are of several; another player (others, by part) laid free; every level drawn again while a part but a kit lies `under`
    dB or more under the loudest, as stated to two decimals"""
    lo_n, hi_n = round(shortest / FRAME), round(longest / FRAME)
    off = laid(g, k, lo_n, rng) if g and k else None
    base = g or piano or k
    lo, hi = (max(0, off), min(g.frames, off + k.frames)) if off is not None else (0, base.frames if base else hi_n)
    free = ([k] if k and k is not base and off is None else []) + ([piano] if piano and piano is not base else []) + list((others or {}).values())
    held = ([(hi - lo, base)] if base else []) + [(t.frames, t) for t in free]  # what the cut lies within or a take covers
    most = min([hi_n] + [m for m, _ in held])
    if most < lo_n:
        m, t = min(held, key=lambda mt: mt[0])
        raise ValueError(f"{t.wav}: {m * FRAME:.1f} s, under a cut's {shortest:g}")
    n = rng.randint(lo_n, most)
    if off is not None:
        at = np.intersect1d(g.starts(lo, hi - n), k.starts(lo - off, hi - n - off) + off)
        if not len(at):
            raise Sounding(f"{g.wav} over {k.wav} in time: no frame from {lo} to {hi - n} where neither still sounds")
        a = int(at[rng.randrange(len(at))])
    else:
        a = base.start(hi - n, rng) if base else rng.randint(lo, hi - n)
    d = Draw(name, n, off is not None, spread, under)
    if g:
        d.parts["g"] = [(g, a, 0, n)]
    if piano and base is piano:
        d.parts["n"] = [(piano, a, 0, n)]
    elif piano:
        d.parts["n"] = [(piano, piano.start(piano.frames - n, rng), 0, n)]
    if k and off is not None:
        d.parts["k"] = [(k, a - off, 0, n)]
    elif k and (g or piano):
        d.parts["k"] = [(k, k.start(k.frames - n, rng), 0, n)]
    elif k:
        d.parts["k"] = [(k, a, 0, n)]
    for p, t in (others or {}).items():
        d.parts[p] = [(t, t.start(t.frames - n, rng), 0, n)]
    at = round(rng.uniform(*FIRST) / FRAME)  # drawn where nobody sings too: a seed's levels come after it
    for i, singer in enumerate(dict.fromkeys(t.singer for t in voice)):
        at = round(rng.uniform(*FIRST) / FRAME) if i else at
        d.parts[f"v{i + 1}" if i else "v"] = strung([t for t in voice if t.singer == singer], at, n, rng)
    while True:
        d.levels = {p: rng.uniform(-spread, spread) for p in d.parts}
        said = {p: round(v, 2) for p, v in d.levels.items()}
        if under <= 0 or all(round(max(said.values()) - v, 2) < under for p, v in said.items() if p != "k"):
            return d


def absent(d: Draw, combo: str) -> str | None:
    """the first part of a mix, or player where its takes' labels name who plays each note (an event's voice), that does
    not play throughout the cut, and how: no note in it, its first over EDGE s in, its last ended over EDGE s before the
    end, or a rest over REST s; None where every one does"""
    who = lambda e: str(e.get("voice") or "")
    for p in named(combo):
        by = {who(e): [] for t, *_ in d.parts[p] for e in t.lab.get("events", [])} or {"": []}
        for e in events(d, [p])[0]:
            by[who(e)].append((e["frame"], max(e.get("end", 0), e["frame"] + 1)))
        for player, notes in by.items():
            name = " ".join(filter(None, (PARTS[p[0]], p[1:], player)))
            if not notes:
                return f"{name}: no note"
            notes.sort()
            reach, rest = notes[0][1], 0
            for a, z in notes[1:]:
                rest, reach = max(rest, a - reach), max(reach, z)
            for what, frames, bound in (("enters", notes[0][0], EDGE), ("stops", d.frames - reach, EDGE), ("rests", rest, REST)):
                if frames * FRAME > bound:
                    return f"{name} {what} {frames * FRAME:.1f} s"
    return None


def loudness(x: np.ndarray) -> float:
    """dB of the mean power over the blocks of 2048 samples within 30 dB of the loudest: the level while it sounds"""
    p = (x[: len(x) // 2048 * 2048].reshape(-1, 2048) ** 2).mean(1)
    return 10 * math.log10(p[p >= p.max() * 1e-3].mean()) if len(p) and p.max() > 0 else 0.0


def sound(d: Draw) -> dict[str, np.ndarray]:
    """each part's samples on the cut at its level"""
    out = {}
    for p, segs in d.parts.items():
        x = np.zeros(d.frames * HOP)
        for t, src, at, n in segs:
            y = t.audio(src, n)
            x[at * HOP:at * HOP + len(y)] += y
        out[p] = x * 10 ** ((d.levels[p] - loudness(x)) / 20)
    return out


def events(d: Draw, parts: list[str]) -> tuple[list, list]:
    """the events of a recording of the parts given, each segment's moved onto the cut and named by its part (instr), a
    second of a kind's numbered beside it (nth), those it does not start in left out, and the hits its labels leave out moved
    alike"""
    ev, left = [], []
    for p in parts:
        for t, src, at, n in d.parts.get(p, []):
            for key, out in (("events", ev), ("left", left)):
                for e in t.lab.get(key, []):
                    if src <= e["frame"] < src + n:
                        e = dict(e, frame=e["frame"] - src + at, **({"instr": PARTS[p[0]]} if key == "events" else {}), **({"nth": int(p[1:])} if p[1:] else {}))
                        if t.lab.get("placed") and e.get("drum", -1) < 0 and e.get("midi", 0) > 0:
                            e.setdefault("placed", True)  # as its take's starts are, unless its take says it was struck; the other takes' stand where they were struck
                        if "end" in e:
                            e["end"] += at - src
                        out.append(e)
    ev.sort(key=lambda e: (e["frame"], e.get("midi", 0)))
    return ev, left


def bars(d: Draw, combo: str) -> tuple[list, list]:
    """a recording's beats and bar lines: the guitar's where it plays, else the kit's, none where both play laid free, two
    guitars do or a piano plays, its label holding none"""
    p = "g" if "g" in combo else "k"
    if "n" in combo or combo.count(p) != 1 or p not in d.parts or ("g" in combo and "k" in combo and not d.timed):
        return [], []
    (t, src, at, n), = d.parts[p]
    moved = lambda xs: [x - src + at for x in xs if src <= x < src + n]
    return moved(t.lab.get("beats", [])), moved(t.lab.get("downbeats", []))


def label(d: Draw, combo: str, scale: float) -> dict:
    """a recording's label as a corpus loop's, and what made it: each part's level and its takes, where each lies"""
    parts = named(combo)
    ev, left = events(d, parts)
    lab = {"bpm": 0, "root": 0, "scale": 0, "bars": 0, "frames": d.frames, "tuning": 0, "events": ev}
    if left:
        lab["left"] = left
    b, db = bars(d, combo)
    if b:
        lab["beats"], lab["downbeats"] = b, db
    heard_as = lambda p: {"sound": d.parts[p][0][0].sound} if d.parts[p][0][0].sound else {}  # a guitar heard as another of its recordings
    lab["mix"] = {"draw": d.name, "laid": "time" if d.timed else "free", "spread": d.spread, "under": d.under, "gain": round(20 * math.log10(scale), 2),
                  "parts": [{"part": PARTS[p[0]], **heard_as(p), "level": round(d.levels[p], 2),
                             "takes": [{"wav": t.wav, "label": t.label, "from": s, "at": a, "frames": n, **{k: t.lab[k] for k in DRAWN if k in t.lab},
                                        **({"brought": t.by} if t.by != 1 else {})}
                                       for t, s, a, n in d.parts[p]]} for p in parts]}
    return lab


def write_wav(path: str, x: np.ndarray) -> None:
    with wave.open(path, "wb") as w:
        w.setnchannels(1), w.setsampwidth(2), w.setframerate(RATE)
        w.writeframes((np.clip(x, -1, 1) * 32767).round().astype("<i2").tobytes())


def lists(args) -> None:
    """a truth list of held-out takes: a draw a guitar take, else a piano take, each used once, a guitar's beside a piano's
    where both are given, under the guitar the least used kit that fits (fits), as recorded before brought, whose cut can
    begin where neither still sounds, else the least used of the others laid free, and a singer's takes in turn, each
    used once; a take a list named apart holds left out"""
    if not args.guitar and not args.piano:
        raise SystemExit("a list draws a guitar's takes or a piano's: --guitar, --piano or both")
    rng = random.Random(args.seed)
    apart = set()
    for f in args.apart or []:
        with open(f) as fh:
            apart |= {line.split("\t")[2] for line in fh if line.strip()}
    shortest = round(args.shortest / FRAME)
    pools = [takes(f) for f in (args.guitar, args.kit, args.voice, args.piano)]
    letters = sounded(pools[0], args.sound)
    left = sum(1 for pool in pools for t in pool if t.wav in apart)
    guitars, kits, voices, pianos = [[t for t in pool if t.wav not in apart and (t.frames >= shortest or pool is pools[2])] for pool in pools]
    rng.shuffle(guitars), rng.shuffle(kits)
    singers = {}
    for t in voices:
        singers.setdefault(t.singer, []).append(t)
    order = sorted(singers)
    rng.shuffle(order)
    for v in order:
        rng.shuffle(singers[v])
    rng.shuffle(pianos)
    used = {k.wav: 0 for k in kits}
    os.makedirs(f"{args.out}/{args.name}")
    rows, kept, passed = [], [], 0
    leads = list(zip(guitars, pianos)) if guitars and pianos else [(g, None) for g in guitars] or [(None, p) for p in pianos]
    for i, (g, piano) in enumerate(leads[:args.draws or None]):
        pick = sorted(kits, key=lambda k: used[k.wav])  # the least used first, a list's kits laid again only when all are
        asis, moved = fits(g, pick, shortest, args.bring) if g else ([], [])
        fit = {k.wav for k in asis} | {k.wav for k, _ in moved}
        tag = f"{args.name[0]}{i:02d}"
        voice = next((singers[v] for v in order[i % len(order):] + order if singers[v]), []) if order else []
        if voices and not voice:
            raise SystemExit(f"no singer's take left for draw {tag}")
        for k in itertools.chain(asis, (k.brought(by) for k, by in moved), itertools.islice((k for k in pick if k.wav not in fit), 1)):
            try:
                d = draw(tag, rng, g, k, voice, args.spread, args.under, args.shortest, args.longest, piano)
                break
            except Sounding as e:
                passed, why = passed + 1, e
        else:
            raise SystemExit(f"draw {tag}: {why}")
        used[k.wav] += 1
        for t, *_ in d.parts.get("v", []):
            voice.remove(t)
        # the draw heard with its guitar's own recording and with each sound in its place, and each recording: its name,
        # what it is heard with and its parts
        drawn = {"g": d} | {s: heard(d, s) for s in letters}
        combos = [c for c in COMBOS if all(p in d.parts for p in c)]
        heards = [(c, "g", c) for c in combos] + [(c.replace("g", s), s, c) for s in letters for c in combos if "g" in c]
        sounds = {s: sound(h) for s, h in drawn.items()}
        scale = 0.9 / max(np.abs(sum(sounds[s][p] for p in c)).max() for _, s, c in heards)
        how, at = "time" if d.timed else "free", os.path.abspath(f"{args.out}/{args.name}/{tag}")
        for name, s, c in heards:
            write_wav(f"{at}-{name}.wav", sum(sounds[s][p] for p in c) * scale)
            with open(f"{at}-{name}.json", "w") as f:
                json.dump(label(drawn[s], c, scale), f)
            rows.append(f"{at}-{name}.wav\t{at}-{name}.json\t{name}|{tag}|{how}\ttimed pieces")
        rows += [f"{at}-{mix.replace('g', s)}.wav\t{at}-{part.replace('g', s)}.json\t{mix.replace('g', s)}:{part.replace('g', s)}|{tag}|{how}\ttimed pieces"
                 for s in ["g"] + letters for mix, part in SCORED if all(p in d.parts for p in mix) and (s == "g" or "g" in mix)]
        kept += [f"{tag}\t{PARTS[p]}\t{t.wav}\t{t.label}" for p, segs in d.parts.items() for t, *_ in segs]
        kept += [f"{tag}\t{PARTS['g']} {t.sounds[s].sound}\t{t.sounds[s].wav}\t{t.sounds[s].label}" for s in letters for t, *_ in d.parts["g"]]
    for file, lines in (("list.tsv", rows), ("takes.tsv", kept)):
        with open(f"{args.out}/{args.name}/{file}", "w") as f:
            f.write("\n".join(lines) + "\n")
    draws = len({row.split("\t")[2].split("|")[1] for row in rows})
    print(f"{args.name}: {draws} draws, {len({row.split(chr(9))[0] for row in rows})} recordings, {sum(1 for r in rows if r.split(chr(9))[2].startswith('gk|') and '|time' in r)} "
          f"guitars with a kit laid in time, {sum(1 for _, p in leads[:draws] if p)} pianos, {len({k for k, n in used.items() if n})} kits, {len(kept)} takes; "
          f"{left} take(s) of a list apart left out; {passed} draw(s) refused where a guitar and a kit in time still sound wherever "
          f"their cut could begin, drawn with another kit")


def struck(notes: list) -> list:
    """a mix's notes by start, each with the ticks it is struck after its frame: one for each note of its part and key
    struck on that frame before it, so `corpus from` tells two such notes' pitch tracks apart by their starts"""
    seen, out = {}, []
    for p, e in sorted(notes, key=lambda pe: pe[1]["frame"]):
        k = (p, e["frame"], e["midi"])
        out.append((p, e, seen.get(k, 0)))
        seen[k] = seen.get(k, 0) + 1
    return out


def midi(notes: list, hits: list) -> bytes:
    """a type 0 file at 120 bpm, 960 ticks a second: each note on its part's channel and program, or where its key still
    sounds there on a spare channel of that program, so a note under another of its key keeps both ends, and each hit on
    the drum channel at its key"""
    tick = lambda frame: round(frame * FRAME * 960)
    msgs = [[0, 0, bytes([0xC0 | ch, prog])] for ch, prog in sorted({PROGRAMS[p] for p, _ in notes})]
    chans = {p: [PROGRAMS[p][0]] for p, _ in notes}  # a part's channels, its own first
    spare = iter([c for c in SPARE if c not in {PROGRAMS[p][0] for p in chans}])
    held = {}  # a channel's key: its last note's off
    for p, e, lag in struck(notes):
        on, key = tick(e["frame"]) + lag, e["midi"]
        ch = next((c for c in chans[p] if held.get((c, key), 0) <= on), None)
        if ch is None:
            chans[p].append(ch := next(spare))
            msgs.append([0, 0, bytes([0xC0 | ch, PROGRAMS[p][1]])])
        msgs += [[on, 1, bytes([0x90 | ch, key, 100])], [max(tick(e["end"]), on + 1), 0, bytes([0x80 | ch, key, 0])]]
        held[(ch, key)] = msgs[-1][0]
    for e in hits:
        key = e.get("key") or (LINE_KEYS[e["drum"]] if e["drum"] >= 0 else 0)
        if key:
            msgs += [[tick(e["frame"]), 1, bytes([0x99, key, 100])], [tick(e["frame"]) + 10, 0, bytes([0x89, key, 0])]]
    body, now = bytearray(b"\x00\xff\x51\x03\x07\xa1\x20"), 0  # 500,000 microseconds a quarter note
    for t, _, m, *_ in sorted(msgs, key=lambda x: (x[0], x[1])):
        delta, now = t - now, t
        v = [delta & 0x7F]
        while delta > 0x7F:
            delta >>= 7
            v.insert(0, 0x80 | delta & 0x7F)
        body += bytes(v) + m
    body += b"\x00\xff\x2f\x00"
    return b"MThd" + bytes([0, 0, 0, 6, 0, 0, 0, 1, 1, 224]) + b"MTrk" + len(body).to_bytes(4, "big") + bytes(body)


def jams(beats: tuple[list, list], notes: list) -> dict:
    """a JAMS file of a mix's beats, and of its notes' pitch where their labels place it over their own frames: a part's
    notes dealt to tracks that hold one at a time, each track's note_midi and pitch_contour named alike, as `corpus from`
    reads a guitar's strings, so each note's cents come back as its label gave them"""
    ann = []
    b, d = beats
    if b:
        last, pos = 1, []
        for x in b:  # a beat before the first bar line is no downbeat
            last = 1 if x in d else last + 1
            pos.append(last)
        ann.append({"namespace": "beat_position", "annotation_metadata": {"data_source": "beats"},
                    "data": [{"time": x * FRAME, "duration": 0.0, "value": {"position": p}, "confidence": None} for x, p in zip(b, pos)]})
    tracks = []  # [part, the frame its last note ends, its notes and their lags]
    for p, e, lag in struck(notes):
        if any(c is not None for c in e.get("cents") or []):
            tr = next((tr for tr in tracks if tr[0] == p and tr[1] <= e["frame"]), None)
            if tr is None:
                tracks.append(tr := [p, 0, []])
            tr[1], tr[2] = max(e["end"], e["frame"] + 1), tr[2] + [(e, lag / 960)]
    for k, (_, _, ns) in enumerate(tracks):
        meta = {"data_source": f"track{k}"}
        ann.append({"namespace": "note_midi", "annotation_metadata": meta,
                    "data": [{"time": e["frame"] * FRAME + lag, "duration": (e["end"] - e["frame"]) * FRAME - lag, "value": e["midi"], "confidence": None}
                             for e, lag in ns]})
        ann.append({"namespace": "pitch_contour", "annotation_metadata": meta,
                    "data": [{"time": (e["frame"] + i) * FRAME, "duration": 0.0, "value": {"frequency": 440 * 2 ** ((e["midi"] + c / 100 - 69) / 12), "voiced": True},
                              "confidence": None} for e, _ in ns for i, c in enumerate(e["cents"][:max(e["end"] - e["frame"], 1)]) if c is not None]})
    return {"annotations": ann}


def marked(path: str, own: dict) -> None:
    """a corpus loop's label with each note's cents and whether its start is placed as its own take's label says, from the
    mix's own: stapes finds a note's pitch track by its key and start alone, another player's where two hold the key, and
    a mix is placed where one of its takes is; the notes matched by frame and key, two of one by their end and family
    too, all or an error"""
    with open(path) as f:
        lab = json.load(f)
    pitched = lambda e: e["drum"] < 0 and e.get("midi", 0) > 0
    want = {}
    for e in filter(pitched, own["events"]):
        want.setdefault((e["frame"], e["midi"]), []).append(e)
    for e in filter(pitched, lab["events"]):
        got = want.get((e["frame"], e["midi"]))
        if not got:
            raise SystemExit(f"{path}: a note at frame {e['frame']}, key {e['midi']}, is none of the mix's own")
        mine = got.pop(next((i for i, o in enumerate(got) if (o["end"], o.get("family")) == (e["end"], e.get("family"))), 0))
        if mine.get("cents"):
            e["cents"] = mine["cents"][:max(e["end"] - e["frame"], 1)]
        else:
            e.pop("cents", None)
        e["placed"] = bool(mine.get("placed"))
    with open(path, "w") as f:
        f.write(json.dumps(lab))  # json.dump writes the same text a piece at a time, several times slower


CSV_HEAD = "audio_filename,midi_filename,family,velocity,starts,beats,pitch"


def corpus(args) -> None:
    """mixes of training takes through `corpus <dir> from`, a batch at a time: a mix's draw is its own, from the seed
    and its number, so a run stopped goes on where it stopped; a guitar's kit is drawn among those that fit it (fits), as
    recorded before brought, the next of them laid where one in time still sounds wherever the cut could begin; a mix is
    drawn again from the same streams while none of them can begin or a part does not play throughout its cut, refused
    after TRIES, every draw refused counted; each mix's MIDI, JAMS and label stay for a later `labels`, and each loop's
    label marks which of its notes' starts are placed"""
    pools = {p: takes(getattr(args, PARTS[p])) for p in PARTS}
    letters = sounded(pools["g"], args.sound)
    long = {p: [t for t in pools[p] if t.frames * FRAME >= args.shortest] for p in PARTS if p != "v"}  # a take that covers a cut
    for p in (p for p in long if len(long[p]) < len(pools[p])):
        print(f"{PARTS[p]}: {len(pools[p]) - len(long[p])} of {len(pools[p])} takes under a cut's {args.shortest:g} s left out")
    combos = [c for c in args.combos.split(",") if all(pools[p] if p == "v" else long[p] for p in c)]
    singers = sorted({t.singer for t in pools["v"]})
    for c, p in ((c, p) for c in combos for p in PARTS if c.count(p) > 1):
        if p == "k":
            raise SystemExit(f"--combos {c}: a mix holds one kit")
        if (has := len(singers if p == "v" else {t.wav for t in long[p]})) < c.count(p):
            raise SystemExit(f"--combos {c}: {c.count(p)} of {PARTS[p]}, and its list holds {has} {'singer' if p == 'v' else 'recording'}(s)")
    work, state = os.path.join(args.dir, "mixes"), os.path.join(args.dir, "mixes.tsv")
    os.makedirs(work, exist_ok=True)
    done = sum(1 for _ in open(state)) if os.path.exists(state) else 0
    reach, again, refused, tries, sounding = None, 0, 0, 0, 0
    found: dict[Take, tuple] = {}  # a guitar take's kits that fit
    while args.mixes == 0 or done < args.mixes:
        batch = range(done, done + (args.batch if args.mixes == 0 else min(args.batch, args.mixes - done)))
        rows, made = [CSV_HEAD], []
        for i in batch:
            rng = random.Random(f"{args.seed}/{i}")
            c = rng.choice(combos)
            side = random.Random(f"{args.seed}/{i}/others")  # by a stream apart, so every other draw is as without them
            d, before = None, tries
            for tried in range(TRIES):
                pick = {p: rng.choice(long[p]) for p in "gnk" if p in c}
                others = {p: side.choice(long[p]) for p in OTHERS if p in c}
                singer = rng.choice(singers) if "v" in c else None
                voice = [t for t in pools["v"] if t.singer == singer]
                voice, g, kits = rng.sample(voice, min(8, len(voice))), pick.get("g"), [pick.get("k")]
                for p in (p for p in named(c) if p[1:] and p[0] != "v"):  # a second of a kind by the others' stream, another recording: a list can weigh a take by a line more
                    had = {t.wav for q, t in (*pick.items(), *others.items()) if q[0] == p[0]}
                    others[p] = side.choice([t for t in long[p[0]] if t.wav not in had])
                for s in side.sample([s for s in singers if s != singer], c.count("v") - 1) if c.count("v") > 1 else ():
                    of = [t for t in pools["v"] if t.singer == s]
                    voice += side.sample(of, min(8, len(of)))
                if g and kits[0]:  # its kit by a stream apart, so the mix's other takes are picked as under a kit laid free
                    if g not in found:
                        found[g] = fits(g, long["k"], round(args.shortest / FRAME), args.bring)
                    asis, moved = found[g]
                    apart = random.Random(f"{args.seed}/{i}/kit/{tried}")
                    if asis or moved:
                        kits = itertools.chain(apart.sample(asis, len(asis)), (k.brought(by) for k, by in apart.sample(moved, len(moved))))
                for k in kits:
                    try:
                        d = draw(f"mix_{i:06d}", rng, g, k, voice, args.spread, args.under, args.shortest, args.longest, pick.get("n"), others)
                    except ValueError as e:
                        why, tries, sounding = str(e), tries + 1, sounding + isinstance(e, Sounding)
                        if isinstance(e, Sounding):
                            continue
                    break
                if d is None:
                    continue
                why = absent(d, c)
                if why is None:
                    again += tries > before
                    break
                d, tries = None, tries + 1
            if d is None:
                print(f"mix {i}: {why}")
                refused += 1
                made.append((i, c, None, why))
                continue
            for p in [p for p in named(c) if p[0] == "g"] if letters else []:  # a guitar heard as its own recording or one of its sounds, by a stream apart
                s = random.Random(f"{args.seed}/{i}/sound{p[1:]}").choice(["g"] + letters)
                d = d if s == "g" else heard(d, s, p)
            x = sum(sound(d).values())
            write_wav(f"{work}/{d.name}.wav", x * 0.9 / max(np.abs(x).max(), 1e-9))
            ev, _ = events(d, named(c))
            notes = [(part(e), e) for e in ev if e["drum"] < 0 and e.get("midi", 0) > 0]
            with open(f"{work}/{d.name}.mid", "wb") as f:
                f.write(midi(notes, [e for e in ev if e["drum"] >= 0 or e.get("midi", 0) == 0]))
            j = jams(bars(d, c), notes)
            with open(f"{work}/{d.name}.jams", "w") as f:
                f.write(json.dumps(j))
            with open(f"{work}/{d.name}.json", "w") as f:  # its own label, which part each event is of, beside what stapes writes
                f.write(json.dumps(label(d, c, 1.0)))
            pitched = any(a["namespace"] == "pitch_contour" for a in j["annotations"])
            placed = [t for segs in d.parts.values() for t, *_ in segs if t.lab.get("placed")]
            for t in placed:  # a placed take's start is asked within its own corpus's reach, the widest of a corpus's takes
                with open(os.path.join(os.path.dirname(t.label), "corpus.json")) as f:
                    reach = max(reach or 0, json.load(f)["reach"])
            rows.append(f"{d.name}.wav,{d.name}.mid,,none,{'placed' if placed else ''},{d.name + '.jams' if bars(d, c)[0] else ''},{d.name + '.jams' if pitched else ''}")
            made.append((i, c, d, None))
        with open(f"{work}/batch.csv", "w") as f:
            f.write("\n".join(rows) + "\n")
        with open(f"{work}/batch.slab", "w") as f:
            f.write(f"corpus {os.path.abspath(args.dir)} from batch.csv{' codec' if args.codec else ''}\n")
        with tempfile.TemporaryDirectory() as bare:  # no model and no override of the bank, as pipeline.sh's corpus runs
            subprocess.run([args.stapes, "-headless", "-config-dir", bare, "-s", f"{work}/batch.slab"], check=True,
                           env=dict(os.environ, XDG_CONFIG_HOME=bare), stdin=subprocess.DEVNULL)
        mine = {f"{d.name}.wav": label(d, c, 1.0) for _, c, d, _ in made if d is not None}
        loops = 0
        if os.path.exists(os.path.join(args.dir, "corpus.json")):  # a stapes that writes no corpus leaves nothing to mark
            with open(os.path.join(args.dir, "corpus.json")) as f:
                loops = json.load(f)["loops"]
        for k in range(max(loops - 2 * len(made), 0), loops):  # the batch's own loops, found by the recording they name
            at = os.path.join(args.dir, f"loop_{k:03d}.json")
            if os.path.exists(at):
                with open(at) as f:
                    src = os.path.basename(json.load(f).get("source", ""))
                if src in mine:
                    marked(at, mine.pop(src))
        if mine and loops:
            raise SystemExit(f"no loop of {len(mine)} mix(es) of the batch: {', '.join(sorted(mine)[:3])}")
        if reach is not None:
            with open(os.path.join(args.dir, "corpus.json")) as f:
                m = json.load(f)
            with open(os.path.join(args.dir, "corpus.json"), "w") as f:
                json.dump(dict(m, reach=reach), f)
        with open(state, "a") as f:
            for i, c, d, why in made:
                f.write(f"{i}\t{c}\t" + (f"none\t{why}\n" if d is None else f"{'time' if d.timed else 'free'}\t{d.frames}\t" + "\t".join(
                    f"{PARTS[p[0]]} {d.levels[p]:+.2f} dB " + " ".join(f"{t.wav}{f'*{t.by:.6f}' if t.by != 1 else ''}@{s}>{a}+{n}" for t, s, a, n in segs)
                    for p, segs in d.parts.items()) + "\n"))
                if d is not None:
                    os.remove(f"{work}/{d.name}.wav")
        done = batch.stop
        print(f"{done} mixes in {args.dir}; {tries} draws refused, {sounding} of them where a take still sounds wherever its cut "
              f"could begin; {again} drawn again and {refused} refused by this run", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="verb", required=True)
    for verb, where in (("lists", "out"), ("corpus", "dir")):
        p = sub.add_parser(verb)
        p.add_argument(where)
        for k, s in PARTS.items():  # another player and a bass are a corpus's parts
            if verb == "corpus" or k not in OTHERS:
                p.add_argument(f"--{s}", required=verb == "lists" and s == "kit", help=f"{s} takes, a line `wav<TAB>label[...]`" + (", each note of the family its label gives" if k in OTHERS else ""))
        p.add_argument("--sound", action="append", help=f"<name>=<list>: the guitar takes' other recordings, line by line, a name of {', '.join(SOUNDS)}")
        p.add_argument("--blacklist", default="", help="a list of recordings known to be wrong or doubtful: a list of takes that plays one, or whose table (<list>.plays.tsv) does not say what each plays, stops the draw before anything is read")
        p.add_argument("--seed", type=int, default=1)
        p.add_argument("--spread", type=float, default=SPREAD, help="dB a part's level is drawn either side of equal loudness")
        p.add_argument("--under", type=float, default=UNDER, help="dB under the loudest part at which a part but a kit has the draw's levels drawn again, 0 for never")
        p.add_argument("--bring", type=float, default=BRING, help="a kit this share or less off its guitar's tempo is run slower or faster to it, after those that fit as recorded; 0 for none")
        p.add_argument("--shortest", type=float, default=SHORTEST)
        p.add_argument("--longest", type=float, default=LONGEST)
    sub.choices["lists"].add_argument("--name", required=True, help="the list's name, its folder under out and its draws' first letter")
    sub.choices["lists"].add_argument("--draws", type=int, default=0, help="draws, a recording a mix each; 0 for a guitar or a piano take each")
    sub.choices["lists"].add_argument("--apart", action="append", help="another list's takes.tsv, whose takes this one leaves out")
    sub.choices["corpus"].add_argument("--stapes", required=True, help="the stapes binary that writes the frames")
    sub.choices["corpus"].add_argument("--mixes", type=int, default=0, help="mixes in all, 0 for without end")
    sub.choices["corpus"].add_argument("--batch", type=int, default=50, help="mixes a corpus run writes")
    sub.choices["corpus"].add_argument("--combos", default="gk,gv,kv,gkv,nk,nv,nkv,gn,gnk,gnv,gnkv",
                                       help="the parts a mix holds, by commas, one drawn a mix; those with a part none of whose takes is --shortest or longer left out (a singer's: any take); a letter twice is two of a kind, gkvv two singers")
    sub.choices["corpus"].add_argument("--codec", action="store_true", help="a third of the mixes through a lossy codec and back")
    args = ap.parse_args()
    given = [p for p in dict.fromkeys([getattr(args, s, None) for s in PARTS.values()] + [x.partition("=")[2] for x in args.sound or ()]) if p]
    clean(args.blacklist, {}, given)
    refused(given)
    lists(args) if args.verb == "lists" else corpus(args)


if __name__ == "__main__":
    main()
