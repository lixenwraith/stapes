"""Where the rip stands: the read-back's logs as one table. A mixes list's reading (mixes.py's lists, a recording a
condition) comes first, every figure with its interval and the recordings it is over; then a list read by kind of sound,
a kind a block and a set a row. What fell under a row against the base named is said first, on the mixes only where it
is over twice its interval; a table with nothing to set beside says nothing of it.

    python3 table.py [--list mixes.tsv] [--base name|log] [name=]log...
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import wave

import numpy as np

import mixes

# a column, and how a condition's line of a reading (`tune 2 0 truth`, which searches nothing) gives its figure, the one before
READINGS = (
    ("notes", r"F1 ([0-9.]+) before"),
    ("ends", r"ends ([0-9.]+) before, [0-9.]+ after, of (\d+) note"),
    ("loudness", r"loudness ([0-9.]+) before"),
    ("drums", r"drums F1 ([0-9.]+) before"),
    ("struck", r"struck F1 ([0-9.]+) before"),
    ("by line", r"struck F1 .*?, the lines' hits ([0-9.]+),"),
    ("bars", r"bars ([0-9.]+) before"),
    ("parts", r"parts ([0-9.]+) before"),
    ("key", r"key ([0-9.]+) before"),
    ("chords", r"chords ([0-9.]+) before"),
)
WRONG = r"ends (\d+) wrong"
GRIDS = r"grids tracked (\d+) before, \d+ after, joint (\d+), \d+, cues (\d+),"  # what decoded each rip's grid
QUIET = r"struck ([0-9.]+) strike\(s\) a minute before, [0-9.]+ after, the lines' hits ([0-9.]+),"  # where none plays
NOTELESS = r"notes ([0-9.]+) a minute before, [0-9.]+ after, heard where none plays"
LOST, ADDED = r"lost (\d+) of the notes given", r"added (\d+), by stage"
HITS = r"hits (\d+) lost, by stage: .*?; (\d+) added, by stage"
BY_DRUM = r"by drum before (.*?); after"  # each drum's F1, the hits given of it, those found and those false
BY_CYMBAL = r"by cymbal before (.*?); after"  # the same of each kind of cymbal
BY_CLAP = r"by clap before (.*?); after"  # a clap's, then what those not found are written as, by drum
UNSAID = r"; beside the notes given, (.*?)(?:, before and after| before;)"  # on the added line: the notes added by what each sounds beside, before any search
SOUNDING = r"by the pitch that sounds F1 [0-9.]+ before, [0-9.]+ after, (\d+) and \d+ found of (\d+) given"
LOUD = r"found by how far under its recording's loudest note given, (.*?) before;"
KINDS = r"read as (.*), (\d+) and \d+ hit\(s\) dropped by a kind no drum plays in \((.*) before\)"
ON_BARS = r"bars [0-9.]+ before, [0-9.]+ after: downbeats on a line ([0-9.]+), [0-9.]+, beats on a beat ([0-9.]+),"
OWN = r"parts on a line of its own (.*?), the next note on a line another part's (\d+) of (\d+)(?:, before and after| before;)"
# the table's columns and their widths: the readings, the ends right in notes after the ends' share, the grids the joint path
# decoded of the rips after the bars
COLUMNS = (("notes", 10), ("ends", 7), ("ends right", 15), ("loudness", 10), ("drums", 7), ("struck", 9), ("by line", 9), ("bars", 7), ("joint grids", 13), ("parts", 7), ("key", 7), ("chords", 8))
FIRST = ("models", "judge", "start")  # the rows no search made, in the order they stand
FELL = 0.005  # a fall under this is not said
ROSE = 0.5  # nor a rise of the notes a minute heard where none plays under this
DRAWS, SEED = 1000, 0  # a mix's figure's interval: its recordings drawn again this many times, by this seed
UNSAID_KINDS = ("a harmonic", "rung again", "beside", "at C6 or over", "the rest")  # stapes' unsaidKinds
LOUD_BANDS = ("0 to 6 dB", "6 to 12 dB", "12 to 18 dB", "18 or more dB")  # stapes' loudBands
DRUMS = ("kick", "snare", "hihat", "tom", "cymbal")
CYMBALS = {"crash": ("crash",), "ride": ("ride", "ridebell")}  # a kind of cymbal and a log's names of it: a bell, where one tells it apart, is its ride's
PLAYERS = ("guitar", "piano", "bass", "voice", "winds", "strings", "synth")  # who a label's notes may be, as its parts are named
# a mixes list's blocks: a title, what its counts are over, its figures, and a row each: its name, the condition its part
# is read on (the part's own label) and the one its whole mix is (the label of every part), as mixes.py names them; a row
# after the first is set beside the first
# a guitar heard as another of its recordings (mixes.py's sounds), alone and under a kit, set beside its own alone
SOUNDS = tuple(row for word, s in mixes.SOUNDS.items() for row in ((f"{word}, alone", s, s), (f"{word}, under a kit", s + "k", s + "k")))
BLOCKS = (
    ("a guitar's notes", "notes", ("found", "false a minute", "ends right"),
     (("alone", "g", "g"), ("under a kit", "gk", "gk"), ("under a kit and a singer", "gkv:g", "gkv"), ("beside a piano under a kit", "gnk:g", "gnk"))
     + SOUNDS),
    ("a guitar's false notes a minute, by what each sounds beside", "minutes", UNSAID_KINDS,
     (("alone", "g", "g"), ("under a kit", "gk", "gk"), ("under a kit and a singer", "gkv", "gkv")) + SOUNDS),
    ("a piano's notes", "notes", ("found", "false a minute", "ends right"),
     (("alone", "n", "n"), ("under a kit", "nk", "nk"), ("under a kit and a singer", "nkv:n", "nkv"), ("beside a guitar under a kit", "gnk:n", "gnk"))),
    ("sung notes", "notes", ("found", "found where it sounds"), (("alone", "v", "v"), ("over a guitar and a kit", "gkv:v", "gkv"))),
    ("sung notes found, by how far under the take's loudest", "notes", LOUD_BANDS, (("alone", "v", "v"), ("over a guitar and a kit", "gkv:v", "gkv"))),
    ("a guitar's notes on a line of their own", "a guitar's found", ("on its own line",),
     (("alone", "g", "g"), ("under a kit", "gk", "gk"), ("with a singer", "gv", "gv"), ("under a kit and a singer", "gkv", "gkv"))),
    ("sung notes on a line of their own", "sung found", ("on their own line",), (("alone", "v", "v"), ("over a guitar", "gv", "gv"), ("over a guitar and a kit", "gkv", "gkv"))),
    ("a line's next note another player's", "pairs", ("changed",), (("a guitar and a singer", "gv", "gv"), ("with a kit too", "gkv", "gkv"))),
    ("a kit's hits", "hits", ("hits found", "hits false a minute"),
     (("alone", "k", "k"), ("under a guitar", "gk", "gk"), ("under a guitar and a singer", "gkv", "gkv"))),
    ("a kit's hits found, by drum", "hits", DRUMS, (("alone", "k", "k"), ("under a guitar", "gk", "gk"), ("under a guitar and a singer", "gkv", "gkv"))),
    ("a kit's cymbals by their kind", "cymbals", tuple(f"{c} found" for c in CYMBALS) + tuple(f"named {c}, right" for c in CYMBALS),
     (("alone", "k", "k"), ("under a guitar", "gk", "gk"), ("under a guitar and a singer", "gkv", "gkv"))),
    ("a kit's claps", "claps", ("clap found", "clap a minute", "clap as a snare"),
     (("alone", "k", "k"), ("under a guitar", "gk", "gk"), ("under a guitar and a singer", "gkv", "gkv"), ("a guitar, no kit", "g", "g"), ("a guitar and a singer, no kit", "gv", "gv"))),
    ("false hits a minute, by drum", "minutes", tuple(f"{d} a minute" for d in DRUMS),
     (("a kit alone", "k", "k"), ("a kit under a guitar", "gk", "gk"), ("a kit under a guitar and a singer", "gkv", "gkv"),
      ("a guitar, no kit", "g", "g"), ("a guitar and a singer, no kit", "gv", "gv"))),
    ("hits where no kit plays", "minutes", ("hits a minute", "heard a minute", "read as drums"), (("a guitar", "g", "g"), ("a guitar and a singer", "gv", "gv"))),
    ("bars, a kit laid in time", "bar lines", ("downbeats on a line", "beats on a beat"),
     (("the guitar alone", "g", "g"), ("guitar and kit", "gk", "gk"), ("guitar, kit and singer", "gkv", "gkv"))),
)
# a figure: what it sums over a row's recordings, from its part's reading and its whole mix's, over what; whether a rise is
# a gain; and its places
FIGURES = {
    "found": (lambda p, w: (p["given"] - p["lost"], p["given"]), True, 3),
    "false a minute": (lambda p, w: (w["added"], w["minutes"]), False, 1),
    "ends right": (lambda p, w: (p["matched"] - p["wrong"], p["matched"]), True, 3),
    "hits found": (lambda p, w: (p["hits given"] - p["hits lost"], p["hits given"]), True, 3),
    "hits false a minute": (lambda p, w: (w["hits added"], w["minutes"]), False, 1),
    "downbeats on a line": (lambda p, w: (p["on line"], p["lines"]), True, 3),
    "beats on a beat": (lambda p, w: (p["on beat"], p["beats"]), True, 3),
}
FIGURES |= {
    "found where it sounds": (lambda p, w: (p["sounding found"], p["sounding given"]), True, 3),
    "hits a minute": (lambda p, w: (w["hits added"], w["minutes"]), False, 1),
    "heard a minute": (lambda p, w: (w["hits added"] + w["dropped"], w["minutes"]), False, 1),
    "read as drums": (lambda p, w: (w["kinds"].get("drums", 0), sum(w["kinds"].values())), False, 3),
    "on its own line": (lambda p, w: p["own"].get("guitar", (0, 0)), True, 3),
    "on their own line": (lambda p, w: p["own"].get("voice", (0, 0)), True, 3),
    "changed": (lambda p, w: (p["changed"], p["pairs"]), False, 3),
}
FIGURES |= {k: ((lambda k: lambda p, w: (w["unsaid"].get(k, 0), w["minutes"]))(k), False, 1) for k in UNSAID_KINDS}
FIGURES |= {b: ((lambda b: lambda p, w: p["loud"].get(b, (0, 0)))(b), True, 3) for b in LOUD_BANDS}
FIGURES |= {d: ((lambda d: lambda p, w: p["by drum"].get(d, (0, 0, 0, 0))[2:0:-1])(d), True, 3) for d in DRUMS}
FIGURES |= {f"{d} a minute": ((lambda d: lambda p, w: (w["by drum"].get(d, (0, 0, 0, 0))[3] + w["dropped by"].get(d, 0), w["minutes"]))(d), False, 1)
            for d in DRUMS}  # false, the hits a kind dropped counted: what the models heard
FIGURES |= {f"{c} found": ((lambda of: lambda p, w: (sum(p["by cymbal"].get(k, (0, 0, 0))[1] for k in of), sum(p["by cymbal"].get(k, (0, 0, 0))[0] for k in of)))(of), True, 3) for c, of in CYMBALS.items()}
FIGURES |= {f"named {c}, right": ((lambda of: lambda p, w: (sum(p["by cymbal"].get(k, (0, 0, 0))[1] for k in of), sum(sum(p["by cymbal"].get(k, (0, 0, 0))[1:]) for k in of)))(of), True, 3)
            for c, of in CYMBALS.items()}
FIGURES |= {
    "clap found": (lambda p, w: p["by clap"].get("clap", (0, 0, 0))[1::-1], True, 3),
    "clap a minute": (lambda p, w: (w["by clap"].get("clap", (0, 0, 0))[2] + w["dropped by"].get("clap", 0), w["minutes"]), False, 2),
    "clap as a snare": (lambda p, w: (p["by clap"].get("as", {}).get("snare", 0), p["by clap"].get("clap", (0, 0, 0))[0]), False, 3),
}
FIGURES |= {f"{n}, on its line": ((lambda n: lambda p, w: p["own"].get(n, (0, 0)))(n), True, 3) for n in PLAYERS}
OVER = {"notes": lambda p: p["given"], "hits": lambda p: p["hits given"], "minutes": lambda p: p["minutes"], "bar lines": lambda p: p["lines"],
        "cymbals": lambda p: sum(v[0] for v in p["by cymbal"].values()), "claps": lambda p: p["by clap"].get("clap", (0,))[0], "found": lambda p: sum(v[1] for v in p["own"].values()),
        "a guitar's found": lambda p: p["own"].get("guitar", (0, 0))[1], "sung found": lambda p: p["own"].get("voice", (0, 0))[1], "pairs": lambda p: p["pairs"]}
GUITARS = "g" + "".join(mixes.SOUNDS.values())  # a list's letters for a guitar: its own recording, then its sounds
# a mixes list's condition: its parts in mixes.py's order and the one part a mix is read against, its draw, how laid
MIX = re.compile(rf"^((?=[{GUITARS}nobkv])[{GUITARS}]{{0,2}}n{{0,2}}o{{0,2}}b?k?v{{0,2}}(?::[{GUITARS}nobv])?)\|([^|]+)\|(time|free)$")
# a company the fixed rows do not hold, a band's, is named from its letters, one that stands twice as two of a kind
WORDS = {"g": ("a guitar", "two guitars"), "p": ("a guitar's pickup", "two pickups"), "d": ("a driven guitar", "two driven guitars"),
         "e": ("a guitar through effects", "two guitars through effects"), "n": ("a piano", "two pianos"),
         "o": ("another player", "two other players"), "b": ("a bass", ""), "k": ("a kit", ""), "v": ("a singer", "two singers")}
PITCHED = {p for k, p in mixes.PARTS.items() if k not in "ok"}  # the players a stretch of a label's unasked names beside other and the kit
FIXED = {whole for _, _, _, rows in BLOCKS for _, _, whole in rows}


def company(letters: str) -> str:
    """who plays in a condition, in words: gbk is a guitar, a bass and a kit"""
    names = [WORDS[p][letters.count(p) - 1] for p in dict.fromkeys(letters)]
    return ", ".join(names[:-1]) + " and " * (len(names) > 1) + names[-1]


def rows_of(counts) -> tuple:
    """BLOCKS, and behind their own rows those of every other company the list holds (conditions as counts names them): the notes of a band, each player's on a line of its own, and its kit's under the rest of it; BLOCKS itself where the
    list holds none"""
    bands = [c for c in dict.fromkeys(MIX.match(c).group(1) for c in counts) if c not in FIXED and ":" not in c]
    if not bands:
        return BLOCKS
    whole = tuple((company(c), c, c) for c in bands)
    under = tuple(("under " + company(c.replace("k", "")), c, c) for c in bands if "k" in c)
    beside = tuple(r for r in whole if len(r[1].replace("k", "")) > 1)
    more = {"a line's next note another player's": beside, "a kit's hits": under, "a kit's hits found, by drum": under, "a kit's cymbals by their kind": under, "a kit's claps": under, "false hits a minute, by drum": tuple(("a kit " + n, p, w) for n, p, w in under)}
    return (("a band's notes, every player's", "notes", ("found", "false a minute", "ends right"), whole), ("a band's notes on a line of their player's own", "found", tuple(f"{n}, on its line" for n in PLAYERS), beside),
            *((title, over, figs, rows + more.get(title, ())) for title, over, figs, rows in BLOCKS))


def read(path: str) -> dict[str, dict[str, float]]:
    """each kind's figures in one log, in the order the log names the kinds"""
    kinds: dict[str, dict[str, float]] = {}
    with open(path) as f:
        for line in f:
            kind, colon, rest = line.rstrip("\n").partition(": ")
            if not colon:
                continue
            row = kinds.setdefault(kind, {})
            if m := re.match(WRONG, rest):
                row["wrong"] = int(m.group(1))
            elif m := re.match(GRIDS, rest):
                row["grids"] = tuple(int(g) for g in m.groups())
            elif m := re.match(QUIET, rest):
                row.update({"struck a minute": float(m.group(1)), "by line a minute": float(m.group(2))})
            elif m := re.match(NOTELESS, rest):
                row["notes a minute"] = float(m.group(1))
            elif m := re.match(LOST, rest):
                row["lost"] = int(m.group(1))
            elif m := re.match(ADDED, rest):
                row["added"] = int(m.group(1))
                if u := re.search(UNSAID, rest):
                    row["unsaid"] = {k: int(n) for k, n in re.findall(r"([^,]+?) (\d+)(?:, |$)", u.group(1))}
            elif m := re.match(HITS, rest):
                row["hits lost"], row["hits added"] = int(m.group(1)), int(m.group(2))
            elif m := re.match(BY_DRUM, rest):
                row["by drum"] = {d: (float(f1), int(n), int(found), int(false)) for d, f1, n, found, false in
                                  re.findall(r"(\w+) ([0-9.]+) of (\d+) \((\d+) found, (\d+) false\)", m.group(1))}
            elif m := re.match(BY_CYMBAL, rest):
                row["by cymbal"] = {c: (int(n), int(found), int(false)) for c, n, found, false in re.findall(r"(\w+) [0-9.]+ of (\d+) \((\d+) found, (\d+) false\)", m.group(1))}
            elif m := re.match(BY_CLAP, rest):
                row["by clap"] = {d: (int(n), int(found), int(false)) for d, n, found, false in re.findall(r"(\w+) [0-9.]+ of (\d+) \((\d+) found, (\d+) false\)", m.group(1))}
                row["by clap"]["as"] = {d: int(n) for d, n in re.findall(r"(\w+) (\d+)(?:, |$)", m.group(1).partition("written as ")[2])}
            elif m := re.match(SOUNDING, rest):
                row["sounding found"], row["sounding given"] = int(m.group(1)), int(m.group(2))
            elif m := re.match(LOUD, rest):
                row["loud"] = {f"{a} dB": (int(found), int(given)) for a, found, given in re.findall(r"(\d+ (?:to \d+|or more)) dB (\d+) of (\d+)", m.group(1))}
            elif m := re.match(OWN, rest):
                row["own"] = {part: (int(own), int(found)) for part, own, found in re.findall(r"([^,]+?) (\d+) of (\d+)(?:, |$)", m.group(1))}
                row["changed"], row["pairs"] = int(m.group(2)), int(m.group(3))
            elif m := re.match(KINDS, rest):
                row["kinds"], row["dropped"] = {k: int(n) for k, n in re.findall(r"([a-z ]+) (\d+)", m.group(1))}, int(m.group(2))
                row["dropped by"] = {d: int(n) for d, n in re.findall(r"(\w+) (\d+)", m.group(3))}
            else:
                if m := re.match(ON_BARS, rest):
                    row["on line share"], row["on beat share"] = float(m.group(1)), float(m.group(2))
                for column, pattern in READINGS:
                    if m := re.match(pattern, rest):
                        row[column] = float(m.group(1))
                        if column == "ends":
                            row["matched"] = int(m.group(2))
            if not row:
                del kinds[kind]
    return kinds


def table(paths: list[str] | dict[str, str], base: str | None = None) -> str:
    """the by-kind table of read-back logs, each a row named as given or by its file (readback-<row>.log), base the row
    the others' falls are said against: the one named, else the first of FIRST there"""
    named = paths if isinstance(paths, dict) else {os.path.basename(p).removeprefix("readback-").removesuffix(".log"): p for p in paths}
    sets = {n: read(p) for n, p in named.items()}
    order = [s for s in FIRST if s in sets] + sorted(s for s in sets if s not in FIRST)
    if not order:
        return "no read-back to table\n"
    base = base if base in sets else next((s for s in reversed(FIRST) if s in sets), None)
    kinds = list(dict.fromkeys(k for s in order for k in sets[s]))
    out = []
    for s in order:
        if s in FIRST or base is None or s == base:
            continue
        falls = [f"{c} on {k} {sets[base][k][c]:.3f} to {sets[s][k][c]:.3f}" for k in kinds for c, _ in READINGS
                 if c in sets[s].get(k, {}) and c in sets[base].get(k, {}) and sets[base][k][c] - sets[s][k][c] > FELL]
        falls += [f"notes where none plays on {k} {sets[base][k][c]:.1f} to {sets[s][k][c]:.1f} a minute" for k in kinds for c in ("notes a minute",)
                  if c in sets[s].get(k, {}) and c in sets[base].get(k, {}) and sets[s][k][c] - sets[base][k][c] > ROSE]
        out.append(f"fell under {s}, against {base}: {', '.join(falls)}" if falls else f"nothing fell under {s}, against {base}")
    width = max(len(x) for x in kinds + order + ["kind"]) + 2
    out.append("".join(h.ljust(width) for h in ("kind", "set")) + "".join(h.rjust(w) for h, w in COLUMNS))
    for k in kinds:
        for s in order:
            row = sets[s].get(k)
            if row is None or not any(c in row or c + " a minute" in row for c, _ in READINGS):
                continue
            right = f"{row['matched'] - row['wrong']} of {row['matched']}" if "wrong" in row and "matched" in row else "-"
            cells = [f"{row[c]:.3f}" if c in row else f"{row[c + ' a minute']:.1f}/min" if c + " a minute" in row else "-" for c, _ in READINGS]
            cells.insert(2, right)
            cells.insert(8, f"{row['grids'][1]} of {sum(row['grids'])}" if "grids" in row else "-")
            out.append(k.ljust(width) + s.ljust(width) + "".join(c.rjust(w) for c, (_, w) in zip(cells, COLUMNS)))
    return "\n".join(out) + "\n"


def asked(lab: dict) -> list[dict]:
    """a label's events but those of a part inside a stretch it asks nothing of that part in (its `unasked`), as truth counts it"""
    part = lambda e: "kit" if e["drum"] >= 0 or not e.get("midi", 0) else e["instr"] if e.get("instr") in PITCHED else "other"
    return [e for e in lab["events"] if not any(u["part"] == part(e) and u["from"] <= e["frame"] < u["to"] for u in lab.get("unasked", ()))]


def recordings(listfile: str, log: str) -> dict[str, dict]:
    """each mix condition's counts: its log's, and what its label gives and its recording lasts, each count the log's
    F1 recomputed from to the third place, or the table refuses the log"""
    rows, out = read(log), {}
    with open(listfile) as f:
        lines = [line.rstrip("\n").split("\t") for line in f if line.strip()]
    for wav, label, cond, *_ in lines:
        if not MIX.match(cond):
            continue
        if cond not in rows:
            raise SystemExit(f"{log}: no reading of {cond}")
        with open(label) as f:
            r, lab = dict(rows[cond]), json.load(f)
        with wave.open(wav) as w:
            r["minutes"] = w.getnframes() / w.getframerate() / 60
        r["given"] = sum(1 for e in asked(lab) if e["drum"] < 0 and e.get("midi", 0) > 0)
        r["hits given"] = sum(v[1] for v in r["by drum"].values()) if "by drum" in r else 0
        r["lines"], r["beats"] = len(lab.get("downbeats", [])), len(lab.get("beats", [])) if lab.get("downbeats") else 0
        r["on line"], r["on beat"] = round(r.get("on line share", 0) * r["lines"]), round(r.get("on beat share", 0) * r["beats"])
        for k in ("matched", "wrong", "lost", "added", "hits lost", "hits added", "dropped", "changed", "pairs"):  # a rip that failed says none
            r.setdefault(k, 0)
        r.setdefault("sounding found", r["given"] - r["lost"]), r.setdefault("sounding given", r["given"])  # no note moved
        for k in ("unsaid", "loud", "by drum", "by cymbal", "by clap", "kinds", "dropped by", "own"):
            r.setdefault(k, {})
        for f1, given, lost, added in (("notes", "given", "lost", "added"), ("drums", "hits given", "hits lost", "hits added")):
            if r[given] and f1 in r and abs(2 * (r[given] - r[lost]) / (2 * r[given] - r[lost] + r[added]) - r[f1]) > 6e-4:
                raise SystemExit(f"{log}: {cond}'s {f1} F1 {r[f1]:.3f} is not its counts' ({r[given]} given, {r[lost]} lost, {r[added]} added)")
        out[cond] = r
    return out


def stood(log: str) -> str:
    """the sets a log's rips stood under, by their files' names, and whether a judge ruled them"""
    sets, judge = [], "no judge"
    with open(log) as f:
        for line in f:
            if line.startswith("rip params "):
                sets.append(os.path.basename(line.split()[2].rstrip(",")))
            elif line.startswith("rip hears with "):
                judge = "its judge" if ", the judge " in line else judge
    return f"{', '.join(sets) or 'the built-in thresholds'}, {judge}"


def figure(rows: list[tuple[dict, dict]], fn, rng: np.random.Generator) -> tuple[float, float]:
    """a figure over a row's recordings, a sum over a sum, and half the 95% range of it over the recordings drawn again"""
    sums = np.array([fn(p, w) for p, w in rows], float)
    if sums[:, 1].sum() == 0:
        return float("nan"), float("nan")
    drawn = sums[rng.integers(0, len(sums), (DRAWS, len(sums)))].sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        lo, hi = np.nanpercentile(drawn[:, 0] / drawn[:, 1], (2.5, 97.5))
    return sums[:, 0].sum() / sums[:, 1].sum(), (hi - lo) / 2


def blocks(counts: dict[str, dict]) -> dict:
    """the mixes' rows: each figure with its interval, over the recordings and the notes, hits, minutes or bar lines its
    row's recordings give; the bars only on the draws laid in time"""
    draws = sorted({MIX.match(c).group(2) for c in counts})
    timed = {MIX.match(c).group(2) for c in counts if c.endswith("|time")}
    out = {}
    for title, over, figs, rows in rows_of(counts):
        for name, part, whole in rows:
            at = lambda what, d: next((counts[c] for c in counts if c.startswith(f"{what}|{d}|")), None)
            pairs = [(at(part, d), at(whole, d)) for d in draws if (d in timed or not title.startswith("bars")) and at(part, d) and at(whole, d)]
            counted = {"cymbals": "by cymbal", "claps": "by clap"}.get(over)  # a count of its own, which a log of before it, or of no such hit, says none of
            if pairs and (counted is None or any(p[counted] or w[counted] for p, w in pairs)):
                rng = np.random.default_rng(SEED)
                out[(title, name)] = (len(pairs), sum(OVER[over](p) for p, _ in pairs), {f: figure(pairs, FIGURES[f][0], rng) for f in figs})
    return out


def apart(a: tuple, b: tuple, f: str) -> str:
    """b set beside a: fell or rose by how much where over twice the wider interval, else nothing"""
    if not abs(b[0] - a[0]) > 2 * max(a[1], b[1]):
        return ""
    return f"{'rose' if b[0] > a[0] else 'fell'} {abs(b[0] - a[0]):.{FIGURES[f][2]}f}"


def worse(a: tuple, b: tuple, f: str) -> bool:
    return (b[0] < a[0]) == FIGURES[f][1]


def shown(f: str, v: tuple) -> str:
    return "-" if np.isnan(v[0]) else f"{v[0]:.{FIGURES[f][2]}f} ± {v[1]:.{FIGURES[f][2]}f}"


def mixes(listfile: str, logs: dict[str, str], base: str | None = None) -> str:
    """the mixes' table of each log, base's last: every figure with its interval and what it is over, a row set beside its
    block's first, and with a base each figure beside the base's, what fell first, each said only over twice the interval"""
    counts = {n: recordings(listfile, p) for n, p in logs.items()}
    rows = {n: blocks(c) for n, c in counts.items()}
    names = [n for n in logs if n != base] + ([base] if base in logs else [])
    out = []
    for n in names[:-1] if base in logs else []:
        moved = [(worse(rows[base][k][2][f], v, f), f"{k[0]} {k[1]}, {f}: {shown(f, rows[base][k][2][f])} to {shown(f, v)}")
                 for k, (_, _, figs) in rows[n].items() if k in rows[base] for f, v in figs.items() if apart(rows[base][k][2][f], v, f)]
        for bad, word, how in ((True, "fell", "a share down or a false rate up"), (False, "rose", "a share up or a false rate down")):
            said = [s for b, s in moved if b == bad]
            out.append(f"{word} under {n}, against {base}, over twice the interval ({how}): {'; '.join(said)}" if said else f"nothing {word} under {n}, against {base}, over twice the interval")
    for n in names:
        draws = len({MIX.match(c).group(2) for c in counts[n]})
        out.append(f"mixes under {n} ({stood(logs[n])}): {draws} draws, each figure ± half the 95% range of its recordings drawn again {DRAWS} times, "
                   f"a row against its block's first said over twice the interval")
        for title, over, figs, rs in rows_of(counts[n]):
            got = [(r, rows[n][(title, r)]) for r, _, _ in rs if (title, r) in rows[n]]
            if got:
                wide = max(34, *(len(r) for r, _ in got))  # a band's name runs past the fixed rows' column
                out.append(f"  {title:<{wide + 2}}{'recordings':>11}{over:>11}" + "".join(f"{f:>22}" for f in figs))
                first = got[0][1][2]
                for r, (k, total, fv) in got:
                    out.append(f"    {r:<{wide}}{k:>11}{total:>11.0f}" + "".join(f"{shown(f, fv[f]):>22}" for f in figs) +
                               "".join(f"  {f} {apart(first[f], fv[f], f)}" for f in figs if fv is not first and apart(first[f], fv[f], f)))
    return "\n".join(out) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--list", help="the mixes list whose reading a log of its conditions is")
    ap.add_argument("--base", help="the row the others are set beside: a log's name, or [name=]path for another log")
    ap.add_argument("logs", nargs="+", help="read-back logs, each [name=]path, a path named by its file")
    args = ap.parse_args()
    mixed = lambda p: any(MIX.match(c) for c in read(p))
    name = lambda a: a.split("=", 1) if "=" in a else (os.path.basename(a).removesuffix(".log").removeprefix("readback-").removeprefix("mixes-"), a)
    logs = [name(a) for a in args.logs]
    mixes_, rest = {n: p for n, p in logs if mixed(p)}, {n: p for n, p in logs if not mixed(p)}
    base = args.base
    if base and "=" in base or base and os.path.isfile(base):
        base, path = name(base)
        (mixes_ if mixed(path) else rest)[base] = path
    if mixes_ and not args.list:
        raise SystemExit(f"{', '.join(mixes_.values())}: a mixes list's reading wants its list, --list")
    out = mixes(args.list, mixes_, base if base in mixes_ else None) if mixes_ else ""
    if rest:
        out += ("\n" if out else "") + table(rest, base if base in rest else None)
    sys.stdout.write(out)


if __name__ == "__main__":
    main()
