#!/usr/bin/env python3
"""item4.py <start's reading> <pick's reading> [<start's reading> <pick's reading> ...]: a pass's start and a gain, like for
like by paired.py on each list given (its readings' folders beside their list).
On every list, for a guitar's and a piano's notes in a mix (each row under a kit, with or without a singer or the other,
for every sound the list holds):
  found rose or held     no row's found fell (paired.py's "fell": a difference over twice its own interval)
  ends right held        no row's ends right fell
  false notes            where false notes a minute rose (paired.py's "rose"), by fewer a minute than the true notes gained a
                         minute: found's rise times the row's notes given a minute (its labels' notes over its
                         recordings' minutes). A rise under twice its interval is neither, so it is not weighed.
Prints one word first: START with each cause; else ROSE where a mix row's found rose (paired.py's "rose"), with those rows;
else HELD (nothing fell and no mix row's found rose). A step read on several seeds takes its verdict from their words. Then
each list's mix rows, a guitar's by their name, a piano's after its block's. Reads paired.py beside it and each reading's
lists; table.py as paired.py does."""
import json
import os
import subprocess
import sys
import wave

HERE = os.path.dirname(os.path.realpath(__file__))
PAIRED = os.path.join(HERE, "paired.py")
BLOCKS = ("a guitar's notes", "a piano's notes")  # the pitched parts' rows, a guitar's said by their name alone


def per_minute(reading):
    """a pitched part's notes row -> notes given a minute: the notes of its recordings' labels over their minutes, by the
    conditions stapes' table.py reads the row on (a plain reading's own table leaves out the pickup and driven rows)"""
    sys.path.insert(0, os.path.join(os.environ.get("STAPES") or os.path.join(HERE, "..", "..", ".."), "tool/rip-train"))
    import table as T
    part = {(title, name): p for title, _, _, rows in T.BLOCKS if title in BLOCKS for name, p, _ in rows}
    secs, notes = {}, {}
    for line in open(os.path.join(reading, "fit/lists/mixes.tsv")):
        wav, label, cond = line.split("\t")[:3]
        c = cond.split("|")[0]
        if c in part.values():
            with wave.open(wav) as w:
                secs[c] = secs.get(c, 0) + w.getnframes() / w.getframerate()
            with open(label) as f:
                notes[c] = notes.get(c, 0) + sum(e["drum"] < 0 and e.get("midi", 0) > 0 for e in json.load(f)["events"])
    return {k: notes[c] / (secs[c] / 60) for k, c in part.items() if secs.get(c)}


def paired(a, b):
    out = subprocess.run([sys.executable, PAIRED, a, b], capture_output=True, text=True, check=True).stdout.splitlines()
    rows = {}
    for line in out[1:]:
        title, name, fig, rest = line[2:36].strip(), line[37:65].strip(), line[66:88].strip(), line[88:].split()
        if title not in BLOCKS or len(rest) < 5:
            continue
        rows[(title, name, fig)] = (float(rest[0]), float(rest[1]), float(rest[2]), float(rest[4]), rest[5] if len(rest) > 5 else "")
    return rows


args = sys.argv[1:]
if not args or len(args) % 2:
    raise SystemExit(__doc__)
causes, lines, rose = [], [], []
for a, b in zip(args[::2], args[1::2]):
    lst = a.rstrip("/").split("/")[-2]
    rows, pm = paired(a, b), per_minute(a)
    for title, name in sorted({(t, n) for t, n, _ in rows if "kit" in n}, key=lambda tn: (BLOCKS.index(tn[0]), tn[1])):
        f, e, x = rows.get((title, name, "found")), rows.get((title, name, "ends right")), rows.get((title, name, "false a minute"))
        row = name if title == BLOCKS[0] else f"{title}, {name}"
        say = f"{lst}: {row}: found {f[2]:+.3f} ± {f[3]:.3f}" if f else f"{lst}: {row}"
        if f and f[4] == "fell":
            causes.append(f"{lst} {row}: found fell {f[2]:+.3f}")
        if f and f[4] == "rose":
            rose.append(f"{lst} {row}: found rose {f[2]:+.3f}")
        if e:
            say += f", ends right {e[2]:+.3f} ± {e[3]:.3f}"
            if e[4] == "fell":
                causes.append(f"{lst} {row}: ends right fell {e[2]:+.3f}")
        if x:
            gained = max(f[2], 0) * pm.get((title, name), 0) if f else 0
            say += f", false {x[2]:+.1f} ± {x[3]:.1f} a minute against {gained:.1f} true notes gained a minute"
            if x[4] == "rose" and not x[2] < gained:
                causes.append(f"{lst} {row}: false notes rose {x[2]:+.1f} a minute, true notes gained {gained:.1f}")
        lines.append(say)
print("START: " + "; ".join(causes) if causes else "ROSE: " + "; ".join(rose) if rose else "HELD: item 4 holds, and no mix row's found rose")
print("\n".join(lines))
