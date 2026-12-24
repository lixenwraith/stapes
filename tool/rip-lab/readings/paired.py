#!/usr/bin/env python3
"""paired.py <reading A> <reading B>: two readings of one mixes list set beside each other on the same recordings.

A reading is its folder beside its list (it holds fit/lists/mixes.tsv and fit/logs/mixes-*.log, as pipeline.sh's readback
writes them). For each row of the mixes table whatever parts the list holds: the figure under A and under B, the
difference B-A, and half the 95% range of that difference with the recordings drawn again together 2,000 times (the same
draws for both). A row is said "rose" or "fell" where the difference is over twice its own interval. The table's own
intervals are for a figure by itself; two readings of the same takes and cuts share most of that spread, so their
difference is known far closer. A row whose kind of line one reading's log prints nowhere (a count by drum, the false
notes by cause, the notes found where they sound, by loudness or on their own line, the kinds heard) has no figure under
it, never a zero: it is said NOT PAIRED at the end. Reads tool/rip-train/table.py of the checkout this file is in, or of
STAPES=<checkout>.
Run: python3 tool/rip-lab/readings/paired.py <list>/<reading A> <list>/<reading B>"""
import glob, os, sys
import numpy as np

sys.path.insert(0, os.path.join(os.environ.get("STAPES") or os.path.join(os.path.dirname(os.path.realpath(__file__)), "..", "..", ".."), "tool/rip-train"))
import table as T  # noqa: E402

# the kind of line in a reading's log a figure is counted from, where a log may print none of it
NEEDS = {"hits found": "by drum", "found where it sounds": "sounding found", "on its own line": "own", "on their own line": "own",
         "changed": "own", "heard a minute": "kinds", "read as drums": "kinds"}
NEEDS |= {k: "unsaid" for k in T.UNSAID_KINDS} | {b: "loud" for b in T.LOUD_BANDS} | {d: "by drum" for d in T.DRUMS} | {f"{d} a minute": "by drum" for d in T.DRUMS}
NEEDS |= {f: "by cymbal" for c in T.CYMBALS for f in (f"{c} found", f"named {c}, right")} | {f"{n}, on its line": "own" for n in T.PLAYERS}
SAID = {"by drum": "count by drum", "by cymbal": "count by kind of cymbal", "unsaid": "false notes by cause", "sounding found": "notes found where they sound", "loud": "notes found by loudness",
        "own": "notes on their own line", "kinds": "kinds heard"}


def reading(folder: str) -> tuple[str, str]:
    logs = sorted(glob.glob(os.path.join(folder, "fit/logs/mixes-*.log")))
    lst = os.path.join(folder, "fit/lists/mixes.tsv")
    if not logs or not os.path.exists(lst):
        raise SystemExit(f"{folder}: no fit/logs/mixes-*.log or fit/lists/mixes.tsv")
    return lst, logs[0]


def shown(name: str, whole: str) -> str:
    """a row's name in its column of 28: a band's too long for it by its condition's letters, or two would read alike"""
    if len(name) > 28 and whole not in T.FIXED:
        for letters in (whole, whole.replace("k", "")):  # a kit's row names the rest of its band
            name = name.replace(T.company(letters), letters)
    return name[:28]


def main() -> None:
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    (la, a), (lb, b) = reading(sys.argv[1]), reading(sys.argv[2])
    A, B = T.recordings(la, a), T.recordings(lb, b)
    names = [os.path.basename(x.rstrip("/")) for x in sys.argv[1:3]]
    prints = [{k for r in T.read(log).values() for k, v in r.items() if not isinstance(v, dict) or v} for log in (a, b)]  # the kinds of line each log prints anywhere, an empty one ("by drum before ; after") none
    unpaired: dict[tuple[str, str], list[str]] = {}
    draws = sorted({T.MIX.match(c).group(2) for c in A} & {T.MIX.match(c).group(2) for c in B})
    timed = {T.MIX.match(c).group(2) for c in A if c.endswith("|time")}
    print(f"{names[0]} to {names[1]}: {len(draws)} draws, each difference ± half the 95% range of it "
          f"over the same recordings drawn again together; said where over twice that")
    for title, _, figs, rows in T.rows_of([*A, *B]):
        for name, part, whole in rows:
            def pairs(C):
                at = lambda what, d: next((C[c] for c in C if c.startswith(f"{what}|{d}|")), None)
                return [(at(part, d), at(whole, d)) for d in draws if (d in timed or not title.startswith("bars")) and at(part, d) and at(whole, d)]
            pa, pb = pairs(A), pairs(B)
            if not pa or len(pa) != len(pb):
                continue
            for f in figs:
                fn, good, places = T.FIGURES[f]
                lacking = [n for n, p in zip(names, prints) if f in NEEDS and NEEDS[f] not in p]
                if len(lacking) == 1:
                    unpaired.setdefault((lacking[0], NEEDS[f]), []).append(f"{title.split(',')[0][:34].strip()}, {name}: {f}")
                    continue
                try:
                    sa, sb = np.array([fn(p, w) for p, w in pa], float), np.array([fn(p, w) for p, w in pb], float)
                except (KeyError, TypeError, ValueError):
                    continue
                if sa.ndim != 2 or sa[:, 1].sum() == 0 or sb[:, 1].sum() == 0 or (sa[:, 0].sum() == 0 and sb[:, 0].sum() == 0):
                    continue
                idx = np.random.default_rng(1).integers(0, len(sa), (2000, len(sa)))
                da, db = sa[idx].sum(1), sb[idx].sum(1)
                with np.errstate(invalid="ignore", divide="ignore"):
                    lo, hi = np.nanpercentile(db[:, 0] / db[:, 1] - da[:, 0] / da[:, 1], (2.5, 97.5))
                va, vb, half = sa[:, 0].sum() / sa[:, 1].sum(), sb[:, 0].sum() / sb[:, 1].sum(), (hi - lo) / 2
                d = vb - va
                said = "" if not abs(d) > 2 * half else ("  rose" if d > 0 else "  fell") + ("" if (d > 0) == good else " (worse)")
                print(f"  {title[:34]:<34} {shown(name, whole):<28} {f[:22]:<22} {va:9.{places}f} {vb:9.{places}f}  {d:+9.{places}f} ± {half:.{places}f}{said}")
    for (who, kind), rows_ in unpaired.items():
        print(f"NOT PAIRED, {len(rows_)} row(s): {who}'s log prints no {SAID[kind]}, so these have no figure under it and none is given: {'; '.join(rows_)}")


if __name__ == "__main__":
    main()
