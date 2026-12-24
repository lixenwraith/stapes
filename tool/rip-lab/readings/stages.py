#!/usr/bin/env python3
"""stages.py <reading>...: where a mixes reading loses and adds its notes, summed over the list.

A reading is its folder beside its list (fit/logs/mixes-*.log). For each row of the table's notes whatever parts the list
holds (a guitar's and its sounds', a piano's, sung; each read on its part's own label, in table.py's order), then for every
other company the list holds, a band's or two of a kind, in the list's own order: the notes lost
by the stage that lost them, those lost at the strikes by their cause (no strike near: the notes model proposed none; under
its bar, while its pitch rings, inside its pitch's note: a strike was proposed and refused), and the notes added by stage.
A mix read against one part's label counts the other parts' notes as added, not false. Reads tool/rip-train/table.py as
paired.py does. Run: python3 tool/rip-lab/readings/stages.py <list>/<reading>..."""
import collections, glob, os, re, sys

sys.path.insert(0, os.path.join(os.environ.get("STAPES") or os.path.join(os.path.dirname(os.path.realpath(__file__)), "..", "..", ".."), "tool/rip-train"))
import table as T  # noqa: E402

ROWS = list(dict.fromkeys(part for _, over, _, rows in T.BLOCKS if over == "notes" for _, part, _ in rows))  # each condition once

for folder in sys.argv[1:] or sys.exit(__doc__):
    logs = sorted(glob.glob(os.path.join(folder, "fit/logs/mixes-*.log")))
    if not logs:
        sys.exit(f"{folder}: no fit/logs/mixes-*.log")
    lost, cause, added = (collections.defaultdict(collections.Counter) for _ in range(3))
    others = []
    for line in open(logs[0], errors="replace"):
        m = re.match(r"^([^|]+)\|[^:]*: (lost|added) (\d+)(.*)$", line)
        if not m:
            continue
        c, what, n, rest = m.groups()
        if c not in ROWS and c not in others:
            others.append(c)
        rest = rest.replace(", before and after", "")
        tgt = lost if what == "lost" else added
        tgt[c]["all"] += int(n)
        st = re.search(r"by stage: ([^;]*)", rest)
        for name, k in re.findall(r"([a-zA-Z' _]+?) (\d+)(?:, |$)", st.group(1).strip()) if st else []:
            tgt[c][name.strip()] += int(k)
        at = re.search(r"at the strikes, (.*)$", rest)
        for name, k in re.findall(r"([a-zA-Z' _]+?) (\d+)(?:, |$)", at.group(1).strip()) if at and what == "lost" else []:
            cause[c][name.strip()] += int(k)
    say = lambda d: ", ".join(f"{k} {v}" for k, v in d.most_common())
    print(os.path.basename(folder.rstrip("/")))
    for c in (c for c in (*ROWS, *others) if c in lost or c in added):
        print(f"  {c:6} lost   {say(lost[c])}\n  {'':6}   at the strikes: {say(cause[c])}\n  {'':6} added  {say(added[c])}")
