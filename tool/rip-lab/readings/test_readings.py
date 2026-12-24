#!/usr/bin/env python3
"""test_readings.py: paired.py, stages.py and item4.py over readings this test makes, of a list that holds a guitar, a
piano, a kit and a singer. Run with `python3 -m unittest discover tool/rip-lab/readings`."""
import json, os, subprocess, sys, tempfile, unittest, wave

import paired

HERE = os.path.dirname(os.path.abspath(__file__))
DRAWS = "abcdef"
GIVEN = {"g": (20, 0), "n": (30, 0), "v": (10, 0), "k": (0, 10), "gk": (20, 10), "nk": (30, 10), "gkv": (30, 10), "nkv": (40, 10)}  # notes, hits
SCORED = {"gkv:g": ("gkv", "g"), "nkv:n": ("nkv", "n")}  # a mix read against one part's label


def lines(given, lost, added, hits=0):
    """a condition's lines as tune ... truth writes them, its F1 its counts', its losses at the strikes by cause"""
    f1 = lambda g, l, a: 2 * (g - l) / max(2 * g - l + a, 1)
    out = [f"F1 {f1(given, lost, added):.3f} before, 0 after", f"ends 0.500 before, 0.5 after, of {given - lost} note(s) matched whose end is given",
           f"lost {lost} of the notes given, by stage: strikes {lost}; at the strikes, no strike near {lost}", f"added {added}, by stage: strikes {added}",
           "ends 0 wrong, by stage: none"]
    if hits:
        out += [f"drums F1 {f1(hits, 0, 0):.3f} before, 0 after", f"by drum before kick 1.000 of {hits} ({hits} found, 0 false); after kick"]
    return out + [f"hits 0 lost, by stage: none; 0 added, by stage: none"]


class TheReadings(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dir = tempfile.TemporaryDirectory()
        d, rows = cls.dir.name, []
        for draw in DRAWS:
            for c, (notes, hits) in GIVEN.items():
                with open(f"{d}/{draw}-{c}.json", "w") as f:
                    json.dump({"frames": 86, "events": [{"frame": 1, "end": 5, "drum": -1, "midi": 60}] * notes + [{"frame": 1, "end": 1, "drum": 0, "midi": 0}] * hits}, f)
                with wave.open(f"{d}/{draw}-{c}.wav", "wb") as w:
                    w.setnchannels(1), w.setsampwidth(2), w.setframerate(44100)
                    w.writeframes(bytes(2 * 44100))
                rows.append(f"{d}/{draw}-{c}.wav\t{d}/{draw}-{c}.json\t{c}|{draw}|free\ttimed")
            rows += [f"{d}/{draw}-{mix}.wav\t{d}/{draw}-{part}.json\t{c}|{draw}|free\ttimed" for c, (mix, part) in SCORED.items()]
        cls.list = "\n".join(rows) + "\n"

    @classmethod
    def tearDownClass(cls):
        cls.dir.cleanup()

    def reading(self, name, lost):
        """a reading of the list beside it, lost saying each condition's notes lost (2 by default) and added 3"""
        folder = os.path.join(self.dir.name, "list", name)
        os.makedirs(f"{folder}/fit/lists", exist_ok=True), os.makedirs(f"{folder}/fit/logs", exist_ok=True)
        with open(f"{folder}/fit/lists/mixes.tsv", "w") as f:
            f.write(self.list)
        with open(f"{folder}/fit/logs/mixes-{name}.log", "w") as f:
            for draw in DRAWS:
                for c in list(GIVEN) + list(SCORED):
                    notes, hits = GIVEN[SCORED[c][1] if c in SCORED else c]
                    f.write("".join(f"{c}|{draw}|free: {line}\n" for line in lines(notes, min(lost.get(c, 2), notes), 3 if notes else 0, hits)))
        return folder

    def run_tool(self, tool, *folders):
        run = subprocess.run([sys.executable, os.path.join(HERE, tool), *folders], capture_output=True, text=True)
        self.assertEqual(run.returncode, 0, run.stderr)
        return run.stdout.splitlines()

    def test_paired_sets_a_pianos_rows_beside_each_other(self):
        """A piano's notes found under a kit, fewer lost on every recording, rose; a row that moved nowhere is not said."""
        out = self.run_tool("paired.py", self.reading("start", {}), self.reading("piano", {"nk": 0}))
        row = lambda title, name, fig: next(x for x in out if x[2:36].strip() == title and x[37:65].strip() == name and x[66:88].strip() == fig)
        self.assertTrue(row("a piano's notes", "under a kit", "found").endswith("rose"))
        self.assertFalse(row("a guitar's notes", "under a kit", "found").endswith(("rose", "fell")))

    def test_paired_says_a_row_not_paired_where_one_log_prints_none_of_its_kind(self):
        """A kit's false hits by drum, under a reading whose log prints no count by drum, have no figure there, never a zero:
        their rows are said not paired."""
        said, unsaid = self.reading("drummed", {}), self.reading("undrummed", {})
        for folder, edit in ((said, lambda x: x.replace(" 0 false)", " 1 false)")), (unsaid, lambda x: "" if ": by drum before " in x else x)):
            log = f"{folder}/fit/logs/mixes-{os.path.basename(folder)}.log"
            with open(log) as f:
                text = [edit(x) for x in f]
            with open(log, "w") as f:
                f.writelines(text)
        out = self.run_tool("paired.py", said, unsaid)
        self.assertFalse([x for x in out if x[2:36].strip() == "false hits a minute, by drum"], out)
        self.assertTrue([x for x in out if x.startswith("NOT PAIRED") and "undrummed's log prints no count by drum" in x and "a kit alone: kick a minute" in x], out)

    def test_no_two_rows_of_a_block_bear_one_name(self):
        """On the companies of two of the lab's band lists every row of a block has a name of its own, in the table's words
        and in paired.py's column, where a band whose name is too long stands by its letters and any other name is as it was."""
        shown = {}
        for companies in (("nbk", "nobk", "nobkv"), ("gbk", "gobk", "gobkv", "o", "gkv")):
            for title, _, _, rows in paired.T.rows_of([f"{c}|a|free" for c in companies]):
                shown |= {name: paired.shown(name, whole) for name, _, whole in rows}
                for names in ([r[0] for r in rows], [shown[r[0]] for r in rows]):
                    self.assertEqual(len(names), len(set(names)), (title, names))
        self.assertEqual([shown[n] for n in ("a guitar, a bass and a kit", "a piano, another player, a bass and a kit", "under a piano, another player and a bass",
                                             "a kit under a piano, another player and a bass", "a kit under a guitar and a singer")],
                         ["a guitar, a bass and a kit", "nobk", "under nob", "a kit under nob", "a kit under a guitar and a s"])

    def test_stages_reads_every_part_a_list_holds(self):
        out = self.run_tool("stages.py", self.reading("stages", {"nk": 4}))
        self.assertIn("  nk     lost   all 24, strikes 24", out)
        self.assertIn("           at the strikes: no strike near 24", out)
        self.assertIn("  gkv:g  lost   all 12, strikes 12", out)

    def test_item4_says_a_pianos_gain_and_a_guitars_fall(self):
        """A piano's rise under a kit is a ROSE, a guitar's fall under a kit a START, and nothing moved HELD."""
        start = self.reading("same", {})
        self.assertTrue(self.run_tool("item4.py", start, self.reading("rose", {"nk": 0}))[0].startswith("ROSE: list a piano's notes, under a kit: found rose"))
        self.assertTrue(self.run_tool("item4.py", start, self.reading("fell", {"gk": 6}))[0].startswith("START: list under a kit: found fell"))
        self.assertTrue(self.run_tool("item4.py", start, self.reading("held", {}))[0].startswith("HELD"))


if __name__ == "__main__":
    unittest.main()
