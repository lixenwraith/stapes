"""The trainer's rules, each a test: python3 -m unittest discover tool/rip-train"""
import argparse
import array
import contextlib
import hashlib
import io
import itertools
import json
import math
import multiprocessing
import os
import random
import re
import shlex
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
import wave
from dataclasses import asdict, replace
from types import SimpleNamespace
from unittest import mock

import numpy as np
import torch

import average
import datacheck
import judge
import mixes
import ripmodels
import table
import train

os.environ.pop("RIP_CHECK", None)  # a shell's own check knows none of the lists and corpora made up here, and would turn them away
# a corpus of the frames the models hear: its manifest states their layout, and its labels hold every note
MANIFEST = {"layout": ripmodels.LAYOUT, "voice_genes": ripmodels.VOICE_GENES}
PLACED_STARTS = ("stretch", "starts", "pitchstretch", "pitchstarts", "pitchsung")  # the targets only a placed start sets
F = {k: i for i, k in enumerate(ripmodels.FAMILIES)}
LOW = ripmodels.LOW  # the piano's lowest key, a label's first cell
CFG = ripmodels.Config(inputs=ripmodels.STACK_BINS + 1, channels=ripmodels.STACK_CHANNELS, outputs=ripmodels.PITCHNET_HEADS, cell=4)


def voice(first: float) -> list:
    """an engine voice's genes, its first gene telling it from another"""
    return [first] + [0.5] * (ripmodels.VOICE_GENES - 1)


def note(frame, end, midi, family, genes=None, wave=-1, **more) -> dict:
    return {"frame": frame, "end": end, "drum": -1, "midi": midi, "vel": 0.8, "family": F[family], "wave": wave, **({"voice": genes} if genes else {}), **more}


def label(events, frames=40, reach=None, **more) -> train.Label:
    """a loop's label, its corpus stating reach for its placed starts"""
    return train.Label({"events": events, **more}, frames, MANIFEST if reach is None else {**MANIFEST, "reach": reach})


def heads_before(head: str) -> list:
    """the frame model's heads before head, as a model trained before it was added has them"""
    return ripmodels.HEADS[:[k for k, _ in ripmodels.HEADS].index(head)]


def hit(frame, drum=-1, vel=0.8, **more) -> dict:
    """something struck at frame: a hit of drum's line, or with drum -1 a strike of no line"""
    return {"frame": frame, "end": frame, "drum": drum, "midi": 0, "vel": vel, "wave": -1, "family": F["drums"], **more}


def rendered(events, frames, bars) -> train.Label:
    """a rendered loop's label, bars of 4/4 held at 100 bpm from frame 0, its beats and bar lines as corpus lists them"""
    beats = [int(k * 51.68 + 0.5) for k in range(bars * 4)]
    return label(events, frames, bpm=100, bars=bars, beats=beats, downbeats=beats[::4])


class Frames:
    """a loop's frames in memory, as train.FrameFile gives them, under a path no other takes, as train.power caches by
    it: an id is taken again once its object is gone"""
    made = itertools.count()

    def __init__(self, n):
        self.path, self.fr = f"memory{next(Frames.made)}", np.zeros((n, ripmodels.VALUES), np.float32)

    def __len__(self):
        return len(self.fr)

    def __getitem__(self, sl):
        return self.fr[sl]


class Said(torch.nn.Module):
    """a notes model that says what a test wrote into its scores"""

    def __init__(self, frames):
        super().__init__()
        self.cfg, self.y = CFG, torch.full((1, frames, CFG.out_size), -9.0)
        self.y[..., CFG.slice("pitchvoice")] = 0.0  # every gene a half
        self.register_buffer("sure", torch.zeros(()))

    def say(self, a, b, midi, salience=9.0, family=None, wave=None, gene=None):
        """over frames a to b the pitch sounds, played by a family on a wave, its voice's first gene given"""
        p = midi - LOW
        self.y[0, a:b, self.cfg.slice("pitch")][:, p] = salience
        for head, value, score in (("pitchfamily", family and F[family], 9.0), ("pitchwave", wave, 9.0), ("pitchvoice", 0, gene)):
            if value is not None and score is not None:
                self.y[0, a:b, self.cfg.slice(head)][:, value * ripmodels.PITCHES + p] = score

    def forward(self, x):
        return self.y[:, :x.shape[1]]


class WhatPlaysEachPitch(unittest.TestCase):
    def tearDown(self):
        train.FAMILY_HOLDOUT = None

    def test_a_cell_says_what_plays_it_where_one_note_alone_sounds(self):
        """A cell one note sounds in is asked what plays it: a recorded note its family and no wave or voice, a note
        the engine rendered its wave and voice and no family, registered or drawn far from the bank, a recorded
        note of no family nothing; a note that moves in each cell it sounds in; and a cell two notes sound in
        nothing, though both sound."""
        bend = [0.0] * 5 + [100.0] * 5
        lab = label([note(0, 10, 60, "piano", voice(0.1), 4), note(0, 10, 64, "strings"), note(0, 10, 67, "unknown", voice(0.2), 1),
                     note(0, 10, 70, "unknown"), note(0, 10, 72, "piano", voice(0.1), 4), note(5, 15, 72, "guitar", voice(0.3), 3),
                     note(20, 30, 50, "bass", voice(0.4), 4, cents=bend)])
        t = lab.window(0, 40)
        cell = lambda key, frame, midi: int(t[key][frame, midi - LOW])
        rows = train.genes()
        for frame, midi, family, wave, first in ((3, 60, None, 4, 0.1), (3, 64, "strings", -1, None), (3, 67, None, 1, 0.2), (3, 70, None, -1, None),
                                                 (3, 72, None, 4, 0.1), (7, 72, None, -1, None), (12, 72, None, 3, 0.3),
                                                 (22, 50, None, 4, 0.4), (27, 51, None, 4, 0.4), (27, 50, None, -1, None)):
            with self.subTest(frame=frame, midi=midi):
                self.assertEqual(cell("pitchfamily", frame, midi), F[family] if family else -1)
                self.assertEqual(cell("pitchwave", frame, midi), wave)
                got = cell("pitchvoice", frame, midi)
                self.assertEqual(None if got < 0 else round(float(rows[got][0]), 3), first)
        self.assertEqual([int(t["pitch"][f, m - LOW]) for f, m in ((3, 70), (7, 72), (27, 51), (27, 50))], [1, 1, 1, 0])

    def test_a_family_held_out_is_named_to_no_head(self):
        """The notes of the family held out stay in the run, their sound, wave and voice taught, but neither the
        cells' head nor the frame's is told their family."""
        train.FAMILY_HOLDOUT = F["guitar"]
        t = label([note(0, 10, 60, "guitar"), note(0, 10, 64, "guitar", voice(0.3), 3), note(0, 20, 48, "bass")]).window(0, 20)
        self.assertEqual([int(t["pitchfamily"][3, m - LOW]) for m in (60, 48)], [-1, F["bass"]])
        self.assertEqual([int(t["family"][f]) for f in (3, 15)], [-1, F["bass"]])
        self.assertEqual([int(t[k][3, 64 - LOW]) for k in ("pitch", "pitchwave")], [1, 3])
        self.assertGreaterEqual(int(t["pitchvoice"][3, 64 - LOW]), 0)

    def test_a_frame_is_asked_a_family_only_where_an_instrument_plays_its_highest_note(self):
        """The frame's family head is asked by the cells' rule: a frame whose highest note the engine rendered asks no
        family, one whose highest note an instrument played asks its family."""
        t = label([note(0, 10, 72, "guitar", voice(0.3), 3), note(0, 20, 60, "piano")]).window(0, 20)
        self.assertEqual([int(t["family"][f]) for f in (3, 15)], [-1, F["piano"]])

    def test_a_note_is_heard_as_its_cells_say_by_their_salience(self):
        """A note is named by its cells' say, each by its salience, over the cells among its frame's VOICE_CELLS most
        salient; the lines give the share named right, by family and under another note, the waves' and the genes'
        miss; and the surest name SURE of a held-out family's notes stay under is the measure. The names are read on
        recorded notes and the waves and genes on the engine's, a loop each, the model saying the same of both."""
        train.FAMILY_HOLDOUT = F["guitar"]
        events = [note(0, 20, 72, "piano"), note(0, 20, 40, "bass"), note(20, 40, 60, "voice")]
        events += [note(40 + 10 * i, 50 + 10 * i, 55, "guitar") for i in range(21)]
        engine = [note(0, 20, 72, "piano", voice(0.2), 4), note(0, 20, 40, "bass", voice(0.6), 3), note(20, 40, 60, "voice", voice(0.8), 1)]
        frames = 256  # one window, the model's scores its frames
        model = Said(frames)
        model.say(0, 10, 72, 9.0, "piano", 4, 9.0)  # salience and each score near one: the gene a whole
        model.say(10, 20, 72, -1.0, "synth", 1, -9.0)  # a quarter as salient: three parts piano to one synth
        model.say(0, 20, 40, 9.0, "piano", 3, 0.0)  # the bass, under the piano, named wrong on its own wave
        model.say(30, 40, 60, 2.0, "voice", 1, 9.0)
        model.say(20, 30, 60, 5.0, "synth", 0, -9.0)  # louder, under thirteen louder pitches no note sounds in: not among the cells kept
        for m in range(80, 93):
            model.say(20, 30, m, 5.0 + m)
        for i in range(21):  # the held-out family's notes, each surer of a piano than the last
            model.say(40 + 10 * i, 50 + 10 * i, 55, 9.0, "piano")
            model.y[0, 40 + 10 * i:50 + 10 * i, CFG.slice("pitchfamily")][:, F["synth"] * ripmodels.PITCHES + 55 - LOW] = 9.0 - 0.5 * i
        frs, tgs, notes = train.validation([(Frames(frames), label(events, frames)), (Frames(frames), label(engine, frames))], frames, 4)
        v = train.evaluate(model, frs, tgs, "cpu", 24, notes)["voices"]
        self.assertEqual((round(v["families"][0], 6), v["families"][1]), (round(2 / 3, 6), 3))
        self.assertEqual(v["by"], [("piano", 1.0, 1), ("voice", 1.0, 1), ("bass", 0.0, 1)])
        self.assertEqual(v["under"], (0.0, 1))
        self.assertAlmostEqual(v["waves"], 1.0)
        # the piano's gene 0.2 heard as 0.79, the bass's 0.6 as 0.5, the voice's 0.8 as 1, each over the genes' RMS
        salience = torch.sigmoid(torch.tensor([9.0, -1.0]))
        piano = float((salience[0] * 1.0 + salience[1] * 0.0) / salience.sum())
        want = np.mean([abs(piano - 0.2), 0.1, 0.2]) / np.sqrt(ripmodels.VOICE_GENES)
        self.assertAlmostEqual(v["genes"], want, places=3)
        count, reach, median, past, right = v["held"]
        shares = sorted(1 / (1 + np.exp(-0.5 * i)) for i in range(21))  # a piano's share against the synth's, the rest nothing
        self.assertEqual(count, 21)
        self.assertAlmostEqual(reach, float(np.quantile(shares, train.SURE)), places=3)
        self.assertAlmostEqual(median, float(np.median(shares)), places=3)
        self.assertEqual((round(past, 6), right), (round(2 / 3, 6), 0.5))  # the voice and the bass, named wrong, are surer than they reach

    def test_a_line_reads_the_names_loss_a_cell_beside_their_shares_and_the_notes_with_the_shares_divided_out(self):
        """Under the names' prior, each family's share of the cells fixed windows ask a name of, a line gives the names'
        loss as a mean over the cells asked, a window that asks none adding nothing, beside the loss of the shares
        alone, their entropy on the cells they were counted on; and the share of the notes named right with each
        name's say over its share, where the commoner name outvoted a note's own."""
        frames = 64
        model = Said(frames)
        model.say(0, 30, 72, 9.0, "piano")
        model.say(0, 10, 60, 9.0)  # a guitar's note the cells give 0.73 to the piano and 0.27 to the guitar
        for family, score in (("piano", 1.0), ("guitar", 0.0)):
            model.y[0, 0:10, CFG.slice("pitchfamily")][:, F[family] * ripmodels.PITCHES + 60 - LOW] = score
        recorded = label([note(0, 30, 72, "piano"), note(0, 10, 60, "guitar")], frames)
        engine = label([note(0, 30, 50, "piano", voice(0.2), 4)], frames)  # asks no name
        frs, tgs, notes = train.validation([(Frames(frames), recorded), (Frames(frames), engine)], frames, 4)
        prior = train.shares(tgs)
        self.assertEqual([round(float(x), 6) for x in prior[[F["piano"], F["guitar"]]]], [0.75, 0.25])
        heard = train.evaluate(model, frs, tgs, "cpu", 24, notes, prior=prior)
        v, guitar = heard["voices"], -math.log(1 / (1 + math.e))
        self.assertAlmostEqual(v["cells"][0], guitar / 4, places=4)
        self.assertAlmostEqual(heard["pitchfamily"], guitar / 8, places=4)  # the loss among the parts, a mean over windows
        self.assertAlmostEqual(v["cells"][1], -(0.75 * math.log(0.75) + 0.25 * math.log(0.25)), places=6)
        self.assertEqual((v["families"], v["by"]), ((0.5, 2), [("piano", 1.0, 1), ("guitar", 0.0, 1)]))
        self.assertEqual(v["even"], (1.0, [("piano", 1.0), ("guitar", 1.0)]))

    def test_the_weight_file_carries_the_heads_and_the_measure(self):
        """The file names the heads of what plays each pitch after the cents, a value a pitch each, states the layout
        of the frames it hears as a constant after the heads, and carries the measure as a frame head whose weights
        are zero and whose bias is the measure."""
        model = ripmodels.PitchNet(CFG)
        model.sure.fill_(0.75)
        with tempfile.TemporaryDirectory() as d:
            ripmodels.export(model, os.path.join(d, "notes.bin"))
            heads, constants, tensors = exported(os.path.join(d, "notes.bin"), 4 + 16 + len(ripmodels._cells_header(model)))
        self.assertEqual(constants, [("layout", float(ripmodels.LAYOUT))])
        p = ripmodels.PITCHES
        self.assertEqual(heads[4:8], [("cents", 2 * p), ("pitchfamily", ripmodels.NAMES * p), ("pitchwave", ripmodels.WAVES * p), ("pitchvoice", ripmodels.VOICE_GENES * p)])
        self.assertEqual(heads[-1], ("sure", 1))
        frame = sum(n for k, n in heads[8:])
        self.assertEqual(tensors["frameout.weight"].shape, (frame, model.frame.in_features))
        self.assertEqual((float(np.abs(tensors["frameout.weight"][-1]).max()), float(tensors["frameout.bias"][-1])), (0.0, 0.75))
        self.assertEqual(tensors["cellout.weight"].shape[0], sum(n for _, n in heads[:8]) // p)

    def test_a_merge_refuses_files_that_disagree_on_having_a_measure(self):
        """A file that never measured holds zero, which is no measure: files that all carry one merge to their mean,
        files of which only some do are refused by name, since the mean would be no run's, --sure gives such a merge
        its measure, and a merge of files with none carries none."""
        with tempfile.TemporaryDirectory() as d:
            files, out = [os.path.join(d, name) for name in ("held.pt", "more.pt", "none.pt")], os.path.join(d, "out.bin")
            for file, sure in zip(files, (0.2, 0.4, 0.0)):
                model = ripmodels.PitchNet(CFG)
                model.sure.fill_(sure)
                torch.save({"model": model.state_dict(), "layout": ripmodels.LAYOUT, "cfg": asdict(CFG)}, file)

            def merged(*argv) -> float:
                with mock.patch.object(sys, "argv", ["average.py", "--out", out, *argv]), contextlib.redirect_stdout(io.StringIO()):
                    average.main()
                with open(out, "rb") as f:
                    return struct.unpack("<f", f.read()[-12:-8])[0]  # the last tensor's last value, under the checksum
            self.assertAlmostEqual(merged(*files[:2]), 0.3, places=6)
            with self.assertRaises(SystemExit) as refused:
                merged(*files)
            self.assertTrue(all(file in str(refused.exception) for file in files), refused.exception)
            self.assertAlmostEqual(merged("--sure", "0.25", *files), 0.25, places=6)
            self.assertEqual(merged(files[2]), 0.0)


def corpus(d, labels, frames=64, sound=None, **manifest):
    """a corpus on disk of loops of silence, or of the frames sound gives a label, a label each; manifest, what its
    manifest states over MANIFEST"""
    with open(os.path.join(d, "corpus.json"), "w") as f:
        json.dump({**MANIFEST, "loops": len(labels), "waves": ["sine", "saw", "square", "string", "modal"], **manifest}, f)
    for i, lab in enumerate(labels):
        with open(os.path.join(d, f"loop_{i:03d}.bands"), "wb") as f:
            f.write(struct.pack("<II", frames, ripmodels.VALUES) + (sound(lab).tobytes() if sound else bytes(4 * frames * ripmodels.VALUES)))
        with open(os.path.join(d, f"loop_{i:03d}.json"), "w") as f:
            json.dump(lab, f)


def run(*flags, steps=1) -> str:
    """steps of train.py at the smallest shape unless flags name another, and what it printed; on the CPU whatever
    the machine has, as every tensor a test builds is there"""
    argv = ["train.py", "--steps", str(steps), "--batch", "1", "--window", "32", "--dim", "8", "--heads", "2", "--layers", "1", "--ffn", "16", "--attention-window", "4", "--device", "cpu", *flags]
    with mock.patch.object(sys, "argv", argv), contextlib.redirect_stdout(io.StringIO()) as said:
        train.main()
    return said.getvalue()


def exported(path: str, shape: int) -> tuple:
    """a weight file's heads, constants and tensors, after the bytes that state its model's shape"""
    with open(path, "rb") as f:
        body = f.read()
    at = shape

    def take(fmt):
        nonlocal at
        v = struct.unpack_from("<" + fmt, body, at)
        at += struct.calcsize("<" + fmt)
        return v if len(v) > 1 else v[0]

    def name():
        nonlocal at
        n = take("H")
        at += n
        return body[at - n:at].decode()

    heads, constants, tensors = [(name(), take("I")) for _ in range(take("I"))], [(name(), take("f")) for _ in range(take("I"))], {}
    for _ in range(take("I")):
        k, dims = name(), [take("I") for _ in range(take("B"))]
        tensors[k] = np.frombuffer(body, "<f4", int(np.prod(dims)), at).reshape(dims)
        at += 4 * int(np.prod(dims))
    return heads, constants, tensors


def handed(*flags, steps=1) -> list:
    """the batches a run hands its device, a step's each: its frames and its targets; the run numbers its voices'
    genes from none, as a process of its own does, since a cell's pitchvoice is a row of them"""
    seen, real = [], train.losses

    def losses(model, x, t):
        if torch.is_grad_enabled():  # a step's, not a score's
            seen.append((x, t))
        return real(model, x, t)
    with mock.patch.object(train, "losses", losses), mock.patch.object(train, "GENES", array.array("f")):
        run(*flags, steps=steps)
    return seen


def same(a: list, b: list) -> bool:
    """whether two runs' batches are equal tensor for tensor"""
    return len(a) == len(b) and all(torch.equal(x, y) and t.keys() == u.keys() and all(torch.equal(t[k], u[k]) for k in t) for (x, t), (y, u) in zip(a, b))


def marks(frames, at) -> list:
    """a target of frames frames marked a frame either side of each frame in at"""
    out = np.zeros(frames, np.uint8)
    for f in at:
        out[max(f - 1, 0):f + 2] = 1
    return out.tolist()


class Heard(torch.nn.Module):
    """a frame model that says what a test wrote into its scores"""

    def __init__(self, frames):
        super().__init__()
        self.cfg = ripmodels.Config()
        self.y = torch.full((1, frames, self.cfg.out_size), -9.0)

    def forward(self, x):
        return self.y[:, :x.shape[1]]


class TheBeatAndTheBarLine(unittest.TestCase):
    def test_a_rendered_loop_is_asked_the_beats_and_lines_its_label_lists(self):
        """A rendered loop's beats and bar lines are those its label lists, wherever its tempo and its start put them,
        a bar line past frame 0 after a pickup, each marked a frame either side; it is asked over all its frames but
        the last two, which a beat at its end, unlisted, would mark; a window takes its share of them."""
        frames, beats, lines = 365, [0, 51, 103, 156, 208, 261, 313], [51, 208]  # 3/4 from a beat's pickup, slowing
        lab = label([], frames, bpm=100, bars=2, meter="3/4", beats=beats[::-1], downbeats=lines)
        t = lab.window(0, frames)
        self.assertEqual(t["beat"].tolist(), marks(frames, beats))
        self.assertEqual(t["downbeat"].tolist(), marks(frames, lines))
        self.assertEqual(t["metered"].tolist(), [1] * (frames - 2) + [0] * 2)
        part = lab.window(52, 155)
        for k in ("beat", "downbeat", "metered"):
            self.assertEqual(part[k].tolist(), t[k][52:155].tolist())

    def test_a_recording_is_asked_the_beats_its_label_lists(self):
        """A recording's beats and bar lines are those its label lists, as its list's beats file gave them, in any
        order, asked from its first beat's mark to its last's and nowhere else; one whose label lists none is asked
        nothing."""
        listed = label([note(0, 10, 60, "guitar")], 200, source="a.wav", beats=[155, 26, 69, 112], downbeats=[69]).window(0, 200)
        self.assertEqual(listed["beat"].tolist(), marks(200, [26, 69, 112, 155]))
        self.assertEqual(listed["downbeat"].tolist(), marks(200, [69]))
        self.assertEqual(listed["metered"].tolist(), [0] * 25 + [1] * (157 - 25) + [0] * (200 - 157))
        none = label([note(0, 10, 60, "guitar")], 200, source="b.wav").window(0, 200)
        self.assertEqual([int(none[k].sum()) for k in ("beat", "downbeat", "metered")], [0, 0, 0])

    def test_a_window_with_no_grid_of_its_own_is_asked_no_beat(self):
        """A window spliced of two clips and one real drums are laid under hold hits of another grid, and the padding
        past a loop's end holds none: each asks the beat and the bar line nothing, where a plain window asks its loop's."""
        frames, rng = 414, random.Random(1)  # two bars of 4/4 at 100 bpm
        fr, lab = Frames(frames), rendered([{"frame": 52, "end": 52, "drum": 0, "midi": 0, "vel": 0.8, "wave": -1, "family": F["drums"]}], frames, 2)
        _, spliced = train.shuffled(lambda rng: (fr, lab), 256, 2, rng)
        _, laid = train.sample(fr, lab, 0, 256, 2, (fr, lab, 0.0), rng)
        _, plain = train.sample(fr, lab, 200, 256, 2)
        self.assertEqual([int(t["metered"].sum()) for t in (spliced, laid)], [0, 0])
        self.assertEqual(plain["metered"].tolist(), [1] * (412 - 200) + [0] * (256 - 212))

    def test_the_two_heads_are_taught_as_posteriors(self):
        """Each head's loss is cross-entropy over the frames asked, a beat weighing as a frame without one: a head
        that says everywhere the share of those frames a beat marks scores that share's entropy, and no lower saying
        more or less, which is what audio reads a posterior for. Both count whole in the total."""
        frames = 414  # two bars of 4/4 at 100 bpm in a window of 512: 412 frames asked, 23 in a beat's mark and 5 in a line's
        frs, tgs, _ = train.validation([(Frames(frames), rendered([], frames, 2))], 512, 2)
        model = Heard(512)

        def loss(beat, downbeat):
            model.y[..., model.cfg.slice("beat")], model.y[..., model.cfg.slice("downbeat")] = beat, downbeat
            return {k: v.item() for k, v in train.losses(model, frs[0], tgs[0]).items()}
        entropy = lambda p: -(p * np.log(p) + (1 - p) * np.log(1 - p))
        odds = lambda p: float(np.log(p / (1 - p)))
        at = loss(odds(23 / 412), odds(5 / 412))
        self.assertAlmostEqual(at["beat"], entropy(23 / 412), places=5)
        self.assertAlmostEqual(at["downbeat"], entropy(5 / 412), places=5)
        for nudge in (-0.2, 0.2):
            off = loss(odds(23 / 412) + nudge, odds(5 / 412) + nudge)
            self.assertGreater(off["beat"], at["beat"])
            self.assertGreater(off["downbeat"], at["downbeat"])
            self.assertAlmostEqual(off["total"] - at["total"], off["beat"] - at["beat"] + off["downbeat"] - at["downbeat"], places=5)

    def test_a_line_scores_each_heads_peaks_and_says_where_none_is_asked(self):
        """A held-out or validation line gives each head's F1 at its peaks over a half among the frames asked, a
        peak right within four frames of a beat the labels give, as the strikes' is. Over a corpus that lists no
        beat it says none is asked and gives neither head's loss, which over no frame would read as a perfect one."""
        frames = 414  # two bars of 4/4 at 100 bpm: beats at 0, 52, 103, 155, 207, 258, 310 and 362, lines at 0 and 207
        loop, recording = rendered([], frames, 2), label([note(0, 10, 60, "guitar")], frames, source="a.wav")
        model = Heard(512)
        beat, downbeat = model.cfg.slice("beat").start, model.cfg.slice("downbeat").start
        model.y[0, [0, 54, 103, 155, 180, 258, 310, 413], beat] = 9.0  # six beats heard, one two frames late; one that is none; one past the frames asked
        model.y[0, 362, beat] = -0.1  # and one under a half
        model.y[0, 207, downbeat] = 9.0
        v = train.evaluate(model, *train.validation([(Frames(frames), loop)], 512, 2)[:2], "cpu")
        self.assertAlmostEqual(v["beats"][0], 2 * (6 / 7) * (6 / 8) / (6 / 7 + 6 / 8))
        self.assertAlmostEqual(v["beats"][1], 2 * 1 * (1 / 2) / (1 + 1 / 2))
        none = train.evaluate(model, *train.validation([(Frames(frames), recording)], 512, 2)[:2], "cpu")
        self.assertEqual((none["beats"], "beat" in none, "downbeat" in none, "onset" in none), (None, False, False, True))
        with tempfile.TemporaryDirectory() as d:
            os.mkdir(os.path.join(d, "recordings"))
            corpus(d, [{"bpm": 100, "bars": 1, "beats": [0, 52], "downbeats": [0], "events": []}] * 2)
            corpus(os.path.join(d, "recordings"), [{"source": "a.wav", "events": [note(0, 10, 60, "guitar")]}])
            said = run("--corpus", d, "--out", os.path.join(d, "out.bin"), "--holdout", "1", "--validate", os.path.join(d, "recordings")).splitlines()
        held, validation = (next(line for line in said if line.startswith(f"step 1 {name} ")) for name in ("held-out", "validation"))
        self.assertRegex(held, r", beats' F1 \d\.\d{3}, bar lines' \d\.\d{3}, .*\(.* beat \d\.\d{3} downbeat \d\.\d{3}\)")
        self.assertIn(", no beat or bar line asked, ", validation)
        self.assertNotIn("beat ", re.search(r"\((onset [^)]*)\)", validation)[1])

    def test_init_grows_the_heads_and_carries_every_other_weight(self):
        """A frame model from before a head added later starts a run through --init: the run grows the heads after its
        own, every weight it had carried over, so after a step at a rate of 0 every weight it had is the start's to the bit
        and every output it had the start's within what the wider output layer's sums give, and the weight file lists
        the heads in order; a notes model has none of what is struck nor of a kit's pieces."""
        x = torch.randn(1, 40, 2 * ripmodels.INPUTS, generator=torch.Generator().manual_seed(1))
        head = lambda name, size: struct.pack("<H", len(name)) + name.encode() + struct.pack("<I", size)
        layout = struct.pack("<IH", 1, 6) + b"layout" + struct.pack("<f", ripmodels.LAYOUT)
        names = [k for k, _ in ripmodels.HEADS]
        for first in ("beat", "struck", "tom"):
            grew = ", ".join(names[names.index(first):])
            with self.subTest(grown=grew), tempfile.TemporaryDirectory() as d:
                at = lambda name: os.path.join(d, name)
                old = ripmodels.Config(dim=8, heads=2, layers=1, ffn=16, window=4, outputs=heads_before(first))
                start = ripmodels.FrameModel(old).eval()
                corpus(d, [{"bpm": 120, "bars": 1, "events": [note(0, 10, 60, "piano"), hit(20, 0)]}])
                torch.save({"model": start.state_dict(), "layout": ripmodels.LAYOUT, "cfg": asdict(old)}, at("old.pt"))
                said = run("--corpus", d, "--out", at("new.bin"), "--init", at("old.pt"), "--checkpoint", at("new.pt"), "--lr", "0")
                after = torch.load(at("new.pt"))
                with open(at("new.bin"), "rb") as f:
                    body = f.read()
                self.assertIn(f"its heads but {grew}, which start fresh", said)
                self.assertEqual([tuple(h) for h in after["cfg"]["outputs"]], ripmodels.HEADS)
                grown = ripmodels.FrameModel(ripmodels.shape(after["cfg"])).eval()
                grown.load_state_dict(after["model"])
                with torch.no_grad():
                    was, now = start(x), grown(x)
                self.assertEqual(now.shape[-1], ripmodels.Config().out_size)
                self.assertTrue(all(torch.equal(after["model"][k][:len(t)], t) for k, t in start.state_dict().items()))
                self.assertTrue(torch.allclose(now[..., :old.out_size], was, rtol=0, atol=1e-6))
                listed = b"".join(head(k, n) for k, n in ripmodels.HEADS[names.index("family"):])
                self.assertIn(listed + layout + struct.pack("<I", len(after["model"])), body)
        self.assertFalse({"struck", "struckvel", *ripmodels.KIT} & set(dict(ripmodels.PITCHNET_HEADS)))

    def test_init_carries_each_head_by_its_name_wherever_the_start_laid_it(self):
        """A frame model whose heads are this run's in another order, one short and with one this run has no more starts
        a run through --init: each head both have keeps its rows of the output layer to the bit, so says what the start's
        did as near as a row's place in the layer lets a sum round, the line names what starts fresh and what is left
        behind, and a start whose head is of another size is refused."""
        x = torch.randn(1, 40, 2 * ripmodels.INPUTS, generator=torch.Generator().manual_seed(1))
        heads = [h for h in ripmodels.HEADS if h[0] != "downbeat"]
        with tempfile.TemporaryDirectory() as d:
            at = lambda name: os.path.join(d, name)
            had = ripmodels.Config(dim=8, heads=2, layers=1, ffn=16, window=4, outputs=heads[5:] + [("gone", 3)] + heads[:5])
            start = ripmodels.FrameModel(had).eval()
            corpus(d, [{"bpm": 120, "bars": 1, "events": [note(0, 10, 60, "piano"), hit(20, 0)]}])
            torch.save({"model": start.state_dict(), "layout": ripmodels.LAYOUT, "cfg": asdict(had)}, at("old.pt"))
            said = run("--corpus", d, "--out", at("new.bin"), "--init", at("old.pt"), "--checkpoint", at("new.pt"), "--lr", "0")
            self.assertIn("its heads but downbeat, which start fresh, and without its gone, which this run's model has none of", said)
            after = torch.load(at("new.pt"))
            self.assertEqual([tuple(h) for h in after["cfg"]["outputs"]], ripmodels.HEADS)
            grown = ripmodels.FrameModel(ripmodels.shape(after["cfg"])).eval()
            grown.load_state_dict(after["model"])
            with torch.no_grad():
                was, now = start(x), grown(x)
            for k, _ in heads:
                for rows in ("out.weight", "out.bias"):
                    self.assertTrue(torch.equal(after["model"][rows][grown.cfg.slice(k)], start.state_dict()[rows][had.slice(k)]), (k, rows))
                self.assertTrue(torch.allclose(now[..., grown.cfg.slice(k)], was[..., had.slice(k)], rtol=0, atol=1e-6), k)
            wider = ripmodels.Config(**{**asdict(had), "outputs": [("pitch", ripmodels.PITCHES + 1) if k == "pitch" else (k, n) for k, n in had.outputs]})
            torch.save({"model": ripmodels.FrameModel(wider).state_dict(), "layout": ripmodels.LAYOUT, "cfg": asdict(wider)}, at("wider.pt"))
            with self.assertRaises(SystemExit) as err:
                run("--corpus", d, "--out", at("no.bin"), "--init", at("wider.pt"))
            self.assertIn("holds a model of", str(err.exception))

    def test_a_probe_trains_the_heads_it_names_alone_on_a_frame_model_held_as_it_was(self):
        """--probe on a frame model started from one without the heads trained, the beat and the downbeat by itself or
        those it names, pieces a kit's, trains their rows of the output layer and holds the rest: the file it exports,
        its last step's, holds every other weight of the start's file, its every other output is the start's within
        what the wider output layer's sums give, every other head's loss its lines print is the start's at every step,
        and the heads trained say something else. A head the model lacks, or heads of two output layers, are refused."""
        shape = dict(dim=8, heads=2, layers=1, ffn=16, window=4)
        x = torch.randn(1, 40, 2 * ripmodels.INPUTS, generator=torch.Generator().manual_seed(1))
        for first, words, trained in (("beat", ["--probe"], {"beat", "downbeat"}), ("struck", ["--probe", "struck,struckvel"], {"struck", "struckvel"}),
                                      ("tom", ["--probe", "pieces"], set(ripmodels.KIT)), ("crash", ["--probe", "crash,ride,bell"], set(ripmodels.CYMBALS)),
                                      ("clap", ["--probe", "clap"], {"clap"})):
            old = ripmodels.Config(**shape, outputs=heads_before(first))
            start = ripmodels.FrameModel(old).eval()
            with tempfile.TemporaryDirectory() as d:
                at = lambda name: os.path.join(d, name)
                corpus(d, [{"bpm": 100, "bars": 1, "events": [note(0, 10, 60, "piano"), hit(20, 0, key=36), hit(26, key=39), hit(33, key=45), hit(40, 2, key=46)]}] * 2)
                torch.save({"model": start.state_dict(), "layout": ripmodels.LAYOUT, "cfg": asdict(old)}, at("old.pt"))
                run("--corpus", d, "--out", at("start.bin"), "--init", at("old.pt"), "--lr", "0")  # the start's file, the new rows as grown
                said = run("--corpus", d, "--out", at("probed.bin"), "--init", at("old.pt"), *words, "--lr", "0.01", "--holdout", "1", "--every", "1", steps=3)
                with self.assertRaisesRegex(SystemExit, "no head tempo in this model"):
                    run("--corpus", d, "--out", at("no.bin"), "--init", at("old.pt"), "--probe", "struck,tempo")
                (heads, _, was), (_, _, now) = exported(at("start.bin"), 48), exported(at("probed.bin"), 48)
                held = train.evaluate(start, *train.validation(train.load_corpus(d)[1][1:], 32, 2)[:2], "cpu")
            self.assertIn("a probe: exporting its last step, 3", said)
            lines = [re.search(r"\((onset [^)]*)\)", line)[1].split() for line in said.splitlines() if " held-out " in line]
            self.assertEqual([{k: v for k, v in zip(p[::2], p[1::2]) if k in dict(old.outputs)} for p in lines],
                             [{k: f"{v:.3f}" for k, v in held.items() if k in dict(old.outputs)}] * 3)
            self.assertEqual(heads, ripmodels.HEADS)
            model = ripmodels.FrameModel(ripmodels.Config(**shape)).eval()
            for k, t in ripmodels.tensors(model):
                t.copy_(torch.from_numpy(now[k].copy()))
            rows = train.rows(model)
            with torch.no_grad():
                said_by, says = start(x), model(x)
            self.assertTrue(torch.allclose(says[..., :old.out_size], said_by, rtol=0, atol=1e-6))
            for k in was:
                moved = np.zeros(len(was[k]), bool)
                if k.startswith("out."):
                    for h in trained:
                        moved[rows[h][1]] = True
                with self.subTest(first=first, tensor=k):
                    self.assertTrue(np.array_equal(now[k][~moved], was[k][~moved]))
                    self.assertFalse(moved.any() and any(np.array_equal(now[k][rows[h][1]], was[k][rows[h][1]]) for h in trained))
        with self.assertRaisesRegex(SystemExit, "lie over several output layers"):
            train.probe(ripmodels.PitchNet(CFG), "onset,pitchfamily")

    def test_a_family_unasked_has_no_term_and_its_rows_stay_zero(self):
        """--family-unasked on a frame model grown from the nine heads before the family: the step's loss has no
        family term, and after three steps of a free body the family's rows of the output layer are zero."""
        old = ripmodels.Config(dim=8, heads=2, layers=1, ffn=16, window=4, outputs=heads_before("family"))
        before = ripmodels.FrameModel(old).state_dict()
        with tempfile.TemporaryDirectory() as d:
            at = lambda name: os.path.join(d, name)
            corpus(d, [{"bpm": 100, "bars": 1, "events": [note(0, 10, 60, "piano")]}])
            torch.save({"model": before, "layout": ripmodels.LAYOUT, "cfg": asdict(old)}, at("old.pt"))
            said = run("--corpus", d, "--out", at("new.bin"), "--init", at("old.pt"), "--checkpoint", at("new.pt"), "--family-unasked", "--lr", "0.01", steps=3)
            after = torch.load(at("new.pt"))["model"]
        self.assertIn(f"its heads but {', '.join(k for k, _ in ripmodels.HEADS[len(old.outputs):])}, which start fresh", said)
        last = next(line for line in said.splitlines() if line.startswith("step 3 loss "))
        self.assertIn(" downbeat ", last)
        self.assertNotIn("family", last)
        family = ripmodels.Config().slice("family")
        self.assertEqual([after[k][family].abs().sum().item() for k in ("out.weight", "out.bias")], [0, 0])
        self.assertFalse(all(torch.equal(after[k], v) for k, v in before.items() if not k.startswith("out.")))


class WhatIsStruck(unittest.TestCase):
    """The frame model's struck and struckvel heads, and the hits a corpus's labels leave out"""

    KIT = [{"genes": [0.5] * 13, "band": 120}]  # a kit drawn from the genome, whose pieces name no line

    def test_what_is_struck_is_asked_at_every_frame_of_every_window(self):
        """A hit of a line, a strike of no line and a kit's strike are struck, each marked a frame either side, and no
        note is; the head is asked at every frame a window holds, a kit's loop's and a placed recording's among them,
        a strike weighing as a hit does in the drums head."""
        loop = label([hit(10, 0), hit(30), note(50, 60, 60, "piano", voice(0.1), 1), hit(70, piece=0)], 100, kit=self.KIT)
        sung = label([note(20, 40, 52, "voice"), hit(60)], 100, source="a.wav", placed=True, reach=3)
        t = [train.targets(Frames(100), lab, 0, 128) for lab in (loop, sung)]
        self.assertEqual([x["struck"].tolist() for x in t], [marks(100, at) + [0] * 28 for at in ([10, 30, 70], [60])])
        model = Heard(128)
        model.y = torch.zeros(2, 128, model.cfg.out_size)  # every score a half
        x, batch = train.stack([(np.zeros((128, 1), np.float32), tg) for tg in t])
        self.assertAlmostEqual(train.losses(model, x, batch)["struck"].item(), math.log(2) * (188 + train.STRUCK_POS * 12) / 200, places=5)

    def test_how_hard_is_asked_on_a_strikes_frames_where_its_label_says(self):
        """The struckvel head is asked the velocity of a strike on its frame and one either side, of two there the
        louder's, and nothing where the label gives none; its loss is the squared miss, in a laid or a spliced strike's
        window none."""
        lab = label([hit(10, 0, 0.4), hit(10, 2, 0.6), hit(12, 2, 0.2), hit(30, -1, 0.5), hit(50, 1, -1)], 64)
        t = train.targets(Frames(64), lab, 0, 64)
        self.assertEqual(np.flatnonzero(t["struckask"]).tolist(), [9, 10, 11, 12, 13, 29, 30, 31])
        np.testing.assert_allclose(t["struckvel"][[9, 10, 11, 12, 13, 29, 30, 31]], [0.6] * 3 + [0.2] * 2 + [0.5] * 3)
        model = Heard(64)
        model.y[..., model.cfg.slice("struckvel")] = 0.0  # a half
        frs, tgs, _ = train.validation([(Frames(64), lab)], 64, 2)
        self.assertAlmostEqual(train.losses(model, frs[0], tgs[0])["struckvel"].item(), (3 * 0.1 ** 2 + 2 * 0.3 ** 2) / 8, places=6)

    def test_a_laid_or_spliced_strike_counts_where_it_stands_out_of_a_line_or_of_none(self):
        """A strike of drums laid over a loop, or spliced beside another clip, is struck and an onset where it stands
        out of what else sounds, a line's hit or a strike of no line alike, and only a line's hit is a drum's; one
        under the rest is neither. How hard goes unasked, and a hit its label left out asks nothing where it falls."""
        n, e = train.CHUNK, np.zeros((train.CHUNK, ripmodels.VALUES))
        for f, level in ((20, 100.0), (40, 100.0), (60, 1e-3)):
            e[f:f + 2, ripmodels.BANDS + 150:ripmodels.BANDS + 180] = level
        drums, quiet = Frames(n), Frames(n)
        drums.fr[:], quiet.fr[:] = np.log1p(e), 0.01
        struck, loop = train.Label({"events": [hit(20), hit(40, 1), hit(60)]}, n, MANIFEST, [70]), label([], n)
        _, laid = train.sample(quiet, loop, 0, n, 2, (drums, struck, 0.0), random.Random(1))
        turn = itertools.cycle([(drums, struck), (quiet, loop)])
        _, spliced = train.shuffled(lambda rng: next(turn), n, 2, random.Random(1))
        for t in (laid, spliced):
            self.assertEqual([t[k].tolist() for k in ("struck", "onset", "left")], [marks(n, [20, 40])] * 2 + [marks(n, [70])])
            self.assertEqual(t["drums"].T.tolist(), [[0] * n, marks(n, [40]), [0] * n])
            self.assertFalse(t["struckask"].any())

    def test_a_hit_a_label_left_out_asks_what_hears_a_strike_nothing(self):
        """A hit a corpus's left.tsv lists, which its loop's label leaves out as drawing no sound, asks the onset, drums,
        struck and struckvel heads nothing on its frame and one either side, whatever they say there, and
        every other head what it was; a peak there is none a line reads, and a run says how many frames it covers."""
        with tempfile.TemporaryDirectory() as d:
            corpus(d, [{"events": [hit(8, 0)]}, {"events": [hit(8, 0), hit(32, 0), note(40, 60, 60, "piano")]}])
            with open(os.path.join(d, "left.tsv"), "w") as f:
                f.write("loop\tsource\tsec\tframe\tkey\tdrum\tvel\twhy\trise\n"
                        "loop_001\ta.wav\t0.2\t20\t44\t2\t0.4\tno sound\t1e-05\nloop_001\ta.wav\t0.7\t63\t44\t2\t0.4\tno sound\t1e-05\n")
            with contextlib.redirect_stdout(io.StringIO()) as said:
                _, loops = train.load_corpus(d)
        self.assertEqual(said.getvalue(), f"2 hits of {d} left out of its labels: 5 frames ask what hears a strike nothing\n")
        self.assertEqual([lab.left.tolist() for _, lab in loops], [[], [19, 20, 21, 62, 63]])
        fr, lab, model = Frames(64), loops[1][1], Heard(64)
        frs, tgs, _ = train.validation([(fr, lab)], 64, 2)
        model.y = torch.randn(1, 64, model.cfg.out_size, generator=torch.Generator().manual_seed(1))
        was = {k: v.item() for k, v in train.losses(model, frs[0], tgs[0]).items()}
        for head in ("onset", "drums", "struck", "struckvel"):
            model.y[0, [19, 20, 21, 62, 63], model.cfg.slice(head).start] = 9.0
        self.assertEqual({k: v.item() for k, v in train.losses(model, frs[0], tgs[0]).items()}, was)
        model.y[..., model.cfg.slice("struck")] = -9.0
        model.y[0, [8, 20, 32], model.cfg.slice("struck").start] = 9.0
        self.assertEqual(train.evaluate(model, frs, tgs, "cpu")["hits"][0], 1.0)

    def test_a_line_reads_the_heads_peaks_against_what_is_struck_or_a_minute_where_nothing_is(self):
        """A held-out or validation line gives the struck head's F1 at its peaks over the score its weight puts at a
        posterior of a half, a peak right within four frames of something struck; over a corpus where nothing is
        struck, its peaks a minute, and where no label says how hard, no loss of that head's."""
        frames, model = 414, Heard(512)
        loop, recording = label([hit(20, 0), hit(100), hit(200, piece=0), hit(300, 2)], frames, kit=self.KIT), label([note(0, 10, 60, "guitar")], frames, source="a.wav")
        at = model.cfg.slice("struck").start
        model.y[0, [20, 101, 250], at] = 9.0  # two right, one that is none
        model.y[0, 350, at] = math.log(train.STRUCK_BAR / (1 - train.STRUCK_BAR)) - 0.1  # one under the bar
        v, none = (train.evaluate(model, *train.validation([(Frames(frames), lab)], 512, 2)[:2], "cpu") for lab in (loop, recording))
        self.assertAlmostEqual(v["hits"][0], 2 * (2 / 3) * (2 / 4) / (2 / 3 + 2 / 4))
        self.assertEqual((none["hits"][0], "struckvel" in v, "struckvel" in none), (None, True, False))
        self.assertAlmostEqual(none["hits"][1], 3 / frames * 60 * ripmodels.RATE / ripmodels.HOP)
        with tempfile.TemporaryDirectory() as d:
            os.mkdir(os.path.join(d, "recordings"))
            corpus(d, [{"bpm": 100, "bars": 1, "events": [hit(8 * k, k % 3) for k in range(8)]}] * 2)
            corpus(os.path.join(d, "recordings"), [{"source": "a.wav", "events": [note(0, 10, 60, "guitar")]}])
            said = run("--corpus", d, "--out", os.path.join(d, "out.bin"), "--holdout", "1", "--validate", os.path.join(d, "recordings")).splitlines()
        held, validation = (next(line for line in said if line.startswith(f"step 1 {name} ")) for name in ("held-out", "validation"))
        self.assertRegex(held, r", struck's F1 \d\.\d{3}[;(].* struck \d\.\d{3} struckvel \d\.\d{3}")
        self.assertRegex(validation, r", nothing struck, struck's peaks \d+\.\d a minute \(.* struck \d\.\d{3}")


class AKitsPieces(unittest.TestCase):
    """The frame model's heads of a recorded kit's pieces, asked where a label names its hits' keys"""

    def test_a_hits_key_names_its_piece_and_a_label_that_names_none_asks_the_pieces_nothing(self):
        """A recorded kit's hit marks its piece by its key, a frame either side as its strike: a closed, pedaled or open
        hat the hat's, a ride, its bell or a crash the cymbal's and its own beside it, a clap the clap's, and a kick and a snare's head, rim
        or cross-stick none. Three pieces, as six heads named E-GMD's test takes' open hat 0.183, crash 0.250 and
        cross-stick 0.204 right on a model never taught them, and three its tom 0.699, hat 0.822 and cymbal 0.729. A label
        that names a key asks them at every frame, one that names none at none."""
        keys = [36, 38, 40, 37, 39, 45, 58, 42, 44, 26, 53, 55, 51]
        t = train.targets(Frames(120), label([hit(10 + 8 * k, key=key) for k, key in enumerate(keys)], 120), 0, 128)
        named = {39: "clap", 45: "tom", 58: "tom", 42: "hat", 44: "hat", 26: "hat", 53: "cymbal", 55: "cymbal", 51: "cymbal"}
        which = {53: "bell", 55: "crash", 51: "ride"}
        want = {p: marks(120, [10 + 8 * keys.index(k) for of in (named, which) for k in of if of[k] == p]) + [0] * 8 for p in ripmodels.KIT}
        self.assertEqual({p: t["pieces"][:, i].tolist() for i, p in enumerate(ripmodels.KIT)}, want)
        self.assertEqual(t["keyed"].tolist(), [1] * 120 + [0] * 8)
        bare = train.targets(Frames(120), label([hit(10, 0), hit(30)], 120), 0, 128)
        self.assertFalse(bare["pieces"].any() or bare["keyed"].any())

    def test_a_line_reads_each_lines_and_pieces_hits_found_and_named_right(self):
        """A held-out or validation line gives, for each of the drums head's three lines and each of a kit's pieces that
        has hits, their count, the share the struck head finds and the share its own head names, a peak within four
        frames as the struck head's F1 counts one, and its own head's F1; over labels that name no key the pieces are
        neither read nor given a loss."""
        frames, model = 414, Heard(512)
        keyed = label([hit(20, 0, key=36), hit(100, key=45), hit(150, key=45), hit(200, key=49), hit(300, 2, key=42)], frames)
        bare = label([hit(20, 0), hit(100), hit(150), hit(200), hit(300, 2)], frames)
        y, cfg = model.y[0], model.cfg
        y[[20, 100, 200, 300], cfg.slice("struck").start] = 9.0  # the tom at 150 not found
        y[20, cfg.slice("drums").start], y[300, cfg.slice("drums").start + 2] = 9.0, 9.0
        y[[100, 300], cfg.slice("tom").start] = 9.0  # one tom named right, the hat named a tom
        y[200, [cfg.slice("cymbal").start, cfg.slice("ride").start]] = 9.0  # the crash a cymbal, and which one named wrong
        v, none = (train.evaluate(model, *train.validation([(Frames(frames), lab)], 512, 2)[:2], "cpu") for lab in (keyed, bare))
        lines = [("kick", 1, 1.0, 1.0, 1.0), ("hihat", 1, 1.0, 1.0, 1.0)]
        self.assertEqual(v["named"], lines + [("tom", 2, 0.5, 0.5, 0.5), ("hat", 1, 1.0, 0.0, 0.0), ("cymbal", 1, 1.0, 1.0, 1.0), ("crash", 1, 1.0, 0.0, 0.0)])
        self.assertEqual((none["named"], [p for p in ripmodels.KIT if p in none], all(p in v for p in ripmodels.KIT)), (lines, [], True))
        with tempfile.TemporaryDirectory() as d:
            corpus(d, [{"events": [hit(8, 0, key=36), hit(20, key=45)]}] * 2)
            said = run("--corpus", d, "--out", os.path.join(d, "out.bin"), "--holdout", "1").splitlines()
        held = next(line for line in said if line.startswith("step 1 held-out "))
        self.assertRegex(held, r"; hits, found, named right, names' F1: kick 1 \d\.\d{3} \d\.\d{3} \d\.\d{3}, tom 1 \d\.\d{3} \d\.\d{3} \d\.\d{3} \(.* tom \d\.\d{3} hat \d\.\d{3} cymbal \d\.\d{3} crash \d\.\d{3} ride \d\.\d{3} bell \d\.\d{3} clap \d\.\d{3}\)")


    def test_a_clap_is_learned_by_its_head_alone(self):
        """--probe clap on a frame model of none, over made-up loops whose snare and clap are two bursts a third of the
        bands apart, a clap sometimes on a kick: the head names nine claps in ten of a loop held out and no snare or kick a
        clap, and every other head's loss is the start's to the last place its line prints."""
        rng = random.Random(3)
        def loop():
            return {"events": [e for at in range(8, 250, 12) for e in rng.choice(
                ([hit(at, 1, key=38)], [hit(at, key=39)], [hit(at, 0, key=36), hit(at, key=39)], [hit(at, 0, key=36)]))]}
        def sound(lab):
            e, rows = np.full((256, ripmodels.VALUES), 1e-4), {36: slice(20, 60), 38: slice(110, 150), 39: slice(210, 250)}
            for ev in lab["events"]:
                for plane in (0, ripmodels.BANDS):
                    e[ev["frame"]:ev["frame"] + 3, plane + rows[ev["key"]].start:plane + rows[ev["key"]].stop] += np.array([1, 0.4, 0.1])[:, None]
            return np.log1p(100 * e).astype(np.float32)
        old = ripmodels.Config(dim=32, heads=2, layers=1, ffn=32, window=4, outputs=heads_before("clap"))
        with tempfile.TemporaryDirectory() as d:
            at = lambda name: os.path.join(d, name)
            corpus(d, [loop() for _ in range(9)], 256, sound)
            torch.manual_seed(1)
            torch.save({"model": ripmodels.FrameModel(old).state_dict(), "layout": ripmodels.LAYOUT, "cfg": asdict(old)}, at("old.pt"))
            said = run("--corpus", d, "--out", at("out.bin"), "--init", at("old.pt"), "--probe", "clap", "--holdout", "1", "--dim", "32", "--ffn", "32",
                       "--window", "64", "--batch", "8", "--lr", "0.02", "--every", "150", steps=300)
        self.assertIn("its heads but clap, which start fresh", said)
        held = [line for line in said.splitlines() if " held-out " in line]
        clap, parts = re.search(r"clap (\d+) [\d.]+ ([\d.]+) ([\d.]+)", held[-1]), [re.search(r"\((onset [^)]*) clap [\d.]+\)", line)[1] for line in held]
        self.assertGreater(int(clap[1]), 4)
        self.assertGreater(min(float(clap[2]), float(clap[3])), 0.9)
        self.assertEqual(len(set(parts)), 1)


def sounding(frames, events) -> np.ndarray:
    """a loop's frames as a corpus stores them, each note's first eight harmonics in the band nearest each in both
    planes, louder over its first two frames"""
    e = np.zeros((frames, ripmodels.VALUES))
    for ev in events:
        for h in range(1, 9):
            band = round(3 * (ev["midi"] + 12 * np.log2(h) - ripmodels.BAND_LOWEST))
            if band < ripmodels.BANDS:
                for at in (band, ripmodels.BANDS + band):
                    e[ev["frame"]:ev["end"], at] += 0.05 / h
                    e[ev["frame"]:ev["frame"] + 2, at] += 0.2 / h
    return np.log1p(100 * e).astype(np.float32)


class ThePitches(unittest.TestCase):
    def test_a_note_takes_its_cell_among_the_pianos_keys(self):
        """A note's cell is its key among the piano's 88, A0 to C8: the lowest and the highest keys are a pitch, a strike
        and a release as any, and a note under A0 or over C8 is in no cell, the notes inside asked as ever."""
        events = [note(2, 10, 21, "piano"), note(4, 12, 108, "piano"), note(0, 20, 60, "piano"), note(6, 14, 20, "piano"), note(6, 14, 109, "piano")]
        t = label(events).window(0, 40)
        pairs = lambda key: [tuple(x) for x in t[key].tolist()]
        self.assertEqual(t["pitch"].shape, (40, 88))
        for midi, at, end in ((21, 2, 10), (108, 4, 12)):
            with self.subTest(midi=midi):
                self.assertEqual(int(t["pitch"][:, midi - LOW].sum()), end - at)
                self.assertIn((at, midi - LOW), pairs("strikes"))
                self.assertIn((end, midi - LOW), pairs("releases"))
        self.assertEqual((int(t["pitch"].sum()), len(pairs("strikes")), len(pairs("releases"))), (8 + 8 + 20, 3, 3))

    def test_a_model_taught_a_note_at_either_end_of_the_pianos_keys_reports_it(self):
        """A notes model trained 200 steps on one loop whose sound is an A0 and a C8, twice each, says both pitches
        sound over their notes and are struck in their cells, and no other pitch: the piano's lowest and highest
        keys are taught and heard as any."""
        events = [note(8, 40, 21, "piano"), note(24, 56, 108, "piano"), note(72, 104, 21, "piano"), note(88, 120, 108, "piano")]
        with tempfile.TemporaryDirectory() as d:
            corpus(d, [{"events": events}], 128, lambda lab: sounding(128, lab["events"]))
            argv = ["train.py", "--corpus", d, "--pitchnet", "--cell", "8", "--out", os.path.join(d, "notes.bin"), "--checkpoint", os.path.join(d, "notes.pt"),
                    "--steps", "200", "--every", "200", "--batch", "1", "--window", "64", "--lr", "0.01", "--device", "cpu"]
            with mock.patch.object(sys, "argv", argv), contextlib.redirect_stdout(io.StringIO()):
                train.main()
            ck = torch.load(os.path.join(d, "notes.pt"))
        model = ripmodels.build(ripmodels.shape(ck["cfg"])).eval()
        model.load_state_dict(ck["model"])
        with torch.no_grad():
            y = model(torch.from_numpy(ripmodels.features(sounding(128, events), 4))[None])[0]
        pitch, strike = (torch.sigmoid(y[:, model.cfg.slice(k)]) for k in ("pitch", "strike"))
        cells = [21 - LOW, 108 - LOW]
        for ev in events:
            self.assertGreater(pitch[(ev["frame"] + ev["end"]) // 2, ev["midi"] - LOW].item(), 0.9)
        self.assertGreater(strike[:, cells].amax(0).min().item(), 0.5)
        others = [c for c in range(model.cfg.pitches) if c not in cells]
        self.assertLess(max(pitch[:, others].max().item(), strike[:, others].max().item()), 0.5)


def released(events, frames=60) -> list:
    """the releases a loop of events lists, in its order, each its frame and its MIDI pitch"""
    return [(f, cell + LOW) for f, cell in label(events, frames).window(0, frames)["releases"].tolist()]


class TheRelease(unittest.TestCase):
    """A note's end is a release where the key stops, doc/rip-training.md §5: not where another note of its cell goes on."""

    def test_the_last_of_the_notes_on_a_key_to_end_releases_it(self):
        """Of notes sounding on one key at once the last to end releases it and no other does, one begun before it or
        inside it, in whatever order the label lists them; two that end together both do; and where the last sounds past
        the loop none does, though the next key is struck as the loop begins."""
        early, last, inside, above = note(4, 20, 60, "piano"), note(10, 40, 60, "strings"), note(14, 29, 60, "guitar"), note(0, 35, 61, "piano")
        for events in itertools.permutations((early, last, inside)):
            with self.subTest(ends=[e["end"] for e in events]):
                self.assertEqual((released([*events, above]), released([*events, above], 30)), ([(40, 60), (35, 61)], []))
        self.assertEqual(released([early, note(10, 20, 60, "strings")]), [(20, 60), (20, 60)])

    def test_a_key_struck_within_three_frames_of_an_end_is_released_there(self):
        """A key struck again at a note's end, or within three frames either side of it, is released and struck, whether
        the note struck holds it on or a third does, and so is a held key by a note of three frames, whose own strike lies
        so near its end; struck four frames off, the end is a release only where no note holds the key at it."""
        ends = lambda gap, *more: released([note(4, 20, 60, "piano"), note(20 + gap, 40, 60, "piano"), *more])
        held = note(0, 50, 60, "strings")
        for gap in (-3, -1, 0, 1, 3):
            with self.subTest(gap=gap):
                self.assertEqual((ends(gap), ends(gap, held)), ([(20, 60), (40, 60)], [(20, 60), (50, 60)]))
        self.assertEqual((ends(-4), ends(-4, held)), ([(40, 60)], [(50, 60)]))
        self.assertEqual((ends(4), ends(4, held)), ([(20, 60), (40, 60)], [(50, 60)]))
        self.assertEqual(released([held, note(10, 13, 60, "piano"), note(20, 24, 60, "piano")]), [(50, 60), (13, 60)])

    def test_a_note_that_moves_holds_and_releases_the_cells_its_cents_put_it_in(self):
        """A note that moves releases the cell its last frame lies in, not its pitch's, and nothing where another note
        holds that cell on. It holds a cell for another note from the frame it glides into it: an end there a few frames
        before is a release still, one it is there at is none, though it leaves the cell later; and it strikes the cell
        of its first frame."""
        up = lambda t, end, at: note(t, end, 59, "guitar", cents=[0.0] * (at - t) + [100.0] * (end - at))  # from 59 into 60 at frame at
        self.assertEqual(released([up(4, 20, 12), note(10, 40, 60, "strings")]), [(40, 60)])
        self.assertEqual(released([up(4, 20, 12), note(10, 40, 59, "strings")]), [(20, 60), (40, 59)])
        ends = lambda moving: released([note(4, 20, 60, "piano"), moving])
        for at, inner in ((23, [(20, 60)]), (21, [(20, 60)]), (20, []), (15, [])):
            with self.subTest(at=at):
                self.assertEqual(ends(up(10, 40, at)), inner + [(40, 60)])
        self.assertEqual(ends(note(10, 40, 59, "guitar", cents=[100.0] * 12 + [None] * 18)), [(40, 59)])  # in 60 to frame 22, then unplaced, in its own
        self.assertEqual(ends(up(20, 40, 20)), [(20, 60), (40, 60)])

    def test_a_window_marks_the_releases_of_the_loop_read_whole(self):
        """Every window of a loop, wherever it is cut, marks the releases the loop read whole marks there, though what
        makes an end none or keeps it one, a note that goes on or a strike three frames off, lies past the cut."""
        events = [note(0, 34, 60, "strings"), note(3, 9, 60, "piano"), note(12, 24, 60, "piano"), note(21, 30, 60, "piano"),  # struck three after 9 and three before 24
                  note(5, 14, 62, "piano"), note(8, 15, 62, "strings"),  # held on a frame past 14
                  note(2, 16, 65, "piano"), note(6, 38, 64, "guitar", cents=[0.0] * 11 + [100.0] * 21)]  # glided into a frame past 16
        lab = label(events, 40)
        whole = train.targets(Frames(40), lab, 0, 40)["release"]
        want = np.zeros((40, ripmodels.PITCHES), np.uint8)
        for end, midi in ((9, 60), (24, 60), (34, 60), (15, 62), (16, 65), (38, 65)):  # not 60's at 30, nor 62's at 14
            want[end - 1:end + 2, midi - LOW] = 1
        np.testing.assert_array_equal(whole, want)
        for a, b in itertools.combinations(range(41), 2):
            np.testing.assert_array_equal(train.targets(Frames(40), lab, a, b - a)["release"], whole[a:b], f"frames {a} to {b}")

    def test_a_label_whose_notes_share_no_cell_lists_a_release_at_every_end(self):
        """A label whose notes share no cell, one struck again as it is let go at most, lists a release at each note's end,
        in its last frame's cell and in the label's order, but none past the loop or off the keys, those of the notes a
        window visits that end outside it among them: pinned."""
        lab = label([note(20, 32, 60, "piano"), note(2, 20, 60, "piano"), note(40, 40, 60, "piano"), hit(20, 0), note(4, 30, 64, "strings"),
                     note(6, 25, 66, "guitar", cents=[0.0] * 9 + [None] + [60.0] * 9), note(10, 59, 21, "piano"), note(10, 30, 20, "piano"),
                     note(12, 60, 70, "piano"), note(50, 90, 72, "piano"), note(33, 45, 64, "voice", cents=[-70.0] * 12), note(0, 1, 108, "piano")], 60)
        self.assertEqual([lab.window(a, b)["releases"].tolist() for a, b in ((0, 60), (22, 33))],
                         [[[32, 39], [20, 39], [40, 39], [30, 43], [25, 46], [59, 0], [45, 42], [1, 87]],
                          [[10, 39], [-2, 39], [8, 43], [3, 46], [37, 0], [23, 42], [-21, 87]]])


# a notes model at the shape run() gives, and what lixenwraith/transformer hears of a weight file: the frames, rows of
# float32, through it, each head named after them written as float32 a frame at a time
NOTES = dict(inputs=ripmodels.STACK_BINS + 1, channels=ripmodels.STACK_CHANNELS, cell=4, dim=8, heads=2, layers=1, ffn=16, window=4)
HEARD_GO = """package main

import (
	"encoding/binary"
	"math"
	"os"

	"github.com/lixenwraith/transformer"
)

func main() {
	f, err := os.Open(os.Args[1])
	if err != nil {
		panic(err)
	}
	m, err := transformer.Load(f)
	if err != nil {
		panic(err)
	}
	raw, err := os.ReadFile(os.Args[2])
	if err != nil {
		panic(err)
	}
	n := m.Config().Inputs * m.Config().Channels
	frames := make([][]float32, len(raw)/4/n)
	for t := range frames {
		frames[t] = make([]float32, n)
		for i := range frames[t] {
			frames[t][i] = math.Float32frombits(binary.LittleEndian.Uint32(raw[4*(t*n+i):]))
		}
	}
	var out []byte
	for _, y := range m.Forward(frames) {
		for _, h := range os.Args[4:] {
			for _, v := range m.Slice(y, h) {
				out = binary.LittleEndian.AppendUint32(out, math.Float32bits(v))
			}
		}
	}
	if err := os.WriteFile(os.Args[3], out, 0o644); err != nil {
		panic(err)
	}
}
"""


class TheLongConvolutions(unittest.TestCase):
    """--init grows a notes model's long convolutions under --dilations from a checkpoint of none or of the first of
    them, a head with them where one grows"""

    EVENTS = [note(4, 40, 45, "piano"), note(30, 90, 64, "guitar"), note(70, 120, 72, "piano"), note(96, 126, 50, "guitar")]

    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.at = lambda name: os.path.join(self.dir.name, name)
        corpus(self.dir.name, [{"events": self.EVENTS}], 128, lambda lab: sounding(128, lab["events"]))

    def tearDown(self):
        self.dir.cleanup()

    def start(self, dilations=(), outputs=ripmodels.PITCHNET_HEADS, **widths) -> ripmodels.PitchNet:
        """a notes model of those long convolutions, heads and widths, saved as a run's checkpoint is, start.pt"""
        cfg = ripmodels.Config(**{**NOTES, **widths}, outputs=list(outputs), dilations=dilations)
        torch.manual_seed(1)
        model = ripmodels.PitchNet(cfg).eval()
        torch.save({"model": model.state_dict(), "layout": ripmodels.LAYOUT, "cfg": asdict(cfg)}, self.at("start.pt"))
        return model

    def grow(self, name, *flags, steps=1) -> str:
        """a run from start.pt that grows the long convolutions 3, 9 and 27 frames apart, its checkpoint and file name"""
        return run("--corpus", self.dir.name, "--pitchnet", "--cell", "4", "--dilations", "3,9,27", "--init", self.at("start.pt"),
                   "--checkpoint", self.at(name + ".pt"), "--out", self.at(name + ".bin"), *flags, steps=steps)

    def heard(self, model, x) -> tuple:
        """the cells model's notes convolution reads of the planes x, and its outputs"""
        seen = []
        hook = model.notes.register_forward_pre_hook(lambda _, args: seen.append(args[0]))
        with torch.no_grad():
            y = model.eval()(x)
        hook.remove()
        return seen[0][..., 1:ripmodels.PITCHES + 1], y

    def test_a_start_grows_the_long_convolutions_and_carries_every_weight_it_had(self):
        """From a notes model of no long convolutions, a head short, or of the first of them, the rest grow: every
        weight the start had is carried whole, a grown head's rows after its own, the line says what grew, and the
        frame's heads, which hear no cell, say what the start's did to the bit."""
        x = torch.from_numpy(ripmodels.features(sounding(128, self.EVENTS), 4))[None]
        for had, outputs, grew in (((), ripmodels.PITCHNET_HEADS[:-1], "its heads but pitchvoice, which start fresh, and its long convolutions but those 3, 9, 27"),
                                   ((3,), ripmodels.PITCHNET_HEADS, "its long convolutions but those 9, 27")):
            with self.subTest(had=had):
                start = self.start(had, outputs)
                said = self.grow(f"grown{len(had)}", "--lr", "0")
                self.assertRegex(said, f"started from {re.escape(self.at('start.pt'))}, {grew} frames apart, which start handing its cells on, \\d\\.\\d{{3}} off them\n")
                ck = torch.load(self.at(f"grown{len(had)}.pt"))
                for k, v in start.state_dict().items():
                    self.assertTrue(torch.equal(ck["model"][k][:len(v)] if v.dim() else ck["model"][k], v), k)
                grown = ripmodels.build(ripmodels.shape(ck["cfg"]))
                grown.load_state_dict(ck["model"])
                was, now = (self.heard(m, x)[1] for m in (start, grown))
                for k in ripmodels.FRAME_HEADS:
                    self.assertTrue(torch.equal(now[..., grown.cfg.slice(k)], was[..., start.cfg.slice(k)]), k)

    def test_a_start_with_a_head_this_code_has_no_row_for_leaves_it_behind(self):
        """A notes model trained when its frame layer had a head more, laid after its others, starts a run through
        --init: every head this run has says what the start's did to the bit and the line names the head left behind;
        rows no head of the start accounts for are refused."""
        start = self.start((3, 9, 27))
        state, cfg = dict(start.state_dict()), asdict(start.cfg)
        more = lambda: {k: torch.cat([state[k], torch.ones_like(state[k][:1])]) for k in ("frame.weight", "frame.bias")}
        state.update(more())
        cfg["outputs"] = cfg["outputs"] + [("struck", 1)]
        torch.save({"model": state, "layout": ripmodels.LAYOUT, "cfg": cfg}, self.at("start.pt"))
        said = self.grow("left", "--lr", "0")
        self.assertIn(f"started from {self.at('start.pt')}, without its struck, which this run's model has none of\n", said)
        ck = torch.load(self.at("left.pt"))
        self.assertEqual([tuple(h) for h in ck["cfg"]["outputs"]], ripmodels.PITCHNET_HEADS)
        grown = ripmodels.build(ripmodels.shape(ck["cfg"]))
        grown.load_state_dict(ck["model"])
        x = torch.from_numpy(ripmodels.features(sounding(128, self.EVENTS), 4))[None]
        was, now = (self.heard(m, x)[1] for m in (start, grown))
        self.assertTrue(torch.equal(now, was))
        state.update(more())
        torch.save({"model": state, "layout": ripmodels.LAYOUT, "cfg": cfg}, self.at("start.pt"))
        with self.assertRaises(SystemExit) as err:
            self.grow("odd", "--lr", "0")
        self.assertIn("rows are not those of its heads", str(err.exception))

    def test_a_grown_long_convolution_hands_the_cells_on_nearer_than_one_started_at_zero(self):
        """Each long convolution adds its cells back before a GELU, so one of zero weights hands on gelu(c), three of
        them gelu(gelu(gelu(c))); started as each grows, they hand the notes convolution cells under a fifth as far from
        the start's in the mean square, and the miss the start states is theirs on the frames it was fitted to."""
        start = self.start()
        x = torch.from_numpy(ripmodels.features(sounding(128, self.EVENTS), 4))[None]
        cells = {}
        for name in ("zero", "started"):
            grown = ripmodels.PitchNet(ripmodels.Config(**NOTES, outputs=ripmodels.PITCHNET_HEADS, dilations=(3, 9, 27)))
            grown.load_state_dict(ripmodels.carried(grown, start.cfg, start.state_dict()))
            with torch.no_grad():
                for layer in grown.long:
                    layer.weight.zero_()
                    layer.bias.zero_()
            miss = ripmodels.start_long(grown, 0, x) if name == "started" else None
            cells[name] = self.heard(grown, x)[0]
        was = self.heard(start, x)[0]
        off = {k: (c - was).square().mean().sqrt().item() for k, c in cells.items()}
        self.assertLess(off["started"], off["zero"] / 5, off)
        self.assertAlmostEqual(miss, off["started"], places=5)

    def test_a_grown_model_trains_and_its_checkpoint_resumes_as_the_unbroken_run(self):
        """A grown model takes its steps, the taps its long convolutions start at zero among them, and a run of it
        stopped after its first step and resumed from its checkpoint ends on the weights of the run that was never
        stopped, to the bit."""
        self.start()
        self.grow("whole", "--lr", "0.01", steps=2)
        self.grow("part", "--lr", "0.01", steps=1)
        self.assertIn("resumed at step 1", self.grow("part", "--lr", "0.01", steps=2))
        whole, part = (torch.load(self.at(name + ".pt")) for name in ("whole", "part"))
        self.assertEqual((whole["step"], part["step"]), (2, 2))
        for k, v in whole["model"].items():
            self.assertTrue(torch.equal(part["model"][k], v), k)
        self.assertTrue(all(bool(whole["model"][f"long.{i}.weight"][:, :, 0].ne(0).all()) for i in range(3)))

    def test_a_grown_models_file_is_heard_in_go_as_python_hears_it(self):
        """The file a grown model's run writes, its long convolutions moved off their start by a step, is read by
        lixenwraith/transformer at the version stapes' go.mod names, whose outputs over a corpus's frames of notes are
        Python's forward in float64 within 1e-5 and as much again of each, as its cell net's own test holds them to its
        definition; so is one of other widths over the stack and over thirteen semitones, which the file carries."""
        where = transformer_go(self)
        for name, widths in (("grown", {}), ("wider", {"reduce": 3, "wide": 5})):  # the trainer's widths, and others the file must carry
            with self.subTest(widths=widths):
                self.start(**widths)
                self.grow(name, "--lr", "0.01", *(f for k, v in widths.items() for f in ("--span" if k == "wide" else "--" + k, str(v))))
                ck = torch.load(self.at(name + ".pt"))
                model = ripmodels.build(ripmodels.shape(ck["cfg"])).eval()
                model.load_state_dict(ck["model"])
                self.assertEqual((model.reduce.out_channels, model.wide.out_channels), (widths.get("reduce", ripmodels.Config.reduce), widths.get("wide", ripmodels.Config.wide)))
                self.assertEqual(model.long[2].dilation, (27, 1))
                x = torch.from_numpy(ripmodels.features(sounding(300, [note(30 * k, 30 * k + 40, 33 + 7 * k, "piano") for k in range(10)]), 4))[None]
                with torch.no_grad():
                    stacked, y = model.stack(x)[0], model.double()(x.double())[0]
                held_to(self, model.cfg, heard_in_go(where, self.at("heard-" + name), self.at(name + ".bin"), stacked.numpy(), model.cfg), y)


def transformer_go(test: unittest.TestCase) -> tuple:
    """go, its version, and lixenwraith/transformer's version and folder as stapes' go.mod names it; the test skips
    where either is not here"""
    go = shutil.which("go")
    if go is None:
        test.skipTest("no go here to hear the file with")
    root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
    mod = subprocess.run([go, "list", "-m", "-f", "{{.Version}} {{.Dir}}", "github.com/lixenwraith/transformer"], cwd=root, capture_output=True, text=True)
    version, _, path = mod.stdout.strip().partition(" ")
    if mod.returncode != 0 or not path:
        test.skipTest(f"the transformer module is not here ({mod.stderr.strip()}): go mod download github.com/lixenwraith/transformer")
    return go, subprocess.run([go, "env", "GOVERSION"], cwd=root, capture_output=True, text=True).stdout.strip(), version, path


def heard_in_go(where: tuple, prog: str, path: str, frames: np.ndarray, cfg: ripmodels.Config) -> torch.Tensor:
    """what lixenwraith/transformer's Forward gives over frames of the weight file at path, cfg's heads by name end to
    end in its order a row a frame, run from a module of its own in the folder prog; where is transformer_go's"""
    go, toolchain, version, module = where
    os.mkdir(prog)
    with open(os.path.join(prog, "go.mod"), "w") as f:
        f.write(f"module heard\n\ngo {toolchain.removeprefix('go').split('-')[0]}\n\nrequire github.com/lixenwraith/transformer {version}\n\n"
                f"replace github.com/lixenwraith/transformer => {module}\n")
    with open(os.path.join(prog, "main.go"), "w") as f:
        f.write(HEARD_GO)
    frames.astype("<f4").tofile(os.path.join(prog, "frames.raw"))
    got = subprocess.run([go, "run", ".", path, "frames.raw", "heard.raw", *(k for k, _ in cfg.outputs)], cwd=prog,
                         capture_output=True, text=True, env={**os.environ, "GOWORK": "off", "GOFLAGS": "-mod=mod"})
    if got.returncode != 0:
        raise AssertionError(got.stderr)
    return torch.from_numpy(np.fromfile(os.path.join(prog, "heard.raw"), "<f4").reshape(len(frames), -1))


def held_to(test: unittest.TestCase, cfg: ripmodels.Config, heard: torch.Tensor, y: torch.Tensor) -> None:
    """each head heard in Go within 1e-5 and as much again of each value of y, Python's forward in float64"""
    for k, _ in cfg.outputs:
        with test.subTest(head=k):
            off = (heard[:, cfg.slice(k)].double() - y[:, cfg.slice(k)]).abs() - 1e-5 * (1 + y[:, cfg.slice(k)].abs())
            test.assertLessEqual(off.max().item(), 0.0)


class TheBlocks(unittest.TestCase):
    """A frame model's blocks may hold a Conformer's convolution after their attention (--block-conv) and a gated
    feed-forward (--gate), none by default, and a model of such blocks trains from no weights"""

    SHAPE = dict(dim=8, heads=2, layers=1, ffn=16, window=4)  # run's own

    def start(self, d: str) -> str:
        """a frame model of today's blocks saved as a checkpoint from before a block's parts were settings, and a corpus"""
        cfg = {k: v for k, v in asdict(ripmodels.Config(**self.SHAPE)).items() if k not in ("kernel", "gate")}
        torch.save({"model": ripmodels.FrameModel(ripmodels.shape(cfg)).state_dict(), "layout": ripmodels.LAYOUT, "cfg": cfg}, os.path.join(d, "old.pt"))
        corpus(d, [{"bpm": 120, "bars": 1, "events": [note(0, 10, 60, "piano"), hit(20, 0)]}])
        return os.path.join(d, "old.pt")

    def test_a_frame_models_file_is_version_6_but_with_a_block_convolution_or_a_gate(self):
        """Without a block's convolution or a gate a frame model's file is version 6 as before, its header ending with
        its towers; with either it is 7, its kernel and its gate after the towers, in towers too"""
        towered = [(1, 2), (1, len(ripmodels.HEADS) - 2)]
        for kernel, gate, towers in ((0, "", []), (0, "", towered), (3, "", []), (0, "gelu", []), (3, "gelu", towered)):
            cfg = ripmodels.Config(**self.SHAPE, kernel=kernel, gate=gate, towers=towers)
            with self.subTest(kernel=kernel, gate=gate, towers=towers), tempfile.TemporaryDirectory() as d:
                path = os.path.join(d, "frame.bin")
                ripmodels.export(ripmodels.FrameModel(cfg), path)
                with open(path, "rb") as f:
                    body = f.read()
                sizes = (6, 0, ripmodels.INPUTS, 2, 8, 2, 1, 16, 4, 0, len(towers), *(n for t in towers for n in t))
                if kernel or gate:
                    sizes = (7, *sizes[1:], kernel, list(ripmodels.GATES).index(gate))
                self.assertEqual(struct.unpack_from(f"<{len(sizes)}I", body, 4), sizes)
                heads, _, _ = exported(path, 4 + 4 * len(sizes))
                self.assertEqual(heads, [tuple(h) for h in ripmodels.HEADS])

    def test_a_frame_models_file_with_a_block_convolution_or_a_gate_is_heard_in_go_as_python_hears_it(self):
        """A frame model's file with a block's convolution, a gate or both, in towers after convolutions over the frames,
        every weight moved off its draw, is read by lixenwraith/transformer at the version stapes' go.mod names, its
        outputs over a corpus's frames Python's forward in float64 within 1e-5 and as much again of each"""
        where = transformer_go(self)
        x = torch.from_numpy(ripmodels.features(sounding(300, [note(30 * k, 30 * k + 40, 33 + 7 * k, "piano") for k in range(10)])))[None]
        for kernel, gate in ((5, ""), (0, "gelu"), (5, "gelu")):
            cfg = ripmodels.Config(dim=16, heads=2, ffn=32, window=8, kernel=kernel, gate=gate, convs=[(2, 3, 3, 2)], towers=[(1, 2), (2, len(ripmodels.HEADS) - 2)])
            torch.manual_seed(1)
            model = ripmodels.FrameModel(cfg).eval()
            with torch.no_grad():
                for p in model.parameters():
                    p.add_(0.1 * torch.randn_like(p))
            with self.subTest(kernel=kernel, gate=gate), tempfile.TemporaryDirectory() as d:
                ripmodels.export(model, os.path.join(d, "frame.bin"))
                with torch.no_grad():
                    y = model.double()(x.double())[0]
                held_to(self, cfg, heard_in_go(where, os.path.join(d, "heard"), os.path.join(d, "frame.bin"), x[0].numpy(), cfg), y)

    def test_a_checkpoint_from_before_the_blocks_grew_is_a_model_of_blocks_without_them(self):
        """A checkpoint whose shape names no block's convolution or gate, saved before they were settings, is a model of
        neither (ripmodels.shape): a run of today's flags starts from it and writes version 6"""
        with tempfile.TemporaryDirectory() as d:
            at = lambda name: os.path.join(d, name)
            had = ripmodels.shape(torch.load(self.start(d))["cfg"])
            self.assertEqual((had.kernel, had.gate), (0, ""))
            said = run("--corpus", d, "--out", at("new.bin"), "--init", at("old.pt"), "--checkpoint", at("new.pt"), "--lr", "0")
            self.assertIn(f"started from {at('old.pt')}\n", said)
            with open(at("new.bin"), "rb") as f:
                self.assertEqual(struct.unpack_from("<I", f.read(), 4)[0], 6)

    def test_a_start_whose_blocks_lack_the_runs_convolution_or_gate_is_refused_by_name(self):
        """--init, or a --checkpoint resumed, of a model whose blocks have no convolution or gate, into a run whose blocks
        have one, is refused naming what they lack: the blocks' parts train with them from no weights"""
        with tempfile.TemporaryDirectory() as d:
            for flags, lacks in ((("--block-conv", "3"), "convolution"), (("--gate", "gelu"), "gate"), (("--block-conv", "3", "--gate", "gelu"), "convolution and no gate")):
                for flag in ("--init", "--checkpoint"):
                    with self.subTest(flags=flags, flag=flag), self.assertRaises(SystemExit) as err:
                        run("--corpus", d, "--out", os.path.join(d, "new.bin"), flag, self.start(d), *flags)
                    self.assertIn(f"its blocks have no {lacks}, which this run's have", str(err.exception))


# what lixenwraith/audio, at the version stapes' go.mod names, says of a judge beside a frame and a notes model, "<nil>"
# where it takes it; of no files, the version and the size of the row its judges read
JUDGED_GO = """package main

import (
	"fmt"
	"os"

	"github.com/lixenwraith/audio"
	"github.com/lixenwraith/audio/ripmodels"
)

func main() {
	if len(os.Args) == 1 {
		fmt.Print(audio.RipRowVersion, audio.RipRowSize)
		return
	}
	var files [3]*os.File
	for i := range files {
		var err error
		if files[i], err = os.Open(os.Args[1+i]); err != nil {
			panic(err)
		}
	}
	fe, err := ripmodels.Load(files[0], files[1])
	if err != nil {
		panic(err)
	}
	_, err = audio.LoadRipJudge(files[2], fe.Weights)
	fmt.Print(err)
}
"""


class TheWidths(unittest.TestCase):
    """--init makes a start of narrower layers than the run's wider: a notes model's three widths to any over its own, a
    frame model's own by a whole number, its heads kept, and its feed-forward's to any"""

    EVENTS = [note(4, 40, 45, "piano"), note(30, 90, 64, "guitar"), note(70, 120, 72, "piano"), hit(20, 0), hit(100, 2)]
    TOWERS = [(1, 2), (2, len(ripmodels.HEADS) - 2)]
    WIDE = {"span": "wide"}  # the flag of a width that is not its name
    # a start's shape, the widths a run makes it by their flags, and what else the run is told
    NOTES = (dict(NOTES, outputs=ripmodels.PITCHNET_HEADS, reduce=2, wide=4), dict(reduce=3, span=6, cell=7), ("--pitchnet",))
    FRAME = (dict(TheBlocks.SHAPE, ffn=6, kernel=3, gate="gelu"), dict(dim=24, ffn=13), ("--block-conv", "3", "--gate", "gelu"))

    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.at = lambda name: os.path.join(self.dir.name, name)
        corpus(self.dir.name, [{"bpm": 120, "bars": 1, "events": self.EVENTS}], 128, lambda lab: played(128, lab["events"]))

    def tearDown(self):
        self.dir.cleanup()

    def start(self, name: str, shape: dict) -> ripmodels.nn.Module:
        """a model of that shape, every weight moved off its draw, saved as a run's checkpoint is"""
        torch.manual_seed(1)
        model = ripmodels.build(ripmodels.Config(**shape)).eval()
        with torch.no_grad():
            for p in model.parameters():
                p.add_(0.1 * torch.randn_like(p))
        torch.save({"model": model.state_dict(), "layout": ripmodels.LAYOUT, "cfg": asdict(model.cfg)}, self.at(name + ".pt"))
        return model

    def widen(self, start: str, name: str, widths: dict, told: tuple, *flags, steps=1) -> str:
        """a run from start of those widths, its checkpoint and file name"""
        return run("--corpus", self.dir.name, *told, *(w for k, v in widths.items() for w in (f"--{k}", str(v))), "--init", self.at(start + ".pt"),
                   "--checkpoint", self.at(name + ".pt"), "--out", self.at(name + ".bin"), *flags, steps=steps)

    def grown(self, name: str) -> ripmodels.nn.Module:
        ck = torch.load(self.at(name + ".pt"))
        model = ripmodels.build(ripmodels.shape(ck["cfg"])).eval()
        model.load_state_dict(ck["model"])
        return model

    def test_a_start_made_wider_says_what_it_said(self):
        """A notes model a head short made wider by uneven widths, and a frame model made two and three times as wide, of
        plain blocks, of a block's convolution and gate, and in towers, say what their starts said: each head as audio
        reads it within the bound the run states, its line saying what grew. A notes model whose long convolutions grow
        with its widths says so in the frame's heads, which hear none, and the run states no bound for the others."""
        (notes, uneven, pitchnet), (frame, thrice, blocks) = self.NOTES, self.FRAME
        towers, widths = ",".join(f"{n}:{h}" for n, h in self.TOWERS), "reduce 2 to 3, wide 4 to 6, cell 4 to 7"
        for name, shape, to, told, grew in (
                ("notes", dict(notes, outputs=ripmodels.PITCHNET_HEADS[:-1]), uneven, pitchnet, f"{widths}, and its heads but pitchvoice, which start fresh"),
                ("longs", dict(notes, dilations=()), uneven, pitchnet, f"{widths}, and its long convolutions but those 3, 9, 27 frames apart, which start handing its cells on, .* off them"),
                ("thrice", frame, thrice, blocks, "dim 8 to 24, ffn 6 to 13"),
                ("twice", TheBlocks.SHAPE, dict(dim=16), (), "dim 8 to 16"),
                ("towers", dict(TheBlocks.SHAPE, towers=self.TOWERS), dict(dim=16, ffn=32), ("--towers", towers), "dim 8 to 16, ffn 16 to 32")):
            with self.subTest(name):
                start = self.start("start", shape)
                said = self.widen("start", name, to, told, "--lr", "0")
                bound = "" if name == "longs" else ", of 0.0001 a wider start may be"
                self.assertRegex(said, f"started from {re.escape(self.at('start.pt'))}, made wider: {grew}\nbefore a step each head is off the start's, as audio reads it, by onset .*e[-+]..{bound}\n")
                x = torch.from_numpy(ripmodels.features(played(300, [note(30 * k, 30 * k + 40, 33 + 7 * k, "piano") for k in range(9)]), 4 if told == pitchnet else 2))[None]
                off = train.moved(start, self.grown(name), x)
                self.assertEqual([k for k, _ in start.cfg.outputs], list(off))
                self.assertLess(max(off[k] for k in (off if bound else ripmodels.FRAME_HEADS)), train.WIDENED, off)

    def test_new_channels_learn_apart_where_copies_read_alike_stay_twins(self):
        """Where every layer reads the copies of a frame model's channels in even shares, a copy takes the gradient its twin
        takes, after steps too, so no pass makes the model more than the narrower one; as ripmodels.widened lays either
        model, no channel of any wider layer takes another's. A seed lays the same model each time, another seed another."""
        for shape, widths, _ in (self.NOTES, self.FRAME):
            start = self.start("start", shape)
            cfg = replace(start.cfg, **{k: 2 * getattr(start.cfg, k) for k in (self.WIDE.get(k, k) for k in widths)})
            (frs, *_), (tgs, *_) = train.validation(train.load_corpus(self.dir.name)[1], 64, ripmodels.planes(cfg))[:2]
            torch.manual_seed(1)
            model = ripmodels.build(cfg)
            once, again, other = (ripmodels.widened(model, start.cfg, start.state_dict(), seed) for seed in (1, 1, 2))
            self.assertTrue(all(torch.equal(v, again[k]) for k, v in once.items()))
            laid = lambda k: ripmodels.LAID.get(next(p for p in reversed(k.split(".")[:-1]) if not p.isdigit()), ("", ""))
            if shape is self.FRAME[0]:
                self.assertFalse(all(torch.equal(v, other[k]) for k, v in once.items()))
                other = {k: v.unflatten(1, (2, -1)).mean(1).repeat(1, 2) if laid(k)[1] == "dim" and v.dim() > 1 else v for k, v in once.items()}
            for state, twins in ((once, False), (other, True)) if shape is self.FRAME[0] else ((once, False),):
                model.load_state_dict(state)
                opt = torch.optim.AdamW(model.parameters(), lr=0.01)
                for step in range(3):
                    if step:
                        opt.step()
                    opt.zero_grad()
                    train.losses(model, frs, tgs)["total"].backward()
                for k, p in model.named_parameters():
                    if p.dim() > 1 and len(p) > len(start.state_dict()[k]) and (not twins or laid(k)[0] in ("dim", "parts")):
                        g = p.grad.flatten(1)  # how near each channel's comes to another's
                        near = torch.cdist(g, g, compute_mode="donot_use_mm_for_euclid_dist").fill_diagonal_(math.inf).amin(1) / g.norm(dim=1)
                        with self.subTest(k, twins=twins):
                            self.assertTrue(bool((near < 5e-3).all() if twins else (near > 5e-3).all()), near)

    def test_a_start_not_made_wider_is_the_runs_as_it_was_to_the_bit(self):
        """A start of the run's own widths is started from as it was, every weight its own, and the line says no growth"""
        for name, (shape, widths, told) in (("notes", self.NOTES), ("frame", self.FRAME)):
            start = self.start("start", shape)
            said = self.widen("start", name, {k: getattr(start.cfg, self.WIDE.get(k, k)) for k in widths}, told, "--lr", "0")
            self.assertIn(f"started from {self.at('start.pt')}\n", said)
            for k, v in self.grown(name).state_dict().items():
                self.assertTrue(torch.equal(v, start.state_dict()[k]), k)

    def test_a_widened_models_file_is_heard_in_go_as_python_hears_it(self):
        """The file of a start made wider, moved off it by a step, is read by lixenwraith/transformer at the version
        stapes' go.mod names, whose outputs over a corpus's frames are Python's forward in float64 within 1e-5 and as
        much again of each."""
        where = transformer_go(self)
        for name, (shape, widths, told) in (("notes", self.NOTES), ("frame", self.FRAME)):
            with self.subTest(name):
                self.start("start", shape)
                self.widen("start", name, widths, told, "--lr", "0.01")
                model = self.grown(name)
                x = torch.from_numpy(ripmodels.features(played(300, [note(30 * k, 30 * k + 40, 33 + 7 * k, "piano") for k in range(9)]), 4 if name == "notes" else 2))[None]
                with torch.no_grad():
                    read, y = (model.stack(x) if name == "notes" else x)[0], model.double()(x.double())[0]
                held_to(self, model.cfg, heard_in_go(where, self.at("heard-" + name), self.at(name + ".bin"), read.numpy(), model.cfg), y)

    def test_a_widened_start_trains_and_its_checkpoint_resumes_as_the_unbroken_run(self):
        """A run of a start made wider, stopped after its first step and resumed from its checkpoint, ends on the weights
        of the run that was never stopped, to the bit, and none is as it started."""
        for name, (shape, widths, told) in (("notes", self.NOTES), ("frame", self.FRAME)):
            with self.subTest(name):
                self.start("start", shape)
                self.widen("start", name + "0", widths, told, "--lr", "0")
                self.widen("start", name, widths, told, "--lr", "0.01", steps=2)
                self.widen("start", name + "part", widths, told, "--lr", "0.01")
                self.assertIn("resumed at step 1", self.widen("start", name + "part", widths, told, "--lr", "0.01", steps=2))
                still, whole, part = (self.grown(name + n).state_dict() for n in ("0", "", "part"))
                for k, v in whole.items():
                    self.assertTrue(torch.equal(part[k], v), k)
                self.assertFalse(any(torch.equal(still[k], v) for k, v in whole.items() if k.endswith("weight")))

    def test_a_start_that_would_say_something_else_is_refused_by_why(self):
        """--init of a frame model wider than the run's, of a notes model the run would make wider in one width and narrower
        in another, or of another dim where the run's is no whole multiple of it or its heads are other, is refused by the
        width and why, before the corpus is read"""
        frame, notes = self.FRAME[0], self.NOTES[0]
        for shape, widths, told, why in (
                (notes, dict(cell=3, reduce=3), ("--pitchnet", "--span", "4"), "its cell over this run's and its reduce under: a start is made wider or narrower, one a run"),
                (frame, dict(dim=4), self.FRAME[2], "its dim of 8 is over this run's 4: a notes model is made narrower, a frame model never"),
                (frame, dict(dim=12), self.FRAME[2], "its dim of 8 to 12 is no whole multiple"),
                (frame, dict(dim=16, heads=4), self.FRAME[2], "its dim of 8 to 16 with its 2 heads made 4")):
            with self.subTest(why):
                self.start("start", shape)
                with mock.patch.object(train, "load_corpus", side_effect=AssertionError("the corpus was read")), self.assertRaises(SystemExit) as err:
                    self.widen("start", "none", widths, told)
                self.assertIn(why, str(err.exception))

    def test_a_pairs_judge_is_carried_to_a_model_made_wider(self):
        """--judge writes the pair's judge again beside the wider model's file: lixenwraith/audio takes it there, and its
        networks are the pair's to the byte; the pair's own it refuses. A judge fitted through another start is refused,
        and so is one where a head moved by more than the bound, no judge written."""
        go, *_ = transformer_go(self)
        with open(self.at("main.go"), "w") as f:
            f.write(JUDGED_GO)
        root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")

        def said(*files) -> str:
            got = subprocess.run([go, "run", self.at("main.go"), *map(self.at, files)], cwd=root, capture_output=True, text=True, env={**os.environ, "GOWORK": "off", "GOFLAGS": "-mod=readonly"})
            if got.returncode != 0:
                raise AssertionError(got.stderr)
            return got.stdout

        version, size = map(int, said().split())
        pair = {name: self.start(name, shape) for name, (shape, _, _) in (("notes", self.NOTES), ("frame", self.FRAME))}
        for name, model in pair.items():
            ripmodels.export(model, self.at(name + ".bin"))
        through = (ripmodels.read_through(pair["notes"])[0], ripmodels.read_through(pair["frame"])[1])
        stage = (judge.network(size), np.zeros(size, np.float32), np.ones(size, np.float32))
        judge.export(self.at("judge.bin"), SimpleNamespace(version=version, size=size, through=through), [stage, stage])
        self.assertEqual(said("frame.bin", "notes.bin", "judge.bin"), "<nil>")
        was = "judge.bin"
        for name, files in (("notes", ("frame.bin", "wide-notes.bin")), ("frame", ("wide-frame.bin", "wide-notes.bin"))):
            _, widths, told = getattr(self, name.upper())
            self.widen(name, "wide-" + name, widths, told, "--judge", self.at(was), steps=0)
            self.assertIn(f"fitted through the {name} model's heads", said(*files, was))
            self.assertEqual(said(*files, "ripjudge.bin"), "<nil>")
            os.replace(self.at("ripjudge.bin"), self.at(now := f"{name}-judge.bin"))
            for path in (was, now):
                with open(self.at(path), "rb") as f:
                    pair[path] = f.read()
            self.assertEqual(pair[was][40:-8], pair[now][40:-8])
            was = now
        off = lambda *args, laid=ripmodels.widened: {k: 1.1 * v for k, v in laid(*args).items()}
        with mock.patch.object(ripmodels, "widened", off), self.assertRaises(SystemExit) as err:
            self.widen("notes", "over", self.NOTES[1], self.NOTES[2], "--judge", self.at("judge.bin"), steps=0)
        self.assertIn("over the 0.0001 a wider start may be", str(err.exception))
        with self.assertRaises(SystemExit) as err:
            self.widen("notes", "other", self.NOTES[1], self.NOTES[2], "--judge", self.at(was), steps=0)
        self.assertIn("it was fitted through heads of the notes model", str(err.exception))
        with self.assertRaises(SystemExit) as err:
            self.widen("notes", "none", self.NOTES[1], self.NOTES[2], "--judge", self.at("none.bin"), steps=0)
        self.assertIn("No such file", str(err.exception))
        self.start("towers", dict(TheBlocks.SHAPE, towers=self.TOWERS))
        with self.assertRaises(SystemExit) as err:
            self.widen("towers", "none", dict(dim=16), ("--towers", ",".join(f"{n}:{h}" for n, h in self.TOWERS)), "--judge", self.at("judge.bin"), steps=0)
        self.assertIn("a model in towers has an output layer in each", str(err.exception))
        self.assertFalse(os.path.exists(self.at("ripjudge.bin")))


class TheNarrowerStart(unittest.TestCase):
    """--init makes a notes model of wider layers than the run's narrower: of each width the channels that carry most to
    their readers stay, and each layer fed something else by it is solved again over the run's first batches"""

    WIDE, NARROW = dict(NOTES, outputs=ripmodels.PITCHNET_HEADS, reduce=4, wide=6, cell=8), dict(reduce=3, span=4, cell=6)
    start, grown = TheWidths.start, TheWidths.grown

    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.at = lambda name: os.path.join(self.dir.name, name)
        kind(self.dir.name, 1, loops=4)

    def tearDown(self):
        self.dir.cleanup()

    def narrow(self, start: str, name: str, *flags, widths=None, steps=1) -> str:
        """a run from start at the narrower widths, or those given, its checkpoint and file name"""
        return run("--corpus", self.dir.name, "--pitchnet", *(w for k, v in (widths or self.NARROW).items() for w in (f"--{k}", str(v))), "--init", self.at(start + ".pt"),
                   "--checkpoint", self.at(name + ".pt"), "--out", self.at(name + ".bin"), *flags, steps=steps)

    def test_a_start_narrowed_twice_is_the_same_to_the_bit_and_names_the_channels_it_kept(self):
        """Two runs from one checkpoint, corpus and seed make the same narrower start, every tensor to the bit, and another
        seed, whose first batches are others, another. Its checkpoint names the channels of the start's each width its own
        are: its first layer, which reads the stack, is the start's rows of them, and its frame layer, fed by a layer no
        width changes, the start's own."""
        start = self.start("wide", self.WIDE).state_dict()
        for name, seed in (("once", "1"), ("again", "1"), ("other", "2")):
            self.narrow("wide", name, "--lr", "0", "--seed", seed)
        once, again, other = (torch.load(self.at(name + ".pt")) for name in ("once", "again", "other"))
        self.assertTrue(all(torch.equal(v, again["model"][k]) for k, v in once["model"].items()))
        self.assertFalse(all(torch.equal(v, other["model"][k]) for k, v in once["model"].items()))
        kept = once["narrowed"]["kept"]
        self.assertEqual((once["narrowed"]["of"], {k: len(v) for k, v in kept.items()}), (dict(reduce=4, wide=6, cell=8), dict(reduce=3, wide=4, cell=6)))
        self.assertTrue(all(torch.equal(v, again["narrowed"]["kept"][k]) and v.tolist() == sorted(set(v.tolist())) for k, v in kept.items()))
        for k in ("reduce.weight", "reduce.bias"):
            self.assertTrue(torch.equal(once["model"][k], start[k][kept["reduce"]]), k)
        self.assertTrue(torch.equal(once["model"]["frame.weight"], start["frame.weight"]))

    def test_a_narrower_start_says_how_far_each_head_is_off_and_is_nearer_than_its_channels_cut_alone(self):
        """The run's line says what was made narrower and over how many windows, and how far each head is off the
        start's as audio reads it, in the root mean square; over other sound the heads audio reads from a notes model
        are nearer the start's, in the mean square over them, than the same channels cut with no layer solved again."""
        start = self.start("wide", self.WIDE)
        said = self.narrow("wide", "narrow", "--lr", "0")
        self.assertRegex(said, f"started from {re.escape(self.at('wide.pt'))}, made narrower: reduce 4 to 3, wide 6 to 4, cell 8 to 6, the channels that stay ranked and each layer "
                               "solved again over 8 windows of its first batches\nbefore a step each head is off the start's, as audio reads it, by onset .*e[-+]..( \\w+ .*e[-+]..){12}, in the root mean square\n")
        solved, kept = self.grown("narrow"), torch.load(self.at("narrow.pt"))["narrowed"]["kept"]
        bare = ripmodels.build(solved.cfg).eval()
        bare.load_state_dict(ripmodels.cut(start.state_dict(), ripmodels.kept_at(start.cfg.wide, kept)))
        x = torch.from_numpy(ripmodels.features(played(300, [note(30 * k, 30 * k + 40, 48 + 4 * k, "piano") for k in range(9)]), 4))[None]
        off, cut = (train.moved(start, m, x, most=False) for m in (solved, bare))
        self.assertLess(*(sum(v[k] ** 2 for k in train.READ[True]) for v in (off, cut)), (off, cut))

    def test_a_start_made_wider_and_narrowed_back_says_what_it_said(self):
        """A start made wider, its new channels read at zero by what it had, and made narrower again to its own widths
        keeps its own channels, the new ones read by nothing on the way to a head, and says what it said: every head
        as audio reads it within the bound a start made wider is held to (train.WIDENED), here the rounding of layers
        solved again, a ten-millionth where it was measured."""
        own = {("wide" if k == "span" else k): v for k, v in self.NARROW.items()}
        start = self.start("own", dict(self.WIDE, **own))
        self.narrow("own", "wider", "--lr", "0", widths={("span" if k == "wide" else k): self.WIDE[k] for k in own})
        self.narrow("wider", "back", "--lr", "0")
        kept = torch.load(self.at("back.pt"))["narrowed"]["kept"]
        self.assertEqual({k: v.tolist() for k, v in kept.items()}, {k: list(range(v)) for k, v in own.items()})
        x = torch.from_numpy(ripmodels.features(played(300, [note(30 * k, 30 * k + 40, 48 + 4 * k, "piano") for k in range(9)]), 4))[None]
        off = train.moved(start, self.grown("back"), x)
        self.assertLess(max(off.values()), train.WIDENED, off)


class TheTeacher(unittest.TestCase):
    """--teacher names a trained model the run's is pulled toward, its answers weighed by --teach against the labels' own
    loss and, where --init made the run's model narrower from it, what each layer is fed by --teach-inner"""

    WIDE, NARROW = TheNarrowerStart.WIDE, TheNarrowerStart.NARROW
    start, narrow = TheWidths.start, TheNarrowerStart.narrow
    setUp, tearDown = TheNarrowerStart.setUp, TheNarrowerStart.tearDown

    def test_a_teacher_is_read_once_and_never_moved_and_hears_each_batch(self):
        """A run with a teacher reads its file once and leaves it and its weights as they were, takes no gradient of it,
        and hands it each batch its own model is handed, one a step; its lines give the teacher's pull beside the heads'."""
        self.start("wide", self.WIDE)
        with open(self.at("wide.pt"), "rb") as f:
            was = f.read()
        built, heard, handed, build, losses, load = [], [], [], ripmodels.build, train.losses, torch.load

        def spy(cfg):
            built.append(build(cfg))
            built[-1].register_forward_pre_hook(lambda _, args: heard.append(args[0]))
            return built[-1]

        def seen(model, x, t, *y):
            if torch.is_grad_enabled():
                handed.append(x)
            return losses(model, x, t, *y)
        with mock.patch.object(ripmodels, "build", spy), mock.patch.object(train, "losses", seen), mock.patch.object(torch, "load", wraps=load) as loads:
            said = run("--corpus", self.dir.name, "--pitchnet", "--cell", "4", "--teacher", self.at("wide.pt"), "--out", self.at("taught.bin"), "--lr", "0.01", steps=3)
        with open(self.at("wide.pt"), "rb") as f:
            self.assertEqual(f.read(), was)
        self.assertEqual((len(built), [c.args[0] for c in loads.call_args_list]), (1, [self.at("wide.pt")]))
        self.assertTrue(all(torch.equal(v, load(self.at("wide.pt"))["model"][k]) for k, v in built[0].state_dict().items()))
        self.assertFalse(any(p.requires_grad for p in built[0].parameters()))
        self.assertEqual(len(heard), 3)
        self.assertTrue(all(torch.equal(a, b) for a, b in zip(heard, handed)))
        self.assertRegex(said, f"taught by {re.escape(self.at('wide.pt'))}, \\d+ weights: its answers {train.TEACH:g} of the loss")
        self.assertRegex(said, "step 3 loss .* pitchvoice \\d\\.\\d{3} teacher \\d+\\.\\d{3}\\) ")

    def test_at_a_weight_of_zero_a_teacher_changes_nothing(self):
        """--teach 0 and --teach-inner 0 are the run without a teacher, its checkpoint's weights, its optimizer's state
        and its file to the bit, here from a start made narrower; either weight over zero moves the run, and its lines
        then give that pull and not the other."""
        self.start("wide", self.WIDE)

        def taught(name, *flags) -> tuple:
            said = self.narrow("wide", name, "--lr", "0.01", *flags, steps=3)
            ck = torch.load(self.at(name + ".pt"))
            with open(self.at(name + ".bin"), "rb") as f:
                return said, ck["model"], ck["opt"]["state"], f.read()
        teacher = ("--teacher", self.at("wide.pt"))
        _, model, opt, file = taught("alone")
        said, same, state, written = taught("zero", *teacher, "--teach", "0", "--teach-inner", "0")
        self.assertNotIn("taught by", said)
        self.assertTrue(all(torch.equal(v, same[k]) for k, v in model.items()) and written == file)
        self.assertTrue(all(torch.equal(v, state[i][k]) for i, group in opt.items() for k, v in group.items()))
        for flags, has, lacks in ((("--teach", "0.5", "--teach-inner", "0"), " teacher ", " inner "), (("--teach", "0", "--teach-inner", "1"), " inner ", " teacher ")):
            with self.subTest(flags=flags):
                said, moved, _, _ = taught(has.strip(), *teacher, *flags)
                self.assertFalse(all(torch.equal(v, moved[k]) for k, v in model.items()))
                self.assertTrue(has in line(said, 3, "loss") and lacks not in line(said, 3, "loss"), said)

    def test_a_head_the_teacher_lacks_is_taught_by_the_labels_alone(self):
        """The teacher's pull is of the heads both models have, the cents head's two parts apart: a head the teacher
        lacks takes no gradient of it, so the labels alone move its rows, and a model that says what its teacher says
        is pulled nowhere."""
        cfg, tutor = ripmodels.Config(**NOTES, outputs=ripmodels.PITCHNET_HEADS), ripmodels.Config(**dict(NOTES, cell=6), outputs=ripmodels.PITCHNET_HEADS[:-1])
        torch.manual_seed(1)
        model, teacher = ripmodels.PitchNet(cfg), ripmodels.PitchNet(tutor)
        x = torch.from_numpy(ripmodels.features(played(64, [note(8, 40, 60, "piano")]), 4))[None]
        with torch.no_grad():
            z = teacher(x)
        pulls = train.taught(cfg, model(x), tutor, z, torch.ones(1, 64))
        self.assertEqual(set(pulls), {k for k, _ in tutor.outputs} | {"spread"})
        train.total(pulls).backward()
        heads = train.rows(model)
        self.assertFalse(heads["pitchvoice"][0].weight.grad[heads["pitchvoice"][1]].any())
        self.assertTrue(all(heads[k][0].weight.grad[heads[k][1]].any() for k, _ in tutor.outputs))
        self.assertTrue(all(float(v) == 0.0 for v in train.taught(tutor, z, tutor, z, torch.ones(1, 64)).values()))

    def test_a_taught_runs_checkpoint_resumes_as_the_unbroken_run(self):
        """A run from a start made narrower, taught by the model it was made from, its answers and what its layers are
        fed, stopped after its first step and resumed from its checkpoint, which keeps the channels, ends on the weights of
        the run that was never stopped, to the bit, pulled both ways in its second step as in its first."""
        self.start("wide", self.WIDE)
        flags = ("--teacher", self.at("wide.pt"), "--teach-inner", "1", "--lr", "0.01")
        self.narrow("wide", "whole", *flags, steps=2)
        self.narrow("wide", "part", *flags, steps=1)
        said = self.narrow("wide", "part", *flags, steps=2)
        self.assertIn("resumed at step 1", said)
        self.assertRegex(line(said, 2, "loss"), " teacher .* inner ")
        whole, part = (torch.load(self.at(name + ".pt")) for name in ("whole", "part"))
        self.assertEqual((whole["step"], part["step"]), (2, 2))
        self.assertTrue(all(torch.equal(v, part["model"][k]) for k, v in whole["model"].items()))

    def test_a_teacher_that_cannot_teach_is_refused_by_why(self):
        """A teacher of another layout of frames or of none, of the other kind of model, or with no head of the run's
        model, and a weight with no teacher or for layers no teacher's channels are kept of, is refused in a line that
        says why, before the corpus is read."""
        wide = self.start("wide", self.WIDE)
        frame = dict(model=ripmodels.FrameModel(ripmodels.Config(**TheBlocks.SHAPE)).state_dict(), layout=ripmodels.LAYOUT, cfg=asdict(ripmodels.Config(**TheBlocks.SHAPE)))
        other = dict(model=wide.state_dict(), cfg=asdict(replace(wide.cfg, outputs=[("onset", 2)])))
        cases = ((dict(other, cfg=asdict(wide.cfg), layout=7), (), "states frame layout 7"), (dict(other, cfg=asdict(wide.cfg)), (), "states no frame layout"),
                 (frame, (), "is a frame model of 2 planes, and this run's a notes model of 4"), (dict(other, layout=ripmodels.LAYOUT), (), "its heads onset are none of this run's"),
                 (None, ("--teach-inner", "1"), "--teach-inner 1.0: this run's model is not made narrower from a model of --teacher's widths"))
        for saved, flags, why in cases:
            with self.subTest(why):
                if saved is not None:
                    torch.save(saved, self.at("teacher.pt"))
                with mock.patch.object(train, "load_corpus", side_effect=AssertionError("the corpus was read")), self.assertRaises(SystemExit) as err:
                    run("--corpus", self.dir.name, "--pitchnet", "--cell", "4", "--teacher", self.at("teacher.pt" if saved is not None else "wide.pt"), "--out", self.at("none.bin"), *flags)
                self.assertIn(why, str(err.exception))
        with self.assertRaises(SystemExit) as err:
            run("--corpus", self.dir.name, "--pitchnet", "--cell", "4", "--teach", "0.5", "--out", self.at("none.bin"))
        self.assertIn("no --teacher whose answers they weigh", str(err.exception))


class TheBatches(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        """loops of noise, half with drums, a note of them gliding, a corpus of recorded drums naming their keys and a
        noise bank, and a run's flags that draw a window through each share: shuffled, ringing, through the channel,
        drums laid over, a corpus mixed in, another drawn and singing among the chunks"""
        cls.dir = tempfile.TemporaryDirectory()
        at = lambda name: os.path.join(cls.dir.name, name)
        rng = np.random.default_rng(1)
        noise = lambda lab: np.log1p(rng.random((96, ripmodels.VALUES))).astype(np.float32)
        hit = lambda f, drum: {"frame": f, "end": f, "drum": drum, "midi": 0, "vel": 0.8, "wave": -1, "family": F["drums"]}
        loops = [{"bpm": 120, "bars": 1, "events": [note(4, 40, 60, "piano", voice(0.1), 4), note(20, 70, 67, "guitar", cents=[0.0] * 25 + [50.0] * 25)]
                  + ([hit(8 * k, k % 3) for k in range(12)] if i % 2 else [])} for i in range(6)]
        kit = [(36, 0), (38, 1), (42, 2), (45, -1), (49, -1), (46, 2), (37, 1), (51, 2)]  # keys and their lines
        recorded = [{"events": [{**hit(6 * k, kit[k % 8][1]), "key": kit[k % 8][0]} for k in range(16)]}] * 2
        for name, labels in (("loops", loops), ("drums", recorded)):
            os.mkdir(at(name))
            corpus(at(name), labels, 96, noise)
        np.savez(at("noise.npz"), white=(0.5 + rng.random((400, ripmodels.VALUES))).astype(np.float32), room=np.zeros(ripmodels.VALUES, np.float32))
        cls.flags = ["--corpus", at("loops"), "--out", at("out.bin"), "--holdout", "0", "--batch", "2", "--pcen", "--shuffle", "0.5",
                     "--ring", "0.5", "--channel", at("noise.npz") + ":0.5", "--over", at("drums") + ":0.5", "--mix", at("drums") + ":0.2",
                     "--extra", at("loops") + ":0.3", "--sung", at("loops") + ":0.5"]

    @classmethod
    def tearDownClass(cls):
        cls.dir.cleanup()

    def test_a_batch_is_the_same_whatever_number_of_builders_builds_it(self):
        """Batch k is drawn from a stream of the run's seed, its shard and k alone, so a run hands its device the same
        tensors built by one builder, two or three."""
        one = handed(*self.flags, steps=6)
        for builders in ("2", "3"):
            with self.subTest(builders=builders):
                self.assertTrue(same(handed(*self.flags, "--builders", builders, steps=6), one))

    def test_the_builders_fork_before_a_window_of_the_validation_is_made(self):
        """No window held out or validated on is made before a run's builders fork, so a builder holds none of them, though
        the run reads them before a step; a window's sound is made once and kept, its targets anew at every reading, alike."""
        made, forked, real = [], [], train.sample
        with mock.patch.object(train, "sample", lambda *a, **kw: (made.append(1), real(*a, **kw))[1]), mock.patch.object(train.gc, "freeze", lambda: forked.append(len(made))):
            run(*self.flags, "--holdout", "2", "--validate", os.path.join(self.dir.name, "drums"), "--carry", "--every", "1", steps=2)
        self.assertEqual((forked, len(made)), ([0], 4 * 3))  # four recordings of three windows, each scored before a step and after each
        frs, tgs, _ = train.validation(train.load_corpus(os.path.join(self.dir.name, "loops"))[1], 32, 4)
        self.assertIs(frs[4], frs[4])
        self.assertIsNot(tgs[4], tgs[4])
        self.assertTrue(same([(frs[4], tgs[4])], [(frs[4], tgs[4])]))

    def test_a_run_resumed_at_step_k_is_handed_the_batches_the_unbroken_run_was(self):
        """A run stopped at step 3 and resumed from its checkpoint trains steps 4 to 6 on the batches the run that
        never stopped trained them on, not on its first three again."""
        whole = handed(*self.flags, steps=6)
        with tempfile.TemporaryDirectory() as d:
            first = handed(*self.flags, "--checkpoint", os.path.join(d, "run.pt"), steps=3)
            rest = handed(*self.flags, "--checkpoint", os.path.join(d, "run.pt"), "--builders", "2", steps=6)
        self.assertTrue(same(first + rest, whole))
        self.assertFalse(same(rest, whole[:3]))

    def test_a_pass_trained_in_pieces_ends_as_the_unbroken_run(self):
        """A run stopped at a step ends once that step's checkpoint is written, exporting nothing and leaving no builder;
        run again it trains nothing; carried on to the pass's end, its checkpoint and its file are the unbroken run's,
        to the bit."""
        with tempfile.TemporaryDirectory() as d:
            at = lambda name: os.path.join(d, name)

            def pass_(name, *more):  # each run numbering its voices' genes from none, as a process of its own does
                with mock.patch.object(train, "GENES", array.array("f")):
                    return run(*self.flags, "--every", "2", "--builders", "2", "--checkpoint", at(name + ".pt"), "--out", at(name + ".bin"), *more, steps=6)
            pass_("whole")
            self.assertEqual(pass_("piece", "--stop-at", "4").splitlines()[-1], "stopped at step 4, its checkpoint written; nothing exported")
            self.assertFalse(os.path.exists(at("piece.bin")) or multiprocessing.active_children())
            with open(at("piece.pt"), "rb") as f:
                piece = f.read()
            self.assertIn("nothing trained", pass_("piece", "--stop-at", "4"))
            with open(at("piece.pt"), "rb") as f:
                self.assertEqual(f.read(), piece)
            self.assertEqual(torch.load(at("piece.pt"))["step"], 4)
            pass_("piece")
            whole, piece = (torch.load(at(name + ".pt")) for name in ("whole", "piece"))
            self.assertEqual((piece["step"], piece["model"].keys(), piece["opt"]["param_groups"]), (6, whole["model"].keys(), whole["opt"]["param_groups"]))
            for k, v in whole["model"].items():
                self.assertTrue(torch.equal(piece["model"][k], v), k)
            for i, state in whole["opt"]["state"].items():
                for k, v in state.items():
                    self.assertTrue(torch.equal(piece["opt"]["state"][i][k], v), (i, k))
            with open(at("whole.bin"), "rb") as f, open(at("piece.bin"), "rb") as g:
                self.assertEqual(f.read(), g.read())

    def test_a_stop_where_no_piece_can_end_is_refused(self):
        """A stop with no checkpoint to carry on from, at a step no checkpoint is written at, or at the pass's last step
        is refused before anything is trained."""
        with tempfile.TemporaryDirectory() as d:
            ck = os.path.join(d, "run.pt")
            for words in (("--stop-at", "4"), ("--checkpoint", ck, "--stop-at", "3"), ("--checkpoint", ck, "--stop-at", "6")):
                with self.subTest(words=words), self.assertRaises(SystemExit) as err:
                    run(*self.flags, "--every", "2", *words, steps=6)
                self.assertTrue(str(err.exception).startswith("--stop-at "))
            self.assertFalse(os.path.exists(ck))

    def test_two_shards_draw_different_batches(self):
        """Two shards of one seed draw no batch alike."""
        a, b = (handed(*self.flags, "--shard-seed", shard, steps=3) for shard in ("0", "1"))
        self.assertFalse(any(torch.equal(x, y) for (x, _), (y, _) in zip(a, b)))

    def test_a_run_asks_every_other_head_as_a_model_without_the_struck_heads_and_the_pieces_is_asked(self):
        """Over a run's batches drawn through every share, recorded drums naming their keys among them, a model grown
        the struck heads and a kit's pieces has every other head's loss a model without them has, within what the wider
        output layer's sums give, and its total is that and theirs, the pieces' mean, the cymbals' and the clap's; they are asked in some
        batches and not in others."""
        old = ripmodels.Config(channels=4, dim=8, heads=2, layers=1, ffn=16, window=4, outputs=heads_before("struck"))
        start = ripmodels.FrameModel(old)
        grown = ripmodels.FrameModel(ripmodels.Config(**{**asdict(old), "outputs": list(ripmodels.HEADS)}))
        grown.load_state_dict(ripmodels.carried(grown, old, start.state_dict()))
        added, asked = {"struck", "struckvel", "total", *ripmodels.KIT}, set()
        for x, t in handed(*self.flags, steps=12):
            with torch.no_grad():
                was, now = train.losses(start, x, t), train.losses(grown, x, t)
            self.assertEqual({k for k in now if k not in added}, {k for k in was if k != "total"})
            for k, v in was.items():
                if k != "total":
                    self.assertAlmostEqual(now[k].item(), v.item(), delta=1e-6 * max(1.0, abs(v.item())), msg=k)
            pieces = sum(sum(now[p] for p in of) / len(of) for of in (ripmodels.PIECES, ripmodels.CYMBALS, ripmodels.CLAPS))
            want = (was["total"] + now["struck"] + 2.0 * now["struckvel"] + pieces).item()
            self.assertAlmostEqual(now["total"].item(), want, delta=1e-6 * max(1.0, abs(want)))
            asked.add(bool(t["keyed"].any()))
        self.assertEqual(asked, {True, False})

    def test_without_a_placed_start_every_target_and_loss_is_as_without_reaches(self):
        """A digest of every other target over windows cut anywhere and padded, of labels whose notes hold their pitch
        or move, cents placed or not, two to a cell or outside the pitches, beside drums, is pinned, a placed start's
        targets unset there and in a run's batches of every kind, whose every loss is bit for bit an onset's and a
        strike's asked at every frame, written out here; a change to what a window holds pins it again. Of no kit, hit
        left out or key the masks are empty, so the digest leaves them, what they ask and what is struck, where a drum is."""
        rng, digest = random.Random(5), hashlib.sha1()
        with mock.patch.object(train, "GENES", array.array("f")):
            for _ in range(24):
                frames, events = rng.choice([90, 300, 700]), []
                for _ in range(rng.randrange(5, 40)):
                    t = rng.randrange(-2, frames + 2)
                    if rng.random() < 0.25:
                        events.append({"frame": t, "end": t, "drum": rng.randrange(3), "midi": 0, "vel": 0.8, "wave": -1, "family": F["drums"]})
                        continue
                    e = note(t, t + rng.choice([-1, 1, 5, 30, 120, 400]), rng.choice([15, 21, 52, 60, 60, 61, 108, 115]), rng.choice(ripmodels.FAMILIES),
                             voice(rng.random()) if rng.random() < 0.5 else None, rng.randrange(5))
                    if rng.random() < 0.5:  # its cents a frame, a recording's null where its track is unvoiced
                        e["cents"] = [None if "voice" not in e and rng.random() < 0.2 else rng.uniform(-60, 60) for _ in range(e["end"] - t)]
                    events.append(e)
                lab = label(events, frames, tuning=rng.choice([0.0, 50.0, -50.0, 23.4]))
                for start in rng.sample(range(frames), 3):
                    t = train.targets(Frames(frames), lab, start, rng.choice([86, 512]), rng.random() < 0.5)
                    self.assertEqual((t["struck"].tolist(), int(t["left"].sum()), int(t["pieces"].sum() + t["keyed"].sum())), (t["drums"].max(1).tolist(), 0, 0))
                    for k in sorted(set(t) - {"kit", "left", "struck", "struckvel", "struckask", "pieces", "keyed"}):
                        if k in PLACED_STARTS:
                            self.assertFalse(t[k].any(), k)
                            continue
                        digest.update(f"{k} {t[k].dtype} {t[k].shape}".encode() + np.ascontiguousarray(t[k]).tobytes())
        # pinned again as its labels hold two notes to a cell, where an end the other sounds through is no release (TheRelease); no other target moved
        self.assertEqual(digest.hexdigest(), "c37d78c7a22751d6a2792239372264382c6a2b26")

        def marks(logits, marks, stretch, weight, starts, valid, weighs=None):  # every valid frame asked its marks, as the other heads are
            l = torch.nn.functional.binary_cross_entropy_with_logits(logits, marks, pos_weight=weight, reduction="none")
            return (l.mean(-1) * valid).sum() / valid.sum().clamp(min=1)
        torch.manual_seed(4)
        model = ripmodels.FrameModel(ripmodels.Config(channels=4, dim=8, heads=2, layers=1, ffn=16, window=4))
        for x, t in handed(*self.flags, steps=6):
            self.assertFalse(any(t[k].any() for k in PLACED_STARTS))
            got = train.losses(model, x, t)
            with mock.patch.object(train, "rise_loss", marks):
                want = train.losses(model, x, t)
            self.assertEqual(got.keys(), want.keys())
            for k in got:
                self.assertTrue(torch.equal(got[k], want[k]), k)


def played(frames, events) -> np.ndarray:
    """a loop's frames as a corpus stores them: sounding's notes, and each drum hit a burst over its drum's third of
    the bands in both planes, for two frames"""
    e = np.expm1(sounding(frames, [x for x in events if x["drum"] < 0]).astype(np.float64)) / 100
    for x in events:
        if x["drum"] >= 0:
            third = np.arange(x["drum"] * ripmodels.BANDS // 3, (x["drum"] + 1) * ripmodels.BANDS // 3)
            e[x["frame"]:x["frame"] + 2, np.concatenate([third, ripmodels.BANDS + third])] += 0.3
    return np.log1p(100 * e).astype(np.float32)


def kind(d, seed, loops=40, frames=128, families=("piano", "guitar")) -> None:
    """a corpus of one kind on disk, its seed's draw of it: each loop notes one after another, each of seven pitches
    and of a family of families, over a kick and a hat"""
    rng = random.Random(seed)
    labels = []
    for _ in range(loops):
        events, t = [], 2
        while t < frames - 12:
            n = rng.randrange(6, 20)
            events.append(note(t, min(t + n, frames - 1), rng.choice([48, 52, 55, 60, 64, 67, 72]), rng.choice(families)))
            t += n + rng.randrange(6)
        events += [{"frame": f, "end": f, "drum": drum, "midi": 0, "vel": 0.8, "wave": -1, "family": F["drums"]}
                   for drum, every in ((0, 32), (2, 8)) for f in range(rng.randrange(every), frames - 2, every)]
        labels.append({"events": events})
    os.makedirs(d, exist_ok=True)
    corpus(d, labels, frames, lambda lab: played(frames, lab["events"]))


def passed(*flags, steps) -> tuple:
    """a pass of the shape the rate's tests train, a reading every 20 steps over 8 held-out loops: what it printed,
    and each held-out reading's windows in turn, with the weights read"""
    seen, real = [], train.evaluate

    def evaluate(model, *args, **kw):
        v = real(model, *args, **kw)
        seen.append({**v["windows"], "weights": {k: t.detach().clone() for k, t in model.state_dict().items()}})
        return v
    with mock.patch.object(train, "evaluate", evaluate):
        said = run("--batch", "8", "--dim", "16", "--ffn", "32", "--attention-window", "8", "--holdout", "8", "--every", "20", "--lr", "0.01", *flags, steps=steps)
    return said, seen


def line(said: str, step: int, kind: str = "held-out") -> str:
    """the held-out line of a step, or its line of another kind"""
    return next(x for x in said.splitlines() if x.startswith(f"step {step} {kind} "))


def stalls(gain, first, due, trials=20000, readings=60) -> float:
    """how often a figure gaining `gain` noises a reading stalls in a stretch from a reading kept: each reading off by
    chance, its difference from another of one standard error, a gain counted past the noise, and a stall once the
    readings without one reach due(d), d what the first `first` of them read on the reading kept"""
    rng = np.random.default_rng(2)
    y = -train.NOISE * gain * np.arange(readings) + rng.normal(0, 1 / math.sqrt(2), (trials, readings))
    ref, count, need, stretches, stalled = y[:, 0].copy(), np.zeros(trials, int), np.full(trials, readings), 0, 0
    for t in range(1, readings):
        gained = ref - y[:, t] > train.NOISE
        count = np.where(gained, 0, count + 1)
        read = count == first
        need[read] = [due(d) for d in (y[:, t] - ref)[read]]
        stall = count >= need
        stretches, stalled = stretches + int((gained | stall).sum()), stalled + int(stall.sum())
        ref, count, need = np.where(gained | stall, y[:, t], ref), np.where(stall, 0, count), np.where(gained | stall, readings, need)
    return stalled / stretches


class Replay:
    """The rate's rule replayed on readings and no model. Its weights are each loop's loss a head a notes model's pass
    is read by; a step moves them by its rate over --lr, down by a gain and about by a jitter (move), or a test lays
    them (put). Rate reads them, keeps them and puts them back as a model's; the optimizer holds no state."""

    LOOPS, HEADS = 100, train.READ[True]

    def __init__(self, fine=None, readings=12, top=1e-4, seed=0, carried=None, wide=None):
        self.rng = np.random.default_rng(seed)
        self.x = {h: torch.zeros(self.LOOPS, dtype=torch.float64) for h in self.HEADS}
        self.state = {}
        with mock.patch.object(train, "rows", lambda model: {}):  # a latent has no head's rows to raise alone
            self.rate = train.Rate(self, self, top, readings, 1, train.STALL if wide is None else wide, tuple((h, 1.0) for h in self.HEADS))
        self.rate.load(carried)
        self.rate.fine = self.rate.fine if fine is None else fine
        self.step, self.rolled = 0, 0
        self.said = [self.read()]

    def state_dict(self) -> dict:
        return self.x

    def load_state_dict(self, state) -> None:
        self.x = {h: v.clone() for h, v in state.items()}

    def read(self) -> str:
        """the weights read at this step, as a held-out line's rate says them, and what the reading called for done"""
        w = {h: v.clone() for h, v in self.x.items()}
        line = self.rate.read(self.step, {**w, "decoders": sum(w.values()), "loop": torch.arange(self.LOOPS)})
        self.rolled += self.step - self.rate.undo[2] if self.rate.undo else 0
        self.rate.settle()
        return line

    def put(self, level: float, at: float) -> str:
        """the next reading, laid: its sum level over the first's, and |at - another's at| the noise between the two"""
        spread = at * math.sqrt(self.LOOPS - 1) / train.NOISE * torch.tensor([1.0, -1.0], dtype=torch.float64).repeat(self.LOOPS // 2)
        self.x = {h: (level + spread) / len(self.HEADS) for h in self.HEADS}
        self.step += 1
        self.said.append(self.read())
        return self.said[-1]

    def move(self, gain: float) -> str:
        """the next reading, drawn: a step at the rule's rate, a fine one gaining `gain` of its reading's noise"""
        r = self.rate.at(self.step) / self.rate.top
        g = gain * train.NOISE / math.sqrt(len(self.HEADS) * self.LOOPS)
        self.x = {h: v - g * r + r * torch.from_numpy(self.rng.normal(0, 1, self.LOOPS)) for h, v in self.x.items()}
        self.step += 1
        self.said.append(self.read())
        return self.said[-1]

    def carried(self) -> dict:
        return {k: getattr(self.rate, k) for k in self.rate.CARRIED}


class TheRate(unittest.TestCase):
    """The rate of a pass that carries on, doc/rip-training.md §8: its constants by their procedures, and its rules
    on drawn and laid readings (Replay) and on corpora of one kind the tests render, from a pass that began a chain."""

    @classmethod
    def setUpClass(cls):
        cls.dir = tempfile.TemporaryDirectory()
        cls.at = staticmethod(lambda name: os.path.join(cls.dir.name, name))
        for k in range(2):
            kind(cls.at(f"kind{k}"), k + 1)
        passed("--corpus", cls.at("kind0"), "--out", cls.at("first.bin"), "--checkpoint", cls.at("first.pt"), "--carry", steps=300)

    @classmethod
    def tearDownClass(cls):
        cls.dir.cleanup()

    def test_a_difference_by_chance_alone_crosses_a_readings_noise_at_alpha(self):
        """A reading's noise is NOISE standard errors of the mean difference over the same windows, a loop's windows
        one draw: two models alike but for chance, read on 200 loops of three windows that share their loop's sound,
        differ past it one way ALPHA of the time; counted window by window, as if each were a draw of its own, more
        than three times as often."""
        rng, loops, crossed, naive = np.random.default_rng(1), np.repeat(np.arange(200), 3), 0, 0
        for _ in range(4000):
            d = np.repeat(rng.normal(0, 1, 200), 3) + rng.normal(0, 1, 600)
            mean, noise = train.apart(d, np.zeros(600), loops)
            crossed += mean < -noise
            naive += mean < -train.NOISE * d.std(ddof=1) / math.sqrt(600)
        self.assertAlmostEqual(crossed / 4000, train.ALPHA, delta=0.007)
        self.assertGreater(naive / 4000, 3 * train.ALPHA)

    def test_a_stall_is_the_fewest_readings_a_figure_gaining_one_noise_a_reading_rarely_goes_without_a_gain(self):
        """STALL is the fewest readings without a gain that a figure still gaining one noise a reading, the least a
        reading tells, goes through less often than ALPHA in a stretch from a reading kept (stalls). One fewer stalls
        it more often than ALPHA."""
        self.assertGreater(stalls(1, train.STALL - 1, lambda d: train.STALL - 1), train.ALPHA)
        self.assertLess(stalls(1, train.STALL, lambda d: train.STALL), train.ALPHA)

    def test_a_stalls_count_is_what_the_gain_its_readings_show_takes_to_gain_two_noises(self):
        """A stall's count is read from its first STALL readings without a gain: STALL where they show none on the
        reading kept, else as many as their pace takes to gain two noises (stall). A figure gaining a half of a noise a
        reading stalls at STALL more often than ALPHA and at that count less often; and the rate raises at the third
        reading of three that show no gain, and at the thirteenth where the third shows 0.14 under a noise of 0.3."""
        self.assertEqual([train.stall(d, 1.0) for d in (0.5, 0.0, -0.9, -0.45, -0.22)], [3, 3, 7, 14, 28])
        self.assertGreater(stalls(0.5, train.STALL, lambda d: train.STALL), train.ALPHA)
        self.assertLess(stalls(0.5, train.STALL, lambda d: train.stall(d, train.NOISE)), train.ALPHA)
        none, some = Replay(readings=20), Replay(readings=20)
        for k in (1, 2, 3):
            none.put(0.0, 0.1 * k)
        for k in range(1, 14):
            some.put(-0.14 * min(k, 3) / 3, 0.1 * min(k, 3))
        self.assertIn("3 without a gain: raised to 1.0e-04, down to fine over 3 readings", none.said[3])
        self.assertIn("3 without a gain of the 13 the gain they show takes", some.said[3])
        self.assertIn("13 without a gain: raised to 1.0e-04, down to fine over 3 readings", some.said[13])

    def raised(self, level, at, fine=None) -> Replay:
        """a pass raised at its third reading, three that show no gain, the third 0.3 noises from the reading kept, and
        its raise's end laid at level over that reading and `at` noises from it"""
        r = Replay(fine)
        for a in (0.1, 0.2, 0.3, 0.5, 0.9):
            r.put(0.0, a)
        r.put(level, at)
        return r

    def test_a_raise_kept_moves_the_reading_kept_with_the_weights(self):
        """A raise that does not pay and ends within the noise of where it began is kept, and its end is then the
        reading kept, with its weights: the next fine reading is told against it, a gain past the noise between the
        two, where against the reading kept before the raise the raise's whole way lay in its noise."""
        r = self.raised(-0.05, 1.3)
        self.assertIn("not paid, -0.050 on the reading kept at step 0, noise 1.300, and -0.050 on where it began, noise 1.000, "
                      "within its noise: kept, the reading kept now this one", r.said[6])
        self.assertIn("gained, -0.010 on the reading kept at step 6, noise 0.005", r.put(-0.06, 1.305))

    def test_a_raise_goes_back_only_where_it_ends_over_where_it_began_past_the_noise(self):
        """A raise that ends over where it began within the noise between the two is kept, its fine rate as it was; one
        that ends over it past that noise goes back to the weights before it, its steps lost, and its fine rate falls
        by FALL."""
        kept, back = self.raised(0.9, 1.3), self.raised(1.1, 1.3)
        self.assertIn("+0.900 on where it began, noise 1.000, within its noise: kept", kept.said[6])
        self.assertEqual((kept.rate.fine, kept.rolled, round(float(sum(kept.x.values()).mean()), 9)), (5e-5, 0, 0.9))
        self.assertIn("+1.100 on where it began, noise 1.000, over past their own noise: pitch, strike, release: "
                      "fallen back to step 3's weights, fine 2.5e-05", back.said[6])
        self.assertEqual((back.rate.fine, back.rolled, round(float(sum(back.x.values()).mean()), 9)), (2.5e-5, 3, 0.0))

    def test_a_raise_that_pays_raises_the_fine_rate_and_no_further_than_lr(self):
        """The fine rate rises by FALL where a raise pays, its end under the reading kept past the noise, and never
        over --lr; a gain at the fine rate leaves it where it is."""
        paid, high = self.raised(-1.5, 1.3, 2e-5), self.raised(-1.5, 1.3, 8e-5)
        self.assertIn("paid, -1.500 on the reading kept at step 0, noise 1.300: kept, fine risen to 4.0e-05", paid.said[6])
        self.assertIn("gained, -0.500 on the reading kept at step 6, noise 0.100", paid.put(-2.0, 1.4))
        self.assertEqual((paid.rate.fine, high.rate.fine), (4e-5, 1e-4))

    def test_a_figure_gaining_under_its_noise_keeps_its_fine_rate_from_pass_to_pass(self):
        """Replayed over forty chains of four passes from a checkpoint that carries no rate, twelve drawn readings a
        pass: a figure gaining a quarter of a reading's noise at every reading ends with its fine rate at or over where
        it began in three chains of four and within an octave under it in nine of ten, under a step in twenty rolled
        back; one gaining nothing ends within an octave under it at the median, under a step in ten rolled back."""
        for gain, most in ((0.25, 0.05), (0.0, 0.1)):
            fines, rolled = [], 0
            for chain in range(40):
                carried = None
                for k in range(4):
                    r = Replay(seed=100 * chain + k, carried=carried)
                    for _ in range(12):
                        r.move(gain)
                    carried, rolled = r.carried(), rolled + r.rolled
                fines.append(carried["fine"])
            with self.subTest(gain=gain):
                self.assertGreaterEqual(float(np.quantile(fines, 0.1 if gain else 0.5)), 2.5e-5)
                self.assertGreaterEqual(float(np.mean(np.array(fines) >= 5e-5)), 0.75 if gain else 0.0)
                self.assertLess(rolled / (40 * 4 * 12), most)

    def test_a_pass_that_carries_on_is_read_by_the_heads_audio_reads_from_its_model(self):
        """A pass that carries on sums, as its decoders' loss, the heads audio reads from its model in a pair, which
        pick its step and move its rate: a frame model's onset, drums, beat, bar line and what is struck and how hard,
        here a corpus that lists no beat, a notes model's pitch, strike and release. A run without the word sums every
        decoders' head."""
        flags = ("--corpus", self.at("kind1"), "--out", self.at("read.bin"))
        said, frame = passed(*flags, "--init", self.at("first.pt"), "--carry", steps=20)
        _, plain = passed(*flags, "--init", self.at("first.pt"), steps=20)
        _, notes = passed(*flags, "--pitchnet", "--cell", "4", "--carry", steps=20)
        self.assertIn("read by its onset, drums, beat, downbeat, struck, struckvel, the heads audio reads from a frame model in a pair", said)
        self.assertTrue(torch.equal(frame[0]["decoders"], frame[0]["onset"] + frame[0]["drums"] + frame[0]["struck"] + 2.0 * frame[0]["struckvel"]))
        self.assertTrue(torch.equal(plain[0]["decoders"], sum(f * plain[0][h] for h, f in train.DECODERS if h in plain[0])))
        self.assertTrue(torch.equal(notes[0]["decoders"], notes[0]["pitch"] + notes[0]["strike"] + notes[0]["release"]))

    def test_a_gain_bought_with_a_decoders_head_falling_past_its_noise_is_no_better(self):
        """A reading is better than another when the decoders' loss is under the other's past its noise and no
        decoders' head is over its own past that head's noise: a gain past the noise is better; the same gain bought
        with the strikes falling past theirs is not, nor a gain within the noise."""
        rng, loops = np.random.default_rng(3), torch.arange(20).repeat_interleave(3)
        base = {h: rng.uniform(0.2, 0.4, 60) for h, _ in train.DECODERS}

        def reading(**by):
            w = {h: torch.from_numpy(base[h] + by.get(h, 0.0) + rng.normal(0, 0.01, 60)) for h, _ in train.DECODERS}
            return {**w, "decoders": sum(f * w[h] for h, f in train.DECODERS), "loop": loops}
        old = reading()
        self.assertEqual(train.better(old, reading(onset=-0.1))[::3], (True, []))
        self.assertEqual(train.better(old, reading(onset=-0.15, strike=0.05))[::3], (False, ["strike"]))
        self.assertEqual(train.better(old, reading(onset=-0.002))[::3], (False, []))

    def test_without_carry_the_schedule_is_todays_bit_for_bit(self):
        """A run without the new words is today's: from --init's weights alone, a fresh optimizer though the
        checkpoint holds one, the rate down a cosine from --lr to zero, no reading before a step and no rate in its
        checkpoint. Its weights are, bit for bit, those of that schedule written out here over the batches it was
        handed."""
        with tempfile.TemporaryDirectory() as d:
            at = lambda name: os.path.join(d, name)
            kind(at("kind"), 1, loops=4)
            run("--corpus", at("kind"), "--out", at("start.bin"), "--checkpoint", at("start.pt"), "--lr", "0.01", steps=5)
            seen = handed("--corpus", at("kind"), "--out", at("run.bin"), "--init", at("start.pt"), "--checkpoint", at("run.pt"), "--lr", "0.01", steps=8)
            start, ran = torch.load(at("start.pt")), torch.load(at("run.pt"))
        model = ripmodels.build(ripmodels.shape(start["cfg"]))
        model.load_state_dict(start["model"])
        opt = torch.optim.AdamW(model.parameters(), lr=0.01, weight_decay=0.01)
        for step, (x, t) in enumerate(seen):
            for g in opt.param_groups:
                g["lr"] = 0.01 * 0.5 * (1 + math.cos(math.pi * step / 8))
            loss = train.losses(model, x, t)["total"]
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        self.assertEqual((len(seen), "opt" in start, sorted(ran)), (8, True, ["best", "cfg", "layout", "model", "opt", "step", "validated"]))
        for k, v in model.state_dict().items():
            with self.subTest(tensor=k):
                self.assertTrue(torch.equal(ran["model"][k], v))

    def test_a_pass_that_carries_on_is_not_worse_at_its_first_reading(self):
        """A pass that carries on from the last one's checkpoint, its optimizer's state and its fine rate with its
        weights, reads its start on its fresh corpus's held-out loops before a step, and its first reading is not worse
        than that past the reading's noise; today's schedule from that checkpoint, its optimizer fresh and its rate
        back at --lr, is. A checkpoint of weights alone still carries on, its optimizer fresh and its fine rate a fall
        under --lr."""
        first = torch.load(self.at("first.pt"))
        torch.save({k: first[k] for k in ("model", "layout", "cfg")}, self.at("alone.pt"))
        flags = ("--corpus", self.at("kind1"), "--out", self.at("next.bin"))
        said, carried = passed(*flags, "--init", self.at("first.pt"), "--checkpoint", self.at("carried.pt"), "--carry", steps=20)
        _, today = passed(*flags, "--init", self.at("first.pt"), "--checkpoint", self.at("today.pt"), steps=100)
        alone, _ = passed(*flags, "--init", self.at("alone.pt"), "--checkpoint", self.at("alone2.pt"), "--carry", steps=20)
        start = carried[0]
        self.assertIn(f"carried on, its optimizer: fine {first['rate']['fine']:.1e} carried", said)
        self.assertIn("the start, read before a step", line(said, 0))
        mean, noise = train.apart(carried[1]["decoders"], start["decoders"], start["loop"])
        self.assertLessEqual(mean, noise)
        mean, noise = train.apart(today[0]["decoders"], start["decoders"], start["loop"])
        self.assertGreater(mean, noise)
        self.assertIn("carried on, weights alone, the optimizer fresh: no rate carried, fine 5.0e-03, a fall under --lr", alone)

    def test_a_reading_at_the_fine_rate_worse_than_the_one_kept_falls_back_to_it(self):
        """A reading at the fine rate whose decoders' loss is over the reading kept past its noise falls back: training
        goes on from the kept weights and optimizer's state, here the start's, the fine rate falls by FALL, and the
        line says so."""
        ck = torch.load(self.at("first.pt"))
        ck["rate"]["fine"] = 0.5
        torch.save(ck, self.at("fast.pt"))
        said, _ = passed("--corpus", self.at("kind1"), "--out", self.at("fast.bin"), "--init", self.at("fast.pt"), "--checkpoint", self.at("fell.pt"),
                         "--every", "10", "--lr", "0.5", "--carry", steps=10)
        fell = torch.load(self.at("fell.pt"))
        self.assertRegex(line(said, 10), r"rate 5\.0e-01 fine: \+[0-9.]+ on the reading kept at step 0, noise [0-9.]+: fallen back to step 0's weights, fine 2\.5e-01 \(onset ")
        self.assertEqual(fell["rate"]["fine"], 0.5 * train.FALL)
        for k, v in ck["model"].items():
            self.assertTrue(torch.equal(fell["model"][k], v), k)
        for i, state in ck["opt"]["state"].items():
            for k, v in state.items():
                self.assertTrue(torch.equal(fell["opt"]["state"][i][k], v), (i, k))

    def test_a_figure_made_to_stall_draws_a_raise_and_a_raise_that_does_not_pay_falls_back(self):
        """A carried fine rate too small to move a weight stalls the decoders' figure: after STALL readings without a
        gain the rate is raised to --lr, down half a cosine to the fine rate over STALL readings; a raise that ends no
        better than the reading kept, and worse than where it began, falls the fine rate back by FALL, and training
        goes on from the weights before it, each line saying so."""
        ck = torch.load(self.at("first.pt"))
        ck["rate"]["fine"] = 1e-30
        torch.save(ck, self.at("still.pt"))
        rates, real = [], train.Rate.at

        def at(rate, step):
            rates.append(real(rate, step))
            return rates[-1]
        with mock.patch.object(train.Rate, "at", at):
            said, seen = passed("--corpus", self.at("kind1"), "--out", self.at("still.bin"), "--init", self.at("still.pt"), "--checkpoint", self.at("stalled.pt"),
                                "--every", "10", "--lr", "0.1", "--carry", steps=70)
        self.assertIn("rate 1.0e-30 fine: +0.000 on the reading kept at step 0, noise 0.000, 3 without a gain: raised to 1.0e-01, down to fine over 3 readings", line(said, 30))
        self.assertIn("raised: reading 1 of 3", line(said, 40))
        self.assertRegex(line(said, 60), r"raised: reading 3 of 3, not paid, .*: fallen back to step 30's weights, fine 5\.0e-31")
        self.assertIn("rate 5.0e-31 fine", line(said, 70))
        raised = [1e-30 + (0.1 - 1e-30) * 0.5 * (1 + math.cos(math.pi * k / 30)) for k in range(30)]
        self.assertEqual(rates, [1e-30] * 30 + raised + [5e-31] * 10)
        self.assertGreater(*train.apart(seen[6]["decoders"], seen[3]["decoders"], seen[3]["loop"]))
        self.assertTrue(torch.equal(seen[7]["decoders"], seen[3]["decoders"]))

    def test_a_head_stalled_while_the_decoders_gain_is_moved_alone_and_the_others_hold(self):
        """A head whose own figure goes STALL readings without a gain past its own noise while the decoders' loss
        gains, here the frame's family where every note's is drawn at random, has its rows raised alone, its step
        scaled to a raise's rate: at the raise's end its rows are not where a run that never moved them has them, and
        every decoders' head is within the noise of its own reading since the raise began of where that run has it."""
        cfg = ripmodels.Config(dim=16, heads=2, layers=1, ffn=32, window=8)
        torch.manual_seed(4)
        with tempfile.TemporaryDirectory() as d:
            at = lambda name: os.path.join(d, name)
            kind(at("kind"), 7, families=("piano", "guitar", "strings", "winds"))
            torch.save({"model": ripmodels.FrameModel(cfg).state_dict(), "layout": ripmodels.LAYOUT, "cfg": asdict(cfg)}, at("fresh.pt"))
            flags = ("--corpus", at("kind"), "--out", at("out.bin"), "--init", at("fresh.pt"), "--carry", "--batch", "2")
            said, moved = passed(*flags, "--checkpoint", at("moved.pt"), steps=200)
            with mock.patch.object(train.Rate, "follow_heads", lambda rate, step, w: ""):
                _, held = passed(*flags, "--checkpoint", at("held.pt"), steps=200)
        began = next(step for step in range(20, 141, 20) if "family: " in line(said, step) and "its rows raised to 1.0e-02" in line(said, step))
        self.assertIn("while the decoders' loss has not stalled", line(said, began))
        end = began + 3 * 20
        self.assertIn("family's rows raised: reading 3 of 3", line(said, end))
        k, b = end // 20, began // 20
        rows = lambda run, i: run[i]["weights"]["out.weight"][cfg.slice("family")]
        self.assertTrue(torch.equal(rows(moved, b), rows(held, b)))
        self.assertFalse(torch.equal(rows(moved, k), rows(held, k)))
        for h in ("onset", "drums", "pitch", "voicing", "strike", "release"):
            with self.subTest(head=h):
                apart, _ = train.apart(moved[k][h], held[k][h], moved[k]["loop"])
                _, noise = train.apart(moved[k][h], moved[b][h], moved[k]["loop"])
                self.assertLessEqual(abs(apart), noise)

    def test_a_wide_pass_that_ends_over_its_start_past_the_noise_ends_on_its_start(self):
        """A pass that swings wide reads its start, then runs from --lr down to the fine rate over the pass; at its end
        over its start past the noise, it ends on the start: its checkpoint holds the start's weights and optimizer
        state bit for bit, and the count of passes without a gain kept starts again. --wide 0 makes this pass wide;
        without the word a pass is wide after STALL passes in a row without a gain kept."""
        first = torch.load(self.at("first.pt"))
        flags = ("--corpus", self.at("kind1"), "--out", self.at("wide.bin"), "--init", self.at("first.pt"), "--every", "10", "--carry")
        said, _ = passed(*flags, "--checkpoint", self.at("wide.pt"), "--wide", "0", "--lr", "0.5", steps=30)
        wide = torch.load(self.at("wide.pt"))
        self.assertIn("rate 5.0e-01 wide, down to fine", line(said, 0))
        self.assertRegex(line(said, 30), r"wide: reading 3 of 3, worse, \+[0-9.]+ on the start, noise [0-9.]+.*: ending on the start \(onset ")
        self.assertIn("best held-out decoders' loss", said)
        self.assertIn("at step 0; exporting that", said)
        for k, v in first["model"].items():
            self.assertTrue(torch.equal(wide["model"][k], v), k)
        for i, state in first["opt"]["state"].items():
            for k, v in state.items():
                self.assertTrue(torch.equal(wide["opt"]["state"][i][k], v), (i, k))
        self.assertEqual(wide["rate"]["quiet"], 0)
        first["rate"]["quiet"] = train.STALL
        torch.save(first, self.at("quiet.pt"))
        said, _ = passed("--corpus", self.at("kind1"), "--out", self.at("wide.bin"), "--init", self.at("quiet.pt"), "--every", "10", "--carry",
                         "--checkpoint", self.at("quiet2.pt"), steps=10)
        self.assertIn(f"wide, down to fine {first['rate']['fine']:.1e} over the pass, after 3 passes in a row without a gain kept", line(said, 0))


class TheLayout(unittest.TestCase):
    """The frames the models hear are one layout, ripmodels.LAYOUT: a corpus's manifest, a checkpoint and a noise bank
    of another, or of none, are refused, and the refusal names this one."""

    def refused(self, err, layout):
        said = str(err.exception)
        self.assertIn(ripmodels.LAYOUT_NAME, said)
        self.assertIn("no frame layout" if layout is None else f"frame layout {layout}", said)

    def test_a_corpus_of_another_layout_or_none_is_refused_by_name(self):
        for layout in (None, 0, 2):
            with self.subTest(layout=layout), tempfile.TemporaryDirectory() as d:
                corpus(d, [{"events": []}], layout=layout)
                with self.assertRaises(SystemExit) as err:
                    train.load_corpus(d)
                self.refused(err, layout)
                self.assertIn("export it again", str(err.exception))

    def test_frames_of_another_width_are_refused(self):
        """a loop's frames of one plane are not the layout's two"""
        with tempfile.TemporaryDirectory() as d:
            corpus(d, [{"events": []}])
            with open(os.path.join(d, "loop_000.bands"), "wb") as f:
                f.write(struct.pack("<II", 64, ripmodels.BANDS) + bytes(4 * 64 * ripmodels.BANDS))
            with self.assertRaises(SystemExit) as err:
                train.load_corpus(d)
        self.assertIn(f"{ripmodels.BANDS} values a frame, layout {ripmodels.LAYOUT}'s {ripmodels.VALUES}", str(err.exception))

    def test_a_start_of_another_layout_or_none_is_refused_by_name(self):
        """--init, a resumed --checkpoint and a merge each refuse a .pt of another layout, or of none, before they read its shape."""
        cfg = ripmodels.Config(dim=8, heads=2, layers=1, ffn=16, window=4)
        state = ripmodels.FrameModel(cfg).state_dict()
        for layout in (None, 2):
            with self.subTest(layout=layout), tempfile.TemporaryDirectory() as d:
                at = lambda name: os.path.join(d, name)
                corpus(d, [{"events": [note(0, 10, 60, "piano")]}])
                torch.save({"model": state, "cfg": asdict(cfg), **({} if layout is None else {"layout": layout})}, at("old.pt"))
                for flags in (("--init", at("old.pt")), ("--checkpoint", at("old.pt"))):
                    with self.assertRaises(SystemExit) as err:
                        run("--corpus", d, "--out", at("new.bin"), *flags)
                    self.refused(err, layout)
                with self.assertRaises(SystemExit) as err, mock.patch.object(sys, "argv", ["average.py", "--out", at("mean.bin"), at("old.pt")]):
                    average.main()
                self.refused(err, layout)

    def test_a_noise_bank_of_another_width_is_refused(self):
        with tempfile.TemporaryDirectory() as d:
            np.savez(os.path.join(d, "noise.npz"), white=np.ones((10, ripmodels.BANDS), np.float32), room=np.zeros(ripmodels.BANDS, np.float32))
            with self.assertRaises(SystemExit) as err:
                train.Channel(os.path.join(d, "noise.npz"))
        self.assertIn("make_noise.py", str(err.exception))


class TheVelocity(unittest.TestCase):
    def test_a_strike_whose_velocity_says_nothing_asks_the_velocity_head_nothing(self):
        """A note whose label's vel is -1, as corpus writes for a list whose velocity column says none, or under
        measured for a note it cannot tell apart from the others, is struck as any and asks the velocity head
        nothing: its cells' velocity target is unheard, and whatever the head says there moves no loss, while a note
        of a velocity is asked it."""
        events = [note(4, 20, 60, "guitar", vel=-1), note(4, 20, 64, "guitar", vel=0.6)]
        t = train.targets(Frames(40), label(events), 0, 40)
        for midi, heard, velocity in ((60, 0, 0.0), (64, 1, 0.6)):
            with self.subTest(midi=midi):
                p = midi - LOW
                self.assertEqual(t["strike"][3:6, p].tolist(), [1, 1, 1])
                self.assertEqual(t["heard"][3:6, p].tolist(), [heard] * 3)
                self.assertEqual([round(float(v), 6) for v in t["velocity"][3:6, p]], [velocity] * 3)
        self.assertEqual(int(t["heard"].sum()), 3)
        frs, tgs, _ = train.validation([(Frames(40), label(events))], 40, 2)
        model = Heard(40)
        vel = model.cfg.slice("velocity")

        def loss(at, logit):
            model.y[..., vel] = 0.0
            model.y[0, :, vel.start + at - LOW] = logit
            return train.losses(model, frs[0], tgs[0])["velocity"].item()
        self.assertEqual(loss(60, -5.0), loss(60, 5.0))
        self.assertNotEqual(loss(64, -5.0), loss(64, 5.0))


train_rise = train.rise_loss  # as the module has it, for a test that stands another in its place


def rises(lab, start, window, at, head="onset", struck=()) -> float:
    """the loss of head a window of lab's loop asks of a model silent but at at's frames of the window, a frame each, or
    for the strike a frame and its MIDI pitch, with struck's strikes, a frame and a pitch each, another clip's in it"""
    x, t = train.stack([train.sample(Frames(lab.frames), lab, start, window, 2)])
    for f, midi in struck:
        t["strike"][0, f - 1:f + 2, midi - LOW] = 1
    model = Heard(window)
    for r in at:
        k, cell = (r, 0) if head == "onset" else (r[0], r[1] - LOW)
        model.y[0, k, model.cfg.slice(head).start + cell] = 9.0
    return train.losses(model, x, t)[head].item()


def placed_apart(test: unittest.TestCase, events, laid, struck) -> tuple:
    """a placed loop's targets of its starts beside those of a placed loop of laid's notes and a struck loop of struck's,
    each of them asked as it is alone: the starts' marks and stretches, then the onset and the strike"""
    both = train.targets(Frames(40), label(events, reach=2, placed=True), 0, 40)
    alone = train.targets(Frames(40), label(laid, reach=2, placed=True), 0, 40), train.targets(Frames(40), label(struck), 0, 40)
    test.assertTrue(alone[0]["pitchstarts"].any() and alone[1]["strike"].any())
    keys = [(k, 0) for k in PLACED_STARTS] + [(k, 1) for k in ("onset", "strike")]
    return [both[k].tolist() for k, _ in keys], [alone[i][k].tolist() for k, i in keys]


class ThePlacedStart(unittest.TestCase):
    def test_a_loop_whose_starts_are_placed_marks_each_strike_as_a_stretch_at_its_pitch(self):
        """A loop whose label says its starts are placed, as corpus writes for a list whose starts column says so, marks
        no strike: each start's mark lies at its pitch where a struck loop's strike does, its stretch about it, and a
        shuffled window's chunks of it are placed too, while its frames, cents, velocities and releases are taught as a
        struck loop's are, its starts marked where a struck loop's onsets are."""
        events = [note(4, 20, 60, "guitar", vel=0.6), note(10, 30, 64, "guitar", vel=0.4, cents=[5.0] * 20)]
        struck, placed = (train.targets(Frames(40), label(events, reach=2, placed=p), 0, 40) for p in (False, True))
        self.assertEqual((int(struck["strike"].sum()) > 0, int(placed["strike"].sum())), (True, 0))
        self.assertEqual((struck["placed"].tolist(), placed["placed"].tolist()), ([0] * 40, [1] * 40))
        for k in ("pitch", "voicing", "cents", "asked", "velocity", "heard", "release"):
            np.testing.assert_array_equal(placed[k], struck[k], k)
        np.testing.assert_array_equal(placed["starts"], struck["onset"])
        np.testing.assert_array_equal(placed["pitchstarts"], struck["strike"])
        stretch = np.zeros((40, ripmodels.PITCHES), np.uint8)
        stretch[1:8, 60 - LOW] = stretch[7:14, 64 - LOW] = 2  # each start's reach either side and its mark's frame past it
        np.testing.assert_array_equal(placed["pitchstretch"], stretch)
        self.assertFalse(struck["pitchstretch"].any() or struck["pitchstarts"].any())
        _, spliced = train.shuffled(lambda rng: (Frames(200), label(events, 200, reach=2, placed=True)), 256, 2, random.Random(3))
        self.assertEqual(spliced["placed"].min(), 1)

    def test_a_label_that_marks_its_notes_placed_places_those_alone(self):
        """A placed loop whose label marks its notes one by one, as a mix's does, places the starts it marks alone, even
        where a singer's is not among them: each asks a rise within its reach, at its pitch too, as in a placed loop of
        its own, and every other note's start, struck where it stands, marks the onset and its strike as in a struck loop."""
        sung, played = note(4, 20, 64, "voice", placed=False), note(20, 36, 60, "guitar", placed=True)
        self.assertEqual(*placed_apart(self, [sung, played], laid=[played], struck=[sung]))

    def test_a_loop_placed_whole_places_every_start_but_a_singers_alone_beside_others(self):
        """A placed loop whose label marks no note, as a mix drawn before the mark was, places every note's start, and
        where a singer and others play the singer's alone, the others' struck where they stand."""
        sung, played = note(4, 20, 64, "voice"), note(20, 36, 60, "guitar")
        self.assertEqual(*placed_apart(self, [sung, played], laid=[sung], struck=[played]))
        alone = train.targets(Frames(40), label([played], reach=2, placed=True), 0, 40)
        self.assertEqual((int(alone["strike"].sum()), int(alone["pitchstarts"].sum())), (0, 3))

    def test_a_strike_marked_in_a_frame_no_score_asks_is_neither_found_nor_missed(self):
        """A score counts a labeled strike only in a frame it asks, as the strikes' F1 asks no frame of a placed loop,
        where a note standing where it was struck is still marked."""
        strike, silent = torch.zeros(10, 1), torch.full((10, 1), -9.0)
        strike[3:6] = 1
        self.assertEqual(train.peaks(silent, strike, torch.ones(10), 0.5).tolist(), [0, 0, 0, 1])
        self.assertEqual(train.peaks(silent, strike, torch.zeros(10), 0.5).tolist(), [0, 0, 0, 0])

    def test_a_placed_start_asks_one_rise_within_its_reach_wherever_it_is(self):
        """A placed start asks the onset head no mark but a rise within its stretch, its reach and its mark's frame
        either side: the loss is the same for a rise at any frame of it, more for none, and more still for one just
        outside, which is asked silent; two starts whose stretches touch ask one rise between them; and a stretch the
        window's edge cuts asks none, its start maybe past the edge, nor its frames anything."""
        lab = label([note(20, 40, 60, "voice"), note(60, 70, 62, "voice"), note(69, 80, 64, "voice")], 100, reach=3, placed=True)
        within = [rises(lab, 0, 48, [k]) for k in range(16, 25)]
        self.assertEqual(set(within), {within[0]})
        none, outside = rises(lab, 0, 48, []), [rises(lab, 0, 48, [k]) for k in (15, 25)]
        self.assertGreater(none, within[0])
        self.assertGreater(min(outside), none)
        one, two = rises(lab, 50, 48, [8]), rises(lab, 50, 48, [8, 19])  # stretches 56 to 64 and 65 to 73, touching
        self.assertEqual((one, two, rises(lab, 50, 48, [21])), (one, one, one))
        self.assertGreater(rises(lab, 50, 48, []), one)
        cut = rises(lab, 18, 20, [])  # from frame 18, in the first stretch: frames 0 to 6 hold its rest
        self.assertEqual((rises(lab, 18, 20, [3]), rises(lab, 18, 20, [0, 6])), (cut, cut))
        self.assertAlmostEqual(cut, math.log1p(math.exp(-9.0)), places=6)  # the 13 frames past it, each asked silent

    def test_a_placed_note_asks_one_strike_within_its_reach_at_its_pitch(self):
        """A placed note asks the strike head, at its pitch, no mark but a rise within its stretch, its reach and its
        mark's frame either side: the same loss for a rise at any frame of it, more for none, more still for one just
        outside or at another pitch, each asked silent, and another clip's strike there is asked; a pitch's stretches
        that touch ask one rise, two pitches' two, and one the window cuts none; a rise weighs as a strike would."""
        lab = label([note(20, 40, 60, "voice"), note(60, 70, 62, "voice"), note(69, 80, 62, "voice"), note(60, 75, 64, "voice")], 100, reach=3, placed=True)
        strike = lambda start, window, at, struck=(): rises(lab, start, window, at, "strike", struck)
        within = [strike(0, 48, [(k, 60)]) for k in range(16, 25)]
        self.assertEqual(set(within), {within[0]})
        none, wrong = strike(0, 48, []), [strike(0, 48, [(k, 60)]) for k in (15, 25)] + [strike(0, 48, [(k, 61)]) for k in range(16, 25)]
        self.assertGreater(none, within[0])
        n = 48 * ripmodels.PITCHES - 9  # the cells asked silent, all but the stretch's nine: the stretch weighs one
        self.assertAlmostEqual(none, (n * math.log1p(math.exp(-9.0)) + train.STRIKE_POS * math.log1p(math.exp(9.0))) / (n + 1), places=6)
        self.assertGreater(min(wrong), none)
        self.assertAlmostEqual(min(wrong), max(wrong), places=6)  # one strike heard where none is, wherever
        self.assertGreater(strike(0, 48, [(18, 60)], [(22, 60)]), strike(0, 48, [(22, 60)], [(22, 60)]))
        both = strike(50, 48, [(8, 62), (8, 64)])  # 62's stretches 56 to 64 and 65 to 73, touching, and 64's 56 to 64
        self.assertEqual((strike(50, 48, [(8, 62), (19, 62), (8, 64)]), strike(50, 48, [(21, 62), (8, 64)])), (both, both))
        self.assertGreater(strike(50, 48, [(8, 62)]), both)
        cut = strike(18, 20, [])  # from frame 18, in the first stretch: frames 0 to 6 hold its rest
        self.assertEqual((strike(18, 20, [(3, 60)]), strike(18, 20, [(0, 60), (6, 60)])), (cut, cut))
        self.assertAlmostEqual(cut, math.log1p(math.exp(-9.0)), places=6)  # every cell past it asked silent
        again = label([note(20, 40, 60, "voice"), note(40, 60, 60, "voice")], 100, reach=3, placed=True)  # struck again as it sounds
        with mock.patch.object(train, "STRIKE_AGAIN", 3.0):
            unheard, first, second = (rises(again, 0, 100, at, "strike") for at in ([], [(20, 60)], [(40, 60)]))
        self.assertAlmostEqual((unheard - second) / (unheard - first), 3.0, places=4)

    def test_a_singers_placed_start_weighs_as_asked_and_no_other_does(self):
        """A singer's placed start weighs in the strike's loss --sung-weight cells, three of them as much as a struck note's
        mark, and another player's one cell whatever is asked; at 1, the default, the loss is to the bit the one without."""
        lab = label([note(20, 40, 60, "voice", placed=True), note(60, 75, 64, "strings", placed=True)], 100, reach=3, placed=True)
        silent, missed = math.log1p(math.exp(-9.0)), train.STRIKE_POS * math.log1p(math.exp(9.0))
        n = 100 * ripmodels.PITCHES - 2 * 9  # the cells asked silent, all but the two stretches' nine each
        ways = {"neither": ([], 1, 1), "the singer's": ([(20, 60)], 0, 1), "the other's": ([(60, 64)], 1, 0)}
        for weigh in (1.0, 3.0):
            with mock.patch.object(train, "SUNG_WEIGHS", weigh):
                for how, (at, sung, other) in ways.items():  # a rise heard costs what silence does
                    want = (n * silent + weigh * (missed if sung else silent) + (missed if other else silent)) / (n + weigh + 1)
                    self.assertAlmostEqual(rises(lab, 0, 100, at, "strike"), want, places=6, msg=f"{how} heard, a sung start weighing {weigh}")
        x, t = train.stack([train.sample(Frames(100), lab, 0, 100, 2)])
        y = torch.randn(1, 100, Heard(100).cfg.out_size, generator=torch.Generator().manual_seed(0))
        plain = train.losses(Heard(100), x, t, y)["strike"]
        with mock.patch.object(train, "rise_loss", lambda *a: train_rise(*a[:6])):
            self.assertEqual(train.losses(Heard(100), x, t, y)["strike"].item(), plain.item())
        self.assertEqual(int(t["pitchsung"].sum()), 9)  # the singer's stretch and no other's

    def test_a_familys_name_weighs_as_asked_and_no_others_does(self):
        """A family's cells weigh --name-weight times another's in the loss of what plays each pitch, whose mean stays
        over the cells asked, and no other part of the loss moves; anything but a family and a number over 0 is
        refused."""
        frames = 64
        lab = label([note(0, 20, 60, "winds"), note(20, 50, 64, "strings")], frames)
        x, t = train.stack([train.sample(Frames(frames), lab, 0, frames, 2)])
        model = Said(frames)
        model.say(0, 20, 60, 9.0, "strings")  # the wind's note, named a string's
        y = model.y
        plain, at = train.losses(model, x, t, y), t["pitchfamily"] >= 0
        one = torch.nn.functional.cross_entropy(train.cells(y, CFG, "pitchfamily")[at], t["pitchfamily"][at].long(), reduction="none")
        winds = t["pitchfamily"][at] == F["winds"]
        self.assertEqual((int(winds.sum()), len(one)), (20, 50))
        self.assertAlmostEqual(plain["pitchfamily"].item(), one.mean().item(), places=5)
        with mock.patch.object(train, "NAME_WEIGHS", train.name_weight("winds:3")):
            heavy = train.losses(model, x, t, y)
        self.assertAlmostEqual(heavy["pitchfamily"].item(), (one.sum() + 2 * one[winds].sum()).item() / 50, places=5)
        self.assertGreater(heavy["pitchfamily"].item(), 2 * plain["pitchfamily"].item())
        self.assertEqual({k: v.item() for k, v in heavy.items() if k not in ("pitchfamily", "total")}, {k: v.item() for k, v in plain.items() if k not in ("pitchfamily", "total")})
        self.assertIsNone(train.name_weight(""))
        for wrong in ("winds", "winds:0", "winds:-1", "winds:nan", "winds:inf", "flute:3", "unknown:3", ":3"):
            with self.assertRaises(SystemExit, msg=wrong):
                train.name_weight(wrong)

    def test_a_corpus_of_placed_starts_states_its_reach(self):
        """A corpus whose labels' starts are placed is refused where its manifest states no reach, by the line that
        measures one and writes it there; one that states it gives it to each loop."""
        with tempfile.TemporaryDirectory() as d:
            corpus(d, [{"placed": True, "events": [note(4, 20, 60, "voice")]}])
            with self.assertRaises(SystemExit) as err:
                train.load_corpus(d)
            self.assertIn(f"python3 tool/rip-lab/labels/placefit.py <truth root> reach {d}", str(err.exception))
            corpus(d, [{"placed": True, "events": [note(4, 20, 60, "voice")]}], reach=5)
            self.assertEqual(train.load_corpus(d)[1][0][1].reach, 5)

    def test_a_line_reads_the_onset_and_strike_heads_peaks_against_the_placed_starts_within_their_reach(self):
        """Over loops of placed starts a line gives the onset head's F1 at its peaks over a half against them, a peak
        right within the reach of a start and a start heard with a peak within its reach, the reach, and the strike
        head's so at their pitch, its peaks over the strikes' bars, 0.9 under E3 and 0.7 from it; a line over loops of
        none gives none of it."""
        frames = 128
        lab = label([note(20, 40, 60, "voice"), note(60, 80, 62, "voice"), note(80, 90, 48, "voice"), note(100, 120, 64, "voice")], frames, reach=3, placed=True)
        model = Heard(frames)
        onset, strike = model.cfg.slice("onset").start, model.cfg.slice("strike").start - LOW
        model.y[0, [22, 56, 101, 115], onset] = 9.0  # right, 4 frames off, right, none near
        model.y[0, 60, onset] = -0.4  # under a half
        model.y[0, [21, 61, 81, 101], [strike + 60, strike + 61, strike + 48, strike + 64]] = torch.tensor([9.0, 9.0, 1.4, 1.4])  # right, another pitch, under its bar, over it
        v = train.evaluate(model, *train.validation([(Frames(frames), lab)], frames, 2)[:2], "cpu")
        self.assertAlmostEqual(v["starts"][0], 2 * (2 / 4) * (2 / 4) / (2 / 4 + 2 / 4))
        self.assertEqual(v["starts"][1], 3)
        self.assertAlmostEqual(v["starts"][2], 2 * (2 / 3) * (2 / 4) / (2 / 3 + 2 / 4))
        with tempfile.TemporaryDirectory() as d:
            os.mkdir(os.path.join(d, "struck"))
            corpus(d, [{"placed": True, "events": [note(10, 30, 60, "voice")]}] * 2, reach=3)
            corpus(os.path.join(d, "struck"), [{"events": [note(10, 30, 60, "guitar")]}])
            said = run("--corpus", d, "--out", os.path.join(d, "out.bin"), "--holdout", "1", "--validate", os.path.join(d, "struck")).splitlines()
        held, validation = (next(line for line in said if line.startswith(f"step 1 {name} ")) for name in ("held-out", "validation"))
        self.assertRegex(held, r", placed starts' F1 \d\.\d{3} within 3 frames, their strikes' \d\.\d{3} \(")
        self.assertNotIn("placed starts", validation)

    def test_shuffled_windows_and_drums_laid_over_carry_the_reaches(self):
        """A shuffled window's chunks of a loop of placed starts keep each start's stretches where they fall in the
        chunk, and drums laid over a window keep them as they were, a hit inside one marked as a hit is anywhere: the
        onset's and at its pitch the strike's."""
        lab = label([note(40, 60, 60, "voice")], 86, reach=3, placed=True)  # a chunk long: every clip of it is the whole loop
        _, spliced = train.shuffled(lambda rng: (Frames(86), lab), 256, 2, random.Random(1))
        want = np.zeros(256, np.uint8)
        for at in (0, 86, 172):
            want[at + 36:at + 45] = 2
        self.assertEqual(spliced["stretch"].tolist(), want.tolist())
        for k in ("stretch", "starts"):
            np.testing.assert_array_equal(spliced["pitch" + k], np.where(np.arange(ripmodels.PITCHES) == 60 - LOW, spliced[k][:, None], 0), k)
        hits = label([{"frame": f, "end": f, "drum": 0, "midi": 0, "vel": 0.8, "wave": -1, "family": F["drums"]} for f in (38, 70)], 86)
        _, plain = train.sample(Frames(86), lab, 0, 86, 2)
        _, laid = train.sample(Frames(86), lab, 0, 86, 2, (Frames(86), hits, 0.0), random.Random(1))
        for k in ("stretch", "pitchstretch", "pitchstarts"):
            np.testing.assert_array_equal(laid[k], plain[k], k)
        self.assertEqual((laid["onset"][37:40].tolist(), int(plain["onset"].sum())), ([1, 1, 1], 0))


def unasked(d, *rows, head="loop\tfrom frame\tto frame\twhy"):
    """a corpus's unasked.tsv, a row a stretch: its loop, its first frame, the frame past its last and why"""
    with open(os.path.join(d, "unasked.tsv"), "w") as f:
        f.write("".join(line + "\n" for line in (head, *("\t".join(map(str, row)) for row in rows))))


class WhatALabelCannotTell(unittest.TestCase):
    """The stretches of frames a corpus's unasked.tsv names, where no head is asked anything"""

    def loaded(self, d) -> tuple:
        with contextlib.redirect_stdout(io.StringIO()) as said:
            return train.load_corpus(d)[1], said.getvalue()

    def test_the_frames_a_corpus_names_ask_nothing_and_every_other_target_stands(self):
        """The frames of a loop's stretches are asked nothing in every window that holds one, at its edges and at the loop's
        end, where a stretch that reaches past it is cut; every other target there, and all of a loop the file does not
        name, is what it is without the file. A run says how many frames ask nothing, one two rows name counted once."""
        events = [note(4, 20, 60, "piano"), note(18, 40, 64, "guitar"), note(41, 63, 40, "bass"), hit(30, 0), hit(52, 1)]
        with tempfile.TemporaryDirectory() as d:
            corpus(d, [{"events": events}] * 2)
            plain, silent = self.loaded(d)
            unasked(d, ("loop_001", 50, 90, "two readers differ"), ("loop_001", 10, 20, "a muted chord"), ("loop_001", 15, 18, "a slap"))
            dark, said = self.loaded(d)
        self.assertEqual((silent, said), ("", f"24 frames of {d} ask nothing: the 3 stretches of its unasked.tsv\n"))
        asked = [1.0] * 10 + [0.0] * 10 + [1.0] * 30 + [0.0] * 14
        for start, window in ((0, 64), (0, 16), (15, 16), (19, 16), (20, 30), (40, 32), (49, 32), (56, 32)):
            with self.subTest(start=start, window=window):
                (one, other), (was, now) = ([train.targets(*loop, start, window) for loop in loops] for loops in zip(plain, dark))
                self.assertEqual(now["valid"].tolist(), (asked + [0.0] * window)[start:start + window])
                self.assertEqual(was["valid"].tolist(), ([1.0] * 64 + [0.0] * window)[start:start + window])
                self.assertEqual(was.keys(), now.keys())
                for k in was:
                    np.testing.assert_array_equal(one[k], other[k], k)
                    if k != "valid":
                        np.testing.assert_array_equal(was[k], now[k], k)

    def test_a_label_wrong_where_nothing_is_asked_moves_no_loss(self):
        """A label with a wrong note, name and hit inside a stretch gives a frame model and a notes model every loss the right
        one gives, to the bit; the same mistake outside it gives another. The starts are struck, then placed, a placed
        one asked anywhere within its reach."""
        right = [note(4, 20, 60, "piano"), note(31, 45, 64, "guitar"), note(70, 90, 40, "bass")]
        wrong = {"inside": right[:1] + [note(33, 44, 66, "strings"), hit(38, 1)] + right[2:], "outside": right[:2] + [note(72, 88, 42, "strings"), hit(80, 1)]}
        for placed in (False, True):
            said = {}
            for name, events in {"right": right, **wrong}.items():
                with tempfile.TemporaryDirectory() as d:
                    corpus(d, [{"events": events, **({"placed": True} if placed else {})}], 100, reach=3)
                    unasked(d, ("loop_000", 26, 52, "two readers differ"))
                    x, t = train.stack([train.sample(*self.loaded(d)[0][0], 0, 100, 2)])
                for model in (Heard(100), Said(100)):
                    y = torch.randn(1, 100, model.cfg.out_size, generator=torch.Generator().manual_seed(1))
                    said[name, type(model)] = {k: v.item() for k, v in train.losses(model, x, t, y).items()}
            for model in (Heard, Said):
                with self.subTest(placed=placed, model=model.__name__):
                    self.assertEqual(said["inside", model], said["right", model])
                    self.assertNotEqual(said["outside", model]["total"], said["right", model]["total"])

    def test_a_placed_start_whose_stretch_touches_one_asks_no_rise(self):
        """A placed start's own stretch that holds a frame that asks nothing asks no rise, over all of it and at its pitch
        alone, as its start may lie there; another start's, and another pitch's beside it, asks its own."""
        lab = label([note(20, 40, 60, "voice"), note(26, 40, 64, "voice"), note(60, 80, 62, "voice")], 100, reach=3, placed=True)
        plain = train.targets(Frames(100), lab, 0, 100)
        lab.blank = np.array([[14, 17]])
        t = train.targets(Frames(100), lab, 0, 100)
        rise = lambda t: [(k, int(p), sorted(set(c[c > 0].tolist()))) for k, a in (("onset", t["stretch"][:, None]), ("strike", t["pitchstretch"]))
                          for p, c in ((p, a[:, p]) for p in np.flatnonzero(a.any(0)))]
        self.assertEqual(rise(plain), [("onset", 0, [2])] + [("strike", p - LOW, [2]) for p in (60, 62, 64)])
        self.assertEqual(rise(t), [("onset", 0, [1, 2])] + [("strike", p - LOW, [k]) for p, k in ((60, 1), (62, 2), (64, 2))])
        self.assertEqual(np.flatnonzero(t["stretch"] == 1).tolist(), list(range(16, 31)))  # the first two starts' stretches touch, and are one
        for k in ("stretch", "pitchstretch"):
            np.testing.assert_array_equal(t[k] > 0, plain[k] > 0, k)

    def test_a_splice_is_asked_nothing_where_either_clip_cannot_tell(self):
        """In a shuffled window the frames either of a chunk's two clips cannot tell ask nothing of their sum, and a placed
        start of one whose stretch touches the other's asks no rise; every other target is what it is without them."""
        n = train.CHUNK  # a chunk long: every clip of a loop is the whole loop
        struck, sung = label([note(5, 30, 50, "guitar"), hit(40, 0)], n), label([note(30, 50, 60, "voice"), note(70, 80, 62, "voice")], n, reach=3, placed=True)

        def spliced():
            turn = itertools.cycle([(Frames(n), struck), (Frames(n), sung)])
            return train.shuffled(lambda rng: next(turn), 2 * n, 2, random.Random(1))[1]
        plain = spliced()
        struck.blank, sung.blank = np.array([[20, 28]]), np.array([[55, 60]])
        t = spliced()
        dark = [f + at for at in (0, n) for f in (*range(20, 28), *range(55, 60))]
        self.assertEqual((np.flatnonzero(t["valid"] == 0).tolist(), plain["valid"].tolist()), (dark, [1.0] * (2 * n)))
        for k in ("stretch", "pitchstretch"):
            np.testing.assert_array_equal(t[k] > 0, plain[k] > 0, k)
        self.assertEqual([t["stretch"][at:at + n][[30, 70]].tolist() for at in (0, n)], [[1, 2]] * 2)
        self.assertEqual([t["pitchstretch"][at:at + n][[30, 70], [60 - LOW, 62 - LOW]].tolist() for at in (0, n)], [[1, 2]] * 2)
        for k in t.keys() - {"valid", "stretch", "pitchstretch"}:
            np.testing.assert_array_equal(t[k], plain[k], k)

    def test_a_stretch_past_a_short_loops_end_asks_the_other_clip(self):
        """In a shuffled window a loop shorter than a chunk has its stretch cut at its end, so the frames past it are asked
        what the chunk's other clip says of them."""
        n = train.CHUNK
        short, long = label([note(5, 30, 50, "guitar")], 60), label([note(65, 80, 60, "piano")], n)
        short.blank = np.array([[50, 75]])
        for clips in ((60, short), (n, long)), ((n, long), (60, short)):
            turn = itertools.cycle([(Frames(frames), lab) for frames, lab in clips])
            t = train.shuffled(lambda rng: next(turn), n, 2, random.Random(1))[1]
            self.assertEqual(np.flatnonzero(t["valid"] == 0).tolist(), list(range(50, 60)))

    def test_drums_laid_over_a_loop_take_their_stretches_with_them(self):
        """Drums laid over a window ask nothing in the frames their own corpus names, wherever they are laid, and a placed
        start beneath whose reach touches one asks no rise, where every other asks its own."""
        drums, kit = Frames(40), label([hit(10, 0)], 40)
        e = np.zeros((40, ripmodels.VALUES))
        e[10:12, ripmodels.BANDS + 150:ripmodels.BANDS + 180] = 100.0
        drums.fr[:] = np.log1p(e)
        kit.blank = np.array([[20, 26]])
        quiet, sung = Frames(100), label([note(f, f + 8, p, "voice") for f, p in ((30, 60), (45, 64), (70, 62))], 100, reach=3, placed=True)
        quiet.fr[:] = 0.01
        places, rises = set(), set()
        for seed in range(8):
            _, t = train.sample(quiet, sung, 0, 100, 2, (drums, kit, 0.0), random.Random(seed))
            at = int(np.flatnonzero(t["struck"])[1]) - 10  # where the drums' first frame fell, by their hit's
            places.add(at)
            self.assertEqual(np.flatnonzero(t["valid"] == 0).tolist(), list(range(at + 20, at + 26)))
            asked = [1 if f - 4 < at + 26 and at + 20 < f + 5 else 2 for f in (30, 45, 70)]  # a start's stretch is its reach and its mark's frame either side
            self.assertEqual([sorted(set(t["stretch"][f - 4:f + 5].tolist())) for f in (30, 45, 70)], [[k] for k in asked])
            self.assertEqual([sorted(set(t["pitchstretch"][f - 4:f + 5, p - LOW].tolist())) for f, p in ((30, 60), (45, 64), (70, 62))], [[k] for k in asked])
            rises |= set(asked)
        self.assertGreater(len(places), 1)
        self.assertEqual(rises, {1, 2})

    def test_a_file_that_cannot_be_read_stops_the_run_by_name(self):
        """An unasked.tsv whose header lacks one of its three names, or with a row whose loop is none of the corpus's or
        whose frames are not two whole numbers, the first under the second, is refused by its path, the line and why."""
        good = ("loop_001", 5, 9, "a muted chord")
        with tempfile.TemporaryDirectory() as d:
            corpus(d, [{"events": []}] * 2)

            def refused(*rows, **more):
                unasked(d, *rows, **more)
                with self.assertRaises(SystemExit) as err:
                    train.load_corpus(d)
                said = str(err.exception)
                self.assertTrue(said.startswith(os.path.join(d, "unasked.tsv") + ": "), said)
                return said
            for head, lacks in (("from frame\tto frame", "loop"), ("loop\tfrom\tto frame", "from frame"), ("loop\tfrom frame", "to frame"), ("", "loop, no from frame, no to frame")):
                self.assertTrue(refused(good, head=head).endswith(f": its header names no {lacks}"), head)
            for loop in ("loop_002", "loop_1", ""):
                self.assertIn(f"line 3: {loop!r} is no loop of the corpus", refused(good, (loop, 5, 9, "")))
            for a, b in ((9, 5), (5, 5), (-5, 9), ("5.0", 9), (5, "nine"), ("", 9), (5, "")):
                self.assertIn(f"line 3: from frame '{a}' to frame '{b}', not two whole numbers", refused(good, ("loop_000", a, b, "")))
            self.assertIn("to frame ''", refused(("loop_000", 5)))
            unasked(d, ("why not", 9, 5, "loop_001"), head="why\tto frame\tfrom frame\tloop")  # its columns are told by their names
            self.assertEqual([None if lab.blank is None else lab.blank.tolist() for _, lab in self.loaded(d)[0]], [None, [[5, 9]]])


class Drawn:
    """a stream whose every draw lies at one share of its range"""

    def __init__(self, share):
        self.share = share

    def uniform(self, a, b):
        return a + self.share * (b - a)


class TheRing(unittest.TestCase):
    def test_a_ring_drawn_at_a_level_reads_that_far_under_the_attacks_rise(self):
        """Frames silent until a steady tone starts, at A0 and at C8: a ring drawn at the bottom, the middle and the top
        of its levels reads that far under the tone's energy where it starts, within the 0.6 dB the sharp plane's
        bands, each over the times it counts a tone there, read a tone at A0 off its energy."""
        for midi in (21, 108):
            for share in (0.0, 0.5, 1.0):
                with self.subTest(midi=midi, share=share):
                    e = np.zeros((40, ripmodels.VALUES))
                    e[20:] = 1e-3 * ripmodels.sine_response(440 * 2 ** ((midi - 69) / 12))
                    before = e.copy()
                    train.ringing(e, Drawn(share))
                    tone = ripmodels.sine_response(math.exp(Drawn(share).uniform(*np.log(train.RING_HZ))))
                    ring = (e - before)[20] @ tone / (tone @ tone)
                    self.assertAlmostEqual(10 * math.log10(ring / 1e-3), Drawn(share).uniform(*train.RING_DB), delta=0.6)


class TheFrames(unittest.TestCase):
    def test_the_frames_features_and_stack_are_audios_own(self):
        """audio's fixture, ripmodels/testdata/frames.bin of the audio module stapes' go.mod names: band_frames,
        features and PitchNet's stack read its signal as audio's code does, to the rounding its own test allows"""
        go = shutil.which("go")
        if go is None:
            self.skipTest("no go here to find the audio module with")
        root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
        got = subprocess.run([go, "list", "-m", "-f", "{{.Dir}}", "github.com/lixenwraith/audio"], cwd=root, capture_output=True, text=True)
        path = os.path.join(got.stdout.strip(), "ripmodels", "testdata", "frames.bin")
        if got.returncode != 0 or not got.stdout.strip() or not os.path.exists(path):
            self.skipTest(f"the audio module's fixture is not here ({got.stderr.strip() or path}): go mod download github.com/lixenwraith/audio")
        with open(path, "rb") as f:
            body = f.read()
        first, n, values, inputs, stacked = struct.unpack_from("<5I", body)
        self.assertEqual((values, inputs, stacked), (ripmodels.VALUES, 4 * ripmodels.INPUTS, ripmodels.STACK_CHANNELS * (ripmodels.STACK_BINS + 1)))
        v = np.frombuffer(body, "<f4", offset=20).astype(np.float64)
        want = {"frames": v[:n * values].reshape(n, values), "features": v[n * values:n * (values + inputs)].reshape(n, inputs), "stack": v[n * (values + inputs):]}
        s = np.arange(4 * ripmodels.RATE) / ripmodels.RATE  # audio's fixtureSignal
        x = 0.3 * np.sin(2 * np.pi * 27.5 * s + 0.3) + 0.2 * np.sin(2 * np.pi * 29.135 * s) + 0.1 * np.sin(2 * np.pi * 440 * s) * np.exp(-s)
        x = x + np.where(np.mod(s, 0.5) < 0.1, 0.05 * np.sin(2 * np.pi * 3520 * s), 0.0)
        frames = ripmodels.band_frames(x)
        features = ripmodels.features(frames[:first + n], 4)
        with torch.no_grad():
            stack = ripmodels.PitchNet(CFG).stack(torch.from_numpy(features[first:first + 1])[None])[0, 0].numpy()
        for name, mine in (("frames", frames[first:first + n]), ("features", features[first:first + n]), ("stack", stack)):
            with self.subTest(name):
                self.assertEqual(mine.shape, want[name].shape)
                off = np.abs(mine.astype(np.float64) - want[name]) - (1e-6 + 1e-5 * np.abs(want[name]))
                self.assertLessEqual(float(off.max()), 0.0, f"value {np.unravel_index(off.argmax(), off.shape)} off")



def tones(frames, onsets) -> np.ndarray:
    """a recording at the rip's rate of frames frames, a tone of 0.4 s from each onset's frame, a major third over the last"""
    s = np.arange(frames * ripmodels.HOP) / ripmodels.RATE
    x = np.zeros(len(s))
    for k, f in enumerate(onsets):
        t = f * ripmodels.HOP / ripmodels.RATE
        x += ((s >= t) & (s < t + 0.4)) * 0.3 * np.sin(2 * np.pi * 220 * 2 ** (k / 3) * (s - t))
    return x


class TheDatacheck(unittest.TestCase):
    """datacheck.py's readings over a small corpus of loops of four tones, each loop's label naming its sound"""
    FRAMES, ONSETS = 600, (100, 200, 300, 400)

    @classmethod
    def setUpClass(cls):
        cls.dir = tempfile.TemporaryDirectory()
        tone = ripmodels.band_frames(tones(cls.FRAMES, cls.ONSETS))
        nan = tone.copy()
        nan[50, ripmodels.BANDS + 3] = np.nan
        soft = tones(cls.FRAMES, cls.ONSETS[:1] + cls.ONSETS[2:]) + 10 ** (-30 / 20) * tones(cls.FRAMES, cls.ONSETS[1:2])
        cls.sounds = {"tones": tone, "quieter": ripmodels.band_frames(tones(cls.FRAMES, cls.ONSETS) / 32768), "silent": np.zeros_like(tone), "cut": tone[:-1], "nan": nan,
                      "soft": ripmodels.band_frames(soft)}

    @classmethod
    def tearDownClass(cls):
        cls.dir.cleanup()

    def corpus(self, name, labels, **manifest) -> str:
        d = os.path.join(self.dir.name, name)
        os.mkdir(d)
        corpus(d, [{"frames": self.FRAMES, **lab} for lab in labels], self.FRAMES, lambda lab: self.sounds[lab.get("sound", "tones")],
               drums=["kick", "snare", "hihat"], families=list(ripmodels.FAMILIES), **manifest)
        return d

    def test_a_label_late_reads_the_rise_earlier(self):
        """Notes labeled at their onsets read the sound's rise within a frame of them, the sharp plane's window
        centered on the frame, and the same notes labeled four frames late read it four frames earlier."""
        lags = []
        for late in (0, 4):
            v = datacheck.check(self.corpus(f"late{late}", [{"events": [note(f + late, f + late + 30, 60, "piano") for f in self.ONSETS]}]))
            self.assertEqual((v["notes"], v["lags"]["hit"], v["lags"]["beat"]), ((0, 4), None, None))
            lags.append(v["lags"]["note"][0])
        self.assertIn(lags[0], (-1, 0, 1))
        self.assertEqual(lags[1], lags[0] - 4)

    def test_a_note_alone_far_under_the_loudest_is_not_in_its_loops_quiet(self):
        """A note 30 dB under the loop's loudest, nothing else sounding, is out of the loop's quiet: a frame's loudness is
        its energy over the sharp plane, which no band the note leaves empty lowers."""
        v = datacheck.check(self.corpus("soft", [{"sound": "soft", "events": [note(f, f + 30, 60, "piano") for f in self.ONSETS]}]))
        self.assertEqual(v["notes"], (0, 4))

    def test_a_corpus_reads_its_faults_at_any_scale(self):
        """A loop cut short, one not finite, labels out of their loop or the piano's keys, a doubled label, a loop of
        none, and a note and a hit over digital silence: each is counted, the silent loop's frames all quiet and its
        note and hit in silence; and a loop at 1/32768 of the scale reads as it does at its own."""
        hit = {"frame": 200, "end": 200, "drum": 0, "midi": 0, "vel": 0.8, "wave": -1, "family": F["drums"]}
        labels = [{"events": [note(100, 130, 60, "piano"), note(100, 130, 60, "piano"), note(200, 230, 110, "piano"), note(300, self.FRAMES + 9, 64, "piano")]},
                  {"sound": "silent", "events": [note(100, 130, 60, "piano"), hit]}, {"events": []}, {"events": [note(self.FRAMES + 5, self.FRAMES + 9, 60, "piano")]},
                  {"sound": "cut", "events": [note(100, 130, 60, "piano")]}, {"sound": "nan", "events": [note(100, 130, 60, "piano")]}]
        v = datacheck.check(self.corpus("faults", labels))
        self.assertEqual(v["bad"], {"size": 1, "nan": 1, "rng": 1})
        self.assertEqual((v["doubled"], v["empty"], v["outside"], v["past"]), ((1, 7), 1, 1, 2))  # past: a note ending late, one past its loop
        self.assertEqual((v["notes"][0], v["hits"]), (1, (1, 1)))
        self.assertEqual(v["quiet"][1], 4 * self.FRAMES)  # the loops whose sharp plane is finite and whole, one silent
        self.assertGreater(v["quiet"][0], self.FRAMES)
        self.assertEqual(str(datacheck.check(self.corpus("quieter", [{**labels[0], "sound": "quieter"}] + labels[1:]))), str(v))

    def test_a_manifest_of_another_layout_is_refused_by_name(self):
        for layout in (None, 0):
            with self.subTest(layout=layout):
                with self.assertRaises(SystemExit) as err:
                    datacheck.check(self.corpus(f"layout{layout}", [{"events": []}], layout=layout))
                self.assertIn(ripmodels.LAYOUT_NAME, str(err.exception))

    def test_the_script_reads_a_corpus(self):
        """datacheck.py run on a corpus prints its head and the corpus's line, every loop sampled."""
        d = self.corpus("script", [{"events": [note(f, f + 30, 60, "piano") for f in self.ONSETS]}] * 2)
        said = subprocess.run([sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), "datacheck.py"), d],
                              capture_output=True, text=True, cwd=self.dir.name)
        self.assertEqual(said.returncode, 0, said.stderr)
        lines = said.stdout.splitlines()
        self.assertEqual(lines[0], datacheck.HEAD)
        self.assertRegex(lines[1], r"^script +2 +2 +0 +0 +0 +0\.0% +0\.0% \|")


class TheJudge(unittest.TestCase):
    def test_a_judge_is_one_file_whatever_threads_its_shell_gives(self):
        """judge.py run twice on the same rows writes one file, one thread given or twelve, as its fit takes THREADS of its own."""
        rng, n, size = np.random.default_rng(3), 5000, 64
        x = rng.normal(size=(n, size)).astype("<f4")
        right = x @ rng.normal(size=size) + rng.normal(size=n) > 0
        with tempfile.TemporaryDirectory() as d:
            with open(os.path.join(d, "rows.json"), "w") as f:
                json.dump({"version": 2, "row_version": 1, "row_size": size, "notes_digest": "0a", "frame_digest": "0b"}, f)
            with open(os.path.join(d, "a.json"), "w") as f:
                json.dump({"condition": "a", "given": n, "unanswered": 0, "strikes": [{"reported": k % 2 == 0, "right": bool(r), "kept": True} for k, r in enumerate(right)]}, f)
            with open(os.path.join(d, "a.rows"), "wb") as f:
                f.write(struct.pack("<II", n, size) + x.tobytes())
            files = []
            for threads in ("1", "12"):
                out = os.path.join(d, threads + ".bin")
                subprocess.run([sys.executable, judge.__file__, "--rows", d, "--out", out, "--device", "cpu"], check=True, capture_output=True,
                               env=dict(os.environ, OMP_NUM_THREADS=threads, MKL_NUM_THREADS=threads))
                with open(out, "rb") as f:
                    files.append(f.read())
        self.assertEqual(files[0], files[1])


class TheRoundsTable(unittest.TestCase):
    def test_a_set_under_which_a_kind_fell_is_said_before_the_rows(self):
        """A read-back's log gives a row a kind, what is struck beside its lines' hits, a minute where none plays, as the
        notes of a kind whose truth gives none, and the rips whose grid the joint path decoded; a fitted set's falls
        against the start are the first line, and with them such notes where they rose."""
        logs = {"start": "guitar: F1 0.817 before, 0.817 after\n"
                         "guitar: grids tracked 18 before, 17 after, joint 2, 3, cues 0, 0\n"
                         "guitar: ends 0.400 before, 0.400 after, of 2794 note(s) matched whose end is given\n"
                         "guitar: ends 1676 wrong, by stage: strikes early 1418 before and after\n"
                         "guitar: struck 0.2 strike(s) a minute before, 0.3 after, the lines' hits 0.1, 0.1, heard where none plays, against 231 instant(s) given elsewhere\n"
                         "voice: F1 0.424 before, 0.430 after\n"
                         "E-GMD: notes 35.9 a minute before, 35.9 after, heard where none plays\n"
                         "E-GMD: struck F1 0.912 before, 0.915 after, the lines' hits 0.882, 0.880, by time alone over 7767 instant(s) given; each of their 13622 strike(s) its own hit, 0.677, 0.678, the lines' 0.754, 0.753, and one hit an instant 0.726 at most\n",
                "fit-voice": "guitar: F1 0.790 before, 0.790 after\nvoice: F1 0.470 before, 0.470 after\n"
                             "E-GMD: notes 41.2 a minute before, 41.2 after, heard where none plays\n"
                             "E-GMD: struck F1 0.901 before, 0.901 after, the lines' hits 0.882, 0.882, by time alone\n"}
        with tempfile.TemporaryDirectory() as d:
            paths = []
            for name, text in logs.items():
                paths.append(os.path.join(d, f"readback-{name}.log"))
                with open(paths[-1], "w") as f:
                    f.write(text)
            lines = table.table(paths).splitlines()
        self.assertEqual(lines[0], "fell under fit-voice, against start: notes on guitar 0.817 to 0.790, struck on E-GMD 0.912 to 0.901, "
                                   "notes where none plays on E-GMD 35.9 to 41.2 a minute")
        self.assertEqual(lines[2].split(), ["guitar", "start", "0.817", "0.400", "1118", "of", "2794", "-", "-", "0.2/min", "0.1/min", "-", "2", "of", "20"] + ["-"] * 3)
        self.assertEqual(lines[5].split()[:3], ["voice", "fit-voice", "0.470"])
        self.assertEqual(lines[6].split(), ["E-GMD", "start", "35.9/min"] + ["-"] * 4 + ["0.912", "0.882"] + ["-"] * 5)

    def test_a_table_with_nothing_beside_says_nothing_fell(self):
        """One log, or logs of which none is the start, the judge, the models or the base named, set no row beside
        another, so no line says what fell; a base named sets the rest beside it."""
        with tempfile.TemporaryDirectory() as d:
            paths = []
            for name, f1 in (("kinds", "0.817"), ("fit-voice", "0.790")):
                paths.append(os.path.join(d, f"readback-{name}.log"))
                with open(paths[-1], "w") as f:
                    f.write(f"guitar: F1 {f1} before, {f1} after\n")
            for given in ([paths[0]], paths):
                self.assertNotIn("fell", table.table(given))
            self.assertEqual(table.table(paths, "kinds").splitlines()[0], "fell under fit-voice, against kinds: notes on guitar 0.817 to 0.790")


def reading(given: int, lost: int, added: int, hits: int = 0, hits_lost: int = 0, hits_added: int = 0) -> str:
    """a mix condition's lines as tune ... truth writes them, its F1s its counts'"""
    f1 = lambda g, l, a: 2 * (g - l) / max(2 * g - l + a, 1)
    lines = [f"F1 {f1(given, lost, added):.3f} before, 0 after", f"ends 0.500 before, 0.5 after, of {given - lost} note(s) matched whose end is given",
             f"lost {lost} of the notes given, by stage: strikes {lost}", f"added {added}, by stage: strikes {added}", "ends 0 wrong, by stage: none"]
    if hits:
        lines.append(f"drums F1 {f1(hits, hits_lost, hits_added):.3f} before, 0 after")
        lines.append(f"by drum before kick {f1(hits, hits_lost, hits_added):.3f} of {hits} ({hits - hits_lost} found, {hits_added} false); after kick")
    return lines + [f"hits {hits_lost} lost, by stage: none; {hits_added} added, by stage: none"]


class TheMixesTable(unittest.TestCase):
    """table.py's rows of a mixes list's reading: three draws of a second each, a guitar of 20 notes, a kit of 10 hits
    and a singer of 10 notes, each part alone and each mix"""

    def tabled(self, logs: dict, base: str | None = None) -> list:
        with tempfile.TemporaryDirectory() as d:
            note = {"frame": 1, "end": 5, "drum": -1, "midi": 60}
            rows = []
            for draw in ("a", "b", "c"):
                for c, notes, hits in (("g", 20, 0), ("k", 0, 10), ("v", 10, 0), ("gk", 20, 10), ("gv", 30, 0), ("gkv", 30, 10)):
                    lab, wav = os.path.join(d, f"{draw}-{c}.json"), os.path.join(d, f"{draw}-{c}.wav")
                    with open(lab, "w") as f:
                        json.dump({"frames": 86, "events": [note] * notes + [{"frame": 1, "end": 1, "drum": 0, "midi": 0}] * hits}, f)
                    mixes.write_wav(wav, np.zeros(mixes.RATE))
                    rows.append(f"{wav}\t{lab}\t{c}|{draw}|free\ttimed")
                rows += [f"{d}/{draw}-gkv.wav\t{d}/{draw}-{p}.json\tgkv:{p}|{draw}|free\ttimed" for p in "gv"]
            with open(os.path.join(d, "list.tsv"), "w") as f:
                f.write("\n".join(rows) + "\n")
            paths = {}
            for name, conds in logs.items():
                paths[name] = os.path.join(d, f"{name}.log")
                with open(paths[name], "w") as f:
                    f.write("".join(f"{c}: {line}\n" for c, lines in conds.items() for line in lines))
            return table.mixes(os.path.join(d, "list.tsv"), paths, base).splitlines()

    @staticmethod
    def read(lost: dict) -> dict:
        """every condition of the three draws read, each part losing as lost says by its draw"""
        g, v = lambda draw: lost.get(("g", draw), 0), lambda draw: lost.get(("v", draw), 0)
        out = {}
        for draw in ("a", "b", "c"):
            out |= {f"g|{draw}|free": reading(20, g(draw), 2), f"k|{draw}|free": reading(0, 0, 0, 10, 1, 1), f"v|{draw}|free": reading(10, v(draw), 1),
                    f"gk|{draw}|free": reading(20, g(draw), 4, 10, 2, 3), f"gv|{draw}|free": reading(30, g(draw) + v(draw), 3),
                    f"gkv|{draw}|free": reading(30, g(draw) + v(draw), 6, 10, 3, 3), f"gkv:g|{draw}|free": reading(20, g(draw), 9), f"gkv:v|{draw}|free": reading(10, v(draw), 21)}
        return out

    def test_a_mixs_figure_is_pooled_over_its_recordings_with_its_interval(self):
        """A figure is a sum over a sum across a row's recordings, beside the recordings and the notes it is over, its
        interval nothing where every recording reads alike and something where they differ."""
        lines = self.tabled({"same": self.read({}), "apart": self.read({("g", "a"): 0, ("g", "b"): 10, ("g", "c"): 20})})
        alone = {n: lines[lines.index(next(x for x in lines if f"under {n} (" in x)) + 2].split() for n in ("same", "apart")}  # a guitar's first row
        self.assertEqual(alone["same"][:6], ["alone", "3", "60", "1.000", "±", "0.000"])
        self.assertEqual(alone["apart"][:5], ["alone", "3", "60", "0.500", "±"])
        self.assertGreater(float(alone["apart"][5]), 0.1)

    def test_hits_where_no_kit_plays_count_what_its_kind_dropped(self):
        """Where no kit plays, the hits a kind no drum plays in dropped are counted beside those written, by drum, and
        the recordings read as drums told apart."""
        logs = self.read({})
        for draw in "abc":
            logs[f"g|{draw}|free"] += ["read as guitar 1, 6 and 6 hit(s) dropped by a kind no drum plays in (snare 6 before)"]
        lines = self.tabled({"dropped": logs})
        row = next(x for x in lines[lines.index(next(x for x in lines if x.strip().startswith("hits where no kit plays"))):] if x.strip().startswith("a guitar "))
        self.assertEqual(row.split()[2:9], ["3", "0", "0.0", "±", "0.0", "360.0", "±"])
        drums = next(x for x in lines if x.strip().startswith("a guitar, no kit"))
        self.assertEqual(drums.split()[9:12], ["360.0", "±", "0.0"])  # the snare's column

    def test_a_parts_notes_on_their_own_line_are_read_off_the_mix(self):
        """Each part's notes on a line of its own and a line's changes of player are read off the whole mix's parts line,
        the guitar's and the singer's apart, whether the line reads the same after or not."""
        logs = self.read({})
        for draw in "abc":
            logs[f"gv|{draw}|free"] += ["parts on a line of its own guitar 18 of 20, voice 5 of 10, the next note on a line another part's 3 of 27, before and after"]
            logs[f"gkv|{draw}|free"] += ["parts on a line of its own voice 10 of 10, guitar 10 of 20, the next note on a line another part's 0 of 27 before; "
                                         "on a line of its own voice 1 of 10, guitar 1 of 20, the next note on a line another part's 9 of 27 after"]
        lines = self.tabled({"parts": logs})
        row = lambda block, name: next(x for x in lines[lines.index(next(x for x in lines if x.strip().startswith(block))):] if x.strip().startswith(name)).split()
        self.assertEqual(row("a guitar's notes on a line", "with a singer")[4:6], ["60", "0.900"])
        self.assertEqual(row("a guitar's notes on a line", "under a kit and a singer")[7:9], ["60", "0.500"])
        self.assertEqual(row("sung notes on a line", "over a guitar ")[4:6], ["30", "0.500"])
        self.assertEqual(row("a line's next note", "with a kit too")[5:8], ["81", "0.000", "±"])

    def test_the_false_notes_by_what_each_sounds_beside_are_read_before_a_search(self):
        """A recording's false notes by what each sounds beside are its added line's figures before a search, whether
        the line reads the same after or not."""
        before = "added 2, by stage: strikes 2; beside the notes given, a harmonic 1, rung again 1, beside 0, at C6 or over 0, the rest 0"
        after = "9, by stage: strikes 9; beside the notes given, a harmonic 3, rung again 3, beside 3, at C6 or over 3, the rest 3"
        with tempfile.TemporaryDirectory() as d:
            log = os.path.join(d, "mixes-kinds.log")
            with open(log, "w") as f:
                f.write(f"g|a|free: {before}, before and after\ng|b|free: {before} before; {after} after\n")
            rows = table.read(log)
        want = {"a harmonic": 1, "rung again": 1, "beside": 0, "at C6 or over": 0, "the rest": 0}
        self.assertEqual([rows["g|a|free"]["unsaid"], rows["g|b|free"]["unsaid"]], [want, want])

    def test_a_note_in_a_stretch_its_label_asks_nothing_in_is_none_given(self):
        """A label's `unasked` takes its part's events inside a stretch out of what the table takes as given, as truth does:
        a player of none of the four names is other's, a hit the kit's, and one at the stretch's second frame stands."""
        events = [{"frame": f, "end": f + 9, "drum": -1, "midi": 60, "instr": who} for f in (10, 20, 30) for who in ("guitar", "winds")] + [{"frame": 20, "end": 20, "drum": 0, "midi": 0, "instr": "kit"}]
        left = lambda *spans: [(e["frame"], e["instr"]) for e in table.asked({"events": events, "unasked": [{"from": a, "to": b, "part": p, "why": ""} for a, b, p in spans]})]
        every = [(e["frame"], e["instr"]) for e in events]
        self.assertEqual(table.asked({"events": events}), events)
        for part, who in (("guitar", "guitar"), ("other", "winds"), ("kit", "kit"), ("bass", None)):
            self.assertEqual(left((20, 30, part)), [x for x in every if x != (20, who)], part)
        self.assertEqual(left((0, 20, "guitar"), (20, 31, "other")), [(10, "winds"), (20, "guitar"), (30, "guitar"), (20, "kit")])

    def test_a_company_the_fixed_rows_do_not_hold_has_rows_named_from_its_letters(self):
        """A band's condition, one of two of a kind too, has its notes, its players' own lines and its kit under the rest of
        it behind the fixed rows, each named in words; a list without one has the fixed rows alone."""
        self.assertEqual([table.company(c) for c in ("gbk", "ggbkv", "vv", "nobk", "ebk")],
                         ["a guitar, a bass and a kit", "two guitars, a bass, a kit and a singer", "two singers", "a piano, another player, a bass and a kit", "a guitar through effects, a bass and a kit"])
        self.assertLessEqual(set(mixes.SOUNDS.values()), table.WORDS.keys())
        self.assertIs(table.rows_of(["g|a|free", "gkv|a|time", "gkv:v|a|time"]), table.BLOCKS)
        rows = {title: rows for title, _, _, rows in table.rows_of(["gk|a|free", "gbk|a|free", "gbkv|a|free"])}
        self.assertEqual([r[0] for r in rows["a band's notes, every player's"]], ["a guitar, a bass and a kit", "a guitar, a bass, a kit and a singer"])
        self.assertEqual([r[0] for r in rows["a kit's hits"]][-2:], ["under a guitar and a bass", "under a guitar, a bass and a singer"])
        self.assertEqual(rows["a guitar's notes"], next(rows for title, _, _, rows in table.BLOCKS if title == "a guitar's notes"))
        with tempfile.TemporaryDirectory() as d:
            note, hit = {"frame": 1, "end": 5, "drum": -1, "midi": 60}, {"frame": 1, "end": 1, "drum": 0, "midi": 0}
            with open(os.path.join(d, "a.json"), "w") as f:
                json.dump({"frames": 86, "events": [note] * 30 + [hit] * 10}, f)
            mixes.write_wav(os.path.join(d, "a.wav"), np.zeros(mixes.RATE))
            with open(os.path.join(d, "list.tsv"), "w") as f:
                f.write(f"{d}/a.wav\t{d}/a.json\tgbk|a|free\ttimed\n")
            with open(os.path.join(d, "mixes-kinds.log"), "w") as f:
                f.write("".join(f"gbk|a|free: {line}\n" for line in reading(30, 6, 3, 10, 2, 1) +
                                ["parts on a line of its own guitar 12 of 16, bass 8 of 8, the next note on a line another part's 2 of 23, before and after"]))
            lines = table.mixes(os.path.join(d, "list.tsv"), {"kinds": os.path.join(d, "mixes-kinds.log")}).splitlines()
        row = lambda block: next(x for x in lines[lines.index(next(x for x in lines if x.strip().startswith(block))):] if "a guitar" in x and " 1 " in x).split()
        self.assertEqual(row("a band's notes, every player's")[7:10], ["1", "30", "0.800"])
        self.assertEqual(row("a band's notes on a line")[8:10] + row("a band's notes on a line")[13:14], ["24", "0.750", "1.000"])
        self.assertEqual(row("a kit's hits ")[7:9], ["10", "0.800"])

    def test_a_kits_cymbals_are_read_by_their_kind(self):
        """A crash and a ride are each found as what they are, a ride's bell with the ride, in a log that tells it apart
        too, and of what is named each the share that is one; a log that counts no kind has no such rows."""
        self.assertFalse(any("cymbals by their kind" in x for x in self.tabled({"none": self.read({})})))
        logs = self.read({})
        for draw, rides in ("a", "ride 0.750 of 12 (9 found, 3 false)"), ("b", "ride 0.750 of 12 (9 found, 3 false)"), ("c", "ride 0.900 of 10 (9 found, 2 false), ridebell 0.000 of 2 (0 found, 1 false)"):
            logs[f"k|{draw}|free"] += [f"by cymbal before crash 0.800 of 4 (3 found, 1 false), {rides}; after crash 0.000 of 4 (0 found, 0 false)"]
        lines = self.tabled({"kinds": logs})
        row = lines[lines.index(next(x for x in lines if "cymbals by their kind" in x)) + 1].split()
        self.assertEqual([row[0], row[1], row[2], row[3], row[6], row[9], row[12]], ["alone", "3", "48", "0.750", "0.750", "0.750", "0.750"])

    def test_a_kits_claps_are_read_apart_from_its_hits(self):
        """A clap is found as one, false a minute by its whole mix's own count with those its kind dropped, and as a snare
        where it was written so; a log with no such line has no row of claps, and every other line of the table is its own
        to the byte with them."""
        plain = self.tabled({"claps": self.read({})})
        self.assertFalse(any("a kit's claps" in x for x in plain))
        logs = self.read({})
        for draw in "abc":
            logs[f"k|{draw}|free"] += ["by clap before clap 0.500 of 4 (2 found, 2 false), written as kick 1, snare 2; after clap 0.000 of 4 (0 found, 0 false), written as snare 4"]
            logs[f"g|{draw}|free"] += ["by clap before clap 0.000 of 0 (0 found, 1 false); after clap 0.000 of 0 (0 found, 1 false)",
                                       "read as guitar 1, 1 and 1 hit(s) dropped by a kind no drum plays in (clap 1 before)"]
        lines = self.tabled({"claps": logs})
        at = lines.index(next(x for x in lines if "a kit's claps" in x))
        kit, guitar = (lines[at + k].split() for k in (1, 2))
        self.assertEqual(kit[:4] + [kit[6], kit[9]], ["alone", "3", "12", "0.500", "120.00", "0.500"])
        self.assertEqual(guitar[:7], ["a", "guitar,", "no", "kit", "3", "0", "-"])
        self.assertEqual(guitar[7], "120.00")
        rest = [x for x in lines[:at] + lines[at + 3:] if x not in plain]
        self.assertTrue(all("heard a minute" in x or x.strip().startswith("a guitar ") for x in rest), rest)

    def test_a_fall_against_the_base_is_said_only_over_twice_its_interval(self):
        """Against a base, a share found that falls far from recordings that read alike is said first, as fallen; one
        that moves as little as its recordings differ is not said."""
        base = self.read({})
        fell = self.read({("v", d): 5 for d in "abc"})
        wavers = self.read({("g", "a"): 1})
        lines = self.tabled({"base": base, "fell": fell, "wavers": wavers}, "base")
        self.assertTrue(lines[0].startswith("fell under fell, against base, over twice the interval (a share down or a false rate up): sung notes alone, found: 1.000 ± 0.000 to 0.500 ± 0.000"))
        self.assertNotIn("a guitar's notes", "".join(x for x in lines if x.startswith("fell under wavers")))


def listing(path: str, *rows: str) -> str:
    """a blacklist of rows, each its set, name, from s and to s, and its path"""
    with open(path, "w") as f:
        f.write("# a comment\n" + "".join("\t".join(row) + "\n" for row in (mixes.NAMED, *((*row.split(), "wrong", "a known fault") for row in rows))))
    return path


def playing(path: str, of: str, *rows: str) -> None:
    """a plays table of rows, each a loop or take, its set, name, from s, to s, from frame and to frame"""
    with open(path, "w") as f:
        f.write("\t".join((of, *mixes.PLAYS)) + "\n" + "".join("\t".join(row.split()) + "\n" for row in rows))


class WhatTheBlacklistNames(unittest.TestCase):
    """--blacklist: what a corpus or a list of takes says it plays, set beside the recordings known to be wrong"""
    ROWS = ("drums d1/a_* - -", "tones x-060-100 - -", "tones long 2 3", "voices s 4.0 4.004")

    def asked(self, plays: tuple, dark: tuple = (), rows: tuple = ROWS) -> str | None:
        """what a run over a corpus of two loops of 600 frames stops with; None where it goes on to read the corpus, whose
        second loop's frames are not there"""
        with tempfile.TemporaryDirectory() as d:
            corpus(d, [{"frames": 600, "events": []}] * 2, 32)
            os.remove(os.path.join(d, "loop_001.bands"))
            if plays:
                playing(os.path.join(d, "plays.tsv"), "loop", *plays)
            if dark:
                unasked(d, *(("loop_000", a, b, "in doubt") for a, b in dark))
            try:
                run("--corpus", d, "--out", os.path.join(d, "out.bin"), "--blacklist", listing(os.path.join(d, "list.tsv"), *rows))
            except SystemExit as e:
                return str(e).replace(d + "/", "").replace(d, "the corpus")
            except FileNotFoundError as e:
                self.assertTrue(e.filename.endswith("loop_001.bands"), e)
                return None

    def test_a_corpus_that_plays_what_it_names_stops_the_run_before_it_reads(self):
        """A recording named whole stops the run, by its name with a file's ending or none, or by how it begins; one named for
        some seconds where they fall on frames the corpus asks something of, whatever speed the loop plays it at, however
        short they are, and where the loop does not say which seconds it plays; a frame at a stretch's edge does not."""
        clean, sec = "loop_001 - - - - - -", 1 / mixes.FRAME
        long = "tones long, 2 to 3 s of it"
        for plays, dark, want in (
                (("loop_000 tones x-061-100 - - 0 50",), (), None),
                (("loop_000 strings x-060-100 - - 0 50",), (), None),
                (("loop_000 tones x-060-100 - - 0 50",), ((0, 600),), "tones x-060-100"),  # whole: nothing covers it
                (("loop_000 tones x-060-100.wav - - 0 50",), (), "tones x-060-100"),
                (("loop_000 drums d1/b_1 - - - -", "loop_000 drums d1/a_17 - - - -"), (), "drums d1/a_*"),
                (("loop_000 tones long 0 2 0 172",), (), None),
                (("loop_000 tones long - - - -",), ((0, 600),), long),
                (("loop_000 tones long 1 7.966 - -",), (), long),  # in frames 86.1 to 172.3
                (("loop_000 tones long 1 7.966 - -",), ((86, 130), (130, 173)), None),
                (("loop_000 tones long 1 7.966 0 600",), ((86, 130), (135, 173)), long),
                (("loop_000 tones long 1 7.966 0 300",), ((43, 87),), None),  # played at twice its speed
                (("loop_000 tones long 1 7.966 0 300",), ((86, 173),), long),
                (("loop_000 voices s 0 6 - -",), (), "voices s, 4 to 4.004 s of it"),
                (("loop_000 voices s 0 6 0 517",), ((int(4 * sec), int(4 * sec) + 2),), None)):
            with self.subTest(plays=plays, dark=dark):
                self.assertEqual(self.asked((*plays, clean), dark), want and f"refused by list.tsv:\nthe corpus: loop_000 plays {want}, wrong: a known fault")

    def test_what_nobody_can_read_never_passes(self):
        """A corpus without its table, a loop the table does not name or one the corpus does not hold, a row out of form in
        either, and a blacklist that is empty or not there each stop the run."""
        clean = ("loop_000 - - - - - -", "loop_001 - - - - - -")
        for plays, rows, want in (
                ((), self.ROWS, "plays.tsv: unread"),
                (clean[:1], self.ROWS, "the corpus: loop_001: unread"),
                ((*clean, "loop_002 - - - - - -"), self.ROWS, "the corpus: loop_002: unread"),
                ((*clean, "loop_000 tones - - - - -"), self.ROWS, "plays.tsv: line 4: unread"),
                ((*clean, "loop_000 tones x 3 2 - -"), self.ROWS, "plays.tsv: line 4: unread"),
                ((*clean, "loop_000 tones x 3"), self.ROWS, "plays.tsv: line 4: unread"),
                (clean, ("tones x 3 -",), "list.tsv: line 3: unread"),
                (clean, (), "list.tsv: names no recording")):
            with self.subTest(plays=plays, rows=rows):
                self.assertIn(want, self.asked(plays, rows=rows) or "it passed")
        with tempfile.TemporaryDirectory() as d, self.assertRaisesRegex(SystemExit, "gone.tsv: unread"):
            run("--corpus", d, "--out", f"{d}/out.bin", "--blacklist", f"{d}/gone.tsv")

    def test_a_run_says_what_was_asked_and_trains_the_same(self):
        """A run without a blacklist says that none was asked, one whose corpora pass that none is met and which sets the list
        has no row of; the two write one weight file."""
        with tempfile.TemporaryDirectory() as d:
            corpus(d, [{"frames": 64, "events": [note(4, 20, 60, "piano")]}] * 2)
            playing(f"{d}/plays.tsv", "loop", "loop_000 tones fine - - - -", "loop_001 pianos p - - - -")
            said = {k: run("--corpus", d, "--out", f"{d}/{k}.bin", *words) for k, words in (("none", ()), ("asked", ("--blacklist", listing(f"{d}/list.tsv", *self.ROWS))))}
            self.assertTrue(said["none"].startswith("no blacklist asked: none is given (--blacklist)\n"), said["none"])
            self.assertTrue(said["asked"].startswith(f"{d}/list.tsv: 4 rows, and none is met in 1 corpora or lists; it has no row of pianos\n"), said["asked"])
            with open(f"{d}/none.bin", "rb") as a, open(f"{d}/asked.bin", "rb") as b:
                self.assertEqual(a.read(), b.read())


def take(d: str, name: str, frames: int, events: list, beats: range = range(0), bar: int = 4) -> str:
    """a take for mixes.py of digital silence but a burst at each event's frame, and its label, as a list's line"""
    x = np.zeros(frames * mixes.HOP)
    for e in events:
        x[e["frame"] * mixes.HOP:e["frame"] * mixes.HOP + 64] = 0.5
    wav, lab = os.path.join(d, name + ".wav"), os.path.join(d, name + ".json")
    mixes.write_wav(wav, x)
    with open(lab, "w") as f:
        json.dump({"frames": frames, "events": events, **({"beats": list(beats), "downbeats": list(beats)[::bar]} if beats else {})}, f)
    return f"{wav}\t{lab}\tc\ttimed\n"


def bursts(wav: str) -> list:
    """the frames a written take's bursts start in"""
    with wave.open(wav) as w:
        x = np.abs(np.frombuffer(w.readframes(w.getnframes()), "<i2"))
    on = np.flatnonzero(x > 0)
    return sorted({int(i) // mixes.HOP for i in on[np.diff(on, prepend=-mixes.HOP) > 64]})


def half_risen(x: np.ndarray) -> list:
    """where each burst of a take's samples rises through half its height, in frames"""
    on = np.flatnonzero(np.abs(x) > np.abs(x).max() / 2)
    return [int(i) / mixes.HOP for i in on[np.diff(on, prepend=-mixes.HOP) > 64]]


# the digest of what mixes.py writes over TheMixes' fixture with no piano's takes, a list and a corpus of seed 3
TODAYS_MIXES = "8f5d12eb4314ca6767bf761acf5e52ba13e5652b9c4409c1f1bcf481abc0a872"


class TheMixes(unittest.TestCase):
    """mixes.py's truth lists and corpora over takes of bursts, ten seconds each: two guitars, one at the tempo of one of
    the two kits and one at neither's, two singers of three takes each, and two pianos of 35 s whose held notes leave
    a few frames where none sounds, drawn into lists of one draw each"""
    FRAMES, LONG, GAPS = 861, 3000, ((800, 1900), (600, 1500, 2400))

    @classmethod
    def setUpClass(cls):
        cls.dir = tempfile.TemporaryDirectory()
        d, n = cls.dir.name, cls.FRAMES
        played = lambda beats, midi=60: [{"frame": f, "end": f + 10, "drum": -1, "midi": midi, "vel": -1, "wave": -1, "family": 1} for f in beats]
        struck = lambda beats, drum: [{"frame": f, "end": f, "drum": drum, "midi": 0, "vel": -1, "wave": -1, "family": 7, "key": (36, 38)[drum]} for f in beats]
        held = lambda gaps: [{"frame": f, "end": f + 40, "drum": -1, "midi": 48 + f % 24, "vel": 0.5, "wave": -1, "family": 0}
                             for f in range(10, cls.LONG - 50, 20) if not any(g - 40 <= f < g + 40 for g in gaps)]
        lines = {"guitar": take(d, "g1", n, played(range(10, n, 43)), range(10, n, 43)) + take(d, "g2", n, played(range(7, n, 50)), range(7, n, 50)),
                 "kit": take(d, "k1", n, struck(range(5, n, 43), 1), range(5, n, 43)) + take(d, "k2", n, struck(range(3, n, 37), 0), range(3, n, 37)),
                 "voice": "".join(take(d, f"s{i // 3}_{i}", 260, played(range(20, 260, 60), midi=64)) for i in range(6)),
                 "piano": "".join(take(d, f"n{i}", cls.LONG, held(gaps)) for i, gaps in enumerate(cls.GAPS))}
        for name, text in lines.items():
            with open(os.path.join(d, name + ".tsv"), "w") as f:
                f.write(text)

    @classmethod
    def tearDownClass(cls):
        cls.dir.cleanup()

    @staticmethod
    def read(path: str):
        with open(path) as f:
            return json.load(f) if path.endswith(".json") else f.read()

    def lists(self, out: str, seed: int, name: str = "a", draws: int = 0, apart: list | None = None, sound: list | None = None,
              guitar: bool = True, piano: bool = False) -> str:
        d = self.dir.name
        with contextlib.redirect_stdout(io.StringIO()):
            mixes.lists(argparse.Namespace(out=os.path.join(d, out), name=name, guitar=f"{d}/guitar.tsv" if guitar else None, kit=f"{d}/kit.tsv",
                                           voice=f"{d}/voice.tsv", piano=f"{d}/piano.tsv" if piano else None, draws=draws, apart=apart, seed=seed,
                                           spread=mixes.SPREAD, under=mixes.UNDER, bring=mixes.BRING, shortest=4.0, longest=8.0, sound=sound))
        return os.path.join(d, out)

    def run_main(self, verb: str, out: str, *words: str) -> str:
        """mixes.py run as a command over the fixture's lists, a corpus's frames written by a stapes given or by none, what
        it prints kept as said"""
        d = self.dir.name
        given = [w for part in ("guitar", "kit", "voice") for w in (f"--{part}", f"{d}/{part}.tsv")]
        argv = ["mixes.py", verb, os.path.join(d, out), *given, "--shortest", "4", "--longest", "8", *words]
        if verb == "corpus" and "--stapes" not in words:
            argv += ["--stapes", shutil.which("true")]
        with mock.patch.object(sys, "argv", argv), contextlib.redirect_stdout(io.StringIO()) as said:
            mixes.main()
        self.said = said.getvalue()
        return os.path.join(d, out)

    @staticmethod
    def notes(frames: range, midi: int, family: int, **more) -> list:
        """a note of one key at each frame given, ten frames long, of a family and whatever else its label says"""
        return [{"frame": f, "end": f + 10, "drum": -1, "midi": midi, "vel": -1, "wave": -1, "family": family, **more} for f in frames]

    def parts(self, corpus: str) -> list:
        """each part of each mix a corpus drew, as the mix's own label gives it: the cut's frames, the part and its takes"""
        got = []
        for f in sorted(os.listdir(os.path.join(corpus, "mixes"))):
            if f.endswith(".json"):
                lab = self.read(os.path.join(corpus, "mixes", f))
                got += [(lab["frames"], p["part"], p["takes"]) for p in lab["mix"]["parts"]]
        return got

    def digest(self, *outs: str) -> str:
        """every file under each folder by its path there, the folder's own path and the fixture's taken out of each"""
        h = hashlib.sha256()
        for out in outs:
            for root, _, names in sorted(os.walk(out)):
                for f in sorted(names):
                    h.update(os.path.relpath(os.path.join(root, f), out).encode())
                    with open(os.path.join(root, f), "rb") as fh:
                        h.update(fh.read().replace(out.encode(), b"OUT").replace(self.dir.name.encode(), b"D"))
        return h.hexdigest()

    def stapes(self) -> str:
        """stapes built from this tree once, where go is here to build it, else the test skipped"""
        path = os.path.join(self.dir.name, "stapes")
        if not os.path.exists(path):
            go = shutil.which("go")
            if go is None:
                self.skipTest("no go here to build stapes and read a corpus with")
            subprocess.run([go, "build", "-o", path, "./cmd/stapes"], cwd=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."),
                           check=True, capture_output=True)
        return path

    def loops(self, corpus: str) -> list:
        """each loop's label stapes wrote into a corpus, beside the mix's own"""
        heard = [self.read(os.path.join(corpus, f)) for f in sorted(os.listdir(corpus)) if f.startswith("loop_") and f.endswith(".json")]
        return [(lab, self.read(os.path.join(corpus, "mixes", os.path.basename(lab["source"]).replace(".wav", ".json")))) for lab in heard]

    def files(self, out: str) -> dict:
        """every file a list wrote, by its name, out's own path taken out of each"""
        got = {}
        for f in sorted(os.listdir(os.path.join(out, "a"))):
            with open(os.path.join(out, "a", f), "rb") as fh:
                got[f] = fh.read().replace(out.encode(), b"OUT")
        return got

    def test_a_list_or_a_corpus_the_check_turns_away_stops_the_tool_before_it_begins(self):
        """The command RIP_CHECK names is run on every list a draw is given and every corpus a run is: one it turns away
        stops mixes.py with nothing written and train.py with nothing read, in the check's own words; where it turns none
        away a list is drawn to the bytes it has unasked."""
        d = self.dir.name
        script, log = os.path.join(d, "check.py"), os.path.join(d, "asked.txt")
        with open(script, "w") as f:
            f.write("import os, sys\nwith open(sys.argv[2], 'a') as f:\n    f.write(sys.argv[3] + '\\n')\n"
                    "sys.exit('a known fault' if os.path.basename(sys.argv[3]) == sys.argv[1] else 0)\n")

        def under(fault: str, run) -> tuple:
            """what run stops with where the check turns away the path named fault, and the paths it was asked"""
            open(log, "w").close()
            with mock.patch.dict(os.environ, RIP_CHECK=shlex.join([sys.executable, script, fault, log])):
                try:
                    run()
                    said = None
                except SystemExit as e:
                    said = str(e)
            return said, sorted(os.path.basename(p) for p in self.read(log).split())
        draw = lambda out: self.run_main("lists", out, "--name", "a")
        self.assertEqual(under("none", lambda: draw("asked")), (None, ["guitar.tsv", "kit.tsv", "voice.tsv"]))
        self.assertEqual(self.digest(os.path.join(d, "asked")), self.digest(draw("unasked")))
        self.assertEqual(under("kit.tsv", lambda: draw("turned"))[0], f"{d}/kit.tsv: refused by RIP_CHECK: a known fault")
        self.assertFalse(os.path.exists(os.path.join(d, "turned")))
        argv = ["train.py", "--corpus", f"{d}/c1", "--validate", f"{d}/c2", "--mix", f"{d}/c3:0.1", "--over", f"{d}/c4:0.1", "--sung", f"{d}/c5:0.1",
                "--extra", f"{d}/c6:0.5,{d}/c7:0.2", "--out", f"{d}/refused.bin"]  # none of them is there to be read
        with mock.patch.object(sys, "argv", argv):
            self.assertEqual(under("c7", train.main), (f"{d}/c7: refused by RIP_CHECK: a known fault", [f"c{i}" for i in range(1, 8)]))

    def test_a_list_that_holds_what_the_blacklist_names_stops_the_draw(self):
        """A take that plays a recording the blacklist names, whole or for any second it holds, stops the draw with nothing
        written, as does a take no row of the table beside its list tells of; where none does, a list is drawn to the bytes
        it has without a blacklist."""
        d = self.dir.name
        black = listing(os.path.join(d, "black.tsv"), "kits bad - -", "songs one 9 10")
        told = lambda part, plays: [f"{line.split(chr(9))[0]} {plays}" for line in self.read(f"{d}/{part}.tsv").splitlines()]
        draw = lambda out: self.run_main("lists", out, "--name", "a", "--blacklist", black)
        tables = {"guitar": told("guitar", "strums g - - - -"), "kit": told("kit", "kits fine - - - -"), "voice": told("voice", "songs one 2 9 - -")}
        try:
            for part, rows in tables.items():
                playing(f"{d}/{part}.plays.tsv", "take", *rows)
            self.assertEqual(self.digest(draw("clean")), self.digest(self.run_main("lists", "none", "--name", "a")))
            self.assertIn("no blacklist asked", self.said)
            for part, rows, want in (("kit", tables["kit"][:1], f"{d}/k2.wav: unread"), ("kit", told("kit", "kits bad - - - -"), f"{d}/k1.wav plays kits bad, wrong"),
                                     ("voice", told("voice", "songs one 2 9.5 - -"), "plays songs one, 9 to 10 s of it, wrong")):
                with self.subTest(part=part, rows=rows[0]):
                    playing(f"{d}/{part}.plays.tsv", "take", *rows)
                    with self.assertRaises(SystemExit) as e:
                        draw("stopped")
                    self.assertIn(want, str(e.exception))
                    self.assertFalse(os.path.exists(os.path.join(d, "stopped")))
                    playing(f"{d}/{part}.plays.tsv", "take", *tables[part])
        finally:
            for part in tables:
                os.remove(f"{d}/{part}.plays.tsv")

    def test_a_seed_draws_the_same_mixes(self):
        for piano in (False, True):
            once, again, other = (self.files(self.lists(f"seed{k}-{piano}", seed, piano=piano)) for k, seed in enumerate((3, 3, 4)))
            self.assertEqual(once, again)
            self.assertNotEqual(once, other)
        once, again, other = (self.digest(self.run_main("corpus", f"corpus{k}", "--piano", f"{self.dir.name}/piano.tsv", "--mixes", "8", "--seed", str(seed)))
                              for k, seed in enumerate((3, 3, 4)))
        self.assertEqual(once, again)
        self.assertNotEqual(once, other)

    def test_without_a_pianos_list_a_draw_is_todays(self):
        """A list and a corpus drawn with no piano's takes are, file for file, the draw whose digest TODAYS_MIXES holds,
        its default combos and all."""
        out = self.run_main("lists", "today-list", "--name", "a", "--seed", "3")
        corpus = self.run_main("corpus", "today-corpus", "--mixes", "12", "--batch", "5", "--seed", "3")
        self.assertEqual(self.digest(out, corpus), TODAYS_MIXES)

    def test_a_letter_twice_lays_two_of_a_kind(self):
        """A combo that holds a letter twice lays two singers, each from a start of their own and no part holding takes of both,
        or two takes of a guitar, the second's notes numbered in the mix's own label; every note of both stands in the label
        stapes writes, a key both hold at once included, and two guitars laid free of each other leave a mix no beats."""
        corpus = self.run_main("corpus", "twice", "--mixes", "16", "--combos", "gkvv,ggk,vv,ggvv", "--stapes", self.stapes(), "--seed", "3")
        pitched = lambda events: sorted((e["frame"], e["end"], e["midi"]) for e in events if e["midi"] > 0)
        seen, starts = set(), []
        for lab, own in self.loops(corpus):
            parts = own["mix"]["parts"]
            kinds = [p["part"] for p in parts]
            seen.add(" ".join(kinds))
            with self.subTest(mix=lab["source"]):
                self.assertEqual(pitched(lab["events"]), pitched(own["events"]))
                self.assertEqual("beats" in own, kinds == ["guitar", "kit", "voice", "voice"] and own["mix"]["laid"] == "time")
            for kind in {k for k in kinds if kinds.count(k) > 1}:
                two = [p["takes"] for p in parts if p["part"] == kind]
                who = [{os.path.basename(t["wav"])[:2] for t in takes} for takes in two]  # a singer, or a guitar's take
                if kind == "voice":
                    starts.append([takes[0]["at"] for takes in two])
                with self.subTest(mix=lab["source"], kind=kind):
                    self.assertEqual([len(w) for w in who], [1, 1])
                    self.assertNotEqual(*who)
                    for nth, takes in enumerate(two, 1):
                        mine = [dict(e, frame=e["frame"] - t["from"] + t["at"], end=e["end"] - t["from"] + t["at"]) for t in takes
                                for e in self.read(t["label"])["events"] if t["from"] <= e["frame"] < t["from"] + t["frames"]]
                        self.assertEqual(pitched(mine), pitched(e for e in own["events"] if (e["instr"], e.get("nth", 1)) == (kind, nth)))
        self.assertEqual(seen, {"guitar kit voice voice", "guitar guitar kit", "voice voice", "guitar guitar voice voice"})
        self.assertTrue(any(first != second for first, second in starts))

    def test_a_second_singer_plays_throughout_too(self):
        """A second singer whose takes end long before the cut does is named as the one who stops, and a corpus draws such a
        mix again."""
        d = self.dir.name
        with open(f"{d}/voice.tsv") as f, open(f"{d}/brief-singer.tsv", "w") as out:
            out.write("".join(f.readlines()[:4]))  # one singer's three takes and one of another's
        pool = mixes.takes(f"{d}/brief-singer.tsv")
        drawn = mixes.draw("brief", random.Random(3), None, None, pool, mixes.SPREAD, mixes.UNDER, 8.0, 8.0)
        self.assertEqual({p: {t.singer for t, *_ in segs} for p, segs in drawn.parts.items()}, {"v": {"s0"}, "v2": {"s1"}})
        self.assertRegex(mixes.absent(drawn, "vv"), r"^voice 2 stops \d+\.\d s$")
        self.assertIsNone(mixes.absent(drawn, "v"))
        corpus = self.run_main("corpus", "brief", "--voice", f"{d}/brief-singer.tsv", "--mixes", "8", "--combos", "vv", "--seed", "3")
        parts = self.parts(corpus)
        self.assertEqual([part for _, part, _ in parts], ["voice"] * 16)
        for cut, _, takes in parts:
            self.assertLess((cut - max(t["at"] + t["frames"] for t in takes)) * mixes.FRAME, mixes.EDGE)
        self.assertRegex(self.said, r"[1-9]\d* drawn again and 0 refused by this run\n$")

    def test_each_of_two_guitars_is_heard_as_a_sound_of_its_own(self):
        """Where a guitar take has another recording, each of two guitars is heard as its own or as the other, drawn apart."""
        corpus = self.run_main("corpus", "two-sounds", "--sound", f"pickup={self.dir.name}/guitar.tsv", "--mixes", "16", "--combos", "gg", "--seed", "3")
        labels = [self.read(os.path.join(corpus, "mixes", f)) for f in os.listdir(os.path.join(corpus, "mixes")) if f.endswith(".json")]
        self.assertEqual({tuple(p.get("sound") for p in lab["mix"]["parts"]) for lab in labels}, set(itertools.product((None, "pickup"), repeat=2)))

    def test_two_of_a_kind_a_list_does_not_hold_are_refused(self):
        """Two singers of a list that holds one, two guitars of a list of one take and two kits stop a run with nothing written."""
        d = self.dir.name
        for part, lines in (("voice", 3), ("guitar", 1)):
            with open(f"{d}/{part}.tsv") as f, open(f"{d}/one-{part}.tsv", "w") as out:
                out.write("".join(f.readlines()[:lines]))
        for combo, words, why in (("vv", ("--voice", f"{d}/one-voice.tsv"), "2 of voice, and its list holds 1 singer(s)"),
                                  ("ggk", ("--guitar", f"{d}/one-guitar.tsv"), "2 of guitar, and its list holds 1 recording(s)"), ("gkk", (), "a mix holds one kit")):
            with self.subTest(combo=combo):
                with self.assertRaises(SystemExit) as stopped:
                    self.run_main("corpus", f"none-{combo}", "--mixes", "2", "--combos", f"gk,{combo}", *words)
                self.assertEqual(str(stopped.exception), f"--combos {combo}: {why}")
                self.assertFalse(os.path.exists(f"{d}/none-{combo}"))

    def test_a_take_a_list_names_twice_is_never_two_of_a_kind(self):
        """A list that weighs a take by a second line gives a mix of two guitars two recordings, never that take as both, and one
        whose every line names one recording holds one: two of it are refused."""
        d = self.dir.name
        with open(f"{d}/guitar.tsv") as f:
            one, other = f.readlines()
        for name, lines in (("weighed", (one, one, other)), ("one-recording", (one, one))):
            with open(f"{d}/{name}.tsv", "w") as f:
                f.write("".join(lines))
        parts = self.parts(self.run_main("corpus", "weighed", "--guitar", f"{d}/weighed.tsv", "--mixes", "24", "--combos", "gg", "--seed", "3"))
        self.assertEqual(len(parts), 48)
        for (*_, first), (*_, second) in zip(parts[::2], parts[1::2]):
            self.assertEqual({os.path.basename(t["wav"]) for t in first + second}, {"g1.wav", "g2.wav"})
        with self.assertRaises(SystemExit) as stopped:
            self.run_main("corpus", "one-recording", "--guitar", f"{d}/one-recording.tsv", "--mixes", "2", "--combos", "gg")
        self.assertEqual(str(stopped.exception), "--combos gg: 2 of guitar, and its list holds 1 recording(s)")

    def test_every_cut_begins_where_nothing_of_its_take_still_sounds(self):
        """Every part's cut but a singer's lies within its take and begins on a frame that no note of the take sounds
        across, by their ends, and no hit was struck within STRUCK frames before: a guitar, a kit in time and free, a
        piano and another player whose notes overlap but for a rest now and then, in a list and in a corpus."""
        d = self.dir.name
        rests = [{"frame": f, "end": f + (20 if k % 4 == 3 else 60), "drum": -1, "midi": 72, "vel": -1, "wave": -1, "family": F["winds"]}
                 for k, f in enumerate(range(15, self.FRAMES, 47))]
        with open(f"{d}/rests.tsv", "w") as f:
            f.write(take(d, "rests", self.FRAMES, rests))
        outs = [self.lists(f"long{k}", seed, guitar=guitar, piano=piano) for k, (guitar, piano, seed) in enumerate(((False, True, 3), (True, True, 5), (True, False, 7)))]
        outs.append(self.run_main("corpus", "long-corpus", "--piano", f"{d}/piano.tsv", "--other", f"{d}/rests.tsv", "--mixes", "16",
                                  "--combos", "gk,nk,gnk,ok,gok,kv", "--seed", "3"))
        laid = [(part["part"], self.read(t["label"]), t["from"], t["frames"]) for out in outs for root, _, names in os.walk(out)
                for f in sorted(n for n in names if n.endswith(".json") and not n.startswith("loop_"))
                for part in self.read(os.path.join(root, f)).get("mix", {}).get("parts", []) if part["part"] != "voice" for t in part["takes"]]
        self.assertEqual({p for p, *_ in laid}, {"guitar", "kit", "piano", "other"})
        for part, lab, src, frames in laid:
            with self.subTest(part=part, src=src):
                self.assertLessEqual(src + frames, lab["frames"])
                self.assertFalse([e for e in lab["events"] if e["midi"] > 0 and e["frame"] < src < e["end"]])
                self.assertFalse([e for e in lab["events"] if e["drum"] >= 0 and src - mixes.STRUCK <= e["frame"] < src])

    def test_a_pitched_cut_begins_where_its_takes_own_sound_has_died(self):
        """A guitar whose label ends each note ten frames in while its microphone rings twenty and its pickup twenty-five
        is cut where both recordings are silent for HEARD frames, and another player that sounds a pad throughout, its
        label's notes ending as the guitar's, from its first frame, in a list and in a corpus: no ring a label left out."""
        d = self.dir.name
        notes = self.notes(range(10, self.FRAMES - 40, 43), 60, F["guitar"])
        for name, ring in (("ringmic", 20), ("ringpickup", 25), ("pad", 0)):
            x = np.zeros(self.FRAMES * mixes.HOP) + 0.05 * (ring == 0)
            for e in notes:
                x[e["frame"] * mixes.HOP:(e["frame"] + ring) * mixes.HOP] = 0.05
            take(d, name, self.FRAMES, notes, range(10, self.FRAMES, 43))
            mixes.write_wav(f"{d}/{name}.wav", x)
        for name, line in (("ring", "ringmic"), ("ringp", "ringpickup"), ("pad", "pad")):
            with open(f"{d}/{name}.tsv", "w") as f:
                f.write(f"{d}/{line}.wav\t{d}/ringmic.json\tc\ttimed\n")
        outs = [self.run_main("lists", "ring-list", "--name", "a", "--guitar", f"{d}/ring.tsv", "--sound", f"pickup={d}/ringp.tsv", "--seed", "3"),
                self.run_main("corpus", "ring-corpus", "--guitar", f"{d}/ring.tsv", "--sound", f"pickup={d}/ringp.tsv", "--other", f"{d}/pad.tsv",
                              "--mixes", "12", "--combos", "gk,ok,gv", "--seed", "3")]
        cuts = {(part["part"], t["from"]) for out in outs for root, _, names in os.walk(out) for f in names if f.endswith(".json") and not f.startswith("loop_")
                for part in self.read(os.path.join(root, f)).get("mix", {}).get("parts", []) if part["part"] in ("guitar", "other") for t in part["takes"]}
        for src in (src for p, src in cuts if p == "guitar"):
            for wav in ("ringmic", "ringpickup"):
                with self.subTest(src=src, wav=wav):
                    self.assertFalse(np.any(mixes.Take(f"{d}/{wav}.wav", f"{d}/ringmic.json").audio(src, mixes.HEARD)))
        self.assertEqual((any(src > 0 for p, src in cuts if p == "guitar"), {src for p, src in cuts if p == "other"}), (True, {0}))

    def test_a_take_still_sounding_wherever_its_cut_could_begin_is_drawn_again(self):
        """A guitar whose notes sound across every frame but its first, under a kit laid in time from its sixth, has no
        frame both could begin on: the draw is refused and counted, and drawn with the guitar's next kit, in a corpus
        one in time whose third frame falls on the guitar's first, in a list the other kit laid free."""
        d = self.dir.name
        legato = [{"frame": f, "end": f + 50, "drum": -1, "midi": 60, "vel": -1, "wave": -1, "family": F["guitar"]} for f in range(0, self.FRAMES, 43)]
        early = [{"frame": f, "end": f, "drum": 1, "midi": 0, "vel": -1, "wave": -1, "family": F["drums"], "key": 38} for f in range(12, self.FRAMES, 43)]
        with open(f"{d}/legato.tsv", "w") as f:
            f.write(take(d, "legato", self.FRAMES, legato, range(10, self.FRAMES, 43)))
        with open(f"{d}/kit.tsv") as f, open(f"{d}/with-early-kit.tsv", "w") as out:
            out.write(f.read() + take(d, "early-kit", self.FRAMES, early, range(12, self.FRAMES, 43)))
        corpus = self.run_main("corpus", "sounding", "--guitar", f"{d}/legato.tsv", "--kit", f"{d}/with-early-kit.tsv", "--mixes", "8", "--combos", "gk", "--seed", "3")
        rows = [r.split("\t") for r in self.read(os.path.join(corpus, "mixes.tsv")).splitlines()]
        self.assertEqual({(r[2], r[4].split(" ")[3].split("@")[1].split(">")[0], r[5].split(" ")[3].split(">")[0]) for r in rows}, {("time", "0", f"{d}/early-kit.wav@2")})
        tries, sounding, again, refused = map(int, re.search(r"(\d+) draws refused, (\d+) of them where a take still sounds wherever its cut could "
                                                              r"begin; (\d+) drawn again and (\d+) refused by this run\n$", self.said).groups())
        self.assertEqual((tries == sounding > 0, again > 0, refused), (True, True, 0))
        out = self.run_main("lists", "sounding-list", "--name", "a", "--guitar", f"{d}/legato.tsv", "--seed", "3")
        mix = self.read(os.path.join(out, "a", "a00-gk.json"))["mix"]
        self.assertEqual((mix["laid"], [(p["part"], p["takes"][0]["wav"], p["takes"][0]["from"]) for p in mix["parts"]]),
                         ("free", [("guitar", f"{d}/legato.wav", 0), ("kit", f"{d}/k2.wav", mix["parts"][1]["takes"][0]["from"])]))
        self.assertIn("; 1 draw(s) refused where a guitar and a kit in time still sound", self.said)

    def test_a_pianos_label_names_a_piano(self):
        """Every recording a piano plays in names its part and each of its notes a piano: a list's labels by part, and a
        corpus's MIDI file by the piano's program, which stapes' `corpus from`, where go is here to build it, labels with
        the piano's family beside the guitar's and the kit's."""
        out = self.lists("named", 6, piano=True)
        for f in (f for f in os.listdir(os.path.join(out, "a")) if f.endswith(".json") and "n" in f.split("-")[1].split(".")[0]):
            lab = self.read(os.path.join(out, "a", f))
            notes = [e for e in lab["events"] if e["vel"] == 0.5]  # the piano's, no other part's notes of that velocity
            with self.subTest(recording=f):
                self.assertIn("piano", [p["part"] for p in lab["mix"]["parts"]])
                self.assertTrue(notes)
                self.assertEqual({(e["instr"], e["family"]) for e in notes}, {("piano", F["piano"])})
        corpus = self.run_main("corpus", "named-corpus", "--piano", f"{self.dir.name}/piano.tsv", "--mixes", "4", "--combos", "gnk", "--stapes", self.stapes(), "--seed", "3")
        heard = {self.read(os.path.join(corpus, f))["source"]: self.read(os.path.join(corpus, f)) for f in os.listdir(corpus) if f.startswith("loop_") and f.endswith(".json")}
        self.assertEqual(len(heard), 4)
        for source, lab in heard.items():
            own = self.read(os.path.join(corpus, "mixes", source.replace(".wav", ".json")))
            parts = {"piano": F["piano"], "guitar": F["guitar"], "kit": F["drums"]}
            with self.subTest(mix=source):
                self.assertEqual(sorted((e["frame"], e["midi"] if e["drum"] < 0 else e["drum"], e["family"]) for e in lab["events"]),
                                 sorted((e["frame"], e["midi"] if e["drum"] < 0 else e["drum"], parts[e["instr"]]) for e in own["events"]))

    def test_notes_in_either_order_are_the_same_take(self):
        """A guitar take's other recording whose label lists two notes of one frame the other way about is the same take."""
        d = self.dir.name
        lab = self.read(f"{d}/g1.json")
        chord = [dict(lab["events"][0], midi=lab["events"][0]["midi"] + 4)] + lab["events"]  # a third over its first note, listed first
        for name, events in (("chord", chord), ("chord-turned", [chord[1], chord[0]] + chord[2:])):
            with open(f"{d}/{name}.json", "w") as f:
                json.dump(dict(lab, events=events), f)
        with open(f"{d}/turned.tsv", "w") as f:
            f.write(f"{d}/g1.wav\t{d}/chord-turned.json\tc\ttimed\n")
        self.assertEqual(mixes.sounded([mixes.Take(f"{d}/g1.wav", f"{d}/chord.json")], [f"pickup={d}/turned.tsv"]), ["p"])

    def test_a_corpus_through_a_codec_says_so_on_its_from_line(self):
        corpus = self.run_main("corpus", "coded", "--mixes", "2", "--codec", "--seed", "3")
        self.assertEqual(self.read(os.path.join(corpus, "mixes", "batch.slab")), f"corpus {corpus} from batch.csv codec\n")

    def test_a_parts_label_lies_on_its_own_cut(self):
        """Each part alone sounds a burst at every event its label gives and nowhere else, and the whole mix's label
        holds the parts' events, each named by its part."""
        out = self.lists("cut", 5)
        for i in range(2):
            draw = os.path.join(out, "a", f"a{i:02d}")
            whole = self.read(f"{draw}-gkv.json")
            for p, part in ((p, part) for p, part in mixes.PARTS.items() if part in {q["part"] for q in whole["mix"]["parts"]}):
                lab = self.read(f"{draw}-{p}.json")
                with self.subTest(draw=i, part=part):
                    self.assertEqual(bursts(f"{draw}-{p}.wav"), sorted({e["frame"] for e in lab["events"]}))
                    with wave.open(f"{draw}-{p}.wav") as w:
                        self.assertEqual(w.getnframes(), lab["frames"] * mixes.HOP)
                    self.assertEqual([e for e in whole["events"] if e["instr"] == part], lab["events"])

    def test_a_guitars_other_recording_is_laid_on_its_cut(self):
        """A guitar take's other recording, its list line by line with the guitar's, is laid where the take is: alone it
        sounds a burst at every event the take's label gives, and in every recording of the draw its part's label is the
        take's with its sound named; a list whose take's notes are another's is refused."""
        d = self.dir.name
        with open(f"{d}/guitar.tsv") as f:
            given = [line.split("\t")[:2] for line in f if line.strip()]
        for k, (wav, lab) in enumerate(given):
            with open(lab) as f:
                events = json.load(f)["events"]
            x = np.zeros(self.FRAMES * mixes.HOP)
            for e in events:
                x[e["frame"] * mixes.HOP:e["frame"] * mixes.HOP + 64] = 0.25
            mixes.write_wav(f"{d}/pickup{k}.wav", x)
        with open(f"{d}/pickup.tsv", "w") as f:
            f.write("".join(f"{d}/pickup{k}.wav\t{lab}\tc\ttimed\n" for k, (_, lab) in enumerate(given)))
        with open(f"{d}/crossed.tsv", "w") as f:
            f.write("".join(f"{d}/pickup{k}.wav\t{lab}\tc\ttimed\n" for k, (_, lab) in enumerate(reversed(given))))
        out = self.lists("sound", 8, sound=[f"pickup={d}/pickup.tsv"])
        rows = [line.split("\t")[2] for line in self.read(os.path.join(out, "a", "list.tsv")).splitlines()]
        for i in range(2):
            draw = os.path.join(out, "a", f"a{i:02d}")
            own = self.read(f"{draw}-g.json")
            take = own["mix"]["parts"][0]["takes"][0]
            k = given.index([take["wav"], take["label"]])
            self.assertEqual(bursts(f"{draw}-p.wav"), sorted({e["frame"] for e in own["events"]}))
            for c in ("p", "pk", "pv", "pkv"):
                lab = self.read(f"{draw}-{c}.json")
                guitar, = (p for p in lab["mix"]["parts"] if p["part"] == "guitar")
                with self.subTest(draw=i, recording=c):
                    self.assertTrue(any(r.startswith(f"{c}|a{i:02d}|") for r in rows))
                    self.assertEqual([e for e in lab["events"] if e["instr"] == "guitar"], own["events"])
                    self.assertEqual((guitar["sound"], guitar["takes"][0]["wav"]), ("pickup", f"{d}/pickup{k}.wav"))
        with self.assertRaises(SystemExit):
            self.lists("crossed", 8, sound=[f"pickup={d}/crossed.tsv"])

    def test_a_mixs_note_keeps_its_own_takes_marks(self):
        """A note of a take whose starts are placed is marked so in a mix's label, but one its take says was struck, and the
        other takes' notes, struck where they stand, are not: in a list's labels, and in each corpus loop's label, every
        note marked one or the other, its manifest stating the placed takes' reach. A loop's note lists its own take's
        cents, those over a semitone off its key too, or none where its take has none, though another player hold its key."""
        d = self.dir.name
        os.makedirs(f"{d}/placed", exist_ok=True)
        with open(f"{d}/placed/corpus.json", "w") as f:
            json.dump({"reach": 3}, f)
        with open(f"{d}/voice.tsv") as f, open(f"{d}/placed-voice.tsv", "w") as out:
            for wav, lab, *rest in (line.rstrip("\n").split("\t") for line in f if line.strip()):
                placed, own = f"{d}/placed/{os.path.basename(lab)}", self.read(lab)
                own["events"] = [{**e, "end": e["frame"] + 50, "midi": 60, "family": F["voice"], "cents": [-130.0 + 5 * i for i in range(55)]} for e in own["events"]]
                own["events"][1]["placed"] = False  # held on the guitars' key, its marks past its end, and one of them struck
                with open(placed, "w") as g:
                    json.dump({**own, "placed": True}, g)
                out.write("\t".join([wav, placed, *rest]) + "\n")
        out = self.run_main("lists", "placed-list", "--name", "a", "--voice", f"{d}/placed-voice.tsv", "--seed", "5")
        lab = self.read(os.path.join(out, "a", "a00-gkv.json"))
        self.assertEqual({(e["instr"], e.get("placed")) for e in lab["events"] if e["midi"] > 0}, {("guitar", None), ("voice", True), ("voice", False)})
        corpus = self.run_main("corpus", "placed-corpus", "--voice", f"{d}/placed-voice.tsv", "--mixes", "3", "--combos", "gkv", "--stapes", self.stapes(), "--seed", "3")
        self.assertEqual(self.read(os.path.join(corpus, "corpus.json"))["reach"], 3)
        for lab, own in self.loops(corpus):
            notes, sung = ([e for e in x["events"] if e["midi"] > 0] for x in (lab, own)), [e for e in own["events"] if e["instr"] == "voice"]
            got, want = (sorted((e["frame"], e["end"], e["family"], e.get("cents", [])[:e["end"] - e["frame"]], bool(e.get("placed"))) for e in x) for x in notes)
            with self.subTest(mix=lab["source"]):
                self.assertTrue(lab["placed"] and any(s["frame"] < e["frame"] < s["end"] for s in sung for e in own["events"] if e["instr"] == "guitar"))
                self.assertEqual(got, want)
                self.assertTrue(all("placed" in e and len(e.get("cents", [])) in (0, e["end"] - e["frame"]) for e in lab["events"] if e["midi"] > 0))
        at = f"{d}/twins.json"  # a guitar's note and a singer's, struck on one frame at one key
        twins = [{"frame": 5, "end": end, "drum": -1, "midi": 60, "family": F[who], **more} for end, who, more in ((30, "guitar", {}), (50, "voice", {"cents": [9.0] * 45, "placed": True}))]
        with open(at, "w") as f:
            json.dump({"events": [{k: v for k, v in e.items() if k not in ("cents", "placed")} for e in reversed(twins)]}, f)
        mixes.marked(at, {"events": twins})
        self.assertEqual(self.read(at)["events"], [twins[1], {**twins[0], "placed": False}])

    def test_another_player_and_a_bass_keep_each_notes_family(self):
        """Another player's notes and a bass's are each of the family its take's label gives, in the corpus stapes writes
        from the mix as in the mix's own label."""
        d = self.dir.name
        for part, midi, family in (("other", 72, F["winds"]), ("bass", 40, F["bass"])):
            with open(f"{d}/{part}.tsv", "w") as f:
                f.write(take(d, f"{part}0", self.FRAMES, self.notes(range(15, self.FRAMES, 47), midi, family)))
        corpus = self.run_main("corpus", "others", "--other", f"{d}/other.tsv", "--bass", f"{d}/bass.tsv", "--mixes", "3", "--combos", "gob",
                               "--stapes", self.stapes(), "--seed", "3")
        for lab, own in self.loops(corpus):
            with self.subTest(mix=lab["source"]):
                self.assertEqual({(e["instr"], e["family"]) for e in own["events"]}, {("guitar", F["guitar"]), ("other", F["winds"]), ("bass", F["bass"])})
                self.assertEqual({(e["midi"], e["family"]) for e in lab["events"]}, {(60, F["guitar"]), (72, F["winds"]), (40, F["bass"])})

    def test_no_part_of_a_corpus_mix_is_laid_short_of_its_cut(self):
        """Every part of a corpus's mix but the singer's is a window of its take over the whole cut, where the takes laid
        free are shorter than a cut may be: a piano beside a guitar, another player, a bass, and those two alone."""
        d = self.dir.name
        lengths = {}
        for name, frames, midi, family in (("short-piano", 520, 48, F["piano"]), ("short-other", 430, 72, F["winds"]), ("short-bass", 600, 40, F["bass"])):
            with open(f"{d}/{name}.tsv", "w") as f:
                f.write(take(d, name, frames, self.notes(range(15, frames, 47), midi, family)))
            lengths[f"{d}/{name}.wav"] = frames
        corpus = self.run_main("corpus", "covered", "--piano", f"{d}/short-piano.tsv", "--other", f"{d}/short-other.tsv", "--bass", f"{d}/short-bass.tsv",
                               "--mixes", "12", "--combos", "gn,go,gb,gnob,ob", "--seed", "3")
        parts = self.parts(corpus)
        self.assertEqual({p for _, p, _ in parts}, {"guitar", "piano", "other", "bass"})
        for cut, part, takes in parts:
            with self.subTest(part=part, cut=cut):
                self.assertEqual([(t["at"], t["frames"]) for t in takes], [(0, cut)])
                self.assertLessEqual(takes[0]["from"] + cut, lengths.get(takes[0]["wav"], self.FRAMES))

    def test_a_take_under_the_shortest_cut_is_never_picked(self):
        """A corpus picks no take under the shortest cut for any part but the singer, whose takes follow each other, and
        says how many of each part's it leaves out."""
        d = self.dir.name
        hits = [{"frame": f, "end": f, "drum": 0, "midi": 0, "vel": -1, "wave": -1, "family": F["drums"], "key": 36} for f in range(3, 250, 37)]
        with open(f"{d}/kit.tsv") as f, open(f"{d}/with-brief-kit.tsv", "w") as out:
            out.write(f.read() + take(d, "brief-kit", 250, hits))
        with open(f"{d}/with-brief-other.tsv", "w") as f:
            f.write("".join(take(d, name, frames, self.notes(range(15, frames, 47), 72, F["winds"])) for name, frames in (("long-other", self.FRAMES), ("brief-other", 250))))
        corpus = self.run_main("corpus", "picked", "--kit", f"{d}/with-brief-kit.tsv", "--other", f"{d}/with-brief-other.tsv", "--mixes", "16",
                               "--combos", "gk,go,gko,kv", "--seed", "3")
        laid = {(part, t["wav"]) for _, part, takes in self.parts(corpus) for t in takes}
        self.assertEqual({part for part, _ in laid}, {"guitar", "kit", "other", "voice"})
        self.assertFalse({wav for _, wav in laid} & {f"{d}/brief-kit.wav", f"{d}/brief-other.wav"})
        self.assertIn("\nother: 1 of 2 takes under a cut's 4 s left out\nkit: 1 of 3 takes under a cut's 4 s left out\n", self.said)

    def test_a_draw_whose_player_enters_late_is_drawn_again(self):
        """A draw is drawn again where a player of a take whose label names who plays each note (an event's voice) enters
        over EDGE s into the cut, or not at all, though the take's notes together play throughout."""
        d = self.dir.name
        line = self.notes(range(15, self.FRAMES, 47), 72, F["winds"], voice="line")
        bass = lambda first: self.notes(range(first, self.FRAMES, 47), 48, F["winds"], voice="bass")
        with open(f"{d}/players.tsv", "w") as f:
            f.write(take(d, "both-play", self.FRAMES, line + bass(20)) + take(d, "bass-late", self.FRAMES, line + bass(760)))
        corpus = self.run_main("corpus", "players", "--other", f"{d}/players.tsv", "--mixes", "8", "--combos", "go", "--seed", "3")
        self.assertEqual({t["wav"] for _, part, takes in self.parts(corpus) if part == "other" for t in takes}, {f"{d}/both-play.wav"})
        again, refused = map(int, re.search(r"(\d+) drawn again and (\d+) refused by this run\n$", self.said).groups())
        self.assertEqual((again > 0, refused), (True, 0))

    def test_a_mix_that_cannot_be_drawn_is_refused_and_counted(self):
        """A mix none of whose draws holds every player throughout is refused: written `none` with its reason, said as it is
        refused, and counted in what the run prints."""
        d = self.dir.name
        late = self.notes(range(15, self.FRAMES, 47), 72, F["winds"], voice="line") + self.notes(range(760, self.FRAMES, 47), 48, F["winds"], voice="bass")
        with open(f"{d}/late-only.tsv", "w") as f:
            f.write(take(d, "bass-late", self.FRAMES, late))
        corpus = self.run_main("corpus", "refused", "--other", f"{d}/late-only.tsv", "--mixes", "2", "--combos", "go", "--seed", "3")
        rows = [r.split("\t") for r in self.read(os.path.join(corpus, "mixes.tsv")).splitlines()]
        self.assertEqual([r[:3] for r in rows], [["0", "go", "none"], ["1", "go", "none"]])
        for i, (*_, why) in enumerate(rows):
            with self.subTest(mix=i):
                self.assertRegex(why, r"^other bass(: no note| enters \d+\.\d s)$")
                self.assertIn(f"mix {i}: {why}\n", self.said)
        self.assertTrue(self.said.endswith(f"; {2 * mixes.TRIES} draws refused, 0 of them where a take still sounds wherever its cut could begin; "
                                           "0 drawn again and 2 refused by this run\n"))

    def test_no_take_is_in_two_lists(self):
        """A list drawn apart from another holds none of its takes, though both draw from the same pools."""
        out = self.lists("apart", 6, draws=1)
        self.lists("apart", 6, name="b", apart=[os.path.join(out, "a", "takes.tsv")])
        a, b = ({line.split("\t")[2] for line in self.read(os.path.join(out, n, "takes.tsv")).splitlines()} for n in "ab")
        self.assertTrue(a and b and not a & b)

    def test_no_part_but_a_kit_lies_under_the_loudest_by_under(self):
        """Drawn 12 dB either side, no part but a kit lies 8 dB or more under its mix's loudest part by the levels a corpus's
        mixes.tsv and each label state, a list's and a corpus's, which state the bound; a kit may, and --under 0 leaves
        such a part as first drawn."""
        def gaps(levels: dict) -> tuple:  # the furthest a part but a kit lies under the loudest, and the kit
            top = max(levels.values())
            return max([round(top - v, 2) for p, v in levels.items() if p != "kit"] or [0.0]), round(top - levels.get("kit", top), 2)
        got = {}
        for under in ("8", "0"):
            outs = [self.run_main("corpus", f"under{under}", "--mixes", "24", "--spread", "12", "--under", under, "--combos", "gkv,gk,kv", "--seed", "3"),
                    self.run_main("lists", f"under{under}-list", "--name", "a", "--spread", "12", "--under", under, "--seed", "3")]
            rows = [r.split("\t") for r in self.read(os.path.join(outs[0], "mixes.tsv")).splitlines()]
            stated = [{p.split(" ")[0]: float(p.split(" ")[1]) for p in r[4:]} for r in rows if r[2] != "none"]
            mixed = [self.read(os.path.join(root, f))["mix"] for out in outs for root, _, names in os.walk(out) for f in sorted(names)
                     if f.endswith(".json") and not f.startswith("loop_")]
            self.assertEqual({m["under"] for m in mixed}, {float(under)})
            got[under] = [gaps(levels) for levels in stated + [{p["part"]: p["level"] for p in m["parts"]} for m in mixed]]
        self.assertEqual((max(g for g, _ in got["8"]) < 8, max(k for _, k in got["8"]) >= 8, max(g for g, _ in got["0"]) >= 8), (True, True, True))

    def test_a_kit_whose_tempo_agrees_is_laid_downbeat_on_downbeat(self):
        """The guitar and the kit that share a tempo are laid in time, the mix keeping the guitar's beats and every bar
        line of the kit's on one of them; the other guitar takes the least used kit, laid free, its mix with no beats."""
        out = self.lists("time", 7)
        rows = {line.split("\t")[2] for line in self.read(os.path.join(out, "a", "list.tsv")).splitlines()}
        timed = [r.split("|")[1] for r in rows if r.startswith("gk|") and r.endswith("|time")]
        free = [r.split("|")[1] for r in rows if r.startswith("gk|") and r.endswith("|free")]
        self.assertEqual((len(timed), len(free)), (1, 1))
        mix, k, g = (self.read(os.path.join(out, "a", f"{timed[0]}-{c}.json")) for c in ("gk", "k", "g"))
        self.assertEqual((mix["beats"], mix["downbeats"]), (g["beats"], g["downbeats"]))
        self.assertTrue(all(min(abs(x - y) for y in mix["downbeats"]) <= mixes.TOL for x in k["downbeats"]))
        self.assertNotIn("beats", self.read(os.path.join(out, "a", f"{free[0]}-gk.json")))

    def test_a_kit_in_time_is_laid_where_its_beats_lie_nearest_the_guitars(self):
        """Of two places a frame apart, both with every beat within TOL of the guitar's, a kit is laid at the one whose
        beats lie nearest the guitar's, not at the one that lasts a frame longer."""
        d = self.dir.name
        for name, first in (("between-guitar", 10), ("between-kit", 4.3)):  # beats 43.4 frames apart, rounded to a frame
            take(d, name, self.FRAMES, [], [round(first + 43.4 * i) for i in range(19)])
        g, k = (mixes.Take(f"{d}/{name}.wav", f"{d}/{name}.json") for name in ("between-guitar", "between-kit"))
        off = lambda at: abs(np.mean([min((b + at - x for x in g.lab["beats"]), key=abs) for b in k.lab["beats"] if 0 <= b + at < self.FRAMES]))
        self.assertEqual((mixes.laid(g, k, 345, random.Random(0)), off(6) < off(5) < 1), (6, True))

    def test_a_kit_brought_keeps_each_hit_on_its_sound(self):
        """A kit's take brought by no share sounds its own samples; brought by 2% either way its beats lie 2% further
        apart or nearer, and each hit's burst rises within half a frame of its label, where it lay."""
        k = mixes.Take(f"{self.dir.name}/k1.wav", f"{self.dir.name}/k1.json")
        self.assertTrue(np.array_equal(k.brought(1.0).audio(3, 400), k.audio(3, 400)))
        for by in (0.98, 1.02):
            b = k.brought(by)
            hits = [e["frame"] for e in b.lab["events"]]
            with self.subTest(by=by):
                self.assertAlmostEqual(mixes.grid(b.lab)[2] / mixes.grid(k.lab)[2], by, places=3)
                self.assertEqual((b.frames, len(hits)), (int(self.FRAMES * by), len(k.lab["events"])))
                self.assertLessEqual(max(abs(x - f) for x, f in zip(half_risen(b.audio(0, b.frames)), hits, strict=True)), 0.5 + 1 / mixes.HOP)

    def test_a_guitars_kit_is_one_that_fits_it_brought_where_none_does_as_recorded(self):
        """A corpus lays the guitar that has a kit at its tempo on it in time and the other, with none, free; with a kit 2%
        off that guitar's tempo in the lists it lays it in time on that kit brought, as a list does, its hits on their
        sound, the label and mixes.tsv stating the share; --bring 0 lays it free; and a seed draws the same twice."""
        d = self.dir.name
        near = [{"frame": f, "end": f, "drum": 0, "midi": 0, "vel": -1, "wave": -1, "family": F["drums"], "key": 36} for f in range(4, self.FRAMES, 51)]
        with open(f"{d}/kit.tsv") as f, open(f"{d}/with-near-kit.tsv", "w") as out:
            out.write(f.read() + take(d, "near-kit", self.FRAMES, near, range(4, self.FRAMES, 51)))

        def kits(labels: list) -> set:
            """each mix's guitar, its kit, how the kit is laid and the share it is brought by"""
            mixed = [self.read(f)["mix"] for f in labels]
            return {(*(os.path.basename(next(p for p in m["parts"] if p["part"] == part)["takes"][0]["wav"])[:-4] for part in ("guitar", "kit")), m["laid"],
                     m["parts"][1]["takes"][0].get("brought")) for m in mixed}
        drawn = lambda corpus: kits([os.path.join(corpus, "mixes", f) for f in sorted(os.listdir(os.path.join(corpus, "mixes"))) if f.endswith(".json")])
        words = ("--mixes", "12", "--combos", "gk", "--seed", "3")
        share = round(50 / 51, 6)
        self.assertEqual(drawn(self.run_main("corpus", "fits", *words)) - {("g2", "k1", "free", None), ("g2", "k2", "free", None)}, {("g1", "k1", "time", None)})
        once = self.run_main("corpus", "brought", "--kit", f"{d}/with-near-kit.tsv", *words)
        self.assertEqual(drawn(once), {("g1", "k1", "time", None), ("g2", "near-kit", "time", share)})
        self.assertIn(f"{d}/near-kit.wav*{share:.6f}@", self.read(os.path.join(once, "mixes.tsv")))
        self.assertEqual(self.digest(once), self.digest(self.run_main("corpus", "brought-again", "--kit", f"{d}/with-near-kit.tsv", *words)))
        free = drawn(self.run_main("corpus", "brought-none", "--kit", f"{d}/with-near-kit.tsv", "--bring", "0", *words))
        self.assertEqual(({k[:3] for k in free if k[0] == "g1"}, {k[2:] for k in free if k[0] == "g2"}), ({("g1", "k1", "time")}, {("free", None)}))
        out = self.run_main("lists", "brought-list", "--name", "a", "--kit", f"{d}/with-near-kit.tsv", "--seed", "3")
        self.assertEqual(kits([os.path.join(out, "a", f"a{i:02d}-gk.json") for i in range(2)]), {("g1", "k1", "time", None), ("g2", "near-kit", "time", share)})
        brought, = (f"{out}/a/a{i:02d}-k" for i in range(2) if "brought" in self.read(f"{out}/a/a{i:02d}-k.json")["mix"]["parts"][0]["takes"][0])
        with wave.open(f"{brought}.wav") as w:
            heard = half_risen(np.frombuffer(w.readframes(w.getnframes()), "<i2").astype(float))
        self.assertLessEqual(max(abs(x - e["frame"]) for x, e in zip(heard, self.read(f"{brought}.json")["events"], strict=True)), 0.5 + 1 / mixes.HOP)

if __name__ == "__main__":
    unittest.main()
