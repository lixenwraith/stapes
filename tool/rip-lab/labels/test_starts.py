#!/usr/bin/env python3
"""test_starts.py: starts.py on notes made here, sums of falling partials laid at known times by two players; nothing is
read but its filters. Run with `python3 -m unittest discover tool/rip-lab/labels`."""
import unittest

import numpy as np

import starts as S


def song(seed=1, secs=30.0, fam=("guitar", "strings")):
    """two players, one note after another each, some keys struck again: the sound, its labels and who plays"""
    g = np.random.default_rng(seed)
    x = g.standard_normal(int(secs * S.SR)).astype(np.float32) * 1e-4
    notes = []
    for l, (lo, hi) in enumerate(((60, 76), (43, 55))):
        t, k = .5, int(g.integers(lo, hi))
        while t < secs - 1.5:
            d = float(g.choice((.18, .25, .36, .5)))
            k = k if g.random() < .15 else int(np.clip(k + g.integers(-5, 6), lo, hi))
            s = np.arange(int((d + .1) * S.SR)) / S.SR
            y = sum(np.sin(2 * np.pi * f * s + g.uniform(0, 6)) / h for h, f in enumerate(S.comb(k, fam[l]), 1) if f < 9000)
            rise, fall = (.004, 4) if fam[l] == "guitar" else (.03, .5)
            env = np.minimum(s / rise, 1) * np.exp(-s * fall) * np.clip((d + .08 - s) / .08, 0, 1)
            a = int(t * S.SR)
            x[a:a + len(s)] += (.1 * y * env).astype(np.float32)
            notes.append((l, t, t + d, k, 80))
            t += d
    notes = np.array(notes, float)
    return x, notes[np.lexsort((notes[:, 3], notes[:, 1]))], list(fam)


def put(N, t):
    """the labels with their starts at t"""
    M = N.copy()
    M[:, 1], M[:, 2] = t, np.maximum(M[:, 2], t + .03)
    return M


class ALabeledNotesStart(unittest.TestCase):
    def test_right_labels_stay(self):
        """No right label is moved by over 35 ms, few at all, and most are called right."""
        x, N, F = song()
        r = S.place(x, N, F)
        self.assertLessEqual(np.abs(r.start - N[:, 1]).max(), .035)
        self.assertLess(np.mean(r.how == "moved"), .05)
        self.assertGreater(np.mean(r.how == "kept"), .7)

    def test_loose_labels_come_back(self):
        """Labels loose by 40 ms each: of those moved nine in ten come within 29 ms, and of all of them four in five."""
        x, N, F = song(2)
        t = N[:, 1] + np.random.default_rng(2).normal(0, .04, len(N))
        r = S.place(x, put(N, t), F)
        off = np.abs(r.start - N[:, 1])
        self.assertLess(np.mean(np.abs(t - N[:, 1]) <= .029), .6)
        self.assertGreater(np.mean(off[r.how == "moved"] <= .029), .93)
        self.assertGreater(np.mean(off <= .029), .8)

    def test_a_lag_all_notes_share_is_found(self):
        x, N, F = song(3)
        r = S.place(x, put(N, N[:, 1] + .12), F)
        self.assertLess(abs(np.median(r.lag) + .12), .02)
        self.assertGreater(np.mean(np.abs(r.start - N[:, 1]) <= .029), .75)

    def test_a_key_nobody_plays_is_left(self):
        """A label on a key that sounds in nobody's notes near it is neither moved nor called right."""
        x, N, F = song(4)
        M, asked = N.copy(), np.arange(5, len(N), 9)
        for i in asked:
            near = {int(k) + d for k in N[np.abs(N[:, 1] - N[i, 1]) < 1, 3] for d in S.BAD}
            M[i, 3] = next(k for k in (M[i, 3] + d for d in (1, -1, 2, -2, 3, -3, 6, -6)) if k not in near)
        r = S.place(x, M, F)
        self.assertLessEqual(np.mean(r.how[asked] != "left"), .15, [(M[i, 3], r.how[i]) for i in asked])

    def test_the_notes_are_the_same_notes(self):
        """The labels given are not written to, a note not moved keeps its start, and every end lies past its start."""
        x, N, F = song(5)
        given = N.copy()
        r = S.place(x, N, F)
        self.assertTrue(len(r.start) == len(N) and (N == given).all())
        self.assertLessEqual(set(r.how), {"moved", "kept", "left"})
        self.assertTrue((r.start[r.how != "moved"] == N[r.how != "moved", 1]).all())
        self.assertTrue((S.ends(r.start, N) > r.start).all())

    def test_an_end_goes_with_the_next_start(self):
        """A bowed note written to last until the next still does once the next is moved; a plucked one's end stays."""
        N = np.array([(0, 1., 1.52, 60, 80), (0, 1.5, 2., 62, 80), (0, 2., 2.4, 64, 80), (1, 1., 1.5, 50, 80), (1, 1.5, 2., 52, 80)])
        s = N[:, 1].copy()
        s[[1, 4]] -= .14
        np.testing.assert_allclose(S.ends(s, N, ["strings", "guitar"]), [1.38, 2., 2.4, 1.5, 2.])
        np.testing.assert_allclose(S.ends(s, N), N[:, 2])

    def test_nobody_passes_a_neighbor(self):
        """A moved note that would pass its neighbor in the line, or come onto a strike of its own key, is put back; one
        whose own sound denies its label may pass a neighbor, never a strike of its key nor one written close beside it."""
        label, key, line = np.array([1., 1.2, 1.4, 1.5]), np.array([60, 60, 62, 60]), np.zeros(4, int)
        first, last, third = np.array([True, False, True, False]), np.array([True, False, False, True]), np.array([False, False, True, False])
        kept = lambda start, moved, firm=None: S.orderly(label, np.array(start), moved, key, line, firm).tolist()
        self.assertEqual(kept([1.19, 1.2, 1.52, 1.5], first), [False] * 4)
        self.assertEqual(kept([1.05, 1.2, 1.44, 1.5], first), first.tolist())
        self.assertTrue(kept([1.05, 1.2, 1.56, 1.5], first, third)[2])
        self.assertFalse(kept([1.05, 1.2, 1.4, 1.21], last, np.ones(4, bool))[3])
        beside = S.orderly(np.array([1., 1.025]), np.array([1.02, 1.025]), np.array([True, False]), np.array([60, 60]), np.zeros(2, int))
        self.assertFalse(beside[0])

    def test_a_far_stray_comes_back(self):
        """One note in seven 0.12 s off: the second look brings six in ten back, no fewer than without it, and moves no
        right label."""
        x, N, F = song(6)
        t, q = N[:, 1].copy(), np.arange(4, len(N), 7)
        t[q] += np.where(np.arange(len(q)) % 2, .13, -.12)
        back = {}
        for look in (False, True):
            off = np.abs(S.place(x, put(N, t), F, look=look).start - N[:, 1])
            self.assertLessEqual(np.delete(off, q).max(), .035)
            back[look] = np.mean(off[q] <= .035)
        self.assertGreaterEqual(back[True], max(.6, back[False]))

    def test_with_nothing_to_hear_the_labels_stay(self):
        N = np.array([(0, 1 + i * .3, 1.2 + i * .3, 60 + i % 5, 80) for i in range(20)], float)
        noise = np.random.default_rng(0).standard_normal(8 * S.SR).astype(np.float32) * 1e-3
        self.assertLessEqual(np.mean(S.place(noise, N, ["piano"]).how == "moved"), .1)


if __name__ == "__main__":
    unittest.main()
