#!/usr/bin/env python3
"""starts.py: each labeled note's start put on the sound of its own key, or left where it is and said so (place), and
the ends that go with the new starts (ends). It adds no note, takes none away and changes no key. Imported by what
reads a set and writes its labels; its filters are starts.json beside this file, and ../README.md has the method."""
import json
import os
from dataclasses import dataclass

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)) + "/"
SR, HOP = 22050, 128
HF = HOP / SR                                            # half a frame, s: the step every place is read at
WIN, NFT = (512, 1024, 2048), (2048, 2048, 4096)         # the windows a partial may be read in (23, 46, 93 ms), their transforms
FMAX = 8800.0                                            # Hz, over which no partial is read
H, HO, NC = 16, 16, 5                                    # partials read of a note, and kept away from of every other; control keys
HAN = [np.hanning(n).astype(np.float32) for n in WIN]
HARM = np.arange(1, H + 1)
BINS = [SR / n for n in NFT]
KEEP = [int(9300 / b) + 2 for b in BINS]
SEP = np.array([1.6 * SR / n for n in WIN])              # Hz two partials lie apart at least for each window to part them
KNOTS = np.array([-20, -14, -9, -6, -4, -2, -1, 0, 1, 2, 4, 6, 9, 14, 20])  # half frames about a start a filter has a value at
F0, F1 = -22, 24                                         # and those it spans
NB, STREAMS = len(KNOTS), 7                              # a filter's values, and the filters a kind of note has
EDGE = 26                                                # half frames read past the last place, for the filters to reach over
SOFT = ("strings", "winds", "voice")                     # bowed, blown and sung; every other name is struck or plucked
REACH, WIDE = 45, 95                                     # half frames searched about a note (261 ms), and for the shared lag (552)
NEAR = {"soft": 5, "hard": 3}                            # half frames about a place that count as there (29 and 17 ms)
SURE = {"soft": .9, "hard": .8}                          # the chance that must lie there for a move
SURE_ALONE = {"soft": .8, "hard": .6}                    # and where one player is all there is, with no other's strikes to take
DEAD = 3.5                                               # half frames from the label within which a place is the label's
OWN, CONTROL = 1.0, 1.5                                  # its own sound's log chance there over the label's; the control's at most
SAYS, HEARD = 0.0, 1.0                                   # its own sound's word for the place, and for the label to call it kept
LOUD = 1.0                                               # how many times the filters' log chances are taken
STAND = .25                                              # how much clearer than the control's its partials must stand (20 dB = 1)
SECOND = (2.0, -2.0, 5.0, .5, .4, 7.75)                  # the second look's bars, as second() names them
TAIL = .03                                               # of a line's notes, those taken to lie anywhere at all
MATES, NEARBY = 5.0, .6                                  # how much a sure start speaks for one written at its moment, for any other
WAY, WAY_ELSE = {"piano": 4.0, "guitar": 4.0}, 7.0       # half frames (23 and 41 ms) a line may mark its starts off its sound
BAD = (0, 12, -12, 19, -19, 24, -24)                     # semitones from a sounding key that are no control's: they share partials
TRY = (1, -1, 2, -2, 3, -3, 4, -4, 5, -5, 6, -6, 7, -7)  # semitones from a note its control keys are looked for at


def _basis():
    """by knot, its share of each half frame from F0 to F1: a filter runs straight from knot to knot"""
    u = np.arange(F0, F1 + 1)
    out = []
    for i, x in enumerate(KNOTS):
        a = KNOTS[i - 1] if i else F0 - 1
        b = KNOTS[i + 1] if i < NB - 1 else F1 + 1
        out.append(np.clip(np.minimum((u - a) / (x - a), (b - u) / (b - x)), 0, None))
    return np.array(out, np.float32)


BASIS = _basis()


def comb(k, fam, tune=0.0):
    """a key's partials, Hz; a string's stiffness draws a piano's sharp, a guitar's a little"""
    stiff = 0.0
    if fam == "piano":
        stiff = np.exp(.0926 * k - 13.64) + np.exp(-.0847 * k - 5.82)
    elif fam in ("guitar", "bass"):
        stiff = 1.2e-4
    return 440 * 2 ** ((k - 69) / 12 + tune / 1200) * HARM * np.sqrt(1 + stiff * HARM ** 2)


def tuning(x, N, fam):
    """cents the recording lies over its keys: where the first five partials of up to 250 longer notes hold the most"""
    q = np.flatnonzero((N[:, 2] - N[:, 1] > .18) & (N[:, 3] >= 52))
    if len(q) < 8:
        return 0.0
    q = q[np.random.default_rng(1).permutation(len(q))[:250]]
    cents, n = np.arange(-60, 61, 5), 4096
    han, hz, held = np.hanning(n), np.fft.rfftfreq(16384, 1 / SR), np.zeros(len(cents))
    for i in q:
        a = int((N[i, 1] + .05) * SR)
        y = x[a:a + n]
        if len(y) == n:
            power = np.log(np.abs(np.fft.rfft(y * han, 16384)) ** 2 + 1e-9)
            p = comb(N[i, 3], fam[int(N[i, 0])])[:5]
            held += np.array([np.interp(p * 2 ** (c / 1200), hz, power).mean() for c in cents])
    j = int(held.argmax())
    if 0 < j < len(cents) - 1:                             # between two of the steps of 5 cents
        a, b, c = held[j - 1:j + 2]
        return float(cents[j] + 2.5 * (a - c) / (a - 2 * b + c - 1e-12))
    return float(cents[j])


def struck_again(N, start=None):
    """whether the same key still sounds, or did 0.12 s ago, when a note starts"""
    s = N[:, 1] if start is None else start
    again = np.zeros(len(N), bool)
    for k in np.unique(N[:, 3]):
        c = np.flatnonzero(N[:, 3] == k)
        c = c[np.argsort(s[c], kind="stable")]
        again[c[1:]] = N[c[:-1], 2] > s[c[1:]] - .12
    return again


def before(N, fam, s):
    """for a bowed, blown or sung note the note of its line it takes over from, or -1: another key, begun 0.04 s or more
    earlier, whose end lies nearest its start, within 0.15 s; that note's fall is a second sign of the change"""
    out = np.full(len(N), -1)
    e = s + np.maximum(N[:, 2] - N[:, 1], .03)
    for l in np.unique(N[:, 0]):
        if fam[int(l)] not in SOFT:
            continue
        q = np.flatnonzero(N[:, 0] == l)
        q = q[np.argsort(s[q], kind="stable")]
        longest = float((e[q] - s[q]).max())
        for r, i in enumerate(q):
            c = q[np.searchsorted(s[q], s[i] - longest - .16):r]
            c = c[(s[c] < s[i] - .04) & (np.abs(e[c] - s[i]) < .15) & (N[c, 3] != N[i, 3]) & (np.abs(N[c, 3] - N[i, 3]) < 20)]
            if len(c):
                out[i] = c[np.abs(e[c] - s[i]).argmin()]
    return out


def _cumul(x, u0, u1):
    """by window, its power centered on half frames u0 to u1 - 1, summed up to each bin"""
    out = []
    for n, han, nft, keep in zip(WIN, HAN, NFT, KEEP):
        a, b = u0 * HOP - n // 2, (u1 - 1) * HOP + n - n // 2
        y = np.zeros(b - a, np.float32)
        lo, hi = max(a, 0), min(b, len(x))
        if hi > lo:
            y[lo - a:hi - a] = x[lo:hi]
        frames = np.lib.stride_tricks.sliding_window_view(y, n)[::HOP]
        Q = np.zeros((u1 - u0, keep + 1))
        c = np.float32((2 / han.sum()) ** 2 / (1.5 * nft / n))
        for i in range(0, len(frames), 512):
            Z = np.fft.rfft(frames[i:i + 512] * han, nft, axis=1)[:, :keep]
            np.cumsum((Z.real ** 2 + Z.imag ** 2) * c, axis=1, dtype=np.float64, out=Q[i:i + 512, 1:])
        out.append(Q)
    return out


def _levels(Q, wi, f, c, R):
    """the level, dB, of the band about each frequency f, and how far (20 dB = 1) it stands over the quieter of its two
    sides, at rows c - R to c + R of window wi. Where many notes ask for the same bands, each is worked out once for the
    whole stretch"""
    level = np.empty((len(f), 2 * R + 1), np.float32)
    over = np.empty_like(level)
    t = np.arange(-R, R + 1)
    for w in range(len(WIN)):
        q = np.flatnonzero(wi == w)
        if not len(q):
            continue
        C, top, rows = Q[w], KEEP[w] - 1, c[q][:, None] + t[None]
        g, back = np.unique(np.round(f[q], 3), return_inverse=True)
        once = len(g) * len(C) < .7 * len(q) * len(t)
        g = g if once else f[q]

        def upto(hz):
            """the power up to hz, between two bins, by row and band"""
            p = np.clip(hz / BINS[w] + .5, 0, top)
            i = p.astype(int)
            r = (p - i).astype(np.float32)
            j = np.minimum(i + 1, top)
            if once:
                return C[:, i] * (1 - r) + C[:, j] * r
            return (C[rows, i[:, None]] * (1 - r[:, None]) + C[rows, j[:, None]] * r[:, None]).T

        half = np.maximum(.017 * g, .55 * SR / WIN[w])
        L = 10 * np.log10(np.maximum(upto(g + half) - upto(g - half), 0) + 1e-11)
        a = np.maximum(.035 * g, 1.9 * SR / WIN[w])        # its sides, from a to b away
        b = np.maximum(.075 * g, a + 1.2 * SR / WIN[w])
        s = 2 * half / (b - a)
        hi = np.maximum(upto(g + b) - upto(g + a), 0) * s
        lo = np.maximum(upto(g - a) - upto(g - b), 0) * s
        D = np.clip((L - 10 * np.log10(np.where(g - b > 40, np.minimum(hi, lo), hi) + 1e-11)) / 20, -.1, 1.2)
        if once:
            level[q], over[q] = L[rows, back[:, None]], D[rows, back[:, None]]
        else:
            level[q], over[q] = L.T, D.T
    return level, over


def _smooth(L, n=7):
    c = np.cumsum(np.pad(L, ((0, 0), (n // 2 + 1, n // 2)), "edge"), 1)
    return (c[:, n:] - c[:, :-n]) / n


def _band(f, L, T):
    """a filter over rows of L places as one matrix, its answer at each of the T middle ones a column"""
    a, j = (L - T) // 2 + F0, np.arange(T)
    M = np.zeros((L, T), np.float32)
    for i in range(len(f)):
        M[a + i + j, j] = f[i]
    return M


def _fir(Y, M):
    """each row filtered about each of the T middle places: [row, place]"""
    return np.matmul(Y.astype(np.float32), M)


@dataclass
class Partials:
    """the partials read for a note, a row each: its own, the control keys' and those of the note it takes over from"""
    others: np.ndarray     # the other notes about it, by row of the labels
    shared: np.ndarray     # by partial and other note, whether that note's partials lie on it in the window it is read in
    who: np.ndarray        # 0 its own, 1 and on a control key's, -1 the note's before it
    hz: np.ndarray
    window: np.ndarray     # which of WIN: the shortest that keeps it from the most of the others


@dataclass
class Heard:
    """what a note's partials say at each place, by the filters: rows of the own, the control's and the note's before it"""
    others: np.ndarray
    shared: np.ndarray
    own: np.ndarray        # which of the partials, and so of the rows of `shared` and `weight`
    ctl: np.ndarray
    prev: np.ndarray
    weight: np.ndarray     # how much each partial counts, by how far it rises from the floor and lies under the loudest
    prev_weight: np.ndarray | None  # those of the note before, nothing where it is too soft to tell
    of_own: np.ndarray
    of_ctl: np.ndarray | None
    of_prev: np.ndarray | None
    ctl_as_own: np.ndarray | None  # the control's partials through the own ones' filters: what a key nobody plays says of itself
    own_over: np.ndarray | None = None  # how far each stands over the spectrum beside it, at each place
    ctl_over: np.ndarray | None = None


class Reading:
    """what the sound says about each note, read once (levels of its own partials, the control's and those of the note
    before it), and weighed as often as the others' places are known better (weigh)"""

    def __init__(self, x, N, fam, center, tune=0.0, nums=None, wide=False, only=None, S=REACH, chunk=1600, half=None):
        """center: the place each note is read about, s; nums: the filters; wide: the shared lag's reach read too (rigid);
        only: the notes read; half: a note read by its first, third, fifth ... partials alone (0) or by the others (1), so
        that what one half places can be asked of the other"""
        n = len(N)
        self.N, self.fam, self.center, self.tune, self.half, self.S, self.T = N, fam, center.copy(), tune, half, S, 2 * S + 1
        self.long = np.maximum(N[:, 2] - N[:, 1], .03)
        self.key, self.line = N[:, 3].astype(int), N[:, 0].astype(int)
        self.again, self.before = struck_again(N, center), before(N, fam, center)
        self.heard, self.combs = [None] * n, {}
        self.order = np.argsort(center, kind="stable")
        self.sorted, self.end = self.center[self.order], self.center + self.long
        self.longest = float(self.long.max()) if n else 0
        self.pad = (self.T + 20) * HF / 2 + .02            # s about a note in which another's sound can hide its own
        if wide:
            self.rigid = np.zeros((n, 2 * WIDE + 1), np.float32)
        far = (WIDE if wide else S) + EDGE
        kinds = {(a, b): p for a, d in nums.items() for b, p in d.items()}
        spans = {reach: {q: self._filters(p, reach) for q, p in kinds.items()} for reach in ((WIDE, S) if wide else (S,))}
        ask = self.order if only is None else self.order[only[self.order]]
        u = np.round(center / HF).astype(int)
        i = 0
        while i < len(ask):                                # a stretch of the recording at a time
            j = i + 1
            while j < len(ask) and u[ask[j]] - u[ask[i]] + 2 * far + 1 < chunk:
                j += 1
            self._stretch(x, ask[i:j], u, far, spans, wide)
            i = j

    @staticmethod
    def _filters(p, reach):
        """a kind's filters over the places within reach, as matrices, and its constant"""
        return [_band(BASIS.T @ p[NB * i:NB * (i + 1)], 2 * (reach + EDGE) + 1, 2 * reach + 1) for i in range(STREAMS)] + [p[-1]]

    def _comb(self, k, l):
        if (k, l) not in self.combs:
            self.combs[k, l] = comb(k, self.fam[l], self.tune)
        return self.combs[k, l]

    def _partials(self, i):
        """what is read for note i: a partial in the shortest window that keeps it from every other labeled note's, or the
        one that keeps it from the most; a control's or the note's before it that lies on one of its own is not read"""
        t, k, l = self.center[i], self.key[i], self.line[i]
        a, b = np.searchsorted(self.sorted, (t - self.longest - self.pad, t + self.pad))
        q = self.order[a:b]
        q = q[(self.end[q] > t - self.pad) & (q != i)]
        others = q[self.key[q] != k]
        whole = self._comb(k, l)
        whole = whole[whole < FMAX]
        own = whole if self.half is None else whole[self.half::2]
        prev = self.before[i]
        taken = {r + d for r in set(self.key[q].tolist()) | {k} for d in BAD}
        control = [k + d for d in TRY if k + d not in taken and 21 <= k + d <= 108][:NC]
        last = [self._comb(self.key[prev], l)] if prev >= 0 else []
        hz = np.concatenate([own] + [self._comb(r, l) for r in control] + last)
        who = np.concatenate([np.zeros(len(own), int), np.repeat(np.arange(1, len(control) + 1), H), np.full(H * len(last), -1)])
        hz, who = hz[hz < FMAX], who[hz < FMAX]
        apart = np.maximum(.026 * hz[:, None], SEP[None])  # Hz each needs in each window
        if len(others):
            G = np.stack([self._comb(self.key[r], self.line[r])[:HO] for r in others])
            nearest = np.abs(hz[:, None, None] - G[None]).min(2)
        else:
            nearest = np.zeros((len(hz), 0))
        shared = nearest[:, :, None] < apart[:, None, :]
        mine = np.abs(hz[:, None] - whole[None]).min(1)[:, None] < apart
        if prev >= 0:
            shared[np.ix_(who == -1, others == prev)] = False  # the note before is read for itself
        count = shared.sum(1) + 99 * (mine & (who != 0)[:, None])
        window = count.argmin(1)
        ok = count[np.arange(len(hz)), window] < 99
        hz, who, window = hz[ok], who[ok], window[ok]
        return Partials(others, shared[ok][np.arange(len(hz)), :, window], who, hz, window)

    def _stretch(self, x, idx, u, far, spans, wide):
        """the notes idx, whose places lie near each other, read from one run of windows"""
        base = u[idx[0]] - far
        Q = _cumul(x, base, u[idx[-1]] + far + 1)
        read = [self._partials(i) for i in idx]
        hz = np.concatenate([p.hz for p in read])
        rows = np.concatenate([np.full(len(p.hz), u[i] - base) for i, p in zip(idx, read)])
        level, over = _levels(Q, np.concatenate([p.window for p in read]), hz, rows, far)
        edges = np.cumsum([0] + [len(p.hz) for p in read])
        for reach in ((WIDE, self.S) if wide else (self.S,)):
            h = far - reach - EDGE
            L, C = level[:, h:level.shape[1] - h], over[:, h:over.shape[1] - h]
            top, low = _smooth(L)[:, 6:-6].max(1), np.percentile(L[:, ::2], 10, axis=1)
            for i, p, a, b in zip(idx, read, edges, edges[1:]):
                kind = "soft" if self.fam[self.line[i]] in SOFT else "hard", "again" if self.again[i] else "fresh"
                got = self._hear(p, L[a:b], C[a:b], np.log(hz[a:b]), top[a:b], low[a:b], spans[reach][kind])
                if got is None:
                    continue
                if wide and reach == WIDE:               # every note taken to move with this one: it hides what it hides everywhere
                    self.rigid[i] = self._join(got, self._veil(i, got, None, 0., np.zeros(1)))[0]
                    continue
                for y in ("of_own", "of_ctl", "of_prev", "ctl_as_own"):
                    if getattr(got, y) is not None:
                        setattr(got, y, getattr(got, y).astype(np.float16))
                got.own_over = C[a:b][got.own][:, EDGE:-EDGE].astype(np.float16)
                got.ctl_over = C[a:b][got.ctl][:, EDGE:-EDGE].astype(np.float16)
                self.heard[i] = got

    def _hear(self, p, L, C, logf, top, low, F):
        """a note's levels L and how far they stand out C, a partial a row, through the filters F of its kind; nothing where
        its own partials hardly rise from the floor"""
        own, ctl, prev = np.flatnonzero(p.who == 0), np.flatnonzero(p.who > 0), np.flatnonzero(p.who == -1)
        if not len(own):
            return None
        t = top[own]
        w = np.clip((t - low[own] - 5) / 15, 0, 1) * np.clip((t - t.max() + 45) / 25, 0, 1) * np.clip((t + 85) / 15, 0, 1)
        if w.sum() < .05:
            return None
        ref = np.interp(logf, logf[own], t)[:, None]       # the control's are read against the own tops about them
        weight = np.interp(logf, logf[own], w) + (p.who != 0) * 1e-3
        over24 = lambda q: np.clip((L[q] - ref[q]) / 24 + 1, 0, 1.15)
        over8 = lambda q: np.clip((L[q] - ref[q]) / 8 + 1, 0, 1.3)
        as_own = lambda q: _fir(over24(q), F[0]) + _fir(over8(q), F[1]) + _fir(C[q], F[2]) + F[-1]
        got = Heard(p.others, p.shared, own, ctl, prev, weight, None, as_own(own), None, None, None)
        if len(ctl):
            got.of_ctl, got.ctl_as_own = _fir(over24(ctl), F[3]) + _fir(C[ctl], F[4]), as_own(ctl)
        if len(prev) and (t2 := top[prev]).max() > t.max() - 35:
            got.prev_weight = np.clip((t2 - low[prev] - 5) / 15, 0, 1) * np.clip((t2 - t2.max() + 40) / 25, 0, 1)
            got.of_prev = _fir(np.clip((L[prev] - t2[:, None]) / 24 + 1, 0, 1.15), F[5]) + _fir(C[prev], F[6])
        return got

    def _veil(self, i, r, others, wide, tau):
        """by partial and place, how freely it is heard: not at all about the start of a note that shares it, less while that
        note sounds"""
        if not len(r.others):
            return np.ones((len(r.shared), len(tau)), np.float32)
        at = (((self.center if others is None else others)[r.others] - self.center[i]) / HF)[:, None]
        end = at + ((self.long[r.others] + .08) / HF)[:, None]
        unsure = np.minimum(wide[r.others], 8.)[:, None] if np.ndim(wide) else wide
        free = np.where((tau > at) & (tau < end), .6, 1.) * np.clip((np.abs(tau - at) - 7 - unsure) / 5, 0, 1)
        return np.exp(r.shared.astype(np.float32) @ np.log(free + 1e-5).astype(np.float32))

    def _join(self, r, V):
        """a note's partials taken together under the veil V: the log chance at each place, and how much there was to read"""
        w = r.weight[r.own][:, None] * V[r.own]
        much = w.sum(0)
        E = (w * r.of_own).sum(0) / np.maximum(much, .05)
        if len(r.ctl):
            w = r.weight[r.ctl][:, None] * V[r.ctl]
            E = E + (w * r.of_ctl).sum(0) / np.maximum(w.sum(0), .05)
        if r.prev_weight is not None:
            w = r.prev_weight[:, None] * V[r.prev]
            q = w.sum(0)
            E = E + np.minimum(q, 1) * (w * r.of_prev).sum(0) / np.maximum(q, .05)
        return E * np.sqrt(np.clip(much, 0, 8) / 4), much

    def weigh(self, others=None, wide=0.):
        """the log chance that each note starts at each place about its center, how much there was to read there, and the same
        reading at the control's keys. others: where the other notes are taken to start; wide: how unsure that is, half
        frames a note"""
        tau = np.arange(-self.S, self.S + 1)
        E, M, C = (np.zeros((len(self.N), self.T), np.float32) for _ in range(3))
        for i, r in enumerate(self.heard):
            if r is None:
                continue
            V = self._veil(i, r, others, wide, tau)
            E[i], M[i] = self._join(r, V)
            if len(r.ctl):
                w = r.weight[r.ctl][:, None] * V[r.ctl]
                q = w.sum(0)
                C[i] = (w * r.ctl_as_own).sum(0) / np.maximum(q, .05) * np.sqrt(np.clip(q, 0, 8) / 4)
        return E, M, C


def stands(rd, j, others, wide, a=4, b=18):
    """how far (20 dB = 1) each note's own partials stand over the spectrum beside them from 23 to 105 ms after place j, and
    how far the control's do there: a key that sounds stands clear, one beside it that is only spilt into does not"""
    own, ctl = np.full(len(rd.N), np.nan), np.full(len(rd.N), np.nan)
    tau = np.arange(-rd.S, rd.S + 1)
    for i, r in enumerate(rd.heard):
        if r is None:
            continue
        w = slice(min(j[i] + a, rd.T - 2), min(j[i] + b, rd.T))
        V = rd._veil(i, r, others, wide, tau)[:, w]
        q = r.weight[r.own][:, None] * V[r.own]
        own[i] = (q * r.own_over[:, w]).sum() / max(q.sum(), 1e-3)
        if len(r.ctl):
            q = r.weight[r.ctl][:, None] * V[r.ctl]
            ctl[i] = (q * r.ctl_over[:, w]).sum() / max(q.sum(), 1e-3)
    return own, ctl


def _soft(E):
    """log chances as chances, each row's adding up to one"""
    P = np.exp(E - E.max(1, keepdims=True))
    return P / P.sum(1, keepdims=True)


def _near(P, r=3):
    """the chance within r half frames of each place"""
    return np.lib.stride_tricks.sliding_window_view(np.pad(P, ((0, 0), (r, r))), 2 * r + 1, axis=1).sum(2)


def lagpath(N, E, step=1.0, follow=.5, away=.02, slope=.45, jump=14.0):
    """the lag (half frames) all notes share, second by second, as a function of time, and what it is worth: of all paths the
    likeliest, where a note follows the shared lag half the time and may lie anywhere else; it may drift by up to 70 ms a
    second, and leaps only where that is worth much. E: log chances over WIDE, read with every note moved together"""
    S = (E.shape[1] - 1) // 2
    q = np.flatnonzero(E.max(1) - E.min(1) > 1.0)
    if len(q) < 12:
        return np.zeros_like, 0.0
    k = np.exp(-.5 * (np.arange(-6, 7) / 2.5) ** 2)
    k /= k.sum()
    P = np.apply_along_axis(lambda a: np.convolve(a, k, "same"), 1, _soft(E[q])) * E.shape[1]
    L, t = np.log(follow * P + 1 - follow), N[q, 1]
    T = np.arange(t.min(), t.max() + step, step)
    G = np.stack([(L * np.exp(-.5 * ((t - g) / 1.2) ** 2)[:, None]).sum(0) for g in T]) * step / (1.2 * np.sqrt(2 * np.pi))
    ps = np.arange(-S, S + 1)
    G = G - away * np.abs(ps)[None]
    D = np.abs(ps[:, None] - ps[None])
    cost = np.where(D <= 12 * step, slope * D, jump)
    V, back = G[0], []
    for g in G[1:]:
        z = V[:, None] - cost
        j = z.argmax(0)
        back.append(j)
        V = z[j, np.arange(len(ps))] + g
    path = [int(V.argmax())]
    for j in back[::-1]:
        path.append(int(j[path[-1]]))
    lags = (np.array(path[::-1]) - S).astype(float)
    return (lambda x: np.interp(x, T, lags)), float(V.max() - G[:, S].sum())


def chains(N, at, L, gap=8.0):
    """the chance of each place once notes of one key that may reach each other keep the order of their labels, gap half
    frames apart, or six tenths of their labels' distance where that is less; two of one key written together (two players
    in unison) may fall together. at: each note's center, half frames; L: the log chances"""
    P = np.zeros_like(L)
    T = L.shape[1]
    S = (T - 1) // 2
    ps = np.arange(-S, S + 1)
    for k in np.unique(N[:, 3]):
        c = np.flatnonzero(N[:, 3] == k)
        c = c[np.argsort(at[c], kind="stable")]
        i = 0
        while i < len(c):
            j = i
            while j + 1 < len(c) and at[c[j + 1]] - at[c[j]] < 2 * S + gap:
                j += 1
            m = c[i:j + 1]
            i = j + 1
            if len(m) == 1:
                P[m] = _soft(L[m])
                continue
            fore, may = [L[m[0]] - L[m[0]].max()], []      # forward through the run, then back
            for a, b in zip(m, m[1:]):
                d = at[b] - at[a]
                may.append(ps[None, :] + d - ps[:, None] >= (0. if d < 3 else min(gap, .6 * d)))
                f = np.log(np.exp(fore[-1]) @ may[-1] + 1e-30) + L[b]
                fore.append(f - f.max())
            back = np.zeros(T)
            for r in range(len(m) - 1, -1, -1):
                p = fore[r] + back
                p = np.exp(p - p.max())
                P[m[r]] = p / p.sum()
                if r:
                    g = L[m[r]] + back
                    back = np.log(may[r - 1] @ np.exp(g - g.max()) + 1e-30)
                    back -= back.max()
    return P


def stray(P, lines, use, prior, own=20.0, tail=.03):
    """how far from its lag a note of this recording lies, and of each of its lines, learned from where the notes that speak
    lie: a curve over the places, a line"""
    k = np.exp(-.5 * (np.arange(-4, 5) / 1.5) ** 2)
    k /= k.sum()
    smooth = lambda a: np.convolve(np.pad(a, 4, "edge"), k, "valid")
    T = P.shape[1]
    every = smooth(P[use].sum(0)) + 6 * prior
    every /= every.sum()
    every = (1 - tail) * every + tail / T
    out = {}
    for l in np.unique(lines):
        a = smooth(P[use & (lines == l)].sum(0)) + own * every
        a /= a.sum()
        out[l] = (1 - tail) * a + tail / T
    return out


def together(at, P, lines, S, mates, near, across=True):
    """notes that start together speak for each other: the log of one plus how surely another note starts at each place; more
    for one written at the same moment"""
    K, out, T = _near(P, 2), np.zeros_like(P), P.shape[1]
    order = np.argsort(at, kind="stable")
    A = at[order]
    for i in order:
        a, b = np.searchsorted(A, (at[i] - S * 1.2, at[i] + S * 1.2))
        q = order[a:b]
        q = q[q != i]
        if not across:
            q = q[lines[q] == lines[i]]
        if not len(q):
            continue
        add = np.zeros(T)
        for j, d, same in zip(q, np.round(at[q] - at[i]).astype(int), np.abs(at[q] - at[i]) <= 2.2):
            lo, hi = max(0, d), min(T, T + d)
            if hi > lo:
                add[lo:hi] += (mates if same else near) * K[j, lo - d:hi - d]
        out[i] = np.log1p(np.minimum(add, 2.5 * max(mates, near)))
    return out


def ownway(d, sure, lines, fam, shrink=6.0):
    """by note, how far its line marks its starts from where the sound rises (half frames): the middle of what its surely
    placed notes say, drawn towards nothing where they are few; nothing where it is more than WAY, since that is a lag to
    mend and no way of marking"""
    out = np.zeros(len(d))
    for l in np.unique(lines):
        s = (lines == l) & sure & (np.abs(d) <= 16)
        if s.sum() >= 6:
            m = np.median(d[s]) * s.sum() / (s.sum() + shrink)
            if abs(m) <= WAY.get(fam[l], WAY_ELSE):
                out[lines == l] = m
    return out


@dataclass
class Placed:
    start: np.ndarray      # s, the place given, or the label where nothing is given
    how: np.ndarray        # "moved", "kept" (its sound agrees with the label), "left" (cannot be told)
    chance: np.ndarray     # that the start lies about the place it reads best (NEAR)
    best: np.ndarray       # that place, s
    lag: np.ndarray        # the shared lag at the note, s
    own: np.ndarray        # log chance of its own key's sound at that place over that at the label
    control: np.ndarray    # the control's highest within 12 ms of that place
    says: np.ndarray       # its own key's sound alone, told nothing of where starts lie: the log chance of that place over any other
    label: np.ndarray      # the same of the label's place
    why: np.ndarray        # for "left": what was missing
    way: np.ndarray        # s, how far its line marks its starts before (+) the sound rises; taken off the place
    tune: float            # cents
    in29: np.ndarray       # the chance that the label, its line's own way taken off, lies within 29 ms of the note's start,
    in58: np.ndarray       # and within 58: over many notes, how many labels are in place
    free: np.ndarray       # s, where its own sound puts it told nothing of where starts lie, nor of other notes but its key's order
    freely: np.ndarray     # the chance about that place
    stand: np.ndarray      # how far its own partials stand over what lies beside them, 23 to 105 ms after the place, in 20 dB
    stand_control: np.ndarray  # and the control's
    firm: np.ndarray       # moved by the second look, or held to its place by it against the order of its line


def numbers(path=HERE + "starts.json", loud=None):
    """the filters, their log chances taken LOUD times (1.4 finds a little more and spoils twice as much)"""
    with open(path) as f:
        filters = json.load(f)["filters"]
    k = LOUD if loud is None else loud
    return {a: {b: k * np.array(v, np.float32) for b, v in c.items()} for a, c in filters.items()}


def place(x, N, fam, num=None, rounds=2, across=True, follow=True, tail=TAIL, sure=None, dead=DEAD, own=OWN, control=CONTROL, says=SAYS,
          heard=HEARD, stand=STAND, way=True, tune=None, half=None, mates=MATES, near=NEARBY, look=True):
    """each note's start on its sound, a Placed. x: the recording, one channel at SR; N: a row a note (line, start s, end s,
    key, velocity); fam: a name a line (piano, guitar, bass, strings, winds, voice, ...). across: notes of different lines
    speak for each other where they start together; follow: a lag all share is looked for; look: the second look"""
    num = num or numbers()
    n, t0, lines = len(N), N[:, 1].copy(), N[:, 0].astype(int)
    kind = np.array(["soft" if fam[l] in SOFT else "hard" for l in lines])
    tune = tuning(x, N, fam) if tune is None else tune
    S, T = REACH, 2 * REACH + 1
    ps, i = np.arange(-S, S + 1), np.arange(n)
    about = lambda P: np.where((kind == "soft")[:, None], _near(P, NEAR["soft"]), _near(P, NEAR["hard"]))
    highest = lambda A, q, r: np.stack([A[i, np.clip(q + v, 0, T - 1)] for v in range(-r, r + 1)]).max(0)

    # the lag all share: what it moves is read again about where it puts it
    rd = Reading(x, N, fam, t0, tune=tune, nums=num, wide=follow, half=half)
    lag = np.zeros(n)
    if follow:
        path, gain = lagpath(N, rd.rigid)
        lag = path(t0)
        if gain < 12 or np.abs(lag).max() < 3:             # the labels lie in place as a whole
            lag[:] = 0
        moves = np.abs(lag) >= .5
        if moves.any():
            again = Reading(x, N, fam, t0 + lag * HF, tune=tune, nums=num, half=half, only=moves)
            rd.center = again.center
            for q in np.flatnonzero(moves):
                rd.heard[q] = again.heard[q]
    c = t0 + lag * HF
    at = c / HF

    # each place's chance: the sound's word, how far this recording's notes stray, the notes that start together
    prior = .75 * np.exp(-np.abs(ps) / 8.) / np.exp(-np.abs(ps) / 8.).sum() + .25 / T
    others, wide = c.copy(), np.full(n, 4.)
    for _ in range(rounds):
        E, M, C = rd.weigh(others, wide)
        use = E.max(1) - E.min(1) > 1.5
        strays, mated = {l: prior for l in np.unique(lines)}, np.zeros_like(E)
        for _ in range(4):
            P = chains(N, at, E + np.log(np.stack([strays[l] for l in lines])) + mated)
            mated = together(at, P, lines, S, mates, near, across=across)
            if use.sum() >= 10:
                strays = stray(P, lines, use, prior, tail=tail)
        W = about(P)
        j = W.argmax(1)
        mass = W[i, j]
        others = c + np.where(mass > .5, ps[j], 0) * HF
        wide = np.where(mass > .8, 0., np.where(mass > .5, 2., 5.))

    # the place it reads best, between two half frames, its line's own way taken off
    win = np.stack([np.clip(j + d, 0, T - 1) for d in (-1, 0, 1)])
    j = win[P[i, win].argmax(0), i]
    a, b, d = (P[i, np.clip(j + q, 0, T - 1)] for q in (-1, 0, 1))
    best = c + ps[j] * HF + np.clip(.5 * (a - d) / np.minimum(a - 2 * b + d, -1e-9), -.5, .5) * HF
    sure = sure or (SURE_ALONE if len(np.unique(lines)) == 1 else SURE)
    bar = np.array([sure[k] for k in kind])
    read = M.max(1) > .3
    speaks = read & (mass >= bar)
    w = ownway((best - c) / HF, speaks & (mass >= .7), lines, fam) if way else np.zeros(n)
    best = best - w * HF

    # what its own key's sound says there and at the label, and what the control finds
    here = np.clip(np.round((t0 - c) / HF).astype(int) + S, 0, T - 1)
    at_label = np.where(np.abs((t0 - c) / HF) <= S, highest(E, here, 1), E.min(1))
    at_best, at_control = highest(E, j, 1), highest(C, j, 2)
    mean = E.max(1) + np.log(np.exp(E - E.max(1, keepdims=True)).mean(1))
    st, sc = stands(rd, j, others, wide)
    clear = np.nan_to_num(st, nan=-9) - np.nan_to_num(sc, nan=9) >= stand
    far = np.abs(best - t0) / HF > dead
    ok = speaks & clear & (at_best - at_label >= own) & (at_best - mean >= says) & (at_control <= control)

    # moved, kept or left, and why; then the second look, and the order of notes
    how = np.where(speaks & ~far & clear & (at_label - mean >= heard), "kept", np.where(ok & far, "moved", "left")).astype(object)
    why = np.where(~clear | far & (at_control > control), "no clearer than the control", "its own key does not say it")
    why = np.where(~read, "nothing to read", np.where(mass < bar, "unsure", why))
    why = np.where(how != "left", "", why).astype(object)
    PF = about(chains(N, at, E))
    jf = PF.argmax(1)
    free, freely = c + ps[jf] * HF - w * HF, PF[i, jf]
    firm = np.zeros(n, bool)
    if look:
        firm = second(at_best - mean, at_label - mean, best, free, freely, mass, t0, clear & read, at_control, control)
    how, why = np.where(firm, "moved", how).astype(object), np.where(firm, "", why).astype(object)
    passes = (how == "moved") & ~orderly(t0, np.maximum(best, 0), how == "moved", N[:, 3], lines, firm)
    how, why = np.where(passes, "left", how).astype(object), np.where(passes, "would pass its neighbor", why).astype(object)
    spot = np.round((t0 - c) / HF + w).astype(int) + S
    in29, in58 = (np.array([P[k, max(int(v) - h, 0):max(int(v) + h + 1, 0)].sum() for k, v in enumerate(spot)]) for h in (5, 10))
    return Placed(np.where(how == "moved", np.maximum(best, 0), t0), how, mass, best, lag * HF, at_best - at_label, at_control,
                  at_best - mean, at_label - mean, why, w * HF, tune, in29, in58, free, freely, st, sc, firm & (how == "moved"))


def second(says, label_says, best, free, freely, chance, label, clear, control, most=CONTROL):
    """the second look: notes whose own sound denies their label and points to one other place, read with the others' help
    and without. Far strays are rare, so the first look takes the chance of one to be low even where its sound is plain"""
    least, denies, near, alone, helped, off = SECOND       # log chances, half frames, two chances, half frames
    return ((says >= least) & (label_says <= denies) & (np.abs(best - free) <= near * HF) & (freely >= alone) & (chance >= helped)
            & (np.abs(best - label) >= off * HF) & clear & (control <= most))


def orderly(label, start, moved, key, line, firm=None):
    """which moved notes keep their place: one that would come under 46 ms (or six tenths of the labels' distance) to another
    strike of its key, or change places with its neighbor in the line, does not. firm: notes whose own sound denies their
    label (second), which may pass a neighbor, whose label or theirs was in the wrong order, but never a strike of their key"""
    ok = moved.copy()
    firm = np.zeros(len(ok), bool) if firm is None else firm
    for _ in range(len(ok) + 1):                           # a note put back may stand in another's way: until nothing does
        s, bad = np.where(ok, start, label), np.zeros(len(ok), bool)
        for l in np.unique(line):
            i = np.flatnonzero(line == l)
            i = i[np.argsort(label[i], kind="stable")]
            for j, same in [(i, False)] + [(i[key[i] == k], True) for k in np.unique(key[i])]:
                d, e = np.diff(label[j]), np.diff(s[j])
                if same:
                    q = np.flatnonzero((d > .03) & (e < np.minimum(.046, .6 * d)) | (d >= .012) & (e < .012))
                else:
                    q = np.flatnonzero((d > .02) & (e < 0) & ~(firm[j[:-1]] | firm[j[1:]]))
                bad[j[q]] = bad[j[q + 1]] = True
        if not (bad & ok).any():
            break
        ok &= ~bad
    return ok


def ends(start, N, fam=None, least=.05, tied=.1):
    """the ends that go with new starts. Where a start was moved to within `least` of its note's end or past it, that note
    keeps its length. Of a bowed, blown or sung line (fam: a name a line) a note written to last until the next one begins,
    within `tied`, still does: its end goes with that note's start. Every other end is as written"""
    long, end = np.maximum(N[:, 2] - N[:, 1], .012), N[:, 2].copy()
    for l in np.unique(N[:, 0]) if fam is not None else ():
        if fam[int(l)] not in SOFT:
            continue
        q = np.flatnonzero(N[:, 0] == l)
        q = q[np.argsort(N[q, 1], kind="stable")]
        s = N[q, 1]
        after = np.searchsorted(s, s + .03, "right")
        ok = after < len(q)
        a, b = q[ok], q[after[ok]]
        go = (np.abs(N[a, 2] - N[b, 1]) <= tied) & (start[b] != N[b, 1])
        a, b = a[go], b[go]
        end[a] = np.maximum(N[a, 2] + start[b] - N[b, 1], start[a] + np.minimum(least, long[a]))
    return np.where((start != N[:, 1]) & (end - start < np.minimum(least, long)), start + long, end)
