"""The rip's models as PyTorch builds them, the twin of lixenwraith/audio/ripmodels and lixenwraith/transformer: the
frame model, FrameModel, convolutions over the frames as an image, a linear input, pre-norm attention blocks with ALiBi
biases over a window of frames, a convolution after it if asked, exact GELU feed-forwards or GeGLU, a final norm and
one output layer whose slices are the heads; the notes model, PitchNet, below; band_frames(), audio's BandFrames; and
export(), the weight file lixenwraith/transformer loads, its tensor names and order."""
from __future__ import annotations

import functools
import math
import struct
from dataclasses import asdict, dataclass, field, replace

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# the frames the models hear, lixenwraith/audio's band frames (BandFrames) of the layout RipLayout names, which a
# corpus manifest, a checkpoint and a weight file state: BANDS bands three a semitone, band k at MIDI BAND_LOWEST + k/3,
# a stored frame the fine plane's then the sharp plane's
LAYOUT, LAYOUT_NAME = 1, "315 bands three a semitone from G#0, a fine plane and a sharp one"
BANDS, BAND_LOWEST = 315, 20
VALUES = 2 * BANDS
INPUTS = BANDS + 1  # a plane of the models' input: its bands over the plane's level, and the level
LOW, PITCHES = 21, 88  # the pitches the models tell apart, the piano's keys from A0 (audio's RipPiano)
DRUMS = 3
WAVES = 5
VOICE_GENES = 32
FAMILIES = ("piano", "guitar", "voice", "bass", "strings", "winds", "synth", "drums", "unknown")  # RipFamilies, in its order
NAMES = len(FAMILIES) - 1  # the families a note may be named: unknown is the absence of a name, the last

# a recorded kit's pieces the frame model names beside its three lines, a head each, by E-GMD's General MIDI keys, any
# other key, a cross-stick's too, none: three, as six heads told theirs apart less on E-GMD's test takes (named right, F1)
# six: openhat 0.183 0.307 (the closed hat's on 66% of its frames), crash 0.250 0.392, crossstick 0.204 0.340 (snare's line)
# three: tom 0.699 0.798, hat 0.822 0.809, cymbal 0.729 0.788
PIECES = {"tom": (48, 50, 45, 47, 43, 58), "hat": (42, 22, 44, 46, 26), "cymbal": (51, 59, 53, 49, 55, 57, 52)}
# the cymbals told apart beside their piece's head, a head each: a crash, which rings, a ride, and the ride's bell, so a
# cymbal's key names its piece and which it is
CYMBALS = {"crash": (49, 55, 57, 52), "ride": (51, 59), "bell": (53,)}
# a clap, a piece apart: struck beside a snare's place and no other drum's sound, so its key asks a head of its own
CLAPS = {"clap": (39,)}
KIT = (*PIECES, *CYMBALS, *CLAPS)  # the heads a recorded hit's key is asked of, a window's pieces' columns in this order

# the frame model's heads, each added after the last; struck says that something of no pitch was struck, of a line or of
# none, struckvel how hard, a head of PIECES that its piece was, one of CYMBALS which cymbal and CLAPS' that it was a clap
HEADS = [("onset", 1), ("drums", DRUMS), ("pitch", PITCHES), ("voicing", 1), ("wave", WAVES), ("voice", VOICE_GENES), ("strike", PITCHES),
         ("release", PITCHES), ("velocity", PITCHES), ("family", len(FAMILIES)), ("beat", 1), ("downbeat", 1), ("struck", 1), ("struckvel", 1)] + \
    [(k, 1) for k in KIT]


def refused(what: str, layout) -> str:
    """why frames or weights of another layout, or of none, are refused, by this one's name"""
    of = "no frame layout" if layout is None else f"frame layout {layout:g}"
    return f"{what} states {of}, and these models hear layout {LAYOUT} ({LAYOUT_NAME})"


# audio's rip rate, hop and window, its levels of the rate halved and the band whose bins fall three a semitone at
# level 0 (ripBandLevels, ripLevelBand), a level's transform twice its window, and Resample's low-pass taps
RATE, HOP, N = 22050, 256, 2048
LEVELS, LEVEL_BAND, PAD, TAPS = 6, 158, 2, 31
AHEAD = ((N // 2 + TAPS // 2) << (LEVELS - 1)) - TAPS // 2  # the samples past a frame's center its longest window reads, RipBandsAhead


def band_hz(k):
    """the frequency of band k, a fraction between bands"""
    return 440 * 2 ** ((BAND_LOWEST + np.asarray(k, np.float64) / 3 - 69) / 12)


def band_level(k: int) -> int:
    """the level the fine plane hears band k at: each level down serves the 36 bands under the one above"""
    return min(max((LEVEL_BAND - k + 35) // 36, 0), LEVELS - 1)


def _hann() -> np.ndarray:
    return 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(N) / N)


def _power(x: np.ndarray) -> np.ndarray:
    """the power spectrum of windows, a row each, through a transform PAD times their length"""
    X = np.fft.rfft(x, N * PAD)
    return X.real ** 2 + X.imag ** 2


@functools.cache
def _bands() -> tuple:
    """each band of the fine plane then the sharp one, as (level, first bin, weights): a triangle from the band
    under to the band over, a bin either side at least, scaled so a unit cosine at its center reads one"""
    out = []
    for k, level in [(k, band_level(k)) for k in range(BANDS)] + [(k, 0) for k in range(BANDS)]:
        rate = RATE / (1 << level)
        bin, c = rate / (N * PAD), float(band_hz(k))
        lo, hi = max(c - float(band_hz(k - 1)), bin), max(float(band_hz(k + 1)) - c, bin)
        first = math.ceil((c - lo) / bin)
        f = np.arange(first, min(int((c + hi) / bin), N * PAD // 2) + 1) * bin
        w = np.where(f <= c, (f - c + lo) / lo, (c + hi - f) / hi)
        unit = _power(np.cos(2 * np.pi * c * (np.arange(N) - N // 2) / rate) * _hann())
        out.append((level, first, w / (w @ unit[first:first + len(w)])))
    return tuple(out)


def _halve(x: np.ndarray) -> np.ndarray:
    """x through Resample's low-pass at half its rate, every other sample, as audio's resampler gives it of a whole
    recording: each tap within the recording, the sum over all of them"""
    t = np.arange(TAPS)
    cutoff, w = 0.225, 0.5 - 0.5 * np.cos(2 * np.pi * t / (TAPS - 1))
    with np.errstate(invalid="ignore", divide="ignore"):
        h = np.where(t == TAPS // 2, 2 * cutoff * w, np.sin(2 * np.pi * cutoff * (t - TAPS // 2)) / (np.pi * (t - TAPS // 2)) * w)
    padded, acc, total = np.concatenate([np.zeros(TAPS // 2), x, np.zeros(TAPS // 2)]), np.zeros(len(x)), 0.0
    for k, c in enumerate(h):  # in audio's order, so the samples are its own
        acc += c * padded[k:k + len(x)]
        total += c
    return (acc / total)[:2 * (len(x) // 2):2]


def band_energy(x: np.ndarray) -> np.ndarray:
    """BandStream's energies of a recording at RATE, a row a frame on the rip's grid, frame t centered on sample
    t*HOP: each band under its weights, the fine plane's at its level and the sharp plane's at level 0"""
    levels, bands, hann = [np.asarray(x, np.float64)], _bands(), _hann()
    for _ in range(1, LEVELS):
        levels.append(_halve(levels[-1]))
    frames, size = -(-len(x) // HOP), N * PAD // 2 + 1
    out = np.zeros((frames, VALUES))
    for j, y in enumerate(levels):
        at = [i for i, (level, _, _) in enumerate(bands) if level == j]
        weights = np.zeros((len(at), size))
        for row, i in enumerate(at):
            _, first, w = bands[i]
            weights[row, first:first + len(w)] = w
        padded = np.concatenate([np.zeros(N), y, np.zeros(N)])  # a window past either end reads silence
        for t in range(0, frames, 512):
            starts = (np.arange(t, min(t + 512, frames)) * HOP >> j) - N // 2 + N
            out[t:t + len(starts), at] = _power(padded[starts[:, None] + np.arange(N)] * hann) @ weights.T
    return out


def band_frames(x: np.ndarray) -> np.ndarray:
    """audio's BandFrames of a recording at RATE: each band's energy as log1p of a hundred times it, the recording's
    peak at one"""
    peak = float(np.abs(x).max()) if len(x) else 0.0
    return np.log1p(100 * band_energy(x) / (peak * peak or 1.0)).astype(np.float32)


def sine_response(hz: float) -> np.ndarray:
    """the energy each band of both planes reads of a steady unit cosine at hz, one at a band's center"""
    bands, power, out = _bands(), {}, np.zeros(VALUES)
    for i, (level, first, w) in enumerate(bands):
        if level not in power:
            power[level] = _power(np.cos(2 * np.pi * hz * (np.arange(N) - N // 2) / (RATE / (1 << level))) * _hann())
        out[i] = w @ power[level][first:first + len(w)]
    return out


@functools.cache
def sharp_counts() -> np.ndarray:
    """how many times the sharp plane's bands, summed, count a steady cosine at each band's center: about twenty at
    A0, where their triangles share bins, near one at the top"""
    return np.array([sine_response(float(band_hz(k)))[BANDS:].sum() for k in range(BANDS)])


# the energy 80 dB under a full-scale sine's, where the model's logarithm floors
FLOOR = 1e-8

# PCEN, as lixenwraith/audio/ripmodels' constants
FRAME_SEC = HOP / RATE
PCEN_TIME, PCEN_GAIN, PCEN_BIAS, PCEN_POWER, PCEN_EPS = 0.4, 0.98, 2.0, 0.5, 1e-6


# Harmonic input: each of the four planes a channel for each harmonic, the bands shifted so a pitch's harmonics lie at
# its own bin, bin k band k, from the semitone under A0 to the one over C8, zero past the bands
HARMONICS = (0.5, 1, 2, 3, 4, 5, 6, 7)
STACK_PLANES = 4
STACK_CHANNELS = STACK_PLANES * len(HARMONICS)
STACK_SHIFTS = tuple(round(36 * math.log2(h)) for h in HARMONICS)
STACK_BINS = 3 * (PITCHES + 2)  # three a semitone, a cell either side of the pitches


FEW = 16  # frames features takes at a time, so that their energies stay in a core's cache


def features(frames: np.ndarray, planes: int = 2) -> np.ndarray:
    """The models' input from band frames as the corpus stores them, log1p(100 e): for the fine plane and then the
    sharp one, each band's energy in dB over FLOOR less the plane's mean, and the mean, over 80 dB, so the bands are
    level-free and a plane's loudness is one input; with four planes, each band's PCEN and their mean, the fine
    plane's and then the sharp one's; as lixenwraith/audio/ripmodels' features computes them"""
    out = np.empty((len(frames), planes * (BANDS + 1)), np.float32)

    def lay(rows: slice, i: int, plane: np.ndarray, level: np.ndarray) -> None:
        """a plane's bands and its level as the i-th plane of the rows"""
        out[rows, i * (BANDS + 1):i * (BANDS + 1) + BANDS] = plane
        out[rows, i * (BANDS + 1) + BANDS] = level[:, 0]
    for a in range(0, len(frames), FEW):
        rows = slice(a, a + FEW)
        db = np.expm1(frames[rows].astype(np.float64)) / 100
        db = 10 * np.log10(db + FLOOR)
        for i in range(2):
            plane = db[:, i * BANDS:(i + 1) * BANDS]
            level = plane.mean(axis=-1, keepdims=True)
            lay(rows, i, (plane - level) / 80, (level + 80) / 80)
    if planes == 4:
        e = np.expm1(frames.astype(np.float64)) / 100
        smooth = 1 - math.exp(-FRAME_SEC / PCEN_TIME)
        # a[t] = (1 - s) a[t-1] + s e[t] from a[0] = e[0], as one running sum over growing weights
        grow = (1 - smooth) ** -np.arange(len(e), dtype=np.float64)
        run = e * grow[:, None]
        run[0] = e[0] / smooth
        avg = smooth * np.cumsum(run, axis=0) / grow[:, None]
        p = (e / (PCEN_EPS + avg) ** PCEN_GAIN + PCEN_BIAS) ** PCEN_POWER - PCEN_BIAS ** PCEN_POWER
        for i in range(2):
            plane = p[:, i * BANDS:(i + 1) * BANDS]
            lay(slice(None), 2 + i, plane, plane.mean(axis=-1, keepdims=True))
    return out


@dataclass
class Config:
    inputs: int = INPUTS
    channels: int = 2  # of inputs each, a frame laying them end to end: a frame model's planes, two or four
    # (channels, frames, features, pool) each: a kernel centered on each frame
    # and feature, GELU, then the features max-pooled; none feeds the frames on
    convs: list = field(default_factory=list)
    dim: int = 256
    heads: int = 8
    layers: int = 4
    ffn: int = 1024
    window: int = 64
    kernel: int = 0  # the odd frames of a Conformer's convolution in each block after its attention, none for none
    gate: str = ""  # the feed-forward's gate, one of GATES
    # (layers, heads) each: a stack of its own over the shared input computing
    # the next heads; none is one stack of `layers` computing all of them
    towers: list = field(default_factory=list)
    outputs: list = field(default_factory=lambda: list(HEADS))
    # the frames apart of each convolution over the cells after the near ones, PitchNet's alone
    dilations: tuple = (3, 9, 27)
    cell: int = 128  # PitchNet's channels at each cell, its width
    reduce: int = 16  # PitchNet's channels after its 1x1 over the stack's, and
    wide: int = 32  # those of its convolution over thirteen semitones

    @property
    def pitches(self) -> int:
        return dict(self.outputs)["pitch"]

    @property
    def features(self) -> int:
        """what the input layer takes a frame as"""
        n, ch = self.inputs, self.channels
        for out, _, _, pool in self.convs:
            n, ch = n // pool, out
        return n * ch

    @property
    def out_size(self) -> int:
        return sum(n for _, n in self.outputs)

    def slice(self, name: str) -> slice:
        at = 0
        for h, n in self.outputs:
            if h == name:
                return slice(at, at + n)
            at += n
        raise KeyError(name)


# PitchNet's widths, which no frame model reads, at what they were before they were settings
WIDTHS = dict(dilations=(), cell=32, reduce=8, wide=16)


def shape(saved: dict) -> Config:
    """the Config a checkpoint recorded: a setting newer than the checkpoint takes the value it was built with"""
    return Config(**{**asdict(Config()), **WIDTHS, **saved})


class BlockConv(nn.Module):
    """a Conformer's convolution after a block's attention, lixenwraith/transformer's: a norm, a 1x1 to twice the width,
    its first half times the sigmoid of its second, a depthwise convolution over the frames, a norm over the width, the
    model's own, as no batch's figures may move with the kinds of sound a pass's batches hold, a swish and a 1x1"""

    def __init__(self, cfg: Config):
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.dim)
        self.up = nn.Linear(cfg.dim, 2 * cfg.dim)
        self.depth = nn.Conv1d(cfg.dim, cfg.dim, cfg.kernel, padding=cfg.kernel // 2, groups=cfg.dim)
        self.ln2 = nn.LayerNorm(cfg.dim)
        self.down = nn.Linear(cfg.dim, cfg.dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        g = F.glu(self.up(self.ln1(x)), -1)
        return self.down(F.silu(self.ln2(self.depth(g.transpose(1, 2)).transpose(1, 2))))


# the tensors a block's convolution adds after its attention's, in transformer's order
CONV_TENSORS = ("conv.ln1", "conv.up", "conv.depth", "conv.ln2", "conv.down")

# the feed-forward's gates by name, in lixenwraith/transformer's order (its Gate): none, the GELU of each of ff1's
# outputs; gelu, GeGLU, ff1 twice --ffn wide and its first half times the GELU of its second
GATES = {"": None, "gelu": F.gelu}


class Block(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        self.ln1 = nn.LayerNorm(cfg.dim)
        self.q = nn.Linear(cfg.dim, cfg.dim)
        self.k = nn.Linear(cfg.dim, cfg.dim)
        self.v = nn.Linear(cfg.dim, cfg.dim)
        self.o = nn.Linear(cfg.dim, cfg.dim)
        if cfg.kernel:
            self.conv = BlockConv(cfg)
        self.ln2 = nn.LayerNorm(cfg.dim)
        self.ff1 = nn.Linear(cfg.dim, (1 if GATES[cfg.gate] is None else 2) * cfg.ffn)
        self.ff2 = nn.Linear(cfg.ffn, cfg.dim)
        # head h leans on nearer frames by 2^(-8h/H) per frame of distance
        slopes = torch.tensor([2.0 ** (-8.0 * (h + 1) / cfg.heads) for h in range(cfg.heads)])
        self.register_buffer("slopes", slopes, persistent=False)

    def attend(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        H, dh = self.cfg.heads, D // self.cfg.heads
        q = self.q(x).view(B, T, H, dh).transpose(1, 2)  # B H T dh
        k = self.k(x).view(B, T, H, dh).transpose(1, 2)
        v = self.v(x).view(B, T, H, dh).transpose(1, 2)
        scores = q @ k.transpose(-1, -2) / math.sqrt(dh)  # B H T T
        pos = torch.arange(T, device=x.device)
        dist = (pos[:, None] - pos[None, :]).abs()  # T T
        scores = scores - self.slopes[None, :, None, None] * dist[None, None].to(scores.dtype)
        scores = scores.masked_fill((dist > self.cfg.window)[None, None], float("-inf"))
        w = scores.softmax(-1)
        out = (w @ v).transpose(1, 2).reshape(B, T, D)
        return self.o(out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attend(self.ln1(x))
        if self.cfg.kernel:
            x = x + self.conv(x)
        u, gate = self.ff1(self.ln2(x)), GATES[self.cfg.gate]
        if gate is None:
            return x + self.ff2(F.gelu(u))
        a, b = u.chunk(2, -1)
        return x + self.ff2(a * gate(b))


class Tower(nn.Module):
    def __init__(self, cfg: Config, layers: int, size: int):
        super().__init__()
        self.layers = nn.ModuleList(Block(cfg) for _ in range(layers))
        self.ln = nn.LayerNorm(cfg.dim)
        self.out = nn.Linear(cfg.dim, size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x)
        return self.out(self.ln(x))


class FrameModel(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        chans = [cfg.channels] + [c[0] for c in cfg.convs]
        self.convs = nn.ModuleList(nn.Conv2d(chans[i], out, (t, f), padding=(t // 2, f // 2)) for i, (out, t, f, _) in enumerate(cfg.convs))
        self.input = nn.Linear(cfg.features, cfg.dim)
        if cfg.towers:
            sizes, at = [], 0
            for _, heads in cfg.towers:
                sizes.append(sum(n for _, n in cfg.outputs[at:at + heads]))
                at += heads
            self.towers = nn.ModuleList(Tower(cfg, layers, size) for (layers, _), size in zip(cfg.towers, sizes))
        else:
            self.layers = nn.ModuleList(Block(cfg) for _ in range(cfg.layers))
            self.ln = nn.LayerNorm(cfg.dim)
            self.out = nn.Linear(cfg.dim, cfg.out_size)

    def forward(self, planes: torch.Tensor) -> torch.Tensor:
        """planes: B T channels*inputs → B T out_size, raw scores; the heads are slices."""
        x = planes
        if self.cfg.convs:
            x = x.view(x.shape[0], x.shape[1], self.cfg.channels, self.cfg.inputs).transpose(1, 2)  # B C T F
            for conv, (_, _, _, pool) in zip(self.convs, self.cfg.convs):
                x = F.gelu(conv(x))
                if pool > 1:
                    x = F.max_pool2d(x, (1, pool))
            x = x.permute(0, 2, 1, 3).flatten(2)  # B T channels*features, as Go lays a frame
        x = self.input(x)
        if self.cfg.towers:
            return torch.cat([t(x) for t in self.towers], -1)
        for layer in self.layers:
            x = layer(x)
        return self.out(self.ln(x))


# --- the weight file lixenwraith/transformer loads ---

# version 6: a word for the model's kind, 0 a transformer and 1 a cell net, after the version; the constants a file
# states by name after its heads; the bins a cell net's regions pool after its long convolutions. Version 7 states a
# frame model's blocks' convolution and gate after its towers, and a model of neither is written in 6, so its file keeps
# its bytes
MAGIC = b"VIFT"
VERSION, BLOCKS_VERSION, KIND_CELLS = 6, 7, 1
LAYOUT_CONSTANT = "layout"  # the constant that states the frames a model hears, lixenwraith/audio/ripmodels.Layout


def _fnv64a(data: bytes) -> int:
    h = 0xCBF29CE484222325
    for b in data:
        h = ((h ^ b) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return h


def tensors(model: FrameModel):
    """Every weight by the name lixenwraith/transformer gives it, in its order."""
    sd = model.state_dict()
    out = []
    for i in range(len(model.cfg.convs)):
        out += [(f"convs.{i}.weight", sd[f"convs.{i}.weight"]), (f"convs.{i}.bias", sd[f"convs.{i}.bias"])]
    out += [("in.weight", sd["input.weight"]), ("in.bias", sd["input.bias"])]
    stacks = [(f"towers.{t}.", layers) for t, (layers, _) in enumerate(model.cfg.towers)] or [("", model.cfg.layers)]
    for pt, layers in stacks:
        for i in range(layers):
            p = f"{pt}layers.{i}."
            for name in ("ln1", "q", "k", "v", "o", *(CONV_TENSORS if model.cfg.kernel else ()), "ln2", "ff1", "ff2"):
                out.append((p + name + ".weight", sd[p + name + ".weight"]))
                out.append((p + name + ".bias", sd[p + name + ".bias"]))
        out += [(pt + n, sd[pt + n]) for n in ("ln.weight", "ln.bias", "out.weight", "out.bias")]
    return out


class PitchNet(nn.Module):
    """Convolutions only: the same weights at every pitch, each pitch's heads read from its own
    neighbourhood on the harmonic stack, the frame's heads from what the frequencies pool to."""

    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg, self.bins = cfg, STACK_BINS
        self.reduce = nn.Conv2d(STACK_CHANNELS, cfg.reduce, 1)
        self.wide = nn.Conv2d(cfg.reduce, cfg.wide, (3, 39), padding=(1, 19))  # thirteen semitones
        self.cells = nn.Conv2d(cfg.wide, cfg.cell, (7, 3), stride=(1, 3), padding=(3, 0))  # to one cell a semitone
        self.near = nn.Conv2d(cfg.cell, cfg.cell, (7, 3), padding=(3, 1))
        self.long = nn.ModuleList(nn.Conv2d(cfg.cell, cfg.cell, 3, padding=(d, 1), dilation=(d, 1)) for d in cfg.dilations)
        self.notes = nn.Conv2d(cfg.cell, sum(n for _, n in cell_heads(cfg)), 1)  # a channel for each value a cell head reads at a pitch
        self.frame1 = nn.Conv1d(cfg.wide * 16 + STACK_PLANES, 64, 5, padding=2)  # the regions, then each plane's scalar
        self.frame2 = nn.Conv1d(64, 64, 9, padding=8, dilation=2)
        sizes = dict(cfg.outputs)
        self.frame = nn.Linear(64, sum(n for _, n in frame_heads(cfg)))
        if "pitchfamily" in sizes:  # the share a family must reach over a note to name it; zero until a run measures one
            self.register_buffer("sure", torch.zeros(()))

    def stack(self, x: torch.Tensor) -> torch.Tensor:
        """B T STACK_PLANES*INPUTS -> B T STACK_CHANNELS*(bins+1): each plane by harmonic, bin k band k shifted, each
        channel ending in the plane's scalar, as audio's stacked lays them"""
        chans, lead = [], -STACK_SHIFTS[0]
        for plane in x.chunk(STACK_PLANES, -1):
            bands = F.pad(plane[..., :BANDS], (lead, self.bins + STACK_SHIFTS[-1] - BANDS))  # zero past the bands
            for sh in STACK_SHIFTS:
                chans += [bands[..., lead + sh:lead + sh + self.bins], plane[..., BANDS:]]
        return torch.cat(chans, -1)

    def forward(self, planes: torch.Tensor) -> torch.Tensor:
        B, T = planes.shape[:2]
        x = self.stack(planes).view(B, T, STACK_CHANNELS, self.bins + 1).transpose(1, 2)  # B C T F
        scalars = x[:, ::len(HARMONICS), :, self.bins]  # each plane's, its first channel's last
        x = F.gelu(self.reduce(x[..., :self.bins]))
        w = F.gelu(self.wide(x))
        c = F.gelu(self.cells(F.pad(w, (1, 0))))  # cell j is centered on bin 3j, the semitone under A0 + j
        c = F.gelu(self.near(c) + c)
        for layer in self.long:
            c = F.gelu(layer(c) + c)
        n = self.notes(c)[..., 1:self.cfg.pitches + 1]  # B channels T pitches
        f = F.adaptive_avg_pool2d(w, (T, 16)).transpose(2, 3).flatten(1, 2)  # B wide*16 T
        f = torch.cat([f, scalars], 1)
        f = F.gelu(self.frame1(f))
        f = self.frame(F.gelu(self.frame2(f) + f).transpose(1, 2))  # B T frame heads
        at, part = 0, {}
        for k, size in frame_heads(self.cfg):
            part[k], at = f[..., at:at + size], at + size
        at = 0
        for k, per in cell_heads(self.cfg):  # a head of several values a pitch lays each value's pitches in turn
            part[k], at = n[:, at:at + per].transpose(1, 2).flatten(2), at + per
        return torch.cat([part[k] for k, _ in self.cfg.outputs], -1)


# PitchNet's file lists its heads as a cell net's: the per-pitch ones in the notes convolution's order, then the frame's
# the per-pitch heads and the values each reads at a pitch; a new head adds a row.
# cents is a pitch's offset from its cell's center in semitones, then the log of the error it states;
# the three after it say what plays the pitch: a score for each family a note may be named, one for each wave, and the voice's genes
CELL_HEADS = (("pitch", 1), ("strike", 1), ("release", 1), ("velocity", 1), ("cents", 2),
              ("pitchfamily", NAMES), ("pitchwave", WAVES), ("pitchvoice", VOICE_GENES))
FRAME_HEADS = ("onset", "drums", "voicing", "wave", "voice")


# PitchNet's heads: those of the frame model's in its order but the frame's family, which names one note of the frame,
# then the per-pitch heads the frame model has none of
PITCHNET_HEADS = [h for h in HEADS if h[0] in dict(CELL_HEADS) or h[0] in FRAME_HEADS] + \
    [(k, n * PITCHES) for k, n in CELL_HEADS if k not in dict(HEADS)]


def cell_heads(cfg: Config) -> list:
    """the per-pitch heads a model of this shape has, in the notes convolution's order: one trained before a head has none of it"""
    return [(k, n) for k, n in CELL_HEADS if k in dict(cfg.outputs)]


def frame_heads(cfg: Config) -> list:
    """the frame heads a notes model of this shape has and their sizes, in its frame layer's order"""
    sizes = dict(cfg.outputs)
    return [(k, sizes[k]) for k in FRAME_HEADS if k in sizes]


def head_rows(cfg: Config, notes: bool) -> dict:
    """the heads each output tensor of a model of this shape lays its rows by, in its order, under the tensor's name
    less .weight or .bias: a frame model's one output layer, a notes model's notes convolution, a row for each value a
    cell head reads at a pitch, and its frame layer; none for a frame model in towers, whose heads lie over several"""
    if notes:
        return {"notes": cell_heads(cfg), "frame": frame_heads(cfg)}
    return {} if cfg.towers else {"out": [tuple(h) for h in cfg.outputs]}


def read(y: torch.Tensor, cfg: Config) -> dict:
    """a model's scores by head as audio reads them (its ripmodels' readInto): the names' and the waves' as shares of one, a
    pitch's cents in semitones and the error stated for them from its log, any other's by a sigmoid"""
    out, per = {}, dict(CELL_HEADS)
    for k, n in cfg.outputs:
        v = y[..., cfg.slice(k)].unflatten(-1, (per.get(k, n), -1))  # a head's values, each one's pitches in turn
        if k == "cents":
            out[k] = torch.stack([v[..., 0, :], v[..., 1, :].exp()], -2)
        elif k in ("wave", "family", "pitchwave", "pitchfamily"):
            out[k] = v.softmax(-2)
        else:
            out[k] = torch.sigmoid(v)
    return out


# the widths a layer's channels are laid by, those it gives and those it reads, "" for channels of none: a head's own lie
# together inside it, a gated feed-forward's and a block convolution's first layer give two parts each as wide
LAID = {"reduce": ("reduce", ""), "wide": ("wide", "reduce"), "cells": ("cell", "wide"), "near": ("cell", "cell"), "long": ("cell", "cell"),
        "notes": ("", "cell"), "frame1": ("", "regions"),
        "input": ("dim", ""), "ln1": ("dim", ""), "ln2": ("dim", ""), "ln": ("dim", ""), "q": ("head", "dim"), "k": ("head", "dim"), "v": ("head", "dim"),
        "o": ("dim", "head"), "up": ("parts", "dim"), "depth": ("dim", ""), "down": ("dim", "dim"), "ff1": ("gated", "dim"), "ff2": ("dim", "ffn"), "out": ("", "dim")}


def sized(cfg: Config) -> tuple:
    """the widths a model of this shape is made wider or narrower by: a notes model's three, a frame model's own and its feed-forward's"""
    return ("reduce", "wide", "cell") if cfg.channels == STACK_CHANNELS else ("dim", "ffn")


def wider(had: Config, cfg: Config) -> dict:
    """the widths a run of cfg makes a start of the shape had wider by, each as the run's. ValueError where a wider model
    could not say what the start says"""
    grow = {k: getattr(cfg, k) for k in sized(cfg) if getattr(cfg, k) > getattr(had, k)}
    if "dim" in grow and had.heads != cfg.heads:
        raise ValueError(f"its dim of {had.dim} to {cfg.dim} with its {had.heads} heads made {cfg.heads}: a head leans on nearer frames by its place among them, so others say something else")
    if "dim" in grow and cfg.dim % had.dim:
        raise ValueError(f"its dim of {had.dim} to {cfg.dim} is no whole multiple: a norm runs over it, whose mean and spread stay only where every channel has as many copies")
    return grow


def narrower(had: Config, cfg: Config) -> dict:
    """the widths a run of cfg makes a start of the shape had narrower by, each as the run's: a notes model's alone.
    ValueError for a frame model's, and for a start the run would make wider as well"""
    cut = {k: getattr(cfg, k) for k in sized(cfg) if getattr(cfg, k) < getattr(had, k)}
    for k, n in cut.items():
        if cfg.channels != STACK_CHANNELS:
            raise ValueError(f"its {k} of {getattr(had, k)} is over this run's {n}: a notes model is made narrower, a frame model never, as a norm runs over its width")
    if cut and (grow := wider(had, cfg)):
        raise ValueError(f"its {', '.join(cut)} over this run's and its {', '.join(grow)} under: a start is made wider or narrower, one a run")
    return cut


def widened(model: nn.Module, had: Config, state: dict, seed: int) -> dict:
    """state, of a model of the shape had, for model, of wider layers (wider), which then says what it said. A new channel
    starts as model drew it, and what the start had reads it at zero. Where a layer norm runs over the width, a frame
    model's own, it copies one the start had, and each weight that read that one is laid on one of its copies, drawn from
    seed: read alike, a copy and its twin take the same gradient, and stay one channel at every step"""
    cfg, drawn, rng = model.cfg, model.state_dict(), torch.Generator().manual_seed(seed)
    copies, d, n = cfg.dim // had.dim, had.dim // had.heads, cfg.dim // cfg.heads
    # where a wider layer lays the channels the start had: a head's own together inside it, a gated feed-forward's by its halves
    at = {k: torch.arange(getattr(had, k)) for k in ("reduce", "wide", "cell", "dim", "ffn")}
    at["regions"] = torch.cat([torch.arange(16 * had.wide), 16 * cfg.wide + torch.arange(STACK_PLANES)])
    at["head"] = at["dim"] // d * n + at["dim"] % d
    at["gated"] = at["ffn"] if GATES[cfg.gate] is None else torch.cat([at["ffn"], cfg.ffn + at["ffn"]])
    out = {}
    for k, v in state.items():
        layer = next((p for p in reversed(k.split(".")[:-1]) if not p.isdigit()), "")
        gives, reads = LAID.get(layer, ("", ""))
        v, new = v.cpu(), drawn[k].cpu()
        if gives in ("dim", "parts"):
            v = v.unflatten(0, (-1, had.dim)).repeat(1, copies, *[1] * (v.dim() - 1)).flatten(0, 1)
        if layer == "q":  # a score is a sum over the head's channels over the root of how many, and new ones add none
            v, new = v * math.sqrt(copies), torch.zeros_like(new)
        if reads and k.endswith(".weight"):
            to = at[reads].view(1, -1, *[1] * (v.dim() - 2)).expand_as(v)
            if reads == "dim":
                to = to + had.dim * torch.randint(copies, v.shape, generator=rng)
            v = torch.zeros(len(v), *new.shape[1:]).scatter_(1, to, v)
        out[k] = new.index_copy(0, at[gives], v) if gives and len(v) < len(new) else v
    return out


NARROW_PLACES = 2048  # of a window's outputs of a layer, those drawn to solve it again over
NARROW_HOLD = 1e-3  # how strongly a layer solved again is held to the weights it had, against the size of what it is fed
RESIDUAL = ("near", "long", "frame2")  # a notes model's layers that add what they are fed back before their GELU


def fed(model: nn.Module) -> dict:
    """what each layer of a model is fed at its last forward, by the layer's name: what the layer before it hands on"""
    seen = {}
    for name, layer in model.named_modules():
        if isinstance(layer, (nn.Conv1d, nn.Conv2d, nn.Linear)):
            layer.register_forward_pre_hook(lambda _, args, name=name: seen.__setitem__(name, args[0]))
    return seen


def kept_at(wide: int, kept: dict) -> dict:
    """where the channels kept of a notes model's each width lie in it, and in the regions its frame path pools a wide
    layer of `wide` channels to, each plane's scalar after them"""
    at = {k: torch.as_tensor(v) for k, v in kept.items()}
    at["regions"] = torch.cat([(at["wide"][:, None] * 16 + torch.arange(16)).flatten(), 16 * wide + torch.arange(STACK_PLANES)])
    return at


def cut(state: dict, at: dict) -> dict:
    """a notes model's weights with the channels at alone: of each layer those it gives and those it reads"""
    out = {}
    for k, v in state.items():
        gives, reads = LAID.get(k.split(".")[0], ("", ""))
        v = v[at[gives]] if gives in at else v
        out[k] = v[:, at[reads]] if reads in at and k.endswith(".weight") else v
    return out


def patches(x: torch.Tensor, layer: nn.Module, at: tuple) -> torch.Tensor:
    """what a convolution reads of what it is fed, x of one window, for its outputs at (frames, places): a row an output,
    its channels' taps as the layer's weight lays them"""
    kernel, stride, pad, apart = (tuple(v) + fill * (2 - len(v)) for v, fill in ((layer.kernel_size, (1,)), (layer.stride, (1,)), (layer.padding, (0,)), (layer.dilation, (1,))))
    x = F.pad(x[0] if x.dim() == 4 else x[0][..., None], (pad[1], pad[1], pad[0], pad[0]))
    t = at[0][:, None] * stride[0] + torch.arange(kernel[0]) * apart[0]
    f = at[1][:, None] * stride[1] + torch.arange(kernel[1]) * apart[1]
    return x[:, t[:, :, None], f[:, None, :]].transpose(0, 1).flatten(1)


def drawn(y: torch.Tensor, g: torch.Generator) -> tuple:
    """NARROW_PLACES of a window's outputs of a layer, y, drawn from g, as (frames, places), and y at them, a row each"""
    y = y[0] if y.dim() == 4 else y[0][..., None]
    i = torch.randperm(y.shape[1] * y.shape[2], generator=g)[:NARROW_PLACES]
    at = (i // y.shape[2], i % y.shape[2])
    return at, y[:, at[0], at[1]].T


def ranked(old: nn.Module, widths: dict, planes: torch.Tensor) -> dict:
    """the channels of a notes model's each width that stay, as many as widths names and every one of a width it does not:
    from the heads back and a channel at a time, one that nothing on the way to a head reads goes, then the one that
    leaves its readers least off once each is solved again without it by least squares over the planes, as a share of
    what the reader gives, a reader's outputs counting only while their own channel stays"""
    cfg, was, g, grams = old.cfg, fed(old), torch.Generator().manual_seed(0), {}
    convs = {k: m for k, m in old.named_modules() if isinstance(m, (nn.Conv1d, nn.Conv2d)) and LAID.get(k.split(".")[0], ("", ""))[1]}
    with torch.no_grad():
        for x in planes:
            old(x[None])
            for name, layer in convs.items():  # what each is fed times itself over drawn outputs, a one after its taps
                places, y = drawn(layer(was[name]), g)
                p = torch.cat([patches(was[name], layer, places), torch.ones(len(y), 1)], 1).double()
                grams[name] = grams.get(name, 0) + p.T @ p
    kept = {k: torch.arange(getattr(cfg, k)) for k in sized(cfg)}
    for width in [k for k in reversed(sized(cfg)) if k in widths]:
        live, readers = torch.ones(getattr(cfg, width), dtype=torch.bool), []
        for name, layer in convs.items():
            gives, reads = LAID[name.split(".")[0]]
            if width != ("wide" if reads == "regions" else reads):
                continue
            a, taps = grams[name], layer.weight[0, 0].numel() * (16 if reads == "regions" else 1)  # a channel's columns: its taps, of each region
            w = torch.cat([layer.weight.flatten(1).T, layer.bias[None]]).double()  # solved over every channel, a layer is its own weights
            hold = torch.diag(torch.cat([(1e-6 * a.diagonal()[:-1].mean()).expand(len(a) - 1), a.new_zeros(1)]))
            counts = live if gives == width else torch.zeros(w.shape[1], dtype=torch.bool).index_fill_(0, kept.get(gives, torch.arange(w.shape[1])), True)
            readers.append([torch.linalg.inv(a + hold), w, (w * (a @ w)).sum(0) - (a[-1] @ w) ** 2 / a[-1, -1], counts, taps])
        read, more = ~live, True  # the channels an output that counts reads, a reader of their own width's only once it is read itself
        while more:
            was_read = read.clone()
            for _, w, _, counts, taps in readers:
                on = counts & read if counts is live else counts
                read = read | (w[:len(live) * taps].unflatten(0, (-1, taps))[:, :, on].abs().sum((1, 2)) > 0)
            more = not torch.equal(read, was_read)
        while int(live.sum()) > widths[width]:
            at, off = live.nonzero()[:, 0], 0
            for inverse, w, gave, counts, taps in readers:
                cols = at[:, None] * taps + torch.arange(taps)
                left = torch.einsum("lpo,lpq,lqo->lo", w[cols], torch.linalg.inv(inverse[cols[:, :, None], cols[:, None, :]]), w[cols])
                off = off + left[:, counts].sum(1) / gave[counts].sum()
            gone = int(at[~read[at]][0] if not read[at].all() else at[off.argmin()])
            for reader in readers:  # each reader solved again without it, and what it is fed with it
                inverse, w, cols = reader[0], reader[1], gone * reader[4] + torch.arange(reader[4])
                step = inverse[:, cols] @ torch.linalg.inv(inverse[cols][:, cols])
                reader[0], reader[1] = inverse - step @ inverse[cols], w - step @ w[cols]
            live[gone] = False
        kept[width] = live.nonzero()[:, 0]
    return kept


def reread(w: torch.Tensor, p: torch.Tensor, y: torch.Tensor, cfg: Config) -> torch.Tensor:
    """w, a notes convolution's weights solved to give the scores y of what it is fed, p, a row a cell, a one after its
    channels: solved on from there until what audio reads of its scores (read) is nearest what it reads of y in the mean
    square, a head as much as another, of a pitch's cents the offset alone"""
    heads = replace(cfg, outputs=cell_heads(cfg))
    want, w = read(y[None], heads), w.clone().requires_grad_()
    fit = torch.optim.LBFGS([w], max_iter=200, line_search_fn="strong_wolfe")

    def miss() -> torch.Tensor:
        fit.zero_grad()
        got = read((p @ w)[None], heads)
        m = sum((got[k] - v)[..., :1 if k == "cents" else None, :].square().mean() for k, v in want.items())
        m.backward()
        return m
    with torch.enable_grad():
        fit.step(miss)
    return w.detach()


def narrowed(had: Config, state: dict, widths: dict, planes: torch.Tensor) -> tuple:
    """state, of a notes model of the shape had, for one of the narrower widths, and the channels of the start's each width
    keeps, the first ranked (ranked) over the planes, a window each. Every convolution then fed something else is solved
    again in the model's order, by least squares from the weights it had, so that fed what the narrower model carries it
    gives what the start gave there on the channels kept, the heads' own then by what audio reads of it (reread)"""
    old = build(had).eval()
    old.load_state_dict(state)
    kept = ranked(old, widths, planes)
    at = kept_at(had.wide, kept)
    new = build(replace(had, **widths)).eval()
    new.load_state_dict(cut(state, at))
    was, now, g = fed(old), fed(new), torch.Generator().manual_seed(0)
    with torch.no_grad():
        for name, layer in new.named_modules():
            if not isinstance(layer, (nn.Conv1d, nn.Conv2d)) or name == "reduce":  # the first reads the stack, which no width changes
                continue
            (gives, reads), source, back = LAID.get(name.split(".")[0], ("", "")), old.get_submodule(name), name.split(".")[0] in RESIDUAL
            A, B, rows = None, None, []
            for x in planes:
                old(x[None]), new(x[None])
                a, b = was[name], now[name]
                if A is None and torch.equal(b, a[:, at[reads]] if reads in at else a):  # fed what the start's is: left as it was
                    break
                y = source(a) + a if back else source(a)
                y = (y[:, at[gives]] if gives in at else y) - (b if back else 0)
                places, y = drawn(y, g)
                p = torch.cat([patches(b, layer, places), torch.ones(len(y), 1)], 1).double()
                A, B = (0 if A is None else A) + p.T @ p, (0 if B is None else B) + p.T @ y.double()
                rows += [(p, y.double())] if layer is new.notes else []
            if A is None:
                continue
            w = torch.cat([layer.weight.flatten(1).T, layer.bias[None]]).double()
            hold = torch.diag(torch.cat([(NARROW_HOLD * A.diagonal()[:-1].mean()).expand(len(A) - 1), A.new_zeros(1)]))
            w = w + torch.linalg.solve(A + hold, B - A @ w)
            if rows:
                w = reread(w, torch.cat([p for p, _ in rows]), torch.cat([y for _, y in rows]), new.cfg)
            layer.weight.copy_(w[:-1].T.reshape(layer.weight.shape))
            layer.bias.copy_(w[-1])
    return new.state_dict(), kept


def carried(model: nn.Module, had: Config, state: dict) -> dict:
    """model's weights with those of a model of the shape had: every weight they share whole, and of an output layer,
    or of a notes model's notes convolution, the rows of each head both have, by its name, wherever each lays it; a head
    had lacks keeps its fresh rows and one model lacks is left behind, as a notes model's long convolutions after had's
    stay fresh. A frame model in towers grows as before, by the heads after its last. ValueError where a head they
    share differs in size, where had's long convolutions are not the first of model's, or a tensor fits neither way.
    A head of had's that this code has no name for is taken to lie after its layer's others, as each new head was laid"""
    cfg, out = model.cfg, model.state_dict()
    sizes = dict((k, n) for k, n in cfg.outputs)
    for k, n in had.outputs:
        if sizes.get(k, n) != n:
            raise ValueError(f"head {k} is of {n}, this run's of {sizes[k]}")
    if tuple(had.dilations) != tuple(cfg.dilations[:len(had.dilations)]):  # a kernel's shape does not say its frames apart
        raise ValueError(f"long convolutions {', '.join(map(str, had.dilations))} frames apart are not the first of {', '.join(map(str, cfg.dilations))}")
    notes = isinstance(model, PitchNet)
    now, was = head_rows(cfg, notes), head_rows(had, notes)
    if not now and [tuple(h) for h in had.outputs] != [tuple(h) for h in cfg.outputs[:len(had.outputs)]]:
        raise ValueError(f"heads {'+'.join(k for k, _ in had.outputs)} are not the first of {'+'.join(k for k, _ in cfg.outputs)}: a model in towers grows by the heads after its last")
    # a notes model's head this code has no row for lay its rows after its layer's others, as a new head adds them: left behind
    placed = {head for rows in was.values() for head, _ in rows}
    left = sum(n for k, n in had.outputs if k not in placed) if now else 0
    for k, v in state.items():
        layer = k.rpartition(".")[0]
        if layer in now:  # an output layer: each head's rows to where this model lays them
            at, to = 0, {}
            for head, n in now[layer]:
                to[head], at = at, at + n
            at = 0
            for head, n in was[layer]:
                if head in to:
                    out[k][to[head]:to[head] + n] = v[at:at + n]
                at += n
            if at > len(v) or out[k].shape[1:] != v.shape[1:]:
                raise ValueError(f"{k} is {tuple(v.shape)}, this run's {tuple(out[k].shape)}")
            if k.endswith(".bias"):
                left -= (len(v) - at) * (cfg.pitches if layer == "notes" else 1)
        elif out[k].shape == v.shape:
            out[k] = v
        elif v.dim() and out[k].shape[1:] == v.shape[1:] and len(out[k]) > len(v):
            out[k][:len(v)] = v  # a tower's rows of the heads it had, a head's rows after the last's
        else:
            raise ValueError(f"{k} is {tuple(v.shape)}, this run's {tuple(out[k].shape)}")
    if left:
        raise ValueError(f"its output layers' rows are not those of its heads {'+'.join(k for k, _ in had.outputs)} as this code lays them")
    return out


LONG_FIT = 1 << 16  # the most of each channel's cells a grown long convolution's start is fitted to


def start_long(model: PitchNet, had: int, planes: torch.Tensor, steps: int = 100) -> float:
    """the long convolutions after the first had started as near handing on the cells the planes give them as their form
    lets: each adds its input back before a GELU, so a zero start hands on gelu(c). Each kernel's center reads its own
    channel at a scale, a shift its bias, every other tap zero, the scales and shifts of a channel fitted together to its
    cells the heads read, in the mean square; the root-mean-square miss left"""
    seen = []
    hook = model.long[had].register_forward_pre_hook(lambda _, args: seen.append(args[0].detach()))
    with torch.no_grad():
        model(planes)
    hook.remove()
    c = seen[0][..., 1:model.cfg.pitches + 1].transpose(0, 1).flatten(1).double().cpu()  # a row a channel
    c = c[:, torch.randperm(c.shape[1], generator=torch.Generator().manual_seed(0))[:LONG_FIT]]  # a stride would skip cells
    new = model.long[had:]
    a, b = torch.ones(len(new), len(c), dtype=torch.float64), torch.zeros(len(new), len(c), dtype=torch.float64)

    def through(x, a, b) -> torch.Tensor:
        for k in range(len(new)):
            x = F.gelu(a[k] * x + b[k])
        return x
    for ch, v in enumerate(c):  # a channel at a time, so each line search follows that channel's own curvature
        s, t = a[:, ch].clone().requires_grad_(), b[:, ch].clone().requires_grad_()
        fit = torch.optim.LBFGS([s, t], max_iter=steps, line_search_fn="strong_wolfe")

        def miss() -> torch.Tensor:
            fit.zero_grad()
            m = (through(v, s, t) - v).square().mean()
            m.backward()
            return m
        fit.step(miss)
        a[:, ch], b[:, ch] = s.detach(), t.detach()
    with torch.no_grad():
        for k, layer in enumerate(new):
            layer.weight.zero_()
            layer.weight[:, :, 1, 1] = torch.diag(a[k] - 1).to(layer.weight)  # the residual adds the cell itself
            layer.bias.copy_(b[k].to(layer.bias))
    return (through(c, a[..., None], b[..., None]) - c).square().mean().sqrt().item()


def planes(cfg: Config) -> int:
    """the planes of features a model hears: a frame model its channels, two or four, and a notes model all four"""
    return STACK_PLANES if cfg.channels == STACK_CHANNELS else cfg.channels


def build(cfg: Config) -> nn.Module:
    """the model a checkpoint's shape is: PitchNet when it reads the harmonic stack"""
    return (PitchNet if cfg.channels == STACK_CHANNELS else FrameModel)(cfg)


def _nears(model: PitchNet) -> list:
    """the convolutions over the cells in turn, one module or a list of them"""
    return list(model.near) if isinstance(model.near, nn.ModuleList) else [model.near]


def _cells_header(model: PitchNet) -> bytes:
    """a cell net's sizes, in lixenwraith/transformer's Cells order, from the layers themselves"""
    wide, cells, nears, frame1, frame2 = model.wide, model.cells, _nears(model), model.frame1, model.frame2
    (wt, wf), (ct, cf), (nt, nf), ft, at = wide.kernel_size, cells.kernel_size, nears[0].kernel_size, frame1.kernel_size[0], frame2.kernel_size[0]
    dil, stride = frame2.dilation[0], cells.stride[1]
    # the Go side centers every kernel and starts cell j at bin stride*j, as forward pads
    assert wide.padding == (wt // 2, wf // 2) and cells.padding == (ct // 2, 0) and cf // 2 == 1 and cells.stride[0] == 1
    assert all(n.kernel_size == (nt, nf) and n.padding == (nt // 2, nf // 2) for n in nears)
    assert frame1.padding == (ft // 2,) and frame2.padding == (dil * (at // 2),)
    sizes, heads, bins, pitches = dict(model.cfg.outputs), cell_heads(model.cfg), model.bins, model.cfg.pitches
    assert all(sizes[k] == n * pitches for k, n in heads) and model.notes.out_channels == sum(n for _, n in heads)
    scalars = tuple(p * len(HARMONICS) * (bins + 1) + bins for p in range(STACK_PLANES))  # each plane's first channel's last
    regions = (frame1.in_channels - len(scalars)) // wide.out_channels
    assert regions * wide.out_channels + len(scalars) == frame1.in_channels
    v = (bins, model.reduce.out_channels, wide.out_channels, wt, wf, cells.out_channels, ct, cf, stride, len(nears), nt, nf,
         1, pitches, len(heads), regions, frame1.out_channels, ft, at, dil, len(scalars), *scalars,
         len(model.long), *(layer.dilation[0] for layer in model.long), 0, 0)  # the regions pool every bin
    return struct.pack(f"<{len(v)}I", *v)


def laid(model: nn.Module) -> tuple:
    """the heads a model's weight file names, each with its size, and every tensor of it by name, both in the file's order"""
    cfg = model.cfg
    if not isinstance(model, PitchNet):
        return cfg.outputs, tensors(model)
    sizes = dict(cfg.outputs)
    heads = [(k, sizes[k]) for k, _ in cell_heads(cfg)] + frame_heads(cfg)
    layers = [("reduce", model.reduce), ("wide", model.wide), ("cells", model.cells)]
    layers += [(f"near.{i}", n) for i, n in enumerate(_nears(model))]
    layers += [(f"long.{i}", n) for i, n in enumerate(model.long)]
    layers += [("cellout", model.notes), ("frame1", model.frame1), ("frame2", model.frame2), ("frameout", model.frame)]
    ts = [(f"{name}.{p}", getattr(m, p)) for name, m in layers for p in ("weight", "bias")]
    if hasattr(model, "sure"):  # the measure is a frame head of no weights, its bias the measure: every frame states it
        heads.append(("sure", 1))
        w = model.frame.weight
        ts[-2:] = [("frameout.weight", torch.cat([w, w.new_zeros(1, w.shape[1])])), ("frameout.bias", torch.cat([model.frame.bias, model.sure[None]]))]
    return heads, ts


def _stated(t: torch.Tensor) -> bytes:
    """a tensor as a weight file and a digest hold it after its rank: its dims, then its floats"""
    return struct.pack(f"<{t.dim()}I", *t.shape) + t.detach().cpu().contiguous().to(torch.float32).numpy().tobytes()


# the heads a judge's row reads, of the model that gives the notes and of the frame model (lixenwraith/audio's rowHeads)
ROW_HEADS = (("pitch", "strike", "release", "velocity", "cents"), ("onset",))


def read_through(model: nn.Module) -> list:
    """what a judge's row reads through a model, the digests a judge's file names it by, of the notes' heads and of the
    frame's: None for heads it gives a pair none of, as a notes model its onset"""
    has = dict(cell_heads(model.cfg) if isinstance(model, PitchNet) else model.cfg.outputs)
    return [digest(model, names) if (names := [k for k in heads if k in has]) else None for heads in ROW_HEADS]


def digest(model: nn.Module, names: list) -> int:
    """the sum lixenwraith/transformer takes of what the named heads read (its doc/format.md, The digest): of a frame model
    of one output layer, or a notes model's heads at each pitch"""
    cfg, notes = model.cfg, isinstance(model, PitchNet)
    if cfg.towers:
        raise ValueError("a model in towers has an output layer in each, and a digest is taken here over one")
    if notes:
        sizes = [cfg.inputs, cfg.channels, model.bins, model.cells.stride[1], 1, cfg.pitches, len(model.long), *(m.dilation[0] for m in model.long)]
    else:
        sizes = [cfg.inputs, cfg.channels, cfg.heads, cfg.window, *(c[3] for c in cfg.convs), *([list(GATES).index(cfg.gate)] if cfg.gate else [])]
    rows = torch.tensor([k in names for k, n in (cell_heads(cfg) if notes else cfg.outputs) for _ in range(n)])
    body = struct.pack(f"<{len(sizes)}I", *sizes)
    for name, t in laid(model)[1]:
        if name.startswith("frame"):  # a notes model's frame path, which no head at a pitch reads
            break
        if name.startswith(("cellout.", "out.")):
            t = t[rows.to(t.device)].flatten(1) if name.endswith("weight") else t[rows.to(t.device)]
        body += struct.pack("<I", t.dim()) + _stated(t)
    return _fnv64a(body)


def export(model: nn.Module, path: str) -> None:
    """the weight file, which states the layout of the frames the model hears"""
    cfg = model.cfg
    body = bytearray(MAGIC)
    if isinstance(model, PitchNet):
        body += struct.pack("<4I", VERSION, KIND_CELLS, cfg.inputs, cfg.channels) + _cells_header(model)
    else:
        body += struct.pack("<9I", BLOCKS_VERSION if cfg.kernel or cfg.gate else VERSION, 0, cfg.inputs, cfg.channels, cfg.dim, cfg.heads, cfg.layers, cfg.ffn, cfg.window)
        body += struct.pack("<I", len(cfg.convs))
        for c in cfg.convs:
            body += struct.pack("<4I", *c)
        body += struct.pack("<I", len(cfg.towers))
        for t in cfg.towers:
            body += struct.pack("<2I", *t)
        if cfg.kernel or cfg.gate:
            body += struct.pack("<2I", cfg.kernel, list(GATES).index(cfg.gate))
    heads, ts = laid(model)
    body += struct.pack("<I", len(heads))
    for name, size in heads:
        b = name.encode()
        body += struct.pack("<H", len(b)) + b + struct.pack("<I", size)
    body += struct.pack("<IH", 1, len(LAYOUT_CONSTANT)) + LAYOUT_CONSTANT.encode() + struct.pack("<f", LAYOUT)
    body += struct.pack("<I", len(ts))
    for name, t in ts:
        b = name.encode()
        body += struct.pack("<H", len(b)) + b + struct.pack("<B", t.dim()) + _stated(t)
    body += struct.pack("<Q", _fnv64a(bytes(body)))
    with open(path, "wb") as f:
        f.write(body)
