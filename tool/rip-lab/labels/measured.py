#!/usr/bin/env python3
"""measured.py <out dir>: the sets that only measure, MusicNet's test recordings and vocadito's clips, as truth lists of
labels in a corpus loop's form, read by `tune ... truth` and never by a fit or a training. MusicNet: each aligned score's
notes, named by the instrument its program plays (`instr`), a recording's condition its ensemble. vocadito: its first
annotator's notes at the semitone nearest their pitch, a clip's condition its singer. Writes <out>/musicnet.tsv,
<out>/vocadito.tsv (each line `wav<TAB>label<TAB>condition<TAB>timed`, as mixes.py takes a singer's) and the labels.
The sets' folders: MUSICNET (its test and test_labels) and VOCADITO (its Audio, Annotations/Notes and metadata)."""
import csv
import json
import math
import os
import sys

FRAME = 256 / 22050  # a band frame's seconds, a label's step
RATE = 44100  # MusicNet's labels count samples at this rate
INSTRUMENTS = {1: "piano", 7: "harpsichord", 41: "violin", 42: "viola", 43: "cello", 44: "contrabass", 61: "horn", 69: "oboe",
               71: "bassoon", 72: "clarinet", 74: "flute"}  # MusicNet's instruments, by the General MIDI program (from 1) it names


def note(start: float, end: float, midi: int, instr: str) -> dict:
    return {"frame": round(start / FRAME), "end": max(round(end / FRAME), round(start / FRAME) + 1), "drum": -1, "midi": midi, "vel": -1,
            "wave": -1, "family": -1, "instr": instr}


def write(out: str, name: str, events: list, seconds: float) -> str:
    path = os.path.join(out, "labels", name + ".json")
    with open(path, "w") as f:
        json.dump({"bpm": 0, "root": 0, "scale": 0, "bars": 0, "frames": math.ceil(seconds / FRAME), "tuning": 0,
                   "events": sorted(events, key=lambda e: (e["frame"], e["midi"]))}, f)
    return path


def seconds(wav: str) -> float:
    """a WAV's length by its header's data chunk, any sample format"""
    with open(wav, "rb") as f:
        data = f.read(1 << 16)
    fmt = data.index(b"fmt ")
    channels, rate = int.from_bytes(data[fmt + 10:fmt + 12], "little"), int.from_bytes(data[fmt + 12:fmt + 16], "little")
    bits, at = int.from_bytes(data[fmt + 22:fmt + 24], "little"), data.index(b"data")
    return int.from_bytes(data[at + 4:at + 8], "little") / (channels * bits // 8) / rate


def musicnet(root: str, out: str) -> list:
    rows = []
    for name in sorted(f[:-4] for f in os.listdir(os.path.join(root, "test_labels")) if f.endswith(".csv")):
        wav = os.path.join(root, "test", name + ".wav")
        with open(os.path.join(root, "test_labels", name + ".csv")) as f:
            got = list(csv.DictReader(f))
        events = [note(int(r["start_time"]) / RATE, int(r["end_time"]) / RATE, int(r["note"]), INSTRUMENTS.get(int(r["instrument"]), "program " + r["instrument"]))
                  for r in got]
        plays = sorted({e["instr"] for e in events}, key=lambda i: [*INSTRUMENTS.values()].index(i) if i in INSTRUMENTS.values() else 99)
        rows.append(f"{wav}\t{write(out, 'musicnet-' + name, events, seconds(wav))}\tmn|{' '.join(plays)}\ttimed")
    return rows


def vocadito(root: str, out: str) -> list:
    with open(os.path.join(root, "vocadito_metadata.csv")) as f:
        singer = {r["track_id"]: r["singer_id"] for r in csv.DictReader(f)}
    rows = []
    for track in sorted(singer, key=int):
        wav = os.path.join(root, "Audio", f"vocadito_{track}.wav")
        with open(os.path.join(root, "Annotations", "Notes", f"vocadito_{track}_notesA1.csv")) as f:
            got = [r for r in csv.reader(f) if r]
        events = [note(float(t), float(t) + float(d), round(69 + 12 * math.log2(float(hz) / 440)), "voice") for t, hz, d in got if float(hz) > 0]
        rows.append(f"{wav}\t{write(out, f'vocadito-{track}', events, seconds(wav))}\tvoc|{singer[track]}|vocadito_{track}\ttimed")
    return rows


if __name__ == "__main__":
    out = sys.argv[1]
    os.makedirs(os.path.join(out, "labels"), exist_ok=True)
    for name, rows in (("musicnet", musicnet(os.environ.get("MUSICNET", os.path.expanduser("~/data/rip/musicnet")), out)),
                       ("vocadito", vocadito(os.environ.get("VOCADITO", os.path.expanduser("~/data/rip/vocadito")), out))):
        with open(os.path.join(out, name + ".tsv"), "w") as f:
            f.write("\n".join(rows) + "\n")
        print(f"{name}: {len(rows)} recordings, {out}/{name}.tsv")
