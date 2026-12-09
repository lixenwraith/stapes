#!/usr/bin/env python3
"""pickup.py sum <out dir> <takes list> | pickup.py takes <corpus dir> <out dir>: GuitarSet's hexaphonic pickup as a
second recording of each microphone take, its six strings summed with the take's own label: a list for `corpus <dir>
from` and the takes for mixes.py's `--sound pickup`; and a corpus made from that list through a word that writes its
WAVs, as takes for `--sound <name>` line by line with them. Reads GUITARSET's archive and the takes' labels; writes
under <out dir>, and `takes` <corpus dir>/takes.tsv alone."""
import csv, io, json, os, sys, wave, zipfile

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'rip-train'))
import mixes  # noqa: E402  the MIDI and JAMS a mix's label is written as, so a pickup's is the take's in one way

GUITARSET = os.environ.get('GUITARSET', os.path.expanduser('~/data/rip/guitarset'))
ARCHIVE = 'audio_hex-pickup_debleeded.zip'
PEAK = 0.9  # the sum's peak: six strings at once pass full scale


def lines(path):
    with open(path) as f:
        return [line.rstrip('\n').split('\t') for line in f if line.strip()]


def summed(z, mic):
    """a take's six strings summed, as many samples as its microphone's: the archive holds them or one fewer"""
    name = os.path.basename(mic)
    if not name.endswith('_mic.wav'):
        raise SystemExit(f'{mic}: not one of GuitarSet\'s microphone takes, <name>_mic.wav')
    with z.open(name[: -len('_mic.wav')] + '_hex_cln.wav') as f, wave.open(io.BytesIO(f.read())) as w:
        if (w.getnchannels(), w.getframerate(), w.getsampwidth()) != (6, mixes.RATE, 2):
            raise SystemExit(f'{name}: the archive\'s take is {w.getnchannels()} channel(s) at {w.getframerate()} Hz of {8 * w.getsampwidth()} bits')
        x = np.frombuffer(w.readframes(w.getnframes()), '<i2').reshape(-1, 6).astype(np.float64).sum(1) / 32768
    with wave.open(mic) as w:
        n = w.getnframes()
    if not 0 <= n - len(x) <= 1:
        raise SystemExit(f'{name}: {len(x)} samples on its strings, {n} on its microphone')
    return np.pad(x, (0, n - len(x)))


def add_sum(out, takes):
    os.makedirs(out, exist_ok=True)
    z = zipfile.ZipFile(os.path.join(GUITARSET, ARCHIVE))
    rows, kept, said = [mixes.CSV_HEAD], [], ['take\tsamples\tgain dB']
    for wav, label, *rest in lines(takes):
        name = os.path.basename(wav)[: -len('_mic.wav')]
        x = summed(z, wav)
        gain = PEAK / max(np.abs(x).max(), 1e-9)
        mixes.write_wav(f'{out}/{name}_pickup.wav', x * gain)
        with open(label) as f:
            lab = json.load(f)
        notes = [('g', e) for e in lab['events'] if e['drum'] < 0 and e.get('midi', 0) > 0]
        with open(f'{out}/{name}.mid', 'wb') as f:
            f.write(mixes.midi(notes, [e for e in lab['events'] if e['drum'] >= 0 or e.get('midi', 0) == 0]))
        beats = (lab.get('beats', []), lab.get('downbeats', []))
        j = mixes.jams(beats, notes)
        with open(f'{out}/{name}.jams', 'w') as f:
            json.dump(j, f)
        pitched = any(a['namespace'] == 'pitch_contour' for a in j['annotations'])
        rows.append(f'{name}_pickup.wav,{name}.mid,,none,,{name + ".jams" if beats[0] else ""},{name + ".jams" if pitched else ""}')
        kept.append('\t'.join([os.path.abspath(f'{out}/{name}_pickup.wav'), label, *rest]))
        said.append(f'{name}\t{len(x)}\t{20 * np.log10(gain):.2f}')
    for file, text in (('pickup-list.csv', rows), ('takes.tsv', kept), ('pickup.tsv', said)):
        with open(f'{out}/{file}', 'w') as f:
            f.write('\n'.join(text) + '\n')
    print(f'{len(kept)} takes summed from {ARCHIVE} into {out}: corpus <dir> from {out}/pickup-list.csv')


def add_takes(corpus, out):
    with open(f'{out}/pickup-list.csv') as f:
        listed = [r['audio_filename'] for r in csv.DictReader(f)]
    loops = {}
    for name in sorted(os.listdir(corpus)):
        if name.startswith('loop_') and name.endswith('.json'):
            with open(f'{corpus}/{name}') as f:
                loops[json.load(f)['source']] = f'{corpus}/{name}'[: -len('.json')]
    kept = []
    for source, (_, _, *rest) in zip(listed, lines(f'{out}/takes.tsv')):
        base = loops.get(source)
        if base is None or not os.path.exists(base + '.wav'):
            raise SystemExit(f'{corpus}: no loop of {source} with its WAV: make it from {out}/pickup-list.csv with a word that writes them (drive, aug)')
        kept.append('\t'.join([os.path.abspath(base + '.wav'), os.path.abspath(base + '.json'), *rest]))
    with open(f'{corpus}/takes.tsv', 'w') as f:
        f.write('\n'.join(kept) + '\n')
    print(f'{len(kept)} takes of {corpus} in {out}/takes.tsv\'s order: {corpus}/takes.tsv')


if __name__ == '__main__':
    verbs = {'sum': add_sum, 'takes': add_takes}
    if len(sys.argv) != 4 or sys.argv[1] not in verbs:
        raise SystemExit(__doc__)
    verbs[sys.argv[1]](sys.argv[2].rstrip('/'), sys.argv[3])
