#!/usr/bin/env python3
"""test_pickup.py: pickup.py over an archive this test writes, a take's six strings beside its microphone's and its
label, read back through a build of stapes' `corpus <dir> from` where go is here. Run with `python3 -m unittest discover
tool/rip-lab/labels`."""
import io, json, os, shutil, subprocess, sys, tempfile, unittest, wave, zipfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, '..', '..', '..')
FRAMES = 400


def note(frame, end, midi, cents=None, vel=-1):
    e = {'frame': frame, 'end': end, 'drum': -1, 'midi': midi, 'vel': vel, 'wave': -1, 'family': 1}
    return e | ({'cents': cents} if cents else {})


def write(path, x, channels=1):
    with wave.open(path, 'wb') as w:
        w.setnchannels(channels), w.setsampwidth(2), w.setframerate(44100)
        w.writeframes((np.clip(x, -1, 1) * 32767).round().astype('<i2').tobytes())


class APickup(unittest.TestCase):
    def test_a_pickups_label_is_the_takes(self):
        """The strings summed are a recording as long as the microphone's, on its clock, and the corpus made from them
        holds the take's label: every note's start, end, key and cents over its own frames, two of one key at once and
        one struck under another, and its beats; no note's velocity is asked, the microphone's level not the pickup's."""
        cents = lambda n, c: [None] + [round(c + 0.1 * (i % 7), 1) for i in range(n + 2)]  # past its end, as the labels in use
        events = [note(10, 60, 52, cents(50, 1.5)), note(30, 50, 52, cents(20, -4.0)), note(100, 150, 64, cents(50, 2.0)),
                  note(100, 170, 64, cents(70, -6.2)), note(200, 260, 59), note(300, 390, 45, cents(90, 0.3), vel=0.4)]
        beats = list(range(10, FRAMES, 25))
        label = {'bpm': 0, 'root': 0, 'scale': 0, 'bars': 0, 'frames': FRAMES, 'tuning': 0, 'events': events,
                 'source': 'x_mic.wav', 'beats': beats, 'downbeats': beats[::4]}
        with tempfile.TemporaryDirectory() as d:
            n = FRAMES * 512 - 100
            strings = np.zeros((n - 1, 6))
            for k, e in enumerate(events):
                strings[e['frame'] * 512: e['frame'] * 512 + 2000, k % 6] = 0.4 * np.sin(np.arange(2000) * 0.05 * (k + 1))
            os.makedirs(f'{d}/gs')
            hexed = io.BytesIO()
            write(hexed, strings.reshape(-1), channels=6)
            with zipfile.ZipFile(f'{d}/gs/audio_hex-pickup_debleeded.zip', 'w', zipfile.ZIP_DEFLATED) as z:
                z.writestr('x_hex_cln.wav', hexed.getvalue())
            write(f'{d}/x_mic.wav', np.zeros(n))
            with open(f'{d}/x.json', 'w') as f:
                json.dump(label, f)
            with open(f'{d}/takes.tsv', 'w') as f:
                f.write(f'{d}/x_mic.wav\t{d}/x.json\tgtr|p00|x\ttimed pieces\n')
            run = subprocess.run([sys.executable, os.path.join(HERE, 'pickup.py'), 'sum', f'{d}/out', f'{d}/takes.tsv'],
                                 capture_output=True, text=True, env=dict(os.environ, GUITARSET=f'{d}/gs'))
            self.assertEqual(run.returncode, 0, run.stderr)
            with open(f'{d}/out/takes.tsv') as f:
                self.assertEqual(f.read(), f'{d}/out/x_pickup.wav\t{d}/x.json\tgtr|p00|x\ttimed pieces\n')
            with wave.open(f'{d}/out/x_pickup.wav') as w:
                got = np.frombuffer(w.readframes(w.getnframes()), '<i2') / 32767
            want = np.append(np.round(strings * 32767) / 32768, np.zeros((1, 6)), axis=0).sum(1)
            self.assertEqual(len(got), n)
            self.assertLess(np.abs(got - want * 0.9 / np.abs(want).max()).max(), 1e-4)
            go = shutil.which('go')
            if go is None:
                self.skipTest('no go here to build stapes and read the pickup\'s corpus with')
            bare = f'{d}/bare'
            os.makedirs(bare)
            subprocess.run([go, 'build', '-o', f'{d}/stapes', './cmd/stapes'], cwd=ROOT, check=True, capture_output=True)
            with open(f'{d}/out/corpus.slab', 'w') as f:
                f.write('corpus c from pickup-list.csv\n')
            subprocess.run([f'{d}/stapes', '-headless', '-config-dir', bare, '-s', f'{d}/out/corpus.slab'], check=True, capture_output=True,
                           env=dict(os.environ, XDG_CONFIG_HOME=bare), stdin=subprocess.DEVNULL)
            with open(f'{d}/out/c/loop_000.json') as f:
                heard = json.load(f)
            self.assertEqual(heard['source'], 'x_pickup.wav')
            self.assertEqual((heard['frames'], heard['beats'], heard['downbeats']), (FRAMES, beats, beats[::4]))
            own = lambda e: e.get('cents') and e['cents'][:max(e['end'] - e['frame'], 1)]  # its cents over its own frames
            self.assertEqual(sorted((e['frame'], e['end'], e['midi'], e['family'], own(e)) for e in heard['events']),
                             sorted((e['frame'], e['end'], e['midi'], e['family'], own(e)) for e in events))
            self.assertEqual({e['vel'] for e in heard['events']}, {-1})


if __name__ == '__main__':
    unittest.main()
