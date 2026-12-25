#!/usr/bin/env python3
"""test_vocal.py: vocal.py's reading of a voice this test makes. Run with `python3 -m unittest discover tool/rip-lab/labels`."""
import os, tempfile, unittest, wave

import numpy as np

import vocal


class AVoice(unittest.TestCase):
    def test_a_sung_tones_frames_give_its_pitch_and_its_level(self):
        """A second of one tone of five harmonics, half a second of silence and a second of another, written at each
        rate a set comes at, mono or the same on two channels: every frame inside a tone reads its pitch within 10
        cents, periodic under HAND's dip, at its level within half a dB, and every one in the silence lies under
        HAND's top."""
        for rate, channels in ((44100, 1), (48000, 2), (22050, 1)):
            t = np.arange(rate) / rate
            tone = lambda hz: 0.1 * sum(np.sin(2 * np.pi * hz * k * t) / k for k in range(1, 6))
            x = np.concatenate([tone(220.0), np.zeros(rate // 2), tone(659.3)])
            with tempfile.TemporaryDirectory() as d:
                path = os.path.join(d, 'voice.wav')
                with wave.open(path, 'wb') as w:
                    w.setnchannels(channels), w.setsampwidth(2), w.setframerate(rate)
                    w.writeframes(np.repeat((x * 32767).round().astype('<i2'), channels).tobytes())
                f0, ap, rms = vocal.frames(vocal.read(path), 1300, vocal.HAND['dip'])
            at = np.arange(len(f0)) * vocal.HOP / vocal.SR + vocal.CENTER
            for hz, a, b in ((220.0, 0.1, 0.9), (659.3, 1.6, 2.4)):
                on = (at > a) & (at < b)
                with self.subTest(rate=rate, hz=hz):
                    self.assertGreater(on.sum(), 60)
                    self.assertLess(np.abs(1200 * np.log2(f0[on] / hz)).max(), 10)
                    self.assertLess(ap[on].max(), vocal.HAND['dip'])
                    self.assertLess(np.abs(20 * np.log10(rms[on] / np.sqrt((tone(hz) ** 2).mean()))).max(), 0.5)
            self.assertLess(20 * np.log10(max(rms[(at > 1.1) & (at < 1.4)].max(), 1e-9) / rms.max()), vocal.HAND['top'])


if __name__ == '__main__':
    unittest.main()
