#!/usr/bin/env python3
"""test_sheetkit.py: a listening page's waveform over a sound this test makes. Run with
`python3 -m unittest discover tool/rip-lab/audit`."""
import os, sys, unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sheetkit  # noqa: E402


class AWaveform(unittest.TestCase):
    def test_a_click_near_a_clips_end_is_drawn_at_its_time(self):
        """A click 50 ms before the end of a clip whose samples the columns do not divide is drawn in the column its time
        gives, and every column holds a stretch of the clip."""
        rate, cols = 44100, 940
        x = np.zeros(int(3.3 * rate) + 777)
        at = len(x) - rate // 20
        x[at] = 1.0
        lo, hi = sheetkit.envelope(x, cols)
        self.assertEqual((len(lo), len(hi)), (cols, cols))
        self.assertEqual(int(np.argmax(hi)), at * cols // len(x))


if __name__ == "__main__":
    unittest.main()
