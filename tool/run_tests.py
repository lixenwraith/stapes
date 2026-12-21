#!/usr/bin/env python3
"""run_tests.py: every Python test under tool/ in one run, as `make test-py` and CI run it. It ends with each test that
skipped, by name with its reason, then how many ran, how many skipped and the seconds it all took."""
import glob
import os
import sys
import time
import unittest

TOOL = os.path.dirname(os.path.abspath(__file__))


def main() -> int:
    start = time.monotonic()
    # Each folder is a top of its own, since its tests import the tools beside them; the glob passes over .venv
    folders = sorted({os.path.dirname(f) for f in glob.glob(os.path.join(TOOL, "**", "test*.py"), recursive=True)})
    suite = unittest.TestSuite(unittest.TestLoader().discover(d) for d in folders)
    got = unittest.TextTestRunner(verbosity=2).run(suite)
    # On the runner's own stream, or a log that joins the two could end with another line
    for test, why in got.skipped:
        print(f"skipped {test.id()}: {why}", file=sys.stderr)
    print(f"{got.testsRun - len(got.skipped)} run, {len(got.skipped)} skipped, {time.monotonic() - start:.0f} s", file=sys.stderr)
    return 0 if got.testsRun and got.wasSuccessful() else 1


if __name__ == "__main__":
    sys.exit(main())
