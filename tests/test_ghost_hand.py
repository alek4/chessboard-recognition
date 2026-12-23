"""The hand gate must not be held by a ghost: a one-frame flicker, or a
"hand" that sits on one box over pixels that never change (a chess piece).
Run: .venv/bin/python -m unittest discover -s tests"""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from chessvision import hand_watch as hw   # noqa: E402

BOX = (100.0, 100.0, 200.0, 220.0)


def frame(seed=0, noise=0.0):
    rng = np.random.default_rng(seed)
    base = np.full((480, 640, 3), 120, np.uint8)
    base[100:220, 100:200] = 60
    if noise:
        base = np.clip(base + rng.normal(0, noise, base.shape), 0, 255).astype(np.uint8)
    return base


class GhostFilterTests(unittest.TestCase):
    def test_a_single_flicker_is_not_believed(self):
        f = hw.GhostFilter()
        self.assertFalse(f.update(True, BOX, frame(), 0.0))
        self.assertFalse(f.update(False, None, frame(), 0.1))
        self.assertFalse(f.update(True, BOX, frame(), 0.2))     # streak restarted

    def test_two_results_in_a_row_are_a_hand(self):
        f = hw.GhostFilter()
        f.update(True, BOX, frame(), 0.0)
        self.assertTrue(f.update(True, BOX, frame(), 0.1))

    def test_a_motionless_box_becomes_a_ghost(self):
        f = hw.GhostFilter()
        t, believed = 0.0, []
        while t <= hw.GHOST_S + 1:
            believed.append(f.update(True, BOX, frame(), t))
            t += 0.5
        self.assertTrue(believed[2])             # believed at first...
        self.assertFalse(believed[-1])           # ...a ghost after GHOST_S
        self.assertTrue(f.ghost)

    def test_a_hand_that_moves_inside_its_box_stays_a_hand(self):
        f = hw.GhostFilter()
        t, last = 0.0, None
        while t <= 2 * hw.GHOST_S:
            fr = frame()
            fr[100:220, 100:200] = 60 + int(40 * abs(np.sin(t)))   # fingers moving
            last = f.update(True, BOX, fr, t)
            t += 0.5
        self.assertTrue(last)

    def test_a_moving_box_is_never_a_ghost(self):
        f = hw.GhostFilter()
        t, last = 0.0, None
        while t <= 2 * hw.GHOST_S:
            x = 100.0 + 5 * t
            last = f.update(True, (x, 100.0, x + 100, 220.0), frame(), t)
            t += 0.5
        self.assertTrue(last)

    def test_the_ghost_ends_when_the_detection_does(self):
        f = hw.GhostFilter()
        t = 0.0
        while t <= hw.GHOST_S + 1:
            f.update(True, BOX, frame(), t)
            t += 0.5
        self.assertTrue(f.ghost)
        f.update(False, None, frame(), t)
        self.assertFalse(f.ghost)


if __name__ == "__main__":
    unittest.main()
