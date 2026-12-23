"""
Flickering light must not flicker the red squares.

The diff compares each square with the calibration picture. A lamp that
flickers (bands moving across the image) or the camera's auto-exposure makes
squares light up for a frame or two; the red squares then blink and, worse,
a real move is hard to tell from the blinking. These tests replay a still
synthetic board under synthetic flicker and check that

  - the red squares stay off,
  - a real move is still seen, within a fraction of a second.

Run from the project folder with the main venv:
    .venv/bin/python -m unittest discover -s tests -v
"""
import collections
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def load():
    try:
        import cv2
        import chessvision.app as cp
    except Exception as e:                             # the GUI stack is not installed
        raise unittest.SkipTest(f"chess_pieces not importable: {e}")
    from synth import board_image
    return cv2, cp, board_image()


class HotDebouncerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cv2, cls.cp, _ = load()

    def test_a_one_frame_blip_never_shows(self):
        d = self.cp.HotDebouncer()
        shown = [d.update(h) for h in ([(1, 1)], [], [], [], [(1, 1)], [], [])]
        self.assertTrue(all(s == [] for s in shown))

    def test_a_steady_square_shows_after_three_frames(self):
        d = self.cp.HotDebouncer()
        out = [d.update([(2, 3)]) for _ in range(4)]
        self.assertEqual(out[:2], [[], []])
        self.assertEqual(out[2], [(2, 3)])

    def test_a_square_stays_while_it_keeps_being_red_most_of_the_time(self):
        d = self.cp.HotDebouncer()
        for h in ([(2, 3)], [(2, 3)], [(2, 3)], []):       # one dropped frame
            out = d.update(h)
        self.assertEqual(out, [(2, 3)])

    def test_an_exposure_transient_is_not_counted(self):
        """A frame lighting up half the board is the camera, not a move: the
        previous answer holds, and the frame leaves no trace."""
        d = self.cp.HotDebouncer()
        for _ in range(3):
            d.update([(2, 3)])
        spike = [(r, c) for r in range(8) for c in range(8)]
        self.assertEqual(d.update(spike), [(2, 3)])
        self.assertEqual(d.skipped, 1)
        self.assertEqual(d.update([(2, 3)]), [(2, 3)])

    def test_reset(self):
        d = self.cp.HotDebouncer()
        for _ in range(3):
            d.update([(2, 3)])
        d.reset()
        self.assertEqual(d.current, [])
        self.assertEqual(d.update([(2, 3)]), [])


class MotionGate(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cv2, cls.cp, cls.image = load()
        cls.gray = cls.cp.prep(cls.image)

    def test_a_uniform_change_of_brightness_is_not_motion(self):
        """The plain mean |difference| read this as the board moving and
        reset the 'still' count."""
        plain = float(np.abs(self.gray[self.cp.PLAY_AREA] - (self.gray + 25)[self.cp.PLAY_AREA]).mean())
        self.assertGreater(plain, self.cp.MOTION_EPS)
        self.assertLess(self.cp.frame_motion(self.gray + 25, self.gray), 0.1)

    def test_a_local_change_keeps_its_signal(self):
        """Removing the global brightness must not remove a change that is
        local (two squares): it reads as much as the plain mean does."""
        moved = self.gray.copy()
        for k in [(2, 3), (3, 5)]:
            sl = self.cp.INNER[k]
            moved[sl[0], sl[1]] = 25
        plain = float(np.abs(moved[self.cp.PLAY_AREA] - self.gray[self.cp.PLAY_AREA]).mean())
        self.assertGreater(plain, 0.5)
        self.assertGreater(self.cp.frame_motion(moved, self.gray), 0.9 * plain)

    def test_a_hand_over_the_board_is_motion(self):
        moved = self.gray.copy()
        moved[100:260, 120:300] = 20                       # a wide dark patch
        self.assertGreater(self.cp.frame_motion(moved, self.gray), self.cp.MOTION_EPS)


class FlickerReplay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cv2, cls.cp, image = load()
        cls.gray = cls.cv2.cvtColor(image, cls.cv2.COLOR_BGR2GRAY).astype(np.float32)
        cls.ref = cls.cp.prep(image)
        cls.rows = np.arange(cls.gray.shape[0])[:, None]

    def frames(self, n, band, jitter, spikes=False, move_at=None, seed=3):
        cp, cv2 = self.cp, self.cv2
        rng = np.random.default_rng(seed)
        for t in range(n):
            gain = 1 + rng.uniform(-jitter, jitter)
            if spikes and t % 40 == 17:
                gain *= 1.5                               # an exposure transient
            base = self.gray.copy()
            if move_at is not None and t >= move_at:
                for k in [(2, 3), (3, 5)]:
                    sl = cp.INNER[k]
                    base[sl[0], sl[1]] = 25
            g = (base * gain * (1 + band * np.sin(2 * np.pi * (self.rows / 70.0 + 0.37 * t)))
                 + rng.normal(0, 1.5, base.shape))
            yield cv2.GaussianBlur(np.clip(g, 0, 255).astype(np.uint8), (5, 5), 0).astype(np.float32)

    def red_frames(self, frames, smooth=True):
        """How the main loop sees it: the median of the last still frames,
        the lighting correction, the scores, the debouncer."""
        cp = self.cp
        deb, recent, shown, last = cp.HotDebouncer(), collections.deque(maxlen=cp.REF_FRAMES), 0, []
        for g in frames:
            recent.append(g)
            ge = (np.median(np.stack(list(recent)[-cp.SMOOTH_FRAMES:]), 0).astype(np.float32)
                  if smooth and len(recent) >= 3 else g)
            s = cp.square_scores(cp.match_exposure(ge, self.ref), self.ref)
            hot = deb.update([(r, c) for r in range(8) for c in range(8) if s[r, c] >= 10])
            shown += bool(hot)
            last = hot
        return shown, last

    def test_mild_flicker_shows_nothing(self):
        shown, _ = self.red_frames(self.frames(120, band=0.03, jitter=0.04))
        self.assertEqual(shown, 0)

    def test_strong_flicker_shows_almost_nothing(self):
        """8% bands and 8% jitter: 159 of 160 frames had a red square before."""
        shown, _ = self.red_frames(self.frames(160, band=0.08, jitter=0.08))
        self.assertLessEqual(shown, 8)

    def test_strong_flicker_and_exposure_spikes(self):
        shown, _ = self.red_frames(self.frames(160, band=0.08, jitter=0.08, spikes=True))
        self.assertLessEqual(shown, 10)

    def test_a_real_move_is_seen_under_flicker(self):
        cp = self.cp
        deb, recent, seen = cp.HotDebouncer(), collections.deque(maxlen=cp.REF_FRAMES), None
        for t, g in enumerate(self.frames(60, band=0.08, jitter=0.08, move_at=20)):
            recent.append(g)
            ge = (np.median(np.stack(list(recent)[-cp.SMOOTH_FRAMES:]), 0).astype(np.float32)
                  if len(recent) >= 3 else g)
            s = cp.square_scores(cp.match_exposure(ge, self.ref), self.ref)
            hot = deb.update([(r, c) for r in range(8) for c in range(8) if s[r, c] >= 10])
            if seen is None and {(2, 3), (3, 5)} <= set(hot):
                seen = t - 20
        self.assertIsNotNone(seen)
        self.assertLessEqual(seen, 6)                      # about a third of a second
        self.assertEqual(set(deb.current), {(2, 3), (3, 5)})

    def test_without_the_filters_the_flicker_shows(self):
        """The control: a single frame, as the red squares used to be computed,
        lights a square in most frames under strong flicker."""
        cp = self.cp
        raw = 0
        for g in self.frames(160, band=0.08, jitter=0.08):
            s = cp.square_scores(cp.match_exposure(g, self.ref), self.ref)
            raw += bool((s >= 10).any())
        self.assertGreater(raw, 100)

    def test_the_debouncer_alone_reduces_strong_flicker(self):
        """Without the median the debouncer alone only reduces it: how much
        depends on the image's texture, so the bound is relative to the raw
        count. The median + debouncer pipeline is checked above."""
        frames = list(self.frames(160, band=0.08, jitter=0.08))
        raw = sum(bool((self.cp.square_scores(self.cp.match_exposure(g, self.ref),
                                              self.ref) >= 10).any()) for g in frames)
        shown, _ = self.red_frames(frames, smooth=False)
        self.assertLess(shown, 0.85 * raw)


if __name__ == "__main__":
    unittest.main()
