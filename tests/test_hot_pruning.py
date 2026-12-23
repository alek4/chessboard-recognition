"""Changed-square handling: castling must survive hand spill, and a touched
piece must not be mistaken for a move.
Run: .venv/bin/python -m unittest discover -s tests"""
import sys
import unittest
from pathlib import Path

import chess
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from chessvision import diff   # noqa: E402

# the real case: data/vision_cases/162847_change30 (black O-O, arm at top right)
CASE = {"e8": 90.69, "g8": 110.73, "f8": 40.87, "h8": 41.12,
        "f7": 13.92, "d8": 12.66, "f6": 11.27}


def board(scores):
    sqmap, arr, hot = {}, np.zeros((8, 8)), []
    for r in range(8):
        for c in range(8):
            sqmap[r, c] = chess.square(c, 7 - r)
    for name, v in scores.items():
        sq = chess.parse_square(name)
        rc = (7 - chess.square_rank(sq), chess.square_file(sq))
        arr[rc] = v
        hot.append(rc)
    return sqmap, arr, hot


class PruneTests(unittest.TestCase):
    def test_castling_survives_spill(self):
        sqmap, arr, hot = board(CASE)
        self.assertGreater(len(hot), diff.MAX_HOT)
        kept = {chess.square_name(sqmap[rc]) for rc in diff.prune_hot(hot, arr)}
        self.assertEqual(kept, {"e8", "f8", "g8", "h8"})

    def test_empty(self):
        self.assertEqual(diff.prune_hot([], np.zeros((8, 8))), [])


class NudgeTests(unittest.TestCase):
    def setUp(self):
        self.game = chess.Board()

    def test_occupied_squares_are_a_nudge(self):
        sqmap, _, hot = board({"e2": 20, "e1": 15})
        self.assertTrue(diff.is_nudge(self.game, sqmap, hot))

    def test_empty_square_is_not(self):
        sqmap, _, hot = board({"e2": 20, "e4": 30})
        self.assertFalse(diff.is_nudge(self.game, sqmap, hot))

    def test_nothing_flagged(self):
        self.assertFalse(diff.is_nudge(self.game, {}, []))


if __name__ == "__main__":
    unittest.main()
