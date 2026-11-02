"""
The edit-move mode (chessvision/correction.py): the click / drag state
machine, the reading of the two squares as a move, and the evidence written
to disk. No camera or GUI needed.

    .venv/bin/python -m unittest discover -s tests -v
"""
import json
import sys
import tempfile
import unittest
from pathlib import Path

import chess
import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from chessvision import correction as co  # noqa: E402

SQMAP = {(r, c): chess.square(c, 7 - r) for r in range(8) for c in range(8)}


def play(*sans):
    b = chess.Board()
    history = []
    for s in sans:
        history.append(b.copy())
        b.push_san(s)
    return b, history


class EditorTest(unittest.TestCase):
    def setUp(self):
        self.e = co.MoveEditor()
        self.e.toggle(True)

    def test_drag(self):
        self.e.mouse(cv2.EVENT_LBUTTONDOWN, (6, 4))
        self.e.mouse(cv2.EVENT_LBUTTONUP, (4, 4))
        self.assertEqual(self.e.take(), ((6, 4), (4, 4)))

    def test_click_click(self):
        self.e.mouse(cv2.EVENT_LBUTTONDOWN, (6, 4))
        self.e.mouse(cv2.EVENT_LBUTTONUP, (6, 4))
        self.assertIsNone(self.e.result)
        self.assertEqual(self.e.src, (6, 4))
        self.e.mouse(cv2.EVENT_LBUTTONDOWN, (4, 4))
        self.e.mouse(cv2.EVENT_LBUTTONUP, (4, 4))
        self.assertEqual(self.e.take(), ((6, 4), (4, 4)))
        self.assertIsNone(self.e.take())

    def test_cancel_and_deselect(self):
        self.e.mouse(cv2.EVENT_LBUTTONDOWN, (6, 4))
        self.e.mouse(cv2.EVENT_RBUTTONDOWN, None)
        self.assertIsNone(self.e.src)
        self.e.mouse(cv2.EVENT_LBUTTONDOWN, (6, 4))
        self.e.mouse(cv2.EVENT_LBUTTONUP, (6, 4))
        self.e.mouse(cv2.EVENT_LBUTTONDOWN, (6, 4))
        self.assertIsNone(self.e.src)

    def test_inactive_ignores_mouse(self):
        self.e.toggle(False)
        self.e.mouse(cv2.EVENT_LBUTTONDOWN, (6, 4))
        self.assertIsNone(self.e.src)

    def test_pixels(self):
        s = co.SQUARE
        self.assertEqual(co.pixel_to_rc(co.TEMPLATE_MARGIN + 0.5 * s,
                                        co.TEMPLATE_MARGIN + 7.5 * s), (7, 0))
        self.assertIsNone(co.pixel_to_rc(1, 1))


class ResolveTest(unittest.TestCase):
    def test_missed_move_is_added(self):
        game, hist = play("e4", "e5")
        self.assertIsNone(co.resolve_move(game, hist, chess.E2, chess.E4))
        kind, move = co.resolve_move(game, hist, chess.G1, chess.F3)
        self.assertEqual((kind, move.uci()), ("add", "g1f3"))

    def test_wrong_last_move_is_replaced(self):
        # Ba4 was registered where the bishop really went to c4
        game, hist = play("e4", "e5", "Nf3", "Nc6", "Bb5", "a6", "Ba4")
        kind, move = co.resolve_move(game, hist, chess.B5, chess.C4)
        self.assertEqual((kind, move.uci()), ("replace", "b5c4"))

    def test_illegal(self):
        game, hist = play("e4")
        self.assertIsNone(co.resolve_move(game, hist, chess.A1, chess.A5))

    def test_promotion_defaults_to_queen(self):
        game = chess.Board("8/P7/8/8/8/8/8/k6K w - - 0 1")
        kind, move = co.resolve_move(game, [], chess.A7, chess.A8)
        self.assertEqual(move.uci(), "a7a8q")


class SaveTest(unittest.TestCase):
    def test_evidence_written(self):
        game, hist = play("e4", "e5")
        img = np.zeros((40, 40, 3), np.uint8)
        with tempfile.TemporaryDirectory() as d:
            old = co.CORRECTIONS
            co.CORRECTIONS = Path(d)
            try:
                folder = co.save_correction(
                    kind="add", move=chess.Move.from_uci("g1f3"), game=game,
                    before=game, replaced=None, raw=img, rect=img,
                    entry=(img, img), reference=img[:, :, 0],
                    scores=np.ones((8, 8)), hot=[(7, 6), (5, 5)], sqmap=SQMAP)
            finally:
                co.CORRECTIONS = old
            names = {p.name for p in folder.iterdir()}
            self.assertTrue({"frame.png", "board_after.png", "reference.png",
                             "frame_at_entry.png", "case.json"} <= names)
            case = json.loads((folder / "case.json").read_text())
            self.assertEqual(case["correct_move"]["san"], "Nf3")
            self.assertEqual(case["flagged_squares"], ["f3", "g1"])
            self.assertEqual(len((Path(d) / "corrections.jsonl").read_text().splitlines()), 1)


if __name__ == "__main__":
    unittest.main()
