"""The game's state: registering, undoing and correcting moves.
Run: .venv/bin/python -m unittest discover -s tests"""
import json
import sys
import tempfile
import unittest
from pathlib import Path

import chess
import chess.pgn
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from chessvision.camera import GIVE_UP_S, Camera, CameraLost   # noqa: E402
from chessvision.game_record import GameRecorder   # noqa: E402
from chessvision.geometry import INNER   # noqa: E402
from chessvision.session import UNDONE_CHANGED_FRAMES, GameSession   # noqa: E402

UCI = chess.Move.from_uci


def picture(value):
    return np.full((480, 480), value, np.float32)


def new_session():
    s = GameSession()
    s.start(picture(0), (False, True), False)
    return s


class Undo(unittest.TestCase):
    def test_moves_read_together_are_undone_together(self):
        """e4 and e5 came from one picture. Undoing only e5 left a reference
        that already showed it: the diff saw nothing, e5 was lost for good."""
        s = new_session()
        s.register([UCI("e2e4"), UCI("e7e5")], picture(1))
        self.assertEqual(s.last_move, "1...e5")
        s.undo()
        self.assertEqual(s.game.fen(), chess.STARTING_FEN)
        self.assertEqual(s.reference[0, 0], 0)
        self.assertEqual((s.last_move, s.highlight, s.steps), ("", [], []))

    def test_only_the_last_group(self):
        s = new_session()
        s.register([UCI("e2e4")], picture(1))
        s.register([UCI("e7e5"), UCI("g1f3")], picture(2))
        s.undo()
        self.assertEqual([m.uci() for m in s.game.move_stack], ["e2e4"])
        self.assertEqual(s.reference[0, 0], 1)
        self.assertEqual(s.last_move, "1.e4")

    def test_a_corrected_turn_goes_with_its_move(self):
        s = new_session()
        s.register([chess.Move.null(), UCI("e7e5")], picture(1))
        s.undo()
        self.assertEqual(s.game.turn, chess.WHITE)

    def test_nothing_to_undo(self):
        self.assertFalse(new_session().undo())

    def test_the_undone_position_is_excluded_until_the_board_changes(self):
        s = new_session()
        s.register([UCI("e2e4")], picture(1))
        wrong = s.game.board_fen()
        s.undo()
        self.assertEqual(s.undone, {wrong})
        self.assertEqual(s.undone_picture[0, 0], 1)
        for _ in range(UNDONE_CHANGED_FRAMES - 1):
            s.board_differs_from_undone(True)
        s.board_differs_from_undone(False)            # it was a flicker
        self.assertEqual(s.undone, {wrong})
        for _ in range(UNDONE_CHANGED_FRAMES):
            s.board_differs_from_undone(True)
        self.assertEqual(s.undone, set())

    def test_undoing_twice_excludes_both(self):
        s = new_session()
        s.register([UCI("e2e4")], picture(1))
        s.undo()
        s.register([UCI("e2e3")], picture(1))
        s.undo()
        self.assertEqual(len(s.undone), 2)


class Correct(unittest.TestCase):
    def test_replacing_keeps_the_rest_of_the_group(self):
        s = new_session()
        s.register([UCI("e2e4"), UCI("e7e5")], picture(1))
        plan = s.plan_correction(s.inv_map[chess.E7], s.inv_map[chess.E6])
        self.assertEqual(plan, ("replace", UCI("e7e6")))
        s.correct(plan, picture(2))
        self.assertEqual([m.uci() for m in s.game.move_stack], ["e2e4", "e7e6"])
        self.assertEqual(s.reference[0, 0], 2)

    def test_adding(self):
        s = new_session()
        s.register([UCI("e2e4")], picture(1))
        plan = s.plan_correction(s.inv_map[chess.G8], s.inv_map[chess.F6])
        s.correct(plan, picture(2))
        self.assertEqual(s.last_move, "1...Nf6")


class PartialReference(unittest.TestCase):
    def test_only_the_registered_squares_are_absorbed(self):
        s = new_session()
        s.register([UCI("b1c3")], picture(9), partial_boxes=INNER)
        self.assertEqual(s.reference[INNER[s.inv_map[chess.C3]]].mean(), 9)
        self.assertEqual(s.reference[INNER[s.inv_map[chess.B4]]].mean(), 0)


class Recorder(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.s, self.r = new_session(), GameRecorder(Path(self.dir.name))
        self.image = np.zeros((480, 480, 3), np.uint8)
        self.r.start(self.s, self.image)

    def labels(self):
        return json.loads((self.r.folder / "positions.json").read_text())["positions"]

    def test_pgn_follows_moves_and_undo(self):
        self.s.register([UCI("e2e4")], picture(1))
        self.r.update(self.s, self.image)
        self.s.register([UCI("e7e5")], picture(2))
        self.r.update(self.s, self.image)
        with open(self.r.folder / "game.pgn") as f:
            self.assertEqual([m.uci() for m in chess.pgn.read_game(f).mainline_moves()],
                             ["e2e4", "e7e5"])
        self.assertEqual(sorted(self.labels()), ["0", "1", "2"])
        self.s.undo()
        self.r.update(self.s)
        self.assertEqual(sorted(self.labels()), ["0", "1"])

    def test_a_replaced_move_loses_its_label(self):
        self.s.register([UCI("e2e4")], picture(1))
        self.r.update(self.s, self.image)
        self.s.correct(("replace", UCI("e2e3")), picture(2))
        self.r.update(self.s)
        self.assertEqual(sorted(self.labels()), ["0"])

    def test_a_corrected_turn_can_be_written(self):
        self.s.register([chess.Move.null(), UCI("e7e5")], picture(1))
        self.r.update(self.s)
        self.assertIn("--", (self.r.folder / "game.pgn").read_text())

    def test_a_new_game_never_touches_the_old_one(self):
        old = self.r.folder
        self.r.start(self.s, self.image)
        self.assertNotEqual(old, self.r.folder)
        self.assertTrue((old / "game.pgn").exists())


class FakeCapture:
    def __init__(self, frames):
        self.frames = frames

    def isOpened(self):
        return True

    def read(self):
        f = self.frames.pop(0) if self.frames else None
        return f is not None, f

    def release(self):
        pass


class CameraTests(unittest.TestCase):
    def camera(self, frames):
        self.now, self.opened = 0.0, 0

        def opener(_):
            self.opened += 1
            return FakeCapture(frames)
        return Camera(0, opener, lambda: self.now)

    def test_a_dropped_frame_is_not_the_end(self):
        cam = self.camera(["a", None, "b"])
        self.assertEqual([cam.read(), cam.read(), cam.read()], ["a", None, "b"])
        self.assertEqual(self.opened, 1)

    def test_it_reconnects_and_then_gives_up(self):
        cam = self.camera([])
        cam.read()
        self.now = 2.0
        self.assertIsNone(cam.read())
        self.assertEqual(self.opened, 2)
        self.now = GIVE_UP_S + 1
        with self.assertRaises(CameraLost):
            cam.read()


if __name__ == "__main__":
    unittest.main()
