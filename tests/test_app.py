"""The whole loop on a synthetic board: frames in, moves out. The camera, the
windows, the board tracker and the hand detector are replaced; everything
between them is the real thing.
Run: .venv/bin/python -m unittest discover -s tests"""
import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import chess
import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from chessvision import app, correction   # noqa: E402
from chessvision.board_tracker import TEMPLATE_CORNERS   # noqa: E402
from chessvision.game_record import GameRecorder   # noqa: E402
from chessvision.orientation import square_map   # noqa: E402
from synth import position_image   # noqa: E402

SQMAP = square_map(False, True, False)


class FakeTracker:
    lock_enabled = True

    def __init__(self):
        self.locked_corners = TEMPLATE_CORNERS

    def update(self, frame):
        frame[:40, :200] = 255                # it draws on the frame it is given
        return self.locked_corners, "locked"

    def on_mouse(self, *args):
        pass


class FakeHand:
    present = False

    def push(self, frame):
        return self.present, None, False


class PerfectClassifier:
    """Reads the discs of the synthetic board."""
    ready, error = True, ""

    def __init__(self):
        self.reset()

    def reset(self):
        self.result, self.looks = None, 0

    def submit(self, rect):
        gray = cv2.cvtColor(rect, cv2.COLOR_BGR2GRAY)
        out = {}
        for (r, c), sq in SQMAP.items():
            v = gray[int(60 + (r + .5) * 45), int(60 + (c + .5) * 45)]
            p = [0.02] * 3
            p[1 if v > 200 else 2 if v < 50 else 0] = 0.96
            out[sq] = tuple(np.log(p))
        self.result, self.looks = out, self.looks + 1

    def seen(self, sqmap):
        return self.result, self.looks


class Table(unittest.TestCase):
    """A physical board (`self.board`) in front of the app."""
    ARGS = ["--no-eval"]

    def setUp(self):
        self.dir = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(contextlib.redirect_stdout(io.StringIO()))
        for target, name, value in ((app.cv2, "imshow", lambda *a: None),
                                    (app, "BoardTracker", FakeTracker),
                                    (app, "HandWatcher", FakeHand),
                                    (app, "ROOT", self.dir),
                                    (app, "CLASSIFIER_LOG", self.dir / "log.jsonl"),
                                    (correction, "CORRECTIONS", self.dir / "corrections")):
            self.enterContext(mock.patch.object(target, name, value))
        self.app = app.App(app.parse_args(self.ARGS))
        self.app.recorder = GameRecorder(self.dir / "games")
        self.board, self.t = chess.Board(), 0
        self.frames(2)
        self.app.on_key(ord("s"))
        self.frames(app.CAL_FRAMES)

    def frames(self, n=20):
        for _ in range(n):
            self.t += 1
            self.app.process(position_image(self.board, SQMAP, seed=self.t))

    def play(self, *sans):
        """Moves on the real board, a hand passing over it."""
        self.app.hand.present = True
        self.frames(3)
        for san in sans:
            self.board.push_san(san)
        self.app.hand.present = False
        self.frames()

    @property
    def moves(self):
        return [m.uci() for m in self.app.session.game.move_stack]

    def drag(self, a, b):
        self.app.editor.result = tuple(self.app.session.inv_map[chess.parse_square(x)]
                                       for x in (a, b))
        self.app._take_correction()


class ByDiff(Table):
    def test_a_short_game(self):
        self.assertEqual(self.app.session.orient, (False, True))
        self.play("e4")
        self.play("d5")
        self.play("exd5")
        self.assertEqual(self.moves, ["e2e4", "d7d5", "e4d5"])
        self.assertEqual(self.app.hot, [])
        pgn = (self.app.recorder.folder / "game.pgn").read_text()
        self.assertIn("1. e4 d5 2. exd5", pgn)

    def test_nothing_is_read_under_a_hand(self):
        self.board.push_san("e4")
        self.app.hand.present = True
        self.frames(30)
        self.assertEqual(self.moves, [])

    def test_undo_is_not_undone_by_the_same_picture(self):
        self.play("e4")
        self.app.on_key(ord("u"))
        self.frames(40)
        self.assertEqual(self.moves, [])

    def test_after_undo_a_different_move_is_read(self):
        self.play("e4")
        self.app.on_key(ord("u"))
        self.board = chess.Board()                # the piece goes back...
        self.play()
        self.play("e4")                           # ...and the same move is replayed
        self.assertEqual(self.moves, ["e2e4"])

    def test_a_new_game_must_be_asked_twice(self):
        self.play("e4")
        self.app.on_key(ord("s"))
        self.frames(app.CAL_FRAMES + 2)
        self.assertEqual(self.moves, ["e2e4"])
        old = self.app.recorder.folder
        self.board = chess.Board()
        with mock.patch.object(app, "CONFIRM_S", 1e9):
            self.app.on_key(ord("s"))
            self.app.on_key(ord("s"))
        self.frames(app.CAL_FRAMES + 2)
        self.assertEqual(self.moves, [])
        self.assertIn("1. e4", (old / "game.pgn").read_text())

    def test_the_tracker_overlay_is_not_measured_or_saved(self):
        self.assertFalse((self.app.rect[:30, :190] == 255).any())

    def test_a_correction_keeps_what_the_system_had_seen(self):
        """flagged_squares was empty in every correction ever saved."""
        with mock.patch.object(app, "find_move",
                               lambda *a, **k: (None, 5.0, "ambiguous: e3 vs e4",
                                                chess.Move.from_uci("e2e3"))):
            self.play("e4")
            self.app.on_key(ord("e"))
            self.frames(5)
        self.drag("e2", "e4")
        self.assertEqual(self.moves, ["e2e4"])
        line = (self.dir / "corrections" / "corrections.jsonl").read_text()
        case = json.loads(line)
        self.assertEqual(case["flagged_squares"], ["e2", "e4"])
        self.assertEqual(case["note"], "ambiguous: e3 vs e4")
        self.assertEqual(case["candidate"], "e2e3")
        self.assertFalse(self.app.editor.active)
        self.frames()
        self.assertEqual(self.moves, ["e2e4"])


class ByClassifier(Table):
    def setUp(self):
        super().setUp()
        self.app.classifier = PerfectClassifier()

    def test_moves_and_catching_up(self):
        self.play("e4")
        self.play("d5", "exd5")                   # two at once
        self.play("Qxd5")
        self.assertEqual(self.moves, ["e2e4", "d7d5", "e4d5", "d8d5"])
        log = [json.loads(x) for x in (self.dir / "log.jsonl").read_text().splitlines()]
        self.assertEqual([x["registered"] for x in log], ["e4", "d5 exd5", "Qxd5"])
        self.assertTrue(all(x["registered"] == x["classifier"] for x in log))
        self.app.on_key(ord("u"))
        self.app.on_key(ord("u"))
        self.assertEqual(self.moves, ["e2e4"])    # d5 and exd5 went together

    def test_a_missing_model_falls_back_to_the_diff(self):
        self.app.classifier.error = "out of memory"
        self.assertEqual(self.app.reader, "diff")
        self.play("e4")
        self.assertEqual(self.moves, ["e2e4"])


class Arguments(unittest.TestCase):
    def test_an_unknown_flag_is_an_error(self):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            app.parse_args(["--vision-move"])

    def test_all(self):
        a = app.parse_args(["2", "--classifier", "--stockfish=/x", "--eval-depth", "9"])
        self.assertEqual((a.device, a.classifier, a.stockfish, a.eval_depth), (2, True, "/x", 9))


if __name__ == "__main__":
    unittest.main()
