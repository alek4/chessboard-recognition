"""Reading moves from per-square probabilities (--classifier), and the thread
that produces them. No torch, no weights.
Run: .venv/bin/python -m unittest discover -s tests"""
import contextlib
import io
import sys
import threading
import time
import unittest
from pathlib import Path

import chess
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from chessvision import occupancy_reading as oc   # noqa: E402
from chessvision.square_classifier import ClassifierWorker, crops   # noqa: E402

SQMAP = {(r, c): chess.square(c, 7 - r) for r in range(8) for c in range(8)}


def seen(board, wrong=(), unsure=()):
    """What a good classifier says of `board`: `wrong` {square: class}
    overrides, `unsure` squares get equal probabilities."""
    out = {}
    for sq in chess.SQUARES:
        p = [0.02, 0.02, 0.02]
        p[dict(wrong).get(sq, oc.label_at(board, sq))] = 0.96
        out[sq] = tuple(np.log([1 / 3] * 3 if sq in unsure else p))
    return out


def squares(*names):
    return frozenset(chess.parse_square(n) for n in names)


class Reading(unittest.TestCase):
    def read(self, fen, played, hot, **kw):
        game = chess.Board(fen)
        real = game.copy()
        for san in played:
            real.push_san(san)
        r = oc.read(game, seen(real, kw.pop("wrong", ()), kw.pop("unsure", ())),
                    squares(*hot), **kw)
        return r, oc.san_seq(game, r.plies) if r.plies else None

    CAPTURE = "rnbqkbnr/ppp1pppp/8/3p4/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2"

    def test_moves(self):
        castle = "r3k2r/pppppppp/8/8/8/8/PPPPPPPP/R3K2R w KQkq - 0 1"
        for fen, san, hot in ((chess.STARTING_FEN, "e4", ("e2", "e4")),
                              (self.CAPTURE, "exd5", ("e4", "d5")),
                              (castle, "O-O", ("e1", "f1", "g1", "h1")),
                              (castle, "O-O-O", ("e1", "a1", "c1", "d1"))):
            self.assertEqual(self.read(fen, [san], hot)[1], san)

    def test_nothing_moved(self):
        r, san = self.read(self.CAPTURE, [], ("e4", "d5"))
        self.assertIsNone(san)
        self.assertTrue(r.unchanged)

    def test_a_flagged_square_that_contradicts_is_not_unchanged(self):
        r, san = self.read(chess.STARTING_FEN, [], ("e2",), wrong={chess.E2: oc.EMPTY})
        self.assertIsNone(san)
        self.assertFalse(r.unchanged)

    def test_two_moves_from_one_picture(self):
        self.assertEqual(self.read(chess.STARTING_FEN, ["e4", "e5"],
                                   ("e2", "e4", "e7", "e5"))[1], "e4 e5")

    def test_an_ambiguous_arrival_waits(self):
        r, san = self.read(chess.STARTING_FEN, ["e4"], ("e2", "e4"),
                           unsure=(chess.E3, chess.E4))
        self.assertIsNone(san)
        self.assertIn("or", r.why)

    def test_a_move_away_from_the_flagged_squares_is_refused(self):
        self.assertIsNone(self.read(chess.STARTING_FEN, ["e4"], ("a7",))[1])

    def test_one_error_elsewhere_does_not_stop_a_move(self):
        self.assertEqual(self.read(chess.STARTING_FEN, ["e4"], ("e2", "e4"),
                                   wrong={chess.H8: oc.EMPTY})[1], "e4")

    def test_an_undone_position_is_not_read_again(self):
        after = chess.Board()
        after.push_san("e4")
        self.assertIsNone(self.read(chess.STARTING_FEN, ["e4"], ("e2", "e4"),
                                    excluded={after.board_fen()})[1])

    def test_one_look_is_not_enough(self):
        self.assertIsNone(self.read(chess.STARTING_FEN, ["e4"], ("e2", "e4"), looks=1)[1])

    def test_incremental_score_equals_the_full_sum(self):
        game = chess.Board(self.CAPTURE)
        rng = np.random.default_rng(0)
        logp = {sq: tuple(np.log(rng.dirichlet([1, 1, 1]))) for sq in chess.SQUARES}
        scorer = oc._Scorer(game, logp)
        for m in list(game.legal_moves):
            game.push(m)
            labels = {sq: oc.label_at(game, sq) for sq in chess.SQUARES}
            score, bad = scorer(game)
            self.assertAlmostEqual(score, sum(logp[s][k] for s, k in labels.items()))
            self.assertEqual(bad, sum(scorer.contradicts(s, k) for s, k in labels.items()))
            game.pop()


class Worker(unittest.TestCase):
    def worker(self, model):
        w = ClassifierWorker(load=lambda: model)
        with contextlib.redirect_stdout(io.StringIO()):
            w.start()
            self.wait(lambda: w.ready or w.error)
        self.addCleanup(w.stop)
        return w

    def wait(self, cond):
        end = time.time() + 5
        while not cond():
            self.assertLess(time.time(), end, "timed out")
            time.sleep(0.005)

    def test_looks_are_averaged_and_reset(self):
        class Model:
            n = 0

            def predict(self, rect):
                Model.n += 1
                return np.full((8, 8, 3), float(Model.n))
        w = self.worker(Model())
        for n in (1, 2):
            w.submit(np.zeros((4, 4, 3), np.uint8))
            self.wait(lambda n=n: w.looks == n)
        logp, looks = w.seen(SQMAP)
        self.assertEqual((logp[chess.A1][0], looks), (1.5, 2))
        w.reset()
        self.assertEqual(w.seen(SQMAP), (None, 0))

    def test_a_look_from_before_the_reset_is_dropped(self):
        gate, started = threading.Event(), threading.Event()

        class Slow:
            def predict(self, rect):
                started.set()
                gate.wait(5)
                return np.full((8, 8, 3), float(rect.max()))
        w = self.worker(Slow())
        w.submit(np.zeros((4, 4, 3), np.uint8))
        started.wait(5)
        w.reset()
        w.submit(np.full((4, 4, 3), 7, np.uint8))
        gate.set()
        self.wait(lambda: w.looks == 1)
        self.assertEqual(w.seen(SQMAP)[0][chess.A1][0], 7.0)

    def test_a_failure_only_turns_it_off(self):
        class Broken:
            def predict(self, rect):
                raise RuntimeError("no memory")
        w = self.worker(Broken())
        with contextlib.redirect_stdout(io.StringIO()):
            w.submit(np.zeros((4, 4, 3), np.uint8))
            self.wait(lambda: w.error)
        self.assertFalse(w.ready)

    def test_crops(self):
        self.assertEqual(crops(np.zeros((480, 480, 3), np.uint8)).shape, (64, 112, 112, 3))


if __name__ == "__main__":
    unittest.main()
