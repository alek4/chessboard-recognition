import os
import sys
import time
import unittest
from pathlib import Path

import chess

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from chessvision import engine as eng   # noqa: E402

FAKE = ROOT / "tests" / "fake_uci.py"


def wait(cond, timeout=10):
    t = time.time()
    while time.time() - t < timeout:
        if cond():
            return True
        time.sleep(0.02)
    return False


class Mapping(unittest.TestCase):
    def test_share_and_label(self):
        self.assertAlmostEqual(eng.white_share(0), 0.5)
        self.assertGreater(eng.white_share(300), 0.65)
        self.assertEqual(eng.white_share(0, 3), 1.0)
        self.assertEqual(eng.white_share(0, -2), 0.0)
        self.assertEqual(eng.label(35), "+0.35")
        self.assertEqual(eng.label(None, -3), "-#3")


class Watcher(unittest.TestCase):
    def setUp(self):
        os.chmod(FAKE, 0o755)
        eng.STEP_SECONDS = 0.05
        self.w = eng.EvalWatcher(sys.executable + " " + str(FAKE), 12)
        # popen_uci takes a command list: point it at the interpreter + script
        self.w.path = [sys.executable, str(FAKE)]
        self.w.available = True

    def tearDown(self):
        self.w.stop()

    def test_ladder_is_cut_at_max_level(self):
        self.assertEqual(self.w.ladder, [0, 3, 6, 9, 12])

    def test_unavailable_without_stockfish(self):
        w = eng.EvalWatcher("/nonexistent/stockfish")
        self.assertFalse(w.enable())
        self.assertIn("not found", w.error)

    def test_climbs_to_the_top_level_and_restarts_on_a_new_position(self):
        self.w.enable()
        fen = chess.Board().fen()
        self.w.set_position(fen)
        self.assertTrue(wait(lambda: (self.w.result(fen) or (0,))[0] == 12))
        cp = self.w.result(fen)[1]
        self.assertEqual(cp, 120)
        fen2 = chess.Board("8/8/8/8/8/8/8/K1k5 w - - 0 1").fen()
        self.w.set_position(fen2)
        self.assertIsNone(self.w.result(fen2))         # nothing known yet for the new one
        self.assertTrue(wait(lambda: self.w.result(fen2) is not None))

    def test_checkmate_needs_no_engine_search(self):
        self.w.enable()
        fen = chess.Board("7k/6Q1/6K1/8/8/8/8/8 b - - 0 1").fen()
        self.w.set_position(fen)
        self.assertTrue(wait(lambda: self.w.result(fen) is not None))
        self.assertEqual(self.w.result(fen)[2], 1)

    def test_disable_and_enable_again(self):
        self.w.enable()
        self.assertFalse(self.w.toggle())
        self.assertTrue(self.w.toggle())
        fen = chess.Board().fen()
        self.w.set_position(fen)
        self.assertTrue(wait(lambda: self.w.result(fen) is not None))


if __name__ == "__main__":
    unittest.main()
