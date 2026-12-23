"""
Evaluation bar: Stockfish judging the current position, out of the way.

Stockfish runs as its own process (so on its own core, at low priority, one
search thread) and a small worker thread talks to it; the main loop and the
vision models never wait for it: `set_position()` and `result()` only touch a
lock.

For each new position the worker starts at a low engine level (a quick,
rough number) and, as long as the position does not change, climbs the ladder
one level at a time up to `max_level`, publishing the evaluation after every
step. A new position restarts the climb from the bottom. The "level" is
Stockfish's Skill Level (0-20).
"""
import math
import os
import shutil
import threading

import chess
import chess.engine

LEVELS = (0, 3, 6, 9, 12, 15, 18, 20)     # the ladder, cut at max_level
STEP_SECONDS = 0.35                        # search time of each level
MATE_CP = 10000


def find_stockfish(path=None):
    """The Stockfish executable (the given path, or on PATH), or None."""
    if path:
        return path if shutil.which(path) else None
    return shutil.which("stockfish")


def white_share(cp, mate=None):
    """0..1 share of the bar for White: a logistic of the centipawns (the
    usual 'winning chances' curve), 1 / 0 when White / Black mates."""
    if mate is not None:
        return 1.0 if mate > 0 else 0.0
    return 1.0 / (1.0 + math.exp(-cp / 400.0))


def label(cp, mate=None):
    if mate is not None:
        return f"#{abs(mate)}" if mate > 0 else f"-#{abs(mate)}"
    return f"{cp / 100:+.2f}"


class EvalWatcher:
    def __init__(self, path=None, max_level=20):
        self.path = find_stockfish(path)
        self.max_level = max(0, min(20, int(max_level)))
        self.ladder = [l for l in LEVELS if l < self.max_level] + [self.max_level]
        self.available = self.path is not None
        self.enabled = False
        self.error = ""
        self._lock = threading.Lock()
        self._wake = threading.Event()
        self._thread = None
        self._stopper = threading.Event()
        self._fen = None                   # the position wanted
        self._result = None                # (fen, level, cp, mate)

    # -- main-loop side (never blocks) ---------------------------------

    def enable(self, on=True):
        if on and not self.available:
            self.error = "stockfish not found (install it or --stockfish=PATH)"
            return False
        if on and not self.enabled:
            self.error = ""
            self.enabled = True
            self._stopper = threading.Event()
            self._thread = threading.Thread(target=self._run,
                                            args=(self._stopper,), daemon=True)
            self._thread.start()
        elif not on and self.enabled:
            self.enabled, self.error = False, ""
            self._stopper.set()            # the thread closes the engine and ends
            self._wake.set()
            self._thread = None
            with self._lock:
                self._result = None
        return self.enabled

    def toggle(self):
        return self.enable(not self.enabled)

    def set_position(self, fen):
        if not self.enabled:
            return
        with self._lock:
            if fen == self._fen:
                return
            self._fen = fen
        self._wake.set()

    def result(self, fen):
        """(level, cp, mate) for `fen`, or None while nothing is known yet
        (an evaluation of another position is never returned)."""
        with self._lock:
            r = self._result
        return (r[1], r[2], r[3]) if r and r[0] == fen else None

    def stop(self):
        self.enable(False)

    # -- worker --------------------------------------------------------

    def _open(self):
        def lower_priority():
            try:
                os.nice(10)
            except OSError:
                pass
        engine = chess.engine.SimpleEngine.popen_uci(
            self.path, preexec_fn=lower_priority)
        engine.configure({"Threads": 1, "Hash": 64})
        return engine

    def _run(self, stopper):
        try:
            engine = self._open()
        except Exception as e:
            self.error = f"stockfish failed to start: {e}"
            self.enabled = False
            return
        try:
            level_idx, fen = 0, None
            while not stopper.is_set():
                with self._lock:
                    wanted = self._fen
                if wanted is None:
                    self._wake.wait(0.2)
                    self._wake.clear()
                    continue
                if wanted != fen:
                    fen, level_idx = wanted, 0
                if level_idx >= len(self.ladder):
                    self._wake.wait(0.5)    # at the top: idle until a new position
                    self._wake.clear()
                    continue
                board = chess.Board(fen)
                if board.is_game_over():
                    self._publish(fen, self.max_level, board)
                    level_idx = len(self.ladder)
                    continue
                level = self.ladder[level_idx]
                engine.configure({"Skill Level": level})
                info = engine.analyse(board, chess.engine.Limit(time=STEP_SECONDS))
                with self._lock:
                    if self._fen != fen:    # moved on while thinking: drop it
                        continue
                score = info["score"].white()
                self._set(fen, level, score.score(), score.mate())
                level_idx += 1
        except Exception as e:
            self.error = f"stockfish stopped: {e}"
        finally:
            try:
                engine.quit()
            except Exception:
                pass

    def _publish(self, fen, level, board):
        if board.is_checkmate():
            self._set(fen, level, None, -1 if board.turn else 1)
        else:
            self._set(fen, level, 0, None)

    def _set(self, fen, level, cp, mate):
        with self._lock:
            self._result = (fen, level, cp, mate)
