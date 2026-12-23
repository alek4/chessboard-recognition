"""
Evaluation bar: Stockfish judging the current position, out of the way.

Stockfish runs as its own process (so on its own core, at low priority, one
search thread) and a small worker thread talks to it; the main loop and the
vision models never wait for it: `set_position()` and `result()` only touch a
lock.

Each position gets one full-strength search that deepens for as long as the
position stays on the board, up to `max_depth`; every depth reached is
published, so a rough number is there at once and only gets better. (Not a
ladder of Skill Levels: those make Stockfish PLAY worse, picking weaker moves
on purpose, and the score of a weaker move can be plain wrong.)
"""
import math
import os
import shutil
import threading

import chess
import chess.engine

MAX_DEPTH = 24
MAX_SECONDS = 60.0       # give up deepening a position after this long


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
    def __init__(self, path=None, max_depth=MAX_DEPTH):
        self.path = find_stockfish(path)
        self.max_depth = max(1, int(max_depth))
        self.available = self.path is not None
        self.enabled = False
        self.error = ""
        self._lock = threading.Lock()
        self._wake = threading.Event()
        self._thread = None
        self._stopper = threading.Event()
        self._fen = None                   # the position wanted
        self._result = None                # (fen, depth, cp, mate)
        self._analysis = None              # the search in progress, to interrupt it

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
            self._interrupt()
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
        self._interrupt()

    def _interrupt(self):
        """Ends the current search: there is something else to do."""
        with self._lock:
            analysis = self._analysis
        if analysis is not None:
            try:
                analysis.stop()
            except chess.engine.EngineError:
                pass                       # the engine is gone: _run reports it
        self._wake.set()

    def result(self, fen):
        """(depth, cp, mate) for `fen`, or None while nothing is known yet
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
        done = None                        # the position already searched
        try:
            while not stopper.is_set():
                with self._lock:
                    fen = self._fen
                if fen is None or fen == done:
                    self._wake.wait(0.5)
                    self._wake.clear()
                    continue
                board = chess.Board(fen)
                if board.is_game_over():
                    self._publish_result(fen, board)
                else:
                    self._search(engine, fen, board, stopper)
                done = fen
        except Exception as e:
            self.error = f"stockfish stopped: {e}"
        finally:
            try:
                engine.quit()
            except Exception:
                pass

    def _search(self, engine, fen, board, stopper):
        limit = chess.engine.Limit(depth=self.max_depth, time=MAX_SECONDS)
        with engine.analysis(board, limit) as analysis:
            with self._lock:
                self._analysis = analysis
            try:
                for info in analysis:
                    if stopper.is_set() or self._fen != fen:
                        break              # moved on while thinking
                    if ("score" not in info or "depth" not in info
                            or info.get("lowerbound") or info.get("upperbound")):
                        continue           # not a finished depth
                    score = info["score"].white()
                    self._set(fen, info["depth"], score.score(), score.mate())
            finally:
                with self._lock:
                    self._analysis = None

    def _publish_result(self, fen, board):
        if board.is_checkmate():
            self._set(fen, self.max_depth, None, -1 if board.turn else 1)
        else:
            self._set(fen, self.max_depth, 0, None)

    def _set(self, fen, depth, cp, mate):
        with self._lock:
            self._result = (fen, depth, cp, mate)
