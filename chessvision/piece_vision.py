"""
Independent check of the game's position with LocateAnything, and (vision
mode) the reading of moves from it.

A vision-language model (run by piece_server.py in its own interpreter,
.venv-locany) looks at the rectified board and says which squares hold a
white / black piece. After every move the observed occupancy is compared with
what python-chess expects, and a disagreement is reported instead of silently
carrying a wrong position forward.

The model is slow (~0.6 s a pass) and misses about a third of the pieces on
any single look, but what it reports is reliable. So:
  - it looks only when the board is locked and still, and the position
    changed (a move was committed, or the image differs from the last look);
  - detections accumulate over looks; a square whose appearance changed
    loses its detections and is looked at afresh;
  - a MISSING piece is never an alarm (recall is partial); an EXTRA piece
    on an empty square or a WRONG COLOUR is, once seen on two looks.

This module owns the process, the schedule of the looks and the votes. The
rest is next door: piece_mapping.py (boxes to squares), move_scoring.py
(which move explains the votes), vision_report.py and vision_debug.py (the
same, for people).
"""
import json
import os
import queue
import struct
import subprocess
import threading
import time
from pathlib import Path

import chess
import cv2
import numpy as np

from . import vision_debug
from .board_tracker import rectify_to_template
from .geometry import unit_lean
from .move_scoring import (MAX_LOOKS, MIN_HITS, MIN_LOOKS, Evidence, compare,
                           decide, discrepancy, fit, san_seq, search)
from .paths import ROOT, SERVER_LOG, VISION_CASES, VISION_TRACE
from .piece_mapping import (ROI_LOOKS, assign_squares, blur_gray,
                            changed_squares, choose_model, color_of, roi_window)
from .vision_report import report as reading_report

QUERIES = ["white chess piece", "black chess piece"]
CALIB_LOOKS = 6       # full-board looks on the start position to choose the base-point model
CALIB_TIMEOUT = 40.0  # s (from the first look)


class PieceVerifier:
    """Client side: owns the server process, the look schedule and the
    accumulated occupancy. update() is cheap and never blocks."""

    def __init__(self, passes="560:fast,640:fast,480:hybrid", refine=3,
                 vision=False, trace=False):
        # vision=True (reading moves): ONE pass per look, rotating through
        # `passes`, and looks continue only while the move is undecided.
        # vision=False (verifying): every look merges all the passes, with
        # a few extra refinement looks.
        self.passes, self.refine, self.vision = passes, refine, vision
        # trace: print EVERY reading's full report to the console (the
        # decisions are always printed; everything goes to vision_trace.log)
        self.trace, self._trace_file = trace, None
        self._gaveup_gen = -1
        self.n_passes = len(passes.split(","))
        self.undecided = False    # vision mode: keep looking
        self._seq = 0
        self.available = self.ready = self.busy = False
        self.state = {}           # {(r, c): (colour, box, area)}
        self.votes = {}           # {(r, c): {"w": n, "b": n, "?": n}} over all passes
        self.born = {}            # {(r, c): the change (generation) its votes first appeared in}
        self.gen_votes = {}       # like votes, but only what was seen since the last change
        self._want_confirm = False  # a touched piece is waiting to be recognised
        self.verified_fen = None  # position the last finished look belongs to
        self.last_dt = 0.0
        self.looks = 0
        self.proc = None
        self._lines = queue.Queue()
        self._job = None          # (rect, corners, fen) of the look in flight
        self._ref_gray = None     # image `state` was last confirmed on
        self._looked_gray = None  # blurred gray of the last submitted look
        self.n_changed = 0        # squares that changed since that look
        self.gate = ""            # why no look is being taken (shown in the debug view)
        self._last_fen = None     # position at the last submitted look
        self._refine_left = 0
        self._force = False
        self._log = None
        self._generation = 0      # bumped whenever the scene changed since the last look
        self.gen_looks = 0        # finished looks of the current generation
        self._gen_t0 = time.time()
        self._ver = 0             # bumped whenever the votes change
        self._read_cache = None   # (key, result) of the last read_move
        self._reported_gen = -1
        self.leftover = False     # the last take was only the start of the best hypothesis
        self._weak_ok = True      # a best guess may be registered (once per change)
        # what the debug view shows
        self.last_boxes = []      # boxes of the last look, in rectified px
        self.last_window = None   # crop used by the last look (or None: whole board)
        self.last_look_t = 0.0
        self.last_pass = 0
        self._job_mode = 0
        self.dbg = {"state": "", "rank": [], "margin": 0.0, "need": 0.0,
                    "best": (), "taken": ()}
        self._before_rect = None          # the board as it was before the current change
        self._last_report = ""            # the latest full report (saved with a case)
        self.assign_model = None          # base-point model (None = the default)
        self.model_name = "default (lean x0.3)"
        self._calib = None                # start-position calibration in progress
        self._job_calib = False

    # ------------------------------------------------------------ process
    def start(self):
        py = Path(os.environ.get("LOCANY_PYTHON", ROOT / ".venv-locany/bin/python"))
        repo = ROOT / "third_party/eagle/Embodied"
        if not py.exists() or not repo.exists():
            print(f"Piece verifier unavailable: need {py} and {repo} "
                  "(see the README for the setup).")
            return
        self._log = open(SERVER_LOG, "w")
        self._trace_file = open(VISION_TRACE, "w")
        self.proc = subprocess.Popen(
            [str(py), "-u", "-m", "chessvision.piece_server", "--repo", str(repo),
             "--queries", json.dumps(QUERIES), "--passes", self.passes,
             # bounds the rare runaway generation (seen: a 5 s look)
             "--max-tokens", "400"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self._log,
            cwd=ROOT)
        threading.Thread(target=self._read, daemon=True).start()
        self.available = True
        print("Piece verifier: loading the model (log: data/piece_server.log)...")

    def _read(self):
        for line in self.proc.stdout:
            self._lines.put(line.decode().strip())

    def stop(self):
        if self.proc is not None:
            try:
                self.proc.stdin.write(struct.pack("<III", 0, 0, 0))
                self.proc.stdin.flush()
                self.proc.wait(timeout=2.0)
            except Exception:
                self.proc.kill()
        if self._log:
            self._log.close()
        if self._trace_file:
            self._trace_file.close()

    # ------------------------------------------------------------- results
    def _drain(self):
        while True:
            try:
                line = self._lines.get_nowait()
            except queue.Empty:
                return
            if line == "ready":
                self.ready = True
                print("Piece verifier: model ready.")
                continue
            try:
                msg = json.loads(line)
            except ValueError:
                continue
            self.busy = False
            self._integrate(msg["boxes"], msg["dt"])

    def _integrate(self, boxes, dt):
        rect, corners, fen, gen, window = self._job
        if self._job_calib:                    # a calibration look: not evidence
            self._job_calib = False
            if self._calib is not None:
                self._calib["looks"].append(list(boxes))
                self._calib["lean"] = unit_lean(corners)
            return
        gray = blur_gray(rect)
        if self._ref_gray is not None:
            for rc in changed_squares(self._ref_gray, gray):
                self.state.pop(rc, None)
                self.votes.pop(rc, None)
                self.born.pop(rc, None)
        if window is not None:
            # boxes are in the crop's pixels; only the squares the crop is
            # about may be updated (pieces leaning in from outside are not
            # judged here)
            x0, y0, _, _, r0, r1, c0, c1 = window
            boxes = [(l, a + x0, b + y0, c + x0, d + y0) for l, a, b, c, d in boxes]
        self.last_boxes, self.last_window = boxes, window
        self.last_look_t, self.last_pass = time.time(), self._job_mode
        if self._trace_file:
            seen = " ".join(f"{color_of(l)}({int(a)},{int(b)},{int(c)},{int(d)})"
                            for l, a, b, c, d in boxes)
            self._trace_file.write(f"[look {self.looks + 1}: {len(boxes)} boxes "
                                   f"(colour, x1,y1,x2,y2 in rect px)] {seen}\n")
            self._trace_file.flush()
        new = assign_squares(boxes, unit_lean(corners), self.assign_model)
        if window is not None:
            new = {rc: v for rc, v in new.items()
                   if r0 <= rc[0] <= r1 and c0 <= rc[1] <= c1}
        added = len(set(new) - set(self.state))
        self._ver += 1
        for rc, (col, box, area) in new.items():
            if rc not in self.votes:
                self.born[rc] = self._generation
            v = self.votes.setdefault(rc, {"w": 0, "b": 0, "?": 0})
            v[col] += 1
            if gen == self._generation:
                g = self.gen_votes.setdefault(rc, {"w": 0, "b": 0, "?": 0})
                g[col] += 1
            # the colour shown is the majority, not the last pass's opinion
            new[rc] = (max(v, key=v.get), box, area)
        self.state.update(new)
        self._ref_gray = gray
        self.verified_fen, self.last_dt, self.looks = fen, dt, self.looks + 1
        if gen == self._generation:
            self.gen_looks += 1
        # The model misses different pieces on each look: while a fresh
        # frame still adds squares, look again (bounded).
        if added and self._refine_left > 0 and not self.vision:
            self._refine_left -= 1
            self._force = True

    # ---------------------------------------------------------- calibration
    def start_calibration(self, game, sqmap):
        """At the start of the game the position is KNOWN, so how the pieces
        are mapped to squares can be measured instead of assumed: a few
        full-board looks on the still start position, then each candidate
        base-point model is scored against the true squares and the best
        one is kept (the "phantom" pieces seen on a neighbour square of a
        tall piece come from exactly this). It runs only before the first
        move and is dropped the moment anything on the board changes, so
        it never delays reading a move."""
        if not self.available:
            return
        inv = {sq: rc for rc, sq in sqmap.items()}
        truth = {inv[sq]: ("w" if p.color else "b")
                 for sq, p in game.piece_map().items()}
        if len(truth) != 32:
            return                                   # not the start position
        self._calib = dict(truth=truth, looks=[], lean=None, ref_gray=None, t0=None)
        self.dbg["state"] = "calibrating how pieces map to squares"

    def _calibrate_step(self, rect, corners, gray, look_ok):
        c = self._calib
        if c["ref_gray"] is not None and changed_squares(c["ref_gray"], gray):
            self._abort_calibration("something moved on the board")
            return
        if c["t0"] is not None and time.time() - c["t0"] > CALIB_TIMEOUT:
            self._abort_calibration("it took too long")
            return
        if self.busy or not look_ok:
            return
        if c["ref_gray"] is None:
            c["ref_gray"], c["t0"] = gray, time.time()
        if len(c["looks"]) >= CALIB_LOOKS:
            self._finish_calibration()
            return
        mode = (len(c["looks"]) % self.n_passes) + 1
        if not self._send(rect, mode):
            return
        self._job = (rect.copy(), corners.copy(), "calibration", self._generation, None)
        self._job_mode, self._job_calib, self.busy = mode, True, True

    def _abort_calibration(self, why):
        # _job_calib stays set: a look still in flight is dropped on arrival
        self._calib = None
        self._emit(f"=== CALIBRATION dropped ({why}): keeping the {self.model_name} model",
                   console=True)

    def _finish_calibration(self):
        c, self._calib = self._calib, None
        self.assign_model, self.model_name, text = choose_model(
            c["looks"], c["truth"], c["lean"])
        self._emit(text, console=True)

    # -------------------------------------------------------------- driving
    def look_again(self):
        """Forget nothing, but look at the next still frame regardless."""
        self._force, self._refine_left = True, self.refine

    def _send(self, image, mode):
        """One request to the server. False (and the verifier off) if it died."""
        try:
            self.proc.stdin.write(struct.pack("<III", *image.shape[:2], mode)
                                  + image.tobytes())
            self.proc.stdin.flush()
            return True
        except OSError:
            print("Piece verifier: server died, see piece_server.log")
            self.available = False
            return False

    def update(self, raw, corners, look_ok, fen, hot=(), gate=""):
        """Call every frame with the ORIGINAL camera frame (no overlay), the
        tracked corners, whether the board is locked and still, the game's
        FEN and (vision mode) the squares the image diff flagged as changed.
        Submits a look when one is due."""
        if not self.available:
            return
        self._drain()
        if (self.proc.poll() is not None):
            print("Piece verifier: server died, see piece_server.log")
            self.available = False
            return
        self.gate = gate
        if not self.ready or corners is None:
            return
        # A move changes 2-4 squares of 64: the mean over the whole image
        # barely moves (~1 gray level), so "has the board changed" is
        # judged per square, like the red squares of app.py.
        rect = rectify_to_template(raw, corners)
        gray = blur_gray(rect)
        self.n_changed = (0 if self._looked_gray is None
                          else len(changed_squares(self._looked_gray, gray)))
        if self._calib is not None:
            self._calibrate_step(rect, corners, gray, look_ok)
            return
        if self.busy or not look_ok:
            return
        # Only while something is flagged does an undecided read ask for
        # more looks (otherwise a stale doubt would keep the GPU busy).
        if (self.vision and (self.undecided or self._want_confirm) and hot 
                and self.gen_looks < MAX_LOOKS):
            self._force = True
        # Vision mode reads moves: a committed move needs no new look.
        fen_changed = fen != self._last_fen and not self.vision
        changed = self._looked_gray is None or self.n_changed > 0
        if not (changed or fen_changed or self._force):
            return
        if changed or fen_changed:
            if self._job is not None:         # what the board looked like before
                self._before_rect = self._job[0]
            self._refine_left = self.refine   # a new position, not a refinement
            self._generation += 1
            self.gen_looks = 0
            self.gen_votes = {}
            self._want_confirm = False
            self._gen_t0 = time.time()
            self._weak_ok = True
        window = (roi_window(hot) if self.vision and self.gen_looks < ROI_LOOKS
                  else None)
        if window is not None:      # a crop at native size; the server rescales it
            x0, y0, x1, y1 = window[:4]
            image = np.ascontiguousarray(rect[y0:y1, x0:x1])
            mode = (self._seq % min(2, self.n_passes)) + 1
        else:
            image = rect
            mode = (self._seq % self.n_passes) + 1 if self.vision else 0
        self._seq += 1
        if not self._send(image, mode):
            return
        self._job = (rect.copy(), corners.copy(), fen, self._generation, window)
        self._job_mode = mode
        self._job_calib = False
        self._looked_gray, self._last_fen = gray, fen
        self.busy, self._force = True, False

    def report(self, game, sqmap):
        """(text, problems): a status fragment for the screen, and a hashable
        description of the alarms (to print only when they change)."""
        if not self.available:
            return "", ()
        if not self.ready:
            return "pieces: loading model", ()
        if self._calib is not None:
            return (f"pieces: calibrating ({len(self._calib['looks'])}/{CALIB_LOOKS})"
                    ", keep still"), ()
        if self.verified_fen != game.fen():
            return "pieces: looking" + ("..." if self.busy else ""), ()
        seen, expected, extra, wrong = compare(game, sqmap, self.state, self.votes)
        if extra or wrong:
            bits = ([f"extra piece on {','.join(extra)}"] if extra else []) + \
                   ([f"wrong colour on {','.join(wrong)}"] if wrong else [])
            return "pieces: CHECK " + "; ".join(bits), (tuple(extra), tuple(wrong))
        return f"pieces: ok ({seen}/{expected} seen)", ()

    # ------------------------------------------------------------ move reading
    def _observed(self, sqmap):
        """{chess square: votes} for the squares at least MIN_HITS passes saw."""
        obs = {}
        for rc, sq in sqmap.items():
            v = self.votes.get(rc)
            if v is not None and sum(v.values()) >= MIN_HITS:
                obs[sq] = v
        return obs

    def _note_rank(self, game, ranked):
        """Keep the leading distinct hypotheses (final positions) for the
        debug view."""
        seen, rank, moves = set(), [], []
        for score, bad, plies, pos in ranked:
            if pos in seen:
                continue
            seen.add(pos)
            rank.append((san_seq(game, plies), score, bad))
            moves.append(plies)
            if len(rank) == 6:
                break
        self.dbg["rank"] = rank
        self.dbg["rank_plies"], self.dbg["rank_fen"] = moves, game.fen()

    def ranked_plies(self, game, index):
        """The moves of the index-th hypothesis of the debug panel (0 = the
        first), for registering it by hand when the picture cannot settle it
        (a square hidden behind a tall piece). None if the ranking does not
        belong to the current position."""
        if self.dbg.get("rank_fen") != game.fen():
            return None
        moves = self.dbg.get("rank_plies", [])
        return list(moves[index]) if 0 <= index < len(moves) else None

    def _emit(self, text, console):
        if self._trace_file:
            self._trace_file.write(text + "\n\n")
            self._trace_file.flush()
        if console:
            print(text)

    def position_matches(self, game, sqmap, min_recall=0.4):
        """Is the board, as the model sees it, the game's position?
        True / False, or None while there are not enough looks yet (and
        more are asked for). Used to tell a change of light from a move."""
        if self.gen_looks < MIN_LOOKS:
            self.undecided = True
            return None
        seen, expected, extra, wrong = compare(game, sqmap, self.state, self.votes)
        return not extra and not wrong and seen >= min_recall * expected

    def still_there(self, game, sqmap, squares):
        """Has the model recognised, SINCE the board last changed, the game's
        own piece on every one of `squares`? This is what tells a touched
        piece from a capture (both flag only occupied squares) and from a move
        whose arrival the diff missed: not having seen a contradiction is no
        proof, the model misses a third of the pieces. Asks for more looks
        while the answer is no."""
        ok = bool(squares)
        for rc in squares:
            piece, v = game.piece_at(sqmap[rc]), self.gen_votes.get(rc)
            if piece is None or v is None:
                ok = False
                break
            mine, other = ("w", "b") if piece.color else ("b", "w")
            if v[mine] < MIN_HITS or v[other]:
                ok = False
                break
        self._want_confirm = not ok
        return ok

    def save_case(self, game, sqmap, hot, note):
        """Keep a move the system could not settle, or that was registered by
        hand, for study: the board before and after (rectified), the flagged
        squares and the full report, in vision_cases/. The trace log has the
        numbers but not the pictures."""
        if self._job is None:
            return None
        folder = VISION_CASES / f"{time.strftime('%Y%m%d_%H%M%S')}_change{self._generation}"
        folder.mkdir(parents=True, exist_ok=True)
        if self._before_rect is not None:
            cv2.imwrite(str(folder / "before.png"), self._before_rect)
        cv2.imwrite(str(folder / "after.png"), self._job[0])
        names = sorted(chess.square_name(sqmap[rc]) for rc in hot)
        (folder / "case.txt").write_text(
            f"{note}\nflagged squares (red): {', '.join(names) or 'none'}\n"
            f"game: {game.fen()}\n\n{self._last_report}\n")
        print(f"Case saved: {folder.relative_to(ROOT)} ({note})")
        return folder

    def committed(self):
        """A move was just registered: until the board physically changes
        again, only a clear reading may register another one (a weak guess
        is allowed once per change, so a wrong guess cannot snowball)."""
        self._weak_ok = self.leftover
        self.leftover = False

    def _evidence(self, game, sqmap, hot, soft_hot, spill, strong):
        """What is known about the current change, in chess squares."""
        hot = frozenset(sqmap[rc] for rc in hot)
        return Evidence(
            before=game.piece_map(),
            obs=self._observed(sqmap),
            soft={sq: self.votes[rc] for rc, sq in sqmap.items()
                  if rc in self.votes and sum(self.votes[rc].values()) >= 1},
            hot=hot,
            soft_hot=frozenset(sqmap[rc] for rc in soft_hot) - hot,
            fresh=frozenset(sq for rc, sq in sqmap.items()
                            if self.born.get(rc) == self._generation),
            strong=frozenset(sqmap[rc] for rc in strong),
            spill=spill)

    def read_move(self, game, sqmap, hot=(), soft_hot=(), spill=None, strong=(),
                  excluded=frozenset()):
        """Which legal move(s) -- or none -- explain the observed pieces.

        Returns (plies, margin, why, guess): `plies` is a list of 1-3 moves
        to register, or None for "nothing to register"; it never asks for
        a confirmation. A hypothesis is taken as soon as it leads the
        runner-up clearly; while it does not, more looks are taken, and once
        MAX_LOOKS are spent the best hypothesis is taken anyway -- once per
        physical change. See move_scoring.search() and decide().

        hot       squares the diff flagged
        soft_hot  squares it saw clearly but the spill-shadow discount hid
        strong    squares far above the threshold: a piece really came or left
        spill     the direction a tall piece's overhang falls (dfile, drank)
        excluded  positions the user has undone: never read again"""
        if not self.ready:
            self.dbg["state"] = "model loading"
            return None, 0.0, "pieces: loading model", None
        if self._calib is not None:
            self.undecided = False
            self.dbg["state"] = "calibrating how pieces map to squares"
            return None, 0.0, "pieces: calibrating", None
        if self.gen_looks < MIN_LOOKS:
            self.undecided = True
            self.dbg["state"] = (f"collecting looks ({self.gen_looks}/{MIN_LOOKS}"
                                 " needed before reading a move)")
            return None, 0.0, f"pieces: looking ({self.gen_looks}/{MIN_LOOKS})", None
        ev = self._evidence(game, sqmap, hot, soft_hot, spill, strong)
        exhausted = self.gen_looks >= MAX_LOOKS
        excluded = frozenset(excluded)
        key = (game.fen(), self._ver, ev.hot, ev.soft_hot, ev.strong, spill,
               exhausted, self._weak_ok, self._generation, excluded)
        if self._read_cache is not None and self._read_cache[0] == key:
            self.undecided, result = self._read_cache[1]
            return result
        ranked = search(game, lambda g: fit(g, ev), lambda: discrepancy(ev), excluded)
        d = decide(game, ev, ranked, exhausted, self._weak_ok)
        self._note_rank(game, ranked)
        # The best hypothesis was longer than what is registered (Nc3 Bb4,
        # only Nc3 usable): the rest is still on the board and must stay
        # readable (see committed(), and the session's partial reference).
        self.leftover = (bool(d.take) and len(d.best) > len(d.take)
                         and d.best[:len(d.take)] == d.take)
        self.dbg.update(margin=d.margin, need=d.need, best=d.best, taken=d.take,
                        state=self._describe(d))
        gave_up = (exhausted and not d.take and bool(d.best)
                   and self._gaveup_gen != self._generation)
        if gave_up:
            self._gaveup_gen = self._generation
        self._last_report = reading_report(self, game, sqmap, ev, d)
        self._emit(self._last_report, console=self.trace or bool(d.take) or gave_up)
        if gave_up:
            self.save_case(game, sqmap, hot, "the system gave up on this change")
        if d.take:
            self._announce(game, d)
            result = (list(d.take), d.margin, "", d.take[0])
        else:
            why = (f"pieces: looking ({self.gen_looks}/{MAX_LOOKS})"
                   if d.undecided else "")
            result = (None, d.margin, why, d.best[0] if d.best else None)
        self._read_cache = (key, (d.undecided, result))
        self.undecided = d.undecided
        return result

    @staticmethod
    def _describe(d):
        """The state of a decision, for the debug window."""
        if d.take:
            return ("clear: registering" if d.margin >= d.need
                    else "looks spent: registering the best guess")
        if not d.exhausted and d.best:
            if d.waiting_rook:
                return "castling: the king has moved, waiting for the rook"
            if not d.supported:
                return "the arrival was not seen: taking more looks"
            if not d.hot_ok:
                return "the move does not touch the flagged squares: taking more looks"
        if d.undecided:
            return "unclear: taking more looks"
        return "looks spent, no clear move: nothing registered" if d.best else "no move"

    def _announce(self, game, d):
        if len(d.take) > 1:
            print("Vision: several moves explain the board, catching up:",
                  san_seq(game, d.take))
        if self._reported_gen != self._generation:
            self._reported_gen = self._generation
            weak = "" if d.margin >= d.need else " (best guess, not clear)"
            print(f"Vision read {len(d.take)} move(s) in "
                  f"{time.time() - self._gen_t0:.1f}s, {self.gen_looks} looks{weak}")

    def render_debug(self, game, sqmap, hot=()):
        """The debug window's image (vision_debug.py)."""
        return vision_debug.render(self, game, sqmap, hot)
