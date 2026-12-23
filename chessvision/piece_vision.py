"""
Independent check of the game's position with LocateAnything.

chess_pieces.py never recognises pieces: it follows the game from the known
starting position and reads moves off the images. This module adds a second,
independent opinion: a vision-language model (run by piece_server.py in its
own interpreter, .venv-locany) looks at the rectified board and says which
squares hold a white / black piece. After every move the observed occupancy
is compared with what python-chess expects, and a disagreement is reported
instead of silently carrying a wrong position forward.

The model is slow (~3 s a look) and misses about a third of the pieces on
any single look, but what it reports is reliable. So:
  - it looks only when the board is locked and still, and the position
    changed (a move was committed, or the image differs from the last look);
  - each look merges several passes at different sizes (piece_server.py);
  - detections accumulate over looks; a square whose appearance changed
    (per-square image difference, the idea chess_pieces.py uses for moves)
    loses its detections and is looked at afresh; after a change it looks a
    few more times on fresh frames while that keeps adding pieces;
  - a MISSING piece is never an alarm (recall is partial); an EXTRA piece
    on an empty square or a WRONG COLOUR is, once seen on two looks.

Used by chess_pieces.py with --verify; the model's environment and the
Eagle checkout are expected at .venv-locany and third_party/eagle.
"""
import json
import os
import queue
import struct
import subprocess
import threading
import time
from pathlib import Path

import cv2
import numpy as np

from .paths import ROOT, SERVER_LOG, VISION_CASES, VISION_TRACE
from .board_tracker import (GRID_N, TEMPLATE_MARGIN, TEMPLATE_SIZE,
                           board_homography, rectify_to_template)

HERE = ROOT
SQUARE = (TEMPLATE_SIZE - 2 * TEMPLATE_MARGIN) / GRID_N
QUERIES = ["white chess piece", "black chess piece"]

SMALL = 120           # side of the thumbnail used for the change gate
CHANGE_EPS = 2.5      # mean gray diff from the last look to look again
SQUARE_CHANGE = 10.0  # mean gray diff of a square to drop its detections
ROI_SPAN = 5          # largest changed area (squares per side) looked at in a crop
ROI_PAD = 0.75        # squares of context around the changed area in a crop
ROI_LOOKS = 3         # crop looks before falling back to the whole board
H_HIT = 1.0           # reward: a square the hypothesis touches did change in the image
H_EXTRA = 1.5         # penalty: it touches a square that did NOT change (the diff is reliable about "nothing changed there")
H_UNEXPLAINED = 0.4   # penalty: a square changed that it does not touch
H_SOFT_HIT = 0.5      # reward: a touched square the diff saw clearly but the spill-shadow discount hid (see app.py)
H_OCC_UNEXPLAINED = 1.0  # penalty: a square holding a piece changed, outside every spill zone of the move
SPILL_REACH = 2       # squares a tall piece's overhang covers, along the lean direction
WEAK_MIN = 0.5        # a best guess below this lead is a coin flip: not registered
CLEAN_MARGIN = 1.0    # lead enough when the hypothesis contradicts nothing and "no move" does
CLEAN_MARGIN_2 = 2.0  # ... for several moves
MOVE_MARGIN_2 = 3.0   # lead needed to commit TWO moves at once
CALIB_LOOKS = 6       # full-board looks on the start position to choose the base-point model
VOTE_FULL = 4         # votes at which a square's evidence counts in full (2 votes count half)
CALIB_MARGIN = 1.0    # score a model needs over the original to replace it
CALIB_MIN_FOUND = 12  # start-position pieces a model must find to be believed
CALIB_TIMEOUT = 40.0  # s (from the first look)
PASS_COST = 1.0       # cost of "the side to move is out of sync": its move was never seen
PLY_COSTS = (0.3, 1.0, 1.5)   # cost of the 1st, 2nd, 3rd real move of a hypothesis:
                              # one move per change is the norm, catching up is the exception
W_SOFT = 0.5          # weight of a single sighting (below MIN_HITS) -- weak, but not nothing
PLY_COST = 0.3        # score cost per move of a hypothesis: shorter wins ties
MAX_DISC = 8          # largest disagreement (squares) a 3-move search is run on
MAX_LOOKS = 6         # looks on one position before giving up on a clear reading
MIN_LOOKS = 2         # looks on the new position before a move is read from it
MOVE_MARGIN = 2.0     # score lead of the best hypothesis over the runner-up
W_WRONG = 3.0         # penalty: a piece where the hypothesis has none / the other colour
W_STILL = 1.5         # penalty per sighting (max 2) of a piece the hypothesis moves away
W_MISS = 0.5          # penalty: the hypothesis has a piece the model did not see
MIN_HITS = 2          # passes that must report a piece before it can raise an alarm
MAX_PIECE_W = 1.9     # widest box (in squares) taken for a single piece
MAX_PIECE_H = 2.7     # tallest box (in squares) taken for a single piece
LEAN_REF = 0.12       # same constant as chess_pieces.py


def color_of(label):
    label = label.lower()
    return "w" if "white" in label else "b" if "black" in label else "?"


def lean_vector(corners):
    """Unit direction, in the rectified view, the pieces lean toward, scaled
    by how oblique the camera is (same logic as chess_pieces.lean_vector)."""
    tl, tr, br, bl = corners
    edges = np.linalg.norm(np.roll(corners, -1, axis=0) - corners, axis=1)
    persp = np.linalg.norm((tl + br) / 2 - (tr + bl) / 2) / edges.mean()
    H = board_homography(corners)
    center = np.float32([[[TEMPLATE_SIZE / 2, TEMPLATE_SIZE / 2]]])
    f = cv2.perspectiveTransform(center, H)
    back = cv2.perspectiveTransform(f - np.float32([0, 30]),
                                    np.linalg.inv(H)).reshape(2)
    d = back - center.reshape(2)
    n = np.linalg.norm(d)
    return np.zeros(2) if n < 1e-6 else d / n * min(1.0, persp / LEAN_REF)


def base_point(box, lean, model=None):
    """Where a detected piece stands: its box centre moved back toward the
    foot of the piece. `model` (chosen at the start of the game by
    calibration, see PieceVerifier.start_calibration) says how:
      None / "lean": away from the lean direction by k * box height
                     (the original behaviour, k = 0.3);
      "centre":      the box centre itself;
      "field":       h * a lean vector that varies over the board (radial
                     lean of the pieces seen from above), fitted."""
    x1, y1, x2, y2 = box
    cx, cy, h = (x1 + x2) / 2, (y1 + y2) / 2, y2 - y1
    mode = model["mode"] if model else "lean"
    if mode == "centre":
        return cx, cy
    if mode == "field":
        V = np.asarray(model["V"])
        vx, vy = V @ np.array([(cx - 240) / 240, (cy - 240) / 240, 1.0])
        return cx - h * vx, cy - h * vy
    k = model["k"] if model else 0.3
    return cx - lean[0] * k * h, cy - lean[1] * k * h


def assign_squares(boxes, lean, model=None):
    """boxes: (label, x1, y1, x2, y2) in rectified px -> {(r, c): (colour, box, area)}.
    The square of a piece is the one under its base point (base_point)."""
    occ = {}
    for label, x1, y1, x2, y2 in boxes:
        if (x2 - x1) > MAX_PIECE_W * SQUARE or (y2 - y1) > MAX_PIECE_H * SQUARE:
            # Not ONE piece: a hand, the whole board, or several pieces
            # stacked by the perspective that the model boxed together
            # (one such box votes for a single square, a phantom on the
            # others).
            continue
        bx, by = base_point((x1, y1, x2, y2), lean, model)
        c, r = int((bx - TEMPLATE_MARGIN) // SQUARE), int((by - TEMPLATE_MARGIN) // SQUARE)
        if not (0 <= r < GRID_N and 0 <= c < GRID_N):
            continue
        area = (x2 - x1) * (y2 - y1)
        if (r, c) not in occ or area > occ[(r, c)][2]:
            occ[(r, c)] = (color_of(label), (x1, y1, x2, y2), area)
    return occ


def blur_gray(rect):
    return cv2.GaussianBlur(cv2.cvtColor(rect, cv2.COLOR_BGR2GRAY),
                            (5, 5), 0).astype(np.float32)


def changed_squares(before, after):
    """Squares whose content differs between two rectified grays (global
    brightness drift removed): the pieces there are no longer trusted."""
    d = np.abs(after - before - np.median(after - before))
    out = []
    for r in range(GRID_N):
        for c in range(GRID_N):
            y, x = int(TEMPLATE_MARGIN + r * SQUARE), int(TEMPLATE_MARGIN + c * SQUARE)
            if d[y:y + int(SQUARE), x:x + int(SQUARE)].mean() > SQUARE_CHANGE:
                out.append((r, c))
    return out


def _cost(n_real, passed=False):
    """What a hypothesis pays for its moves (and for correcting the turn)."""
    return sum(PLY_COSTS[:n_real]) + (PASS_COST if passed else 0.0)


_NEIGH = {}


def neighbours(sq):
    """The squares next to `sq` (king distance 1)."""
    if not _NEIGH:
        import chess
        for q in chess.SQUARES:
            _NEIGH[q] = frozenset(chess.SquareSet(chess.BB_KING_ATTACKS[q]))
    return _NEIGH[sq]


def spill_zone(touched, spill):
    """Squares where a moved piece's own overhang may light up the diff: its
    squares, and SPILL_REACH squares further along the lean direction `spill`
    ((dfile, drank) in chess squares). Without a direction every neighbour
    counts, as before. A tall king leaving f5 and landing on f6 lights g5,
    h5, g6 and h6 as well -- a move that lands on g6 does not explain f6."""
    zone = set(touched)
    if not spill or spill == (0, 0):
        for t in touched:
            zone |= neighbours(t)
        return zone
    for t in touched:
        f, r = t % 8, t // 8
        for k in range(1, SPILL_REACH + 1):
            ff, rr = f + spill[0] * k, r + spill[1] * k
            if 0 <= ff < 8 and 0 <= rr < 8:
                zone.add(rr * 8 + ff)
    return zone


def diff_terms(before, pieces, touched, hot_sq, soft_hot, spill):
    """What the image diff says about a hypothesis: (score, parts). `soft_hot`
    are squares the diff saw clearly (raw score over the threshold) but that
    were discounted as the spill shadow of a neighbouring piece: an empty
    square right behind a piece is exactly where a pawn or bishop lands, and
    the discount hid e2-e4, Bf1-d3 and Bb4-e7 from the diff. They are not
    flagged, but a move landing there is no longer penalised for it."""
    soft_only = (touched & soft_hot) - hot_sq
    optional = castle_rook_squares(before, pieces, hot_sq)
    zone = spill_zone(touched, spill)
    hit = touched & hot_sq
    extra = (touched - hot_sq - soft_only) - optional
    unexplained = hot_sq - touched - zone
    score = (H_HIT * len(hit) + H_SOFT_HIT * len(soft_only)
             - H_EXTRA * len(extra)
             - sum(H_OCC_UNEXPLAINED if sq in before else H_UNEXPLAINED
                   for sq in unexplained))
    return score, dict(hit=sorted(hit), soft=sorted(soft_only),
                       touched_unflagged=sorted(extra),
                       unexplained=sorted(unexplained))


def overhang_zone(hot_sq, touched):
    """Where a piece that moved may show a change of the picture other than
    on its own squares: on the flagged squares themselves, and next to a
    flagged square the move does NOT touch -- that one is the arrival's
    shadow or overhang (Rf1: f1 unflagged, g1 flagged next to it). A flagged
    square the move touches already explains itself and excuses nothing
    (Kd2: e1 flagged is the king's own departure; it does not make a phantom
    on d2 an arrival)."""
    zone = set(hot_sq)
    for sq in hot_sq - touched:
        zone |= neighbours(sq)
    return zone


def castle_rook_squares(before, after, hot_sq):
    """The two rook squares of a castling move whose KING squares are both
    flagged, else the empty set. A king that moves two squares can only be
    castling; the rook is moved in a second gesture, and the picture
    between the two has the king's squares lit and the rook's not yet."""
    kings = {}
    for tag, pieces_ in (("b", before), ("a", after)):
        for sq, p in pieces_.items():
            if p.piece_type == 6:                       # chess.KING
                kings.setdefault(p.color, {})[tag] = sq
    for color, d in kings.items():
        if "b" in d and "a" in d and d["b"] != d["a"]:
            if abs((d["b"] % 8) - (d["a"] % 8)) == 2 and {d["b"], d["a"]} <= hot_sq:
                touched = {sq for sq in before.keys() | after.keys()
                           if before.get(sq) != after.get(sq)}
                return touched - {d["b"], d["a"]}
    return set()


def roi_window(hot):
    """The area to look at after a move, from the squares the image diff
    flagged: (x0, y0, x1, y1, r0, r1, c0, c1) -- a square crop of the
    rectified view and the squares (inclusive) whose detections it may
    update -- or None when nothing changed or the area is too wide (then
    the whole board is looked at). A move touches 2-4 squares: a crop of a
    few squares is ~3x cheaper than the board and shows the pieces larger."""
    if not hot:
        return None
    rs, cs = [r for r, c in hot], [c for r, c in hot]
    r0, r1 = max(0, min(rs) - 1), min(GRID_N - 1, max(rs) + 1)
    c0, c1 = max(0, min(cs) - 1), min(GRID_N - 1, max(cs) + 1)
    if r1 - r0 + 1 > ROI_SPAN or c1 - c0 + 1 > ROI_SPAN:
        return None
    x0 = TEMPLATE_MARGIN + (c0 - ROI_PAD) * SQUARE
    x1 = TEMPLATE_MARGIN + (c1 + 1 + ROI_PAD) * SQUARE
    y0 = TEMPLATE_MARGIN + (r0 - ROI_PAD) * SQUARE
    y1 = TEMPLATE_MARGIN + (r1 + 1 + ROI_PAD) * SQUARE
    side = max(x1 - x0, y1 - y0)                  # the model dislikes odd shapes
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    x0 = int(max(0, min(TEMPLATE_SIZE - side, cx - side / 2)))
    y0 = int(max(0, min(TEMPLATE_SIZE - side, cy - side / 2)))
    side = int(min(side, TEMPLATE_SIZE))
    return x0, y0, x0 + side, y0 + side, r0, r1, c0, c1


def compare(game, sqmap, state, votes):
    """Observed occupancy vs the game's position.

    Returns (seen, expected, extra, wrong): `seen` expected pieces were
    observed; `extra` are squares with a piece the game says is empty and
    `wrong` squares whose colour is the opposite -- both only counted once
    MIN_HITS passes agree (colour by majority vote: the passes sometimes
    disagree on a square), in the board's own algebraic names."""
    import chess
    seen = expected = 0
    extra, wrong = [], []
    for rc, sq in sqmap.items():
        piece = game.piece_at(sq)
        obs = state.get(rc)
        if piece is not None:
            expected += 1
            seen += obs is not None
        v = votes.get(rc)
        if obs is None or v is None or sum(v.values()) < MIN_HITS:
            continue
        if piece is None:
            extra.append(chess.square_name(sq))
        else:
            mine, other = ("w", "b") if piece.color else ("b", "w")
            if v[other] >= MIN_HITS and v[other] > v[mine]:
                wrong.append(chess.square_name(sq))
    return seen, expected, sorted(extra), sorted(wrong)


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
                self._calib["lean"] = lean_vector(corners)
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
        new = assign_squares(boxes, lean_vector(corners), self.assign_model)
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
        self.proc.stdin.write(struct.pack("<III", *rect.shape[:2], mode) + rect.tobytes())
        self.proc.stdin.flush()
        self._job = (rect.copy(), corners.copy(), "calibration", self._generation, None)
        self._job_mode, self._job_calib, self.busy = mode, True, True

    def _abort_calibration(self, why):
        self._calib = None
        self._job_calib = False
        self._emit(f"=== CALIBRATION dropped ({why}): keeping the {self.model_name} model",
                   console=True)

    @staticmethod
    def _fit_field(looks, truth, lean):
        """Fit a lean vector that varies over the board: for pieces matched
        to the start squares, (box centre - square centre) = height * v(x, y)
        with v affine in the position. The matching starts from the original
        model's base points and is redone with each improved fit (a tilt of
        half a square or more would match the wrong squares from the centres
        alone). Returns a model, or None."""
        model = None                               # the original lean model
        for it in range(4):
            reach = 1.4 if it == 0 else 0.9        # wide at first, then tight
            rows, ys = [], []
            for boxes in looks:
                for label, x1, y1, x2, y2 in boxes:
                    if (x2 - x1) > MAX_PIECE_W * SQUARE or (y2 - y1) > MAX_PIECE_H * SQUARE:
                        continue
                    col = color_of(label)
                    cx, cy, h = (x1 + x2) / 2, (y1 + y2) / 2, y2 - y1
                    bx, by = base_point((x1, y1, x2, y2), lean, model)
                    best = None
                    for (r, k), tc in truth.items():
                        if tc != col:
                            continue
                        sx = TEMPLATE_MARGIN + (k + 0.5) * SQUARE
                        sy = TEMPLATE_MARGIN + (r + 0.5) * SQUARE
                        d = np.hypot(bx - sx, by - sy)
                        if best is None or d < best[0]:
                            best = (d, sx, sy)
                    if best and best[0] < reach * SQUARE:
                        rows.append(h * np.array([(cx - 240) / 240, (cy - 240) / 240, 1.0]))
                        ys.append((cx - best[1], cy - best[2]))
            if len(rows) < 24:
                return None
            A, Y = np.array(rows), np.array(ys)
            keep = np.ones(len(A), bool)
            for _ in range(3):
                V = np.stack([np.linalg.lstsq(A[keep], Y[keep, i], rcond=None)[0]
                              for i in range(2)])
                res = np.linalg.norm(A @ V.T - Y, axis=1)
                keep = res <= max(4.0, 2.5 * float(np.std(res[keep])))
                if keep.sum() < 24:
                    return None
            model = dict(mode="field", V=V.tolist())
        return model

    def _finish_calibration(self):
        c, self._calib = self._calib, None
        looks, lean, truth = c["looks"], c["lean"], c["truth"]
        models = [("lean x0.3 (the original)", None),
                  ("box centre", dict(mode="centre")),
                  ("lean x0.15", dict(mode="lean", k=0.15)),
                  ("lean x0.5", dict(mode="lean", k=0.5)),
                  ("lean reversed x0.15", dict(mode="lean", k=-0.15)),
                  ("lean reversed x0.3", dict(mode="lean", k=-0.3))]
        field = self._fit_field(looks, truth, lean)
        if field is not None:
            models.append(("fitted field", field))
        n = len(looks)
        rows = []
        for name, m in models:
            matched = bad = 0
            for boxes in looks:
                for rc, (col, _, _) in assign_squares(boxes, lean, m).items():
                    if truth.get(rc) == col:
                        matched += 1
                    else:
                        bad += 1
            rows.append((matched / n - 2 * bad / n, matched / n, bad / n, name, m))
        # The original model stays unless another is clearly better, on enough
        # evidence: with the pieces merged into column-sized boxes (seen once)
        # every model scored 0 and a tie must not change anything.
        base = rows[0]
        best = max(rows, key=lambda r: r[0])
        if best is not base and (best[0] < base[0] + CALIB_MARGIN or best[1] < CALIB_MIN_FOUND):
            best = base
        self.assign_model, self.model_name = best[4], best[3]
        L = [f"=== CALIBRATION on the start position ({n} looks): which model puts each "
             "piece on its true square (score = found - 2 x phantoms, per look)"]
        for score, found, bad, name, _ in rows:
            L.append(f"   {'*' if name == best[3] else ' '} {name:<28} found {found:4.1f}/32  "
                     f"phantoms {bad:4.1f}  score {score:5.1f}")
        if best[1] < CALIB_MIN_FOUND:
            L.append(f"=> inconclusive (fewer than {CALIB_MIN_FOUND} pieces found on the "
                     f"start position): keeping {best[3]}")
        else:
            L.append(f"=> using: {best[3]}")
        self._emit("\n".join(L), console=True)

    # -------------------------------------------------------------- driving
    def look_again(self):
        """Forget nothing, but look at the next still frame regardless."""
        self._force, self._refine_left = True, self.refine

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
        # judged per square, like the red squares of chess_pieces.py.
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
        if self.vision and self.undecided and hot and self.gen_looks < MAX_LOOKS:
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
        self.proc.stdin.write(struct.pack("<III", *image.shape[:2], mode)
                              + image.tobytes())
        self.proc.stdin.flush()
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

    @staticmethod
    def _fit(position, obs, before, hot_sq, soft, fresh=frozenset(),
             soft_hot=frozenset(), spill=None):
        """(score, contradictions) of `position` against the observation.
        Only squares where hypotheses differ move the ranking.

        Two independent sources agree or not: the model's occupancy (what
        stands where) and the image diff (which squares changed). The
        second matters most for what occupancy cannot show -- a capture
        and recapture on one square leaves the same colour there and only
        empties the two origin squares, which the model reports poorly
        but the diff sees clearly."""
        pieces = position.piece_map()
        total, bad = 0.0, 0
        touched = {sq for sq in before.keys() | pieces.keys()
                   if before.get(sq) != pieces.get(sq)}

        # The diff is the authority on whether a square CHANGED. A move that
        # puts a piece on a square the picture says did not change (and is
        # not next to one that did) cannot have: the model's piece there --
        # typically a phantom that has been on the board for many looks --
        # must not be credited to the hypothesis, nor be "explained away" by
        # it. (Be7 beat Bxc3 by a phantom on e7, with the diff for Bxc3.)
        # Not what the model began to see AFTER the change (`fresh`): a white
        # pawn on a light square barely changes the picture, and that is the
        # diff's known blind spot -- e2-e4 flagged only e2.
        vis_pieces = pieces
        if hot_sq:
            zone = overhang_zone(hot_sq | soft_hot, touched)
            discredited = {sq for sq in touched
                           if sq in pieces and sq not in zone and sq not in fresh}
            if discredited:
                vis_pieces = {sq: p for sq, p in pieces.items() if sq not in discredited}
        # A piece the model still sees (even once) on a square the
        # hypothesis empties argues against it; the image diff alone must
        # not be able to move a piece the model sees standing there.
        for sq in touched:
            piece = before.get(sq)
            # (a square seen by MIN_HITS looks is already charged as a
            # piece where the hypothesis has none, below: not twice)
            if piece is not None and sq not in pieces and sq not in obs:
                v = soft.get(sq)
                if v is not None:
                    total -= W_STILL * min(2, v["w" if piece.color else "b"])
        if hot_sq:
            total += diff_terms(before, pieces, touched, hot_sq, soft_hot, spill)[0]
        for sq, piece in vis_pieces.items():
            v = obs.get(sq)
            if v is None:
                total -= W_MISS            # recall is partial: a mild penalty
                continue
            mine, other = ("w", "b") if piece.color else ("b", "w")
            # a square seen by 12 looks is more certain than one seen by 2:
            # without this two hypotheses that each leave one such square
            # wrong tie, whatever the votes say
            w = min(1.0, sum(v.values()) / VOTE_FULL)
            if v[mine] >= v[other]:
                total += 1.0 * w
            else:
                total -= W_WRONG * w       # the other colour is there
                bad += 1
        for sq in obs:
            if sq not in vis_pieces:
                total -= W_WRONG * min(1.0, sum(obs[sq].values()) / VOTE_FULL)
                bad += 1                   # a piece where there should be none
        # A single sighting (fewer than MIN_HITS looks) is weak evidence, but
        # not nothing: a piece seen once where the hypothesis has one (any
        # colour if the model gave none) leans toward it, one seen where it
        # has none leans against (a vacated square is charged above).
        for sq, v in soft.items():
            if sq in obs or (sq in before and sq not in pieces):
                continue
            piece = vis_pieces.get(sq)
            if piece is None:
                total -= W_SOFT
            else:
                maj = max(v, key=v.get)
                total += W_SOFT if maj in ("?", "w" if piece.color else "b") else -W_SOFT
        return total, bad

    @staticmethod
    def _san_seq(game, plies):
        if not plies:
            return "no move"
        g, names = game.copy(), []
        for m in plies:
            names.append(g.san(m) if m else "pass")     # Move.null() is falsy
            g.push(m)
        return " ".join(names)

    def _note_rank(self, game, ranked):
        """Keep the leading distinct hypotheses (final positions) for the
        debug view."""
        seen, rank, moves = set(), [], []
        for score, bad, plies, pos in ranked:
            if pos in seen:
                continue
            seen.add(pos)
            rank.append((self._san_seq(game, plies), score, bad))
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

    @staticmethod
    def _fit_detail(position, obs, before, hot_sq, soft, fresh=frozenset(),
                    soft_hot=frozenset(), spill=None):
        """The same score as _fit, itemised (for the report). Returns
        (total, parts) -- the plies' own cost is not included."""
        pieces = position.piece_map()
        touched = {sq for sq in before.keys() | pieces.keys()
                   if before.get(sq) != pieces.get(sq)}

        # The diff is the authority on whether a square CHANGED. A move that
        # puts a piece on a square the picture says did not change (and is
        # not next to one that did) cannot have: the model's piece there --
        # typically a phantom that has been on the board for many looks --
        # must not be credited to the hypothesis, nor be "explained away" by
        # it. (Be7 beat Bxc3 by a phantom on e7, with the diff for Bxc3.)
        # Not what the model began to see AFTER the change (`fresh`): a white
        # pawn on a light square barely changes the picture, and that is the
        # diff's known blind spot -- e2-e4 flagged only e2.
        vis_pieces = pieces
        if hot_sq:
            zone = overhang_zone(hot_sq | soft_hot, touched)
            discredited = {sq for sq in touched
                           if sq in pieces and sq not in zone and sq not in fresh}
            if discredited:
                vis_pieces = {sq: p for sq, p in pieces.items() if sq not in discredited}
        parts = dict(match=[], miss=[], wrong=[], extra=[], still=[],
                     hit=sorted(touched & hot_sq), touched_unflagged=sorted(touched - hot_sq),
                     unexplained=sorted(hot_sq - touched), touched=sorted(touched))
        vision = 0.0
        for sq in touched:
            piece = before.get(sq)
            if piece is not None and sq not in pieces and sq not in obs:
                v = soft.get(sq)
                if v is not None:
                    n = min(2, v["w" if piece.color else "b"])
                    if n:
                        parts["still"].append((sq, n))
                    vision -= W_STILL * n
        for sq, piece in vis_pieces.items():
            v = obs.get(sq)
            if v is None:
                parts["miss"].append(sq)
                vision -= W_MISS
                continue
            mine, other = ("w", "b") if piece.color else ("b", "w")
            w = min(1.0, sum(v.values()) / VOTE_FULL)
            if v[mine] >= v[other]:
                parts["match"].append(sq)
                vision += 1.0 * w
            else:
                parts["wrong"].append(sq)
                vision -= W_WRONG * w
        for sq in obs:
            if sq not in vis_pieces:
                parts["extra"].append(sq)
                vision -= W_WRONG * min(1.0, sum(obs[sq].values()) / VOTE_FULL)
        for sq, v in soft.items():
            if sq in obs or (sq in before and sq not in pieces):
                continue
            piece = vis_pieces.get(sq)
            if piece is None:
                vision -= W_SOFT
            else:
                maj = max(v, key=v.get)
                vision += W_SOFT if maj in ("?", "w" if piece.color else "b") else -W_SOFT
        diff = 0.0
        if hot_sq:
            diff, dparts = diff_terms(before, pieces, touched, hot_sq, soft_hot, spill)
            parts.update(dparts)
        parts["vision"], parts["diff"] = vision, diff
        return vision + diff, parts

    @staticmethod
    def _reverses(plies):
        """A piece sent somewhere and brought straight back (Ng4 ... Nf6):
        a way to make a side 'pass' that leaves no trace, never a real
        explanation."""
        real = [m for m in plies if m]
        return any(b.from_square == a.to_square and b.to_square == a.from_square
                   for i, a in enumerate(real) for b in real[i + 1:])

    @staticmethod
    def _touched(game, plies):
        """Squares whose content differs after `plies`."""
        before = game.piece_map()
        g = game.copy()
        for m in plies:
            g.push(m)
        after = g.piece_map()
        return {sq for sq in before.keys() | after.keys() if before.get(sq) != after.get(sq)}

    @staticmethod
    def _hot_ok(game, plies, hot_sq):
        """When the image diff flagged squares, the moves read must touch at
        least one of them: a move entirely elsewhere contradicts the
        picture. (Not half of them: shadows, reflections and the overhang
        of the moved piece flag extra squares around a real move -- in
        the logs, 5 or 6 flagged squares for a move that touches 2 -- and
        waiting for those to clear took 10 to 50 seconds.)"""
        if not plies or not hot_sq:
            return True
        before = game.piece_map()
        g = game.copy()
        for m in plies:
            g.push(m)
        after = g.piece_map()
        touched = {sq for sq in before.keys() | after.keys()
                   if before.get(sq) != after.get(sq)}
        return bool(touched & hot_sq)

    def _emit(self, text, console):
        if self._trace_file:
            self._trace_file.write(text + "\n\n")
            self._trace_file.flush()
        if console:
            print(text)

    def _report(self, game, sqmap, hot_sq, ranked, obs, soft, before, rival,
                rival_score, need, clean, supported, hot_ok, exhausted,
                take, undecided, diff_certain=False):
        """Everything one reading considered, as text."""
        import chess
        nm = chess.square_name
        L = []
        pass_name = (self.passes.split(",")[self.last_pass - 1]
                     if self.last_pass else "merged")
        L.append(f"=== VISION READ  change #{self._generation}, look "
                 f"{self.gen_looks}/{MAX_LOOKS} (total {self.looks}), "
                 f"{time.time() - self._gen_t0:.1f}s since the board changed"
                 f"  [last look {self.last_dt:.2f}s, "
                 f"{'crop' if self.last_window else 'board'} {pass_name}]")
        L.append(f"game   : {game.fen()}  ({'white' if game.turn else 'black'} to move)")
        L.append("diff   : red squares = "
                 + (", ".join(sorted(nm(s) for s in hot_sq))
                    or "none (or too many: the diff is not used)"))
        if self._soft_hot:
            L.append("         clear but discounted as spill shadow = "
                     + ", ".join(sorted(nm(s) for s in self._soft_hot)))
        # what the model sees against what the game expects
        agree, lines, unseen = 0, [], []
        for rc, sq in sqmap.items():
            v = self.votes.get(rc)
            tot = sum(v.values()) if v else 0
            piece = game.piece_at(sq)
            sym = piece.symbol() if piece else "-"
            if tot == 0:
                if piece:
                    unseen.append(nm(sq))
                continue
            vs = f"w{v['w']} b{v['b']}"
            if tot < MIN_HITS:
                lines.append(f"  {nm(sq):3} votes {vs:7} game {sym}: seen only once, not trusted")
            elif piece is None:
                lines.append(f"  {nm(sq):3} votes {vs:7} game {sym}: EXTRA, a piece where the game has none")
            else:
                mine, other = ("w", "b") if piece.color else ("b", "w")
                if v[mine] >= v[other]:
                    agree += 1
                else:
                    lines.append(f"  {nm(sq):3} votes {vs:7} game {sym}: WRONG COLOUR")
        if getattr(self, "_fresh_names", None):
            L.append("fresh  : the model began to see a piece on "
                     + ", ".join(nm(sq) for sq in self._fresh_names)
                     + " after the change (credible arrivals even where the diff is silent)")
        L.append(f"model  : {agree} squares agree with the game"
                 + ("; the others:" if lines else ""))
        L += lines
        L.append("         never seen (recall misses, weak evidence): "
                 + (" ".join(unseen) or "-"))
        # the hypotheses
        L.append("hypotheses (best first; score = vision + diff - plies):")
        seen_pos, n = set(), 0
        for score, bad, plies, pos in ranked:
            if pos in seen_pos:
                continue
            seen_pos.add(pos)
            n += 1
            g = game.copy()
            for m in plies:
                g.push(m)
            total, d = self._fit_detail(g, obs, before, hot_sq, soft, self._fresh,
                                          self._soft_hot, self._spill)
            real = [m for m in plies if m]
            cost = _cost(len(real), len(plies) > len(real))
            L.append(f"  {n}. {self._san_seq(game, plies):<16} {score:6.1f} = vision "
                     f"{d['vision']:+.1f}, diff {d['diff']:+.1f}, plies {-cost:+.1f}"
                     f"   contradictions: {bad}")
            if n <= 4:
                L.append(f"       model: {len(d['match'])} pieces agree"
                         f"; unseen {len(d['miss'])}"
                         + (f"; WRONG colour {[nm(x) for x in d['wrong']]}" if d["wrong"] else "")
                         + (f"; EXTRA {[nm(x) for x in d['extra']]}" if d["extra"] else "")
                         + (f"; still seen on a vacated square "
                            f"{[(nm(a), b) for a, b in d['still']]}" if d["still"] else ""))
                if plies:
                    L.append(f"       touches {[nm(x) for x in d['touched']]}: "
                             f"flagged {[nm(x) for x in d['hit']]}"
                             + (f", seen but discounted as shadow {[nm(x) for x in d['soft']]}"
                                if d.get("soft") else "") +
                             f", not flagged {[nm(x) for x in d['touched_unflagged']]}"
                             f", flagged but untouched {[nm(x) for x in d['unexplained']]}")
            if n == 8:
                break
        # the decision
        best_plies = ranked[0][2]
        L.append(f"lead   : {ranked[0][0] - rival_score:.1f} over "
                 f"'{self._san_seq(game, rival)}' ({rival_score:.1f}); needs {need:.1f}"
                 + ("  [clean-win rule: it contradicts nothing, 'no move' does]"
                    if clean else ""))
        if best_plies:
            L.append(f"checks : arrival seen by the model: {'yes' if supported else 'NO'}"
                     f" | touches the flagged squares: {'yes' if hot_ok else 'NO'}"
                     + ("  [accepted without it: the diff flags exactly the squares this "
                        "move touches]" if diff_certain and not supported else ""))
        L.append(f"looks  : {'spent' if exhausted else 'not spent'} | a best guess is "
                 f"{'allowed' if self._weak_ok else 'already used'} for this change")
        if take:
            verdict = ("REGISTER " + self._san_seq(game, take)
                       + ("" if take == best_plies else
                          f"  (fallback: the best hypothesis '{self._san_seq(game, best_plies)}' "
                          "was not usable as it is)"))
        elif undecided:
            verdict = "WAIT: not clear yet, taking more looks"
        elif best_plies:
            verdict = (f"NOTHING registered: '{self._san_seq(game, best_plies)}' is not "
                       "good enough (lead, arrival or flagged squares)")
        else:
            verdict = "no move"
        L.append(f"=> {verdict}")
        return "\n".join(L)

    @staticmethod
    def _supported(game, plies, soft):
        """Does the model SEE the arrival? Every square the moves change
        and leave occupied must show a piece of the mover's colour in at
        least one look. The image diff alone never registers a move."""
        before = game.piece_map()
        g = game.copy()
        for m in plies:
            g.push(m)
        for sq, piece in g.piece_map().items():
            if before.get(sq) != piece:
                v = soft.get(sq)
                if v is None:
                    return False
                mine, other = ("w", "b") if piece.color else ("b", "w")
                # seen in the mover's colour, or seen without a colour and
                # never in the other one
                if v[mine] < 1 and not (v["?"] >= 1 and v[other] == 0):
                    return False
        return True

    def position_matches(self, game, sqmap, min_recall=0.4):
        """Is the board, as the model sees it, the game's position?
        True / False, or None while there are not enough looks yet (and
        more are asked for). Used to tell a change of light from a move."""
        if self.gen_looks < MIN_LOOKS:
            self.undecided = True
            return None
        seen, expected, extra, wrong = compare(game, sqmap, self.state, self.votes)
        return not extra and not wrong and seen >= min_recall * expected

    def save_case(self, game, sqmap, hot, note):
        """Keep a move the system could not settle, or that was registered by
        hand, for study: the board before and after (rectified), the flagged
        squares and the full report, in vision_cases/. The trace log has the
        numbers but not the pictures."""
        import chess
        if self._job is None:
            return None
        folder = VISION_CASES / f"{time.strftime('%H%M%S')}_change{self._generation}"
        folder.mkdir(parents=True, exist_ok=True)
        if self._before_rect is not None:
            cv2.imwrite(str(folder / "before.png"), self._before_rect)
        cv2.imwrite(str(folder / "after.png"), self._job[0])
        names = sorted(chess.square_name(sqmap[rc]) for rc in hot)
        (folder / "case.txt").write_text(
            f"{note}\nflagged squares (red): {', '.join(names) or 'none'}\n"
            f"game: {game.fen()}\n\n{self._last_report}\n")
        print(f"Case saved: {folder.relative_to(HERE)} ({note})")
        return folder

    def committed(self):
        """A move was just registered: until the board physically changes
        again, only a clear reading may register another one (a weak guess
        is allowed once per change, so a wrong guess cannot snowball)."""
        self._weak_ok = self.leftover
        self.leftover = False

    def _discrepancy(self, game, obs, hot_sq):
        """Squares where the board in front of us disagrees with `game`."""
        pieces = game.piece_map()
        bad = set(hot_sq)
        for sq, v in obs.items():
            piece = pieces.get(sq)
            if piece is None:
                bad.add(sq)
            else:
                mine, other = ("w", "b") if piece.color else ("b", "w")
                if v[other] > v[mine]:
                    bad.add(sq)
        return bad

    def read_move(self, game, sqmap, hot=(), soft_hot=(), spill=None, strong=()):
        """Which legal move(s) -- or none -- explain the observed pieces.

        Returns (plies, margin, why, guess): `plies` is a list of 1-3 moves
        to register, or None for "nothing to register"; it never asks for
        a confirmation. A hypothesis is taken as soon as it leads the
        runner-up by MOVE_MARGIN (MOVE_MARGIN_2 for several moves); while
        it does not, more looks are taken, and once MAX_LOOKS are spent the
        best hypothesis is taken anyway -- once per physical change.

        Several moves are searched only when no single move (or none)
        explains everything clearly: that is how a missed move is caught
        up on instead of derailing the whole game."""
        import chess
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
        hot_sq = frozenset(sqmap[rc] for rc in hot)
        # squares the diff saw clearly but the spill-shadow discount hid, and
        # the direction a tall piece's overhang falls (dfile, drank)
        soft_hot = frozenset(sqmap[rc] for rc in soft_hot) - hot_sq
        self._soft_hot, self._spill = soft_hot, spill
        # squares the diff saw far above its threshold: a piece really
        # arrived or left there, which a change of light does not do
        strong_sq = frozenset(sqmap[rc] for rc in strong)
        exhausted = self.gen_looks >= MAX_LOOKS
        fresh = frozenset(sq for rc, sq in sqmap.items()
                          if self.born.get(rc) == self._generation)
        self._fresh_names = sorted(fresh)
        self._fresh = fresh
        key = (game.fen(), self._ver, hot_sq, soft_hot, strong_sq, spill, exhausted, self._weak_ok, self._generation)
        if self._read_cache is not None and self._read_cache[0] == key:
            self.undecided, result = self._read_cache[1]
            return result
        obs = self._observed(sqmap)
        soft = {sq: self.votes[rc] for rc, sq in sqmap.items()
                if rc in self.votes and sum(self.votes[rc].values()) >= 1}
        before = game.piece_map()
        score, bad = self._fit(game, obs, before, hot_sq, soft, fresh, soft_hot, spill)
        null_bad = bad
        ranked = [(score, bad, (), game.board_fen())]            # nothing moved
        legal = [m for m in game.legal_moves
                 if m.promotion in (None, chess.QUEEN)]          # assume queen
        for m in legal:
            game.push(m)
            score, bad = self._fit(game, obs, before, hot_sq, soft, fresh, soft_hot, spill)
            ranked.append((score - _cost(1), bad, (m,), game.board_fen()))
            game.pop()
        # "pass, then ONE move": the side to move was out of sync (its own
        # move was never seen) and the other side has just moved.
        can_pass = not game.is_check()
        skip = chess.Move.null()
        if can_pass:
            game.push(skip)
            flipped = [m for m in game.legal_moves
                       if m.promotion in (None, chess.QUEEN)]
            for m in flipped:
                game.push(m)
                score, bad = self._fit(game, obs, before, hot_sq, soft, fresh, soft_hot, spill)
                ranked.append((score - _cost(1, True), bad, (skip, m),
                               game.board_fen()))
                game.pop()
            game.pop()
        ranked.sort(key=lambda t: -t[0])                         # stable: fewer plies first

        def lead():
            """Best minus the best rival. Not rivals: extensions of the best
            (the same moves plus one more: the extra move is judged by its
            own evidence, ties go to the shorter) and other move orders
            ending in the same position (e4 e5 Nf3 / Nf3 e5 e4)."""
            best_plies, best_pos = ranked[0][2], ranked[0][3]
            for r in ranked[1:]:
                if r[3] == best_pos:
                    continue
                if not best_plies or r[2][:len(best_plies)] != best_plies:
                    return ranked[0][0] - r[0], r[2], r[0]
            return ranked[0][0], (), 0.0

        # No single move (or none) explains what is seen, or not clearly: a
        # move may have been missed, look for two...
        if ranked[0][1] > 0 or lead()[0] < MOVE_MARGIN:
            for m in legal:
                game.push(m)
                for m2 in game.legal_moves:
                    if m2.promotion not in (None, chess.QUEEN):
                        continue
                    if self._reverses((m, m2)):
                        continue
                    game.push(m2)
                    score, bad = self._fit(game, obs, before, hot_sq, soft, fresh, soft_hot, spill)
                    ranked.append((score - _cost(2), bad, (m, m2),
                                   game.board_fen()))
                    game.pop()
                game.pop()
            if can_pass:                       # pass, then two moves
                game.push(skip)
                for m in [x for x in game.legal_moves
                          if x.promotion in (None, chess.QUEEN)]:
                    game.push(m)
                    for m2 in game.legal_moves:
                        if m2.promotion not in (None, chess.QUEEN):
                            continue
                        if self._reverses((m, m2)):
                            continue
                        game.push(m2)
                        score, bad = self._fit(game, obs, before, hot_sq, soft, fresh, soft_hot, spill)
                        ranked.append((score - _cost(2, True), bad,
                                       (skip, m, m2), game.board_fen()))
                        game.pop()
                    game.pop()
                game.pop()
            ranked.sort(key=lambda t: -t[0])
        # ...and, if the board still contradicts it, three -- with every
        # move touching a square that disagrees with the game.
        disc = self._discrepancy(game, obs, hot_sq) if ranked[0][1] > 0 else ()
        if 0 < len(disc) <= MAX_DISC:       # more than that: noise, not moves

            def touches(m):
                return m.from_square in disc or m.to_square in disc

            for m in (x for x in legal if touches(x)):
                game.push(m)
                for m2 in (x for x in game.legal_moves
                           if x.promotion in (None, chess.QUEEN) and touches(x)):
                    game.push(m2)
                    for m3 in (x for x in game.legal_moves
                               if x.promotion in (None, chess.QUEEN) and touches(x)):
                        if self._reverses((m, m2, m3)):
                            continue
                        game.push(m3)
                        score, bad = self._fit(game, obs, before, hot_sq, soft, fresh, soft_hot, spill)
                        ranked.append((score - _cost(3), bad, (m, m2, m3),
                                       game.board_fen()))
                        game.pop()
                    game.pop()
                game.pop()
            ranked.sort(key=lambda t: -t[0])

        best, _, plies, _ = ranked[0]
        margin, other, rival_score = lead()
        self._note_rank(game, ranked)
        if hot_sq:
            # Contradictions elsewhere on the board are a desync that was
            # there before this change (and the diff does not flag): they
            # say nothing about THIS move. Judge only where the picture
            # changed or the moves land.
            def local_bad(ps):
                g = game.copy()
                for m in ps:
                    g.push(m)
                _, d = self._fit_detail(g, obs, before, hot_sq, soft, fresh, soft_hot, spill)
                focus = set(hot_sq) | set(d["touched"])
                return len([x for x in d["wrong"] + d["extra"] if x in focus])
            clean = bool(plies) and local_bad(plies) == 0 and local_bad(()) > 0
        else:
            clean = bool(plies) and ranked[0][1] == 0 and null_bad > 0
        # A "pass" is the turn being corrected, not a move: it does not raise
        # the bar.
        n_real = len([m for m in plies if m])
        need = MOVE_MARGIN_2 if n_real > 1 else MOVE_MARGIN
        if plies and clean:
            # It explains everything the model sees where the picture
            # changed, and "no move" does not: a smaller lead is enough.
            need = min(need, CLEAN_MARGIN_2 if n_real > 1 else CLEAN_MARGIN)
        supported = not plies or self._supported(game, plies, soft)
        hot_ok = self._hot_ok(game, plies, hot_sq)
        # The model may be blind where the move lands (pieces merged into
        # column-sized boxes, a square behind a tall piece). When ONE move
        # touches three or more squares and the diff flagged exactly those
        # (at most one more, a shadow), no light or flicker did that: castling
        # and en passant, in practice. The diff is then evidence enough, as
        # long as the model contradicts nothing there. Two-square moves are
        # not covered: Rg1 and Rf1 flag alike behind a tall piece.
        diff_certain = False
        if hot_sq and n_real == 1 and len(plies) == 1:
            touched = self._touched(game, plies)
            diff_certain = (len(touched) >= 3 and touched <= (hot_sq | soft_hot)
                            and len(hot_sq - touched) <= 1 and local_bad(plies) == 0)
            # Out of looks, a capture the diff flagged on both its squares
            # (the victim's square really changed, unlike an empty one) and
            # that the model contradicts nowhere: the model just never saw
            # the capturer land (a recall miss next to a tall piece).
            if (not diff_certain and exhausted and plies[0]
                    and game.is_capture(plies[0]) and touched <= hot_sq
                    and local_bad(plies) == 0):
                diff_certain = True
            # Out of looks, a move that clearly LEADS (margin at the bar) and
            # whose squares the diff saw STRONGLY (several times its threshold,
            # which a change of light never reaches), while the model
            # contradicts nothing where the picture changed: the model just
            # never saw the piece land (a bishop on a distant file).
            # Registered rather than left for the user to correct by hand.
            # Without strong evidence (a plain flag) nothing changes.
            if (not diff_certain and exhausted and plies[0]
                    and touched <= strong_sq and touched <= hot_sq
                    and margin >= need
                    and local_bad(plies) == 0):
                diff_certain = True
            # Out of looks, any move whose squares the diff saw clearly (the
            # arrival possibly only as a discounted spill shadow, a white pawn
            # on a light square, a king the model cannot find) and the model
            # contradicts nowhere: registered rather than left for the user to
            # correct by hand. Only where the discount hid a square (a light
            # change flags squares outright and stays unaccepted, as before);
            # the origin must be flagged outright (a piece really left) and
            # the move must lead, so a bare shadow never moves a piece.
            if (not diff_certain and exhausted and plies[0]
                    and touched & soft_hot and touched <= (hot_sq | soft_hot)
                    and plies[0].from_square in hot_sq
                    and margin >= WEAK_MIN and local_bad(plies) == 0):
                diff_certain = True
        usable = (supported or diff_certain) and hot_ok
        # Castling is two gestures, king then rook, with the hand leaving in
        # between: when only the king's squares have lit up, wait for the rook
        # (its squares light up and the move is certain) rather than read half
        # of it -- or the king's step alone as some other move. Registered
        # anyway if the looks run out.
        waiting_rook = (bool(hot_sq) and len(plies) == 1 and bool(plies[0])
                        and game.is_castling(plies[0])
                        and not self._touched(game, plies) <= hot_sq)
        if margin >= need and usable and not (waiting_rook and not exhausted):
            undecided, take = False, plies
        elif exhausted:
            undecided = False
            # Out of looks: take the best hypothesis, once per physical
            # change, if its arrival was seen; with several moves in doubt,
            # the shorter safer one.
            take = (plies if self._weak_ok and margin >= WEAK_MIN and usable
                    else ())
            if take and len(take) > 1:
                take = next((r[2] for r in ranked if len(r[2]) <= 1
                             and self._supported(game, r[2], soft)
                             and self._hot_ok(game, r[2], hot_sq)), ())
        else:
            undecided, take = True, ()
        if take and take != plies:
            margin = 0.0
        # The best hypothesis was longer than what is registered (Nc3 Bb4,
        # only Nc3 usable): the rest is still on the board and must stay
        # readable (see committed(), and the app's partial reference).
        self.leftover = bool(take) and len(plies) > len(take) and tuple(plies[:len(take)]) == tuple(take)
        self.dbg.update(
            margin=margin, need=need, best=tuple(plies), taken=tuple(take or ()),
            state=("clear: registering" if take and margin >= need else
                   "castling: the king has moved, waiting for the rook"
                   if waiting_rook and not exhausted else
                   "the arrival was not seen: taking more looks"
                   if plies and not supported and not exhausted else
                   "the move does not touch the flagged squares: taking more looks"
                   if plies and not hot_ok and not exhausted else
                   "looks spent: registering the best guess" if take else
                   "unclear: taking more looks" if undecided else
                   "looks spent, no clear move: nothing registered" if plies else
                   "no move"))
        gave_up = (exhausted and not take and bool(plies)
                   and self._gaveup_gen != self._generation)
        if gave_up:
            self._gaveup_gen = self._generation
        self._last_report = self._report(game, sqmap, hot_sq, ranked, obs, soft,
                                         before, other, rival_score, need, clean,
                                         supported, hot_ok, exhausted, take, undecided,
                                         diff_certain)
        self._emit(self._last_report, console=self.trace or bool(take) or gave_up)
        if gave_up:
            self.save_case(game, sqmap, hot, "the system gave up on this change")
        if take:
            if len(take) > 1:
                print("Vision: several moves explain the board, catching up:",
                      self._san_seq(game, take))
            if self._reported_gen != self._generation:
                self._reported_gen = self._generation
                weak = "" if margin >= need else " (best guess, not clear)"
                print(f"Vision read {len(take)} move(s) in "
                      f"{time.time() - self._gen_t0:.1f}s, {self.gen_looks} looks{weak}")
            result = (list(take), margin, "", take[0])
        else:
            why = (f"pieces: looking ({self.gen_looks}/{MAX_LOOKS})"
                   if undecided else "")
            result = (None, margin, why, ranked[0][2][0] if ranked[0][2] else None)
        self._read_cache = (key, (undecided, result))
        self.undecided = undecided
        return result

    # ------------------------------------------------------------ debug view
    def render_debug(self, game, sqmap, hot=()):
        """One image showing what the model saw and how the move is read:
        the last looked-at rectified board with its boxes and crop, each
        square's votes against what the game expects, the squares the
        image diff flagged, the leading move hypotheses and the state of
        the decision."""
        import chess
        K, PW = 1.4, 430
        S = int(TEMPLATE_SIZE * K)
        canvas = np.zeros((S, S + PW, 3), np.uint8)
        font = cv2.FONT_HERSHEY_SIMPLEX

        def text(img, msg, x, y, color=(255, 255, 255), scale=0.45, thick=1):
            cv2.putText(img, msg, (int(x), int(y)), font, scale, (0, 0, 0),
                        thick + 2, cv2.LINE_AA)
            cv2.putText(img, msg, (int(x), int(y)), font, scale, color, thick,
                        cv2.LINE_AA)

        if self._job is None:
            text(canvas, "no look yet" + ("" if self.ready else " (model loading)"),
                 20, 40)
            return canvas
        inv = {sq: rc for rc, sq in sqmap.items()}
        board = (cv2.resize(self._job[0], (S, S)) * 0.65).astype(np.uint8)

        def corner(r, c):
            return (TEMPLATE_MARGIN + c * SQUARE) * K, (TEMPLATE_MARGIN + r * SQUARE) * K

        side = SQUARE * K
        # grid, square names and what the GAME expects on each square
        for i in range(GRID_N + 1):
            cv2.line(board, (int(corner(0, i)[0]), int(corner(0, 0)[1])),
                     (int(corner(0, i)[0]), int(corner(GRID_N, 0)[1])), (90, 90, 90), 1)
            cv2.line(board, (int(corner(0, 0)[0]), int(corner(i, 0)[1])),
                     (int(corner(0, GRID_N)[0]), int(corner(i, 0)[1])), (90, 90, 90), 1)
        for rc, sq in sqmap.items():
            x, y = corner(*rc)
            text(board, chess.square_name(sq), x + 2, y + 11, (150, 150, 150), 0.32)
            piece = game.piece_at(sq)
            if piece is not None:
                text(board, piece.symbol(), x + 3, y + side - 4,
                     (255, 255, 255) if piece.color else (0, 170, 255), 0.5, 2)
        # the image diff
        for rc in hot:
            x, y = corner(*rc)
            cv2.rectangle(board, (int(x), int(y)), (int(x + side), int(y + side)),
                          (0, 0, 255), 2)
        # the model: crop, boxes, votes
        w = self.last_window
        if w is not None:
            cv2.rectangle(board, (int(w[0] * K), int(w[1] * K)),
                          (int(w[2] * K), int(w[3] * K)), (255, 255, 0), 2)
        for label, x1, y1, x2, y2 in self.last_boxes:
            cv2.rectangle(board, (int(x1 * K), int(y1 * K)), (int(x2 * K), int(y2 * K)),
                          (255, 255, 255) if color_of(label) == "w" else (0, 140, 255), 1)
        for rc, sq in sqmap.items():
            x, y = corner(*rc)
            piece, v = game.piece_at(sq), self.votes.get(rc)
            total = sum(v.values()) if v else 0
            if total == 0:
                if piece is not None:       # expected but never seen
                    cv2.circle(board, (int(x + side / 2), int(y + side / 2)), 4,
                               (140, 140, 140), 1)
                continue
            if total < MIN_HITS:
                color = (0, 255, 255)       # seen once: not trusted yet
            elif piece is None:
                color = (0, 0, 255)         # a piece where the game has none
            else:
                mine, other = ("w", "b") if piece.color else ("b", "w")
                color = (0, 220, 0) if v[mine] >= v[other] else (0, 0, 255)
            text(board, f"w{v['w']} b{v['b']}", x + side - 38, y + 11, color, 0.34)
        # the leading hypothesis
        for m in self.dbg["best"]:
            if not m:                      # a pass has no squares
                continue
            a, b = inv.get(m.from_square), inv.get(m.to_square)
            if a and b:
                pa = (corner(*a)[0] + side / 2, corner(*a)[1] + side / 2)
                pb = (corner(*b)[0] + side / 2, corner(*b)[1] + side / 2)
                cv2.arrowedLine(board, (int(pa[0]), int(pa[1])), (int(pb[0]), int(pb[1])),
                                (255, 0, 255), 3, tipLength=0.25)
        canvas[:, :S] = board

        # ------------------------------------------------------- side panel
        x, y = S + 12, 22
        def line(msg, color=(255, 255, 255), scale=0.46, gap=18):
            nonlocal y
            text(canvas, msg, x, y, color, scale)
            y += gap
        line("LOCATEANYTHING DEBUG", (0, 255, 255), 0.55, 24)
        mode = "board" if w is None else f"crop {w[2] - w[0]}px"
        pass_name = (self.passes.split(",")[self.last_pass - 1]
                     if self.last_pass else "all passes merged")
        line(f"server: {'loading' if not self.ready else 'looking' if self.busy else 'idle'}"
             f"   looks: {self.looks}")
        line(f"last look: {self.last_dt * 1000:.0f} ms, {mode}, {pass_name}")
        line(f"           {len(self.last_boxes)} boxes, "
             f"{time.time() - self.last_look_t:.1f}s ago")
        line(f"this change: {self.gen_looks}/{MAX_LOOKS} looks, "
             f"{time.time() - self._gen_t0:.1f}s")
        line(f"image diff: {len(hot)} squares changed vs the game")
        line(f"since last look: {self.n_changed} squares changed")
        line(f"base-square model: {self.model_name}")
        line(f"gate: {self.gate or 'open (still and locked)'}",
             (0, 200, 255) if self.gate else (200, 200, 200))
        y += 6
        if self.vision:
            line("MOVE READING", (0, 255, 255), 0.5, 20)
            line(self.dbg["state"] or "-")
            line(f"lead {self.dbg['margin']:.1f} (needs {self.dbg['need']:.1f})"
                 f"   weak guess {'allowed' if self._weak_ok else 'used'}")
            y += 4
            for i, (name, score, bad) in enumerate(self.dbg["rank"]):
                chosen = i == 0
                line(f"[{i + 1}] {name:<18} {score:6.1f}  bad {bad}",
                     (255, 0, 255) if chosen else (200, 200, 200))
        else:
            line("verify only (no --vision-moves)", (200, 200, 200))
        y += 6
        seen, expected, extra, wrong = compare(game, sqmap, self.state, self.votes)
        line("POSITION CHECK", (0, 255, 255), 0.5, 20)
        line(f"seen {seen}/{expected} expected pieces")
        line("extra: " + (", ".join(extra) or "-"), (0, 0, 255) if extra else (200, 200, 200))
        line("wrong colour: " + (", ".join(wrong) or "-"),
             (0, 0, 255) if wrong else (200, 200, 200))
        y = S - 112
        line("LEGEND", (0, 255, 255), 0.5, 20)
        line("letter = what the game expects (white/orange)", scale=0.4, gap=15)
        line("w3 b0 = model votes: green ok, red contradicts,", scale=0.4, gap=15)
        line("  yellow seen once; grey ring = expected, unseen", scale=0.4, gap=15)
        line("red square = image changed; cyan = crop; boxes", scale=0.4, gap=15)
        line("magenta arrow = move being read", scale=0.4, gap=15)
        line("keys 1-6 (on the main window) register that hypothesis", scale=0.4, gap=15)
        return canvas
