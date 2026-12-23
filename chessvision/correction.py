"""
Edit-move mode: fixing, by hand, a move the system missed or got wrong.

Press E in the game window to enter the mode (E or Esc to leave it). While
it is on, automatic move registration is paused and the squares can be
clicked or dragged -- in the rectified board window or in the camera view:

  - drag from the square the piece left to the square it landed on, or
  - click the first square, then the second.

The move is checked against the game: if it is legal in the current position
it is added (the case of a move that was never registered); if it is only
legal in the position BEFORE the last registered move, the last move was
wrong and is replaced. An illegal pair is refused and the mode stays on.

Whatever the outcome, everything needed to study the case later is written
to data/corrections/<time>/ BEFORE the game changes: the camera frame, the
rectified board, the reference image, the frame from when the mode was
entered, the squares the diff flagged, the vision report and the tail of the
vision trace, plus a case.json with the positions and moves. One line per
correction is also appended to data/corrections/corrections.jsonl.
"""
import json
import time

import chess
import cv2
import numpy as np

from .board_tracker import GRID_N, TEMPLATE_MARGIN
from .geometry import SQUARE
from .paths import CORRECTIONS, VISION_TRACE

TRACE_TAIL_LINES = 400

EDIT_FROM = (255, 0, 255)    # BGR, the square the piece left
EDIT_TO = (255, 160, 0)      # the square it landed on / the one under the mouse


def pixel_to_rc(x, y):
    """Pixel of the rectified board -> template (row, col), or None outside."""
    c = int((x - TEMPLATE_MARGIN) // SQUARE)
    r = int((y - TEMPLATE_MARGIN) // SQUARE)
    return (r, c) if 0 <= r < GRID_N and 0 <= c < GRID_N else None


def frame_to_rc(x, y, tpl_from_frame):
    """Pixel of the camera frame -> template (row, col), through the
    frame -> template homography (None when unknown or outside)."""
    if tpl_from_frame is None:
        return None
    p = cv2.perspectiveTransform(np.array([[[x, y]]], dtype=np.float32),
                                 tpl_from_frame)[0, 0]
    return pixel_to_rc(p[0], p[1])


class MoveEditor:
    """The click / drag state machine of the edit mode. It knows squares
    (template row, col) and nothing about chess: once a pair is chosen it is
    left in `result` for the main loop to take."""

    def __init__(self):
        self.active = False
        self.src = None          # first square, chosen
        self.hover = None        # square under the mouse
        self.result = None       # (from_rc, to_rc) once chosen
        self._down = None        # square where the left button went down
        self.valid_src = None    # rc -> bool: may a move start on this square?

    def toggle(self, on=None):
        self.active = (not self.active) if on is None else on
        self.cancel()
        self.hover = None
        return self.active

    def cancel(self):
        self.src, self.result, self._down = None, None, None

    def mouse(self, event, rc):
        """One mouse event on square `rc` (None: outside the board)."""
        if not self.active:
            return
        if event == cv2.EVENT_MOUSEMOVE:
            self.hover = rc
        elif event == cv2.EVENT_RBUTTONDOWN:
            self.cancel()
        elif event == cv2.EVENT_LBUTTONDOWN and rc is not None:
            if self.src is None:
                if self.valid_src is not None and not self.valid_src(rc):
                    return                    # nothing to move on an empty square
                self.src, self._down = rc, rc
            elif rc == self.src:
                self.src, self._down = None, None     # click again: deselect
            else:
                self._finish(self.src, rc)
        elif event == cv2.EVENT_LBUTTONUP:
            if (self._down is not None and self.src == self._down
                    and rc is not None and rc != self._down):
                self._finish(self._down, rc)           # a drag
            self._down = None

    def _finish(self, src, dst):
        self.result = (src, dst)
        self.src, self._down = None, None

    def take(self):
        res, self.result = self.result, None
        return res

    def highlights(self):
        """((r, c), kind) pairs for the drawing code."""
        out = []
        if self.active:
            if self.src is not None:
                out.append((self.src, "edit_from"))
            if self.hover is not None and self.hover != self.src:
                out.append((self.hover, "edit_to"))
        return out

    def status(self):
        if not self.active:
            return ""
        if self.src is None:
            return "EDIT MOVE: click or drag the piece's squares (E/Esc: leave)"
        return "EDIT MOVE: now the square it landed on (right-click: cancel)"


def resolve_move(game, history, from_sq, to_sq):
    """What do the two squares mean? `history` is the list of positions before
    each registered move (oldest first). While editing, the board shows the
    position BEFORE the last registered move, so that one is tried first:
    ("replace", move) when the move is legal there (the last move was wrong),
    ("add", move) when it is legal only in the current position (a move that
    was never registered), or None."""
    def find(board):
        piece = board.piece_at(from_sq)
        promo = (chess.QUEEN if piece and piece.piece_type == chess.PAWN
                 and chess.square_rank(to_sq) in (0, 7) else None)
        move = chess.Move(from_sq, to_sq, promotion=promo)
        return move if move in board.legal_moves else None

    if history and game.move_stack:
        move = find(history[-1])
        if move:
            return "replace", move
    move = find(game)
    if move:
        return "add", move
    return None


def _jsonable(o):
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, (set, tuple)):
        return list(o)
    return str(o)


def save_correction(*, kind, move, game, before, replaced, raw, rect, entry,
                    reference, scores, hot, sqmap, extra=None, vision_report=""):
    """Writes everything about this correction to data/corrections/<time>/.

    game      the position BEFORE the correction (the wrong state)
    before    the position the move is played from (== game for "add")
    replaced  the wrong move being replaced (None for "add")
    raw/rect  camera frame and rectified board now (BGR, may be None)
    entry     (raw, rect) from when the edit mode was entered, or None
    scores    per-square diff scores against the reference (8x8) or None
    hot       template squares the diff flagged when the mode was entered
    Returns the folder."""
    folder = CORRECTIONS / time.strftime("%Y%m%d_%H%M%S")
    folder.mkdir(parents=True, exist_ok=True)

    def write(name, img):
        if img is not None:
            cv2.imwrite(str(folder / name), img)

    write("frame.png", raw)
    write("board_after.png", rect)
    write("reference.png", reference)
    if entry is not None:
        write("frame_at_entry.png", entry[0])
        write("board_at_entry.png", entry[1])

    names = lambda squares: sorted(chess.square_name(sqmap[rc]) for rc in squares)
    case = {
        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "clean_board": True,          # board_*.png carry no overlay (older ones do)
        "kind": kind,
        "correct_move": {"uci": move.uci(), "san": before.san(move)},
        "replaced_move": ({"uci": replaced.uci(),
                           "san": before.san(replaced)} if replaced else None),
        "fen_before_correction": game.fen(),
        "fen_move_played_from": before.fen(),
        "fen_after": _after(before, move).fen(),
        "moves_so_far": [m.uci() for m in game.move_stack],
        "flagged_squares": names(hot),
        "square_scores": ({chess.square_name(sqmap[(r, c)]): round(float(scores[r, c]), 2)
                           for r in range(GRID_N) for c in range(GRID_N)}
                          if scores is not None else None),
    }
    case.update(extra or {})
    (folder / "case.json").write_text(json.dumps(case, indent=2, default=_jsonable))
    if vision_report:
        (folder / "vision_report.txt").write_text(vision_report)
    try:
        tail = VISION_TRACE.read_text().splitlines()[-TRACE_TAIL_LINES:]
        (folder / "vision_trace_tail.log").write_text("\n".join(tail) + "\n")
    except OSError:
        pass
    with open(CORRECTIONS / "corrections.jsonl", "a") as f:
        f.write(json.dumps({"folder": folder.name, **case}, default=_jsonable) + "\n")
    return folder


def _after(board, move):
    b = board.copy()
    b.push(move)
    return b
