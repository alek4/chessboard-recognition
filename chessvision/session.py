"""
The game being followed: the position, the reference image it is compared
with, and the history to go back through. No camera, no windows, no reader:
app.py feeds it images and moves, tests feed it numbers.

Moves are registered in GROUPS: one physical change of the board may be read
as several moves (a missed one is caught up with), and they came from one
picture, so undo takes them back together.
"""
from dataclasses import dataclass

import chess
import numpy as np

from .correction import resolve_move
from .moves import move_squares
from .orientation import square_map

UNDONE_CHANGED_FRAMES = 5   # frames in a row that must differ from the undone
                            # picture before its reading is allowed again


@dataclass
class Step:
    """The state before one registered move."""
    game: chess.Board
    reference: np.ndarray
    highlight: list
    last_move: str
    group: int


class GameSession:
    def __init__(self):
        self.game = None             # chess.Board() once calibrated
        self.reference = None        # gray image of the last registered position
        self.orient = None           # (transposed, white_at_bottom)
        self.mirrored = False
        self.sqmap = self.inv_map = None    # template (r, c) <-> chess.Square
        self.highlight = []          # last move: [((r, c), "from" | "to")]
        self.last_move = ""
        self.steps = []              # Step, oldest first
        self._group = 0
        self._picture = None         # the image the last group was read on
        self.undone = set()          # positions undone by hand (board_fen())
        self.undone_picture = None   # the board when they were undone
        self._undone_changed = 0

    @property
    def started(self):
        return self.game is not None

    @property
    def before_last(self):
        """The position before the last registered move (or the current one)."""
        return self.steps[-1].game if self.steps else self.game

    # ----------------------------------------------------------- the board

    def start(self, reference, orient, mirrored):
        """A new game from the initial position."""
        self.game = chess.Board()
        self.reference = self._picture = reference
        self.steps.clear()
        self.highlight, self.last_move = [], ""
        self.forget_undone()
        self.set_orientation(orient, mirrored)

    def set_orientation(self, orient, mirrored):
        self.orient, self.mirrored = tuple(orient), mirrored
        self.sqmap = square_map(*self.orient, mirrored)
        self.inv_map = {sq: rc for rc, sq in self.sqmap.items()}

    # ----------------------------------------------------------- moves

    def register(self, plies, picture, partial_boxes=None):
        """Plays `plies` (Move.null() only corrects the turn), all read on
        `picture`, which becomes the reference. Returns their names.

        `partial_boxes`: the reading had MORE moves than these (Nc3 of "Nc3
        Bb4"). The rest is already on the board, so the reference may only
        absorb the squares of the registered moves, inside these windows --
        else the diff would never flag the rest."""
        self._group += 1
        old_reference, touched, names = self.reference, set(), []
        for move in plies:
            self.steps.append(Step(self.game.copy(), old_reference, self.highlight,
                                   self.last_move, self._group))
            if move:
                touched |= move_squares(self.game, move)
                dots = "." if self.game.turn else "..."
                self.last_move = f"{self.game.fullmove_number}{dots}{self.game.san(move)}"
                self.highlight = [(self.inv_map[move.from_square], "from"),
                                  (self.inv_map[move.to_square], "to")]
                names.append(self.last_move)
            else:
                names.append("(turn corrected: a move by the other side was missed)")
            self.game.push(move)
        self.reference = self._picture = picture
        if partial_boxes is not None:
            self.reference = old_reference.copy()
            for sq in touched:
                box = partial_boxes[self.inv_map[sq]]
                self.reference[box] = picture[box]
        return names

    def _pop(self):
        step = self.steps.pop()
        self.game, self.reference = step.game, step.reference
        self.highlight, self.last_move = step.highlight, step.last_move
        return step

    def undo(self):
        """Takes back the last group. The board still shows what was misread,
        so the same picture would read the same moves again: the position is
        remembered and not proposed until the board changes."""
        if not self.steps:
            return False
        if not self.undone:
            self.undone_picture, self._undone_changed = self._picture, 0
        self.undone.add(self.game.board_fen())
        group = self._pop().group
        while self.steps and self.steps[-1].group == group:
            self._pop()
        return True

    def forget_undone(self):
        self.undone, self.undone_picture, self._undone_changed = set(), None, 0

    def board_differs_from_undone(self, differs):
        """One still frame's verdict: is the board no longer the one the moves
        were undone on? A few in a row (not a flicker) lift the exclusion."""
        self._undone_changed = self._undone_changed + 1 if differs else 0
        if self._undone_changed >= UNDONE_CHANGED_FRAMES:
            self.forget_undone()

    # ----------------------------------------------------------- by hand

    def plan_correction(self, from_rc, to_rc):
        """What two squares named by hand mean: ("add" | "replace", move), or
        None when that is no legal move (see correction.resolve_move)."""
        return resolve_move(self.game, [s.game for s in self.steps],
                            self.sqmap[from_rc], self.sqmap[to_rc])

    def correct(self, plan, picture):
        """Carries out a plan_correction(). Only the last MOVE is replaced,
        not the group it was read in."""
        kind, move = plan
        if kind == "replace":
            self._pop()
        return self.register([move], picture)
