"""
Reading moves from what a per-square classifier sees (square_classifier.py):
each square is empty, white or black with some probability, the game's rules
do the rest. WHICH piece it is never matters: the game already knows.

Pure functions of numbers, like move_scoring.py, whose search they share.
"""
from dataclasses import dataclass, field

import chess

from .move_scoring import hot_ok, lead, san_seq, search

MARGIN = 2.0          # lead (natural log) needed to register one move
MARGIN_SEVERAL = 4.0  # ... several at once
CLEAR = 2.0           # a square contradicts a position when its own best class
                      # beats the one the position gives it by this much
MIN_LOOKS = 2         # different still frames averaged before anything is read

EMPTY, WHITE, BLACK = 0, 1, 2


def label_at(board, sq):
    color = board.color_at(sq)
    return EMPTY if color is None else WHITE if color else BLACK


@dataclass
class Reading:
    plies: list | None = None     # moves to register
    margin: float = 0.0
    why: str = ""                 # why nothing is registered
    guess: tuple = ()             # the best hypothesis, registered or not
    unchanged: bool = False       # the board clearly still shows the game's position
    ranked: list = field(default_factory=list)


class _Scorer:
    """Scores positions reached from `game` by looking only at the squares
    that changed: thousands of them are scored for one reading."""

    def __init__(self, game, logp):
        self.logp = logp
        self.occ = (game.occupied_co[chess.WHITE], game.occupied_co[chess.BLACK])
        self.start = {sq: label_at(game, sq) for sq in chess.SQUARES}
        self.base = sum(logp[sq][lab] for sq, lab in self.start.items())
        self.wrong = {sq for sq, lab in self.start.items() if self.contradicts(sq, lab)}

    def contradicts(self, sq, lab):
        return bool(max(self.logp[sq]) - self.logp[sq][lab] > CLEAR)

    def __call__(self, board):
        white, black = board.occupied_co[chess.WHITE], board.occupied_co[chess.BLACK]
        score, bad = self.base, len(self.wrong)
        for sq in chess.scan_forward((white ^ self.occ[0]) | (black ^ self.occ[1])):
            bit = chess.BB_SQUARES[sq]
            lab = WHITE if white & bit else BLACK if black & bit else EMPTY
            score += self.logp[sq][lab] - self.logp[sq][self.start[sq]]
            bad += self.contradicts(sq, lab) - (sq in self.wrong)
        return score, bad


def read(game, logp, hot=frozenset(), excluded=frozenset(), looks=MIN_LOOKS):
    """What happened on the board?

    logp      {square: (log p(empty), log p(white), log p(black))}
    hot       squares the image diff flagged: a move must touch one
    excluded  positions undone by hand (board_fen())
    looks     how many frames `logp` averages"""
    if looks < MIN_LOOKS:
        return Reading(why=f"classifier: looking ({looks}/{MIN_LOOKS})")
    scorer = _Scorer(game, logp)
    ranked = search(game, scorer, lambda: scorer.wrong | set(hot), excluded, sure=MARGIN)
    plies = ranked[0][2]
    margin, rival, _ = lead(ranked)
    out = Reading(margin=margin, guess=plies, ranked=ranked)
    need = MARGIN_SEVERAL if len([m for m in plies if m]) > 1 else MARGIN
    if not plies:
        out.unchanged = margin >= need and not (scorer.wrong & set(hot))
        out.why = "" if out.unchanged else "classifier: no move fits"
    elif margin < need:
        out.why = f"classifier: {san_seq(game, plies)} or {san_seq(game, rival)}?"
    elif not hot_ok(game, plies, hot):
        out.why = f"classifier: {san_seq(game, plies)}, but nothing changed there"
    else:
        out.plies = list(plies)
    return out
