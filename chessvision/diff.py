"""
The image diff: how much each square changed since the last registered
position, with camera jitter, lighting and flicker taken out. It says WHEN
something changed and WHERE, never what stands on a square.
"""
from collections import deque

import cv2
import numpy as np

from .geometry import INNER, PLAY_AREA

# Move detection: the rectified board must be still for STABLE_FRAMES
# before its difference from the reference position is interpreted.
# Both thresholds get re-measured from the camera noise at calibration.
STABLE_FRAMES = 8        # still frames before evaluating a change
MOTION_EPS = 2.0         # mean frame-to-frame diff that counts as motion
STRONG_FACTOR = 3.0      # a square this many times over the threshold: a piece moved, not the light
CHANGE_THRESH = 10.0     # mean |diff| vs reference that flags a square
SMOOTH_FRAMES = 5        # still frames whose median the red squares are computed on
REF_FRAMES = 10          # stable frames blended into a reference image
CAL_FRAMES = 20          # frames accumulated during calibration

# A change touching too many squares at once is treated as occlusion
# (an arm over the board), not as a move.
MAX_HOT = 6              # more changed squares than this = hand/occlusion
# Squares far weaker than the strongest one are spill, a hand's edge or
# light, not part of the move: they are dropped before MAX_HOT is applied.
HOT_RELATIVE = 0.25
# A nudged piece (touched, put back) is only forgiven when the model sees
# at least this share of the game's pieces, exactly where the game has them.
NUDGE_RECALL = 0.7


# Tracking jitter of 1-2 px would light up every piece edge in the
# diff: frames are re-aligned to the reference by phase correlation
# before scoring, and evaluation waits for the tracker's position LOCK.
ALIGN_MAX = 4.0          # trustable re-alignment (px); beyond = moved


def prune_hot(hot, scores):
    """Keep the squares of `hot` that score at least HOT_RELATIVE of the
    strongest one. A real move (castling: e8 90, g8 110, f8 41, h8 41)
    stands far above light and hand spill (11-14), which would otherwise
    push the count over MAX_HOT and make the diff be ignored."""
    if not hot:
        return list(hot)
    top = max(float(scores[rc]) for rc in hot)
    return [rc for rc in hot if float(scores[rc]) >= HOT_RELATIVE * top]


def is_nudge(game, sqmap, hot):
    """Every flagged square holds a piece in the game: nothing can have
    arrived, so a still-matching position means a piece was only touched."""
    if not hot:
        return False
    occupied = game.piece_map()
    return all(sqmap[rc] in occupied for rc in hot)


def prep(rect):
    """Blurred float gray of the rectified board: all diffs happen here."""
    gray = cv2.cvtColor(rect, cv2.COLOR_BGR2GRAY)
    return cv2.GaussianBlur(gray, (5, 5), 0).astype(np.float32)


def _affine_exposure(g, ref):
    """Global brightness/contrast: a robust straight-line fit g -> ref over
    the play area, ignoring the blocks that disagree with it."""
    gs = cv2.resize(g[PLAY_AREA], (32, 32), interpolation=cv2.INTER_AREA).ravel()
    rs = cv2.resize(ref[PLAY_AREA], (32, 32), interpolation=cv2.INTER_AREA).ravel()
    keep = np.ones(gs.size, bool)
    a, b = 1.0, 0.0
    for _ in range(4):
        A = np.stack([gs[keep], np.ones(int(keep.sum()))], axis=1)
        a, b = np.linalg.lstsq(A, rs[keep], rcond=None)[0]
        res = np.abs(a * gs + b - rs)
        new_keep = res <= max(5.0, 2.5 * float(np.median(res[keep])))
        if new_keep.sum() < gs.size // 2:
            break
        keep = new_keep
    return g * float(np.clip(a, 0.5, 2.0)) + float(b)


def _gain_field(g, ref):
    """A smooth gain field, light squares and dark squares apart, from
    per-square medians (the median ignores a piece covering part of a
    square, and the same piece is in both images). A square whose ratio is
    out of line with its neighbours of the same colour -- a piece moved
    there -- takes theirs, so the move itself stays in the difference."""
    play, ref_play = g[PLAY_AREA], ref[PLAY_AREA]
    side = play.shape[0] // 8
    ratio = np.ones((8, 8), np.float32)
    for r in range(8):
        for c in range(8):
            sl = (slice(r * side, (r + 1) * side), slice(c * side, (c + 1) * side))
            ratio[r, c] = np.median(ref_play[sl]) / max(float(np.median(play[sl])), 5.0)
    parity = (np.indices((8, 8)).sum(axis=0) % 2).astype(bool)
    clean = ratio.copy()
    for r in range(8):
        for c in range(8):
            near = [ratio[rr, cc]
                    for rr in range(max(0, r - 2), min(8, r + 3))
                    for cc in range(max(0, c - 2), min(8, c + 3))
                    if parity[rr, cc] == parity[r, c] and (rr, cc) != (r, c)]
            med = float(np.median(near))
            if abs(ratio[r, c] - med) > 0.12:
                clean[r, c] = med
    size = (play.shape[1], play.shape[0])
    pixel_parity = cv2.resize(parity.astype(np.uint8), size,
                              interpolation=cv2.INTER_NEAREST).astype(bool)
    field = np.ones(play.shape, np.float32)
    for p in (False, True):
        m = np.where(parity == p, clean, 0.0)
        # fill the other colour from its orthogonal neighbours, all of colour p
        for r in range(8):
            for c in range(8):
                if parity[r, c] != p:
                    nb = [clean[rr, cc] for rr, cc in
                          ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1))
                          if 0 <= rr < 8 and 0 <= cc < 8]
                    m[r, c] = float(np.mean(nb))
        up = cv2.resize(np.clip(m, 0.4, 2.5).astype(np.float32), size,
                        interpolation=cv2.INTER_CUBIC)
        field = np.where(pixel_parity == p, up, field)
    out = g.copy()
    out[PLAY_AREA] = play * field
    return out


def match_exposure(g, ref):
    """Maps g's lighting onto the reference's.

    The camera's auto-exposure (an arm entering the frame, a light
    switched on, one side of the room lit more) changes the gray levels
    of the board, which lights up ALL squares of the diff. A move touches
    2-4 squares of 64, so what most of the board agrees on is lighting,
    not a move. Two corrections are tried -- the local gain field alone
    (gain and gradients), and a global brightness/contrast fit followed by
    it (offsets) -- and the one that leaves the least discrepancy over the
    board (75th percentile of the squares: a move cannot reach it) wins."""
    first = _gain_field(g, ref)
    spread = float(np.percentile(square_scores(first, ref), 75))
    if spread < 3.0:                     # already close: the usual case, half the cost
        return first
    candidates = [first, _gain_field(_affine_exposure(g, ref), ref)]
    spreads = [spread, float(np.percentile(square_scores(candidates[1], ref), 75))]
    return candidates[int(np.argmin(spreads))]


def frame_motion(g, prev):
    """Mean frame-to-frame change over the play area, blind to a change of
    the overall brightness: a flickering lamp or the camera's auto-exposure
    moves every pixel the same way, which the plain mean |difference| read
    as the board moving and reset the 'still' count."""
    d = g[PLAY_AREA] - prev[PLAY_AREA]
    return float(np.abs(d - np.median(d)).mean())


class HotDebouncer:
    """The red squares of one frame flicker with the light. A square is red
    only when it is in at least `votes` of the last `window` frames, and a
    frame that lights up more than `max_squares` squares at once is an
    exposure transient and is not counted at all (the previous answer holds).
    A real move lights the same squares frame after frame, so it costs about
    two frames (0.1 s)."""

    def __init__(self, window=4, votes=3, max_squares=24):
        self.window, self.votes, self.max_squares = window, votes, max_squares
        self.history = deque(maxlen=window)
        self.current = []
        self.skipped = 0

    def update(self, hot):
        if len(hot) > self.max_squares:
            self.skipped += 1
            return self.current
        self.history.append(set(hot))
        counts = {}
        for h in self.history:
            for sq in h:
                counts[sq] = counts.get(sq, 0) + 1
        self.current = sorted(sq for sq, n in counts.items() if n >= self.votes)
        return self.current

    def reset(self):
        self.history.clear()
        self.current = []


def square_scores(g, ref, boxes=None):
    """Mean |difference| from the reference, per template square,
    sampled inside `boxes` (defaults to the centered inner windows)."""
    boxes = boxes or INNER
    d = np.abs(g - ref)
    return np.array([[d[boxes[r, c]].mean() for c in range(8)]
                     for r in range(8)], dtype=np.float32)


def align_to(g, reference):
    """Sub-pixel translation of g onto the reference (phase correlation
    on the play area): a pixel or two of tracking jitter would light up
    every piece edge in the diff. Returns (aligned, offset); aligned is
    None when the offset is too large to trust (the view really moved)."""
    (dx, dy), _ = cv2.phaseCorrelate(
        np.ascontiguousarray(reference[PLAY_AREA]),
        np.ascontiguousarray(g[PLAY_AREA]))
    off = float(np.hypot(dx, dy))
    if off > ALIGN_MAX:
        return None, off
    if off < 0.2:
        return g, off
    M = np.float32([[1, 0, -dx], [0, 1, -dy]])
    h, w = g.shape
    return cv2.warpAffine(g, M, (w, h),
                          borderMode=cv2.BORDER_REPLICATE), off
