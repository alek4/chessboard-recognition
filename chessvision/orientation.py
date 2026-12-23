"""
One-shot orientation guess, made on the starting position: which way the
armies face, which side is white, which file is 'a'. A wrong guess never
blocks the game: T / W / F fix it by hand before the first move.
"""
import chess
import cv2
import numpy as np

from .diff import prep
from .geometry import INNER

# One-shot orientation detection on the starting position (armies axis
# + which side is white), same idea as before but used only once. Same
# continuous mean-|diff| statistic as move detection (no fixed pixel
# threshold, which saturates on a real photo's wood grain/webcam noise
# and can silently invert the empty-vs-occupied comparison).
PATCH = 24               # normalized patch side for orientation stats
ORIENT_MIN_GAP = 4.0     # min empty/occupied separation to trust (gray levels)
ORIENT_MIN_RATIO = 1.4   # occupied score must be at least this x the empty one
MIN_COLOR_GAP = 12.0     # min brightness gap between the two armies
SQUARE_COLOR_MIN_GAP = 5.0  # min brightness gap between dark/light squares


def detect_orientation(rect):
    """From the STARTING position image: along which template axis the
    armies face each other, which side white plays from, and which
    file is 'a' (mirrored). Returns (transposed, white_at_bottom,
    mirrored, warning): this is a best-effort GUESS used to preset the
    T/W/F manual toggles -- it never blocks calibration, so a wrong
    guess just means fixing one of those keys before the first move,
    not redoing the whole capture. `warning` is non-empty when the
    image gave a weak signal (worth a second look at the labels), but
    the three guesses are always usable.

    The mirrored guess uses the one fact about a real chess board that
    doesn't require recognizing any piece: a1 is always a DARK square.
    The 4 empty middle rows (same ones used for the empty/occupied
    split above) give the two square colors' actual brightness without
    any piece in the way; whichever of the two candidate file
    assignments would put a1 on the darker-measured color is the real
    one -- no shape/identity recognition involved, just which of the
    checkerboard's two colors reads darker in this photo, same idea as
    the white/black army brightness check below."""
    gray = prep(rect)
    raw = {(r, c): cv2.resize(gray[INNER[r, c]], (PATCH, PATCH))
           for r in range(8) for c in range(8)}
    best = None
    for transposed in (False, True):
        patches = {(r, c): raw[(c, r) if transposed else (r, c)]
                   for r in range(8) for c in range(8)}
        # Empty references per square color (parity), from the 4 middle
        # rows that the starting position leaves free.
        refs = {p: np.median(np.stack(
            [patches[r, c] for r in range(2, 6) for c in range(8)
             if (r + c) % 2 == p]), axis=0) for p in (0, 1)}
        score = {rc: float(np.abs(patches[rc] - refs[sum(rc) % 2]).mean())
                 for rc in patches}
        empty = [score[r, c] for r in range(2, 6) for c in range(8)]
        occupied = [score[r, c] for r in (0, 1, 6, 7) for c in range(8)]
        lo, hi = np.percentile(empty, 95), np.percentile(occupied, 5)
        if best is None or hi - lo > best[0]:
            best = (hi - lo, transposed, patches, lo, hi)
    gap, transposed, patches, lo, hi = best
    warning = ""
    if hi < lo * ORIENT_MIN_RATIO or gap < ORIENT_MIN_GAP:
        warning = (f"empty and occupied squares look alike "
                  f"(empty<={lo:.1f} occupied>={hi:.1f} gray levels) -- "
                  "check the piece labels, fix with T/W/F if needed")
    # Piece brightness by side: the piece silhouette dominates each
    # occupied patch's INNER crop, so its raw mean brightness (no
    # diff/masking needed) already separates a white army from a black
    # one.
    levels = {side: float(np.mean([patches[r, c].mean()
                                   for r in rows for c in range(8)]))
             for side, rows in (("top", (0, 1)), ("bottom", (6, 7)))}
    if not warning and abs(levels["top"] - levels["bottom"]) < MIN_COLOR_GAP:
        warning = (f"cannot tell the two armies apart (brightness "
                  f"{levels['top']:.0f} vs {levels['bottom']:.0f}) -- "
                  "check the piece labels, fix with T/W/F if needed")
    white_at_bottom = levels["bottom"] > levels["top"]

    # Dark/light square brightness, from the same empty middle rows,
    # grouped by board-space parity (r + c) % 2 -- square_map() always
    # lands a1 on parity 1 when mirrored=False and parity 0 when
    # mirrored=True, regardless of white_at_bottom (checked directly
    # against square_map's own math, not re-derived by hand here).
    # Whichever parity measures darker is a1's parity; picking
    # `mirrored` to match tells the two file assignments apart without
    # ever looking at what a king or queen looks like.
    sq_level = {p: float(np.mean([patches[r, c] for r in range(2, 6)
                                  for c in range(8) if (r + c) % 2 == p]))
               for p in (0, 1)}
    dark_parity = min(sq_level, key=sq_level.get)
    mirrored = dark_parity == 0
    sq_gap = abs(sq_level[0] - sq_level[1])
    if not warning and sq_gap < SQUARE_COLOR_MIN_GAP:
        warning = (f"dark and light squares look alike (gap {sq_gap:.1f} "
                  "gray levels) -- check K/Q are on the right side, "
                  "fix with F if needed")
    return transposed, white_at_bottom, mirrored, warning


def square_map(transposed, white_at_bottom, mirrored):
    """Template square (r, c) -> chess.Square. `mirrored` flips the
    files: the camera cannot tell on which side of the board it stands,
    so kings and queens may need the F key to swap."""
    m = {}
    for r in range(8):
        for c in range(8):
            br, bc = (c, r) if transposed else (r, c)
            rank = 7 - br if white_at_bottom else br
            file = bc if white_at_bottom else 7 - bc
            if mirrored:
                file = 7 - file
            m[(r, c)] = chess.square(file, rank)
    return m
