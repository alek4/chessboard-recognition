"""
Follows a real chess game in real time and labels every piece, starting
from the known initial position.

Usage: python chess_pieces.py [device] — the video source is handled by
camera.py.

The division of labor is clean: green_corners.py OWNS the board — its
BoardTracker learns the board from 4 corner clicks, tracks it, freezes
the position when still (LOCK) and hands the 4 corners to this script
every frame. Here only the GAME is handled: given the corners, the board
is rectified to the canonical frontal view and the moves are read off
the images. Clicking 4 corners (re)learns the board model exactly like
in green_corners.py; the LOCK button works too.

The pieces are never recognized visually — too fragile. Instead the
script exploits what a game guarantees: the starting position is always
the same, so every piece's identity is known before the first move, and
from then on the position only changes by legal moves. When the
rectified board has been still for a moment it is compared with the
image of the LAST CONFIRMED POSITION: the squares whose appearance
changed are the footprint of the move, and python-chess enumerates the
legal moves of the side to move — the move whose squares (from, to,
plus rook squares for castling and the captured pawn for en passant)
all changed the most is the one that was played. Hands and occlusions
either trip the motion gate or match no legal move, so they are
ignored; captures, castling, en passant and promotions (assumed to
queen) are recognized by the rules, not by pixels. A change touching
too many squares at once is treated as occlusion (an arm, not a move)
and a move is committed only after the same reading persists for
several evaluations once the motion stopped: an arm resting over the
board does not produce a persistent legal reading. The last confirmed
move is highlighted on both views (yellow = from, green = to).

An arm can rest quasi-still over the board for a moment while placing
a piece -- still enough to slip past the motion gate above. hand_watch.py,
spawned as a separate process (so its detector never slows down this
script's own loop), watches the ORIGINAL camera stream (not the warped
board crop, which crops/distorts a hand reaching in from off to the
side) for a hand/arm and shares back its box over a few blocks of
shared memory. The hand signal only says WHEN something might be
happening, not WHERE: ANY detected hand holds the move-confirmation
counter at zero exactly like fresh motion, wherever in the frame it
is -- requiring it to overlap the tracked board quad was tried and
dropped, since that just adds a coordinate mapping that can itself go
wrong for little real benefit (a hand shows up near the board almost
by definition while a game is in progress). If the detector process is
unavailable (missing dependency, failed to start) this script just
falls back to motion-only gating. Its own "Hand watch" window shows
the raw detection for debugging.

The only appearance analysis left is one-shot, when S is pressed on the
starting position: the 32 empty middle squares vs the 32 occupied ones
are used to GUESS along which axis the armies face each other and
which side white plays from, but this guess never blocks starting the
game -- what calibration actually needs (the reference image and the
change-detection thresholds, measured from the camera noise during the
same capture) does not depend on getting it right. A wrong guess just
means fixing it by hand afterward with T/W/F (see below) instead of
redoing the capture.

Seen from a low side camera, a piece spills onto the square behind it
(away from the camera), lighting up extra squares. The homography
knows the viewpoint: pieces point up in the frame, and mapping that
direction into the template gives where they lean, while the quad's
distance from a parallelogram gives how strong the perspective is
(zero overhead). Every square is then scored on a window shifted away
from the camera, squares in the "spill shadow" of an occupied square
count half, and a change matching two unrelated readings is left
pending rather than guessed. Frames are also re-aligned to the
reference by phase correlation, and with the automatic LOCK enabled
the moves are evaluated only while the board position is frozen: both
kill the false diffs that tracking jitter paints on every piece edge.

If the piece labels don't match the real board right after calibrating
(the orientation guess above was wrong), fix it by hand before the
first move: F mirrors the files (the camera may see the board
mirrored), T swaps which axis the armies face each other on, W swaps
which side is white. U undoes the last detected move (also restoring
its reference image) if something was misread later on.

A move that keeps "confirming" without reaching CONFIRM_FRAMES, or
that gets rejected as "ambiguous: X vs Y", still has a best guess
behind it -- the safety margin just isn't fully satisfied (typically a
camera angle where a tall piece's overhang gives a second reading
almost as strong as the real move). Watching the board yourself
resolves that instantly, so Y commits that best guess right away
instead of waiting for a cleaner read that may never come.

Keys: s = calibrate on the starting position, y = confirm the best
guess now, u = undo last move, f = mirror the files, t = swap the
armies axis, w = swap white/black side (T/W/F only before the first
move), q = quit.
"""

import subprocess
import sys
import time
from collections import deque
from multiprocessing import shared_memory
from pathlib import Path

import chess
import cv2
import numpy as np

import hand_watch as hw
from camera import open_camera
from green_corners import (GRID_N, TEMPLATE_MARGIN, TEMPLATE_SIZE,
                           BoardTracker, board_homography, grid_ticks,
                           rectify_to_template)

# --------------------------------------------------------------- parameters

# Move detection: the rectified board must be still for STABLE_FRAMES
# before its difference from the reference position is interpreted.
# Both thresholds get re-measured from the camera noise at calibration.
STABLE_FRAMES = 8        # still frames before evaluating a change
MOTION_EPS = 2.0         # mean frame-to-frame diff that counts as motion
CHANGE_THRESH = 10.0     # mean |diff| vs reference that flags a square
REF_FRAMES = 10          # stable frames blended into a reference image
CAL_FRAMES = 20          # frames accumulated during calibration

# An arm resting quasi-still over the board can slip past the motion
# gate: a move is committed only after the SAME reading persists for
# several evaluations after motion ceased (a hand's interpretation does
# not persist, a played move does), and a change touching too many
# squares at once is treated as occlusion, not as a move.
CONFIRM_FRAMES = 6       # consecutive agreeing evaluations to commit
MAX_HOT = 6              # more changed squares than this = hand/occlusion

# One-shot orientation detection on the starting position (armies axis
# + which side is white), same idea as before but used only once. Same
# continuous mean-|diff| statistic as move detection (no fixed pixel
# threshold, which saturates on a real photo's wood grain/webcam noise
# and can silently invert the empty-vs-occupied comparison).
PATCH = 24               # normalized patch side for orientation stats
ORIENT_MIN_GAP = 4.0     # min empty/occupied separation to trust (gray levels)
ORIENT_MIN_RATIO = 1.4   # occupied score must be at least this x the empty one
MIN_COLOR_GAP = 12.0     # min brightness gap between the two armies

INNER_FRACTION = 0.5     # central part of the square used everywhere --
                         # smaller than it looks like it needs to be:
                         # shrinking it is what gives sample_boxes() more
                         # room to shift the window away from a
                         # steeply-foreshortened neighbour (see below)
SQUARE = (TEMPLATE_SIZE - 2 * TEMPLATE_MARGIN) / GRID_N

# Side-view overhang: seen from a low camera a piece covers its own
# square AND spills onto the next one away from the camera, so a single
# move lights up extra squares (and can mimic a shorter legal move). At
# a steep enough angle this happens even for short pieces (pawns) on
# whichever board axis ends up most foreshortened -- e.g. adjacent
# FILES if the armies face each other left/right in the rectified
# view, since a small pixel-level misalignment there is a much bigger
# fraction of that axis's (visually compressed) square. Three defenses,
# all fading out by themselves for an overhead camera:
#  - each square is scored on a window shifted away from the camera, so
#    the spill of the camera-ward neighbour falls outside it;
#  - squares lying right behind a piece of the tracked position (its
#    "spill shadow") have their evidence discounted;
#  - a move is committed only when no unrelated reading is nearly as
#    strong, otherwise the script waits for a cleaner look (or Y
#    commits the best guess by hand).
LEAN_REF = 0.12          # perspective strength of a "full" side view
SHADOW_FACTOR = 0.35     # score multiplier for spill-shadow squares
SHADOW_MIN_SHIFT = 3.0   # window shift (px) that activates the shadows
MARGIN = 1.3             # best reading must beat disjoint rivals by this
OVERHANG_MIN_OWN = 0.3   # min own-square signal (x change_thresh) before
                         # its overhang neighbour is allowed to vouch for
                         # it -- a square with NO signal of its own (pure
                         # noise, nothing happened there) must not be
                         # validated by an unrelated neighbour's noise;
                         # only a real but low-contrast change (same-
                         # colour piece on same-colour square) gets
                         # rescued this way.
EDGE_MARGIN = 2.0        # required ratio, in find_move()'s near/far edge
                         # probe, before trusting which of two same-line
                         # candidates is the real occupation versus the
                         # other's spill -- this auto-commits a move, so
                         # a marginal asymmetry must still fall back to
                         # asking (Y) rather than guess.

# Tracking jitter of 1-2 px would light up every piece edge in the
# diff: frames are re-aligned to the reference by phase correlation
# before scoring, and evaluation waits for the tracker's position LOCK.
ALIGN_MAX = 4.0          # trustable re-alignment (px); beyond = moved

# Hand/arm detection, offloaded to hand_watch.py (see that script and
# the module docstring above): a resting arm is treated exactly like
# fresh motion, resetting the move-confirmation counter -- wherever in
# the frame it is, this is a WHEN signal, not a WHERE one. Detection
# runs on the ORIGINAL camera frame (resized to a fixed canvas), not
# the rectified board crop, so a box comes back in that canvas's
# coordinates and is only scaled back to frame coordinates for display.
HAND_PRESENT_THRESH = 0.08  # detector score that counts as "hand there" --
                            # deliberately just above hand_watch.py's own
                            # CONF floor (0.05), so almost anything it
                            # reports at all gates move confirmation. A
                            # hand barely in frame (fingers only, cut off
                            # by the edge) or seen from an awkward angle
                            # scores low but is still a real hand; since
                            # this is a WHEN-only signal (see below), a
                            # false positive only costs a brief wait,
                            # while a false negative can let a move get
                            # read mid-placement -- worth being generous.
HAND_STALE_S = 1.0          # no fresh result for this long: ignore it
HAND_GRACE_S = 0.5          # keep gating as if the hand were still there
                            # for this long after the last frame it was
                            # actually seen in -- the zero-shot detector
                            # can drop out for a frame or two even while
                            # a hand is genuinely still resting over the
                            # board (flicker), and a gap like that must
                            # not read as "hand gone" and let the move-
                            # confirmation counters advance early.
HAND_COLOR = (255, 0, 255)

WIN = "Chess game"
WIN_BOARD = "Rectified board"

# Inner slice of each template square, precomputed.
_PAD = SQUARE * (1 - INNER_FRACTION) / 2
INNER = {(r, c): (slice(int(TEMPLATE_MARGIN + r * SQUARE + _PAD),
                        int(TEMPLATE_MARGIN + (r + 1) * SQUARE - _PAD)),
                  slice(int(TEMPLATE_MARGIN + c * SQUARE + _PAD),
                        int(TEMPLATE_MARGIN + (c + 1) * SQUARE - _PAD)))
         for r in range(8) for c in range(8)}
PLAY_AREA = (slice(TEMPLATE_MARGIN, TEMPLATE_SIZE - TEMPLATE_MARGIN),) * 2


def prep(rect):
    """Blurred float gray of the rectified board: all diffs happen here."""
    gray = cv2.cvtColor(rect, cv2.COLOR_BGR2GRAY)
    return cv2.GaussianBlur(gray, (5, 5), 0).astype(np.float32)


def square_scores(g, ref, boxes=None):
    """Mean |difference| from the reference, per template square,
    sampled inside `boxes` (defaults to the centered inner windows)."""
    boxes = boxes or INNER
    d = np.abs(g - ref)
    return np.array([[d[boxes[r, c]].mean() for c in range(8)]
                     for r in range(8)], dtype=np.float32)


def lean_vector(corners):
    """Template-plane direction the pieces lean toward, and how much.

    Direction: webcams sit roughly level, so pieces point up in the
    FRAME; mapping a small upward step through the inverse homography
    gives their direction in the template view -- robust to the board
    being rotated in the frame (edge-length heuristics are not).
    Amount: the perspective strength of the quad, measured as how far
    it is from a parallelogram (midpoints of the diagonals coincide for
    any affine view, so this is zero for an overhead camera at any
    rotation). Scaled by LEAN_REF."""
    tl, tr, br, bl = corners
    edges = np.linalg.norm(np.roll(corners, -1, axis=0) - corners, axis=1)
    persp = np.linalg.norm((tl + br) / 2 - (tr + bl) / 2) / edges.mean()
    H = board_homography(corners)
    center = np.float32([[[TEMPLATE_SIZE / 2, TEMPLATE_SIZE / 2]]])
    f = cv2.perspectiveTransform(center, H)
    f_up = f - np.float32([0, 30])
    back = cv2.perspectiveTransform(f_up, np.linalg.inv(H)).reshape(2)
    d = back - center.reshape(2)
    n = np.linalg.norm(d)
    if n < 1e-6:
        return np.zeros(2)
    return d / n * (persp / LEAN_REF)


def square_box(r, c, shift):
    """Scoring window for one template square, shifted by an ARBITRARY
    px vector and clamped to stay inside that square. Shared by
    sample_boxes() (every square, shift = away from the camera) and by
    the near/far occupation probe in find_move() (one square at a time,
    shift = explicitly toward or away from a specific neighbour, to
    tell a piece's own footprint from a neighbour's spill onto it)."""
    half = SQUARE / 2 - _PAD
    cx, cy = CENTERS[r, c] + shift
    x0 = int(np.clip(cx - half, TEMPLATE_MARGIN + c * SQUARE,
                     TEMPLATE_MARGIN + (c + 1) * SQUARE - 2 * half))
    y0 = int(np.clip(cy - half, TEMPLATE_MARGIN + r * SQUARE,
                     TEMPLATE_MARGIN + (r + 1) * SQUARE - 2 * half))
    side = int(2 * half)
    return (slice(y0, y0 + side), slice(x0, x0 + side))


def sample_boxes(corners):
    """Per-square scoring windows, shifted away from the camera by up to
    the window padding (full shift for a clear side view, none for an
    overhead one). Returns (boxes, shift_vector)."""
    v = lean_vector(corners)
    mag = float(np.hypot(*v))
    if mag < 1e-6:
        return dict(INNER), np.zeros(2)
    shift = v / mag * _PAD * min(1.0, mag)
    boxes = {(r, c): square_box(r, c, shift)
            for r in range(8) for c in range(8)}
    return boxes, shift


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


# --------------------------------------------------------- hand watcher


class HandWatcher:
    """Drives hand_watch.py -- a separate process -- over shared memory:
    this script writes each rectified frame in, that script writes a
    hand/arm presence score back, and neither blocks the other. Any
    failure (missing dependency, spawn error) just disables the extra
    signal: push() then reports "no hand, stale" forever and the
    caller keeps working from motion alone, same as before this
    existed."""

    def __init__(self):
        self.available = False
        self.frame_arr = self.meta_arr = self.result_arr = None
        self.frame_id = 0
        self.last_result_id = 0
        self.last_result_time = 0.0
        self.last_seen_time = 0.0   # last frame a hand actually scored
        self.ever_seen = False   # a real result has arrived at least once
        self._shms = []
        self.proc = None

    def _fresh_shm(self, name, size):
        """Creates a shared-memory block, clearing out a stale one left
        behind by a previous run that did not shut down cleanly."""
        try:
            shm = shared_memory.SharedMemory(name=name, create=True,
                                             size=size)
        except FileExistsError:
            stale = shared_memory.SharedMemory(name=name)
            stale.close()
            stale.unlink()
            shm = shared_memory.SharedMemory(name=name, create=True,
                                             size=size)
        self._shms.append(shm)
        return shm

    def start(self):
        try:
            shm_f = self._fresh_shm(hw.SHM_FRAME,
                                    int(np.prod(hw.FRAME_SHAPE)))
            shm_m = self._fresh_shm(hw.SHM_META, hw.META_LEN * 8)
            shm_r = self._fresh_shm(hw.SHM_RESULT, hw.RESULT_LEN * 8)
            self.frame_arr = np.ndarray(hw.FRAME_SHAPE, dtype=np.uint8,
                                        buffer=shm_f.buf)
            self.meta_arr = np.ndarray((hw.META_LEN,), dtype=np.int64,
                                       buffer=shm_m.buf)
            self.result_arr = np.ndarray((hw.RESULT_LEN,), dtype=np.float64,
                                         buffer=shm_r.buf)
            self.meta_arr[:] = 0
            self.result_arr[:] = 0
            script = Path(__file__).with_name("hand_watch.py")
            self.proc = subprocess.Popen([sys.executable, str(script)])
            self.last_result_time = time.time()
            self.available = True
        except Exception as e:
            print("Hand detector unavailable, using motion-only gating:", e)
            self.available = False

    def push(self, detect_frame):
        """Shares the latest detection-canvas frame (see hw.FRAME_SHAPE)
        and returns (detected, box, stale) for it -- box is in that
        SAME canvas's pixel coordinates, not the original camera
        frame's: whether it's actually relevant (over the board) is for
        the caller to decide, since only it knows where the board is.
        `detected` includes a short HAND_GRACE_S hold after the last
        real sighting, so the zero-shot detector missing a frame or two
        (a hand seen from an awkward angle can flicker in and out of
        its confidence) does not read as "hand gone" and let the move-
        confirmation counters creep forward while it is still there."""
        if not self.available:
            return False, None, True
        self.frame_id += 1
        self.frame_arr[:] = detect_frame
        self.meta_arr[0] = self.frame_id
        rid, score, x0, y0, x1, y1 = self.result_arr.tolist()
        now = time.time()
        if rid != self.last_result_id:
            self.last_result_id = rid
            self.last_result_time = now
            self.ever_seen = True
        stale = (not self.ever_seen) or (now - self.last_result_time
                                         > HAND_STALE_S)
        raw_detected = (not stale) and score >= HAND_PRESENT_THRESH
        if raw_detected:
            self.last_seen_time = now
        detected = raw_detected or (now - self.last_seen_time < HAND_GRACE_S)
        return detected, ((x0, y0, x1, y1) if raw_detected else None), stale

    def stop(self):
        if self.proc is not None:
            if self.meta_arr is not None:
                self.meta_arr[1] = 1  # ask hand_watch.py to exit cleanly
            self.proc.terminate()
            try:
                self.proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        for shm in self._shms:
            shm.close()
            try:
                shm.unlink()
            except FileNotFoundError:
                pass


def scale_box(box, sx, sy):
    x0, y0, x1, y1 = box
    return (x0 * sx, y0 * sy, x1 * sx, y1 * sy)


def draw_hand_box(img, box):
    """Simple axis-aligned rectangle -- box already in `img`'s own
    pixel coordinates, no warp needed."""
    if box is None:
        return
    x0, y0, x1, y1 = map(int, box)
    cv2.rectangle(img, (x0, y0), (x1, y1), HAND_COLOR, 2)
    cv2.putText(img, "hand", (x0, max(0, y0 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, HAND_COLOR, 2)


def draw_hand_quad(img, H, box):
    """Same box, warped through H (frame -> template) into whatever
    quadrilateral it lands on in the rectified debug view."""
    if box is None:
        return
    x0, y0, x1, y1 = box
    quad = np.float32([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])
    poly = cv2.perspectiveTransform(quad.reshape(-1, 1, 2), H)
    cv2.polylines(img, [poly.astype(np.int32)], True, HAND_COLOR, 2)


# ------------------------------------------------- one-shot orientation


def detect_orientation(rect):
    """From the STARTING position image: along which template axis the
    armies face each other and which side white plays from. Returns
    (transposed, white_at_bottom, warning): this is a best-effort GUESS
    used to preset the T/W/F manual toggles -- it never blocks
    calibration, so a wrong guess just means fixing one of those keys
    before the first move, not redoing the whole capture. `warning` is
    non-empty when the image gave a weak signal (worth a second look at
    the labels), but transposed/white_at_bottom are always usable."""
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
    return transposed, levels["bottom"] > levels["top"], warning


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


# ------------------------------------------------------------ move finding


def move_squares(board, move):
    """All chess squares whose appearance a move changes: from and to,
    plus the rook squares when castling and the captured pawn's square
    for en passant."""
    sqs = {move.from_square, move.to_square}
    if board.is_castling(move):
        rank = chess.square_rank(move.from_square)
        if board.is_kingside_castling(move):
            sqs |= {chess.square(7, rank), chess.square(5, rank)}
        else:
            sqs |= {chess.square(0, rank), chess.square(3, rank)}
    if board.is_en_passant(move):
        sqs.add(chess.square(chess.square_file(move.to_square),
                             chess.square_rank(move.from_square)))
    return sqs


def shadow_squares(game, sqmap, shift):
    """Squares in the 'spill shadow' of the tracked position: empty, but
    right behind an occupied square (away from the camera), where that
    piece's head shows up in the rectified view. Maps each such square
    to the occupied square casting the shadow onto it (rather than a
    flat set), so find_move() can tell a shadow apart from a piece's OWN
    one-square advance into it -- an ordinary pawn push landing exactly
    where its own departure square's overhang was already falling. Only
    a shadow cast by SOME OTHER, uninvolved piece should be discounted:
    that is the "pawn two-step mistaken for the one-step onto the
    square its own head just vacated" case this exists for."""
    mag = float(np.linalg.norm(shift))
    if mag < SHADOW_MIN_SHIFT:
        return {}
    ux, uy = shift / mag
    dr, dc = int(round(uy)), int(round(ux))
    if (dr, dc) == (0, 0):
        return {}
    out = {}
    for (r, c), sq in sqmap.items():
        if game.piece_at(sq) is None:
            continue
        rr, cc = r + dr, c + dc
        if 0 <= rr < 8 and 0 <= cc < 8:
            behind = sqmap[rr, cc]
            if game.piece_at(behind) is None:
                out[behind] = sq
    return out


def overhang_neighbor(sqmap, shift):
    """Maps every template square to the one square further from the
    camera (regardless of current occupancy) -- unlike shadow_squares(),
    which only looks at pieces already on the board, this is needed to
    recover a piece the same colour as the square it just landed on. A
    dark piece on a dark square barely changes that square's own reading,
    but the checkerboard guarantees the square its overhang spills onto
    is the OPPOSITE colour, so the change shows up there loud and clear
    instead. find_move() folds that neighbour's evidence back onto the
    square it came from so the real (low-contrast) destination is not
    missed in favour of its own spill."""
    mag = float(np.linalg.norm(shift))
    if mag < SHADOW_MIN_SHIFT:
        return {}
    ux, uy = shift / mag
    dr, dc = int(round(uy)), int(round(ux))
    if (dr, dc) == (0, 0):
        return {}
    out = {}
    for (r, c), sq in sqmap.items():
        rr, cc = r + dr, c + dc
        if 0 <= rr < 8 and 0 <= cc < 8:
            out[sq] = sqmap[rr, cc]
    return out


def resolve_edge_ambiguity(move, m2, sqs, sq2, sq_score, overhang, edge_probe):
    """Tries to settle a same-origin, same-line ambiguity (a pawn's
    one-step vs two-step, or a slider stopping short vs continuing) by
    checking WHERE inside each disputed square its reading actually
    sits, rather than just its overall score: a genuine occupation
    lights up fairly evenly across its square, while a neighbour's
    spill concentrates on the edge facing whichever square is really
    occupied. `sq_score` already holds each square's reading on the
    edge shifted AWAY from the camera (see sample_boxes()); for the two
    disputed squares, `edge_probe(sq, -1)` additionally reads the edge
    facing back toward the OTHER disputed square. A ratio near 1
    between the two means uniform, i.e. real; a low ratio means the
    reading is one-sided, i.e. spill.

    Returns (winning_move, its_score) if exactly one side reads clearly
    uniform while the other reads clearly one-sided, by EDGE_MARGIN;
    None otherwise -- including when the pair isn't on the camera's
    real overhang axis at all, in which case there is no optical story
    connecting the two squares to test in the first place, and the
    caller falls back to asking (Y)."""
    if edge_probe is None or len(sqs) != 2 or len(sq2) != 2:
        return None
    if move.from_square != m2.from_square:
        return None
    o = move.from_square
    t1, = sqs - {o}
    t2, = sq2 - {o}
    if overhang.get(o) == t1 and overhang.get(t1) == t2:
        near, near_move = t1, move
        far, far_move = t2, m2
    elif overhang.get(o) == t2 and overhang.get(t2) == t1:
        near, near_move = t2, m2
        far, far_move = t1, move
    else:
        return None
    near_away, far_away = sq_score[near], sq_score[far]
    near_ratio = near_away / max(edge_probe(near, -1), 1e-6)
    far_ratio = far_away / max(edge_probe(far, -1), 1e-6)
    if near_ratio > EDGE_MARGIN * far_ratio:
        return near_move, near_away
    if far_ratio > EDGE_MARGIN * near_ratio:
        return far_move, far_away
    return None


def find_move(board, sq_score, thresh, shadows=None, overhang=None,
              edge_probe=None):
    """The legal move that best explains the changed squares: ALL of its
    squares must have changed above the threshold (min-score: a move
    gets no credit for one huge square, every square must move), with
    spill-shadow squares discounted -- UNLESS the shadow is cast by the
    very square this candidate moves away from, i.e. the candidate is
    simply advancing into where its own overhang already fell (an
    ordinary one-square move in the lean direction). That is a real
    occupation, not a false reading borrowed from an uninvolved piece,
    so it must not be held to the discounted (higher) bar. A square that
    barely changed on its own (a piece the same colour as its square)
    gets credit anyway if its own overhang neighbour -- guaranteed the
    OPPOSITE colour by the checkerboard, hence high-contrast -- reads
    strongly and is otherwise unoccupied; see overhang_neighbor(). That
    rescue only kicks in once the square ALREADY shows some signal of
    its own (OVERHANG_MIN_OWN): a square with nothing happening on it at
    all must not be validated purely by an unrelated neighbour's noise,
    or any of dozens of legal moves checked each frame could borrow
    stray noise into a phantom candidate. Among
    the fitting moves, the one explaining MORE squares wins first --
    castling would otherwise lose to its own rook move, whose two
    squares changed just as much -- then the higher min-score. A
    runner-up nearly as strong means the diff supports two genuinely
    different readings and it is better to wait than to guess -- UNLESS
    the runner-up's squares are entirely a subset of the winner's (the
    castling/rook-move case above, already settled by square count, not
    a real rival). Sharing just the origin does not exempt a runner-up:
    a pawn's one-step and two-step both touch it but land on two
    different squares, and that IS the ambiguity this guard exists to
    catch.

    Returns (move, score, why, guess): move is None whenever the read
    isn't trustworthy enough to auto-commit (no candidate, or an
    ambiguous one), but `guess` still carries the best-scoring
    candidate whenever there is one, so the caller can offer it as a
    manual "commit anyway" option (Y) instead of being stuck waiting
    for a cleaner read that may never come at this camera angle."""
    shadows = shadows or {}
    overhang = overhang or {}
    cands = []
    for m in board.legal_moves:
        if m.promotion and m.promotion != chess.QUEEN:
            continue  # same footprint as the queen promotion
        sqs = move_squares(board, m)
        discounted = []
        for sq in sqs:
            ev = sq_score[sq]
            nb = overhang.get(sq)
            if (nb is not None and ev >= OVERHANG_MIN_OWN * thresh
                    and board.piece_at(nb) is None):
                ev = max(ev, sq_score[nb])
            factor = (SHADOW_FACTOR
                     if shadows.get(sq) not in (None, m.from_square) else 1.0)
            discounted.append(ev * factor)
        score = min(discounted)
        if score >= thresh:
            # Total evidence breaks min-score ties between moves that
            # share their weakest square (e.g. the same from-square).
            cands.append((len(sqs), score, sum(discounted), m, sqs))
    if not cands:
        return None, 0.0, "no legal move fits the changed squares", None
    cands.sort(key=lambda t: (t[0], t[1], t[2]), reverse=True)
    _, score, _, move, sqs = cands[0]
    for _, s2, _, m2, sq2 in cands[1:]:
        # A rival counts unless its squares are a subset of the winner's
        # (castling's rook-move submove, already outscored by len(sqs)
        # above -- not a real alternative). Sharing squares otherwise is
        # NOT enough to wave a rival through: a pawn's one-step and
        # two-step both touch its origin, but land on two genuinely
        # different squares -- the classic case this guard exists for.
        if not (sq2 <= sqs) and score < MARGIN * s2:
            # A same-origin, same-line pair (a pawn's one-step vs
            # two-step, or a slider stopping short vs continuing on) is
            # undecidable from each square's OVERALL mean-|diff| score
            # alone: EITHER square being the real destination casts a
            # plausible overhang onto the other -- the far square as the
            # near square's own arrival spill (see overhang_neighbor()),
            # or the near square as the far square's departure-from-
            # origin spill (see shadow_squares()). resolve_edge_ambiguity()
            # digs one level deeper, checking WHERE inside each square
            # the reading sits rather than just its total, which CAN
            # tell them apart when the asymmetry is clear; it still
            # returns None (stays ambiguous, waits for Y) when the pair
            # isn't on the camera's real overhang axis, or the two
            # readings aren't decisively one-sided vs. uniform.
            resolved = resolve_edge_ambiguity(move, m2, sqs, sq2, sq_score,
                                              overhang, edge_probe)
            if resolved is not None:
                winner, wscore = resolved
                return winner, wscore, "", winner
            return None, score, (f"ambiguous: {board.san(move)} vs "
                                 f"{board.san(m2)}"), move
    return move, score, "", move


# ------------------------------------------------------------------ drawing


def square_centers():
    t = TEMPLATE_MARGIN + (np.arange(GRID_N) + 0.5) * SQUARE
    return np.array([[x, y] for y in t for x in t],
                    dtype=np.float32).reshape(GRID_N, GRID_N, 2)


CENTERS = square_centers()

LABEL_STYLE = {"w": ((255, 255, 255), (0, 0, 0)),
               "b": ((30, 30, 30), (255, 255, 255))}


def put_label(img, text, center, color_key):
    fill, outline = LABEL_STYLE[color_key]
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
    org = (int(center[0] - tw / 2), int(center[1] + th / 2))
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.55, outline, 4)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.55, fill, 2)


def piece_labels(board, sqmap):
    """Template-square labels ('wN', 'bQ', ...) of the tracked position."""
    labels = {}
    for rc, sq in sqmap.items():
        piece = board.piece_at(sq)
        if piece:
            labels[rc] = ("w" if piece.color else "b") + \
                piece.symbol().upper()
    return labels


HL_COLORS = {"from": (0, 210, 230), "to": (60, 200, 0)}  # BGR
HL_ALPHA = 0.35


def square_rect(r, c):
    x0 = int(TEMPLATE_MARGIN + c * SQUARE)
    y0 = int(TEMPLATE_MARGIN + r * SQUARE)
    return x0, y0, int(SQUARE)


def fill_square(img, r, c, color):
    """Alpha-fills one template square (last-move highlight)."""
    x0, y0, s = square_rect(r, c)
    roi = img[y0:y0 + s, x0:x0 + s]
    roi[:] = (roi * (1 - HL_ALPHA)
              + np.array(color, dtype=np.float32) * HL_ALPHA).astype(np.uint8)


def draw_board_view(view, labels, hot, boxes=None, highlights=()):
    """Grid, labels, last-move highlight and changed-square outlines on
    the rectified board. The outlines show the actual (lean-shifted)
    scoring windows."""
    boxes = boxes or INNER
    for (r, c), kind in highlights:
        fill_square(view, r, c, HL_COLORS[kind])
    t = grid_ticks().astype(int)
    for v in t:
        cv2.line(view, (t[0], v), (t[-1], v), (0, 200, 255), 1)
        cv2.line(view, (v, t[0]), (v, t[-1]), (0, 200, 255), 1)
    for r, c in hot:
        y, x = boxes[r, c]
        cv2.rectangle(view, (x.start - 4, y.start - 4),
                      (x.stop + 4, y.stop + 4), (0, 0, 255), 2)
    if labels:
        for (r, c), text in labels.items():
            put_label(view, text, CENTERS[r, c], text[0])


def fill_squares_frame(frame, H, highlights):
    """Projects the highlighted squares into the camera frame and
    alpha-fills them there too."""
    if not highlights:
        return
    overlay = frame.copy()
    for (r, c), kind in highlights:
        x0, y0, s = square_rect(r, c)
        quad = np.float32([[x0, y0], [x0 + s, y0],
                           [x0 + s, y0 + s], [x0, y0 + s]])
        poly = cv2.perspectiveTransform(quad.reshape(-1, 1, 2), H)
        cv2.fillPoly(overlay, [poly.astype(np.int32)], HL_COLORS[kind])
    cv2.addWeighted(overlay, HL_ALPHA, frame, 1 - HL_ALPHA, 0, dst=frame)


# ---------------------------------------------------------------- main loop


def main():
    cap = open_camera(sys.argv[1] if len(sys.argv) > 1 else None)
    tracker = BoardTracker()   # the board is green_corners' business

    cal_shots = None                      # frames accumulated by calibration
    game = None                           # chess.Board() once calibrated
    orient = None                         # (transposed, white_at_bottom)
    mirrored = False
    sqmap = None                          # template (r, c) -> chess.Square
    reference = None                      # gray image of the last position
    motion_eps, change_thresh = MOTION_EPS, CHANGE_THRESH
    prev_gray = None                      # previous rectified gray
    stable = 0                            # consecutive still frames
    recent = deque(maxlen=REF_FRAMES)     # last still frames (next reference)
    undo = []                             # (board copy, reference) stack
    last_move, note = "", ""
    boxes, boxes_key = None, None         # lean-shifted scoring windows
    box_shift = np.zeros(2)               # current window shift (px)
    printed_shift = np.zeros(2)           # last shift reported on stdout
    pending_move, pending_count = None, 0  # move awaiting confirmation
    last_hl = []                          # last-move highlight squares
    inv_map = None                        # chess.Square -> template (r, c)
    candidate = None                      # (move, score) offered for Y
    hand = HandWatcher()
    hand.start()

    def commit(move, sc):
        """Applies `move` right now: shared by the automatic
        confirmation path and the manual Y override, so pressing Y
        early or on an ambiguous read behaves exactly like a normal
        confirmed move."""
        nonlocal reference, last_move, last_hl, stable, pending_move
        nonlocal pending_count, note, candidate
        undo.append((game.copy(), reference))
        san = game.san(move)
        n = game.fullmove_number
        dots = "." if game.turn else "..."
        last_move = f"{n}{dots}{san}"
        last_hl = [(inv_map[move.from_square], "from"),
                   (inv_map[move.to_square], "to")]
        game.push(move)
        reference = np.median(np.stack(recent), axis=0) if recent else g
        stable = 0
        recent.clear()
        pending_move, pending_count = None, 0
        candidate = None
        note = ""
        print("Move:", last_move, f"(score {sc:.1f})")

    cv2.namedWindow(WIN)
    cv2.setMouseCallback(WIN, tracker.on_mouse)

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            # Hand detection runs on the ORIGINAL frame, before any
            # overlay is drawn on it and before we know this frame's
            # board position -- resized to the detector's fixed canvas,
            # never mind the camera's native resolution.
            detect_frame = cv2.resize(frame, (hw.FRAME_SHAPE[1],
                                              hw.FRAME_SHAPE[0]))
            hand_detected, hand_box_raw, _ = hand.push(detect_frame)

            corners, track_status = tracker.update(frame)

            hot, labels = [], None
            # The hand signal only says WHEN something might be
            # happening (gate move confirmation), not WHERE -- any
            # detected hand counts, wherever in the frame it is; being
            # this permissive is deliberate; requiring it to overlap
            # the tracked board quad added a coordinate mapping that
            # could itself go wrong for no real benefit here.
            hand_present = hand_detected
            hand_box = (scale_box(hand_box_raw, frame.shape[1] / hw.FRAME_SHAPE[1],
                                  frame.shape[0] / hw.FRAME_SHAPE[0])
                       if hand_box_raw is not None else None)
            game_status = ""
            if corners is None:
                # No board this frame: the game state survives, the image
                # pipeline restarts when the tracker re-acquires.
                prev_gray, stable = None, 0
                recent.clear()
                candidate = None
                if cal_shots is not None:
                    cal_shots = None
                    game_status = "calibration aborted: board lost"
            else:
                rect = rectify_to_template(frame, corners)
                g = prep(rect)
                # Scoring windows follow the camera viewpoint (recomputed
                # only when the tracked corners actually move, reported only
                # when the shift changes appreciably).
                if boxes_key is None or np.abs(corners - boxes_key).max() > 0.5:
                    boxes, box_shift = sample_boxes(corners)
                    boxes_key = corners.copy()
                    if np.linalg.norm(box_shift - printed_shift) > 2.0:
                        printed_shift = box_shift.copy()
                        print(f"Overhang compensation: scoring windows shifted "
                              f"({box_shift[0]:+.0f}, {box_shift[1]:+.0f}) px")

                if cal_shots is not None:
                    # -------------------- calibration -----------------------
                    cal_shots.append(rect)
                    game_status = (f"calibrating {len(cal_shots)}/{CAL_FRAMES}: "
                                   "keep everything still")
                    if len(cal_shots) >= CAL_FRAMES:
                        median = np.median(np.stack(cal_shots),
                                           axis=0).astype(np.uint8)
                        # Orientation is a best-effort GUESS (used to
                        # preset the T/W/F toggles) and never blocks
                        # starting the game: the reference image and
                        # noise thresholds below are what actually
                        # matter for move detection, and don't depend
                        # on guessing the starting position right.
                        transposed, wab, warning = detect_orientation(median)
                        orient = (transposed, wab)
                        sqmap = square_map(transposed, wab, mirrored)
                        inv_map = {sq: rc for rc, sq in sqmap.items()}
                        last_hl = []
                        pending_move, pending_count = None, 0
                        candidate = None
                        game = chess.Board()
                        reference = prep(median)
                        # Noise floor -> thresholds: the position did not
                        # change during calibration, so any diff is noise.
                        grays = [prep(s) for s in cal_shots]
                        noise = np.concatenate(
                            [square_scores(x, reference, boxes).ravel()
                             for x in grays[-5:]])
                        change_thresh = max(CHANGE_THRESH,
                                            float(np.percentile(noise, 99))
                                            * 3.0)
                        inst = [np.abs(a[PLAY_AREA] - b[PLAY_AREA]).mean()
                                for a, b in zip(grays, grays[1:])]
                        motion_eps = max(MOTION_EPS,
                                         float(np.percentile(inst, 95)) * 3.0)
                        undo.clear()
                        last_move, note = "", (warning or "")
                        prev_gray, stable = None, 0
                        recent.clear()
                        side = {(False, True): "bottom", (False, False): "top",
                                (True, True): "right", (True, False): "left"}[
                                    (transposed, wab)]
                        print(f"Calibrated: white plays from the {side} of "
                              f"the rectified view | change>{change_thresh:.1f}"
                              f" motion>{motion_eps:.1f}")
                        if warning:
                            print("Orientation guess is unsure:", warning)
                        cal_shots = None

                elif game is not None:
                    # ------------------- move detection ---------------------
                    if prev_gray is not None:
                        inst = np.abs(g[PLAY_AREA] - prev_gray[PLAY_AREA]).mean()
                        if inst > motion_eps or hand_present:
                            stable = 0
                            recent.clear()
                            # Confirmations must all come AFTER the hand left.
                            pending_move, pending_count = None, 0
                            candidate = None
                        else:
                            stable += 1
                            recent.append(g)
                    prev_gray = g

                    # With the automatic LOCK on, moves are evaluated only
                    # while the tracker holds a frozen position: a swimming
                    # rectification lights up spurious squares everywhere.
                    settled = (tracker.locked_corners is not None
                               or not tracker.lock_enabled)
                    if (settled and stable >= STABLE_FRAMES
                            and reference is not None):
                        ga, off = align_to(g, reference)
                        if ga is None:
                            note = f"view off by {off:.1f}px"
                            ga = g
                            scores = None
                        else:
                            scores = square_scores(ga, reference, boxes)
                        shadows = (shadow_squares(game, sqmap, box_shift)
                                  if scores is not None else {})
                        overhang = (overhang_neighbor(sqmap, box_shift)
                                   if scores is not None else {})
                        # Same discount find_move() applies: a spill-shadow
                        # square reading "changed" is overhang, not a second
                        # square touched by hand, and must not inflate the
                        # hand-occlusion wording below either.
                        hot = ([] if scores is None else
                               [(r, c) for r in range(8) for c in range(8)
                                if scores[r, c] * (SHADOW_FACTOR
                                    if sqmap[r, c] in shadows else 1.0)
                                    >= change_thresh])
                        if hot:
                            sq_score = {sqmap[rc]: float(scores[rc])
                                        for rc in sqmap}

                            def edge_probe(sq, sign):
                                """One square's reading on the edge
                                shifted by `sign * box_shift` -- sign=-1
                                probes back toward a specific neighbour
                                instead of sample_boxes()'s fixed away-
                                from-camera direction. See
                                resolve_edge_ambiguity()."""
                                r, c = inv_map[sq]
                                box = square_box(r, c, sign * box_shift)
                                return float(np.abs(ga[box]
                                                    - reference[box]).mean())

                            move, sc, why, guess = find_move(
                                game, sq_score, change_thresh, shadows,
                                overhang, edge_probe)
                            # Whatever the outcome, keep the best guess
                            # around: Y lets the user commit it by hand
                            # instead of waiting for a cleaner read that
                            # may never come at this camera angle.
                            candidate = (guess, sc) if guess else None
                            if move is None:
                                # A legal move that explains EVERY changed
                                # square (find_move's own bar, already
                                # backed by the ambiguity check) beats a
                                # raw square count -- MAX_HOT only colors
                                # the message once that bar isn't met,
                                # rather than vetoing the read before
                                # find_move gets a chance at it. A piece
                                # landing on its new square casts its OWN
                                # overhang shadow, which the pre-move
                                # `shadows` set can't predict, so a real
                                # move can legitimately light up more than
                                # MAX_HOT squares.
                                note = (f"{len(hot)} squares changed (hand?)"
                                       if len(hot) > MAX_HOT else why) + \
                                       (" | Y to confirm" if guess else "")
                                pending_move, pending_count = None, 0
                            elif move != pending_move:
                                pending_move, pending_count = move, 1
                                note = (f"confirming {game.san(move)} "
                                        f"(1/{CONFIRM_FRAMES}, or Y now)")
                            elif pending_count + 1 < CONFIRM_FRAMES:
                                pending_count += 1
                                note = (f"confirming {game.san(move)} "
                                        f"({pending_count}/{CONFIRM_FRAMES}"
                                        ", or Y now)")
                            else:
                                commit(move, sc)

                    moving = ("..." if stable < STABLE_FRAMES
                              else "still" if settled else "waiting for lock")
                    turn = "white" if game.turn else "black"
                    game_status = f"{turn} to move | {moving}"
                    if last_move:
                        game_status += f" | last: {last_move}"
                    if note:
                        game_status += f" | {note}"
                    if game.is_game_over():
                        game_status = f"game over ({game.result()})"
                    labels = piece_labels(game, sqmap)

                else:
                    game_status = ("set up the START position and press S")

                if hand_present:
                    game_status += " | hand over board"

                H = board_homography(corners)
                view = rect.copy()
                draw_board_view(view, labels, hot, boxes, last_hl)
                if hand_box is not None:
                    draw_hand_quad(view, np.linalg.inv(H), hand_box)
                cv2.imshow(WIN_BOARD, view)
                draw_hand_box(frame, hand_box)
                if labels or last_hl:
                    fill_squares_frame(frame, H, last_hl)
                    if labels:
                        pts = cv2.perspectiveTransform(
                            CENTERS.reshape(-1, 1, 2), H).reshape(GRID_N,
                                                                  GRID_N, 2)
                        for (r, c), text in labels.items():
                            put_label(frame, text, pts[r, c], text[0])

            cv2.putText(frame, track_status, (10, 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            if game_status:
                cv2.putText(frame, game_status, (10, 52),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (180, 255, 180), 2)
            cv2.imshow(WIN, frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("s") and corners is not None and cal_shots is None:
                cal_shots = []
            elif key == ord("y") and candidate is not None:
                # Manual override: commit the best-guess move right
                # now, whether it was still confirming or rejected as
                # ambiguous -- the human watching the board is the
                # final authority.
                commit(*candidate)
            elif key == ord("u") and undo:
                game, reference = undo.pop()
                stable = 0
                recent.clear()
                pending_move, pending_count = None, 0
                candidate = None
                last_hl = []
                last_move = "undone"
                print("Last move undone")
            elif key == ord("f") and game is not None and not game.move_stack:
                mirrored = not mirrored
                sqmap = square_map(*orient, mirrored)
                inv_map = {sq: rc for rc, sq in sqmap.items()}
                print("Files mirrored (K/Q swapped)")
            elif key == ord("t") and game is not None and not game.move_stack:
                # The auto-guessed armies axis was wrong (labels don't
                # match what's on the board): swap it manually.
                orient = (not orient[0], orient[1])
                sqmap = square_map(*orient, mirrored)
                inv_map = {sq: rc for rc, sq in sqmap.items()}
                print("Armies axis swapped (transposed)")
            elif key == ord("w") and game is not None and not game.move_stack:
                # The auto-guessed white/black side was wrong: swap it.
                orient = (orient[0], not orient[1])
                sqmap = square_map(*orient, mirrored)
                inv_map = {sq: rc for rc, sq in sqmap.items()}
                print("White/black side swapped")

    finally:
        hand.stop()
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
