"""
The rectified board in numbers: where each square sits in the template, and
which way the pieces lean in it. Shared by the image diff, the drawing and
the piece readers, so there is one definition of each.
"""
import cv2
import numpy as np

from .board_tracker import (GRID_N, TEMPLATE_MARGIN, TEMPLATE_SIZE,
                            board_homography)

INNER_FRACTION = 0.5     # central part of the square used everywhere --
                         # smaller than it looks like it needs to be:
                         # shrinking it is what gives sample_boxes() more
                         # room to shift the window away from a
                         # steeply-foreshortened neighbour (see below)
SQUARE = (TEMPLATE_SIZE - 2 * TEMPLATE_MARGIN) / GRID_N

LEAN_REF = 0.12          # perspective strength of a "full" side view

# Inner slice of each template square, precomputed.
_PAD = SQUARE * (1 - INNER_FRACTION) / 2
INNER = {(r, c): (slice(int(TEMPLATE_MARGIN + r * SQUARE + _PAD),
                        int(TEMPLATE_MARGIN + (r + 1) * SQUARE - _PAD)),
                  slice(int(TEMPLATE_MARGIN + c * SQUARE + _PAD),
                        int(TEMPLATE_MARGIN + (c + 1) * SQUARE - _PAD)))
         for r in range(8) for c in range(8)}
PLAY_AREA = (slice(TEMPLATE_MARGIN, TEMPLATE_SIZE - TEMPLATE_MARGIN),) * 2


def square_centers():
    t = TEMPLATE_MARGIN + (np.arange(GRID_N) + 0.5) * SQUARE
    return np.array([[x, y] for y in t for x in t],
                    dtype=np.float32).reshape(GRID_N, GRID_N, 2)


CENTERS = square_centers()


def square_rect(r, c):
    x0 = int(TEMPLATE_MARGIN + c * SQUARE)
    y0 = int(TEMPLATE_MARGIN + r * SQUARE)
    return x0, y0, int(SQUARE)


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


def unit_lean(corners):
    """lean_vector() with its length capped at 1 (a full side view)."""
    v = lean_vector(corners)
    n = float(np.linalg.norm(v))
    return v / n if n > 1.0 else v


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
