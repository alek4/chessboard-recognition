"""
Overlays on the camera frame and on the rectified board, and the per-square
diff report shown after each move.
"""
import chess
import cv2
import numpy as np

from . import ui
from .board_tracker import TEMPLATE_SIZE, grid_ticks
from .correction import EDIT_FROM, EDIT_TO
from .diff import align_to, square_scores
from .geometry import CENTERS, INNER, SQUARE, square_rect

HAND_COLOR = (255, 0, 255)
SHADOW_HP_SIGMA_SQUARES = 2.0  # high-pass radius for the diff report,
                               # in squares -- see _remove_shadows()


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


HL_COLORS = {"from": (0, 210, 230), "to": (60, 200, 0),   # BGR
             "edit_from": EDIT_FROM, "edit_to": EDIT_TO}
HL_ALPHA = 0.35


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
    ui.draw_grid(view, grid_ticks())
    for r, c in hot:
        y, x = boxes[r, c]
        ui.outline_square(view, x.start - 4, y.start - 4,
                          x.stop + 4, y.stop + 4, ui.DANGER)
    if labels:
        for (r, c), text in labels.items():
            ui.draw_piece(view, text, CENTERS[r, c])


DIFF_WIN = "Square diff (last move)"


def _remove_shadows(g):
    """High-pass version of a rectified gray image: subtracts a heavily
    blurred copy of itself. A shadow (hand, arm, changing light) is a
    large, smooth, slow-varying blob spanning many squares -- exactly
    what a wide Gaussian blur captures -- while a piece's silhouette is
    sharp detail at the scale of a single square. Subtracting the blurred
    version cancels the former and keeps the latter, so the diff below
    reflects what actually sits on each square rather than how it's lit."""
    sigma = SHADOW_HP_SIGMA_SQUARES * SQUARE
    return g - cv2.GaussianBlur(g, (0, 0), sigmaX=sigma)


def square_diff_report(before, after, boxes, inv_map, label):
    """Prints and displays, for every square, how much it changed
    between the position before and after a just-committed move -- the
    same idea move detection uses (mean |diff| per square), just
    reported for all 64 squares instead of only the ones that crossed
    the change threshold. `after` is re-aligned to `before` first, same
    as move detection does, and both are run through _remove_shadows()
    first so a shadow sweeping across the board isn't mistaken for a
    change to every square it crosses."""
    aligned, _ = align_to(after, before)
    if aligned is None:
        aligned = after
    hp_before, hp_after = _remove_shadows(before), _remove_shadows(aligned)
    scores = square_scores(hp_after, hp_before, boxes)

    print(f"Square changes after {label} (mean |diff|, shadow-filtered):")
    for rank in range(7, -1, -1):
        row = [f"{chess.square_name(chess.square(file, rank))}:"
               f"{scores[inv_map[chess.square(file, rank)]]:5.1f}"
               for file in range(8)]
        print("  " + " ".join(row))

    def panel(img, title):
        bgr = cv2.cvtColor(np.clip(img, 0, 255).astype(np.uint8),
                           cv2.COLOR_GRAY2BGR)
        t = grid_ticks().astype(int)
        for v in t:
            cv2.line(bgr, (t[0], v), (t[-1], v), (0, 200, 255), 1)
            cv2.line(bgr, (v, t[0]), (v, t[-1]), (0, 200, 255), 1)
        cv2.putText(bgr, title, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (0, 255, 255), 2)
        return bgr

    # Per-square solid fill (not a raw pixel heatmap): scores are only
    # meaningful averaged over a square anyway, and filling avoids
    # painting the board's decorative border with leftover high-
    # frequency noise the way a pixel-level heatmap would.
    cmap = cv2.applyColorMap(np.arange(256, dtype=np.uint8).reshape(1, 256),
                             cv2.COLORMAP_JET).reshape(256, 3)
    cap = max(float(scores.max()), 1.0)
    heat = np.zeros((TEMPLATE_SIZE, TEMPLATE_SIZE, 3), np.uint8)
    for r in range(8):
        for c in range(8):
            x0, y0, s = square_rect(r, c)
            color = cmap[int(np.clip(scores[r, c] / cap * 255, 0, 255))]
            cv2.rectangle(heat, (x0, y0), (x0 + s, y0 + s),
                         color.tolist(), -1)
    t = grid_ticks().astype(int)
    for v in t:
        cv2.line(heat, (t[0], v), (t[-1], v), (0, 200, 255), 1)
        cv2.line(heat, (v, t[0]), (v, t[-1]), (0, 200, 255), 1)
    for r in range(8):
        for c in range(8):
            put_label(heat, f"{scores[r, c]:.0f}", CENTERS[r, c], "w")
    cv2.putText(heat, f"DIFF ({label})", (8, 20), cv2.FONT_HERSHEY_SIMPLEX,
                0.6, (255, 255, 255), 2)

    cv2.imshow(DIFF_WIN, np.hstack(
        [panel(before, "BEFORE"), panel(aligned, "AFTER"), heat]))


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
