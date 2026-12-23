"""
From the boxes LocateAnything reports to the squares the pieces stand on: the
base-point models, their calibration on the start position, and which part of
the board a look should cover.
"""
import cv2
import numpy as np

from .board_tracker import GRID_N, TEMPLATE_MARGIN, TEMPLATE_SIZE
from .geometry import SQUARE

SQUARE_CHANGE = 10.0  # mean gray diff of a square to drop its detections
ROI_SPAN = 5          # largest changed area (squares per side) looked at in a crop
ROI_PAD = 0.75        # squares of context around the changed area in a crop
ROI_LOOKS = 3         # crop looks before falling back to the whole board
CALIB_MARGIN = 1.0    # score a model needs over the original to replace it
CALIB_MIN_FOUND = 12  # start-position pieces a model must find to be believed
MAX_PIECE_W = 1.9     # widest box (in squares) taken for a single piece
MAX_PIECE_H = 2.7     # tallest box (in squares) taken for a single piece


def color_of(label):
    label = label.lower()
    return "w" if "white" in label else "b" if "black" in label else "?"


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


def fit_field(looks, truth, lean):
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


def choose_model(looks, truth, lean):
    """Score every base-point model against the known start position.
    Returns (model, name, report text)."""
    models = [("lean x0.3 (the original)", None),
              ("box centre", dict(mode="centre")),
              ("lean x0.15", dict(mode="lean", k=0.15)),
              ("lean x0.5", dict(mode="lean", k=0.5)),
              ("lean reversed x0.15", dict(mode="lean", k=-0.15)),
              ("lean reversed x0.3", dict(mode="lean", k=-0.3))]
    field = fit_field(looks, truth, lean)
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
    return best[4], best[3], "\n".join(L)
