"""
The look of the windows: a dark, flat theme drawn with OpenCV.

  - the board window is the rectified board with a side panel next to it
    (whose turn it is, what the system is doing, the move list, clickable
    buttons); the board stays at the window's origin so its pixels are still
    template pixels,
  - pieces are drawn as discs with their letter,
  - the camera window gets a translucent status bar instead of loose text.

Pure drawing: no state of its own. The buttons are returned by `buttons()` so
the main loop can turn a click into the key it stands for.
"""
import cv2
import numpy as np

from .board_tracker import TEMPLATE_SIZE

PANEL_W = 330
FONT = cv2.FONT_HERSHEY_SIMPLEX
AA = cv2.LINE_AA

# BGR
BG = (30, 26, 24)
CARD = (46, 40, 37)
CARD_HI = (64, 56, 52)
TEXT = (240, 236, 232)
MUTED = (160, 152, 146)
ACCENT = (235, 165, 70)      # blue
OK = (130, 205, 100)         # green
WARN = (60, 185, 245)        # amber
DANGER = (95, 95, 235)       # red


def _text_size(text, scale, thick=1):
    (w, h), _ = cv2.getTextSize(text, FONT, scale, thick)
    return w, h


def fit(text, scale, max_w, thick=1):
    """`text` cut with '..' so that it is at most `max_w` pixels wide."""
    if _text_size(text, scale, thick)[0] <= max_w:
        return text
    while text and _text_size(text + "..", scale, thick)[0] > max_w:
        text = text[:-1]
    return text + ".."


def text(img, s, org, scale=0.5, color=TEXT, thick=1):
    cv2.putText(img, s, (int(org[0]), int(org[1])), FONT, scale, color, thick, AA)


def rrect(img, x0, y0, x1, y1, r, color, thickness=-1):
    """Rounded rectangle, filled (thickness -1) or outlined."""
    r = int(max(0, min(r, (x1 - x0) // 2, (y1 - y0) // 2)))
    if thickness < 0:
        cv2.rectangle(img, (x0 + r, y0), (x1 - r, y1), color, -1)
        cv2.rectangle(img, (x0, y0 + r), (x1, y1 - r), color, -1)
        for cx, cy in ((x0 + r, y0 + r), (x1 - r, y0 + r),
                       (x0 + r, y1 - r), (x1 - r, y1 - r)):
            cv2.circle(img, (cx, cy), r, color, -1, AA)
        return
    cv2.line(img, (x0 + r, y0), (x1 - r, y0), color, thickness, AA)
    cv2.line(img, (x0 + r, y1), (x1 - r, y1), color, thickness, AA)
    cv2.line(img, (x0, y0 + r), (x0, y1 - r), color, thickness, AA)
    cv2.line(img, (x1, y0 + r), (x1, y1 - r), color, thickness, AA)
    for cx, cy, a in ((x0 + r, y0 + r, 180), (x1 - r, y0 + r, 270),
                      (x0 + r, y1 - r, 90), (x1 - r, y1 - r, 0)):
        cv2.ellipse(img, (cx, cy), (r, r), 0, a, a + 90, color, thickness, AA)


def shade(img, x0, y0, x1, y1, color, alpha):
    """Translucent fill of a rectangle."""
    h, w = img.shape[:2]
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(w, x1), min(h, y1)
    if x1 <= x0 or y1 <= y0:
        return
    roi = img[y0:y1, x0:x1]
    roi[:] = (roi * (1 - alpha) + np.array(color, np.float32) * alpha).astype(np.uint8)


def chip(img, label, x, y, color, fg=BG):
    """A small pill at baseline `y`; returns its right edge."""
    w, h = _text_size(label, 0.45, 1)
    rrect(img, x, y - h - 7, x + w + 16, y + 6, 10, color)
    text(img, label, (x + 8, y), 0.45, fg, 1)
    return x + w + 16


# ------------------------------------------------------------------ pieces


def draw_piece(img, label, center, radius=15):
    """A piece as a disc: 'wN' is a white disc with a dark N, 'bQ' a dark disc
    with a light Q."""
    white = label[0] == "w"
    fill, ink, ring = (((236, 236, 236), (40, 36, 34), (60, 56, 54)) if white
                       else ((44, 40, 38), (240, 240, 240), (200, 200, 200)))
    c = (int(center[0]), int(center[1]))
    cv2.circle(img, (c[0] + 1, c[1] + 2), radius, (0, 0, 0), -1, AA)   # shadow
    cv2.circle(img, c, radius, fill, -1, AA)
    cv2.circle(img, c, radius, ring, 1, AA)
    w, h = _text_size(label[1], 0.55, 2)
    text(img, label[1], (c[0] - w / 2, c[1] + h / 2), 0.55, ink, 2)


def draw_grid(view, ticks):
    """Thin translucent grid over the playing area."""
    overlay = view.copy()
    t = [int(v) for v in ticks]
    for v in t:
        cv2.line(overlay, (t[0], v), (t[-1], v), (255, 255, 255), 1, AA)
        cv2.line(overlay, (v, t[0]), (v, t[-1]), (255, 255, 255), 1, AA)
    cv2.addWeighted(overlay, 0.35, view, 0.65, 0, dst=view)


def outline_square(img, x0, y0, x1, y1, color, thickness=2):
    rrect(img, x0, y0, x1, y1, 6, color, thickness)


# --------------------------------------------------------------- camera view


def status_bar(frame, track_status, game_status, editing=False):
    """Translucent bar on top of the camera frame."""
    h = 54 if game_status else 32
    shade(frame, 0, 0, frame.shape[1], h, BG, 0.72)
    text(frame, fit(track_status, 0.5, frame.shape[1] - 20), (12, 21), 0.5, MUTED)
    if game_status:
        text(frame, fit(game_status, 0.55, frame.shape[1] - 20), (12, 45), 0.55,
             ACCENT if editing else OK, 1)


# -------------------------------------------------------------------- panel

BUTTONS = [("Edit move", "E", ord("e")), ("Undo", "U", ord("u")),
           ("Calibrate", "S", ord("s")), ("Look again", "V", ord("v")),
           ("Eval bar", "B", ord("b"))]


def buttons(height):
    """[(x0, y0, x1, y1, label, hint, key)] in canvas coordinates: two columns
    at the bottom of the panel."""
    x0 = TEMPLATE_SIZE + 16
    w = (PANEL_W - 16 * 2 - 10) // 2
    rows = (len(BUTTONS) + 1) // 2
    top = height - rows * 40 - (rows - 1) * 10 - 14
    out = []
    for i, (label, hint, key) in enumerate(BUTTONS):
        bx = x0 + (i % 2) * (w + 10)
        by = top + (i // 2) * 50
        out.append((bx, by, bx + w, by + 40, label, hint, key))
    return out


def hit_button(x, y, height):
    """The key code of the button under (x, y), or None."""
    for x0, y0, x1, y1, _, _, key in buttons(height):
        if x0 <= x <= x1 and y0 <= y <= y1:
            return key
    return None


def move_rows(san_list, first_turn_white=True):
    """['1. e4 e5', '2. Nf3 Nc6', ...] from a flat list of SAN moves."""
    rows, i, n = [], 0, 1
    if not first_turn_white and san_list:
        rows.append(f"1. ..  {san_list[0]}")
        i, n = 1, 2
    while i < len(san_list):
        rows.append(f"{n}. {san_list[i]}  " + (san_list[i + 1] if i + 1 < len(san_list) else ""))
        i, n = i + 2, n + 1
    return rows


def eval_bar(canvas, x0, y, x1, ev):
    """The engine evaluation as a bar, White's share light on the left.
    ev: {"share": 0..1 or None while thinking, "label", "depth", "max_depth",
    "note"}. Returns the next y."""
    rrect(canvas, x0, y, x1, y + 58, 10, CARD)
    bx0, bx1, by0, by1 = x0 + 12, x1 - 12, y + 12, y + 30
    rrect(canvas, bx0, by0, bx1, by1, 6, (44, 40, 38))
    if ev["share"] is not None:
        split = bx0 + int((bx1 - bx0) * ev["share"])
        if split > bx0 + 6:
            rrect(canvas, bx0, by0, split, by1, 6, (236, 236, 236))
            cv2.rectangle(canvas, (max(bx0 + 6, split - 6), by0), (split, by1),
                          (236, 236, 236), -1)
        cv2.line(canvas, (bx0 + (bx1 - bx0) // 2, by0 - 2),
                 (bx0 + (bx1 - bx0) // 2, by1 + 2), MUTED, 1)
    text(canvas, ev["label"], (bx0, y + 50), 0.5, TEXT, 1)
    right = ev["note"] or f"depth {ev['depth']}/{ev['max_depth']}"
    w = _text_size(right, 0.42)[0]
    text(canvas, right, (bx1 - w, y + 50), 0.42,
         WARN if ev["note"] else (OK if ev["depth"] >= ev["max_depth"] else MUTED), 1)
    return y + 68


def compose(board_view, info):
    """The board window: the board on the left, the panel on the right.

    info: game (bool), white_to_move, state, state_color, note, moves (list of
    SAN), editing, edit_hint, over (result text or "")."""
    h = board_view.shape[0]
    canvas = np.full((h, TEMPLATE_SIZE + PANEL_W, 3), BG, np.uint8)
    canvas[:, :TEMPLATE_SIZE] = board_view[:, :TEMPLATE_SIZE]
    x0, x1 = TEMPLATE_SIZE + 16, TEMPLATE_SIZE + PANEL_W - 16
    text(canvas, "CHESS TRACKER", (x0, 30), 0.6, TEXT, 2)

    y = 46
    if not info["game"]:
        rrect(canvas, x0, y, x1, y + 70, 10, CARD)
        text(canvas, "Set up the start position", (x0 + 14, y + 30), 0.55, TEXT)
        text(canvas, "then press S", (x0 + 14, y + 54), 0.5, MUTED)
        y += 82
    else:
        # turn card
        rrect(canvas, x0, y, x1, y + 62, 10, CARD)
        white = info["white_to_move"]
        cv2.circle(canvas, (x0 + 30, y + 31), 14, (236, 236, 236) if white else (44, 40, 38), -1, AA)
        cv2.circle(canvas, (x0 + 30, y + 31), 14, (200, 200, 200), 1, AA)
        if info["over"]:
            text(canvas, info["over"], (x0 + 58, y + 38), 0.6, WARN, 2)
        else:
            text(canvas, ("White" if white else "Black") + " to move",
                 (x0 + 58, y + 27), 0.6, TEXT, 2)
            chip(canvas, info["state"], x0 + 58, y + 51, info["state_color"])
        y += 74

    if info["editing"]:
        rrect(canvas, x0, y, x1, y + 52, 10, ACCENT)
        text(canvas, "EDIT MOVE", (x0 + 12, y + 21), 0.5, BG, 2)
        text(canvas, fit(info["edit_hint"], 0.42, x1 - x0 - 24), (x0 + 12, y + 41), 0.42, BG)
        y += 62
    elif info["note"]:
        rrect(canvas, x0, y, x1, y + 34, 10, CARD)
        text(canvas, fit(info["note"], 0.45, x1 - x0 - 24), (x0 + 12, y + 22), 0.45, WARN)
        y += 44

    ev = info.get("eval")
    if ev is not None:
        y = eval_bar(canvas, x0, y, x1, ev)

    # move list
    btn_top = buttons(h)[0][1]
    text(canvas, "MOVES", (x0, y + 14), 0.45, MUTED, 1)
    y += 24
    rows = move_rows(info["moves"], True)
    room = max(1, (btn_top - 12 - y) // 24)
    rrect(canvas, x0, y, x1, btn_top - 12, 10, CARD)
    shown = rows[-room:]
    for i, row in enumerate(shown):
        last = i == len(shown) - 1
        text(canvas, fit(row, 0.55, x1 - x0 - 24), (x0 + 12, y + 20 + i * 24), 0.55,
             TEXT if last else MUTED, 1)
    if not rows:
        text(canvas, "no moves yet", (x0 + 12, y + 22), 0.5, MUTED)

    for bx0, by0, bx1, by1, label, hint, key in buttons(h):
        on = ((info["editing"] and key == ord("e"))
              or (info.get("eval") is not None and key == ord("b")))
        rrect(canvas, bx0, by0, bx1, by1, 10, ACCENT if on else CARD_HI)
        text(canvas, label, (bx0 + 12, by0 + 25), 0.5, BG if on else TEXT, 1)
        hw = _text_size(hint, 0.42)[0]
        text(canvas, hint, (bx1 - hw - 12, by0 + 25), 0.42, BG if on else MUTED, 1)
    return canvas
