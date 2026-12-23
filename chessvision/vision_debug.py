"""The LocateAnything debug window: what the model saw and how the move is read."""
import time

import chess
import cv2
import numpy as np

from .board_tracker import GRID_N, TEMPLATE_MARGIN, TEMPLATE_SIZE
from .geometry import SQUARE
from .move_scoring import MAX_LOOKS, MIN_HITS, compare
from .piece_mapping import color_of


def render(ver, game, sqmap, hot=()):
    """One image showing what the model saw and how the move is read:
    the last looked-at rectified board with its boxes and crop, each
    square's votes against what the game expects, the squares the
    image diff flagged, the leading move hypotheses and the state of
    the decision."""
    K, PW = 1.4, 430
    S = int(TEMPLATE_SIZE * K)
    canvas = np.zeros((S, S + PW, 3), np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX

    def text(img, msg, x, y, color=(255, 255, 255), scale=0.45, thick=1):
        cv2.putText(img, msg, (int(x), int(y)), font, scale, (0, 0, 0),
                    thick + 2, cv2.LINE_AA)
        cv2.putText(img, msg, (int(x), int(y)), font, scale, color, thick,
                    cv2.LINE_AA)

    if ver._job is None:
        text(canvas, "no look yet" + ("" if ver.ready else " (model loading)"),
             20, 40)
        return canvas
    inv = {sq: rc for rc, sq in sqmap.items()}
    board = (cv2.resize(ver._job[0], (S, S)) * 0.65).astype(np.uint8)

    def corner(r, c):
        return (TEMPLATE_MARGIN + c * SQUARE) * K, (TEMPLATE_MARGIN + r * SQUARE) * K

    side = SQUARE * K
    # grid, square names and what the GAME expects on each square
    for i in range(GRID_N + 1):
        cv2.line(board, (int(corner(0, i)[0]), int(corner(0, 0)[1])),
                 (int(corner(0, i)[0]), int(corner(GRID_N, 0)[1])), (90, 90, 90), 1)
        cv2.line(board, (int(corner(0, 0)[0]), int(corner(i, 0)[1])),
                 (int(corner(0, GRID_N)[0]), int(corner(i, 0)[1])), (90, 90, 90), 1)
    for rc, sq in sqmap.items():
        x, y = corner(*rc)
        text(board, chess.square_name(sq), x + 2, y + 11, (150, 150, 150), 0.32)
        piece = game.piece_at(sq)
        if piece is not None:
            text(board, piece.symbol(), x + 3, y + side - 4,
                 (255, 255, 255) if piece.color else (0, 170, 255), 0.5, 2)
    # the image diff
    for rc in hot:
        x, y = corner(*rc)
        cv2.rectangle(board, (int(x), int(y)), (int(x + side), int(y + side)),
                      (0, 0, 255), 2)
    # the model: crop, boxes, votes
    w = ver.last_window
    if w is not None:
        cv2.rectangle(board, (int(w[0] * K), int(w[1] * K)),
                      (int(w[2] * K), int(w[3] * K)), (255, 255, 0), 2)
    for label, x1, y1, x2, y2 in ver.last_boxes:
        cv2.rectangle(board, (int(x1 * K), int(y1 * K)), (int(x2 * K), int(y2 * K)),
                      (255, 255, 255) if color_of(label) == "w" else (0, 140, 255), 1)
    for rc, sq in sqmap.items():
        x, y = corner(*rc)
        piece, v = game.piece_at(sq), ver.votes.get(rc)
        total = sum(v.values()) if v else 0
        if total == 0:
            if piece is not None:       # expected but never seen
                cv2.circle(board, (int(x + side / 2), int(y + side / 2)), 4,
                           (140, 140, 140), 1)
            continue
        if total < MIN_HITS:
            color = (0, 255, 255)       # seen once: not trusted yet
        elif piece is None:
            color = (0, 0, 255)         # a piece where the game has none
        else:
            mine, other = ("w", "b") if piece.color else ("b", "w")
            color = (0, 220, 0) if v[mine] >= v[other] else (0, 0, 255)
        text(board, f"w{v['w']} b{v['b']}", x + side - 38, y + 11, color, 0.34)
    # the leading hypothesis
    for m in ver.dbg["best"]:
        if not m:                      # a pass has no squares
            continue
        a, b = inv.get(m.from_square), inv.get(m.to_square)
        if a and b:
            pa = (corner(*a)[0] + side / 2, corner(*a)[1] + side / 2)
            pb = (corner(*b)[0] + side / 2, corner(*b)[1] + side / 2)
            cv2.arrowedLine(board, (int(pa[0]), int(pa[1])), (int(pb[0]), int(pb[1])),
                            (255, 0, 255), 3, tipLength=0.25)
    canvas[:, :S] = board

    # ------------------------------------------------------- side panel
    x, y = S + 12, 22
    def line(msg, color=(255, 255, 255), scale=0.46, gap=18):
        nonlocal y
        text(canvas, msg, x, y, color, scale)
        y += gap
    line("LOCATEANYTHING DEBUG", (0, 255, 255), 0.55, 24)
    mode = "board" if w is None else f"crop {w[2] - w[0]}px"
    pass_name = (ver.passes.split(",")[ver.last_pass - 1]
                 if ver.last_pass else "all passes merged")
    line(f"server: {'loading' if not ver.ready else 'looking' if ver.busy else 'idle'}"
         f"   looks: {ver.looks}")
    line(f"last look: {ver.last_dt * 1000:.0f} ms, {mode}, {pass_name}")
    line(f"           {len(ver.last_boxes)} boxes, "
         f"{time.time() - ver.last_look_t:.1f}s ago")
    line(f"this change: {ver.gen_looks}/{MAX_LOOKS} looks, "
         f"{time.time() - ver._gen_t0:.1f}s")
    line(f"image diff: {len(hot)} squares changed vs the game")
    line(f"since last look: {ver.n_changed} squares changed")
    line(f"base-square model: {ver.model_name}")
    line(f"gate: {ver.gate or 'open (still and locked)'}",
         (0, 200, 255) if ver.gate else (200, 200, 200))
    y += 6
    if ver.vision:
        line("MOVE READING", (0, 255, 255), 0.5, 20)
        line(ver.dbg["state"] or "-")
        line(f"lead {ver.dbg['margin']:.1f} (needs {ver.dbg['need']:.1f})"
             f"   weak guess {'allowed' if ver._weak_ok else 'used'}")
        y += 4
        for i, (name, score, bad) in enumerate(ver.dbg["rank"]):
            chosen = i == 0
            line(f"[{i + 1}] {name:<18} {score:6.1f}  bad {bad}",
                 (255, 0, 255) if chosen else (200, 200, 200))
    else:
        line("verify only (no --vision-moves)", (200, 200, 200))
    y += 6
    seen, expected, extra, wrong = compare(game, sqmap, ver.state, ver.votes)
    line("POSITION CHECK", (0, 255, 255), 0.5, 20)
    line(f"seen {seen}/{expected} expected pieces")
    line("extra: " + (", ".join(extra) or "-"), (0, 0, 255) if extra else (200, 200, 200))
    line("wrong colour: " + (", ".join(wrong) or "-"),
         (0, 0, 255) if wrong else (200, 200, 200))
    y = S - 112
    line("LEGEND", (0, 255, 255), 0.5, 20)
    line("letter = what the game expects (white/orange)", scale=0.4, gap=15)
    line("w3 b0 = model votes: green ok, red contradicts,", scale=0.4, gap=15)
    line("  yellow seen once; grey ring = expected, unseen", scale=0.4, gap=15)
    line("red square = image changed; cyan = crop; boxes", scale=0.4, gap=15)
    line("magenta arrow = move being read", scale=0.4, gap=15)
    line("keys 1-6 (on the main window) register that hypothesis", scale=0.4, gap=15)
    return canvas
