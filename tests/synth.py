"""A synthetic rectified board for tests, so none of them depends on
data/board_template.png (which the app rewrites at any time)."""
import cv2
import numpy as np

from chessvision.board_tracker import GRID_N, TEMPLATE_MARGIN, TEMPLATE_SIZE


def board_image(seed=0):
    rng = np.random.default_rng(seed)
    img = np.full((TEMPLATE_SIZE, TEMPLATE_SIZE, 3), 90, np.uint8)
    sq = (TEMPLATE_SIZE - 2 * TEMPLATE_MARGIN) / GRID_N
    for r in range(GRID_N):
        for c in range(GRID_N):
            x0, y0 = int(TEMPLATE_MARGIN + c * sq), int(TEMPLATE_MARGIN + r * sq)
            x1, y1 = int(TEMPLATE_MARGIN + (c + 1) * sq), int(TEMPLATE_MARGIN + (r + 1) * sq)
            img[y0:y1, x0:x1] = 150 if (r + c) % 2 == 0 else 80
            if r in (0, 1, 6, 7):                      # a piece disc on the start ranks
                col = (190, 190, 190) if r > 3 else (35, 35, 35)
                cv2.circle(img, ((x0 + x1) // 2, (y0 + y1) // 2), int(sq * 0.33), col, -1)
    noise = rng.normal(0, 3, img.shape)
    return np.clip(img + noise, 0, 255).astype(np.uint8)


def position_image(board, sqmap, seed=0):
    """The rectified board showing `board`: a disc per piece. The same `seed`
    gives the same camera noise."""
    rng = np.random.default_rng(seed)
    img = np.full((TEMPLATE_SIZE, TEMPLATE_SIZE, 3), 90, np.uint8)
    sq = (TEMPLATE_SIZE - 2 * TEMPLATE_MARGIN) / GRID_N
    for (r, c), square in sqmap.items():
        x0, y0 = int(TEMPLATE_MARGIN + c * sq), int(TEMPLATE_MARGIN + r * sq)
        x1, y1 = int(TEMPLATE_MARGIN + (c + 1) * sq), int(TEMPLATE_MARGIN + (r + 1) * sq)
        img[y0:y1, x0:x1] = 150 if (r + c) % 2 == 0 else 80
        color = board.color_at(square)
        if color is not None:
            cv2.circle(img, ((x0 + x1) // 2, (y0 + y1) // 2), int(sq * 0.33),
                       (225, 225, 225) if color else (25, 25, 25), -1)
    return np.clip(img + rng.normal(0, 1.0, img.shape), 0, 255).astype(np.uint8)
