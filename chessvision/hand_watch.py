"""
Watches the ORIGINAL camera stream for a hand/arm and publishes its
box, in its OWN process: chess_pieces.py stays a light, responsive
tracking loop while the one heavy step (an object detector) runs
elsewhere and never blocks it.

The ORIGINAL frame, not the rectified board crop: a hand reaching in
from off to the side is cropped and warped by the board rectification,
which was making it harder to recognize. Whether a detected hand is
actually relevant (overlapping the board) is for chess_pieces.py to
decide, since only it knows where the board currently is -- this
script is a plain "where are the hands in this image" detector with no
board geometry of its own.

There is no camera here and no sockets: chess_pieces.py owns the
camera, resizes each frame to a fixed canvas, and drops it into a
shared-memory block together with a frame counter; this script reads
whatever is newest, scores it, and writes back (processed counter,
score, box) into another shared-memory block. If this process is slow,
crashes, or was never started, chess_pieces.py notices the result has
gone stale and simply falls back to its own motion-based gating -- the
hand signal is a bonus, not a dependency.

Detection is MediaPipe's Hand Landmarker: a dedicated hand-tracking
model (palm detector + 21-point landmark regressor per hand), not a
generic open-vocabulary object detector like the YOLO-World/YOLOE
approaches tried before it. That's a real trade, not a strict upgrade:
it only ever finds an actual HAND, so a forearm resting over the board
with no hand in frame -- which "hand"/"arm" prompted detection used to
catch -- will not be seen here (chess_pieces.py's motion gate is the
backstop for that case, same as when this detector is unavailable at
all). What it trades that for: a model trained on hundreds of
thousands of real hand images beats a zero-shot label match at actually
recognizing a hand in the odd, self-occluding, top-down poses a piece-
placing hand takes over a board, and it does this in a ~8MB float16
model instead of a 100+MB checkpoint -- cheap enough to comfortably run
every frame on CPU alone.

A hand's box here is not a learned detection box but the pixel extent
of its 21 landmarks (joint positions), padded by LANDMARK_MARGIN since
joints sit inside the hand's true silhouette, not on its edge. The
"score" published downstream is the handedness classifier's confidence
(Left/Right), which only exists once a hand was found at all -- so it
plays the same role the object detector's box confidence used to.

Not meant to be started by hand: chess_pieces.py launches it as a
subprocess and tears it down on exit. Running it standalone only makes
sense while chess_pieces.py is already up (it waits for the shared
memory to appear, then gives up).

Opens its own "Hand watch" window showing exactly what it just scored
-- the resized camera view, with the detected box and confidence drawn
on top when something is found, UNFILTERED by board relevance (that
filtering happens in chess_pieces.py, downstream of this). Being its
own process this costs chess_pieces.py's own loop nothing.
"""

import time
from multiprocessing import resource_tracker, shared_memory

import cv2
import numpy as np

from .paths import HAND_MODEL

FRAME_SHAPE = (480, 640, 3)   # fixed detection canvas (H, W, 3); the
                              # original camera frame is resized into
                              # this by chess_pieces.py, whatever the
                              # camera's native resolution is
SHM_FRAME = "chess_hand_frame"
SHM_META = "chess_hand_meta"      # int64[2]:   [frame_id, stop]
SHM_RESULT = "chess_hand_result"  # float64[6]: [frame_id, score, x0,y0,x1,y1]
META_LEN = 2
RESULT_LEN = 6

MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/"
            "hand_landmarker/hand_landmarker/float16/latest/"
            "hand_landmarker.task")
NUM_HANDS = 2            # both hands can plausibly be near the board
                         # at once (placing with one, steadying with
                         # the other)
CONF = 0.05              # floor passed to MediaPipe's own detection/
                         # presence/tracking thresholds -- the REAL
                         # decision is chess_pieces.py's own
                         # HAND_PRESENT_THRESH downstream; keeping this
                         # low just avoids MediaPipe silently discarding
                         # a weak (but genuine) reading before it can
                         # even be reported, same rationale as before.
LANDMARK_MARGIN = 0.25   # fraction of the landmarks' own bounding-box
                         # size added on every side -- the 21 points
                         # are joint centers, not the hand's outer
                         # silhouette, so the raw extent undershoots
                         # the real fingertip/palm edges.
POLL_S = 0.005
ATTACH_RETRIES = 200
ATTACH_WAIT_S = 0.1

WIN = "Hand watch"
BOX_COLOR = (255, 0, 255)
NO_HAND_COLOR = (160, 160, 160)


def best_hand(result, shape):
    """Picks the higher-confidence detected hand (if any) and turns its
    21 landmarks into a padded pixel bounding box. Returns (score, box)
    with box=None when no hand was found."""
    if not result.hand_landmarks:
        return 0.0, None
    h, w = shape[:2]
    i = max(range(len(result.handedness)),
            key=lambda i: result.handedness[i][0].score)
    score = float(result.handedness[i][0].score)
    xs = [lm.x * w for lm in result.hand_landmarks[i]]
    ys = [lm.y * h for lm in result.hand_landmarks[i]]
    x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
    mx, my = (x1 - x0) * LANDMARK_MARGIN, (y1 - y0) * LANDMARK_MARGIN
    box = (max(0.0, x0 - mx), max(0.0, y0 - my),
          min(float(w), x1 + mx), min(float(h), y1 + my))
    return score, box


GHOST_CONFIRM = 2        # consecutive results that must report a hand before it counts
GHOST_S = 8.0            # a detection that has not moved this long is checked for life
GHOST_MOVE_PX = 12.0     # box drift (px, 640x480 canvas) that still counts as "the same box"
GHOST_PIXEL_DIFF = 2.5   # mean gray change inside the box, over GHOST_S, below which nothing lives there


class GhostFilter:
    """Tells a real hand from a ghost: the landmark model, run at a very low
    confidence floor (CONF), now and then finds a hand in a chess piece, a
    reflection or the board's edge -- and the move reading, gated on a hand
    being over the board, waited for nothing (or the correction log recorded
    hand_present with no hand in the frame).

    Two cheap tests, neither needing a model:
     - a hand must be reported by GHOST_CONFIRM results in a row (a ghost is
       usually a single-frame flicker);
     - a hand is alive: after GHOST_S seconds on (nearly) the same box, the
       pixels inside it must have changed. A box that stayed put over pixels
       that never changed is a piece, not a hand.
    update() takes the raw detection of one NEW detector result and returns
    whether it is believed."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.streak = 0
        self.anchor_box = self.anchor_time = self.anchor_crop = None
        self.ghost = False

    @staticmethod
    def _crop(gray, box):
        x0, y0, x1, y1 = (int(v) for v in box)
        c = gray[max(0, y0):max(y0 + 1, y1), max(0, x0):max(x0 + 1, x1)]
        return cv2.resize(c, (24, 24), interpolation=cv2.INTER_AREA).astype(np.float32)

    def update(self, detected, box, frame, now):
        if not detected or box is None:
            self.reset()
            return False
        self.streak += 1
        gray = (cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                if frame is not None and frame.ndim == 3 else frame)
        moved = (self.anchor_box is None
                 or max(abs(a - b) for a, b in zip(box, self.anchor_box)) > GHOST_MOVE_PX)
        if moved:                      # a new place: start watching it afresh
            self.anchor_box, self.anchor_time, self.ghost = tuple(box), now, False
            self.anchor_crop = self._crop(gray, box) if gray is not None else None
        elif (not self.ghost and gray is not None and self.anchor_crop is not None
              and now - self.anchor_time >= GHOST_S):
            diff = float(np.abs(self._crop(gray, box) - self.anchor_crop).mean())
            if diff < GHOST_PIXEL_DIFF:
                self.ghost = True      # same box, same pixels: nothing alive
            else:                      # it moved a little: alive, check again later
                self.anchor_time = now
                self.anchor_crop = self._crop(gray, box)
        return self.streak >= GHOST_CONFIRM and not self.ghost


def draw_result(snapshot, score, box):
    """Debug view: the exact crop just scored, annotated with what was
    (or wasn't) found."""
    vis = snapshot.copy()
    if score > 0:
        x0, y0, x1, y1 = map(int, box)
        cv2.rectangle(vis, (x0, y0), (x1, y1), BOX_COLOR, 2)
        label = f"hand {score:.2f}"
        color = BOX_COLOR
    else:
        label = "no hand"
        color = NO_HAND_COLOR
    cv2.putText(vis, label, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
               color, 2)
    return vis


def attach(name):
    """Attaches to a shared-memory block created by chess_pieces.py,
    waiting for it to appear (this script may start slightly before or
    after the block is created)."""
    for _ in range(ATTACH_RETRIES):
        try:
            shm = shared_memory.SharedMemory(name=name)
            # chess_pieces.py created it and owns its lifecycle; without
            # this, THIS process's own resource_tracker also considers
            # it its responsibility and warns (and double-unlinks) at
            # exit -- a well-known benign quirk of attaching (rather
            # than creating) a shared_memory block.
            resource_tracker.unregister(shm._name, "shared_memory")
            return shm
        except FileNotFoundError:
            time.sleep(ATTACH_WAIT_S)
    raise SystemExit(f"shared memory '{name}' never appeared -- "
                     "start chess_pieces.py first")


def run():
    import urllib.request
    from pathlib import Path

    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision

    shm_frame = attach(SHM_FRAME)
    shm_meta = attach(SHM_META)
    shm_result = attach(SHM_RESULT)
    frame = np.ndarray(FRAME_SHAPE, dtype=np.uint8, buffer=shm_frame.buf)
    meta = np.ndarray((META_LEN,), dtype=np.int64, buffer=shm_meta.buf)
    result = np.ndarray((RESULT_LEN,), dtype=np.float64,
                        buffer=shm_result.buf)

    model_path = HAND_MODEL
    if not model_path.exists():
        print("Hand watcher: downloading hand_landmarker.task ...")
        urllib.request.urlretrieve(MODEL_URL, model_path)
    detector = vision.HandLandmarker.create_from_options(
        vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(
                model_asset_path=str(model_path)),
            running_mode=vision.RunningMode.IMAGE,
            num_hands=NUM_HANDS,
            min_hand_detection_confidence=CONF,
            min_hand_presence_confidence=CONF,
            min_tracking_confidence=CONF))
    print("Hand watcher ready.")

    show_window = True
    last_id = -1
    try:
        while int(meta[1]) == 0:          # meta[1] = stop flag
            frame_id = int(meta[0])
            if frame_id == last_id:
                time.sleep(POLL_S)
                continue
            last_id = frame_id
            snapshot = frame.copy()  # may tear vs. the writer; next frame fixes it
            rgb = cv2.cvtColor(snapshot, cv2.COLOR_BGR2RGB)
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            score, box = best_hand(detector.detect(mp_img), snapshot.shape)
            x0, y0, x1, y1 = box if box is not None else (0.0, 0.0, 0.0, 0.0)
            result[:] = [frame_id, score, x0, y0, x1, y1]
            if show_window:
                try:
                    cv2.imshow(WIN, draw_result(snapshot, score,
                                                (x0, y0, x1, y1)))
                    cv2.waitKey(1)
                except cv2.error as e:
                    print("Hand watch: no display, disabling its "
                          "window:", e)
                    show_window = False
    finally:
        try:
            cv2.destroyWindow(WIN)
        except cv2.error:
            pass
        for shm in (shm_frame, shm_meta, shm_result):
            shm.close()


if __name__ == "__main__":
    run()
