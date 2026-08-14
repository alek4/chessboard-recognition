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

Detection is YOLO-World, open-vocabulary, finding "hand"/"arm" zero-shot
from a text prompt with no hand-specific training. A plain skin-color
heuristic was considered and rejected: wooden pieces read as
skin-colored too, while YOLO-World's learned notion of "hand" does not
confuse the two (see the prompt-wording benchmark that also shaped
detect_pieces.py: it clears a real hand-over-board photo at ~0.5
confidence and scores exactly 0 on a hand-free board) -- but that
benchmark was on an easy, mostly-open-palm pose. On a hand seen from
above with fingers curled down and heavily self-occluding each other,
the smaller yolov8s-worldv2 checkpoint can miss it completely (score
exactly 0, not just low). Using the yolov8x-worldv2 checkpoint instead
-- same architecture and zero-shot mechanism, just the largest/most
capable backbone in the family -- trades ~5x the per-frame cost
(measured ~227ms CPU-only, ~13ms on a GPU, both comfortably under
HAND_STALE_S=1.0s) for meaningfully better recall on exactly these hard
poses.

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

FRAME_SHAPE = (480, 640, 3)   # fixed detection canvas (H, W, 3); the
                              # original camera frame is resized into
                              # this by chess_pieces.py, whatever the
                              # camera's native resolution is
SHM_FRAME = "chess_hand_frame"
SHM_META = "chess_hand_meta"      # int64[2]:   [frame_id, stop]
SHM_RESULT = "chess_hand_result"  # float64[6]: [frame_id, score, x0,y0,x1,y1]
META_LEN = 2
RESULT_LEN = 6

HAND_VOCAB = ["hand", "arm", "fingers", "human hand"]
CONF = 0.05             # the REAL decision is chess_pieces.py's own
                        # HAND_PRESENT_THRESH downstream; a low floor
                        # here just avoids silently discarding a weak
                        # (but genuine) score before it can even be
                        # reported -- a hand seen from above, mostly
                        # fingers with little palm showing and heavy
                        # self-occlusion, reads much weaker than a
                        # canonical side-on hand/fist.
IMGSZ = 480             # closer to the canvas's native 640x480 than the
                        # old 320 (down from a 2x shrink to a 1.33x
                        # one) -- the yolov8-worldv2 checkpoints are
                        # calibrated for 640, and thin fingers are
                        # exactly the detail a heavy downscale loses
                        # first. This process is already offloaded
                        # specifically so extra latency here never
                        # touches chess_pieces.py's own loop (see module
                        # docstring), but push it to 640 only if you
                        # confirm "Hand watch" isn't falling behind
                        # (HAND_STALE_S=1.0 in chess_pieces.py) on your
                        # hardware -- it roughly doubles the per-frame
                        # cost again over 480.
POLL_S = 0.005
ATTACH_RETRIES = 200
ATTACH_WAIT_S = 0.1

WIN = "Hand watch"
BOX_COLOR = (255, 0, 255)
NO_HAND_COLOR = (160, 160, 160)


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
    from pathlib import Path
    from ultralytics import YOLO

    shm_frame = attach(SHM_FRAME)
    shm_meta = attach(SHM_META)
    shm_result = attach(SHM_RESULT)
    frame = np.ndarray(FRAME_SHAPE, dtype=np.uint8, buffer=shm_frame.buf)
    meta = np.ndarray((META_LEN,), dtype=np.int64, buffer=shm_meta.buf)
    result = np.ndarray((RESULT_LEN,), dtype=np.float64,
                        buffer=shm_result.buf)

    model = YOLO(str(Path(__file__).with_name("yolov8x-worldv2.pt")))
    model.set_classes(HAND_VOCAB)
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
            r = model.predict(snapshot, imgsz=IMGSZ, conf=CONF, iou=0.5,
                              agnostic_nms=True, max_det=5, verbose=False)[0]
            if len(r.boxes):
                i = int(r.boxes.conf.argmax())
                score = float(r.boxes.conf[i])
                x0, y0, x1, y1 = r.boxes.xyxy[i].tolist()
            else:
                score = x0 = y0 = x1 = y1 = 0.0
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
