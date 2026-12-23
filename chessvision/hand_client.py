"""
The main loop's side of the hand detector: starts hand_watch.py as its own
process, shares frames with it and reads back whether a hand is there.
"""
import subprocess
import sys
import time
from multiprocessing import shared_memory

import numpy as np

from . import hand_watch as hw
from .paths import ROOT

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
        self.ghosts = hw.GhostFilter()   # real hand, or a piece the model took for one
        self.ghost_count = 0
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
            self.proc = subprocess.Popen(
                [sys.executable, "-m", "chessvision.hand_watch"], cwd=ROOT)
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
        believed = getattr(self, "_believed", False)
        if rid != self.last_result_id:
            self.last_result_id = rid
            self.last_result_time = now
            self.ever_seen = True
            # judge each NEW result once: a flicker or a motionless "hand"
            # is a ghost and must not gate the move reading
            seen = score >= HAND_PRESENT_THRESH
            was = self.ghosts.ghost
            believed = self.ghosts.update(seen, (x0, y0, x1, y1) if seen else None,
                                          detect_frame, now)
            if self.ghosts.ghost and not was:
                self.ghost_count += 1
                print("Hand watch: a motionless detection was ignored (ghost hand)")
            self._believed = believed
        stale = (not self.ever_seen) or (now - self.last_result_time
                                         > HAND_STALE_S)
        raw_detected = (not stale) and score >= HAND_PRESENT_THRESH and believed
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
