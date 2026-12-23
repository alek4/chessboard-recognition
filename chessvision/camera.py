"""Video source: the cable webcam (device 0), or an explicit device index."""
import time

import cv2

CABLE_CAMERA = 0
RETRY_S = 1.0            # pause between two attempts to reopen a lost camera
GIVE_UP_S = 30.0         # a camera gone for this long is not coming back


class CameraLost(Exception):
    """The camera did not come back within GIVE_UP_S."""


class Camera:
    """A webcam that survives a dropped frame or a loose cable: read() returns
    None while there is no picture and keeps reopening the device, and raises
    CameraLost only after GIVE_UP_S without one."""

    def __init__(self, source=None, opener=cv2.VideoCapture, clock=time.monotonic):
        self.source = CABLE_CAMERA if source is None else int(source)
        self._open, self._clock = opener, clock
        self._cap = opener(self.source)
        if not self._cap.isOpened():
            raise SystemExit(f"Could not open webcam (device {self.source}).")
        self._lost_since = self._last_try = None
        print(f"Video source: device {self.source}")

    def read(self):
        ok, frame = self._cap.read()
        if ok:
            if self._lost_since is not None:
                print("Camera: back")
            self._lost_since = None
            return frame
        now = self._clock()
        if self._lost_since is None:
            self._lost_since = self._last_try = now
            print("Camera: no picture, trying to reconnect")
        elif now - self._lost_since > GIVE_UP_S:
            raise CameraLost(f"no picture from device {self.source} for {GIVE_UP_S:.0f} s")
        elif now - self._last_try >= RETRY_S:
            self._last_try = now
            self._cap.release()
            self._cap = self._open(self.source)
        return None

    def release(self):
        self._cap.release()


def open_camera(source=None):
    return Camera(source)
