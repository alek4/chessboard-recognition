"""Video source for the vision scripts.

Opens the cable webcam (device 0); an explicit device index overrides it.
"""

import cv2

CABLE_CAMERA = 0


def open_camera(source=None):
    """Opens the webcam and returns it as a cv2.VideoCapture.

    Device 0 by default; `source` (a device index, also as a string)
    overrides it."""
    if source is None:
        source = CABLE_CAMERA
    else:
        source = int(source)
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise SystemExit(f"Could not open webcam (device {source}).")
    print(f"Video source: device {source}")
    return cap
