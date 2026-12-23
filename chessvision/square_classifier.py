"""
A small image classifier looking at one square at a time: empty, white piece
or black piece. It replaces neither the game nor the image diff: the diff says
WHEN something changed, this says what stands where, and occupancy_reading.py
finds the legal move that explains it.

Trained on this very board by train_classifier.py; about 10 ms for the 64
squares on a GPU. It runs in a thread of its own, so the camera loop never
waits for it (nor for the few seconds torch takes to load).
"""
import threading

import cv2
import numpy as np

from .board_tracker import GRID_N, TEMPLATE_MARGIN
from .geometry import SQUARE
from .paths import SQUARE_CLASSIFIER

ARCH = "convnext_tiny.in12k_ft_in1k"
INPUT = 112               # px, side of a crop as the network sees it
CONTEXT = 0.5             # squares of context on every side: a piece seen from
                          # the side covers the square behind it too
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def crops(rect):
    """The 64 squares of a rectified board (BGR), with their surroundings:
    uint8 RGB (64, INPUT, INPUT, 3), row by row."""
    pad, side = int(CONTEXT * SQUARE), int((1 + 2 * CONTEXT) * SQUARE)
    out = []
    for r in range(GRID_N):
        for c in range(GRID_N):
            x = int(TEMPLATE_MARGIN + c * SQUARE) - pad
            y = int(TEMPLATE_MARGIN + r * SQUARE) - pad
            out.append(cv2.resize(rect[y:y + side, x:x + side], (INPUT, INPUT)))
    return np.stack(out)[..., ::-1].copy()


def build(pretrained=False):
    import timm
    return timm.create_model(ARCH, pretrained=pretrained, num_classes=3)


def normalise(x):
    """uint8 NHWC tensor -> the network's input."""
    import torch
    x = x.permute(0, 3, 1, 2).float() / 255
    return (x - torch.tensor(MEAN, device=x.device).view(1, 3, 1, 1)) \
        / torch.tensor(STD, device=x.device).view(1, 3, 1, 1)


def log_probs(model, x):
    """(N, 3) log-probabilities of N normalised crops, averaged with their
    mirror images."""
    import torch
    with torch.inference_mode(), torch.autocast(x.device.type, dtype=torch.bfloat16):
        a, b = model(torch.cat([x, x.flip(-1)])).float().log_softmax(-1).chunk(2)
    return (a + b) / 2


class SquareClassifier:
    """The network and its weights. predict() -> (8, 8, 3) log-probabilities."""

    def __init__(self, path=SQUARE_CLASSIFIER):
        import torch
        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        saved = torch.load(path, map_location="cpu", weights_only=True)
        if saved["arch"] != ARCH:
            raise ValueError(f"weights are for {saved['arch']}, not {ARCH}: train again")
        self.model = build()
        self.model.load_state_dict({k: v.float() if v.is_floating_point() else v
                                    for k, v in saved["state"].items()})
        self.model.to(self.device).eval()

    def predict(self, rect):
        x = normalise(self.torch.from_numpy(crops(rect)).to(self.device))
        return log_probs(self.model, x).cpu().numpy().reshape(GRID_N, GRID_N, 3)


class ClassifierWorker:
    """Runs a classifier in a thread. The main loop submits the still boards
    and reads the average of what was seen since the last reset(); neither
    ever waits. Any failure only turns it off (`error` says why)."""

    def __init__(self, load=SquareClassifier):
        self._load = load
        self._lock = threading.Lock()
        self._wake = threading.Event()
        self._job = None              # the board waiting to be looked at
        self._epoch = 0               # bumped by reset(): older looks don't count
        self._sum, self.looks = None, 0
        self._stopping = False
        self.ready, self.error = False, ""
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self):
        self._thread.start()

    def stop(self):
        self._stopping = True
        self._wake.set()
        if self._thread.is_alive():
            self._thread.join(timeout=3.0)

    def reset(self):
        """The board moved or the game changed: forget what was seen."""
        with self._lock:
            self._epoch += 1
            self._job, self._sum, self.looks = None, None, 0

    def submit(self, rect):
        """Look at this still board, unless one is already waiting."""
        with self._lock:
            if not self.ready or self._job is not None:
                return
            self._job = (self._epoch, rect.copy())
        self._wake.set()

    def seen(self, sqmap):
        """({square: log-probabilities}, looks) since the last reset()."""
        with self._lock:
            if not self.looks:
                return None, 0
            mean, looks = self._sum / self.looks, self.looks
        return {sq: tuple(float(v) for v in mean[rc]) for rc, sq in sqmap.items()}, looks

    def _run(self):
        try:
            model = self._load()
            self.ready = True
            print("Square classifier: ready.")
            while not self._stopping:
                self._wake.wait()
                self._wake.clear()
                with self._lock:
                    job = self._job
                if job is None:
                    continue
                result = model.predict(job[1])
                with self._lock:
                    if job[0] == self._epoch:
                        self._sum = result if self._sum is None else self._sum + result
                        self.looks += 1
                        self._job = None
        except Exception as e:
            self.ready, self.error = False, f"{type(e).__name__}: {e}"
            print("Square classifier off:", self.error)
