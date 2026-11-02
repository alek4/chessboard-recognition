"""
LocateAnything piece-detection server, spawned by piece_vision.PieceVerifier.

Runs in its own interpreter (.venv-locany: torch + transformers live there,
the main environment has neither) and talks over pipes, so the model never
shares a process with OpenCV's GUI.

Protocol (binary, on stdin/stdout):
  request : uint32 height, uint32 width, uint32 mode, then height*width*3 BGR
            bytes. mode 0 runs every pass and merges them; mode k runs only
            pass k (1-based), which is ~3x cheaper. A zero-sized request
            asks the server to exit.
  response: one JSON line {"boxes": [[label, x1, y1, x2, y2], ...], "dt": s}
            in the request's pixel coordinates; "ready" once the model is loaded.

The library's own prints would corrupt the protocol: the real stdout is
saved on a private descriptor and fd 1 is redirected to stderr.
"""
import argparse
import json
import os
import re
import struct
import sys
import time
from pathlib import Path

import cv2
import numpy as np

PROTO = os.fdopen(os.dup(1), "w")
os.dup2(2, 1)


def reply(obj):
    PROTO.write(obj if isinstance(obj, str) else json.dumps(obj))
    PROTO.write("\n")
    PROTO.flush()


TOKEN_RE = re.compile(r"<ref>(.*?)</ref>|<box><(\d+)><(\d+)><(\d+)><(\d+)></box>")


def parse_boxes(answer, width, height):
    """Model coordinates are integers in [0, 1000], relative to the image.

    The model writes <ref>label</ref> once, then all the boxes of that
    label: the label is carried over to the boxes that follow it."""
    out, label = [], ""
    for ref, x1, y1, x2, y2 in TOKEN_RE.findall(answer):
        if ref:
            label = ref
            continue
        x1, y1, x2, y2 = (int(v) for v in (x1, y1, x2, y2))
        out.append((label, x1 / 1000 * width, y1 / 1000 * height,
                    x2 / 1000 * width, y2 / 1000 * height))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="nvidia/LocateAnything-3B")
    ap.add_argument("--repo", required=True, help="path to eagle/Embodied")
    ap.add_argument("--queries", required=True, help="JSON list of queries")
    ap.add_argument("--passes", default="480:hybrid,560:fast,640:fast")
    ap.add_argument("--max-tokens", type=int, default=1024)
    args = ap.parse_args()
    queries = json.loads(args.queries)
    passes = [(int(p.split(":")[0]), p.split(":")[1]) for p in args.passes.split(",")]

    sys.path.insert(0, str(Path(args.repo).expanduser()))
    from PIL import Image

    from locateanything_worker import LocateAnythingWorker

    worker = LocateAnythingWorker(args.model)
    # greedy decoding + no repetition penalty: ~2x faster than the defaults
    gen = dict(top_k=1, repetition_penalty=1.0, verbose=False,
               max_new_tokens=args.max_tokens)
    reply("ready")

    stdin = sys.stdin.buffer
    while True:
        head = stdin.read(12)
        if len(head) < 12:
            return
        h, w, mode = struct.unpack("<III", head)
        if h == 0 or w == 0:
            return
        data = stdin.read(h * w * 3)
        if len(data) < h * w * 3:
            return
        frame = np.frombuffer(data, np.uint8).reshape(h, w, 3)
        rgb = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        t0 = time.time()
        merged = []
        # One pass misses a third of the pieces (the model stops generating
        # early, differently at each input size) while what it reports is
        # reliable: merge several passes at different sizes.
        for side, gen_mode in (passes if mode == 0 else [passes[mode - 1]]):
            try:
                ans = worker.detect(rgb.resize((side, side)), queries,
                                    generation_mode=gen_mode, **gen)["answer"]
            except Exception as e:  # a bad generation must not kill the server
                print(f"inference error ({side}:{gen_mode}): {e}", file=sys.stderr, flush=True)
                continue
            merged += parse_boxes(ans, w, h)
        reply({"boxes": merged, "dt": time.time() - t0})


if __name__ == "__main__":
    main()
