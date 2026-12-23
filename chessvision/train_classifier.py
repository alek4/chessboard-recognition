"""
Trains the per-square classifier on this board's own pictures.

    python -m chessvision.train_classifier            train and save the weights
    python -m chessvision.train_classifier --eval     how good is it? Trains once
                    per day of play, each time tested on the day left out
    ... --games     also learn from data/games/. Their labels are only as right
                    as the game was followed: use games you corrected to the end

The labels come from the moves fixed by hand (E), whose position a person
confirmed: data/corrections/ and the pictures in data/vision_cases/.
"""
import argparse
import json
from dataclasses import dataclass

import chess
import cv2
import numpy as np

from .occupancy_reading import MIN_LOOKS, label_at, read
from .orientation import square_map
from .paths import CORRECTIONS, GAMES, SQUARE_CLASSIFIER, VISION_CASES
from .square_classifier import ARCH, build, crops, log_probs, normalise

EPOCHS, BATCH, LR = 10, 64, 3e-4


@dataclass
class Example:
    image: np.ndarray            # clean rectified board, BGR
    fen: str                     # what stands on it
    sqmap: dict
    day: str
    before: str = ""             # the position before `move` (a hand-fixed case)
    move: str = ""

    def labels(self):
        board = chess.Board(self.fen)
        return [label_at(board, self.sqmap[r, c]) for r in range(8) for c in range(8)]


def from_corrections():
    path = CORRECTIONS / "corrections.jsonl"
    for line in path.read_text().splitlines() if path.exists() else ():
        case = json.loads(line)
        if "orientation" not in case:
            continue
        sqmap = square_map(*case["orientation"], case["mirrored"])
        common = dict(sqmap=sqmap, day=case["folder"][:8])
        folder = VISION_CASES / case["vision_case"] if case.get("vision_case") else None
        after = cv2.imread(str(folder / "after.png")) if folder else None
        if after is None and case.get("clean_board"):
            after = cv2.imread(str(CORRECTIONS / case["folder"] / "board_after.png"))
        if after is not None:
            yield Example(after, case["fen_after"], before=case["fen_move_played_from"],
                          move=case["correct_move"]["uci"], **common)
        # a replaced move was registered on an earlier picture: only a missed
        # one is certain to have "before.png" show the position before it
        before = (cv2.imread(str(folder / "before.png"))
                  if folder and case["kind"] == "add" else None)
        if before is not None:
            yield Example(before, case["fen_move_played_from"], **common)


def from_games():
    for path in sorted(GAMES.glob("*/positions.json")):
        data = json.loads(path.read_text())
        sqmap = square_map(*data["orientation"], data["mirrored"])
        for ply, fen in data["positions"].items():
            image = cv2.imread(str(path.parent / "positions" / f"{ply}.jpg"))
            if image is not None:
                yield Example(image, fen, sqmap, path.parent.name[:8])


def augment(x):
    """Small turns, shifts and zooms, mirror images, and a wide range of light:
    the light is what differs most from one day to the next."""
    import torch
    import torch.nn.functional as F
    n, dev = len(x), x.device

    def spread(width, *shape):
        return (torch.rand(*shape, device=dev) - 0.5) * width
    flip = (torch.rand(n, device=dev) < 0.5).float() * 2 - 1
    zoom, turn, shift = 1 + spread(0.2, n), spread(0.25, n), spread(0.2, n, 2)
    theta = torch.stack([
        torch.stack([flip * zoom * turn.cos(), -zoom * turn.sin(), shift[:, 0]], 1),
        torch.stack([flip * zoom * turn.sin(), zoom * turn.cos(), shift[:, 1]], 1)], 1)
    x = x.permute(0, 3, 1, 2).float() / 255
    x = F.grid_sample(x, F.affine_grid(theta, x.shape, align_corners=False),
                      padding_mode="border", align_corners=False)
    x = x * (1 + spread(0.8, n, 1, 1, 1)) * (1 + spread(0.3, n, 3, 1, 1))
    mean = x.mean((1, 2, 3), keepdim=True)
    x = (x - mean) * (1 + spread(0.6, n, 1, 1, 1)) + mean
    return (x.clamp(0, 1) * 255).permute(0, 2, 3, 1)


def train(examples, device, epochs=EPOCHS, seed=0):
    import torch
    import torch.nn.functional as F
    torch.manual_seed(seed)
    x = torch.from_numpy(np.concatenate([crops(e.image) for e in examples])).to(device)
    y = torch.tensor([lab for e in examples for lab in e.labels()], device=device)
    model = build(pretrained=True).to(device).train()
    steps = epochs * (len(x) // BATCH)
    opt = torch.optim.AdamW(model.parameters(), LR, weight_decay=0.05)
    schedule = torch.optim.lr_scheduler.OneCycleLR(opt, LR, total_steps=steps)
    for _ in range(epochs):
        for i in torch.randperm(len(x), device=device).split(BATCH):
            if len(i) < BATCH:
                break
            with torch.autocast(x.device.type, dtype=torch.bfloat16):
                out = model(normalise(augment(x[i])))
            loss = F.cross_entropy(out.float(), y[i], label_smoothing=0.05)
            opt.zero_grad()
            loss.backward()
            opt.step()
            schedule.step()
    return model.eval()


def evaluate(examples, device, epochs):
    """Leave one day out: the light and the camera of the tested day were
    never seen in training."""
    import torch
    days = sorted({e.day for e in examples})
    if len(days) < 2:
        raise SystemExit("--eval needs pictures from at least two days")
    total = np.zeros(4, int)
    moves = {"right": 0, "WRONG": 0, "not registered": 0}
    still = {"no move": 0, "a move (WRONG)": 0, "unsure": 0}
    for day in days:
        model = train([e for e in examples if e.day != day], device, epochs)
        count = np.zeros(4, int)            # pieces, right, missed, phantoms
        tested = [e for e in examples if e.day == day]
        for e in tested:
            logp = log_probs(model, normalise(torch.from_numpy(crops(e.image)).to(device)))
            logp, y = logp.cpu().numpy(), np.array(e.labels())
            seen = logp.argmax(1)
            count += [(y > 0).sum(), ((seen == y) & (y > 0)).sum(),
                      ((seen == 0) & (y > 0)).sum(), ((seen > 0) & (y == 0)).sum()]
            at = {e.sqmap[r, c]: tuple(logp[r * 8 + c]) for r in range(8) for c in range(8)}
            if e.move:
                got = read(chess.Board(e.before), at, looks=MIN_LOOKS).plies
                want = [chess.Move.from_uci(e.move)]
                moves["right" if got == want else "WRONG" if got else "not registered"] += 1
            else:
                r = read(chess.Board(e.fen), at, looks=MIN_LOOKS)
                still["a move (WRONG)" if r.plies else
                      "no move" if r.unchanged else "unsure"] += 1
        total += count
        print(_summary(day, len(tested), count))
    print(_summary("all", len(examples), total))
    print("moves fixed by hand, read again:", moves)
    print("boards where nothing had moved:", still)


def _summary(name, boards, c):
    return (f"{name:>8}: {boards} boards, {c[0]} pieces: {c[1] / c[0]:.1%} right, "
            f"{c[2] / c[0]:.1%} missed, {c[3] / boards:.2f} phantoms per board")


def main():
    ap = argparse.ArgumentParser(description="Train the per-square classifier.")
    ap.add_argument("--eval", action="store_true", help="test on each day in turn, save nothing")
    ap.add_argument("--games", action="store_true", help="also learn from data/games/")
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    args = ap.parse_args()
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    examples = list(from_corrections()) + (list(from_games()) if args.games else [])
    if not examples:
        raise SystemExit("No labelled pictures yet: fix some moves with E first.")
    print(f"{len(examples)} labelled boards, {len({e.day for e in examples})} days, on {device}")
    if args.eval:
        evaluate(examples, device, args.epochs)
        return
    model = train(examples, device, args.epochs)
    SQUARE_CLASSIFIER.parent.mkdir(exist_ok=True)
    torch.save({"arch": ARCH, "state": {k: v.half().cpu() if v.is_floating_point() else v.cpu()
                                        for k, v in model.state_dict().items()}},
               SQUARE_CLASSIFIER)
    print(f"Saved {SQUARE_CLASSIFIER} ({SQUARE_CLASSIFIER.stat().st_size / 1e6:.0f} MB)")


if __name__ == "__main__":
    main()
