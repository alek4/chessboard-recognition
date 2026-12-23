"""
Every game on disk, as it is played: data/games/<start time>/

  game.pgn         rewritten after every move, undo and correction: a crash or
                   a closed window loses nothing
  positions/N.jpg  the clean rectified board after ply N
  positions.json   what stands on each of them: labelled pictures, which
                   train_classifier.py --games can learn from
"""
import json
import os
import time

import chess.pgn
import cv2

from .paths import GAMES

JPEG_QUALITY = 95


def _write(path, text):
    """Replaces the file in one step: never a half-written game."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


class GameRecorder:
    def __init__(self, root=None):
        self.root = root or GAMES
        self.folder = None
        self._labels = {}            # ply -> position of its picture

    def start(self, session, board_image):
        """A new game: a new folder, the previous one stays as it is."""
        stamp = time.strftime("%Y%m%d_%H%M%S")
        self.folder, n = self.root / stamp, 1
        while self.folder.exists():
            n += 1
            self.folder = self.root / f"{stamp}_{n}"
        (self.folder / "positions").mkdir(parents=True)
        self._labels = {}
        self._date = time.strftime("%Y.%m.%d")
        self.update(session, board_image)

    def update(self, session, board_image=None):
        """After any change of the game. `board_image` only when it shows
        exactly the current position (still, no hand, nothing left to read)."""
        if self.folder is None:
            return
        game = session.game
        ply = len(game.move_stack)
        line = game.copy()
        fens = {ply: game.fen()}
        while line.move_stack:
            line.pop()
            fens[len(line.move_stack)] = line.fen()
        if board_image is not None:
            cv2.imwrite(str(self.folder / "positions" / f"{ply}.jpg"), board_image,
                        [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
            self._labels[ply] = game.fen()
        # an undone or corrected move takes its picture's label away
        self._labels = {p: f for p, f in self._labels.items() if fens.get(p) == f}
        _write(self.folder / "positions.json", json.dumps(
            {"orientation": list(session.orient), "mirrored": session.mirrored,
             "positions": self._labels}, indent=1))
        pgn = chess.pgn.Game.from_board(game)
        pgn.headers["Event"] = "Physical board"
        pgn.headers["Date"] = self._date
        _write(self.folder / "game.pgn", f"{pgn}\n")
