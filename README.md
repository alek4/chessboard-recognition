# Chess game tracker

Follows a game on a physical board through a webcam: the board is tracked and
rectified, hands are detected so moves are read only when the board is still,
and each move is read from what changed on the board and the rules of chess.

    python main.py [device] [--classifier | --vision-moves] [--verify] ...
    python main.py --help

## Who reads the moves

The image diff always says WHEN something changed. Which move it was is up to:

| option | reader | speed | needs |
| --- | --- | --- | --- |
| (none) | the image diff alone | instant | nothing |
| `--classifier` | a small network trained on this board: each square is empty, white or black | ~10 ms a look | weights, see below |
| `--vision-moves` | LocateAnything-3B, zero-shot | ~0.6 s a look | the second environment, see below |
| `--vision-moves --classifier` | LocateAnything decides, the classifier only watches | | both |

With the last one, what the classifier would have read is written next to each
registered move in `data/classifier_log.jsonl`: that is how to compare them on
real games.

## Setup

    python -m venv .venv
    .venv/bin/pip install -r requirements.txt

Stockfish, for the evaluation bar, is looked for on the PATH (or
`--stockfish=PATH`). The first time, click the 4 corners of the board: its
picture is learnt and kept in `data/board_template.png`.

**Classifier.** Trained on your own corrections (every move fixed with `E`
leaves labelled pictures behind):

    .venv/bin/python -m chessvision.train_classifier --eval   # how good is it, day by day
    .venv/bin/python -m chessvision.train_classifier          # train, save weights/square_classifier.pt

`--games` also learns from the pictures of `data/games/`; their labels are only
as right as the game was followed, so use it when the games kept there were
corrected to the end. Retrain after a few games, or with new light, pieces or
camera position.

**LocateAnything.** A second venv `.venv-locany` (it pins
`transformers==4.57.1`) and `git clone https://github.com/NVlabs/Eagle.git
third_party/eagle`, then `pip install -e third_party/eagle/Embodied` in that
venv.

## Keys

| key | what |
| --- | --- |
| `S` | calibrate on the start position (during a game: press twice, it starts a new one) |
| `Y` | register the best guess |
| `1`..`6` | register a hypothesis of the LocateAnything window |
| `U` | undo what was read last; the same picture is not read again until the board changes |
| `E` | edit-move mode |
| `V` | LocateAnything looks again |
| `B` | evaluation bar on / off (`--no-eval` starts without, `--eval-depth=N` limits it) |
| `F` `T` `W` | before the first move: mirror the files, swap the armies' axis, swap white and black |
| `Q` | quit |

## Edit-move mode

Press `E`: automatic registration pauses. Drag from the square the piece left
to the one it landed on (or click the two squares), in the camera window or the
rectified board. A move legal now is added; a move legal only before the last
registered one replaces it; anything else is refused. Right-click cancels,
`E`/`Esc` leaves. Before the game changes, everything the system had seen is
saved to `data/corrections/<time>/` (and a line to
`data/corrections/corrections.jsonl`) to study the failure and to train the
classifier.

## Files written

Every game is in `data/games/<start time>/`: `game.pgn`, rewritten after every
move, and a labelled picture of each position. Nothing in `data/` or `weights/`
goes to git.

## Code

| module | what |
| --- | --- |
| `app.py` | the loop: frames in, windows and keys; the only one that knows all the others |
| `session.py` | the game: position, reference image, undo, corrections |
| `game_record.py`, `correction.py` | PGN and labelled pictures; edit-move mode and its evidence |
| `camera.py`, `board_tracker.py`, `geometry.py` | video source; finding the board (`python -m chessvision.board_tracker` runs it alone); where the squares are |
| `diff.py`, `moves.py`, `orientation.py` | what changed; which move explains it; the start-position guess |
| `square_classifier.py`, `occupancy_reading.py`, `train_classifier.py` | the network; the move that explains what it sees; training |
| `piece_vision.py`, `piece_server.py`, `piece_mapping.py` | LocateAnything: schedule of the looks, its process, boxes to squares |
| `move_scoring.py` | the search over 1 to 3 moves (shared) and LocateAnything's scoring |
| `vision_report.py`, `vision_debug.py`, `drawing.py`, `ui.py` | text and drawing |
| `hand_watch.py`, `hand_client.py` | the hand detector's process, and the loop's side of it |
| `engine.py` | the evaluation bar |

Tests need no camera, GPU or model:

    .venv/bin/python -m unittest discover -s tests
