# Chess game tracker

Follows a game on a physical board through a webcam: the board is tracked and
rectified, hands are detected so moves are read only when the board is still,
and each move is read from the image diff and (with `--vision-moves`) from
LocateAnything piece detections.

    python main.py [device] [--verify] [--vision-moves] [--vision-trace]

## Layout

| path | what |
| --- | --- |
| `main.py` | entry point |
| `chessvision/app.py` | the main loop: calibration, move detection, window and keys |
| `chessvision/board_tracker.py` | finds and tracks the board (`python -m chessvision.board_tracker` runs it alone) |
| `chessvision/hand_watch.py` | hand detector, runs as its own process |
| `chessvision/piece_vision.py` | LocateAnything-based reading of pieces and moves |
| `chessvision/piece_server.py` | the model process (runs in `.venv-locany`) |
| `chessvision/correction.py` | edit-move mode (below) |
| `chessvision/camera.py`, `paths.py` | video source, file locations |
| `data/` | everything written or downloaded: board template, hand model, logs, `vision_cases/`, `corrections/` |
| `tests/` | `.venv/bin/python -m unittest discover -s tests` |

LocateAnything setup: a second venv `.venv-locany` (it pins `transformers==4.57.1`)
and `git clone https://github.com/NVlabs/Eagle.git third_party/eagle`, then
`pip install -e third_party/eagle/Embodied` in that venv.

## Keys (game window)

`S` calibrate on the start position - `Y` commit the best guess - `1`..`6`
commit a vision hypothesis - `U` undo - `V` look again - `F`/`T`/`W` fix
orientation before the first move - `Q` quit - **`E` edit-move mode**.

## Edit-move mode

Press `E`: automatic registration pauses. Drag from the square the piece left
to the one it landed on (or click the two squares), in the camera window or the
rectified board. A move legal now is added; a move legal only before the last
registered one replaces it; anything else is refused. Right-click cancels,
`E`/`Esc` leaves. Before the game changes, the camera frame, rectified board,
reference, diff scores, vision report and trace tail are saved to
`data/corrections/<time>/` (and a line to `data/corrections/corrections.jsonl`)
so the failure can be studied later.
