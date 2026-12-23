"""
Follows a real chess game in real time, starting from the known initial
position.

What a game guarantees does most of the work: the start position is always
the same, so every piece's identity is known before the first move, and from
then on the position only changes by legal moves. Each frame goes through:

  board_tracker.py   the 4 corners of the board (learnt from 4 clicks), frozen
                     while the board is still (LOCK)
  hand_client.py     is a hand there? It only says WHEN not to read
  diff.py            which squares changed since the last registered position;
                     read only once the board is still, locked and hand-free
  a reader           which legal move explains it:
                       moves.py               from the diff alone (default)
                       piece_vision.py        --vision-moves, LocateAnything
                       occupancy_reading.py   --classifier, the small network
  session.py         the position, the reference image, undo

With --classifier AND --vision-moves, LocateAnything decides and the
classifier only watches: what each of them said of every registered move goes
to data/classifier_log.jsonl, to compare them on real games.

The keys are in the README.
"""
import argparse
import json
import time
from collections import deque

import cv2
import numpy as np

from . import hand_watch as hw
from . import ui
from .board_tracker import (GRID_N, TEMPLATE_SIZE, BoardTracker,
                            board_homography, rectify_to_template)
from .camera import CameraLost, open_camera
from .correction import MoveEditor, frame_to_rc, pixel_to_rc, save_correction
from .diff import (CAL_FRAMES, CHANGE_THRESH, MAX_HOT, MOTION_EPS, NUDGE_RECALL,
                   REF_FRAMES, SMOOTH_FRAMES, STABLE_FRAMES, STRONG_FACTOR,
                   HotDebouncer, align_to, frame_motion, is_nudge,
                   match_exposure, prep, prune_hot, square_scores)
from .drawing import (draw_board_view, draw_hand_box, draw_hand_quad,
                      fill_squares_frame, piece_labels, square_diff_report)
from .engine import MAX_DEPTH, EvalWatcher, label as eval_label, white_share
from .game_record import GameRecorder
from .geometry import CENTERS, sample_boxes, square_box
from .hand_client import HandWatcher, scale_box
from .move_scoring import san_seq
from .moves import (SHADOW_FACTOR, find_move, overhang_neighbor, shadow_squares,
                    spill_direction)
from .occupancy_reading import read as read_occupancy
from .orientation import detect_orientation
from .paths import CLASSIFIER_LOG, ROOT, SQUARE_CLASSIFIER
from .piece_vision import PieceVerifier
from .session import GameSession
from .square_classifier import ClassifierWorker

WIN = "Chess game"
WIN_BOARD = "Rectified board"
WIN_DEBUG = "LocateAnything debug"

CONFIRM_S = 3.0          # a second S within this time really starts a new game
CLASSIFIER_LOOKS = 5     # still frames the classifier averages, then it rests


def parse_args(argv=None):
    ap = argparse.ArgumentParser(
        prog="main.py", description="Follow a chess game on a real board through a webcam.",
        allow_abbrev=False)
    ap.add_argument("device", nargs="?", type=int, help="camera index (default 0)")
    ap.add_argument("--verify", action="store_true",
                    help="check the position with LocateAnything after every move")
    ap.add_argument("--vision-moves", action="store_true",
                    help="let LocateAnything read the moves")
    ap.add_argument("--vision-trace", action="store_true",
                    help="print every LocateAnything reading in full")
    ap.add_argument("--classifier", action="store_true",
                    help="let the per-square classifier read the moves (with "
                         "--vision-moves: only compare it, see data/classifier_log.jsonl)")
    ap.add_argument("--stockfish", metavar="PATH", help="the Stockfish executable")
    ap.add_argument("--eval-depth", type=int, default=MAX_DEPTH, metavar="N",
                    help="depth at which the evaluation bar stops (default %(default)s)")
    ap.add_argument("--no-eval", action="store_true", help="start with the evaluation bar off")
    return ap.parse_args(argv)


class DiffView:
    """What the image diff sees on one still frame."""

    def __init__(self):
        self.gray = None          # the frame, aligned and lit like the reference
        self.scores = None        # (8, 8) mean |difference|, None: not comparable
        self.hot = []             # changed squares
        self.soft_hot = []        # clearly changed, but discounted as spill shadow
        self.shadows, self.overhang = {}, {}
        self.wide = False         # so many that the diff cannot say WHERE
        self.note = ""


class App:
    def __init__(self, args):
        self.args = args
        self.session = GameSession()
        self.recorder = GameRecorder()
        self.tracker = BoardTracker()
        self.editor = MoveEditor()
        self.editor.valid_src = self._can_start_on
        self.hand = HandWatcher()
        self.verifier = PieceVerifier(vision=args.vision_moves, trace=args.vision_trace)
        self.evaluator = EvalWatcher(args.stockfish, args.eval_depth)
        self.classifier = None
        # the frame being worked on
        self.raw = self.rect = self.gray = None   # clean camera frame, rectified, its gray
        self.corners = None
        self.tpl_from_frame = None     # camera pixel -> template pixel
        self.hand_present, self.hand_box = False, None
        self.hot = []                  # changed squares, as shown
        # move detection
        self.motion_eps, self.change_thresh = MOTION_EPS, CHANGE_THRESH
        self.prev_gray = None
        self.stable = 0                # consecutive still frames
        self.recent = deque(maxlen=REF_FRAMES)     # their grays (the next reference)
        self.hot_filter = HotDebouncer()
        self.boxes = self.boxes_key = None         # lean-shifted scoring windows
        self.box_shift = self.printed_shift = np.zeros(2)
        self.candidate = None          # best guess, offered for Y
        self.classifier_says = None    # its last Reading of this change
        self.last_change = {"hot": [], "note": "", "candidate": None}
        self.note = ""
        # interaction
        self.cal_shots = None          # frames accumulated by calibration
        self.entry = None              # evidence when E was pressed
        self.clicked_keys = []         # keys sent by the panel's buttons
        self.new_game_asked = -CONFIRM_S
        self.last_alarm = ()
        self.san_cache = (None, [])

    # ------------------------------------------------------------- running

    def run(self):
        camera = open_camera(self.args.device)
        try:
            self._start_helpers()
            cv2.namedWindow(WIN)
            cv2.namedWindow(WIN_BOARD)
            cv2.setMouseCallback(WIN, self._on_game_mouse)
            cv2.setMouseCallback(WIN_BOARD, self._on_board_mouse)
            while True:
                frame = camera.read()
                if frame is not None:
                    self.process(frame)
                key = cv2.waitKey(1 if frame is not None else 30) & 0xFF
                if key == 255 and self.clicked_keys:
                    key = self.clicked_keys.pop(0)
                if key == ord("q"):
                    break
                self.on_key(key)
                self._take_correction()
                if self.session.started:
                    self.evaluator.set_position(self.session.game.fen())
        except CameraLost as e:
            print("Camera lost:", e)
        finally:
            if self.recorder.folder is not None:
                print(f"Game saved in {self.recorder.folder}")
            self.evaluator.stop()
            if self.classifier is not None:
                self.classifier.stop()
            self.hand.stop()
            self.verifier.stop()
            camera.release()
            cv2.destroyAllWindows()

    def _start_helpers(self):
        self.hand.start()
        if self.args.verify or self.args.vision_moves:
            self.verifier.start()
        if self.args.classifier:
            if SQUARE_CLASSIFIER.exists():
                self.classifier = ClassifierWorker()
                self.classifier.start()
            else:
                print(f"No classifier weights ({SQUARE_CLASSIFIER}): run "
                      "python -m chessvision.train_classifier first.")
        if not self.args.no_eval:
            self.evaluator.enable()

    @property
    def reader(self):
        """Who reads the moves right now."""
        if self.args.vision_moves and self.verifier.available:
            return "vision"
        if self.classifier is not None and not self.classifier.error:
            return "classifier"
        return "diff"

    # ----------------------------------------------------------- one frame

    def process(self, frame):
        self._look_for_hand(frame)
        # The tracker draws on `frame`: everything that is measured or saved
        # comes from the clean copy.
        self.raw = frame.copy()
        self.corners, track_status = self.tracker.update(frame)
        self.hot, labels, status = [], None, ""
        if self.corners is None:
            status = self._board_lost()
        else:
            self.rect = rectify_to_template(self.raw, self.corners)
            self.gray = prep(self.rect)
            self._update_windows()
            if self.cal_shots is not None:
                status = self._calibrate()
            elif self.session.started:
                status = self._follow_game()
                labels = piece_labels(self.shown_game(), self.session.sqmap)
            else:
                status = "set up the START position and press S"
            if self.hand_present:
                status += " | hand over board"
            self._draw_board(frame, labels)
        if self.editor.active:
            status = self.editor.status() + (f" | {self.note}" if self.note else "")
        ui.status_bar(frame, track_status, status, self.editor.active)
        cv2.imshow(WIN, frame)

    def _look_for_hand(self, frame):
        """On the ORIGINAL frame, before any overlay. The signal only says
        WHEN something might be happening, not WHERE: any hand counts,
        wherever in the frame it is."""
        h, w = hw.FRAME_SHAPE[:2]
        self.hand_present, box, _ = self.hand.push(cv2.resize(frame, (w, h)))
        self.hand_box = (scale_box(box, frame.shape[1] / w, frame.shape[0] / h)
                         if box is not None else None)

    def _board_lost(self):
        """No board this frame: the game survives, the image pipeline restarts
        when the tracker finds it again."""
        self.prev_gray = self.tpl_from_frame = None
        self._restart_stillness()
        if self.cal_shots is not None:
            self.cal_shots = None
            return "calibration aborted: board lost"
        return ""

    def _restart_stillness(self):
        """Something moved: everything must be seen again on a still board."""
        self.stable = 0
        self.recent.clear()
        self.hot_filter.reset()
        self.candidate = self.classifier_says = None
        if self.classifier is not None:
            self.classifier.reset()

    def _update_windows(self):
        """The scoring windows follow the camera's viewpoint: recomputed only
        when the corners move, reported only when that shifts them visibly."""
        if self.boxes_key is not None and np.abs(self.corners - self.boxes_key).max() <= 0.5:
            return
        self.boxes, self.box_shift = sample_boxes(self.corners)
        self.boxes_key = self.corners.copy()
        if np.linalg.norm(self.box_shift - self.printed_shift) > 2.0:
            self.printed_shift = self.box_shift.copy()
            print(f"Overhang compensation: scoring windows shifted "
                  f"({self.box_shift[0]:+.0f}, {self.box_shift[1]:+.0f}) px")

    # --------------------------------------------------------- calibration

    def _calibrate(self):
        self.cal_shots.append(self.rect)
        status = f"calibrating {len(self.cal_shots)}/{CAL_FRAMES}: keep everything still"
        if len(self.cal_shots) >= CAL_FRAMES:
            self._start_game(self.cal_shots)
            self.cal_shots = None
        return status

    def _start_game(self, shots):
        median = np.median(np.stack(shots), axis=0).astype(np.uint8)
        # Orientation is a best-effort GUESS (T/W/F fix it) and never blocks
        # the game: the reference and the thresholds don't depend on it.
        transposed, white_at_bottom, mirrored, warning = detect_orientation(median)
        s = self.session
        s.start(prep(median), (transposed, white_at_bottom), mirrored)
        # Noise floor -> thresholds: nothing changed during calibration, so
        # any difference is noise.
        grays = [prep(shot) for shot in shots]
        noise = [square_scores(g, s.reference, self.boxes).ravel() for g in grays[-5:]]
        self.change_thresh = max(CHANGE_THRESH,
                                 float(np.percentile(np.concatenate(noise), 99)) * 3.0)
        motion = [frame_motion(a, b) for a, b in zip(grays, grays[1:])]
        self.motion_eps = max(MOTION_EPS, float(np.percentile(motion, 95)) * 3.0)
        self.prev_gray, self.note = None, warning
        self._restart_stillness()
        self._forget_change()
        self.verifier.start_calibration(s.game, s.sqmap)
        self.recorder.start(s, median)
        side = {(False, True): "bottom", (False, False): "top",
                (True, True): "right", (True, False): "left"}[s.orient]
        print(f"Calibrated: white plays from the {side} of the rectified view, files "
              f"{'mirrored' if mirrored else 'as seen'} | change>{self.change_thresh:.1f} "
              f"motion>{self.motion_eps:.1f}")
        if warning:
            print("Orientation guess is unsure:", warning)

    # ------------------------------------------------------- move detection

    def _follow_game(self):
        if self.prev_gray is not None:
            if frame_motion(self.gray, self.prev_gray) > self.motion_eps or self.hand_present:
                self._restart_stillness()
            else:
                self.stable += 1
                self.recent.append(self.gray)
        self.prev_gray = self.gray
        # With the automatic LOCK on, moves are read only while the tracker
        # holds a frozen position: a swimming rectification lights up
        # spurious squares everywhere.
        settled = self.tracker.locked_corners is not None or not self.tracker.lock_enabled
        if settled and self.stable >= STABLE_FRAMES and not self.editor.active:
            self._read_board()
        moving = ("..." if self.stable < STABLE_FRAMES
                  else "still" if settled else "waiting for lock")
        return self._game_status(moving) + self._check_position(settled)

    def _read_board(self):
        """One still frame: what changed, and which move explains it."""
        view = self._diff_view()
        self.hot = view.hot
        if view.note:
            self.note = view.note
        if view.scores is not None:
            self._watch_undone(view)
        if not view.hot:
            if self.reader != "diff" and not view.note:
                self.note = ""                 # nothing flagged: nothing to explain
            return
        self._ask_classifier(view)
        read = {"vision": self._read_vision, "classifier": self._read_classifier,
                "diff": self._read_diff}[self.reader]
        plies, score, why, guess = read(view)
        self.hot = view.hot                    # weak squares may have been pruned
        # Whatever the outcome, keep the best guess around: Y registers it by
        # hand instead of waiting for a cleaner read that may never come.
        self.candidate = (guess, score) if guess else None
        if plies:
            leftover = self.reader == "vision" and self.verifier.leftover
            self.register(plies, self.reader, score, leftover)
            return
        self.note = why
        self.last_change = {"hot": list(view.hot), "note": why,
                            "candidate": guess.uci() if guess else None}

    def _diff_view(self):
        """The board against the reference: aligned, with the light evened."""
        s, view = self.session, DiffView()
        # Banding and flicker move from frame to frame; the median of the last
        # still frames does not (a move, being still, stays).
        g = (np.median(np.stack(list(self.recent)[-SMOOTH_FRAMES:]), axis=0).astype(np.float32)
             if len(self.recent) >= 3 else self.gray)
        aligned, offset = align_to(g, s.reference)
        if aligned is None:
            view.note = f"view off by {offset:.1f}px"
            return view
        view.gray = match_exposure(aligned, s.reference)
        view.scores = square_scores(view.gray, s.reference, self.boxes)
        view.shadows = shadow_squares(s.game, s.sqmap, self.box_shift)
        view.overhang = overhang_neighbor(s.sqmap, self.box_shift)
        # A spill-shadow square reading "changed" is usually overhang: it is
        # held to a higher bar. But an empty square right behind a piece is
        # also where a pawn or bishop lands (e4 next to d4), so what the
        # discount alone kept out is passed on as `soft_hot`.
        flagged, soft = [], []
        for rc, sq in s.sqmap.items():
            factor = SHADOW_FACTOR if sq in view.shadows else 1.0
            if view.scores[rc] * factor >= self.change_thresh:
                flagged.append(rc)
            elif view.scores[rc] >= self.change_thresh:
                soft.append(rc)
        view.hot = self.hot_filter.update(sorted(flagged))
        view.soft_hot = sorted(rc for rc in soft if rc not in view.hot)
        return view

    def _watch_undone(self, view):
        """After U the same picture must not be read again: is it still the
        same picture?"""
        s = self.session
        if s.undone:
            now = match_exposure(self.recent[-1] if self.recent else self.gray, s.undone_picture)
            differs = square_scores(now, s.undone_picture, self.boxes).max()
            s.board_differs_from_undone(differs >= self.change_thresh)

    def _too_wide(self, view):
        """Most of the board "changed" (light, an arm, a shadow): the diff
        cannot say WHERE a move was. Weak squares are dropped first: a real
        move stands far above light and hand spill."""
        if len(view.hot) <= MAX_HOT:
            return False
        pruned = prune_hot(view.hot, view.scores)
        if len(pruned) > MAX_HOT:
            return True
        view.hot = pruned
        view.soft_hot = [rc for rc in view.soft_hot if rc in pruned]
        return False

    # -- the three readers: view -> (plies or None, score, why, best guess)

    def _read_diff(self, view):
        s = self.session

        def edge_probe(sq, sign):
            """One square's reading on the edge shifted by `sign * box_shift`:
            -1 probes back toward a neighbour instead of away from the
            camera. See resolve_edge_ambiguity()."""
            box = square_box(*s.inv_map[sq], sign * self.box_shift)
            return float(np.abs(view.gray[box] - s.reference[box]).mean())

        scores = {sq: float(view.scores[rc]) for rc, sq in s.sqmap.items()}
        move, score, why, guess = find_move(s.game, scores, self.change_thresh,
                                            view.shadows, view.overhang, edge_probe,
                                            s.undone)
        # MAX_HOT only words the message: a move that explains every changed
        # square beats a raw count of them.
        if len(view.hot) > MAX_HOT:
            why = f"{len(view.hot)} squares changed (hand?)"
        return ([move] if move else None), score, why, guess

    def _read_vision(self, view):
        s, v = self.session, self.verifier
        wide = self._too_wide(view)
        if wide:
            # The model alone reads. If it sees the game's position on the
            # board, the light is all that changed.
            if v.position_matches(s.game, s.sqmap):
                return self._same_position(view, "lighting changed")
        elif (is_nudge(s.game, s.sqmap, view.hot)
              and v.still_there(s.game, s.sqmap, view.hot)
              and v.position_matches(s.game, s.sqmap, NUDGE_RECALL)):
            return self._same_position(view, "piece touched")
        strong = [rc for rc in view.hot
                  if view.scores[rc] >= STRONG_FACTOR * self.change_thresh]
        return v.read_move(s.game, s.sqmap, () if wide else view.hot,
                           () if wide else view.soft_hot,
                           spill_direction(s.sqmap, self.box_shift),
                           () if wide else strong, s.undone)

    def _read_classifier(self, view):
        got = self.classifier_says
        if got is None:
            return None, 0.0, ("classifier: looking" if self.classifier.ready
                               else "classifier: loading"), None
        if got.unchanged:
            return self._same_position(view, "nothing moved")
        return got.plies, got.margin, got.why, (got.guess[0] if got.guess else None)

    def _ask_classifier(self, view):
        """Its reading of this change, whether it decides or only watches."""
        self.classifier_says = None
        if self.classifier is None:
            return
        s = self.session
        logp, looks = self.classifier.seen(s.sqmap)
        if looks < CLASSIFIER_LOOKS:
            self.classifier.submit(self.rect)
        if logp is not None:
            hot = () if self._too_wide(view) else view.hot + view.soft_hot
            self.classifier_says = read_occupancy(
                s.game, logp, frozenset(s.sqmap[rc] for rc in hot), s.undone, looks)

    def _same_position(self, view, reason):
        """The board shows the game's position: only its looks changed."""
        self.session.reference = self._picture()
        print(f"{reason.capitalize()} ({len(view.hot)} squares), position "
              "unchanged: reference refreshed")
        return None, 0.0, f"{reason}: reference refreshed", None

    # ----------------------------------------------------- changing the game

    def _picture(self):
        """The board now, as a reference image."""
        return np.median(np.stack(self.recent), axis=0) if self.recent else self.gray

    def _forget_change(self):
        self.last_change = {"hot": [], "note": "", "candidate": None}

    def register(self, plies, by, score=0.0, leftover=False):
        """Plays the moves just read (or chosen by hand) on the game."""
        s = self.session
        self._log_readers(plies, by)
        old_reference, picture = s.reference, self._picture()
        # a picture to learn from shows exactly this position, and no hand
        clean = self.stable >= STABLE_FRAMES and not self.hand_present and not leftover
        names = s.register(plies, picture, self.boxes if leftover else None)
        self._game_changed(clean)
        for _ in plies:
            self.verifier.committed()
        print("Move:" if len(plies) == 1 else "Moves:", ", ".join(names),
              f"(by {by}, score {score:.1f})")
        if s.last_move:
            square_diff_report(old_reference, picture, self.boxes, s.inv_map, s.last_move)

    def _game_changed(self, clean_board):
        self._restart_stillness()
        self._forget_change()
        self.note = ""
        self.recorder.update(self.session, self.rect if clean_board else None)

    def _log_readers(self, plies, by):
        """What the classifier thought of a move, whoever registered it."""
        if self.classifier is None:
            return
        got, game = self.classifier_says, self.session.game
        line = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "fen": game.fen(), "by": by,
                "registered": san_seq(game, plies),
                "classifier": san_seq(game, got.guess) if got else None,
                "margin": round(got.margin, 2) if got else None,
                "would_register": bool(got and got.plies)}
        CLASSIFIER_LOG.parent.mkdir(exist_ok=True)
        with open(CLASSIFIER_LOG, "a") as f:
            f.write(json.dumps(line) + "\n")

    def undo(self):
        if self.session.undo():
            self._game_changed(False)
            print("Undone, back to:", self.session.last_move or "start position")

    def _set_orientation(self, orient, mirrored, what):
        self.session.set_orientation(orient, mirrored)
        self._restart_stillness()
        self.recorder.update(self.session)
        print(what)

    # ----------------------------------------------------- the edit-move mode

    def shown_game(self):
        """The position drawn on the board: while editing, the one BEFORE the
        last registered move (the move being fixed is not on the board)."""
        return self.session.before_last if self.editor.active else self.session.game

    def _can_start_on(self, rc):
        return (self.session.started
                and self.shown_game().piece_at(self.session.sqmap[rc]) is not None)

    def _toggle_editor(self):
        if not self.editor.toggle():
            print("Edit move: off")
            return
        # What the system saw and thought, before the user touches anything:
        # nothing is read while editing.
        self.entry = {"images": ((self.raw, self.rect) if self.corners is not None else None),
                      **self.last_change}
        self.note = ""
        print("Edit move: ON -- drag or click the move's squares")

    def _take_correction(self):
        """The user named a move by hand: save the evidence, then fix the game."""
        chosen = self.editor.take() if self.editor.active else None
        if not chosen or self.corners is None:
            return
        s = self.session
        plan = s.plan_correction(*chosen)
        if plan is None:
            self.note = "edit: not a legal move here, try again"
            print("Edit move:", self.note)
            return
        kind, move = plan
        before = s.before_last if kind == "replace" else s.game
        replaced = s.game.peek() if kind == "replace" else None
        folder = self._save_evidence(kind, move, before, replaced)
        if kind == "add":
            self._log_readers([move], "hand")
        clean = self.stable >= STABLE_FRAMES and not self.hand_present
        s.correct(plan, self._picture())
        self.verifier.committed()
        self._game_changed(clean)
        self.note = (f"corrected by hand: {s.last_move}" if kind == "add" else
                     f"corrected by hand: {before.san(replaced)} -> {s.last_move}")
        print(f"Edit move: {self.note} (evidence: {folder.relative_to(ROOT)})")
        self.editor.toggle(False)

    def _save_evidence(self, kind, move, before, replaced):
        s, entry = self.session, self.entry
        try:
            scores = square_scores(match_exposure(self.gray, s.reference),
                                   s.reference, self.boxes)
        except (cv2.error, ValueError):
            scores = None
        try:
            case = self.verifier.save_case(s.game, s.sqmap, entry["hot"], "corrected by hand")
        except (OSError, cv2.error) as e:
            print("Vision case not saved:", e)
            case = None
        return save_correction(
            kind=kind, move=move, game=s.game, before=before, replaced=replaced,
            raw=self.raw, rect=self.rect, entry=entry["images"], reference=s.reference,
            scores=scores, hot=entry["hot"], sqmap=s.sqmap,
            vision_report=self.verifier._last_report,
            extra={"orientation": list(s.orient), "mirrored": s.mirrored,
                   "reader": self.reader, "note": entry["note"],
                   "candidate": entry["candidate"],
                   "hand_present": bool(self.hand_present),
                   "hand_box": (list(map(float, self.hand_box))
                                if self.hand_box is not None else None),
                   "change_thresh": float(self.change_thresh),
                   "box_shift": [float(x) for x in self.box_shift],
                   "spill": spill_direction(s.sqmap, self.box_shift),
                   "vision_case": case.name if case else None})

    # ---------------------------------------------------------------- input

    def _on_game_mouse(self, event, x, y, flags=0, param=None):
        if self.editor.active:
            self.editor.mouse(event, frame_to_rc(x, y, self.tpl_from_frame))
        else:
            self.tracker.on_mouse(event, x, y, flags, param)

    def _on_board_mouse(self, event, x, y, flags=0, param=None):
        if x < TEMPLATE_SIZE:
            self.editor.mouse(event, pixel_to_rc(x, y))
        elif event == cv2.EVENT_LBUTTONDOWN:       # the side panel: a button is a key
            key = ui.hit_button(x, y, TEMPLATE_SIZE)
            if key is not None:
                self.clicked_keys.append(key)

    def on_key(self, key):
        s = self.session
        if key == 27:
            if self.editor.active:
                self._toggle_editor()
            return
        char = chr(key) if key < 128 else ""
        if char == "s":
            self._ask_new_game()
        elif char == "b":
            on = self.evaluator.toggle()
            print("Eval bar:", "ON" if on else f"off {self.evaluator.error}".strip())
        elif not s.started:
            return
        elif char == "e":
            self._toggle_editor()
        elif char == "u":
            self.undo()
        elif char == "v" and self.verifier.available:
            self.verifier.look_again()
        elif char == "y" and self.candidate is not None:
            # the human watching the board is the final authority
            move, score = self.candidate
            self.register([move], "hand (Y)", score)
        elif char and char in "123456" and self.args.vision_moves and self.verifier.available:
            self._register_hypothesis(int(char))
        elif char and char in "ftw" and not s.game.move_stack:
            transposed, white_at_bottom = s.orient
            if char == "f":
                self._set_orientation(s.orient, not s.mirrored, "Files mirrored (K/Q swapped)")
            elif char == "t":
                self._set_orientation((not transposed, white_at_bottom), s.mirrored,
                                      "Armies axis swapped (transposed)")
            else:
                self._set_orientation((transposed, not white_at_bottom), s.mirrored,
                                      "White/black side swapped")

    def _ask_new_game(self):
        """S starts over: with moves on the board it must be pressed twice."""
        if self.corners is None or self.cal_shots is not None:
            return
        now = time.monotonic()
        if (self.session.started and self.session.game.move_stack
                and now - self.new_game_asked > CONFIRM_S):
            self.new_game_asked = now
            self.note = "press S again to start a NEW game"
            print(f"{self.note} (this one stays in {self.recorder.folder})")
            return
        self.new_game_asked = -CONFIRM_S
        self.editor.toggle(False)
        self.cal_shots = []

    def _register_hypothesis(self, number):
        """Hypothesis N of the LocateAnything debug panel, for a move the
        picture cannot settle but the user can see."""
        s = self.session
        chosen = self.verifier.ranked_plies(s.game, number - 1)
        if chosen is None:
            print("Hypothesis keys: the ranking is not for this position")
        elif not chosen:
            print("Hypothesis keys: that one is 'no move'")
        else:
            self.verifier.save_case(s.game, s.sqmap, self.last_change["hot"],
                                    f"registered by hand: hypothesis {number}")
            self.register(chosen, f"hand (hypothesis {number})")

    # -------------------------------------------------------------- display

    def _game_status(self, moving):
        s = self.session
        if s.game.is_game_over():
            return f"game over ({s.game.result()})"
        bits = [f"{'white' if s.game.turn else 'black'} to move", moving]
        if s.last_move:
            bits.append(f"last: {s.last_move}")
        if self.note:
            bits.append(self.note)
        return " | ".join(bits)

    def _check_position(self, settled):
        """Feeds LocateAnything and reports what it thinks of the position."""
        s, v = self.session, self.verifier
        if not v.available:
            return ""
        gate = ("hand over board" if self.hand_present
                else "board moving" if self.stable < STABLE_FRAMES
                else "waiting for the tracker lock" if not settled else "")
        v.update(self.raw, self.corners, not gate, s.game.fen(), self.hot, gate)
        cv2.imshow(WIN_DEBUG, v.render_debug(s.game, s.sqmap, self.hot))
        check, alarm = v.report(s.game, s.sqmap)
        if alarm != self.last_alarm:
            self.last_alarm = alarm
            if alarm:
                print("Piece check:", check)
        return f" | {check}" if check else ""

    def _draw_board(self, frame, labels):
        H = board_homography(self.corners)
        self.tpl_from_frame = np.linalg.inv(H)
        s = self.session
        highlights = ([] if self.shown_game() is not s.game else list(s.highlight)) \
            + self.editor.highlights()
        view = self.rect.copy()
        draw_board_view(view, labels, self.hot, self.boxes, highlights)
        draw_hand_quad(view, self.tpl_from_frame, self.hand_box)
        cv2.imshow(WIN_BOARD, ui.compose(view, self.panel_info()))
        draw_hand_box(frame, self.hand_box)
        fill_squares_frame(frame, H, highlights)
        if labels:
            points = cv2.perspectiveTransform(CENTERS.reshape(-1, 1, 2), H)
            points = points.reshape(GRID_N, GRID_N, 2)
            for rc, text in labels.items():
                ui.draw_piece(frame, text, points[rc], 11)

    def _eval_info(self):
        """The evaluation bar for the panel (None: bar off)."""
        ev = self.evaluator
        if not ev.enabled and not ev.error:
            return None
        info = {"share": None, "label": "--", "depth": 0, "max_depth": ev.max_depth,
                "note": ev.error}
        if not self.session.started or not ev.enabled:
            return info
        result = ev.result(self.session.game.fen())
        if result is None:
            return {**info, "label": "..."}
        depth, cp, mate = result
        return {**info, "share": white_share(cp, mate), "label": eval_label(cp, mate),
                "depth": depth}

    def _sans(self):
        """The moves so far, in SAN (recomputed only when the game changes)."""
        game = self.session.game
        key = (len(game.move_stack), game.fen())
        if self.san_cache[0] != key:
            board, sans = game.root(), []
            for m in game.move_stack:
                sans.append(board.san(m) if m else "--")
                board.push(m)
            self.san_cache = (key, sans)
        return self.san_cache[1]

    def panel_info(self):
        """What the side panel shows."""
        info = {"eval": self._eval_info(), "game": self.session.started, "note": self.note,
                "editing": self.editor.active, "edit_hint": self.editor.status(),
                "moves": [], "over": "", "white_to_move": True, "state": "",
                "state_color": ui.MUTED}
        if not self.session.started:
            return info
        game = self.session.game
        if self.hand_present:
            state, color = "hand over board", ui.WARN
        elif self.stable < STABLE_FRAMES:
            state, color = "board moving", ui.WARN
        else:
            state, color = "watching", ui.OK
        return {**info, "white_to_move": game.turn, "state": state, "state_color": color,
                "moves": self._sans(),
                "over": f"Game over {game.result()}" if game.is_game_over() else ""}


def main(argv=None):
    App(parse_args(argv)).run()


if __name__ == "__main__":
    main()
