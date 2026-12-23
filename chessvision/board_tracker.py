"""
Tracks a chessboard (or any textured planar surface) in the webcam stream,
learning its appearance from the 4 corners clicked with the mouse.

Usage: python -m chessvision.board_tracker [device]  — the video source is handled by
camera.py: the cable webcam (device 0) by default, an explicit device
index overrides it.

Click the 4 corners of the board on the video, in any order (right-click
on a point removes it). The 4th click starts the learning phase: for ~30
frames — keep camera and board still — the area is rectified into a
canonical frontal template (median of the frames = no noise/reflections)
from which ORB features are extracted. From that moment the board is
recognized by its appearance (ORB matching + RANSAC homography) and the 4
corners are tracked in real time under any rotation and perspective.

To withstand viewpoint changes, tilted synthetic views (ASIFT-style) are
also generated from the template and the features of all views are
combined into a single pool. The corners are smoothed over time and, if
the lock-on drops for a few frames, the last position is kept: no
flickering of edges and vertices.

Once acquired, the board is followed frame-to-frame with Lucas-Kanade
optical flow (with forward-backward verification): it handles blur and
marginal frames much better than re-matching ORB from scratch, which
remains as periodic anti-drift re-acquisition and as initial acquisition.
When the lock-on fails, the status says which check failed.

The model is saved to data/board_template.png and reloaded at startup: on
subsequent runs tracking starts immediately. To re-learn, just click 4
new corners (the model gets overwritten).

The square grid is not searched for in the frame: in the template plane
the playing area is a perfect square, so the 8x8 lattice is its uniform
subdivision projected with the tracking homography.

The whole pipeline lives in the BoardTracker class, one call per frame:
app.py reuses it and build on the corners it
returns; run standalone, this script just shows the tracking.

Keys: q = quit. The LOCK button at the top right toggles the automatic
freezing of the position when the board is still; turning it off returns
to continuous tracking (and releases any active freeze).
"""

import sys

import cv2
import numpy as np

from .camera import open_camera
from .paths import BOARD_TEMPLATE

# --------------------------------------------------------------- parameters

TEMPLATE_FILE = BOARD_TEMPLATE
TEMPLATE_SIZE = 480
TEMPLATE_MARGIN = 60     # also captures the frame around the corners
LEARN_FRAMES = 30        # frames accumulated during learning
MIN_MATCH_INLIERS = 15   # minimum RANSAC matches to trust the recognition
MIN_INLIER_SPREAD = 0.25 # minimum template fraction covered by the inliers
RATIO_TEST = 0.80        # Lowe's ratio test (higher = more permissive)

# Frame-to-frame tracking: between one ORB recognition and the next, the
# locked points are followed with Lucas-Kanade optical flow (verified
# forward-backward). ORB re-acquires periodically to cancel the drift.
FLOW_MIN_POINTS = 12     # minimum surviving points to trust the flow
FLOW_FB_MAX = 1.5        # maximum forward-backward error (pixels)
RESEED_EVERY = 30        # flow-only frames before retrying ORB

# Synthetic views (ASIFT-style): tilted views are generated from the
# template and their features combined, so recognition withstands the
# viewpoint changes that deform the features of the frontal view alone.
TILT_ANGLES = (40.0, 60.0)  # simulated tilts in degrees
TILT_DIRECTIONS = 4         # directions of the tilt axis
AUG_FEATURES = 400          # features per synthetic view

SMOOTH_ALPHA = 0.6          # weight of the new measurement in the smoothing
HOLD_FRAMES = 12            # "hold" frames when the lock-on drops

# Position lock: during a game the board stays still, so once tracking is
# stable the position is frozen and the continuous re-estimation stops (no
# more spurious misalignments). While locked, only a periodic ORB check
# runs: unlocking requires several detections that AGREE with each other
# in a new position — hands passing over the board or moving pieces
# produce failed or erratic detections, never agreeing ones, so they don't
# unlock.
LOCK_STABLE_FRAMES = 45   # consecutive stable frames before freezing
LOCK_STABLE_TOL = 3.0     # max mean displacement (px/frame) to call it stable
LOCK_CHECK_EVERY = 10     # while locked: one ORB check every N frames
LOCK_CHECK_BURST = 4      # tighter checks as soon as there is a hint of
                          # movement: faster confirmation (or refutation),
                          # yet spaced enough not to be fooled by a hand
                          # resting on the pieces for a moment
UNLOCK_DISP = 8.0         # px from the frozen position to call it "off-spot"
UNLOCK_CONSECUTIVE = 4    # agreeing off-position checks needed to act
UNLOCK_AGREE_TOL = 25.0   # agreement radius between the checks (px)
RELOCK_DIRECT_DISP = 60.0 # up to here: refreeze directly at the new
                          # position (settling); beyond: unlock and restart
                          # full tracking (a real move)

CORNER_NAMES = ["TL", "TR", "BR", "BL"]

# Where the 4 clicked corners (TL,TR,BR,BL) land in the template plane.
TEMPLATE_CORNERS = np.array([
    [TEMPLATE_MARGIN, TEMPLATE_MARGIN],
    [TEMPLATE_SIZE - TEMPLATE_MARGIN, TEMPLATE_MARGIN],
    [TEMPLATE_SIZE - TEMPLATE_MARGIN, TEMPLATE_SIZE - TEMPLATE_MARGIN],
    [TEMPLATE_MARGIN, TEMPLATE_SIZE - TEMPLATE_MARGIN]], dtype=np.float32)

GRID_N = 8               # squares per side

# Local contrast equalization: stabilizes the features under the poor
# lighting typical of webcams. Applied to both the template and the
# frames, so the descriptors stay comparable.
CLAHE = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))


def to_gray(img):
    return CLAHE.apply(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))

WIN = "Chessboard"
COL_EDGE = (0, 255, 0)
COL_CORNER = (255, 200, 0)
COL_CLICK = (0, 0, 255)
COL_GRID = (0, 200, 255)

# ------------------------------------------------------------- board model


class BoardModel:
    """Visual model of THIS board: rectified template + ORB features.
    locate() finds the 4 corners again in any frame."""

    def __init__(self):
        self.template = None
        self.points = None       # (template) coordinates of each descriptor
        self.descriptors = None  # combined pool: frontal + synthetic views
        self.orb = cv2.ORB_create(nfeatures=1500)
        self.orb_aug = cv2.ORB_create(nfeatures=AUG_FEATURES)
        # On the frame: more features and a low FAST threshold, so we don't
        # run dry with motion blur or low contrast.
        self.orb_frame = cv2.ORB_create(nfeatures=3000, fastThreshold=12)
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING)

    def ready(self):
        return self.descriptors is not None

    @staticmethod
    def _tilt_affines():
        """Affine transforms simulating tilted views: compression by
        cos(tilt) along one direction, around the template center (just
        like ASIFT: locally, an out-of-plane tilt is exactly this)."""
        c = TEMPLATE_SIZE / 2.0
        for tilt in TILT_ANGLES:
            for k in range(TILT_DIRECTIONS):
                phi = np.deg2rad(k * 180.0 / TILT_DIRECTIONS)
                cp, sp = np.cos(phi), np.sin(phi)
                R = np.array([[cp, sp], [-sp, cp]])
                squeeze = np.diag([np.cos(np.deg2rad(tilt)), 1.0])
                M = R.T @ squeeze @ R
                t = np.array([c, c]) - M @ np.array([c, c])
                yield np.hstack([M, t[:, None]]).astype(np.float32)

    def build(self, template):
        gray = to_gray(template)
        kp, desc = self.orb.detectAndCompute(gray, None)
        if desc is None or len(kp) < 50:
            return False
        points = [np.float32([k.pt for k in kp])]
        descriptors = [desc]
        # Features from the synthetic views, mapped back to template coords.
        for A in self._tilt_affines():
            warped = cv2.warpAffine(gray, A, (TEMPLATE_SIZE, TEMPLATE_SIZE))
            kp2, d2 = self.orb_aug.detectAndCompute(warped, None)
            if d2 is None or len(kp2) < 20:
                continue
            A_inv = cv2.invertAffineTransform(A)
            p = np.float32([k.pt for k in kp2]) @ A_inv[:, :2].T + A_inv[:, 2]
            points.append(p.astype(np.float32))
            descriptors.append(d2)
        self.template = template
        self.points = np.vstack(points)
        self.descriptors = np.vstack(descriptors)
        return True

    def load(self):
        if not TEMPLATE_FILE.exists():
            return False
        img = cv2.imread(str(TEMPLATE_FILE))
        if img is None or not self.build(img):
            return False
        print(f"Board model loaded from {TEMPLATE_FILE.name} "
              f"({len(self.points)} features, views included)")
        return True

    def save(self):
        cv2.imwrite(str(TEMPLATE_FILE), self.template)
        print(f"Board model saved to {TEMPLATE_FILE.name} "
              f"({len(self.points)} features, views included)")

    def locate(self, gray):
        """Searches for the board in the frame (already equalized gray).

        Returns (4x2 corners, template points, frame points, info): the
        points are the inlier correspondences, ready to seed the optical
        tracking. If the pattern is not recognized, the corners are None
        and info says which check failed (useful on screen to understand
        what is blocking)."""
        kp, desc = self.orb_frame.detectAndCompute(gray, None)
        if desc is None or len(kp) < 20:
            n = 0 if desc is None else len(kp)
            return None, None, None, f"only {n} features in frame"
        # Lowe's ratio test: essential on repetitive textures like squares.
        pairs = self.matcher.knnMatch(self.descriptors, desc, k=2)
        good = [m for m, nn in (p for p in pairs if len(p) == 2)
                if m.distance < RATIO_TEST * nn.distance]
        if len(good) < MIN_MATCH_INLIERS:
            return None, None, None, f"only {len(good)} valid matches"
        src = np.float32([self.points[m.queryIdx] for m in good])
        dst = np.float32([kp[m.trainIdx].pt for m in good])
        H, inliers = cv2.findHomography(src.reshape(-1, 1, 2),
                                        dst.reshape(-1, 1, 2),
                                        cv2.RANSAC, 4.0)
        if H is None or inliers is None or inliers.sum() < MIN_MATCH_INLIERS:
            n = 0 if inliers is None else int(inliers.sum())
            return None, None, None, f"only {n} RANSAC inliers"
        # The inliers must cover a good part of the template: if they are
        # all concentrated in one area (repetitive texture matched wrong),
        # the homography extrapolates wrong corners with fake confidence.
        keep = inliers.ravel() == 1
        src_in, dst_in = src[keep], dst[keep]
        spread = cv2.contourArea(cv2.convexHull(src_in)) / TEMPLATE_SIZE ** 2
        if spread < MIN_INLIER_SPREAD:
            return None, None, None, f"inliers concentrated ({spread:.2f})"
        corners = cv2.perspectiveTransform(
            TEMPLATE_CORNERS.reshape(-1, 1, 2), H).reshape(-1, 2)
        return (corners.astype(np.float32), src_in, dst_in,
                f"{int(keep.sum())} ORB matches")


def track_flow(prev_gray, gray, src_pts, dst_pts):
    """Follows the locked points from the previous frame with Lucas-Kanade
    and re-estimates the template->frame homography from the survivors.

    Each point is verified forward-backward (new frame -> old must come
    back to where it started), so points that slip away are discarded
    instead of dragging the homography. Returns (corners, src, dst) with
    the inliers only, or None if the flow is no longer reliable."""
    p0 = dst_pts.reshape(-1, 1, 2)
    p1, st, _ = cv2.calcOpticalFlowPyrLK(prev_gray, gray, p0, None,
                                         winSize=(21, 21), maxLevel=3)
    p0r, st2, _ = cv2.calcOpticalFlowPyrLK(gray, prev_gray, p1, None,
                                           winSize=(21, 21), maxLevel=3)
    fb = np.linalg.norm((p0 - p0r).reshape(-1, 2), axis=1)
    keep = (st.ravel() == 1) & (st2.ravel() == 1) & (fb < FLOW_FB_MAX)
    if keep.sum() < FLOW_MIN_POINTS:
        return None
    src, dst = src_pts[keep], p1.reshape(-1, 2)[keep]
    H, inl = cv2.findHomography(src.reshape(-1, 1, 2), dst.reshape(-1, 1, 2),
                                cv2.RANSAC, 3.0)
    if H is None or inl is None or inl.sum() < FLOW_MIN_POINTS:
        return None
    good = inl.ravel() == 1
    corners = cv2.perspectiveTransform(
        TEMPLATE_CORNERS.reshape(-1, 1, 2), H).reshape(-1, 2)
    return corners.astype(np.float32), src[good], dst[good]


def rectify_to_template(frame, corners):
    """Projects the board (4 corners in the frame) onto the template plane."""
    H = cv2.getPerspectiveTransform(corners, TEMPLATE_CORNERS)
    return cv2.warpPerspective(frame, H, (TEMPLATE_SIZE, TEMPLATE_SIZE))


# ----------------------------------------------------------------- geometry


def order_corners(pts):
    """Orders 4 points clockwise starting from the top-left one (ordering
    by angle around the centroid: robust to rotation)."""
    center = pts.mean(axis=0)
    angles = np.arctan2(pts[:, 1] - center[1], pts[:, 0] - center[0])
    ordered = pts[np.argsort(angles)]  # clockwise (y points down)
    start = int(np.argmin(ordered.sum(axis=1)))
    return np.roll(ordered, -start, axis=0).astype(np.float32)


def quad_is_sane(corners, frame_shape):
    """Rejects degenerate recognitions: vertices far outside the frame,
    non-convex quadrilateral or negligible area."""
    h, w = frame_shape[:2]
    if not np.all((corners[:, 0] > -0.5 * w) & (corners[:, 0] < 1.5 * w)
                  & (corners[:, 1] > -0.5 * h) & (corners[:, 1] < 1.5 * h)):
        return False
    edges = np.roll(corners, -1, axis=0) - corners
    nxt = np.roll(edges, -1, axis=0)
    cross = edges[:, 0] * nxt[:, 1] - edges[:, 1] * nxt[:, 0]
    if not (np.all(cross > 0) or np.all(cross < 0)):  # convexity
        return False
    return cv2.contourArea(corners.astype(np.float32)) > 2000


# ------------------------------------------------------------------ drawing


def draw_quad(frame, corners, color=COL_CORNER):
    pts_int = corners.astype(int)
    for i in range(4):
        cv2.line(frame, tuple(pts_int[i]), tuple(pts_int[(i + 1) % 4]),
                 COL_EDGE, 2)
    for i in range(4):
        cv2.circle(frame, tuple(pts_int[i]), 8, color, 2)
        cv2.putText(frame, CORNER_NAMES[i],
                    (pts_int[i][0] + 12, pts_int[i][1] - 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)


# --------------------------------------------------------------------- grid

# The grid is not searched for in the frame: in the template plane the
# playing area is a perfect square, so the lattice is its uniform 8x8
# subdivision projected into the frame with the same tracking homography.


def board_homography(corners):
    """Template -> frame homography from the tracking's 4 (smoothed) corners."""
    return cv2.getPerspectiveTransform(TEMPLATE_CORNERS,
                                       corners.astype(np.float32))


def grid_ticks():
    side = TEMPLATE_SIZE - 2 * TEMPLATE_MARGIN
    return TEMPLATE_MARGIN + np.arange(GRID_N + 1) * side / GRID_N


def draw_grid(frame, H):
    """Projects the 9x9 lattice into the frame and draws the grid lines."""
    t = grid_ticks()
    lattice = np.array([[x, y] for y in t for x in t], dtype=np.float32)
    pts = cv2.perspectiveTransform(
        lattice.reshape(-1, 1, 2), H).reshape(GRID_N + 1, GRID_N + 1, 2)
    pts = pts.astype(int)
    for i in range(GRID_N + 1):
        for j in range(GRID_N):
            cv2.line(frame, tuple(pts[i, j]), tuple(pts[i, j + 1]), COL_GRID, 1)
            cv2.line(frame, tuple(pts[j, i]), tuple(pts[j + 1, i]), COL_GRID, 1)


def draw_lock_button(frame, enabled):
    """Clickable button for the automatic position freeze. Returns its
    rectangle (x0, y0, x1, y1) for the mouse hit-test."""
    w = frame.shape[1]
    x0, y0, x1, y1 = w - 160, 10, w - 10, 42
    color = (0, 160, 0) if enabled else (70, 70, 70)
    cv2.rectangle(frame, (x0, y0), (x1, y1), color, -1)
    cv2.rectangle(frame, (x0, y0), (x1, y1), (255, 255, 255), 1)
    cv2.putText(frame, "LOCK: " + ("ON" if enabled else "OFF"),
                (x0 + 10, y0 + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                (255, 255, 255), 2)
    return x0, y0, x1, y1


def draw_clicks(frame, clicks):
    for i, (x, y) in enumerate(clicks):
        cv2.drawMarker(frame, (x, y), COL_CLICK, cv2.MARKER_CROSS, 18, 2)
        cv2.putText(frame, str(i + 1), (x + 10, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, COL_CLICK, 2)


# ------------------------------------------------------------ board tracker


class BoardTracker:
    """The whole tracking pipeline, one call per frame.

    update(frame) runs learning / tracking / position lock, draws the
    tracking overlay (quadrilateral, grid, clicked points, LOCK button)
    on the frame and returns (corners, status): corners is the displayed
    4x2 position of the board, or None while there is nothing reliable.
    Register on_mouse as the window's mouse callback: it collects the 4
    corner clicks that (re)learn the board model and operates the LOCK
    button. Other scripts build on the returned corners."""

    def __init__(self):
        self.board = BoardModel()
        self.board.load()
        self.clicks = []            # clicked points (max 4)
        self.learn_quad = None      # ordered corners during learning
        self.shots = None           # accumulated rectified frames
        self.smooth_corners = None  # smoothed corners (anti-flicker)
        self.hold = 0               # remaining hold frames without lock-on
        self.prev_gray = None       # previous frame for the optical flow
        self.flow_src = None        # template points of the locked matches
        self.flow_dst = None        # their position, followed by the flow
        self.since_reseed = 0       # flow-only frames since last ORB lock-on
        self.locked_corners = None  # frozen position (board still)
        self.stable_count = 0       # consecutive frames of stable tracking
        self.since_check = 0        # frames since last ORB check while locked
        self.move_evidence = []     # off-position detections (candidate move)
        self.last_check = ""        # outcome of the last check (status)
        self.lock_enabled = True    # automatic freeze active (LOCK button)
        self.btn_rect = None        # clickable button area (x0, y0, x1, y1)

    def on_mouse(self, event, x, y, flags=0, param=None):
        if (event == cv2.EVENT_LBUTTONDOWN and self.btn_rect is not None
                and self.btn_rect[0] <= x <= self.btn_rect[2]
                and self.btn_rect[1] <= y <= self.btn_rect[3]):
            self.lock_enabled = not self.lock_enabled
            if not self.lock_enabled and self.locked_corners is not None:
                # Immediate release: continuous tracking resumes.
                self.locked_corners = None
                self.stable_count = 0
                self.move_evidence.clear()
            return
        if self.learn_quad is not None:      # learning in progress: ignore
            return
        if event == cv2.EVENT_LBUTTONDOWN and len(self.clicks) < 4:
            self.clicks.append((x, y))
        elif event == cv2.EVENT_RBUTTONDOWN and self.clicks:
            # Remove the clicked point (if the right-click lands nearby).
            dist = [np.hypot(px - x, py - y) for px, py in self.clicks]
            nearest = int(np.argmin(dist))
            if dist[nearest] <= 20:
                self.clicks.pop(nearest)

    def _reset_tracking(self):
        self.smooth_corners, self.hold = None, 0
        self.prev_gray, self.flow_src, self.flow_dst = None, None, None
        self.since_reseed = 0
        self.locked_corners, self.stable_count, self.since_check = None, 0, 0
        self.move_evidence.clear()
        self.last_check = ""

    def update(self, frame):
        """One frame of tracking. Returns (corners, status)."""
        board = self.board
        display = None

        # 4 points clicked -> start learning (overwrites the model).
        if self.learn_quad is None and len(self.clicks) == 4:
            self.learn_quad = order_corners(
                np.array(self.clicks, dtype=np.float32))
            self.shots = []

        if self.learn_quad is not None:
            self.shots.append(rectify_to_template(frame, self.learn_quad))
            status = (f"learning {len(self.shots)}/{LEARN_FRAMES}: "
                      "keep everything still")
            draw_quad(frame, self.learn_quad, color=COL_CLICK)
            if len(self.shots) >= LEARN_FRAMES:
                template = np.median(np.stack(self.shots),
                                     axis=0).astype(np.uint8)
                if board.build(template):
                    board.save()
                else:
                    print("Learning failed: not enough texture in the area, "
                          "try again by clicking 4 new corners.")
                self.learn_quad, self.shots = None, None
                self.clicks.clear()
                self._reset_tracking()

        elif board.ready() and self.locked_corners is not None:
            # -------- frozen position: no continuous re-estimation --------
            status = "position locked"
            self.since_check += 1
            # At rest, check every LOCK_CHECK_EVERY frames; as soon as
            # there is a hint of movement, switch to burst checks to
            # decide quickly.
            interval = (LOCK_CHECK_BURST if self.move_evidence
                        else LOCK_CHECK_EVERY)
            if self.since_check >= interval:
                self.since_check = 0
                c_orb, _, _, info = board.locate(to_gray(frame))
                if c_orb is not None and quad_is_sane(c_orb, frame.shape):
                    disp = np.linalg.norm(c_orb - self.locked_corners,
                                          axis=1).mean()
                    if disp < UNLOCK_DISP:
                        self.move_evidence.clear()  # seen in place: all good
                        self.last_check = f"in place ({disp:.0f}px)"
                    else:
                        self.move_evidence.append(c_orb)
                        self.last_check = f"off position ({disp:.0f}px)"
                else:
                    # Failed detection (hand covering it?): counts neither
                    # for nor against the move.
                    self.last_check = f"not found ({info})"
            if len(self.move_evidence) >= UNLOCK_CONSECUTIVE:
                recent = np.stack(self.move_evidence[-UNLOCK_CONSECUTIVE:])
                spread = np.linalg.norm(recent - recent.mean(axis=0),
                                        axis=2).mean()
                if spread >= UNLOCK_AGREE_TOL:
                    # Erratic detections (hands on the pieces): drop the
                    # oldest and keep waiting for consistent confirmations.
                    self.move_evidence.pop(0)
                else:
                    # Agreeing detections in a new position: the board
                    # really moved.
                    new_pos = recent.mean(axis=0).astype(np.float32)
                    disp = np.linalg.norm(new_pos - self.locked_corners,
                                          axis=1).mean()
                    self.move_evidence.clear()
                    if disp < RELOCK_DIRECT_DISP:
                        # Small settling: refreeze directly at the new
                        # position, without unlocking (no flicker).
                        self.locked_corners = new_pos
                        self.smooth_corners = new_pos
                        self.last_check = f"realigned (+{disp:.0f}px)"
                    else:
                        # Big move: full tracking restarts.
                        self.smooth_corners = new_pos
                        self.locked_corners = None
                        self.stable_count = 0
                        self.prev_gray = None
                        self.flow_src, self.flow_dst = None, None
                        status = "board moved: re-acquiring"
            if self.locked_corners is not None:
                if self.last_check:
                    status += f" | check: {self.last_check}"
                if self.move_evidence:
                    status += (f" | possible move "
                               f"{len(self.move_evidence)}"
                               f"/{UNLOCK_CONSECUTIVE}")
            display = (self.locked_corners
                       if self.locked_corners is not None
                       else self.smooth_corners)
            draw_grid(frame, board_homography(display))
            draw_quad(frame, display)
            if self.clicks:
                status += f" | new corners: {len(self.clicks)}/4"

        elif board.ready():
            gray = to_gray(frame)
            corners, via = None, ""
            # 1) Optical flow from the previous frame: cheap and robust to
            #    blur and marginal frames, as long as the points survive.
            if self.prev_gray is not None and self.flow_dst is not None:
                flowed = track_flow(self.prev_gray, gray,
                                    self.flow_src, self.flow_dst)
                if flowed is not None:
                    corners, self.flow_src, self.flow_dst = flowed
                    via = f"flow, {len(self.flow_dst)} points"
                else:
                    self.flow_src, self.flow_dst = None, None
            # 2) Global ORB matching: initial acquisition, recovery when
            #    the flow dies and periodic anti-drift re-acquisition.
            self.since_reseed += 1
            if corners is None or self.since_reseed >= RESEED_EVERY:
                c_orb, src_in, dst_in, info = board.locate(gray)
                if c_orb is not None:
                    corners, via = c_orb, info
                    self.flow_src, self.flow_dst = src_in, dst_in
                    self.since_reseed = 0
                elif corners is None:
                    via = info
            self.prev_gray = gray
            if corners is not None and quad_is_sane(corners, frame.shape):
                # Exponential smoothing: absorbs the estimate's jitter
                # frame by frame without introducing perceivable lag.
                prev_smooth = self.smooth_corners
                if self.smooth_corners is None:
                    self.smooth_corners = corners
                else:
                    self.smooth_corners = (
                        SMOOTH_ALPHA * corners
                        + (1 - SMOOTH_ALPHA) * self.smooth_corners)
                self.hold = HOLD_FRAMES
                # Stability: if the smoothed position is nearly still for
                # enough consecutive frames, freeze it (re-estimation ends).
                if (prev_smooth is not None
                        and np.linalg.norm(self.smooth_corners - prev_smooth,
                                           axis=1).mean() < LOCK_STABLE_TOL):
                    self.stable_count += 1
                else:
                    self.stable_count = 0
                if (self.lock_enabled
                        and self.stable_count >= LOCK_STABLE_FRAMES):
                    self.locked_corners = self.smooth_corners.copy()
                    self.stable_count, self.since_check = 0, 0
                    self.move_evidence.clear()
                    self.last_check = ""
                    # The flow is no longer needed: while locked, only the
                    # periodic ORB check runs.
                    self.prev_gray = None
                    self.flow_src, self.flow_dst = None, None
                    status = "position locked (board still)"
                elif self.lock_enabled:
                    status = (f"board acquired ({via}) | stable "
                              f"{self.stable_count}/{LOCK_STABLE_FRAMES}")
                else:
                    status = f"board acquired ({via})"
            elif self.hold > 0 and self.smooth_corners is not None:
                # Lock-on dropped for a moment: keep the last position
                # instead of making the quadrilateral blink.
                self.hold -= 1
                self.stable_count = 0
                if corners is not None:
                    # There was a lock-on but the quadrilateral is
                    # degenerate: also drop the flow points, they are
                    # dragging the homography.
                    self.flow_src, self.flow_dst = None, None
                status = "lock-on lost: holding last position"
            else:
                self.smooth_corners = None
                self.flow_src, self.flow_dst = None, None
                self.stable_count = 0
                status = f"board not found ({via})"
            display = (self.locked_corners
                       if self.locked_corners is not None
                       else self.smooth_corners)
            if display is not None:
                # Homography from the current corners: grid and
                # quadrilateral consistent, without flicker.
                draw_grid(frame, board_homography(display))
                draw_quad(frame, display)
            if self.clicks:
                status += f" | new corners: {len(self.clicks)}/4"

        else:
            status = f"click the 4 corners of the board ({len(self.clicks)}/4)"

        draw_clicks(frame, self.clicks)
        self.btn_rect = draw_lock_button(frame, self.lock_enabled)
        return display, status


# ---------------------------------------------------------------- main loop


def main():
    cap = open_camera(sys.argv[1] if len(sys.argv) > 1 else None)
    tracker = BoardTracker()

    cv2.namedWindow(WIN)
    cv2.setMouseCallback(WIN, tracker.on_mouse)

    while True:
        frame = cap.read()
        if frame is None:
            if (cv2.waitKey(30) & 0xFF) == ord("q"):
                break
            continue

        _, status = tracker.update(frame)
        cv2.putText(frame, status, (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.imshow(WIN, frame)

        if (cv2.waitKey(1) & 0xFF) == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
