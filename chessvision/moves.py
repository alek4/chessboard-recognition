"""
Reading a move from the image diff alone: which legal move explains the
squares that changed, allowing for the overhang of tall pieces seen from the
side. No image is touched here, only per-square scores.
"""
import chess
import numpy as np

# Side-view overhang: seen from a low camera a piece covers its own
# square AND spills onto the next one away from the camera, so a single
# move lights up extra squares (and can mimic a shorter legal move). At
# a steep enough angle this happens even for short pieces (pawns) on
# whichever board axis ends up most foreshortened -- e.g. adjacent
# FILES if the armies face each other left/right in the rectified
# view, since a small pixel-level misalignment there is a much bigger
# fraction of that axis's (visually compressed) square. Three defenses,
# all fading out by themselves for an overhead camera:
#  - each square is scored on a window shifted away from the camera, so
#    the spill of the camera-ward neighbour falls outside it;
#  - squares lying right behind a piece of the tracked position (its
#    "spill shadow") have their evidence discounted;
#  - a move is committed only when no unrelated reading is nearly as
#    strong, otherwise the script waits for a cleaner look (or Y
#    commits the best guess by hand).
SHADOW_FACTOR = 0.35     # score multiplier for spill-shadow squares
SHADOW_MIN_SHIFT = 3.0   # window shift (px) that activates the shadows
MARGIN = 1.3             # best reading must beat disjoint rivals by this
OVERHANG_MIN_OWN = 0.3   # min own-square signal (x change_thresh) before
                         # its overhang neighbour is allowed to vouch for
                         # it -- a square with NO signal of its own (pure
                         # noise, nothing happened there) must not be
                         # validated by an unrelated neighbour's noise;
                         # only a real but low-contrast change (same-
                         # colour piece on same-colour square) gets
                         # rescued this way.
EDGE_MARGIN = 2.0        # required ratio, in find_move()'s near/far edge
                         # probe, before trusting which of two same-line
                         # candidates is the real occupation versus the
                         # other's spill -- this auto-commits a move, so
                         # a marginal asymmetry must still fall back to
                         # asking (Y) rather than guess.


def move_squares(board, move):
    """All chess squares whose appearance a move changes: from and to,
    plus the rook squares when castling and the captured pawn's square
    for en passant."""
    sqs = {move.from_square, move.to_square}
    if board.is_castling(move):
        rank = chess.square_rank(move.from_square)
        if board.is_kingside_castling(move):
            sqs |= {chess.square(7, rank), chess.square(5, rank)}
        else:
            sqs |= {chess.square(0, rank), chess.square(3, rank)}
    if board.is_en_passant(move):
        sqs.add(chess.square(chess.square_file(move.to_square),
                             chess.square_rank(move.from_square)))
    return sqs


def shadow_squares(game, sqmap, shift):
    """Squares in the 'spill shadow' of the tracked position: empty, but
    right behind an occupied square (away from the camera), where that
    piece's head shows up in the rectified view. Maps each such square
    to the occupied square casting the shadow onto it (rather than a
    flat set), so find_move() can tell a shadow apart from a piece's OWN
    one-square advance into it -- an ordinary pawn push landing exactly
    where its own departure square's overhang was already falling. Only
    a shadow cast by SOME OTHER, uninvolved piece should be discounted:
    that is the "pawn two-step mistaken for the one-step onto the
    square its own head just vacated" case this exists for."""
    mag = float(np.linalg.norm(shift))
    if mag < SHADOW_MIN_SHIFT:
        return {}
    ux, uy = shift / mag
    dr, dc = int(round(uy)), int(round(ux))
    if (dr, dc) == (0, 0):
        return {}
    out = {}
    for (r, c), sq in sqmap.items():
        if game.piece_at(sq) is None:
            continue
        rr, cc = r + dr, c + dc
        if 0 <= rr < 8 and 0 <= cc < 8:
            behind = sqmap[rr, cc]
            if game.piece_at(behind) is None:
                out[behind] = sq
    return out


def spill_direction(sqmap, shift):
    """(dfile, drank): which way, in chess squares, a tall piece's overhang
    falls in the rectified view (away from the camera); None for an
    overhead camera. read_move() uses it to tell a king's own spill from a
    second changed square."""
    mag = float(np.linalg.norm(shift))
    if mag < SHADOW_MIN_SHIFT:
        return None
    ux, uy = shift / mag
    dr, dc = int(round(uy)), int(round(ux))
    if (dr, dc) == (0, 0):
        return None
    a, b = sqmap[3, 3], sqmap[3 + dr, 3 + dc]
    return (b % 8 - a % 8, b // 8 - a // 8)


def overhang_neighbor(sqmap, shift):
    """Maps every template square to the one square further from the
    camera (regardless of current occupancy) -- unlike shadow_squares(),
    which only looks at pieces already on the board, this is needed to
    recover a piece the same colour as the square it just landed on. A
    dark piece on a dark square barely changes that square's own reading,
    but the checkerboard guarantees the square its overhang spills onto
    is the OPPOSITE colour, so the change shows up there loud and clear
    instead. find_move() folds that neighbour's evidence back onto the
    square it came from so the real (low-contrast) destination is not
    missed in favour of its own spill."""
    mag = float(np.linalg.norm(shift))
    if mag < SHADOW_MIN_SHIFT:
        return {}
    ux, uy = shift / mag
    dr, dc = int(round(uy)), int(round(ux))
    if (dr, dc) == (0, 0):
        return {}
    out = {}
    for (r, c), sq in sqmap.items():
        rr, cc = r + dr, c + dc
        if 0 <= rr < 8 and 0 <= cc < 8:
            out[sq] = sqmap[rr, cc]
    return out


def resolve_edge_ambiguity(move, m2, sqs, sq2, sq_score, overhang, edge_probe):
    """Tries to settle a same-origin, same-line ambiguity (a pawn's
    one-step vs two-step, or a slider stopping short vs continuing) by
    checking WHERE inside each disputed square its reading actually
    sits, rather than just its overall score: a genuine occupation
    lights up fairly evenly across its square, while a neighbour's
    spill concentrates on the edge facing whichever square is really
    occupied. `sq_score` already holds each square's reading on the
    edge shifted AWAY from the camera (see sample_boxes()); for the two
    disputed squares, `edge_probe(sq, -1)` additionally reads the edge
    facing back toward the OTHER disputed square. A ratio near 1
    between the two means uniform, i.e. real; a low ratio means the
    reading is one-sided, i.e. spill.

    Returns (winning_move, its_score) if exactly one side reads clearly
    uniform while the other reads clearly one-sided, by EDGE_MARGIN;
    None otherwise -- including when the pair isn't on the camera's
    real overhang axis at all, in which case there is no optical story
    connecting the two squares to test in the first place, and the
    caller falls back to asking (Y)."""
    if edge_probe is None or len(sqs) != 2 or len(sq2) != 2:
        return None
    if move.from_square != m2.from_square:
        return None
    o = move.from_square
    t1, = sqs - {o}
    t2, = sq2 - {o}
    if overhang.get(o) == t1 and overhang.get(t1) == t2:
        near, near_move = t1, move
        far, far_move = t2, m2
    elif overhang.get(o) == t2 and overhang.get(t2) == t1:
        near, near_move = t2, m2
        far, far_move = t1, move
    else:
        return None
    near_away, far_away = sq_score[near], sq_score[far]
    near_ratio = near_away / max(edge_probe(near, -1), 1e-6)
    far_ratio = far_away / max(edge_probe(far, -1), 1e-6)
    if near_ratio > EDGE_MARGIN * far_ratio:
        return near_move, near_away
    if far_ratio > EDGE_MARGIN * near_ratio:
        return far_move, far_away
    return None


def find_move(board, sq_score, thresh, shadows=None, overhang=None,
              edge_probe=None, excluded=frozenset()):
    """The legal move that best explains the changed squares: ALL of its
    squares must have changed above the threshold (min-score: a move
    gets no credit for one huge square, every square must move), with
    spill-shadow squares discounted -- UNLESS the shadow is cast by the
    very square this candidate moves away from, i.e. the candidate is
    simply advancing into where its own overhang already fell (an
    ordinary one-square move in the lean direction). That is a real
    occupation, not a false reading borrowed from an uninvolved piece,
    so it must not be held to the discounted (higher) bar. A square that
    barely changed on its own (a piece the same colour as its square)
    gets credit anyway if its own overhang neighbour -- guaranteed the
    OPPOSITE colour by the checkerboard, hence high-contrast -- reads
    strongly and is otherwise unoccupied; see overhang_neighbor(). That
    rescue only kicks in once the square ALREADY shows some signal of
    its own (OVERHANG_MIN_OWN): a square with nothing happening on it at
    all must not be validated purely by an unrelated neighbour's noise,
    or any of dozens of legal moves checked each frame could borrow
    stray noise into a phantom candidate. Among
    the fitting moves, the one explaining MORE squares wins first --
    castling would otherwise lose to its own rook move, whose two
    squares changed just as much -- then the higher min-score. A
    runner-up nearly as strong means the diff supports two genuinely
    different readings and it is better to wait than to guess -- UNLESS
    the runner-up's squares are entirely a subset of the winner's (the
    castling/rook-move case above, already settled by square count, not
    a real rival). Sharing just the origin does not exempt a runner-up:
    a pawn's one-step and two-step both touch it but land on two
    different squares, and that IS the ambiguity this guard exists to
    catch.

    Returns (move, score, why, guess): move is None whenever the read
    isn't trustworthy enough to auto-commit (no candidate, or an
    ambiguous one), but `guess` still carries the best-scoring
    candidate whenever there is one, so the caller can offer it as a
    manual "commit anyway" option (Y) instead of being stuck waiting
    for a cleaner read that may never come at this camera angle.

    Moves reaching one of the `excluded` positions (board_fen(), undone by
    hand) are not proposed: the same picture would only read them again."""
    shadows = shadows or {}
    overhang = overhang or {}
    cands = []
    for m in board.legal_moves:
        if m.promotion and m.promotion != chess.QUEEN:
            continue  # same footprint as the queen promotion
        if excluded:
            board.push(m)
            undone = board.board_fen() in excluded
            board.pop()
            if undone:
                continue
        sqs = move_squares(board, m)
        discounted = []
        for sq in sqs:
            ev = sq_score[sq]
            nb = overhang.get(sq)
            if (nb is not None and ev >= OVERHANG_MIN_OWN * thresh
                    and board.piece_at(nb) is None):
                ev = max(ev, sq_score[nb])
            factor = (SHADOW_FACTOR
                     if shadows.get(sq) not in (None, m.from_square) else 1.0)
            discounted.append(ev * factor)
        score = min(discounted)
        if score >= thresh:
            # Total evidence breaks min-score ties between moves that
            # share their weakest square (e.g. the same from-square).
            cands.append((len(sqs), score, sum(discounted), m, sqs))
    if not cands:
        return None, 0.0, "no legal move fits the changed squares", None
    cands.sort(key=lambda t: (t[0], t[1], t[2]), reverse=True)
    _, score, _, move, sqs = cands[0]
    for _, s2, _, m2, sq2 in cands[1:]:
        # A rival counts unless its squares are a subset of the winner's
        # (castling's rook-move submove, already outscored by len(sqs)
        # above -- not a real alternative). Sharing squares otherwise is
        # NOT enough to wave a rival through: a pawn's one-step and
        # two-step both touch its origin, but land on two genuinely
        # different squares -- the classic case this guard exists for.
        if not (sq2 <= sqs) and score < MARGIN * s2:
            # A same-origin, same-line pair (a pawn's one-step vs
            # two-step, or a slider stopping short vs continuing on) is
            # undecidable from each square's OVERALL mean-|diff| score
            # alone: EITHER square being the real destination casts a
            # plausible overhang onto the other -- the far square as the
            # near square's own arrival spill (see overhang_neighbor()),
            # or the near square as the far square's departure-from-
            # origin spill (see shadow_squares()). resolve_edge_ambiguity()
            # digs one level deeper, checking WHERE inside each square
            # the reading sits rather than just its total, which CAN
            # tell them apart when the asymmetry is clear; it still
            # returns None (stays ambiguous, waits for Y) when the pair
            # isn't on the camera's real overhang axis, or the two
            # readings aren't decisively one-sided vs. uniform.
            resolved = resolve_edge_ambiguity(move, m2, sqs, sq2, sq_score,
                                              overhang, edge_probe)
            if resolved is not None:
                winner, wscore = resolved
                return winner, wscore, "", winner
            return None, score, (f"ambiguous: {board.san(move)} vs "
                                 f"{board.san(m2)}"), move
    return move, score, "", move
