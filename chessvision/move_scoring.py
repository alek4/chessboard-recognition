"""
Which legal moves explain what LocateAnything saw and what the image diff
flagged: the scoring of a hypothesis, the search over 1 to 3 moves, and the
decision to register, wait or give up. Pure functions of an Evidence: no
image, no process, no state, so every rule here can be tested from numbers.
"""
from dataclasses import dataclass, field

import chess

H_HIT = 1.0           # reward: a square the hypothesis touches did change in the image
H_EXTRA = 1.5         # penalty: it touches a square that did NOT change (the diff is reliable about "nothing changed there")
H_UNEXPLAINED = 0.4   # penalty: a square changed that it does not touch
H_SOFT_HIT = 0.5      # reward: a touched square the diff saw clearly but the spill-shadow discount hid (see app.py)
H_OCC_UNEXPLAINED = 1.0  # penalty: a square holding a piece changed, outside every spill zone of the move
SPILL_REACH = 2       # squares a tall piece's overhang covers, along the lean direction
WEAK_MIN = 0.5        # a best guess below this lead is a coin flip: not registered
CLEAN_MARGIN = 1.0    # lead enough when the hypothesis contradicts nothing and "no move" does
CLEAN_MARGIN_2 = 2.0  # ... for several moves
MOVE_MARGIN_2 = 3.0   # lead needed to commit TWO moves at once
VOTE_FULL = 4         # votes at which a square's evidence counts in full (2 votes count half)
PASS_COST = 1.0       # cost of "the side to move is out of sync": its move was never seen
PLY_COSTS = (0.3, 1.0, 1.5)   # cost of the 1st, 2nd, 3rd real move of a hypothesis:
                              # one move per change is the norm, catching up is the exception
W_SOFT = 0.5          # weight of a single sighting (below MIN_HITS) -- weak, but not nothing
MAX_DISC = 8          # largest disagreement (squares) a 3-move search is run on
MAX_LOOKS = 6         # looks on one position before giving up on a clear reading
MIN_LOOKS = 2         # looks on the new position before a move is read from it
MOVE_MARGIN = 2.0     # score lead of the best hypothesis over the runner-up
W_WRONG = 3.0         # penalty: a piece where the hypothesis has none / the other colour
W_STILL = 1.5         # penalty per sighting (max 2) of a piece the hypothesis moves away
W_MISS = 0.5          # penalty: the hypothesis has a piece the model did not see
MIN_HITS = 2          # passes that must report a piece before it can raise an alarm


@dataclass(frozen=True)
class Evidence:
    """All that is known about one change of the board, in chess squares."""
    before: dict                          # {square: piece} in the game now
    obs: dict = field(default_factory=dict)    # {square: votes}, MIN_HITS looks or more
    soft: dict = field(default_factory=dict)   # {square: votes}, any sighting
    hot: frozenset = frozenset()          # squares the diff flagged
    soft_hot: frozenset = frozenset()     # seen clearly, hidden by the shadow discount
    fresh: frozenset = frozenset()        # squares first seen AFTER the change
    strong: frozenset = frozenset()       # flagged far above the threshold
    spill: tuple | None = None            # (dfile, drank) a tall piece's overhang falls


@dataclass
class Decision:
    """What one reading concluded (see decide())."""
    ranked: list
    margin: float
    need: float
    rival: tuple
    rival_score: float
    clean: bool
    supported: bool
    hot_ok: bool
    diff_certain: bool
    waiting_rook: bool
    exhausted: bool
    undecided: bool
    take: tuple

    @property
    def best(self):
        return self.ranked[0][2]


def move_cost(n_real, passed=False):
    """What a hypothesis pays for its moves (and for correcting the turn)."""
    return sum(PLY_COSTS[:n_real]) + (PASS_COST if passed else 0.0)


def neighbours(sq):
    """The squares next to `sq` (king distance 1)."""
    return _NEIGHBOURS[sq]


_NEIGHBOURS = [frozenset(chess.SquareSet(a)) for a in chess.BB_KING_ATTACKS]


def spill_zone(touched, spill):
    """Squares where a moved piece's own overhang may light up the diff: its
    squares, and SPILL_REACH squares further along the lean direction `spill`
    ((dfile, drank) in chess squares). Without a direction every neighbour
    counts, as before. A tall king leaving f5 and landing on f6 lights g5,
    h5, g6 and h6 as well -- a move that lands on g6 does not explain f6."""
    zone = set(touched)
    if not spill or spill == (0, 0):
        for t in touched:
            zone |= neighbours(t)
        return zone
    for t in touched:
        f, r = t % 8, t // 8
        for k in range(1, SPILL_REACH + 1):
            ff, rr = f + spill[0] * k, r + spill[1] * k
            if 0 <= ff < 8 and 0 <= rr < 8:
                zone.add(rr * 8 + ff)
    return zone


def diff_terms(before, pieces, touched, hot_sq, soft_hot, spill):
    """What the image diff says about a hypothesis: (score, parts). `soft_hot`
    are squares the diff saw clearly (raw score over the threshold) but that
    were discounted as the spill shadow of a neighbouring piece: an empty
    square right behind a piece is exactly where a pawn or bishop lands, and
    the discount hid e2-e4, Bf1-d3 and Bb4-e7 from the diff. They are not
    flagged, but a move landing there is no longer penalised for it."""
    soft_only = (touched & soft_hot) - hot_sq
    optional = castle_rook_squares(before, pieces, hot_sq)
    zone = spill_zone(touched, spill)
    hit = touched & hot_sq
    extra = (touched - hot_sq - soft_only) - optional
    unexplained = hot_sq - touched - zone
    score = (H_HIT * len(hit) + H_SOFT_HIT * len(soft_only)
             - H_EXTRA * len(extra)
             - sum(H_OCC_UNEXPLAINED if sq in before else H_UNEXPLAINED
                   for sq in unexplained))
    return score, dict(hit=sorted(hit), soft=sorted(soft_only),
                       touched_unflagged=sorted(extra),
                       unexplained=sorted(unexplained))


def overhang_zone(hot_sq, touched):
    """Where a piece that moved may show a change of the picture other than
    on its own squares: on the flagged squares themselves, and next to a
    flagged square the move does NOT touch -- that one is the arrival's
    shadow or overhang (Rf1: f1 unflagged, g1 flagged next to it). A flagged
    square the move touches already explains itself and excuses nothing
    (Kd2: e1 flagged is the king's own departure; it does not make a phantom
    on d2 an arrival)."""
    zone = set(hot_sq)
    for sq in hot_sq - touched:
        zone |= neighbours(sq)
    return zone


def castle_rook_squares(before, after, hot_sq):
    """The two rook squares of a castling move whose KING squares are both
    flagged, else the empty set. A king that moves two squares can only be
    castling; the rook is moved in a second gesture, and the picture
    between the two has the king's squares lit and the rook's not yet."""
    kings = {}
    for tag, pieces_ in (("b", before), ("a", after)):
        for sq, p in pieces_.items():
            if p.piece_type == chess.KING:
                kings.setdefault(p.color, {})[tag] = sq
    for color, d in kings.items():
        if "b" in d and "a" in d and d["b"] != d["a"]:
            if abs((d["b"] % 8) - (d["a"] % 8)) == 2 and {d["b"], d["a"]} <= hot_sq:
                touched = {sq for sq in before.keys() | after.keys()
                           if before.get(sq) != after.get(sq)}
                return touched - {d["b"], d["a"]}
    return set()


def compare(game, sqmap, state, votes):
    """Observed occupancy vs the game's position.

    Returns (seen, expected, extra, wrong): `seen` expected pieces were
    observed; `extra` are squares with a piece the game says is empty and
    `wrong` squares whose colour is the opposite -- both only counted once
    MIN_HITS passes agree (colour by majority vote: the passes sometimes
    disagree on a square), in the board's own algebraic names."""
    seen = expected = 0
    extra, wrong = [], []
    for rc, sq in sqmap.items():
        piece = game.piece_at(sq)
        obs = state.get(rc)
        if piece is not None:
            expected += 1
            seen += obs is not None
        v = votes.get(rc)
        if obs is None or v is None or sum(v.values()) < MIN_HITS:
            continue
        if piece is None:
            extra.append(chess.square_name(sq))
        else:
            mine, other = ("w", "b") if piece.color else ("b", "w")
            if v[other] >= MIN_HITS and v[other] > v[mine]:
                wrong.append(chess.square_name(sq))
    return seen, expected, sorted(extra), sorted(wrong)


def after_moves(game, plies):
    """A copy of `game` with `plies` played (Move.null() is a pass)."""
    g = game.copy()
    for m in plies:
        g.push(m)
    return g


def changed(before, after):
    """Squares whose content differs between two piece maps."""
    return {sq for sq in before.keys() | after.keys() if before.get(sq) != after.get(sq)}


def touched_by(game, plies):
    """Squares whose content differs after `plies`."""
    return changed(game.piece_map(), after_moves(game, plies).piece_map())


def san_seq(game, plies):
    if not plies:
        return "no move"
    g, names = game.copy(), []
    for m in plies:
        names.append(g.san(m) if m else "pass")     # Move.null() is falsy
        g.push(m)
    return " ".join(names)


def reverses(plies):
    """A piece sent somewhere and brought straight back (Ng4 ... Nf6):
    a way to make a side 'pass' that leaves no trace, never a real
    explanation."""
    real = [m for m in plies if m]
    return any(b.from_square == a.to_square and b.to_square == a.from_square
               for i, a in enumerate(real) for b in real[i + 1:])


def hot_ok(game, plies, hot):
    """When the image diff flagged squares, the moves read must touch at
    least one of them: a move entirely elsewhere contradicts the
    picture. (Not half of them: shadows, reflections and the overhang
    of the moved piece flag extra squares around a real move -- in
    the logs, 5 or 6 flagged squares for a move that touches 2 -- and
    waiting for those to clear took 10 to 50 seconds.)"""
    return not plies or not hot or bool(touched_by(game, plies) & hot)


def supported(game, plies, soft):
    """Does the model SEE the arrival? Every square the moves change
    and leave occupied must show a piece of the mover's colour in at
    least one look. The image diff alone never registers a move."""
    before = game.piece_map()
    for sq, piece in after_moves(game, plies).piece_map().items():
        if before.get(sq) != piece:
            v = soft.get(sq)
            if v is None:
                return False
            mine, other = ("w", "b") if piece.color else ("b", "w")
            # seen in the mover's colour, or seen without a colour and
            # never in the other one
            if v[mine] < 1 and not (v["?"] >= 1 and v[other] == 0):
                return False
    return True


def fit(position, ev, parts=None):
    """(score, contradictions) of `position` against the evidence. Only
    squares where hypotheses differ move the ranking. Pass a dict as `parts`
    to have the score itemised in it (for the report).

    Two independent sources agree or not: the model's occupancy (what
    stands where) and the image diff (which squares changed). The
    second matters most for what occupancy cannot show -- a capture
    and recapture on one square leaves the same colour there and only
    empties the two origin squares, which the model reports poorly
    but the diff sees clearly."""
    pieces = position.piece_map()
    before, obs, soft = ev.before, ev.obs, ev.soft
    total, diff = 0.0, 0.0
    wrong, extra, match, miss, still = [], [], [], [], []
    touched = changed(before, pieces)

    # The diff is the authority on whether a square CHANGED. A move that
    # puts a piece on a square the picture says did not change (and is
    # not next to one that did) cannot have: the model's piece there --
    # typically a phantom that has been on the board for many looks --
    # must not be credited to the hypothesis, nor be "explained away" by
    # it. (Be7 beat Bxc3 by a phantom on e7, with the diff for Bxc3.)
    # Not what the model began to see AFTER the change (`fresh`): a white
    # pawn on a light square barely changes the picture, and that is the
    # diff's known blind spot -- e2-e4 flagged only e2.
    vis_pieces = pieces
    vis_pieces = pieces
    if ev.hot:
        zone = overhang_zone(ev.hot | ev.soft_hot, touched)
        discredited = {sq for sq in touched
                       if sq in pieces and sq not in zone and sq not in ev.fresh}
        if discredited:
            vis_pieces = {sq: p for sq, p in pieces.items() if sq not in discredited}
    # A piece the model still sees (even once) on a square the
    # hypothesis empties argues against it; the image diff alone must
    # not be able to move a piece the model sees standing there.
    for sq in touched:
        piece = before.get(sq)
        # (a square seen by MIN_HITS looks is already charged as a
        # piece where the hypothesis has none, below: not twice)
        if piece is not None and sq not in pieces and sq not in obs:
            v = soft.get(sq)
            n = min(2, v["w" if piece.color else "b"]) if v is not None else 0
            if n:
                total -= W_STILL * n
                still.append((sq, n))
    diff_parts = {}
    if ev.hot:
        diff, diff_parts = diff_terms(before, pieces, touched, ev.hot,
                                      ev.soft_hot, ev.spill)
        total += diff
    for sq, piece in vis_pieces.items():
        v = obs.get(sq)
        if v is None:
            total -= W_MISS                # recall is partial: a mild penalty
            miss.append(sq)
            continue
        mine, other = ("w", "b") if piece.color else ("b", "w")
        # a square seen by 12 looks is more certain than one seen by 2:
        # without this two hypotheses that each leave one such square
        # wrong tie, whatever the votes say
        w = min(1.0, sum(v.values()) / VOTE_FULL)
        if v[mine] >= v[other]:
            total += 1.0 * w
            match.append(sq)
        else:
            total -= W_WRONG * w           # the other colour is there
            wrong.append(sq)
    for sq in obs:
        if sq not in vis_pieces:
            total -= W_WRONG * min(1.0, sum(obs[sq].values()) / VOTE_FULL)
            extra.append(sq)               # a piece where there should be none
    # A single sighting (fewer than MIN_HITS looks) is weak evidence, but
    # not nothing: a piece seen once where the hypothesis has one (any
    # colour if the model gave none) leans toward it, one seen where it
    # has none leans against (a vacated square is charged above).
    for sq, v in soft.items():
        if sq in obs or (sq in before and sq not in pieces):
            continue
        piece = vis_pieces.get(sq)
        if piece is None:
            total -= W_SOFT
        else:
            maj = max(v, key=v.get)
            total += W_SOFT if maj in ("?", "w" if piece.color else "b") else -W_SOFT
    if parts is not None:
        parts.update(match=match, miss=miss, wrong=wrong, extra=extra, still=still,
                     touched=sorted(touched), hit=sorted(touched & ev.hot),
                     touched_unflagged=sorted(touched - ev.hot),
                     unexplained=sorted(ev.hot - touched),
                     vision=total - diff, diff=diff)
        parts.update(diff_parts)
    return total, len(wrong) + len(extra)


def fit_detail(position, ev):
    """(score, itemised parts) of fit()."""
    parts = {}
    total, _ = fit(position, ev, parts)
    return total, parts


def discrepancy(ev):
    """Squares where the board in front of us disagrees with the game."""
    bad = set(ev.hot)
    for sq, v in ev.obs.items():
        piece = ev.before.get(sq)
        if piece is None:
            bad.add(sq)
        else:
            mine, other = ("w", "b") if piece.color else ("b", "w")
            if v[other] > v[mine]:
                bad.add(sq)
    return bad


# ------------------------------------------------------------------ search


def lead(ranked):
    """(margin, plies, score): the best hypothesis minus its best rival. Not
    rivals: extensions of the best (the same moves plus one more: the extra
    move is judged by its own evidence, ties go to the shorter) and other
    move orders ending in the same position (e4 e5 Nf3 / Nf3 e5 e4)."""
    best_score, _, best_plies, best_pos = ranked[0]
    for score, _, plies, pos in ranked[1:]:
        if pos == best_pos:
            continue
        if not best_plies or plies[:len(best_plies)] != best_plies:
            return best_score - score, plies, score
    return best_score, (), 0.0


def _queen_moves(game):
    """The legal moves, promoting to a queen only: the picture cannot tell
    which piece a pawn became."""
    return [m for m in game.legal_moves if m.promotion in (None, chess.QUEEN)]


def search(game, score_of, disagreeing, excluded=frozenset(), sure=MOVE_MARGIN):
    """Every hypothesis worth ranking, best first: (score, contradictions,
    plies, position). One move first; two only when no single move (or none)
    explains everything clearly (a lead of `sure`); three when the board
    still contradicts the game.

    score_of     position -> (score, contradictions)
    disagreeing  () -> the squares where the board disagrees with the game
    excluded     positions (undone by hand) that are not proposed"""
    game = game.copy()
    skip = chess.Move.null()
    score, bad = score_of(game)
    ranked = [(score, bad, (), game.board_fen())]            # nothing moved

    def expand(depth, plies=(), only=None):
        """Rank all the sequences of exactly `depth` more moves."""
        for m in _queen_moves(game):
            if only is not None and not (m.from_square in only or m.to_square in only):
                continue
            line = plies + (m,)
            if depth == 1 and reverses(line):
                continue
            game.push(m)
            if depth > 1:
                expand(depth - 1, line, only)
            else:
                pos = game.board_fen()
                if pos not in excluded:
                    s, b = score_of(game)
                    real = len([x for x in line if x])
                    ranked.append((s - move_cost(real, len(line) > real), b, line, pos))
            game.pop()

    def expand_all(depth):
        expand(depth)
        # "pass, then...": the side to move was out of sync (its own move was
        # never seen) and the other side has just moved.
        if not game.is_check():
            game.push(skip)
            expand(depth, (skip,))
            game.pop()
        ranked.sort(key=lambda t: -t[0])                     # stable: fewer plies first

    expand_all(1)
    if ranked[0][1] > 0 or lead(ranked)[0] < sure:
        expand_all(2)
    disc = disagreeing() if ranked[0][1] > 0 else ()
    if 0 < len(disc) <= MAX_DISC:           # more than that: noise, not moves
        expand(3, only=disc)
        ranked.sort(key=lambda t: -t[0])
    return ranked


# ---------------------------------------------------------------- decision


def _local_bad(game, plies, ev):
    """Contradictions where the picture changed or the moves land. Those
    elsewhere are a desync that was there before this change (and the diff
    does not flag): they say nothing about THIS move."""
    _, d = fit_detail(after_moves(game, plies), ev)
    focus = set(ev.hot) | set(d["touched"])
    return len([x for x in d["wrong"] + d["extra"] if x in focus])


def _diff_is_certain(game, plies, ev, margin, need, exhausted):
    """May ONE move be registered although the model never saw it land? The
    model may be blind there (pieces merged into column-sized boxes, a square
    behind a tall piece); the diff is then evidence enough in these cases, and
    only if the model contradicts nothing where the picture changed."""
    if not ev.hot or len(plies) != 1 or not plies[0] or _local_bad(game, plies, ev):
        return False
    move, touched = plies[0], touched_by(game, plies)
    # Three or more squares and the diff flagged exactly those (at most one
    # more, a shadow): no light or flicker did that. Castling and en passant,
    # in practice. Two-square moves are not covered: Rg1 and Rf1 flag alike
    # behind a tall piece.
    if (len(touched) >= 3 and touched <= (ev.hot | ev.soft_hot)
            and len(ev.hot - touched) <= 1):
        return True
    if not exhausted:
        return False
    # Out of looks, a capture flagged on both its squares: the victim's square
    # really changed, unlike an empty one.
    if game.is_capture(move) and touched <= ev.hot:
        return True
    # Out of looks, a move that clearly leads and whose squares the diff saw
    # STRONGLY (several times its threshold, which light never reaches).
    if touched <= ev.strong and touched <= ev.hot and margin >= need:
        return True
    # Out of looks, a move the diff saw clearly but for the spill-shadow
    # discount (a white pawn on a light square). The origin must be flagged
    # outright (a piece really left) and the move must lead, so a bare shadow
    # never moves a piece.
    return bool(touched & ev.soft_hot and touched <= (ev.hot | ev.soft_hot)
                and move.from_square in ev.hot and margin >= WEAK_MIN)


def decide(game, ev, ranked, exhausted, weak_ok):
    """Register the best hypothesis, wait for more looks, or nothing."""
    plies = ranked[0][2]
    margin, rival, rival_score = lead(ranked)
    # A clean win: it explains everything the model sees where the picture
    # changed, and "no move" does not. A smaller lead is then enough.
    if ev.hot:
        clean = (bool(plies) and _local_bad(game, plies, ev) == 0
                 and _local_bad(game, (), ev) > 0)
    else:
        clean = bool(plies) and ranked[0][1] == 0 and fit(game, ev)[1] > 0
    # A "pass" is the turn being corrected, not a move: it does not raise
    # the bar.
    several = len([m for m in plies if m]) > 1
    need = MOVE_MARGIN_2 if several else MOVE_MARGIN
    if clean:
        need = min(need, CLEAN_MARGIN_2 if several else CLEAN_MARGIN)
    seen = not plies or supported(game, plies, ev.soft)
    on_hot = hot_ok(game, plies, ev.hot)
    certain = _diff_is_certain(game, plies, ev, margin, need, exhausted)
    usable = (seen or certain) and on_hot
    # Castling is two gestures, king then rook, with the hand leaving in
    # between: when only the king's squares have lit up, wait for the rook
    # rather than read half of it. Registered anyway if the looks run out.
    waiting_rook = (bool(ev.hot) and len(plies) == 1 and bool(plies[0])
                    and game.is_castling(plies[0])
                    and not touched_by(game, plies) <= ev.hot)
    undecided, take = False, ()
    if margin >= need and usable and not (waiting_rook and not exhausted):
        take = plies
    elif not exhausted:
        undecided = True
    elif weak_ok and margin >= WEAK_MIN and usable:
        # Out of looks: take the best hypothesis, once per physical change,
        # if its arrival was seen; with several moves in doubt, the shorter
        # safer one.
        take = plies
        if len(take) > 1:
            take = next((r[2] for r in ranked if len(r[2]) <= 1
                         and supported(game, r[2], ev.soft)
                         and hot_ok(game, r[2], ev.hot)), ())
    if take and take != plies:
        margin = 0.0
    return Decision(ranked=ranked, margin=margin, need=need, rival=rival,
                    rival_score=rival_score, clean=clean, supported=seen,
                    hot_ok=on_hot, diff_certain=certain, waiting_rook=waiting_rook,
                    exhausted=exhausted, undecided=undecided, take=take)
