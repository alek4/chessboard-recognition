"""One reading of PieceVerifier, as text: everything it considered, and why
it registered a move or did not."""
import time

import chess

from .move_scoring import (MAX_LOOKS, MIN_HITS, after_moves, fit_detail,
                           move_cost, san_seq)


def report(ver, game, sqmap, ev, d):
    """The reading `d` (a move_scoring.Decision) of verifier `ver`, as text."""
    nm = chess.square_name
    L = []
    pass_name = (ver.passes.split(",")[ver.last_pass - 1]
                 if ver.last_pass else "merged")
    L.append(f"=== VISION READ  change #{ver._generation}, look "
             f"{ver.gen_looks}/{MAX_LOOKS} (total {ver.looks}), "
             f"{time.time() - ver._gen_t0:.1f}s since the board changed"
             f"  [last look {ver.last_dt:.2f}s, "
             f"{'crop' if ver.last_window else 'board'} {pass_name}]")
    L.append(f"game   : {game.fen()}  ({'white' if game.turn else 'black'} to move)")
    L.append("diff   : red squares = "
             + (", ".join(sorted(nm(s) for s in ev.hot))
                or "none (or too many: the diff is not used)"))
    if ev.soft_hot:
        L.append("         clear but discounted as spill shadow = "
                 + ", ".join(sorted(nm(s) for s in ev.soft_hot)))
    # what the model sees against what the game expects
    agree, lines, unseen = 0, [], []
    for rc, sq in sqmap.items():
        v = ver.votes.get(rc)
        tot = sum(v.values()) if v else 0
        piece = game.piece_at(sq)
        sym = piece.symbol() if piece else "-"
        if tot == 0:
            if piece:
                unseen.append(nm(sq))
            continue
        vs = f"w{v['w']} b{v['b']}"
        if tot < MIN_HITS:
            lines.append(f"  {nm(sq):3} votes {vs:7} game {sym}: seen only once, not trusted")
        elif piece is None:
            lines.append(f"  {nm(sq):3} votes {vs:7} game {sym}: EXTRA, a piece where the game has none")
        else:
            mine, other = ("w", "b") if piece.color else ("b", "w")
            if v[mine] >= v[other]:
                agree += 1
            else:
                lines.append(f"  {nm(sq):3} votes {vs:7} game {sym}: WRONG COLOUR")
    if ev.fresh:
        L.append("fresh  : the model began to see a piece on "
                 + ", ".join(nm(sq) for sq in sorted(ev.fresh))
                 + " after the change (credible arrivals even where the diff is silent)")
    L.append(f"model  : {agree} squares agree with the game"
             + ("; the others:" if lines else ""))
    L += lines
    L.append("         never seen (recall misses, weak evidence): "
             + (" ".join(unseen) or "-"))
    # the hypotheses
    L.append("hypotheses (best first; score = vision + diff - plies):")
    seen_pos, n = set(), 0
    for score, bad, plies, pos in d.ranked:
        if pos in seen_pos:
            continue
        seen_pos.add(pos)
        n += 1
        _, p = fit_detail(after_moves(game, plies), ev)
        real = [m for m in plies if m]
        cost = move_cost(len(real), len(plies) > len(real))
        L.append(f"  {n}. {san_seq(game, plies):<16} {score:6.1f} = vision "
                 f"{p['vision']:+.1f}, diff {p['diff']:+.1f}, plies {-cost:+.1f}"
                 f"   contradictions: {bad}")
        if n <= 4:
            L.append(f"       model: {len(p['match'])} pieces agree"
                     f"; unseen {len(p['miss'])}"
                     + (f"; WRONG colour {[nm(x) for x in p['wrong']]}" if p["wrong"] else "")
                     + (f"; EXTRA {[nm(x) for x in p['extra']]}" if p["extra"] else "")
                     + (f"; still seen on a vacated square "
                        f"{[(nm(a), b) for a, b in p['still']]}" if p["still"] else ""))
            if plies:
                L.append(f"       touches {[nm(x) for x in p['touched']]}: "
                         f"flagged {[nm(x) for x in p['hit']]}"
                         + (f", seen but discounted as shadow {[nm(x) for x in p['soft']]}"
                            if p.get("soft") else "") +
                         f", not flagged {[nm(x) for x in p['touched_unflagged']]}"
                         f", flagged but untouched {[nm(x) for x in p['unexplained']]}")
        if n == 8:
            break
    # the decision
    best_plies = d.ranked[0][2]
    L.append(f"lead   : {d.ranked[0][0] - d.rival_score:.1f} over "
             f"'{san_seq(game, d.rival)}' ({d.rival_score:.1f}); needs {d.need:.1f}"
             + ("  [clean-win rule: it contradicts nothing, 'no move' does]"
                if d.clean else ""))
    if best_plies:
        L.append(f"checks : arrival seen by the model: {'yes' if d.supported else 'NO'}"
                 f" | touches the flagged squares: {'yes' if d.hot_ok else 'NO'}"
                 + ("  [accepted without it: the diff flags exactly the squares this "
                    "move touches]" if d.diff_certain and not d.supported else ""))
    L.append(f"looks  : {'spent' if d.exhausted else 'not spent'} | a best guess is "
             f"{'allowed' if ver._weak_ok else 'already used'} for this change")
    if d.take:
        verdict = ("REGISTER " + san_seq(game, d.take)
                   + ("" if d.take == best_plies else
                      f"  (fallback: the best hypothesis '{san_seq(game, best_plies)}' "
                      "was not usable as it is)"))
    elif d.undecided:
        verdict = "WAIT: not clear yet, taking more looks"
    elif best_plies:
        verdict = (f"NOTHING registered: '{san_seq(game, best_plies)}' is not "
                   "good enough (lead, arrival or flagged squares)")
    else:
        verdict = "no move"
    L.append(f"=> {verdict}")
    return "\n".join(L)
