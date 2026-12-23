"""
Regression tests for the move reading (piece_vision.py) and the diff's
lighting compensation (diff.match_exposure).

Every case here was a real failure seen in a game and traced in
vision_trace.log; the observations are rebuilt from those logs (the votes the
model gave, the squares the image diff flagged), so the model, the camera and
the GUI are not needed. Run from the project folder with the main venv:

    .venv/bin/python -m unittest discover -s tests -v

A test failing means a change to the scoring has brought an old problem back:
read its docstring for what the situation was.
"""
import contextlib
import io
import os
import sys
import tempfile
import unittest
from pathlib import Path

import chess
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from chessvision import move_scoring as ms  # noqa: E402
from chessvision import piece_mapping as pm  # noqa: E402
from chessvision import piece_vision as pv  # noqa: E402

# template (row, col) <-> chess square: any bijection will do for the scoring
SQMAP = {(r, c): chess.square(c, 7 - r) for r in range(8) for c in range(8)}
INV = {sq: rc for rc, sq in SQMAP.items()}
START = chess.STARTING_FEN


def rc(name):
    return INV[chess.parse_square(name)]


def votes_of(board, miss=(), special=None, n=4):
    """What the model reports for `board`: `n` votes per piece, `miss` squares
    never seen, `special` {square: votes} to override or add."""
    votes = {}
    for sq, piece in board.piece_map().items():
        if chess.square_name(sq) in miss:
            continue
        col = "w" if piece.color else "b"
        votes[INV[sq]] = {"w": n * (col == "w"), "b": n * (col == "b"), "?": 0}
    for name, v in (special or {}).items():
        votes[rc(name)] = dict(v)
    return votes


def votes(w=0, b=0, q=0):
    return {"w": w, "b": b, "?": q}


class Reading:
    """One call of PieceVerifier.read_move on a rebuilt observation."""

    def __init__(self, fen, played, flagged, looks=2, turn_out_of_sync=False,
                 weak_ok=True, fresh=(), soft_hot=(), spill=None, strong=(), **kw):
        self.game = chess.Board(fen)
        real = self.game.copy()
        if turn_out_of_sync:
            real.turn = not real.turn
        for san in played:
            real.push_san(san)
        self.v = pv.PieceVerifier(vision=True)
        self.v.ready, self.v.gen_looks, self.v._weak_ok = True, looks, weak_ok
        self.v.votes = votes_of(real, **kw)
        for name in fresh:                    # votes that began AFTER the change
            self.v.born[rc(name)] = self.v._generation
        self.v._ver += 1
        with contextlib.redirect_stdout(io.StringIO()):
            self.plies, self.margin, self.why, self.guess = self.v.read_move(
                self.game, SQMAP, [rc(x) for x in flagged],
                [rc(x) for x in soft_hot], spill,
                [rc(x) for x in strong])

    @property
    def san(self):
        return ms.san_seq(self.game, self.plies) if self.plies else None

    @property
    def state(self):
        return self.v.dbg["state"]

    @property
    def top(self):
        return self.v.dbg["rank"][0][0] if self.v.dbg["rank"] else None


class OrdinaryMoves(unittest.TestCase):
    def test_quiet_move_is_read(self):
        r = Reading(START, ["e4"], ["e2", "e4"])
        self.assertEqual(r.san, "e4")

    def test_nothing_moved(self):
        r = Reading(START, [], [])
        self.assertIsNone(r.plies)

    def test_noise_on_the_diff_is_not_a_move(self):
        """A flagged square (shadow, reflection) with nothing changed on the board."""
        r = Reading(START, [], ["e4"])
        self.assertIsNone(r.plies)
        r = Reading(START, [], ["e4", "e5"])
        self.assertIsNone(r.plies)

    def test_capture(self):
        """Bxc4: the arrival colour flips; the vacated square must not hold the move back."""
        fen = "rnbqkbnr/pp1ppppp/8/8/2p1P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 3"
        self.assertEqual(Reading(fen, ["Bxc4"], ["f1", "c4"]).san, "Bxc4")

    def test_capture_with_a_phantom_on_the_vacated_square(self):
        """A merged box left votes on the bishop's old square: it must not block Bxc4."""
        fen = "rnbqkbnr/pp1ppppp/8/8/2p1P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 3"
        r = Reading(fen, ["Bxc4"], ["f1", "c4"], looks=6,
                    special={"f1": votes(w=8)})
        self.assertEqual(r.san, "Bxc4")

    def test_castling(self):
        fen = "r3k2r/pppppppp/8/8/8/8/PPPPPPPP/R3K2R w KQkq - 0 1"
        self.assertEqual(Reading(fen, ["O-O"], ["e1", "g1", "h1", "f1"]).san, "O-O")


class TooManyFlaggedSquares(unittest.TestCase):
    """The diff flags squares around a real move (shadows, the moved piece's
    overhang): requiring half of them to be touched held moves back for 10 to
    50 seconds. One flagged square touched is enough."""

    def test_d4(self):
        self.assertEqual(Reading(START, ["d4"], ["d2", "d3", "d4", "e2", "c2"]).san, "d4")

    def test_c4(self):
        fen = "rnbqkbnr/ppp2ppp/4p3/3p4/3P4/8/PPP1PPPP/RNBQKBNR w KQkq - 0 3"
        self.assertEqual(Reading(fen, ["c4"], ["c1", "c2", "c4", "g1", "h2"]).san, "c4")

    def test_nf3_six_flagged(self):
        fen = "rnbqkbnr/ppp2ppp/4p3/3p4/2PP4/8/PP2PPPP/RNBQKBNR w KQkq - 0 3"
        r = Reading(fen, ["Nf3"], ["f1", "f2", "f3", "g1", "g3", "h1"])
        self.assertEqual(r.san, "Nf3")

    def test_nf3_early_game_with_poor_vision(self):
        fen = "rnbqkbnr/ppppppp1/8/7p/7P/8/PPPPPPP1/RNBQKBNR w KQkq - 0 2"
        r = Reading(fen, ["Nf3"], ["f3", "g1", "g3"], miss=("b2", "d1"))
        self.assertEqual(r.san, "Nf3")


class Ghosts(unittest.TestCase):
    """Moves that the image diff suggests but nothing else supports."""

    FEN = "r3k2r/pppp1ppp/8/8/8/8/PPPP1PPP/R3K2R b KQkq - 0 1"

    def test_real_king_move(self):
        self.assertEqual(Reading(self.FEN, ["Ke7"], ["e8", "e7"]).san, "Ke7")

    def test_king_move_without_arrival_is_not_registered(self):
        """A change of light flagged e8/e7; the model sees the king still on e8."""
        game = chess.Board(self.FEN)
        v = pv.PieceVerifier(vision=True)
        v.ready, v.gen_looks = True, 6
        v.votes = votes_of(game, special={"e8": votes(b=1)})
        v._ver += 1
        with contextlib.redirect_stdout(io.StringIO()):
            plies, *_ = v.read_move(game, SQMAP, [rc("e8"), rc("e7")])
        self.assertIsNone(plies)

    def test_arrival_never_seen_is_not_registered(self):
        r = Reading(self.FEN, ["Ke7"], ["e8", "e7"], miss=("e7",), looks=6)
        self.assertIsNone(r.plies)

    def test_black_move_claimed_but_diff_flags_elsewhere(self):
        """A move that touches none of the flagged squares contradicts the picture."""
        game = chess.Board(self.FEN)
        v = pv.PieceVerifier(vision=True)
        v.ready, v.gen_looks = True, 6
        v.votes = votes_of(game, special={"d7": votes(b=3)})
        v._ver += 1
        with contextlib.redirect_stdout(io.StringIO()):
            plies, *_ = v.read_move(game, SQMAP, [rc("h2"), rc("h3")])
        self.assertIsNone(plies)

    def test_coin_flip_is_not_registered(self):
        """Only the departure square is flagged: Nf3 and Nh3 are equally likely."""
        game = chess.Board(START)
        real = game.copy()
        real.push_san("Nf3")
        v = pv.PieceVerifier(vision=True)
        v.ready, v.gen_looks = True, 6
        v.votes = votes_of(real, miss=("f3",))
        v._ver += 1
        with contextlib.redirect_stdout(io.StringIO()):
            plies, *_ = v.read_move(game, SQMAP, [rc("g1")])
        self.assertIsNone(plies)


class TurnOutOfSync(unittest.TestCase):
    """A move by the side to move was never seen, and the other side has now
    moved: the answer is a 'pass' plus the move, not an invented round trip
    that leaves the board right and the turn wrong."""

    def test_pass_then_e3(self):
        fen = "rnbqk2r/ppp1bpp1/4pn1p/3p4/2PP3B/2N2N2/PP2PPPP/R2QKB1R b KQkq - 1 6"
        r = Reading(fen, ["e3"], ["e2", "e3"], turn_out_of_sync=True)
        self.assertEqual(r.san, "pass e3")

    def test_pass_then_c4_with_an_old_desync(self):
        """h8, e7, e4 are phantoms that were already there: they say nothing about this move."""
        fen = "r2q1rk1/pppb1ppp/2n2n2/1B1p4/3P1B2/2P1PN2/P4PPP/R2Q1RK1 b - - 4 10"
        r = Reading(fen, ["c4"], ["c3", "c4"], turn_out_of_sync=True,
                    special={"h8": votes(b=6), "e7": votes(b=4), "e4": votes(w=7),
                             "c4": votes(w=5)})
        self.assertEqual(r.san, "pass c4")

    FEN_ROUND_TRIP = "rnbqk2r/ppp1bpp1/4pn1p/3p4/2PP3B/2N2N2/PP2PPPP/R2QKB1R b KQkq - 1 6"

    def test_reversal_detection(self):
        out = chess.Move.from_uci("f6g4")
        back = chess.Move.from_uci("g4f6")
        other = chess.Move.from_uci("g4e5")
        self.assertTrue(ms.reverses((out, chess.Move.from_uci("e2e3"), back)))
        self.assertFalse(ms.reverses((out, other)))

    def test_no_round_trip_hypothesis(self):
        """Ng4 e3 Nf6 (knight out and back, leaving the board right and the
        turn wrong) must never be the answer. With the 'pass' hypothesis
        switched off it is the only cheap way to explain a white-only
        change, so this is where the ban is really exercised."""
        from unittest import mock
        with mock.patch.object(ms, "PASS_COST", 1e6):
            r = Reading(self.FEN_ROUND_TRIP, ["e3"], ["e2", "e3"], turn_out_of_sync=True)
        names = [n for n, _, _ in r.v.dbg["rank"]]
        self.assertFalse(any(n.startswith("Ng4") and n.endswith("Nf6") for n in names), names)

    def test_pass_when_the_black_pieces_are_unseen(self):
        fen = "rn1qk2r/ppp1pppp/8/3p4/8/8/PPPPPPPP/RNBQKBNR b KQkq - 0 3"
        r = Reading(fen, ["e3"], ["e2", "e3"], turn_out_of_sync=True, miss=("e8", "b8"))
        self.assertEqual(r.san, "pass e3")


class MissedMoves(unittest.TestCase):
    def test_three_moves_missed(self):
        r = Reading(START, ["e4", "e5", "Nf3"], ["e2", "e4", "e7", "e5", "g1", "f3"])
        self.assertEqual(len(r.plies), 3)
        board = chess.Board(START)
        for m in r.plies:
            board.push(m)
        expected = chess.Board(START)
        for san in ("e4", "e5", "Nf3"):
            expected.push_san(san)
        self.assertEqual(board.board_fen(), expected.board_fen())

    def test_capture_and_recapture_on_one_square(self):
        """The colour on d5 does not change: only the diff sees the vacated squares."""
        fen = "rnbqkbnr/ppp1pppp/8/3p4/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2"
        r = Reading(fen, ["exd5", "Qxd5"], ["e4", "d5", "d8"])
        self.assertEqual(r.san, "exd5 Qxd5")

    def test_capture_and_recapture_needs_the_diff(self):
        fen = "rnbqkbnr/ppp1pppp/8/3p4/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2"
        self.assertIsNone(Reading(fen, ["exd5", "Qxd5"], []).plies)


class EvidenceWeighting(unittest.TestCase):
    Q = "3qkbnr/2p2p2/2p4p/3p2p1/3P4/1P3Q2/2P2PPP/rNB1KR2 w k - 0 14"

    def test_more_votes_decide_between_two_arrivals(self):
        """Qe3+ against Qe2+ tied at 14.7: e3 had 6 votes, e2 had 2."""
        r = Reading(self.Q, ["Qe3+"], ["e2", "e3", "f3", "g3"], miss=("f3", "h8"),
                    special={"e3": votes(w=6), "e2": votes(w=2)})
        self.assertEqual(r.san, "Qe3+")

    def test_and_the_other_way_round(self):
        r = Reading(self.Q, ["Qe2+"], ["e2", "e3", "f3", "g3"], miss=("f3", "h8"),
                    special={"e2": votes(w=6), "e3": votes(w=2)})
        self.assertEqual(r.san, "Qe2+")

    def test_equal_votes_are_not_guessed(self):
        r = Reading(self.Q, ["Qe3+"], ["e2", "e3", "f3", "g3"], miss=("f3", "h8"),
                    special={"e3": votes(w=4), "e2": votes(w=4)})
        self.assertIsNone(r.plies)


class CaptureWhereTheModelHasNoColour(unittest.TestCase):
    RX = "r1bqk1nr/2p2ppp/2n1p3/1p6/2pPPB2/2P2N2/5PPP/R2QKB1R w KQkq - 0 10"

    def test_rxa8_is_the_first_hypothesis_and_nothing_else_is_registered(self):
        """Rxa8: a8 got one colourless vote. It must lead the ranking, and the
        reading must wait for more looks rather than register another move."""
        r = Reading(self.RX, ["Rxa8"], ["a1", "a7", "a8"], miss=("a1", "h7", "g8"),
                    special={"a8": votes(q=1), "f8": votes(b=2), "h8": votes(b=1)})
        self.assertEqual(r.top, "Rxa8")
        self.assertIsNone(r.plies)

    def test_a_colourless_sighting_counts_for_the_arrival(self):
        game = chess.Board(self.RX)
        move = game.parse_san("Rxa8")
        soft = {INV_SQ: v for INV_SQ, v in
                {chess.A8: votes(q=1)}.items()}
        self.assertTrue(ms.supported(game, [move], soft))
        self.assertFalse(ms.supported(game, [move], {chess.A8: votes(b=2)}))


class BlindColumn(unittest.TestCase):
    """The model sees nothing where the pieces are merged into column-sized
    boxes (the back rank next to the board's edge) or hidden behind a tall
    piece. A move the diff pins down exactly may then be registered without
    seeing the arrival; a move it cannot pin down may not."""

    CASTLE = "rnbqk2r/ppp2pp1/5p1p/8/1bBPP3/2N5/PP3PPP/R2QK1NR b KQkq - 0 7"

    def test_castling_with_the_back_rank_unseen(self):
        """O-O flagged e8, f8, g8, h8 -- exactly the four squares it touches --
        and the model saw none of e8/h8 (their column came back as merged
        boxes): it was never registered."""
        r = Reading(self.CASTLE, ["O-O"], ["e8", "f8", "g8", "h8"], looks=6,
                    miss=("e8", "f8", "g8", "h8"))
        self.assertEqual(r.san, "O-O")

    def test_castling_with_one_shadow_square_flagged_too(self):
        r = Reading(self.CASTLE, ["O-O"], ["e8", "f8", "g8", "h8", "d8"], looks=6,
                    miss=("e8", "f8", "g8", "h8"))
        self.assertEqual(r.san, "O-O")

    def test_not_when_the_model_contradicts_it(self):
        """The model sees the king still on e8: the diff alone is not enough."""
        r = Reading(self.CASTLE, ["O-O"], ["e8", "f8", "g8", "h8"], looks=6,
                    miss=("f8", "g8", "h8"), special={"e8": votes(b=4)})
        self.assertIsNone(r.plies)

    def test_not_a_two_square_move(self):
        """Rg1 and Rf1 flag alike behind a tall piece: the diff cannot pin it
        down, so an unseen arrival still blocks (registering Rg1 was wrong)."""
        fen = "r1b1k2r/p2pnppp/2p5/1pb5/4PB2/1QNB1PP1/PPP3qP/R3K2R w KQkq - 3 13"
        r = Reading(fen, ["Rf1"], ["g1", "h1"], looks=6, miss=("h1", "h2", "f1", "g1"))
        self.assertIsNone(r.plies)

    def test_not_when_the_flagged_squares_do_not_match_the_move(self):
        """Four flagged squares that are not castling's four."""
        r = Reading(self.CASTLE, [], ["e8", "f8", "a3", "h2"], looks=6)
        self.assertIsNone(r.plies)

    def test_en_passant_is_the_other_three_square_move(self):
        fen = "rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3"
        r = Reading(fen, ["exf6"], ["e5", "f6", "f5"], looks=6, miss=("f6",))
        self.assertEqual(r.san, "exf6")


class PhantomsAttractMoves(unittest.TestCase):
    """A phantom piece the model has 'seen' on an empty square for many looks
    (the body of a neighbouring piece assigned to the wrong square) rewarded
    any move that put a piece there. The diff says that square did not change,
    so no piece can have arrived on it."""

    FEN = "rn1q1rk1/1pp2pp1/p4p1p/7b/1bBPP3/1QN2P2/PP2N1PP/R4RK1 b - - 1 11"
    PHANTOMS = {"h8": votes(b=7), "e7": votes(b=4), "e6": votes(b=2)}

    def test_bxc3_beats_be7_when_e7_is_a_phantom(self):
        """The log: Be7 17.2 against Bxc3 16.7, the move was Bxc3. The diff
        flagged b4, c3, c4; e7 was not flagged."""
        r = Reading(self.FEN, ["Bxc3"], ["b4", "c3", "c4"], miss=("h2", "g1", "b4"),
                    special=dict(self.PHANTOMS, c3=votes(b=1)))
        self.assertEqual(r.top, "Bxc3")
        self.assertEqual(r.san, "Bxc3")

    def test_the_same_with_more_looks(self):
        r = Reading(self.FEN, ["Bxc3"], ["b4", "c3", "c4"], looks=6, miss=("h2", "g1", "b4"),
                    special=dict(self.PHANTOMS, c3=votes(b=1)))
        self.assertEqual(r.san, "Bxc3")

    def test_a_phantom_does_not_make_up_a_move(self):
        """With nothing flagged near e7, Be7 is not the answer even though it
        'explains' the phantom."""
        r = Reading(self.FEN, [], ["b4", "c4"], miss=("h2", "g1"), special=self.PHANTOMS)
        names = [n for n, _, _ in r.v.dbg["rank"]]
        self.assertNotEqual(r.san, "Be7")
        self.assertNotEqual(names[0], "Be7")

    def test_a_phantom_next_to_a_flagged_square_is_still_credited(self):
        """The overhang of a real arrival lands on the neighbouring square: a
        piece seen there, next to a flagged square, is not discredited."""
        fen = "r1b1k2r/p2pnppp/2p5/1pb5/4PB2/1QNB1PP1/PPP3qP/R3K2R w KQkq - 3 13"
        r = Reading(fen, ["Qe3+"] if False else ["Rg1"], ["g1", "h1"], looks=6,
                    special={"g1": votes(w=4)})
        self.assertEqual(r.san, "Rg1")


class CastlingInTwoGestures(unittest.TestCase):
    """Castling is the king, then the rook, with the hand leaving between the
    two. Read in between, the picture has the king's squares lit and not the
    rook's: it was registered as Kd2, helped by a phantom on d2."""

    FEN = "rn1qk2r/ppp2pp1/5p1p/7b/1bBPP3/2N2P2/PP2N1PP/R2QK2R w KQkq - 1 10"
    PHANTOMS = {"e7": votes(b=3), "d7": votes(b=2), "d2": votes(w=5), "c1": votes(w=2),
                "g1": votes(w=1), "f1": votes(w=1)}

    def partial(self, looks=2, flagged=("e1", "g1"), special=None):
        return Reading(self.FEN, ["O-O"], flagged, looks=looks, miss=("e1", "h1", "h2", "d4"),
                       special=dict(self.PHANTOMS, **(special or {})))

    def test_the_kings_step_alone_is_not_kd2(self):
        r = self.partial()
        self.assertNotEqual(r.san, "Kd2")
        self.assertIsNone(r.plies)
        self.assertEqual(r.top, "O-O")

    def test_it_waits_for_the_rook(self):
        r = self.partial()
        self.assertIn("waiting for the rook", r.state)
        self.assertTrue(r.v.undecided)               # more looks are asked for

    def test_it_registers_when_the_looks_run_out(self):
        self.assertEqual(self.partial(looks=6).san, "O-O")

    def test_it_registers_at_once_when_the_rook_has_moved_too(self):
        r = self.partial(flagged=("e1", "f1", "g1", "h1"))
        self.assertEqual(r.san, "O-O")

    def test_a_real_kd2_is_still_read(self):
        """The king really stepped to d2 (flagged e1 and d2), no phantom helping."""
        r = Reading(self.FEN, ["Kd2"], ["e1", "d2"], miss=("h1", "h2", "d4"))
        self.assertEqual(r.san, "Kd2")

    def test_a_phantom_next_to_a_square_the_move_touches_is_not_an_arrival(self):
        """d2 is next to e1, but e1 is the king's OWN departure: it excuses nothing."""
        zone = ms.overhang_zone({chess.E1, chess.G1}, {chess.E1, chess.D2})
        self.assertNotIn(chess.D2, zone)
        zone_rook = ms.overhang_zone({chess.G1, chess.H1}, {chess.F1, chess.H1})
        self.assertIn(chess.F1, zone_rook)          # Rf1: g1 flagged, untouched, next to f1


class LowContrastArrival(unittest.TestCase):
    """A cream pawn landing on a light square barely changes the picture: e2-e4
    flagged only e2 (the departure). The arrival is seen only by the model, and
    must count -- unless it is a phantom that was there before the change."""

    FEN = "rnbqkb1r/ppp2pp1/5p1p/8/2pP4/2N5/PP2PPPP/R2QKBNR w KQkq - 0 6"
    BASE = {"g8": votes(w=2), "c1": votes(w=3)}            # phantoms that were already there

    def test_e4_with_the_arrival_seen_after_the_change(self):
        r = Reading(self.FEN, ["e4"], ["e2"], miss=("h1", "e2"), fresh=("e4",),
                    special=dict(self.BASE, e4=votes(w=3)))
        self.assertEqual(r.san, "e4")

    def test_the_same_votes_on_an_old_phantom_are_not_an_arrival(self):
        """e4 seen for a long time before the change is the neighbour's body, not a move."""
        r = Reading(self.FEN, ["e4"], ["e2"], miss=("h1", "e2"), fresh=(),
                    special=dict(self.BASE, e4=votes(w=3)))
        self.assertNotEqual(r.san, "e4")

    def test_e3_when_e3_was_played(self):
        r = Reading(self.FEN, ["e3"], ["e2"], miss=("h1", "e2"), fresh=("e3",),
                    special=dict(self.BASE, e3=votes(w=3)))
        self.assertEqual(r.san, "e3")

    def test_birth_is_recorded_per_change(self):
        """Votes created after a change are marked with it; a square that
        changes forgets its birth."""
        v = pv.PieceVerifier(vision=True)
        v._job = (np.zeros((480, 480, 3), np.uint8), np.float32([[110, 125], [515, 128], [590, 505], [55, 510]]), "x", 0, None)
        v._generation = 4
        with contextlib.redirect_stdout(io.StringIO()):
            v._integrate([("white chess piece", 340, 200, 370, 250)], 0.5)
        self.assertEqual(set(v.born.values()), {4})


class HypothesisKeys(unittest.TestCase):
    def test_ranked_plies_follow_the_panel(self):
        """Keys 1-6 register hypothesis N: Rf1, hidden behind a tall piece, was rank 3."""
        fen = "r1b1k2r/p2pnppp/2p5/1pb5/4PB2/1QNB1PP1/PPP3qP/R3K2R w KQkq - 3 13"
        r = Reading(fen, ["Rf1"], ["g1", "h1"], looks=6, miss=("h1", "h2", "f1"))
        names = [n for n, _, _ in r.v.dbg["rank"]]
        self.assertIn("Rf1", names)
        plies = r.v.ranked_plies(r.game, names.index("Rf1"))
        self.assertEqual([r.game.san(m) for m in plies], ["Rf1"])

    def test_stale_ranking_is_refused(self):
        r = Reading(START, ["e4"], ["e2", "e4"])
        other = chess.Board(START)
        other.push_san("a3")
        self.assertIsNone(r.v.ranked_plies(other, 0))


class PositionMatching(unittest.TestCase):
    def mk(self, board, state_board=None):
        v = pv.PieceVerifier(vision=True)
        v.ready, v.gen_looks = True, 5
        for sq, piece in board.piece_map().items():
            col = "w" if piece.color else "b"
            v.votes[INV[sq]] = {"w": 4 * (col == "w"), "b": 4 * (col == "b"), "?": 0}
            v.state[INV[sq]] = (col, None, 0)
        return v

    def test_board_equals_game(self):
        g = chess.Board(START)
        self.assertTrue(self.mk(g).position_matches(g, SQMAP))

    def test_a_moved_piece_is_not_a_match(self):
        g = chess.Board(START)
        b = g.copy()
        b.push_san("e4")
        self.assertFalse(self.mk(b).position_matches(g, SQMAP))

    def test_not_enough_looks_yet(self):
        g = chess.Board(START)
        v = self.mk(g)
        v.gen_looks = 1
        self.assertIsNone(v.position_matches(g, SQMAP))


class TouchedPiece(unittest.TestCase):
    """A capture flags only occupied squares, like a piece touched and put
    back. The model misses a third of the pieces: not having contradicted the
    game is no proof that nothing moved, or exd5 is absorbed into the
    reference and never registered."""

    def setUp(self):
        self.game = chess.Board()
        for san in ("e4", "d5"):
            self.game.push_san(san)
        self.v = pv.PieceVerifier(vision=True)
        self.v.ready, self.v.gen_looks = True, 2
        self.hot = [rc("e4"), rc("d5")]

    def seen(self, **squares):
        self.v.gen_votes = {rc(name): v for name, v in squares.items()}
        return self.v.still_there(self.game, SQMAP, self.hot)

    def test_a_capture_the_model_missed_is_not_a_touch(self):
        self.assertFalse(self.seen())
        self.assertFalse(self.seen(d5=votes(w=1)))
        self.assertFalse(self.seen(e4=votes(w=2)))
        self.assertFalse(self.seen(e4=votes(w=2), d5=votes(w=1, b=2)))

    def test_more_looks_are_asked_for_meanwhile(self):
        self.seen()
        self.assertTrue(self.v._want_confirm)

    def test_both_pieces_recognised_since_the_change(self):
        self.assertTrue(self.seen(e4=votes(w=2), d5=votes(b=2)))
        self.assertFalse(self.v._want_confirm)

    def test_votes_from_before_the_change_do_not_count(self):
        self.v.votes = votes_of(self.game, n=12)
        self.assertFalse(self.seen())

    def test_an_undone_reading_is_not_read_again(self):
        game = chess.Board()
        self.v.votes = votes_of((lambda b: (b.push_san("e4"), b)[1])(chess.Board()))
        self.v._ver += 1
        with contextlib.redirect_stdout(io.StringIO()):
            plies, *_ = self.v.read_move(game, SQMAP, [rc("e2"), rc("e4")])
            self.assertEqual([m.uci() for m in plies], ["e2e4"])
            after = game.copy()
            after.push(plies[0])
            plies, *_ = self.v.read_move(game, SQMAP, [rc("e2"), rc("e4")],
                                         excluded={after.board_fen()})
        self.assertIsNone(plies)


class BaseSquareAssignment(unittest.TestCase):
    LEAN = np.array([0.01, -1.18])

    def test_merged_box_is_not_a_piece(self):
        """A box 4 squares tall boxes several pieces together: it votes for none."""
        tall = [("white chess piece", 380, 35, 420, 227)]
        self.assertEqual(pm.assign_squares(tall, self.LEAN), {})

    def test_single_piece_is_assigned(self):
        one = [("white chess piece", 380, 150, 420, 230)]
        self.assertEqual(len(pm.assign_squares(one, self.LEAN)), 1)

    def test_a_two_square_tall_knight_lands_on_its_own_square(self):
        """The calibration once swapped to 'box centre' on no evidence: the
        knight's box (2 squares tall) then landed one square off, on g3 not f3."""
        knight = [("white chess piece", 296, 101, 329, 190)]
        by_lean = list(pm.assign_squares(knight, self.LEAN))[0]
        by_centre = list(pm.assign_squares(knight, self.LEAN, dict(mode="centre")))[0]
        self.assertEqual(by_lean, (2, 5))
        self.assertNotEqual(by_centre, by_lean)


class Calibration(unittest.TestCase):
    TRUTH = {(r, k): ("w" if k >= 4 else "b") for r in range(8) for k in (0, 1, 6, 7)}
    LEAN = np.array([0.01, -1.18])

    def calibrate(self, looks):
        v = pv.PieceVerifier(vision=True)
        v.available = True
        v._calib = dict(truth=self.TRUTH, looks=looks, lean=self.LEAN, ref_gray=None, t0=0)
        with contextlib.redirect_stdout(io.StringIO()):
            v._finish_calibration()
        return v

    def fake_boxes(self, offset):
        """One box per start piece, its centre displaced from the base by height * offset(x, y)."""
        rng = np.random.default_rng(1)
        boxes = []
        for (r, k), col in self.TRUTH.items():
            sx = pm.TEMPLATE_MARGIN + (k + .5) * pm.SQUARE
            sy = pm.TEMPLATE_MARGIN + (r + .5) * pm.SQUARE
            h = 62 + rng.normal(0, 8)
            vx, vy = offset(sx, sy)
            cx, cy = sx + h * vx, sy + h * vy
            boxes.append(("white chess piece" if col == "w" else "black chess piece",
                          cx - 17, cy - h / 2, cx + 17, cy + h / 2))
        return boxes

    def test_nothing_usable_keeps_the_original_model(self):
        """The pieces came back merged into column-sized boxes: every model
        scored 0, and a tie must not change the model."""
        merged = [("white chess piece", 339, 4, 434, 410), ("black chess piece", 45, 11, 148, 409)]
        v = self.calibrate([merged] * 6)
        self.assertIsNone(v.assign_model)
        self.assertEqual(v.model_name, "lean x0.3 (the original)")

    def test_original_kept_when_it_is_right(self):
        boxes = self.fake_boxes(lambda x, y: (0.0, -0.3 * 1.18))
        v = self.calibrate([boxes] * 3)
        self.assertIsNone(v.assign_model)

    def test_a_radial_lean_switches_to_the_fitted_field(self):
        boxes = self.fake_boxes(lambda x, y: (0.55 * (x - 240) / 240, 0.55 * (y - 240) / 240))
        v = self.calibrate([boxes] * 3)
        self.assertEqual(v.model_name, "fitted field")


class Windows(unittest.TestCase):
    def test_compact_change_is_cropped(self):
        w = pm.roi_window([(1, 4), (2, 5)])
        self.assertIsNotNone(w)
        x0, y0, x1, y1 = w[:4]
        self.assertEqual(x1 - x0, y1 - y0)            # square: the model dislikes odd shapes

    def test_scattered_change_looks_at_the_whole_board(self):
        self.assertIsNone(pm.roi_window([(0, 0), (7, 7)]))

    def test_nothing_flagged_no_crop(self):
        self.assertIsNone(pm.roi_window([]))


class SavedCases(unittest.TestCase):
    def test_a_given_up_change_is_saved_with_its_pictures(self):
        game = chess.Board(START)
        v = pv.PieceVerifier(vision=True)
        v._job = (np.full((480, 480, 3), 90, np.uint8), np.zeros((4, 2), np.float32), "x", 0, None)
        v._before_rect = np.full((480, 480, 3), 120, np.uint8)
        from unittest import mock
        with tempfile.TemporaryDirectory() as d:
            with (mock.patch.object(pv, "VISION_CASES", Path(d)),
                  mock.patch.object(pv, "ROOT", Path(d)),
                  contextlib.redirect_stdout(io.StringIO())):
                folder = v.save_case(game, SQMAP, [rc("e2"), rc("e4")], "test")
            self.assertEqual(sorted(os.listdir(folder)), ["after.png", "before.png", "case.txt"])
            self.assertIn("e2, e4", (folder / "case.txt").read_text())
            # the date too: cases of different days used to share a name
            self.assertRegex(folder.name, r"^\d{8}_\d{6}_change")


class LightingCompensation(unittest.TestCase):
    """The diff compared every square with the calibration picture: a change
    of light (auto-exposure, a lamp switched on) lit up all 64 squares."""

    @classmethod
    def setUpClass(cls):
        try:
            import cv2
            import chessvision.diff as cp
        except Exception as e:                         # the GUI stack is not installed
            raise unittest.SkipTest(f"diff not importable: {e}")
        cls.cv2, cls.cp = cv2, cp
        from synth import board_image
        image = board_image()
        cls.gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)
        cls.ref = cp.prep(image)

    def hot(self, gray, paint=()):
        cp, cv2 = self.cp, self.cv2
        im = gray.copy()
        for rcell in paint:
            sl = cp.INNER[rcell]
            im[sl[0], sl[1]] = 25
        g = cv2.GaussianBlur(np.clip(im, 0, 255).astype(np.uint8), (5, 5), 0).astype(np.float32)
        adjusted = cp.square_scores(cp.match_exposure(g, self.ref), self.ref)
        return {(r, c) for r in range(8) for c in range(8) if adjusted[r, c] >= 10.0}

    def test_unchanged(self):
        self.assertEqual(self.hot(self.gray), set())

    def test_brighter_and_darker(self):
        self.assertLessEqual(len(self.hot(self.gray * 1.15 + 5)), 3)    # 64 without the correction
        self.assertEqual(len(self.hot(self.gray * 0.65)), 0)

    def test_saturation_is_a_limit_not_a_failure(self):
        """x1.3 +15 pushes the whites past 255 (8% of this image): that
        information is gone and no correction can restore it. The count must
        still be far from 64."""
        self.assertLessEqual(len(self.hot(self.gray * 1.3 + 15)), 16)

    def test_lower_contrast(self):
        self.assertEqual(len(self.hot(self.gray * 0.8 + 40)), 0)

    def test_light_gradient(self):
        mild = np.linspace(0.85, 1.15, self.gray.shape[1])[None, :]
        self.assertEqual(len(self.hot(self.gray * mild)), 0)             # 19 without the correction
        strong = np.linspace(0.8, 1.35, self.gray.shape[1])[None, :]
        self.assertLessEqual(len(self.hot(self.gray * strong)), 6)       # 35 without the correction

    def test_a_real_move_survives_a_change_of_light(self):
        moved = {(2, 3), (3, 5)}
        hot = self.hot(self.gray * 1.15 + 5, paint=moved)
        self.assertTrue(moved <= hot)                  # the move is still seen
        self.assertLessEqual(len(hot - moved), 3)      # and the light is not

    def test_a_real_move_under_the_same_light(self):
        moved = {(2, 3), (3, 5)}
        self.assertEqual(self.hot(self.gray, paint=moved), moved)



class SpillShadowHidesTheArrival(unittest.TestCase):
    """The first match's corrections (data/corrections, 2026-11-03): the diff
    scored the destination clearly (13 to 21 over a threshold of 10) but the
    spill-shadow discount -- an empty square right behind a piece -- hid it,
    so e3/e4, Bd3/Be2 and Be7/Bf8/Bd6... tied and nothing was registered."""

    def test_e4_not_e3(self):
        fen = "rn2kb1r/pp2pp1p/2p2p2/3p1b2/2PP4/1PN5/1P2PPPP/R3KBNR w KQkq - 0 8"
        r = Reading(fen, ["e4"], ["e2"], looks=6, soft_hot=["e4"],
                    miss=("e4", "e2", "e1", "f1", "g1", "h1"))
        self.assertEqual(r.san, "e4")

    def test_bd3_not_be2(self):
        fen = "rn2kb1r/pp3p2/2p1ppp1/8/2PP4/1PN5/1P4PP/R3KB1R w KQkq - 0 13"
        r = Reading(fen, ["Bd3"], ["f1"], looks=6, soft_hot=["d3"],
                    miss=("d3", "f1"))
        self.assertEqual(r.san, "Bd3")

    def test_be7_not_the_other_bishop_squares(self):
        fen = "r3k2r/pp1n1p2/2p1p1p1/5p2/1bPP4/3B4/1P2N1PP/R4RK1 b kq - 1 16"
        r = Reading(fen, ["Be7"], ["b4"], looks=6, soft_hot=["e7"],
                    miss=("e7", "b4"))
        self.assertEqual(r.san, "Be7")

    def test_castling_with_the_rook_square_hidden(self):
        """O-O flagged e1, g1, h1; f1 (behind a piece) was scored 15.9 but discounted."""
        fen = "rn2kb1r/pp3p2/2p1p1p1/5p2/2PP4/1PNB4/1P4PP/R3K2R w KQkq - 0 14"
        r = Reading(fen, ["O-O"], ["e1", "g1", "h1"], looks=6, soft_hot=["f1"],
                    miss=("e1", "g1", "h1"))
        self.assertEqual(r.san, "O-O")

    def test_a_bare_shadow_still_moves_nothing(self):
        """The discounted square alone, with nothing flagged outright where a
        piece left, registers nothing."""
        r = Reading(START, [], ["h6"], looks=6, soft_hot=["e4"])
        self.assertIsNone(r.plies)

    def test_the_other_square_is_not_helped(self):
        """Be2 touches e2, which the diff saw nothing on: not the move."""
        fen = "rn2kb1r/pp3p2/2p1ppp1/8/2PP4/1PN5/1P4PP/R3KB1R w KQkq - 0 13"
        r = Reading(fen, ["Bd3"], ["f1"], looks=6, soft_hot=["d3"], miss=("d3", "f1"))
        self.assertNotEqual(r.san, "Be2")


class SpillDirection(unittest.TestCase):
    """A tall king casts its overhang along the lean direction: leaving f5 and
    landing on f6 lights g5, h5, g6, h6 -- a move landing on g6 leaves f6
    unexplained."""

    FEN = "8/8/8/r4K2/6P1/8/1k6/8 w - - 1 54"

    def _score(self, san, flagged, spill):
        game = chess.Board(self.FEN)
        before = game.piece_map()
        hot = frozenset(chess.parse_square(x) for x in flagged)
        game.push_san(san)
        return ms.fit(game, ms.Evidence(before, hot=hot, spill=spill))[0]

    def test_kf6_is_preferred_over_kg6(self):
        flagged = ["f5", "f6", "g5", "g6", "h5", "h6"]
        self.assertGreater(self._score("Kf6", flagged, (1, 0)),
                           self._score("Kg6", flagged, (1, 0)))

    def test_without_a_direction_nothing_changes(self):
        """No known lean (overhead camera): every neighbour is excused, as before."""
        flagged = ["f5", "f6", "g5", "g6", "h5", "h6"]
        self.assertEqual(self._score("Kg6", flagged, None),
                         ms.fit(
                             (lambda g: (g.push_san("Kg6"), g)[1])(chess.Board(self.FEN)),
                             ms.Evidence(chess.Board(self.FEN).piece_map(),
                                         hot=frozenset(chess.parse_square(x)
                                                       for x in flagged)))[0])

    def test_a_flagged_piece_the_move_ignores_costs_more(self):
        """Kg5 beside a flagged, occupied f5 (a pawn that was captured): Kxf5 explains it."""
        fen = "8/8/8/5p2/r4K2/1k6/p5P1/R7 w - - 6 51"
        game = chess.Board(fen)
        before, hot = game.piece_map(), frozenset(chess.parse_square(x) for x in
                                                  ["f4", "f5", "g5", "h5"])
        out = {}
        for san in ("Kxf5", "Kg5"):
            g = game.copy()
            g.push_san(san)
            out[san] = ms.fit(g, ms.Evidence(before, hot=hot, spill=(1, 0)))[0]
        self.assertGreater(out["Kxf5"], out["Kg5"])


class ArrivalNeverSeenButDiffClear(unittest.TestCase):
    """Correction 2026-11-12 (change 166): Bb4 flagged f8 and b4 outright (80
    and 43 over a threshold of 10) and led by 2.5 (bar 2.0), but the model
    never saw the bishop on b4, so after the looks ran out nothing was
    registered and the move had to be fixed by hand."""

    FEN = "rn1qkbnr/ppp2ppp/4p3/3p1b2/2PP4/2N2N2/PP2PPPP/R1BQKB1R b KQkq - 1 4"
    MISS = ("b4", "f8", "a8", "e8", "a2", "c1")

    def test_bb4_registered_when_looks_are_spent(self):
        r = Reading(self.FEN, ["Bb4"], ["a4", "b4", "f8"], looks=6, miss=self.MISS,
                    strong=["a4", "b4", "f8"])
        self.assertEqual(r.san, "Bb4")

    def test_a_plain_flag_without_strength_is_still_not_enough(self):
        r = Reading(self.FEN, ["Bb4"], ["a4", "b4", "f8"], looks=6, miss=self.MISS)
        self.assertIsNone(r.plies)

    def test_not_while_looks_remain(self):
        r = Reading(self.FEN, ["Bb4"], ["a4", "b4", "f8"], looks=2, miss=self.MISS,
                    strong=["a4", "b4", "f8"])
        self.assertIsNone(r.plies)

    def test_a_destination_the_diff_did_not_flag_is_not_taken(self):
        r = Reading(self.FEN, ["Bb4"], ["a4", "f8"], looks=6, miss=self.MISS,
                    strong=["a4", "f8"])
        self.assertNotEqual(r.san, "Bb4")


if __name__ == "__main__":
    unittest.main()
