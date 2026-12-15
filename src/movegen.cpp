/*
  Stockfish, a UCI chess playing engine derived from Glaurung 2.1
  Copyright (C) 2004-2026 The Stockfish developers (see AUTHORS file)

  Stockfish is free software: you can redistribute it and/or modify
  it under the terms of the GNU General Public License as published by
  the Free Software Foundation, either version 3 of the License, or
  (at your option) any later version.

  Stockfish is distributed in the hope that it will be useful,
  but WITHOUT ANY WARRANTY; without even the implied warranty of
  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
  GNU General Public License for more details.

  You should have received a copy of the GNU General Public License
  along with this program.  If not, see <http://www.gnu.org/licenses/>.
*/

#include "movegen.h"

#include <cassert>

#include "attacks.h"
#include "bitboard.h"
#include "position.h"

namespace Stockfish {

using namespace Attacks;

namespace {

// Computes legal destination squares for a non-king piece of side to move.
// IsCannon == true: moving piece is a Janggi Cannon (cannot capture a cannon,
//                   does not become a hurdle for enemy cannons, and CAN evade a
//                   cannon check by capturing an enemy non-cannon hurdle).
// IsCannon == false: moving piece is a non-cannon (can create a hurdle for a
//                    hollow enemy cannon by stepping onto an empty ray square or
//                    by capturing the sole cannon between ksq and an enemy cannon).
template<bool IsCannon>
Bitboard
legal_targets(const Position& pos, Bitboard occupied, Bitboard cannons, Bitboard checkers) {
    Color    us     = pos.side_to_move();
    Square   ksq    = pos.king_square(us);
    Bitboard target = ~pos.pieces(us);

    if constexpr (IsCannon)
        target &= ~cannons;

    // Every remaining check must be blocked, captured, or (for cannon mover) cannon-screened.
    while (checkers)
    {
        Square s = pop_lsb(checkers);
        if (type_of(pos.piece_on(s)) == CANNON)
        {
            if constexpr (IsCannon)
                // Cannon cannot capture checking cannon s; can block empty between squares
                // OR capture a non-cannon hurdle on between_bb (replacing it with a cannon!).
                target &= between_bb(ksq, s) ^ square_bb(s);
            else
                target &= (between_bb(ksq, s) & ~occupied) | s;
        }
        else
            target &= between_bb(ksq, s);
    }

    // Non-cannon mover cannot create a valid non-cannon hurdle for an enemy cannon.
    if constexpr (!IsCannon)
    {
        Bitboard enemyCannons = pos.pieces(~us, CANNON);
        if (enemyCannons & attacks_bb(ROOK, ksq))
        {
            Bitboard nonCannonOcc  = occupied & ~cannons;
            Bitboard hollowCannons = attacks_bb(ROOK, ksq, nonCannonOcc) & enemyCannons;
            while (hollowCannons)
            {
                Square   s              = pop_lsb(hollowCannons);
                Bitboard between        = between_bb(ksq, s) ^ square_bb(s);
                Bitboard cannonsBetween = between & cannons;
                if (!cannonsBetween)
                    target &= ~between;
                else if (!more_than_one(cannonsBetween))
                    target &= ~cannonsBetween;
            }
        }
    }

    return target;
}

template<PieceType Pt, GenType Type>
Move* generate_moves(const Position& pos,
                     Move*           moveList,
                     Bitboard        target,
                     Color           us,
                     Bitboard        constrained,
                     Bitboard        safeTarget) {

    static_assert(Pt != KING, "Unsupported piece type in generate_moves()");

    const Bitboard occupied = pos.pieces();
    const Bitboard cannons  = pos.pieces(CANNON);
    Bitboard       bb       = pos.pieces(us, Pt);

    while (bb)
    {
        Square   from       = pop_lsb(bb);
        Bitboard moveTarget = (constrained & from) ? target : safeTarget;
        Bitboard b          = 0;

        if constexpr (Pt == PAWN)
            b = attacks_bb(PAWN, from, us) & moveTarget;
        else if constexpr (Pt == CANNON)
        {
            if (!(attacks_bb(ROOK, from) & moveTarget))
                continue;
            b = cannon_attacks_bb(from, occupied, cannons) & moveTarget;
        }
        else
        {
            if constexpr (Pt == ROOK || Pt == KNIGHT || Pt == BISHOP)
                if (!(attacks_bb(Pt, from) & moveTarget))
                    continue;
            b = attacks_bb(Pt, from, occupied) & moveTarget;
        }

        if (b && (constrained & from))
        {
            Bitboard occAfter     = occupied ^ from;
            Bitboard cannonsAfter = (Pt == CANNON) ? (cannons ^ from) : cannons;
            Bitboard newCheckers  = pos.checkers_to(~us, pos.king_square(us), occAfter, cannonsAfter);
            b &= legal_targets<Pt == CANNON>(pos, occAfter, cannonsAfter, newCheckers);
        }

        while (b)
            *moveList++ = Move(from, pop_lsb(b));
    }

    return moveList;
}

}  // namespace


// <CAPTURES> Generates all legal captures
// <QUIETS>   Generates all legal non-captures (including Janggi pass move)
// <EVASIONS> Generates all legal check evasions
//
// Returns a pointer to the end of the move list.
template<GenType Type>
Move* generate(const Position& pos, Move* moveList) {

    static_assert(Type != ALL, "Unsupported type in generate()");
    assert((Type == EVASIONS) == bool(pos.checkers()));

    if (pos.is_double_pass())
        return moveList;

    const Color    us       = pos.side_to_move();
    const Square   ksq      = pos.king_square(us);
    const Bitboard occupied = pos.pieces();
    const Bitboard cannons  = pos.pieces(CANNON);

    Bitboard target = Type == EVASIONS ? ~pos.pieces(us)
                    : Type == CAPTURES ? pos.pieces(~us)
                                       : ~occupied;  // QUIETS

    Bitboard constrained = pos.blockers_for_king(us);
    // Moving a checking cannon's hurdle changes the set of legal targets.
    Bitboard cannonCheckers = pos.checkers() & pos.pieces(~us, CANNON);
    while (cannonCheckers)
        constrained |= between_bb(ksq, pop_lsb(cannonCheckers)) & pos.pieces(us);

    Bitboard safeTargetNonCannon =
      target & legal_targets<false>(pos, occupied, cannons, pos.checkers());
    Bitboard safeTargetCannon =
      target & legal_targets<true>(pos, occupied, cannons, pos.checkers());

    moveList =
      generate_moves<PAWN, Type>(pos, moveList, target, us, constrained, safeTargetNonCannon);
    moveList =
      generate_moves<BISHOP, Type>(pos, moveList, target, us, constrained, safeTargetNonCannon);
    moveList =
      generate_moves<ADVISOR, Type>(pos, moveList, target, us, constrained, safeTargetNonCannon);
    moveList =
      generate_moves<KNIGHT, Type>(pos, moveList, target, us, constrained, safeTargetNonCannon);
    moveList =
      generate_moves<CANNON, Type>(pos, moveList, target, us, constrained, safeTargetCannon);
    moveList =
      generate_moves<ROOK, Type>(pos, moveList, target, us, constrained, safeTargetNonCannon);

    Bitboard b = attacks_bb(KING, ksq) & target;
    if (b)
        b &= ~pos.threats_by(ALL_PIECES);
    while (b)
        *moveList++ = Move(ksq, pop_lsb(b));

    // Korean Janggi pass move (한수쉼): legal whenever not in check
    if constexpr (Type == QUIETS)
        *moveList++ = Move(ksq, ksq);

    return moveList;
}

// Explicit template instantiations
template Move* generate<CAPTURES>(const Position&, Move*);
template Move* generate<QUIETS>(const Position&, Move*);
template Move* generate<EVASIONS>(const Position&, Move*);

// generate<ALL> generates all the legal moves in the given position
template<>
Move* generate<ALL>(const Position& pos, Move* moveList) {
    if (pos.is_double_pass())
        return moveList;
    return pos.checkers() ? generate<EVASIONS>(pos, moveList)
                          : generate<QUIETS>(pos, generate<CAPTURES>(pos, moveList));
}

}  // namespace Stockfish
