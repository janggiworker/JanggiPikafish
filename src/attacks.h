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

#ifndef ATTACKS_H_INCLUDED
#define ATTACKS_H_INCLUDED

#include <array>
#include <cassert>
#include <initializer_list>
#include <utility>

#include "bitboard.h"
#include "misc.h"
#include "types.h"

namespace Stockfish::Attacks {

#ifdef USE_PEXT
    #define IF_NOT_PEXT(...)
using MagicMask = u32;
#else
    #define IF_NOT_PEXT(...) __VA_ARGS__
using MagicMask = Bitboard;
#endif

// Magic holds all magic bitboards relevant data for a single square
struct Magic {
    Bitboard   mask;
    MagicMask* attacks;
    unsigned   shift;
#ifdef USE_PEXT
    Bitboard pseudoAttacks;
#else
    Bitboard magic;
#endif

    // Compute the attack's index using the 'magic bitboards' approach
    unsigned index(Bitboard occupied) const {

#ifdef USE_PEXT
        return unsigned(pext(occupied, mask, shift));
#else
        return unsigned(((occupied & mask) * magic) >> shift);
#endif
    }

    Bitboard attack_bb(Bitboard occupied) const {
#ifdef USE_PEXT
        return pdep(attacks[index(occupied)], pseudoAttacks);
#else
        return attacks[index(occupied)];
#endif
    }
};

const Magic& magic(Square s, PieceType pt);

using SquareBB     = std::array<Bitboard, SQUARE_NB>;
using SquarePairBB = std::array<SquareBB, SQUARE_NB>;

extern const SquarePairBB LineBB;
extern const SquarePairBB BetweenBB;
extern const SquarePairBB inverse_RayPassBB;

// Horizontal, vertical, or palace-diagonal line passing through s1 and s2
inline Bitboard line_bb(Square s1, Square s2) {
    assert(is_ok(s1) && is_ok(s2));
    return LineBB[s1][s2];
}

// Line segment or horse/elephant blocking leg squares
// between s1 and s2, excluding s1 but including s2.
// For asymmetric leapers (horse/elephant), these are the legs of a piece at s2 attacking s1.
inline Bitboard between_bb(Square s1, Square s2) {
    assert(is_ok(s1) && is_ok(s2));
    return BetweenBB[s1][s2];
}

// Ray beyond s2 in the direction from s1 to s2, excluding both s1 and s2
inline Bitboard ray_pass_bb(Square s1, Square s2) {
    assert(is_ok(s1) && is_ok(s2));
    return inverse_RayPassBB[s2][s1];
}

// Returns true if the squares s1, s2 and s3 are aligned on an orthogonal or palace-diagonal line.
inline bool aligned(Square s1, Square s2, Square s3) { return bool(line_bb(s1, s2) & s3); }

// Palace diagonal lookup tables for the 10 palace diagonal squares
inline constexpr auto PalaceDiagAdj = [] {
    std::array<Bitboard, SQUARE_NB> t{};
    t[SQ_E1] = square_bb(SQ_D0) | square_bb(SQ_F0) | square_bb(SQ_D2) | square_bb(SQ_F2);
    t[SQ_D0] = t[SQ_F0] = t[SQ_D2] = t[SQ_F2] = square_bb(SQ_E1);
    t[SQ_E8] = square_bb(SQ_D7) | square_bb(SQ_F7) | square_bb(SQ_D9) | square_bb(SQ_F9);
    t[SQ_D7] = t[SQ_F7] = t[SQ_D9] = t[SQ_F9] = square_bb(SQ_E8);
    return t;
}();

inline constexpr auto PalaceDiagOpp = [] {
    std::array<Bitboard, SQUARE_NB> t{};
    t[SQ_D0] = square_bb(SQ_F2);
    t[SQ_F2] = square_bb(SQ_D0);
    t[SQ_F0] = square_bb(SQ_D2);
    t[SQ_D2] = square_bb(SQ_F0);
    t[SQ_D7] = square_bb(SQ_F9);
    t[SQ_F9] = square_bb(SQ_D7);
    t[SQ_F7] = square_bb(SQ_D9);
    t[SQ_D9] = square_bb(SQ_F7);
    return t;
}();

inline constexpr auto PalaceDiagCenterSq = [] {
    std::array<Square, SQUARE_NB> t{};
    for (int s = 0; s < SQUARE_NB; ++s)
        t[s] = SQ_NONE;
    t[SQ_D0] = t[SQ_F0] = t[SQ_D2] = t[SQ_F2] = SQ_E1;
    t[SQ_D7] = t[SQ_F7] = t[SQ_D9] = t[SQ_F9] = SQ_E8;
    return t;
}();

sf_always_inline constexpr Bitboard palace_diag_rook_attacks(Square s, Bitboard occupied) {
    if (!(PalaceDiagBB & s))
        return 0;
    Bitboard b = PalaceDiagAdj[s];
    if (PalaceDiagCornerBB & s)
        if (!(occupied & PalaceDiagCenterSq[s]))
            b |= PalaceDiagOpp[s];
    return b;
}

sf_always_inline constexpr Bitboard
palace_diag_cannon_reach(Square s, Bitboard occupied, Bitboard cannons) {
    if (!(PalaceDiagCornerBB & s))
        return 0;
    return ((occupied & ~cannons) & PalaceDiagCenterSq[s]) ? PalaceDiagOpp[s] : Bitboard(0);
}

// Korean Janggi Soldier (Pawn) outgoing attacks: forward + sideways on all ranks + palace diagonal forward
template<Color C>
constexpr Bitboard pawn_attacks_bb(Square s) {
    Bitboard b      = square_bb(s);
    Bitboard attack = shift(b, C == WHITE ? NORTH : SOUTH) | shift(b, WEST) | shift(b, EAST);
    if (PalaceDiagBB & s)
        attack |= (shift(b, C == WHITE ? NORTH_EAST : SOUTH_EAST)
                   | shift(b, C == WHITE ? NORTH_WEST : SOUTH_WEST))
                & PalaceDiagBB;
    return attack;
}

// Squares from which a Soldier (Pawn) of color C can attack square s
template<Color C>
constexpr Bitboard pawn_attacks_to_bb(Square s) {
    Bitboard b      = square_bb(s);
    Bitboard attack = shift(b, C == WHITE ? SOUTH : NORTH) | shift(b, WEST) | shift(b, EAST);
    if (PalaceDiagBB & s)
        attack |= (shift(b, C == WHITE ? SOUTH_EAST : NORTH_EAST)
                   | shift(b, C == WHITE ? SOUTH_WEST : NORTH_WEST))
                & PalaceDiagBB;
    return attack;
}

// Returns the bitboard of target square for the given step
// from the given square. If the step is off the board, returns empty bitboard.
constexpr Bitboard safe_destination(Square s, int step) {
    Square to = Square(s + step);
    return is_ok(to) && distance(s, to) <= 2 ? square_bb(to) : Bitboard(0);
}

// Orthogonal sliding attack for ROOK and CANNON (used to populate orthogonal PEXT/magic tables)
template<PieceType pt>
constexpr Bitboard sliding_attack(Square sq, Bitboard occupied) {
    assert(pt == ROOK || pt == CANNON);
    Bitboard attack = 0;

    for (auto const& d : {NORTH, SOUTH, EAST, WEST})
    {
        bool hurdle = false;
        for (Square s = sq + d; is_ok(s) && distance(s - d, s) == 1; s += d)
        {
            if (pt == ROOK || hurdle)
                attack |= s;

            if (occupied & s)
            {
                if (pt == CANNON && !hurdle)
                    hurdle = true;
                else
                    break;
            }
        }
    }

    return attack;
}

// Horse (KNIGHT / KNIGHT_TO) leg calculation
template<PieceType pt>
constexpr Bitboard lame_leaper_path(Direction d, Square s) {
    Bitboard b  = 0;
    Square   to = s + d;
    if (!is_ok(to) || distance(s, to) > 3)
        return b;

    if (pt == KNIGHT_TO)
    {
        std::swap(s, to);
        d = -d;
    }

    Direction dr = d > 0 ? NORTH : SOUTH;
    Direction df = (abs(d % NORTH) < NORTH / 2 ? d % NORTH : -(d % NORTH)) < 0 ? WEST : EAST;

    int diff = abs(file_of(to) - file_of(s)) - abs(rank_of(to) - rank_of(s));
    if (diff > 0)
        s += df;
    else if (diff < 0)
        s += dr;
    else
        s += df + dr;

    b |= s;
    return b;
}

template<PieceType pt>
constexpr auto get_directions() {
    std::array<Direction, 8> KnightDirections{2 * SOUTH + WEST, 2 * SOUTH + EAST, SOUTH + 2 * WEST,
                                              SOUTH + 2 * EAST, NORTH + 2 * WEST, NORTH + 2 * EAST,
                                              2 * NORTH + WEST, 2 * NORTH + EAST};
    return KnightDirections;
}

template<PieceType pt>
constexpr Bitboard lame_leaper_path(Square s) {
    Bitboard b = 0;
    for (const auto& d : get_directions<pt>())
        b |= lame_leaper_path<pt>(d, s);
    return b;
}

template<PieceType pt>
constexpr Bitboard lame_leaper_attack(Square s, Bitboard occupied) {
    Bitboard b = 0;
    for (const auto& d : get_directions<pt>())
    {
        Square to = s + d;
        if (is_ok(to) && distance(s, to) < 3 && !(lame_leaper_path<pt>(d, s) & occupied))
            b |= to;
    }
    return b;
}

// Korean Janggi Elephant (BISHOP): full-board 3x2 asymmetric 2-leg leaper.
// Compact L1-resident lookup table (90 entries, <= 8 targets each).
struct ElephantOutEntry {
    u8       count;
    Square   to[8];
    Bitboard legs[8];
};

inline constexpr auto ElephantOut = [] {
    std::array<ElephantOutEntry, SQUARE_NB> tbl{};
    constexpr int                           dfs[8] = {2, -2, 2, -2, 3, 3, -3, -3};
    constexpr int                           drs[8] = {3, 3, -3, -3, 2, -2, 2, -2};

    for (Square s = SQ_A0; s <= SQ_I9; ++s)
    {
        const int f = int(file_of(s));
        const int r = int(rank_of(s));
        u8        n = 0;
        for (int i = 0; i < 8; ++i)
        {
            const int tf = f + dfs[i];
            const int tr = r + drs[i];
            if (tf < 0 || tf >= int(FILE_NB) || tr < 0 || tr >= int(RANK_NB))
                continue;

            const int sf   = dfs[i] > 0 ? 1 : -1;
            const int sr   = drs[i] > 0 ? 1 : -1;
            Square    leg1 = SQ_NONE;
            Square    leg2 = SQ_NONE;
            if (dfs[i] == 2 || dfs[i] == -2)
            {
                leg1 = make_square(File(f), Rank(r + sr));
                leg2 = make_square(File(f + sf), Rank(r + 2 * sr));
            }
            else
            {
                leg1 = make_square(File(f + sf), Rank(r));
                leg2 = make_square(File(f + 2 * sf), Rank(r + sr));
            }
            tbl[s].to[n]   = make_square(File(tf), Rank(tr));
            tbl[s].legs[n] = square_bb(leg1) | square_bb(leg2);
            ++n;
        }
        tbl[s].count = n;
    }
    return tbl;
}();

sf_always_inline Bitboard bishop_attacks_bb(Square s, Bitboard occupied) {
    const auto& e = ElephantOut[s];
    Bitboard    b = 0;
    for (u8 i = 0; i < e.count; ++i)
        if (!(occupied & e.legs[i]))
            b |= e.to[i];
    return b;
}

inline constexpr auto OrthPseudoAttacks = [] {
    std::array<Bitboard, SQUARE_NB> t{};
    for (Square s = SQ_A0; s <= SQ_I9; ++s)
        t[s] = sliding_attack<ROOK>(s, 0);
    return t;
}();

inline constexpr auto PseudoAttacks = [] {
    std::array<std::array<Bitboard, SQUARE_NB>, PIECE_TYPE_NB + 3> PseudoAttacks{};

    for (Square s1 = SQ_A0; s1 <= SQ_I9; ++s1)
    {
        PseudoAttacks[NO_PIECE_TYPE][s1] = pawn_attacks_bb<WHITE>(s1);
        PseudoAttacks[PAWN][s1]          = pawn_attacks_bb<BLACK>(s1);

        PseudoAttacks[PAWN_TO - 1][s1] = pawn_attacks_to_bb<WHITE>(s1);
        PseudoAttacks[PAWN_TO][s1]     = pawn_attacks_to_bb<BLACK>(s1);

        PseudoAttacks[ROOK][s1]   = sliding_attack<ROOK>(s1, 0) | palace_diag_rook_attacks(s1, 0);
        PseudoAttacks[KNIGHT][s1] = lame_leaper_attack<KNIGHT>(s1, 0);

        Bitboard bAtt = 0;
        for (u8 i = 0; i < ElephantOut[s1].count; ++i)
            bAtt |= ElephantOut[s1].to[i];
        PseudoAttacks[BISHOP][s1] = bAtt;

        // Korean Janggi King and Advisor share identical movement inside the palace:
        // 1 step orthogonally within Palace + 1 step diagonally along palace diagonal lines.
        if (Palace & s1)
        {
            Bitboard pal = 0;
            for (int step : {NORTH, SOUTH, WEST, EAST})
                pal |= safe_destination(s1, step) & Palace;
            pal |= palace_diag_rook_attacks(s1, AllSquares);  // 1-step diag neighbors only
            PseudoAttacks[KING][s1]    = pal;
            PseudoAttacks[ADVISOR][s1] = pal;
        }
    }

    return PseudoAttacks;
}();

// Returns the pseudo attacks of the given piece type assuming an empty board.
sf_always_inline constexpr Bitboard attacks_bb(PieceType pt, Square s, Color c = COLOR_NB) {

    assert(pt != KNIGHT_TO && ((pt != PAWN && pt != PAWN_TO) || c < COLOR_NB) && is_ok(s));
    if (pt != PAWN && pt != PAWN_TO)
        return PseudoAttacks[pt][s];
    else if (pt == PAWN)
        return PseudoAttacks[c == WHITE ? NO_PIECE_TYPE : PAWN][s];
    else  // if (pt == PAWN_TO)
        return PseudoAttacks[c == WHITE ? PAWN_TO - 1 : PAWN_TO][s];
}

// Symmetric Korean Janggi Cannon reach: all squares reachable by jumping exactly ONE
// non-cannon hurdle along rank, file, or palace diagonal.
// Does NOT mask out destination cannons (callers use `& ~cannons` for outgoing moves/captures,
// or `& pieces(c, CANNON)` for incoming attackers).
sf_always_inline Bitboard cannon_reach_bb(Square s, Bitboard occupied, Bitboard cannons) {
    Bitboard att = magic(s, CANNON).attack_bb(occupied);
    if (cannons & OrthPseudoAttacks[s])
        att &= magic(s, CANNON).attack_bb(occupied & ~cannons);
    if (PalaceDiagCornerBB & s)
        att |= palace_diag_cannon_reach(s, occupied, cannons);
    return att;
}

// Outgoing legal-pattern Korean Janggi Cannon attacks (both captures & quiets, never landing on a cannon)
sf_always_inline Bitboard cannon_attacks_bb(Square s, Bitboard occupied, Bitboard cannons) {
    return cannon_reach_bb(s, occupied, cannons) & ~cannons;
}

// Incoming Korean Janggi Elephant (BISHOP) attackers to square s from the given candidate bitboard
sf_always_inline Bitboard bishop_to_attacks_bb(Square s, Bitboard occupied, Bitboard bishops) {
    Bitboard cands = PseudoAttacks[BISHOP][s] & bishops;
    Bitboard res   = 0;
    while (cands)
    {
        Square from = pop_lsb(cands);
        if (!((BetweenBB[s][from] ^ square_bb(from)) & occupied))
            res |= from;
    }
    return res;
}

// Returns the attacks by the given piece assuming the board is occupied according to occupied.
// Note: for CANNON, use cannon_reach_bb() / cannon_attacks_bb() because Janggi cannons depend on cannons BB.
sf_always_inline Bitboard attacks_bb(PieceType pt, Square s, Bitboard occupied) {

    assert(pt != PAWN && pt != PAWN_TO && pt != CANNON && is_ok(s));

    switch (pt)
    {
    case ROOK :
        return magic(s, ROOK).attack_bb(occupied) | palace_diag_rook_attacks(s, occupied);
    case BISHOP :
        return bishop_attacks_bb(s, occupied);
    case KNIGHT :
    case KNIGHT_TO :
        return magic(s, pt).attack_bb(occupied);
    default :
        return PseudoAttacks[pt][s];
    }
}

}  // namespace Stockfish::Attacks

#endif  // #ifndef ATTACKS_H_INCLUDED
