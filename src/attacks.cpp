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

#include "attacks.h"

#include <array>

#ifndef USE_PEXT
    #include "magics.h"
#endif

#include "misc.h"

namespace Stockfish::Attacks {

namespace {

std::array<MagicMask, 0x108000> RookTable;      // Orthogonal rook attacks
std::array<MagicMask, 0x108000> CannonTable;    // Orthogonal cannon attacks
std::array<MagicMask, 0x380>    KnightTable;    // Horse outgoing attacks
std::array<MagicMask, 0x3E0>    KnightToTable;  // Horse incoming attacks

template<PieceType pt>
std::array<Magic, SQUARE_NB>
init_magics(MagicMask table[] IF_NOT_PEXT(, const Bitboard magicsInit[]));

// Initialized at startup in declaration order; cannon magics reuse rook masks
const std::array<Magic, SQUARE_NB> RookMagics =
  init_magics<ROOK>(RookTable.data() IF_NOT_PEXT(, RookMagicsInit));
const std::array<Magic, SQUARE_NB> CannonMagics =
  init_magics<CANNON>(CannonTable.data() IF_NOT_PEXT(, RookMagicsInit));
const std::array<Magic, SQUARE_NB> KnightMagics =
  init_magics<KNIGHT>(KnightTable.data() IF_NOT_PEXT(, KnightMagicsInit));
const std::array<Magic, SQUARE_NB> KnightToMagics =
  init_magics<KNIGHT_TO>(KnightToTable.data() IF_NOT_PEXT(, KnightToMagicsInit));

constexpr Square PalaceDiagTriples[4][3] = {
  {SQ_D0, SQ_E1, SQ_F2},
  {SQ_F0, SQ_E1, SQ_D2},
  {SQ_D7, SQ_E8, SQ_F9},
  {SQ_F7, SQ_E8, SQ_D9},
};

}

alignas(64) extern const SquarePairBB LineBB = []() {
    SquarePairBB t{};
    // Orthogonal lines
    for (Square s1 = SQ_A0; s1 <= SQ_I9; ++s1)
        for (Square s2 = SQ_A0; s2 <= SQ_I9; ++s2)
            if (OrthPseudoAttacks[s1] & s2)
                t[s1][s2] = (OrthPseudoAttacks[s1] & OrthPseudoAttacks[s2]) | s1 | s2;

    // 4 palace diagonal lines
    for (const auto& tri : PalaceDiagTriples)
    {
        Bitboard line = square_bb(tri[0]) | tri[1] | tri[2];
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j)
                if (i != j)
                    t[tri[i]][tri[j]] = line;
    }
    return t;
}();

alignas(64) extern const SquarePairBB BetweenBB = []() {
    SquarePairBB t{};
    for (Square s1 = SQ_A0; s1 <= SQ_I9; ++s1)
        for (Square s2 = SQ_A0; s2 <= SQ_I9; ++s2)
        {
            if (OrthPseudoAttacks[s1] & s2)
                t[s1][s2] =
                  sliding_attack<ROOK>(s1, square_bb(s2)) & sliding_attack<ROOK>(s2, square_bb(s1));

            if (attacks_bb(KNIGHT, s1) & s2)
                t[s1][s2] |= lame_leaper_path<KNIGHT_TO>(Direction(s2 - s1), s1);

            t[s1][s2] |= s2;
        }

    // Palace diagonal between squares (corner <-> opposite corner has center square between them)
    for (const auto& tri : PalaceDiagTriples)
    {
        t[tri[0]][tri[2]] |= tri[1];
        t[tri[2]][tri[0]] |= tri[1];
    }

    // Korean Janggi Elephant (BISHOP): BetweenBB[s1][s2] stores the 2 legs of an elephant
    // moving FROM s2 TO s1, plus s2 itself.
    for (Square from = SQ_A0; from <= SQ_I9; ++from)
    {
        const auto& e = ElephantOut[from];
        for (u8 i = 0; i < e.count; ++i)
            t[e.to[i]][from] |= e.legs[i];
    }

    return t;
}();

alignas(64) extern const SquarePairBB inverse_RayPassBB = []() {
    SquarePairBB t{};
    for (Square s1 = SQ_A0; s1 <= SQ_I9; ++s1)
        for (Square s2 = SQ_A0; s2 <= SQ_I9; ++s2)
            if (OrthPseudoAttacks[s1] & s2)
                t[s2][s1] = sliding_attack<CANNON>(s1, square_bb(s2));

    // Palace diagonal ray pass: ray from corner through center passes to opposite corner
    for (const auto& tri : PalaceDiagTriples)
    {
        t[tri[1]][tri[0]] = square_bb(tri[2]);
        t[tri[1]][tri[2]] = square_bb(tri[0]);
    }
    return t;
}();

const Magic& magic(Square s, PieceType pt) {

    assert(is_ok(s));

    switch (pt)
    {
    case ROOK :
        return RookMagics[s];
    case CANNON :
        return CannonMagics[s];
    case KNIGHT :
        return KnightMagics[s];
    case KNIGHT_TO :
        return KnightToMagics[s];
    default :
        sf_unreachable();
    }
}

namespace {

// Computes all orthogonal rook/cannon and horse attacks at startup.
template<PieceType pt>
std::array<Magic, SQUARE_NB>
init_magics(MagicMask table[] IF_NOT_PEXT(, const Bitboard magicsInit[])) {

    std::array<Magic, SQUARE_NB> magics{};
    Bitboard                     edges, b;
    u64                          size = 0;

    for (Square s = SQ_A0; s <= SQ_I9; ++s)
    {
        edges = ((Rank0BB | Rank9BB) & ~rank_bb(s)) | ((FileABB | FileIBB) & ~file_bb(s));

        Magic& m = magics[s];
        m.mask   = pt == ROOK   ? sliding_attack<ROOK>(s, 0)
                 : pt == CANNON ? RookMagics[s].mask
                                : lame_leaper_path<pt>(s);
        if (pt != KNIGHT_TO)
            m.mask &= ~edges;

#ifdef USE_PEXT
        if constexpr (pt == ROOK || pt == CANNON)
            m.pseudoAttacks = sliding_attack<ROOK>(s, 0);
        else
            m.pseudoAttacks = lame_leaper_attack<pt>(s, 0);

        m.shift = popcount(u64(m.mask));
#else
        m.magic = magicsInit[s];
        m.shift = 128 - popcount(m.mask);
#endif

        m.attacks = s == SQ_A0 ? table : magics[s - 1].attacks + size;

        b = size = 0;
        do
        {
            Bitboard attacks =
              pt == ROOK || pt == CANNON ? sliding_attack<pt>(s, b) : lame_leaper_attack<pt>(s, b);

#ifdef USE_PEXT
            m.attacks[m.index(b)] = u32(pext(attacks, m.pseudoAttacks, 16));
#else
            m.attacks[m.index(b)] = attacks;
#endif

            size++;
            b = (b - m.mask) & m.mask;
        } while (b);
    }

    return magics;
}

}

}  // namespace Stockfish::Attacks
