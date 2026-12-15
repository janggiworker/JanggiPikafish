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

// Exact HalfKAv2(Friend) feature mapping for Korean Janggi (janggimodern, 9x10, 9 palace king buckets).
// Bit-for-bit identical feature indices to Fairy-Stockfish HalfKAv2Variants on janggimodern.

#ifndef NNUE_FEATURES_HALF_KA_V2_JANGGI_H_INCLUDED
#define NNUE_FEATURES_HALF_KA_V2_JANGGI_H_INCLUDED

#include <array>

#include "../../bitboard.h"
#include "../../misc.h"
#include "../../types.h"
#include "../nnue_common.h"

namespace Stockfish {
class Position;
}

namespace Stockfish::Eval::NNUE::Features {

class HalfKAv2Janggi {
   public:
    static constexpr const char* Name      = "HalfKAv2(Friend)";
    static constexpr u32         HashValue = 0x5f234cb8u;

    static constexpr IndexType NumSquares      = SQUARE_NB;  // 90
    static constexpr IndexType NumKingBuckets  = 9;          // 3x3 palace
    static constexpr IndexType NumPieceIndices = 13 * NumSquares;  // 1170
    static constexpr IndexType Dimensions      = NumKingBuckets * NumPieceIndices;  // 10530
    static constexpr IndexType MaxActiveDims   = 32;

    // Orient square by perspective: WHITE = identity, BLACK = flip_rank (vertical flip only)
    static constexpr auto OrientTable = [] {
        std::array<std::array<u8, SQUARE_NB>, COLOR_NB> t{};
        for (int s = 0; s < SQUARE_NB; ++s)
        {
            const int r = s / int(FILE_NB);
            const int f = s % int(FILE_NB);
            t[WHITE][s] = u8(r * 9 + f);
            t[BLACK][s] = u8((9 - r) * 9 + f);
        }
        return t;
    }();

    // Map oriented king square (in White palace {D0,E0,F0, D1,E1,F1, D2,E2,F2}) to bucket 0..8
    static constexpr auto KingBucketTable = [] {
        std::array<u8, SQUARE_NB> t{};
        constexpr Square          PalaceSqs[9] = {SQ_D0, SQ_E0, SQ_F0, SQ_D1, SQ_E1,
                                                  SQ_F1, SQ_D2, SQ_E2, SQ_F2};
        for (u8 i = 0; i < 9; ++i)
            t[PalaceSqs[i]] = i;
        return t;
    }();

    // Exact Fairy-Stockfish variant.cpp pieceSquareIndex[perspective][piece] order:
    // Fairy-Stockfish PieceType ascending order for JANGGI_PIECES:
    //   0: ROOK            -> friendly 0*90,  enemy 1*90
    //   1: JANGGI_CANNON   -> friendly 2*90,  enemy 3*90
    //   2: SOLDIER (PAWN)  -> friendly 4*90,  enemy 5*90
    //   3: HORSE (KNIGHT)  -> friendly 6*90,  enemy 7*90
    //   4: ELEPHANT(BISHOP)-> friendly 8*90,  enemy 9*90
    //   5: WAZIR (ADVISOR) -> friendly 10*90, enemy 11*90
    //   6: KING            -> friendly 12*90, enemy 12*90 (shared king plane!)
    static constexpr auto PieceSquareIndex = [] {
        std::array<std::array<IndexType, PIECE_NB>, COLOR_NB> t{};
        constexpr PieceType                                   Order[7] = {
          ROOK, CANNON, PAWN, KNIGHT, BISHOP, ADVISOR, KING};
        for (IndexType i = 0; i < 7; ++i)
        {
            const PieceType pt = Order[i];
            for (int c = 0; c < COLOR_NB; ++c)
            {
                const Color col = Color(c);
                t[col][make_piece(col, pt)]  = (2 * i) * NumSquares;
                t[col][make_piece(~col, pt)] = (2 * i + (pt != KING ? 1 : 0)) * NumSquares;
            }
        }
        return t;
    }();

    static sf_always_inline int king_bucket(Color perspective, Square ksq) {
        return KingBucketTable[OrientTable[perspective][ksq]];
    }

    static sf_always_inline IndexType
    make_index(Color perspective, int kBucket, Piece pc, Square s) {
        return IndexType(kBucket) * NumPieceIndices + PieceSquareIndex[perspective][pc]
             + OrientTable[perspective][s];
    }

    static sf_always_inline bool requires_refresh(const DirtyPiece& dp, Color perspective) {
        return dp.pc == make_piece(perspective, KING);
    }
};

}  // namespace Stockfish::Eval::NNUE::Features

#endif  // #ifndef NNUE_FEATURES_HALF_KA_V2_JANGGI_H_INCLUDED
