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

#ifndef NNUE_ACCUMULATOR_H_INCLUDED
#define NNUE_ACCUMULATOR_H_INCLUDED

#include <array>
#include <cassert>

#include "../misc.h"
#include "../types.h"
#include "nnue_architecture.h"
#include "nnue_common.h"

namespace Stockfish {
class Position;
}

namespace Stockfish::Eval::NNUE {

class FeatureTransformer;
class Network;

// Accumulator state for one ply in the search stack
struct AccumulatorState : public Dirties {
    alignas(CacheLineSize) std::array<std::array<i16, TransformedFeatureDimensions>, COLOR_NB>
      accumulation;
    alignas(CacheLineSize) std::array<std::array<i32, PSQTBuckets>, COLOR_NB> psqtAccumulation;
    std::array<bool, COLOR_NB> computed;

    void reset(const DirtyPiece& dp) noexcept {
        dirtyPiece = dp;
        computed.fill(false);
    }
};

// 9-square palace FinnyTable cache (per thread, 2 perspectives x 9 palace squares = 18 entries)
struct AccumulatorCaches {
    struct Entry {
        alignas(CacheLineSize) std::array<i16, TransformedFeatureDimensions> accumulation;
        alignas(CacheLineSize) std::array<i32, PSQTBuckets> psqtAccumulation;
        std::array<Bitboard, COLOR_NB>      byColorBB;
        std::array<Bitboard, PIECE_TYPE_NB> byTypeBB;
        std::array<Piece, SQUARE_NB>        board;

        void clear(const FeatureTransformer& ft);
    };

    explicit AccumulatorCaches(const Network& network) { clear(network); }

    void clear(const Network& network);

    std::array<std::array<Entry, FeatureSet::NumKingBuckets>, COLOR_NB> entries;
};

class AccumulatorStack {
   public:
    static constexpr usize MaxSize = MAX_PLY + 10;

    AccumulatorStack() :
        size(1) {
        reset();
    }

    const AccumulatorState& latest() const noexcept { return accumulators[size - 1]; }
    AccumulatorState&       mut_latest() noexcept { return accumulators[size - 1]; }

    void     reset() noexcept;
    Dirties& push(const Position& pos) noexcept;
    void     pop() noexcept;

    void evaluate(const Position&           pos,
                  const FeatureTransformer& featureTransformer,
                  AccumulatorCaches&        cache) noexcept;

   private:
    usize find_last_usable_accumulator(Color perspective) const noexcept;

    void evaluate_side(Color                     perspective,
                       const Position&           pos,
                       const FeatureTransformer& featureTransformer,
                       AccumulatorCaches&        cache) noexcept;

    std::array<AccumulatorState, MaxSize> accumulators;
    usize                                 size;
};

}  // namespace Stockfish::Eval::NNUE

#endif  // #ifndef NNUE_ACCUMULATOR_H_INCLUDED
