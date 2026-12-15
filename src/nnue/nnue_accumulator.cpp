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

#include "nnue_accumulator.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <cstring>

#include "../bitboard.h"
#include "../position.h"
#include "network.h"
#include "nnue_feature_transformer.h"

namespace Stockfish::Eval::NNUE {

namespace {

constexpr IndexType HalfDims = TransformedFeatureDimensions;  // 512

// Apply (removed, added) feature index deltas from src into dst (src and dst may alias).
// Uses 16-register AVX2 tiling (2 tiles of 256 i16 = 512 dims) so accumulator is loaded/stored ONCE.
inline void apply_delta(const i16* __restrict__ srcAcc,
                        const i32* __restrict__ srcPsqt,
                        i16* __restrict__ dstAcc,
                        i32* __restrict__ dstPsqt,
                        const FeatureTransformer& ft,
                        const IndexType*          removed,
                        usize                     remCnt,
                        const IndexType*          added,
                        usize                     addCnt) noexcept {

    const WeightType*     weights     = ft.weights;
    const PSQTWeightType* psqtWeights = ft.psqtWeights;

#if defined(USE_AVX2)
    constexpr IndexType TileElems = 16 * 16;  // 16 YMM regs x 16 i16 = 256
    static_assert(HalfDims % TileElems == 0);

    for (IndexType j = 0; j < HalfDims; j += TileElems)
    {
        __m256i r[16];
        const auto* srcVec = reinterpret_cast<const __m256i*>(srcAcc + j);
        for (int k = 0; k < 16; ++k)
            r[k] = _mm256_load_si256(&srcVec[k]);

        for (usize i = 0; i < remCnt; ++i)
        {
            const auto* wVec =
              reinterpret_cast<const __m256i*>(weights + usize(removed[i]) * HalfDims + j);
            for (int k = 0; k < 16; ++k)
                r[k] = _mm256_sub_epi16(r[k], _mm256_load_si256(&wVec[k]));
        }

        for (usize i = 0; i < addCnt; ++i)
        {
            const auto* wVec =
              reinterpret_cast<const __m256i*>(weights + usize(added[i]) * HalfDims + j);
            for (int k = 0; k < 16; ++k)
                r[k] = _mm256_add_epi16(r[k], _mm256_load_si256(&wVec[k]));
        }

        auto* dstVec = reinterpret_cast<__m256i*>(dstAcc + j);
        for (int k = 0; k < 16; ++k)
            _mm256_store_si256(&dstVec[k], r[k]);
    }

    static_assert(PSQTBuckets == 8);
    __m256i pReg = _mm256_load_si256(reinterpret_cast<const __m256i*>(srcPsqt));
    for (usize i = 0; i < remCnt; ++i)
        pReg = _mm256_sub_epi32(
          pReg, _mm256_load_si256(
                  reinterpret_cast<const __m256i*>(psqtWeights + usize(removed[i]) * PSQTBuckets)));
    for (usize i = 0; i < addCnt; ++i)
        pReg = _mm256_add_epi32(
          pReg, _mm256_load_si256(
                  reinterpret_cast<const __m256i*>(psqtWeights + usize(added[i]) * PSQTBuckets)));
    _mm256_store_si256(reinterpret_cast<__m256i*>(dstPsqt), pReg);
#else
    if (dstAcc != srcAcc)
        std::memcpy(dstAcc, srcAcc, sizeof(i16) * HalfDims);
    if (dstPsqt != srcPsqt)
        std::memcpy(dstPsqt, srcPsqt, sizeof(i32) * PSQTBuckets);

    for (usize i = 0; i < remCnt; ++i)
    {
        const WeightType*     w  = weights + usize(removed[i]) * HalfDims;
        const PSQTWeightType* pw = psqtWeights + usize(removed[i]) * PSQTBuckets;
        for (IndexType j = 0; j < HalfDims; ++j)
            dstAcc[j] -= w[j];
        for (IndexType j = 0; j < PSQTBuckets; ++j)
            dstPsqt[j] -= pw[j];
    }

    for (usize i = 0; i < addCnt; ++i)
    {
        const WeightType*     w  = weights + usize(added[i]) * HalfDims;
        const PSQTWeightType* pw = psqtWeights + usize(added[i]) * PSQTBuckets;
        for (IndexType j = 0; j < HalfDims; ++j)
            dstAcc[j] += w[j];
        for (IndexType j = 0; j < PSQTBuckets; ++j)
            dstPsqt[j] += pw[j];
    }
#endif
}

inline void refresh_from_cache(Color                     perspective,
                               const FeatureTransformer& ft,
                               const Position&           pos,
                               AccumulatorState&         targetState,
                               AccumulatorCaches&        cache) noexcept {

    const int kBucket = FeatureSet::king_bucket(perspective, pos.king_square(perspective));
    auto&     entry   = cache.entries[perspective][kBucket];

    const Bitboard curW = pos.pieces(WHITE);
    const Bitboard curB = pos.pieces(BLACK);
    const Bitboard curR = pos.pieces(ROOK);
    const Bitboard curA = pos.pieces(ADVISOR);
    const Bitboard curC = pos.pieces(CANNON);
    const Bitboard curP = pos.pieces(PAWN);
    const Bitboard curN = pos.pieces(KNIGHT);
    const Bitboard curE = pos.pieces(BISHOP);
    const Bitboard curK = pos.pieces(KING);

    Bitboard changed = (entry.byColorBB[WHITE] ^ curW) | (entry.byColorBB[BLACK] ^ curB)
                     | (entry.byTypeBB[ROOK] ^ curR) | (entry.byTypeBB[ADVISOR] ^ curA)
                     | (entry.byTypeBB[CANNON] ^ curC) | (entry.byTypeBB[PAWN] ^ curP)
                     | (entry.byTypeBB[KNIGHT] ^ curN) | (entry.byTypeBB[BISHOP] ^ curE)
                     | (entry.byTypeBB[KING] ^ curK);

    entry.byColorBB[WHITE]  = curW;
    entry.byColorBB[BLACK]  = curB;
    entry.byTypeBB[ROOK]    = curR;
    entry.byTypeBB[ADVISOR] = curA;
    entry.byTypeBB[CANNON]  = curC;
    entry.byTypeBB[PAWN]    = curP;
    entry.byTypeBB[KNIGHT]  = curN;
    entry.byTypeBB[BISHOP]  = curE;
    entry.byTypeBB[KING]    = curK;

    IndexType removed[32];
    IndexType added[32];
    usize     remCnt = 0;
    usize     addCnt = 0;

    while (changed)
    {
        const Square s      = pop_lsb(changed);
        const Piece  prevPc = entry.board[s];
        const Piece  currPc = pos.piece_on(s);
        if (prevPc != currPc)
        {
            if (prevPc != NO_PIECE)
                removed[remCnt++] = FeatureSet::make_index(perspective, kBucket, prevPc, s);
            if (currPc != NO_PIECE)
                added[addCnt++] = FeatureSet::make_index(perspective, kBucket, currPc, s);
            entry.board[s] = currPc;
        }
    }

    if (remCnt || addCnt)
        apply_delta(entry.accumulation.data(), entry.psqtAccumulation.data(),
                    entry.accumulation.data(), entry.psqtAccumulation.data(), ft, removed, remCnt,
                    added, addCnt);

    std::memcpy(targetState.accumulation[perspective].data(), entry.accumulation.data(),
                sizeof(i16) * HalfDims);
    std::memcpy(targetState.psqtAccumulation[perspective].data(), entry.psqtAccumulation.data(),
                sizeof(i32) * PSQTBuckets);
    targetState.computed[perspective] = true;
}

}  // namespace

void AccumulatorCaches::Entry::clear(const FeatureTransformer& ft) {
    std::memcpy(accumulation.data(), ft.biases, sizeof(i16) * HalfDims);
    psqtAccumulation.fill(0);
    byColorBB.fill(0);
    byTypeBB.fill(0);
    board.fill(NO_PIECE);
}

void AccumulatorCaches::clear(const Network& network) {
    for (auto& side : entries)
        for (auto& entry : side)
            entry.clear(network.featureTransformer);
}

void AccumulatorStack::reset() noexcept {
    accumulators[0].dirtyPiece = {NO_PIECE, SQ_NONE, SQ_NONE, SQ_NONE, NO_PIECE};
    accumulators[0].computed.fill(false);
    size = 1;
}

Dirties& AccumulatorStack::push(const Position&) noexcept {
    assert(size < MaxSize);
    auto& st = accumulators[size];
    st.computed.fill(false);
    size++;
    return st;
}

void AccumulatorStack::pop() noexcept {
    assert(size > 1);
    size--;
}

usize AccumulatorStack::find_last_usable_accumulator(Color perspective) const noexcept {
    for (usize curr_idx = size - 1; curr_idx > 0; --curr_idx)
    {
        if (accumulators[curr_idx].computed[perspective])
            return curr_idx;
        if (FeatureSet::requires_refresh(accumulators[curr_idx].dirtyPiece, perspective))
            return curr_idx;
    }
    return 0;
}

void AccumulatorStack::evaluate_side(Color                     perspective,
                                     const Position&           pos,
                                     const FeatureTransformer& ft,
                                     AccumulatorCaches&        cache) noexcept {
    if (accumulators[size - 1].computed[perspective])
        return;

    const usize lastUsable = find_last_usable_accumulator(perspective);
    const usize steps      = (size - 1) - lastUsable;

    if (accumulators[lastUsable].computed[perspective] && steps <= 6)
    {
        const int kBucket = FeatureSet::king_bucket(perspective, pos.king_square(perspective));
        IndexType removed[12];
        IndexType added[6];
        usize     remCnt = 0;
        usize     addCnt = 0;

        for (usize idx = lastUsable + 1; idx < size; ++idx)
        {
            const auto& dp = accumulators[idx].dirtyPiece;
            if (dp.pc == NO_PIECE)
                continue;  // Pass move: no board changes

            removed[remCnt++] = FeatureSet::make_index(perspective, kBucket, dp.pc, dp.from);
            added[addCnt++]   = FeatureSet::make_index(perspective, kBucket, dp.pc, dp.to);
            if (dp.remove_sq != SQ_NONE)
                removed[remCnt++] =
                  FeatureSet::make_index(perspective, kBucket, dp.remove_pc, dp.remove_sq);
        }

        auto&       dst = accumulators[size - 1];
        const auto& src = accumulators[lastUsable];

        if (remCnt == 0 && addCnt == 0)
        {
            std::memcpy(dst.accumulation[perspective].data(), src.accumulation[perspective].data(),
                        sizeof(i16) * HalfDims);
            std::memcpy(dst.psqtAccumulation[perspective].data(),
                        src.psqtAccumulation[perspective].data(), sizeof(i32) * PSQTBuckets);
        }
        else
        {
            apply_delta(src.accumulation[perspective].data(),
                        src.psqtAccumulation[perspective].data(),
                        dst.accumulation[perspective].data(),
                        dst.psqtAccumulation[perspective].data(), ft, removed, remCnt, added,
                        addCnt);
        }

        dst.computed[perspective] = true;
    }
    else
    {
        refresh_from_cache(perspective, ft, pos, accumulators[size - 1], cache);
    }
}

void AccumulatorStack::evaluate(const Position&           pos,
                                const FeatureTransformer& ft,
                                AccumulatorCaches&        cache) noexcept {
    evaluate_side(WHITE, pos, ft, cache);
    evaluate_side(BLACK, pos, ft, cache);
}

}  // namespace Stockfish::Eval::NNUE
