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

// Janggi Dual-Net FeatureTransformer (supports v20 SCReLU QA=255 AND v19 CReLU QA=127).
// Inline fixed-size arrays keep Network 100% trivially copyable for NUMA replication.

#ifndef NNUE_FEATURE_TRANSFORMER_H_INCLUDED
#define NNUE_FEATURE_TRANSFORMER_H_INCLUDED

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <iosfwd>

#include "../position.h"
#include "../types.h"
#include "nnue_accumulator.h"
#include "nnue_architecture.h"
#include "nnue_common.h"

namespace Stockfish::Eval::NNUE {

class FeatureTransformer {
   public:
    using OutputType = TransformedFeatureType;

    static constexpr IndexType HalfDimensions   = TransformedFeatureDimensions;  // 512
    static constexpr IndexType InputDimensions  = FeatureSet::Dimensions;        // 10530
    static constexpr IndexType OutputDimensions = HalfDimensions * 2;            // 1024
    static constexpr usize     BufferSize       = OutputDimensions * sizeof(OutputType);

    // Hash value for v20 SCReLU (QA=255)
    static constexpr u32 get_hash_value() {
        return FeatureSet::HashValue ^ OutputDimensions ^ ScreluHashSalt;
    }

    // Hash value for legacy v19 CReLU (QA=127)
    static constexpr u32 get_hash_value_v19() { return FeatureSet::HashValue ^ OutputDimensions; }

    bool read_parameters(std::istream& stream) {
        read_little_endian<BiasType>(stream, biases, HalfDimensions);
        read_little_endian<WeightType>(stream, weights, HalfDimensions * InputDimensions);
        read_little_endian<PSQTWeightType>(stream, psqtWeights, PSQTBuckets * InputDimensions);
        return !stream.fail();
    }

    usize get_content_hash() const {
        usize h = 0;
        hash_combine(h, get_raw_data_hash(biases, HalfDimensions));
        hash_combine(h, get_raw_data_hash(weights, HalfDimensions * InputDimensions));
        hash_combine(h, get_raw_data_hash(psqtWeights, PSQTBuckets * InputDimensions));
        return h;
    }

    // Standard transform (IsScrelu=true: v20 QA=255 SCReLU; IsScrelu=false: v19 QA=127 CReLU)
    // Zero-permute AVX2 output matches PrePermuteAvx2=true in AffineTransformSparseInput!
    template<bool IsScrelu = true>
    i32 transform(const Position&    pos,
                  AccumulatorStack&  accumulatorStack,
                  AccumulatorCaches& cache,
                  OutputType*        output,
                  int                bucket) const {
        accumulatorStack.evaluate(pos, *this, cache);
        const auto& accState = accumulatorStack.latest();

        const Color perspectives[2]  = {pos.side_to_move(), ~pos.side_to_move()};
        const auto& accumulation     = accState.accumulation;
        const auto& psqtAccumulation = accState.psqtAccumulation;

        const i32 psqt = (psqtAccumulation[perspectives[0]][bucket]
                          - psqtAccumulation[perspectives[1]][bucket])
                       / 2;

#if defined(USE_AVX512)
        constexpr IndexType NumChunks = HalfDimensions / 64;
        const __m512i       Control   = _mm512_setr_epi64(0, 2, 4, 6, 1, 3, 5, 7);
        const __m512i       Zero      = _mm512_setzero_si512();
        [[maybe_unused]] const __m512i One = _mm512_set1_epi16(InputQA);

        for (IndexType p = 0; p < 2; ++p)
        {
            const auto* in  = reinterpret_cast<const __m512i*>(accumulation[perspectives[p]].data());
            auto*       out = reinterpret_cast<__m512i*>(&output[HalfDimensions * p]);
            for (IndexType j = 0; j < NumChunks; ++j)
            {
                __m512i sum0 = _mm512_load_si512(&in[j * 2 + 0]);
                __m512i sum1 = _mm512_load_si512(&in[j * 2 + 1]);
                if constexpr (IsScrelu)
                {
                    sum0 = _mm512_min_epi16(_mm512_max_epi16(sum0, Zero), One);
                    sum1 = _mm512_min_epi16(_mm512_max_epi16(sum1, Zero), One);
                    sum0 = _mm512_srli_epi16(_mm512_mullo_epi16(sum0, sum0), 9);
                    sum1 = _mm512_srli_epi16(_mm512_mullo_epi16(sum1, sum1), 9);
                    _mm512_store_si512(
                      &out[j], _mm512_permutexvar_epi64(Control, _mm512_packus_epi16(sum0, sum1)));
                }
                else
                {
                    _mm512_store_si512(
                      &out[j], _mm512_permutexvar_epi64(
                                 Control, _mm512_max_epi8(_mm512_packs_epi16(sum0, sum1), Zero)));
                }
            }
        }
#elif defined(USE_AVX2)
        constexpr IndexType            NumChunks = HalfDimensions / 32;
        const __m256i                  Zero      = _mm256_setzero_si256();
        [[maybe_unused]] const __m256i One       = _mm256_set1_epi16(InputQA);

        for (IndexType p = 0; p < 2; ++p)
        {
            const auto* in  = reinterpret_cast<const __m256i*>(accumulation[perspectives[p]].data());
            auto*       out = reinterpret_cast<__m256i*>(&output[HalfDimensions * p]);
            for (IndexType j = 0; j < NumChunks; ++j)
            {
                __m256i sum0 = _mm256_load_si256(&in[j * 2 + 0]);
                __m256i sum1 = _mm256_load_si256(&in[j * 2 + 1]);
                if constexpr (IsScrelu)
                {
                    sum0 = _mm256_min_epi16(_mm256_max_epi16(sum0, Zero), One);
                    sum1 = _mm256_min_epi16(_mm256_max_epi16(sum1, Zero), One);
                    sum0 = _mm256_srli_epi16(_mm256_mullo_epi16(sum0, sum0), 9);
                    sum1 = _mm256_srli_epi16(_mm256_mullo_epi16(sum1, sum1), 9);
                    _mm256_store_si256(&out[j], _mm256_packus_epi16(sum0, sum1));
                }
                else
                {
                    _mm256_store_si256(&out[j],
                                       _mm256_max_epi8(_mm256_packs_epi16(sum0, sum1), Zero));
                }
            }
        }
#else
        for (IndexType p = 0; p < 2; ++p)
        {
            const IndexType offset = HalfDimensions * p;
            for (IndexType j = 0; j < HalfDimensions; ++j)
            {
                if constexpr (IsScrelu)
                {
                    const int clamped =
                      std::max<int>(0, std::min<int>(InputQA, accumulation[perspectives[p]][j]));
                    output[offset + j] = static_cast<OutputType>((clamped * clamped) >> 9);
                }
                else
                {
                    const int sum = accumulation[perspectives[p]][j];
                    output[offset + j] = static_cast<OutputType>(std::max<int>(0, std::min<int>(127, sum)));
                }
            }
        }
#endif
        return psqt;
    }

#if defined(USE_AVX2)
    // 2x-unrolled fused SCReLU/CReLU transform + branchless NNZ 4-byte chunk extraction
    template<bool IsScrelu = true>
    i32 transform_with_nnz(const Position&    pos,
                           AccumulatorStack&  accumulatorStack,
                           AccumulatorCaches& cache,
                           OutputType* __restrict__ output,
                           int bucket,
                           u16* __restrict__ nnz,
                           usize& nnzCount) const {
        accumulatorStack.evaluate(pos, *this, cache);
        const auto& accState = accumulatorStack.latest();

        const Color perspectives[2]  = {pos.side_to_move(), ~pos.side_to_move()};
        const auto& accumulation     = accState.accumulation;
        const auto& psqtAccumulation = accState.psqtAccumulation;

        const i32 psqt = (psqtAccumulation[perspectives[0]][bucket]
                          - psqtAccumulation[perspectives[1]][bucket])
                       / 2;

        constexpr IndexType            NumChunks = HalfDimensions / 32;  // 16
        const __m256i                  Zero      = _mm256_setzero_si256();
        [[maybe_unused]] const __m256i One       = _mm256_set1_epi16(InputQA);
        const __m128i                  Inc8      = _mm_set1_epi16(8);
        const __m128i                  Inc16     = _mm_set1_epi16(16);
        __m128i                        base0     = _mm_setzero_si128();
        usize                          count     = 0;

        for (IndexType p = 0; p < 2; ++p)
        {
            const auto* __restrict__ accVec =
              reinterpret_cast<const __m256i*>(accumulation[perspectives[p]].data());
            auto* __restrict__ out = reinterpret_cast<__m256i*>(&output[HalfDimensions * p]);

            for (IndexType j = 0; j < NumChunks; j += 2)
            {
                __m256i s00 = _mm256_load_si256(&accVec[j * 2 + 0]);
                __m256i s01 = _mm256_load_si256(&accVec[j * 2 + 1]);
                __m256i s10 = _mm256_load_si256(&accVec[j * 2 + 2]);
                __m256i s11 = _mm256_load_si256(&accVec[j * 2 + 3]);
                __m256i packed0, packed1;

                if constexpr (IsScrelu)
                {
                    s00     = _mm256_min_epi16(_mm256_max_epi16(s00, Zero), One);
                    s01     = _mm256_min_epi16(_mm256_max_epi16(s01, Zero), One);
                    s10     = _mm256_min_epi16(_mm256_max_epi16(s10, Zero), One);
                    s11     = _mm256_min_epi16(_mm256_max_epi16(s11, Zero), One);
                    s00     = _mm256_srli_epi16(_mm256_mullo_epi16(s00, s00), 9);
                    s01     = _mm256_srli_epi16(_mm256_mullo_epi16(s01, s01), 9);
                    s10     = _mm256_srli_epi16(_mm256_mullo_epi16(s10, s10), 9);
                    s11     = _mm256_srli_epi16(_mm256_mullo_epi16(s11, s11), 9);
                    packed0 = _mm256_packus_epi16(s00, s01);
                    packed1 = _mm256_packus_epi16(s10, s11);
                }
                else
                {
                    packed0 = _mm256_max_epi8(_mm256_packs_epi16(s00, s01), Zero);
                    packed1 = _mm256_max_epi8(_mm256_packs_epi16(s10, s11), Zero);
                }

                _mm256_store_si256(&out[j + 0], packed0);
                _mm256_store_si256(&out[j + 1], packed1);

                const unsigned m0 = static_cast<unsigned>(
                  _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpgt_epi32(packed0, Zero))));
                const unsigned m1 = static_cast<unsigned>(
                  _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpgt_epi32(packed1, Zero))));

                const __m128i off0 = _mm_cvtepu8_epi16(
                  _mm_loadl_epi64(reinterpret_cast<const __m128i*>(Layers::DetailSparse::kNnzTable.idx[m0])));
                _mm_storeu_si128(reinterpret_cast<__m128i*>(&nnz[count]), _mm_add_epi16(base0, off0));
                count += static_cast<usize>(__builtin_popcount(m0));

                const __m128i base1 = _mm_add_epi16(base0, Inc8);
                const __m128i off1  = _mm_cvtepu8_epi16(
                  _mm_loadl_epi64(reinterpret_cast<const __m128i*>(Layers::DetailSparse::kNnzTable.idx[m1])));
                _mm_storeu_si128(reinterpret_cast<__m128i*>(&nnz[count]), _mm_add_epi16(base1, off1));
                count += static_cast<usize>(__builtin_popcount(m1));

                base0 = _mm_add_epi16(base0, Inc16);
            }
        }

        nnzCount = count;
        return psqt;
    }
#endif

    alignas(CacheLineSize) BiasType biases[HalfDimensions];
    alignas(CacheLineSize) WeightType weights[HalfDimensions * InputDimensions];
    alignas(CacheLineSize) PSQTWeightType psqtWeights[PSQTBuckets * InputDimensions];
};

}  // namespace Stockfish::Eval::NNUE

#endif  // #ifndef NNUE_FEATURE_TRANSFORMER_H_INCLUDED
