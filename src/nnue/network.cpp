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

#include "network.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <optional>
#include <sstream>
#include <vector>

#include "../misc.h"
#include "../position.h"
#include "../types.h"
#include "nnue_accumulator.h"
#include "nnue_architecture.h"
#include "nnue_common.h"
#include "nnue_misc.h"

namespace Stockfish::Eval::NNUE {

namespace fs = std::filesystem;

namespace Detail {

template<typename T>
bool read_parameters(std::istream& stream, T& reference, u32 expectedHash = T::get_hash_value()) {
    u32 header = read_little_endian<u32>(stream);
    if (!stream || header != expectedHash)
        return false;
    return reference.read_parameters(stream);
}

#if defined(USE_AVX2)
// Register-fused v20 forward pass: L1(Sparse 1024->32) -> ClippedReLU -> L2(32->32) -> ClippedReLU -> L3(32->1)
static inline i32 propagate_v20_fused(const NetworkV20& net,
                                      const TransformedFeatureType* __restrict__ transformedFeatures,
                                      const u16* __restrict__ nnz,
                                      usize nnzCount) {
    const auto& l3 = net;
    const auto& l2 = l3.prev().prev();
    const auto& l1 = l2.prev().prev();

    const auto* input32   = reinterpret_cast<const i32*>(transformedFeatures);
    const auto* l1Weights = l1.raw_weights();
    const auto* l1Biases  = l1.raw_biases();
    const auto* l2Weights = l2.raw_weights();
    const auto* l2Biases  = l2.raw_biases();
    const auto* l3Weights = l3.raw_weights();
    const i32   l3Bias    = l3.raw_biases()[0];

    const __m256i                  Zero256 = _mm256_setzero_si256();
    const __m256i                  Offsets = _mm256_set_epi32(7, 3, 6, 2, 5, 1, 4, 0);
    [[maybe_unused]] const __m256i Ones256 = _mm256_set1_epi16(1);

    auto add_dpbusd_256 = [&](__m256i& dst, __m256i a, __m256i b) {
    #if defined(USE_AVXVNNI)
        dst = _mm256_dpbusd_avx_epi32(dst, a, b);
    #elif defined(USE_VNNI)
        dst = _mm256_dpbusd_epi32(dst, a, b);
    #else
        __m256i p = _mm256_maddubs_epi16(a, b);
        p         = _mm256_madd_epi16(p, Ones256);
        dst       = _mm256_add_epi32(dst, p);
    #endif
    };

    auto relu32_regs = [&](__m256i v0, __m256i v1, __m256i v2, __m256i v3) -> __m256i {
        const __m256i w0 = _mm256_srai_epi16(_mm256_packs_epi32(v0, v1), WeightScaleBits);
        const __m256i w1 = _mm256_srai_epi16(_mm256_packs_epi32(v2, v3), WeightScaleBits);
        return _mm256_permutevar8x32_epi32(_mm256_max_epi8(_mm256_packs_epi16(w0, w1), Zero256),
                                           Offsets);
    };

    const auto* l1BiasVec = reinterpret_cast<const __m256i*>(l1Biases);
    __m256i     a0_0      = _mm256_load_si256(&l1BiasVec[0]);
    __m256i     a0_1      = _mm256_load_si256(&l1BiasVec[1]);
    __m256i     a0_2      = _mm256_load_si256(&l1BiasVec[2]);
    __m256i     a0_3      = _mm256_load_si256(&l1BiasVec[3]);
    __m256i     a1_0      = _mm256_setzero_si256();
    __m256i     a1_1      = _mm256_setzero_si256();
    __m256i     a1_2      = _mm256_setzero_si256();
    __m256i     a1_3      = _mm256_setzero_si256();

    usize k = 0;
    for (; k + 3 < nnzCount; k += 4)
    {
        const u16 c0 = nnz[k + 0], c1 = nnz[k + 1], c2 = nnz[k + 2], c3 = nnz[k + 3];
        {
            const __m256i in0  = _mm256_set1_epi32(input32[c0]);
            const auto*   col0 = reinterpret_cast<const __m256i*>(&l1Weights[usize(c0) * 128]);
            add_dpbusd_256(a0_0, in0, _mm256_load_si256(&col0[0]));
            add_dpbusd_256(a0_1, in0, _mm256_load_si256(&col0[1]));
            add_dpbusd_256(a0_2, in0, _mm256_load_si256(&col0[2]));
            add_dpbusd_256(a0_3, in0, _mm256_load_si256(&col0[3]));
        }
        {
            const __m256i in1  = _mm256_set1_epi32(input32[c1]);
            const auto*   col1 = reinterpret_cast<const __m256i*>(&l1Weights[usize(c1) * 128]);
            add_dpbusd_256(a1_0, in1, _mm256_load_si256(&col1[0]));
            add_dpbusd_256(a1_1, in1, _mm256_load_si256(&col1[1]));
            add_dpbusd_256(a1_2, in1, _mm256_load_si256(&col1[2]));
            add_dpbusd_256(a1_3, in1, _mm256_load_si256(&col1[3]));
        }
        {
            const __m256i in2  = _mm256_set1_epi32(input32[c2]);
            const auto*   col2 = reinterpret_cast<const __m256i*>(&l1Weights[usize(c2) * 128]);
            add_dpbusd_256(a0_0, in2, _mm256_load_si256(&col2[0]));
            add_dpbusd_256(a0_1, in2, _mm256_load_si256(&col2[1]));
            add_dpbusd_256(a0_2, in2, _mm256_load_si256(&col2[2]));
            add_dpbusd_256(a0_3, in2, _mm256_load_si256(&col2[3]));
        }
        {
            const __m256i in3  = _mm256_set1_epi32(input32[c3]);
            const auto*   col3 = reinterpret_cast<const __m256i*>(&l1Weights[usize(c3) * 128]);
            add_dpbusd_256(a1_0, in3, _mm256_load_si256(&col3[0]));
            add_dpbusd_256(a1_1, in3, _mm256_load_si256(&col3[1]));
            add_dpbusd_256(a1_2, in3, _mm256_load_si256(&col3[2]));
            add_dpbusd_256(a1_3, in3, _mm256_load_si256(&col3[3]));
        }
    }
    for (; k < nnzCount; ++k)
    {
        const u16     c0   = nnz[k];
        const __m256i in0  = _mm256_set1_epi32(input32[c0]);
        const auto*   col0 = reinterpret_cast<const __m256i*>(&l1Weights[usize(c0) * 128]);
        add_dpbusd_256(a0_0, in0, _mm256_load_si256(&col0[0]));
        add_dpbusd_256(a0_1, in0, _mm256_load_si256(&col0[1]));
        add_dpbusd_256(a0_2, in0, _mm256_load_si256(&col0[2]));
        add_dpbusd_256(a0_3, in0, _mm256_load_si256(&col0[3]));
    }

    const __m256i r1 = relu32_regs(_mm256_add_epi32(a0_0, a1_0), _mm256_add_epi32(a0_1, a1_1),
                                   _mm256_add_epi32(a0_2, a1_2), _mm256_add_epi32(a0_3, a1_3));

    const __m256i r1_lo     = _mm256_permute2x128_si256(r1, r1, 0x00);
    const __m256i r1_hi     = _mm256_permute2x128_si256(r1, r1, 0x11);
    const auto*   l2BiasVec = reinterpret_cast<const __m256i*>(l2Biases);
    __m256i       b0_0      = _mm256_load_si256(&l2BiasVec[0]);
    __m256i       b0_1      = _mm256_load_si256(&l2BiasVec[1]);
    __m256i       b0_2      = _mm256_load_si256(&l2BiasVec[2]);
    __m256i       b0_3      = _mm256_load_si256(&l2BiasVec[3]);
    __m256i       b1_0      = _mm256_setzero_si256();
    __m256i       b1_1      = _mm256_setzero_si256();
    __m256i       b1_2      = _mm256_setzero_si256();
    __m256i       b1_3      = _mm256_setzero_si256();

    auto l2_step = [&](__m256i& d0, __m256i& d1, __m256i& d2, __m256i& d3, __m256i inV, int idx) {
        const auto* col = reinterpret_cast<const __m256i*>(&l2Weights[idx * 128]);
        add_dpbusd_256(d0, inV, _mm256_load_si256(&col[0]));
        add_dpbusd_256(d1, inV, _mm256_load_si256(&col[1]));
        add_dpbusd_256(d2, inV, _mm256_load_si256(&col[2]));
        add_dpbusd_256(d3, inV, _mm256_load_si256(&col[3]));
    };
    l2_step(b0_0, b0_1, b0_2, b0_3, _mm256_shuffle_epi32(r1_lo, _MM_SHUFFLE(0, 0, 0, 0)), 0);
    l2_step(b1_0, b1_1, b1_2, b1_3, _mm256_shuffle_epi32(r1_lo, _MM_SHUFFLE(1, 1, 1, 1)), 1);
    l2_step(b0_0, b0_1, b0_2, b0_3, _mm256_shuffle_epi32(r1_lo, _MM_SHUFFLE(2, 2, 2, 2)), 2);
    l2_step(b1_0, b1_1, b1_2, b1_3, _mm256_shuffle_epi32(r1_lo, _MM_SHUFFLE(3, 3, 3, 3)), 3);
    l2_step(b0_0, b0_1, b0_2, b0_3, _mm256_shuffle_epi32(r1_hi, _MM_SHUFFLE(0, 0, 0, 0)), 4);
    l2_step(b1_0, b1_1, b1_2, b1_3, _mm256_shuffle_epi32(r1_hi, _MM_SHUFFLE(1, 1, 1, 1)), 5);
    l2_step(b0_0, b0_1, b0_2, b0_3, _mm256_shuffle_epi32(r1_hi, _MM_SHUFFLE(2, 2, 2, 2)), 6);
    l2_step(b1_0, b1_1, b1_2, b1_3, _mm256_shuffle_epi32(r1_hi, _MM_SHUFFLE(3, 3, 3, 3)), 7);

    const __m256i r2 = relu32_regs(_mm256_add_epi32(b0_0, b1_0), _mm256_add_epi32(b0_1, b1_1),
                                   _mm256_add_epi32(b0_2, b1_2), _mm256_add_epi32(b0_3, b1_3));

    __m256i sum = _mm256_setzero_si256();
    add_dpbusd_256(sum, r2, _mm256_load_si256(reinterpret_cast<const __m256i*>(l3Weights)));
    __m128i s128 = _mm_add_epi32(_mm256_castsi256_si128(sum), _mm256_extracti128_si256(sum, 1));
    s128         = _mm_add_epi32(s128, _mm_unpackhi_epi64(s128, s128));
    s128         = _mm_add_epi32(s128, _mm_shuffle_epi32(s128, _MM_SHUFFLE(2, 3, 0, 1)));
    return _mm_cvtsi128_si32(s128) + l3Bias;
}

// Register-fused v19 forward pass: L1(Sparse 1024->16) -> ClippedReLU -> L2(16->32) -> ClippedReLU -> L3(32->1)
static inline i32 propagate_v19_fused(const NetworkV19& net,
                                      const TransformedFeatureType* __restrict__ transformedFeatures,
                                      const u16* __restrict__ nnz,
                                      usize nnzCount) {
    const auto& l3 = net;
    const auto& l2 = l3.prev().prev();
    const auto& l1 = l2.prev().prev();

    const auto* input32   = reinterpret_cast<const i32*>(transformedFeatures);
    const auto* l1Weights = l1.raw_weights();
    const auto* l1Biases  = l1.raw_biases();
    const auto* l2Weights = l2.raw_weights();
    const auto* l2Biases  = l2.raw_biases();
    const auto* l3Weights = l3.raw_weights();
    const i32   l3Bias    = l3.raw_biases()[0];

    const __m256i                  Zero256 = _mm256_setzero_si256();
    const __m256i                  Offsets = _mm256_set_epi32(7, 3, 6, 2, 5, 1, 4, 0);
    [[maybe_unused]] const __m256i Ones256 = _mm256_set1_epi16(1);

    auto add_dpbusd_256 = [&](__m256i& dst, __m256i a, __m256i b) {
    #if defined(USE_AVXVNNI)
        dst = _mm256_dpbusd_avx_epi32(dst, a, b);
    #elif defined(USE_VNNI)
        dst = _mm256_dpbusd_epi32(dst, a, b);
    #else
        __m256i p = _mm256_maddubs_epi16(a, b);
        p         = _mm256_madd_epi16(p, Ones256);
        dst       = _mm256_add_epi32(dst, p);
    #endif
    };

    auto relu32_regs = [&](__m256i v0, __m256i v1, __m256i v2, __m256i v3) -> __m256i {
        const __m256i w0 = _mm256_srai_epi16(_mm256_packs_epi32(v0, v1), WeightScaleBits);
        const __m256i w1 = _mm256_srai_epi16(_mm256_packs_epi32(v2, v3), WeightScaleBits);
        return _mm256_permutevar8x32_epi32(_mm256_max_epi8(_mm256_packs_epi16(w0, w1), Zero256),
                                           Offsets);
    };

    const auto* l1BiasVec = reinterpret_cast<const __m256i*>(l1Biases);
    __m256i     a0_0      = _mm256_load_si256(&l1BiasVec[0]);
    __m256i     a0_1      = _mm256_load_si256(&l1BiasVec[1]);
    __m256i     a1_0      = _mm256_setzero_si256();
    __m256i     a1_1      = _mm256_setzero_si256();

    usize k = 0;
    for (; k + 3 < nnzCount; k += 4)
    {
        const u16 c0 = nnz[k + 0], c1 = nnz[k + 1], c2 = nnz[k + 2], c3 = nnz[k + 3];
        {
            const __m256i in0  = _mm256_set1_epi32(input32[c0]);
            const auto*   col0 = reinterpret_cast<const __m256i*>(&l1Weights[usize(c0) * 64]);
            add_dpbusd_256(a0_0, in0, _mm256_load_si256(&col0[0]));
            add_dpbusd_256(a0_1, in0, _mm256_load_si256(&col0[1]));
        }
        {
            const __m256i in1  = _mm256_set1_epi32(input32[c1]);
            const auto*   col1 = reinterpret_cast<const __m256i*>(&l1Weights[usize(c1) * 64]);
            add_dpbusd_256(a1_0, in1, _mm256_load_si256(&col1[0]));
            add_dpbusd_256(a1_1, in1, _mm256_load_si256(&col1[1]));
        }
        {
            const __m256i in2  = _mm256_set1_epi32(input32[c2]);
            const auto*   col2 = reinterpret_cast<const __m256i*>(&l1Weights[usize(c2) * 64]);
            add_dpbusd_256(a0_0, in2, _mm256_load_si256(&col2[0]));
            add_dpbusd_256(a0_1, in2, _mm256_load_si256(&col2[1]));
        }
        {
            const __m256i in3  = _mm256_set1_epi32(input32[c3]);
            const auto*   col3 = reinterpret_cast<const __m256i*>(&l1Weights[usize(c3) * 64]);
            add_dpbusd_256(a1_0, in3, _mm256_load_si256(&col3[0]));
            add_dpbusd_256(a1_1, in3, _mm256_load_si256(&col3[1]));
        }
    }
    for (; k < nnzCount; ++k)
    {
        const u16     c0   = nnz[k];
        const __m256i in0  = _mm256_set1_epi32(input32[c0]);
        const auto*   col0 = reinterpret_cast<const __m256i*>(&l1Weights[usize(c0) * 64]);
        add_dpbusd_256(a0_0, in0, _mm256_load_si256(&col0[0]));
        add_dpbusd_256(a0_1, in0, _mm256_load_si256(&col0[1]));
    }

    // ReLU of 16 outputs into lower 128-bit lane, then broadcast to both lanes
    const __m256i r1    = relu32_regs(_mm256_add_epi32(a0_0, a1_0), _mm256_add_epi32(a0_1, a1_1),
                                      Zero256, Zero256);
    const __m256i r1_lo = _mm256_permute2x128_si256(r1, r1, 0x00);

    const auto* l2BiasVec = reinterpret_cast<const __m256i*>(l2Biases);
    __m256i     b0_0      = _mm256_load_si256(&l2BiasVec[0]);
    __m256i     b0_1      = _mm256_load_si256(&l2BiasVec[1]);
    __m256i     b0_2      = _mm256_load_si256(&l2BiasVec[2]);
    __m256i     b0_3      = _mm256_load_si256(&l2BiasVec[3]);
    __m256i     b1_0      = _mm256_setzero_si256();
    __m256i     b1_1      = _mm256_setzero_si256();
    __m256i     b1_2      = _mm256_setzero_si256();
    __m256i     b1_3      = _mm256_setzero_si256();

    auto l2_step = [&](__m256i& d0, __m256i& d1, __m256i& d2, __m256i& d3, __m256i inV, int idx) {
        const auto* col = reinterpret_cast<const __m256i*>(&l2Weights[idx * 128]);
        add_dpbusd_256(d0, inV, _mm256_load_si256(&col[0]));
        add_dpbusd_256(d1, inV, _mm256_load_si256(&col[1]));
        add_dpbusd_256(d2, inV, _mm256_load_si256(&col[2]));
        add_dpbusd_256(d3, inV, _mm256_load_si256(&col[3]));
    };
    l2_step(b0_0, b0_1, b0_2, b0_3, _mm256_shuffle_epi32(r1_lo, _MM_SHUFFLE(0, 0, 0, 0)), 0);
    l2_step(b1_0, b1_1, b1_2, b1_3, _mm256_shuffle_epi32(r1_lo, _MM_SHUFFLE(1, 1, 1, 1)), 1);
    l2_step(b0_0, b0_1, b0_2, b0_3, _mm256_shuffle_epi32(r1_lo, _MM_SHUFFLE(2, 2, 2, 2)), 2);
    l2_step(b1_0, b1_1, b1_2, b1_3, _mm256_shuffle_epi32(r1_lo, _MM_SHUFFLE(3, 3, 3, 3)), 3);

    const __m256i r2 = relu32_regs(_mm256_add_epi32(b0_0, b1_0), _mm256_add_epi32(b0_1, b1_1),
                                   _mm256_add_epi32(b0_2, b1_2), _mm256_add_epi32(b0_3, b1_3));

    __m256i sum = _mm256_setzero_si256();
    add_dpbusd_256(sum, r2, _mm256_load_si256(reinterpret_cast<const __m256i*>(l3Weights)));
    __m128i s128 = _mm_add_epi32(_mm256_castsi256_si128(sum), _mm256_extracti128_si256(sum, 1));
    s128         = _mm_add_epi32(s128, _mm_unpackhi_epi64(s128, s128));
    s128         = _mm_add_epi32(s128, _mm_shuffle_epi32(s128, _MM_SHUFFLE(2, 3, 0, 1)));
    return _mm_cvtsi128_si32(s128) + l3Bias;
}
#endif

}  // namespace Detail

void Network::load(const fs::path& rootDirectory, fs::path evalfilePath, EvalFile& evalFile) {
    std::vector<fs::path> dirs = {fs::path{}, rootDirectory};

    if (evalfilePath.empty() || evalfilePath == "<empty>")
        evalfilePath = evalFile.defaultName;

    for (const auto& directory : dirs)
        if (evalFile.current != evalfilePath)
            load_external(directory, evalfilePath, evalFile);

    // Fallback: if no network is loaded yet and requested path failed, try default v20 then v19
    if (!evalFile.current.has_value())
    {
        for (const fs::path& fallback :
             {fs::path(evalFile.defaultName), fs::path("janggimodern-19.nnue")})
            for (const auto& directory : dirs)
                if (!evalFile.current.has_value())
                    load_external(directory, fallback, evalFile);
    }
}

Value Network::evaluate(const Position&    pos,
                        AccumulatorStack&  accumulatorStack,
                        AccumulatorCaches& cache,
                        bool               adjusted) const {

    constexpr u64 alignment = CacheLineSize;
    alignas(alignment) TransformedFeatureType transformedFeatures[FeatureTransformer::BufferSize];
    ASSERT_ALIGNED(transformedFeatures, alignment);

    const int   pc     = pos.count<ALL_PIECES>();
    const int   pcIdx  = std::max(pc - 1, 0);
    const usize bucket = static_cast<usize>(std::min(pcIdx >> 2, 7));

    int materialist;
    int positional;

#if defined(USE_AVX2)
    alignas(alignment) u16 nnz[(FeatureTransformer::OutputDimensions / 4) + 16];
    usize                  nnzCount = 0;
    if (__builtin_expect(!isLegacyV19Net, 1))
    {
        materialist = featureTransformer.transform_with_nnz<true>(
          pos, accumulatorStack, cache, transformedFeatures, int(bucket), nnz, nnzCount);
        positional =
          Detail::propagate_v20_fused(networkV20[bucket], transformedFeatures, nnz, nnzCount);
    }
    else
    {
        materialist = featureTransformer.transform_with_nnz<false>(
          pos, accumulatorStack, cache, transformedFeatures, int(bucket), nnz, nnzCount);
        positional =
          Detail::propagate_v19_fused(networkV19[bucket], transformedFeatures, nnz, nnzCount);
    }
#else
    constexpr usize MaxBuf =
      NetworkV20::BufferSize >= NetworkV19::BufferSize ? NetworkV20::BufferSize : NetworkV19::BufferSize;
    alignas(alignment) char buffer[MaxBuf];
    if (__builtin_expect(!isLegacyV19Net, 1))
    {
        materialist = featureTransformer.transform<true>(pos, accumulatorStack, cache,
                                                         transformedFeatures, int(bucket));
        positional  = networkV20[bucket].propagate(transformedFeatures, buffer)[0];
    }
    else
    {
        materialist = featureTransformer.transform<false>(pos, accumulatorStack, cache,
                                                          transformedFeatures, int(bucket));
        positional  = networkV19[bucket].propagate(transformedFeatures, buffer)[0];
    }
#endif

    // Exact match to Fairy-Stockfish evaluate_nnue.cpp:446-454
    // (BishopValueMg - KnightValueMg = 825 - 781 = 44)
    const int delta_npm     = std::abs(pos.non_pawn_material(WHITE) - pos.non_pawn_material(BLACK));
    const int entertainment = (adjusted && delta_npm <= 44 ? 7 : 0);

    const int A   = 128 - entertainment;
    const int B   = 128 + entertainment;
    const int sum = (A * materialist + B * positional) / 128;

    return static_cast<Value>(sum / OutputScale);
}

void Network::verify(const std::function<void(std::string_view)>& f,
                     const EvalFile&                              evalFile,
                     fs::path                                     evalfilePath) const {
    if (evalfilePath.empty() || evalfilePath == "<empty>")
        evalfilePath = evalFile.defaultName;

    if (evalFile.current != evalfilePath)
    {
        if (evalFile.current.has_value() && initialized)
        {
            if (f)
            {
                const char* arch = isLegacyV19Net ? "v19 CReLU (10530 -> 512x2 -> 16 -> 32 -> 1)"
                                                  : "v20 SCReLU (10530 -> 512x2 -> 32 -> 32 -> 1)";
                f("WARNING: Failed to load '" + evalfilePath.string()
                  + "'; keeping NNUE evaluation using " + evalFile.current->string() + " [" + arch
                  + "] enabled");
            }
            return;
        }

        if (f)
        {
            std::string msg =
              "ERROR: Compatible Janggi NNUE network (v20 or v19) must be loaded.\n"
              "ERROR: Failed to load '" + evalfilePath.string() + "'.\n"
              "ERROR: Set UCI option EvalFile to a valid janggimodern-20.nnue or janggimodern-19.nnue.\n";
            f(msg);
        }
        exit(EXIT_FAILURE);
    }

    if (f)
    {
        const char* arch = isLegacyV19Net ? "v19 CReLU (10530 -> 512x2 -> 16 -> 32 -> 1)"
                                          : "v20 SCReLU (10530 -> 512x2 -> 32 -> 32 -> 1)";
        f("NNUE evaluation using " + evalfilePath.string() + " [" + arch + "] enabled");
    }
}

NnueEvalTrace Network::trace_evaluate(const Position&    pos,
                                      AccumulatorStack&  accumulatorStack,
                                      AccumulatorCaches& cache) const {
    constexpr u64 alignment = CacheLineSize;
    constexpr usize MaxBuf =
      NetworkV20::BufferSize >= NetworkV19::BufferSize ? NetworkV20::BufferSize : NetworkV19::BufferSize;
    alignas(alignment) TransformedFeatureType transformedFeatures[FeatureTransformer::BufferSize];
    alignas(alignment) char                   buffer[MaxBuf];

    NnueEvalTrace t{};
    t.correctBucket = static_cast<usize>(std::min(std::max(pos.count<ALL_PIECES>() - 1, 0) >> 2, 7));
    t.layerStacks   = LayerStacks;

    for (usize bucket = 0; bucket < LayerStacks; ++bucket)
    {
        int materialist, positional;
        if (!isLegacyV19Net)
        {
            materialist = featureTransformer.transform<true>(pos, accumulatorStack, cache,
                                                             transformedFeatures, int(bucket));
            positional  = networkV20[bucket].propagate(transformedFeatures, buffer)[0];
        }
        else
        {
            materialist = featureTransformer.transform<false>(pos, accumulatorStack, cache,
                                                              transformedFeatures, int(bucket));
            positional  = networkV19[bucket].propagate(transformedFeatures, buffer)[0];
        }
        t.psqt[bucket]       = static_cast<Value>(materialist / OutputScale);
        t.positional[bucket] = static_cast<Value>(positional / OutputScale);
    }

    return t;
}

void Network::load_external(const fs::path& dir, const fs::path& evalfilePath, EvalFile& evalFile) {
    std::stringstream stream(read_compressed_nnue(dir / evalfilePath));
    if (stream.peek() == std::char_traits<char>::eof())
        return;

    auto description = load(stream);

    if (description.has_value())
    {
        evalFile.current        = evalfilePath;
        evalFile.netDescription = description.value();
    }
}

std::optional<std::string> Network::load(std::istream& stream) {
    std::string description;
    if (!read_parameters(stream, description))
        return std::nullopt;
    initialized = true;
    return description;
}

usize Network::get_content_hash() const {
    if (!initialized)
        return 0;

    usize h = 0;
    hash_combine(h, featureTransformer.get_content_hash());
    hash_combine(h, usize(isLegacyV19Net));
    if (!isLegacyV19Net)
        hash_combine(h, get_raw_data_hash(networkV20, LayerStacks));
    else
        hash_combine(h, get_raw_data_hash(networkV19, LayerStacks));
    return h;
}

bool Network::read_header(std::istream& stream, u32* hashValue, std::string* desc) const {
    u32 version = read_little_endian<u32>(stream);
    *hashValue  = read_little_endian<u32>(stream);
    u32 size    = read_little_endian<u32>(stream);
    if (!stream || version != Version)
        return false;

    desc->resize(size);
    if (size > 0)
        stream.read(&(*desc)[0], size);
    return !stream.fail();
}

bool Network::read_parameters(std::istream& stream, std::string& netDescription) {
    u32 hashValue = 0;
    if (!read_header(stream, &hashValue, &netDescription))
        return false;

    if (hashValue == HashValueV20)
    {
        isLegacyV19Net = false;
        if (!Detail::read_parameters(stream, featureTransformer,
                                     FeatureTransformer::get_hash_value()))
            return false;
        for (usize i = 0; i < LayerStacks; ++i)
            if (!Detail::read_parameters(stream, networkV20[i]))
                return false;
    }
    else if (hashValue == HashValueV19)
    {
        isLegacyV19Net = true;
        if (!Detail::read_parameters(stream, featureTransformer,
                                     FeatureTransformer::get_hash_value_v19()))
            return false;
        for (usize i = 0; i < LayerStacks; ++i)
            if (!Detail::read_parameters(stream, networkV19[i]))
                return false;
    }
    else
        return false;

    return stream && stream.peek() == std::ios::traits_type::eof();
}

}  // namespace Stockfish::Eval::NNUE
