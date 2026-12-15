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

// Dual Janggi NNUE architecture:
//   v20: 512x2 SCReLU(QA=255) -> 32 Sparse -> 32 -> 1 (8 LayerStacks / 8 PSQTBuckets)
//   v19: 512x2 CReLU(QA=127)  -> 16 Sparse -> 32 -> 1 (8 LayerStacks / 8 PSQTBuckets)

#ifndef NNUE_ARCHITECTURE_H_INCLUDED
#define NNUE_ARCHITECTURE_H_INCLUDED

#include <type_traits>

#include "features/half_ka_v2_janggi.h"
#include "layers/affine_transform.h"
#include "layers/affine_transform_sparse_input.h"
#include "layers/clipped_relu.h"
#include "layers/input_slice.h"
#include "nnue_common.h"

namespace Stockfish::Eval::NNUE {

using FeatureSet = Features::HalfKAv2Janggi;

constexpr IndexType TransformedFeatureDimensions = 512;
constexpr IndexType PSQTBuckets                  = 8;
constexpr IndexType LayerStacks                  = 8;

namespace Layers {

using InputLayer = InputSlice<TransformedFeatureDimensions * 2>;

// Primary v20 network: 512x2 SCReLU(QA=255) -> 32 Sparse -> 32 -> 1
using HiddenLayer1 = ClippedReLU<AffineTransformSparseInput<InputLayer, 32, true>>;
using HiddenLayer2 = ClippedReLU<AffineTransform<HiddenLayer1, 32>>;
using OutputLayer  = AffineTransform<HiddenLayer2, 1>;

// Legacy v19 network: 512x2 CReLU(QA=127) -> 16 Sparse -> 32 -> 1
using HiddenLayer1V19 = ClippedReLU<AffineTransformSparseInput<InputLayer, 16, true>>;
using HiddenLayer2V19 = ClippedReLU<AffineTransform<HiddenLayer1V19, 32>>;
using OutputLayerV19  = AffineTransform<HiddenLayer2V19, 1>;

}  // namespace Layers

using NetworkV20 = Layers::OutputLayer;
using NetworkV19 = Layers::OutputLayerV19;

static_assert(TransformedFeatureDimensions % MaxSimdWidth == 0, "");
static_assert(NetworkV20::OutputDimensions == 1, "");
static_assert(NetworkV19::OutputDimensions == 1, "");

}  // namespace Stockfish::Eval::NNUE

#endif  // #ifndef NNUE_ARCHITECTURE_H_INCLUDED
