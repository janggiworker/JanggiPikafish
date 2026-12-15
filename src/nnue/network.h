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

#ifndef NETWORK_H_INCLUDED
#define NETWORK_H_INCLUDED

#include <array>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <iostream>
#include <optional>
#include <string>
#include <string_view>

#include "../misc.h"
#include "../types.h"
#include "nnue_architecture.h"
#include "nnue_common.h"
#include "nnue_feature_transformer.h"
#include "nnue_misc.h"

namespace Stockfish {
class Position;
}

namespace Stockfish::Eval::NNUE {

class AccumulatorStack;
struct AccumulatorCaches;

// Dual-architecture Janggi NNUE Network (auto-detects v20 SCReLU 512-32-32 and v19 CReLU 512-16-32).
// Trivially copyable for Pikafish's NUMA/SHM replication.
class Network {
   public:
    static constexpr u32 HashValueV20 =
      FeatureTransformer::get_hash_value() ^ NetworkV20::get_hash_value();
    static constexpr u32 HashValueV19 =
      FeatureTransformer::get_hash_value_v19() ^ NetworkV19::get_hash_value();

    void load(const std::filesystem::path& rootDirectory,
              std::filesystem::path        evalfilePath,
              EvalFile&                    evalFile);

    std::optional<std::string> load(std::istream& stream);

    void verify(const std::function<void(std::string_view)>& f,
                const EvalFile&                              evalFile,
                std::filesystem::path                        evalfilePath) const;

    Value evaluate(const Position&    pos,
                   AccumulatorStack&  accumulatorStack,
                   AccumulatorCaches& cache,
                   bool               adjusted = true) const;

    NnueEvalTrace trace_evaluate(const Position&    pos,
                                 AccumulatorStack&  accumulatorStack,
                                 AccumulatorCaches& cache) const;

    usize get_content_hash() const;

    bool is_legacy_v19() const { return isLegacyV19Net; }

    FeatureTransformer featureTransformer;
    alignas(CacheLineSize) NetworkV20 networkV20[LayerStacks];
    alignas(CacheLineSize) NetworkV19 networkV19[LayerStacks];
    bool isLegacyV19Net = false;
    bool initialized    = false;

   private:
    void load_external(const std::filesystem::path& dir,
                       const std::filesystem::path& evalfilePath,
                       EvalFile&                    evalFile);

    bool read_header(std::istream& stream, u32* hashValue, std::string* desc) const;
    bool read_parameters(std::istream& stream, std::string& netDescription);
};

}  // namespace Stockfish::Eval::NNUE

template<>
struct std::hash<Stockfish::Eval::NNUE::Network> {
    std::size_t operator()(const Stockfish::Eval::NNUE::Network& network) const noexcept {
        return network.get_content_hash();
    }
};

#endif  // #ifndef NETWORK_H_INCLUDED
