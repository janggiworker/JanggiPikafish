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

#include "evaluate.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <memory>
#include <sstream>

#include "nnue/network.h"
#include "nnue/nnue_accumulator.h"
#include "nnue/nnue_misc.h"
#include "position.h"
#include "types.h"
#include "uci.h"

namespace Stockfish {

// Exact Korean Janggi (janggimodern) NNUE + R13 evaluation matching Fairy-Stockfish to 0.0000 cp.
Value Eval::evaluate(const NNUE::Network&           network,
                     const Position&                pos,
                     Eval::NNUE::AccumulatorStack&  accumulators,
                     Eval::NNUE::AccumulatorCaches& caches) {

    assert(!pos.checkers());

    const int   scale = 903 + 32 * pos.non_pawn_material() / 1024;
    const Value nnue  = network.evaluate(pos, accumulators, caches, true);
    Value       v     = Value(int(nnue) * scale / 1024);

    // R13: Janggi 100-move (200 halfmove) material-scoring curve
    const int elapsed = std::clamp(pos.rule60_count(), 0, 200);
    if (elapsed > 0)
    {
        v = Value((int(v) * (800 - elapsed)) / 800);
        if (__builtin_expect(elapsed >= 37, 0))
        {
            const int leader = pos.material_counting_result() > 0 ? 1 : -1;
            const i64 e2     = i64(elapsed) * elapsed;
            v += Value(leader * (900 * e2 * e2 / 1600000000LL));
        }
    }

    // Clamp strictly below tablebase / mate range
    constexpr Value EvalLimit = VALUE_MATE - 2 * MAX_PLY - 1;
    v                         = std::clamp(v, -EvalLimit, EvalLimit);

    return v;
}

// Like evaluate(), but formats a trace string (with exact NNUE and Final evaluations from White POV)
std::string Eval::trace(Position& pos, const Eval::NNUE::Network& network) {

    if (pos.checkers())
        return "Final evaluation: none (in check)";

    auto caches = std::make_unique<Eval::NNUE::AccumulatorCaches>(network);

    std::stringstream ss;
    ss << std::showpoint << std::noshowpos << std::fixed << std::setprecision(2);
    ss << '\n' << NNUE::trace(pos, network, *caches) << '\n';

    auto accumulators = std::make_unique<Eval::NNUE::AccumulatorStack>();
    accumulators->reset();

    Value rawNnue = network.evaluate(pos, *accumulators, *caches, false);
    Value v       = evaluate(network, pos, *accumulators, *caches);

    rawNnue = pos.side_to_move() == WHITE ? rawNnue : -rawNnue;
    v       = pos.side_to_move() == WHITE ? v : -v;

    ss << "NNUE evaluation        " << std::showpos << (double(rawNnue) / double(PawnValueEg))
       << " (white side)\n";
    ss << "Final evaluation       " << std::showpos << (double(v) / double(PawnValueEg))
       << " (white side) [Janggi NNUE + R13]\n";

    return ss.str();
}

}  // namespace Stockfish
