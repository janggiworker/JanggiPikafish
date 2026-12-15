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

#ifndef UCI_H_INCLUDED
#define UCI_H_INCLUDED

#include <atomic>
#include <condition_variable>
#include <functional>
#include <iostream>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>

#include "engine.h"
#include "misc.h"
#include "search.h"

namespace Stockfish {

class Position;
class Move;
class Score;
enum Square : u8;
using Value = int;

constexpr auto StartFEN = "rnba1abnr/4k4/1c5c1/p1p1p1p1p/9/9/P1P1P1P1P/1C5C1/4K4/RNBA1ABNR w - - 0 1";

class UCIEngine {
   public:
    UCIEngine(CommandLine cli);
    ~UCIEngine();

    void loop();

    static int         to_cp(Value v, const Position& pos);
    static std::string format_score(const Score& s);
    static std::string format_xboard_score(const Score& s);
    static std::string square(Square s);
    static std::string move(Move m);
    static std::string wdl(Value v, const Position& pos);
    static std::string to_lower(std::string str);
    static Move        to_move(const Position& pos, std::string str);

    Search::LimitsType parse_limits(std::istream& is);

    auto& engine_options() { return engine.get_options(); }

   private:
    Engine      engine;
    CommandLine cli;
    std::string currentCmd;

    static void print_info_string(std::string_view str);

    void go(std::istringstream& is);
    void bench(std::istream& args);
    void benchmark(std::istream& args);
    void position(std::istringstream& is);
    void setoption(std::istringstream& is);
    void apply_idle(const std::function<void()>& mutate);
    u64  perft(const Search::LimitsType&);

    static void on_update_no_moves(const Engine::InfoShort& info);
    static void on_update_full(const Engine::InfoFull& info, bool showWDL);
    static void on_iter(const Engine::InfoIter& info);
    static void on_bestmove(std::string_view bestmove, std::string_view ponder);

    void init_search_update_listeners();

    // XBoard/CECP protocol state & handlers
    void process_xboard_command(std::string token, std::istringstream& is);
    bool stop_xboard(bool abort = true);
    void go_xboard(Search::LimitsType lim, bool moveAfter);
    void ensure_xboard_ponder_thread();

    Search::LimitsType      xbLimits{};
    Color                   xbPlayColor        = COLOR_NB;
    bool                    xbPost             = true;
    bool                    xbAnalyze          = false;
    bool                    xbMoveAfterSearch  = false;
    bool                    xbPondering        = false;
    Move                    xbPonderMove       = Move::none();
    std::atomic<bool>       xbAborted{true};
    std::mutex              xbStateMutex;
    std::mutex              xbPonderMutex;
    std::condition_variable xbPonderCv;
    std::string             xbPendingPonder;
    bool                    xbPonderThreadExit = false;
    std::thread             xbPonderThread;

    [[noreturn]] void terminate_on_critical_error(const std::string& message);
};

}  // namespace Stockfish

#endif  // #ifndef UCI_H_INCLUDED
