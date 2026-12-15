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

#include "uci.h"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <initializer_list>
#include <iterator>
#include <optional>
#include <sstream>
#include <string_view>
#include <filesystem>
#include <utility>
#include <variant>
#include <vector>

#include "benchmark.h"
#include "engine.h"
#include "memory.h"
#include "movegen.h"
#include "position.h"
#include "score.h"
#include "search.h"
#include "types.h"
#include "ucioption.h"

namespace Stockfish {

using Time = std::chrono::steady_clock;
using ms   = std::chrono::milliseconds;

constexpr auto BenchmarkCommand = "speedtest";

template<typename... Ts>
struct overload: Ts... {
    using Ts::operator()...;
};

template<typename... Ts>
overload(Ts...) -> overload<Ts...>;

void UCIEngine::print_info_string(std::string_view str) {
    sync_cout_start();
    const char* prefix = (CurrentProtocol == XBOARD_PROTOCOL) ? "# " : "info string ";
    for (auto& line : split(str, "\n"))
        if (!is_whitespace(line))
            std::cout << prefix << line << '\n';
    sync_cout_end();
}

UCIEngine::UCIEngine(CommandLine cli_) :
    engine(cli_.argc > 0 ? std::optional{path_from_utf8(cli_.argv[0])} : std::nullopt),
    cli(std::move(cli_)) {

    engine.get_options().add_info_listener([](const std::optional<std::string>& str) {
        if (str.has_value())
            print_info_string(*str);
    });

    init_search_update_listeners();
}

UCIEngine::~UCIEngine() {
    {
        std::lock_guard<std::mutex> lock(xbStateMutex);
        stop_xboard(true);
    }
    if (xbPonderThread.joinable())
    {
        {
            std::lock_guard<std::mutex> lock(xbPonderMutex);
            xbPonderThreadExit = true;
            xbPendingPonder.clear();
        }
        xbPonderCv.notify_one();
        xbPonderThread.join();
    }
}

void UCIEngine::ensure_xboard_ponder_thread() {
    if (xbPonderThread.joinable())
        return;

    xbPonderThread = std::thread([this]() {
        while (true)
        {
            {
                std::unique_lock<std::mutex> lock(xbPonderMutex);
                xbPonderCv.wait(lock, [this]() {
                    return xbPonderThreadExit || !xbPendingPonder.empty();
                });
                if (xbPonderThreadExit)
                    return;
            }

            // Wait for the previous search thread to finish without holding xbStateMutex
            engine.wait_for_search_finished();

            std::lock_guard<std::mutex> stateLock(xbStateMutex);
            std::string                 ponderStr;
            {
                std::lock_guard<std::mutex> lock(xbPonderMutex);
                if (xbPonderThreadExit || xbPendingPonder.empty())
                    continue;
                ponderStr = std::move(xbPendingPonder);
                xbPendingPonder.clear();
            }

            if (CurrentProtocol != XBOARD_PROTOCOL || xbAnalyze || xbPondering
                || !bool(engine.get_options()["Ponder"]) || xbPlayColor == COLOR_NB)
                continue;

            Move pm = to_move(engine.get_position(), ponderStr);
            if (pm != Move::none())
            {
                sync_cout << "Hint: " << move(pm) << sync_endl;
                engine.apply_move(pm);
                xbPonderMove           = pm;
                xbPondering            = true;
                Search::LimitsType plim = xbLimits;
                plim.ponderMode        = true;
                go_xboard(plim, true);
            }
        }
    });
}

void UCIEngine::init_search_update_listeners() {
    engine.set_on_iter([](const auto& i) {
        if (CurrentProtocol != XBOARD_PROTOCOL)
            on_iter(i);
    });
    engine.set_on_update_no_moves([](const auto& i) {
        if (CurrentProtocol != XBOARD_PROTOCOL)
            on_update_no_moves(i);
    });
    engine.set_on_update_full([this](const auto& i) {
        if (CurrentProtocol == XBOARD_PROTOCOL)
        {
            if (xbPost)
                sync_cout << i.depth << " " << format_xboard_score(i.score) << " "
                          << (i.timeMs / 10) << " " << i.nodes << " " << i.selDepth << " " << i.nps
                          << " " << i.tbHits << "\t " << i.pv << sync_endl;
        }
        else
            on_update_full(i, engine.get_options()["UCI_ShowWDL"]);
    });
    engine.set_on_start([]() {});
    engine.set_on_bestmove([this](const auto& bm, const auto& p) {
        if (CurrentProtocol == XBOARD_PROTOCOL)
        {
            if (!xbAborted.exchange(true) && xbMoveAfterSearch && !xbAnalyze)
            {
                xbMoveAfterSearch = false;
                if (bm == "(none)")
                {
                    const Position& curPos = engine.get_position();
                    if (curPos.checkers())
                        sync_cout << (curPos.side_to_move() == WHITE ? "0-1 {Black wins}"
                                                                     : "1-0 {White wins}")
                                  << sync_endl;
                    else
                        sync_cout << "1/2-1/2 {Draw}" << sync_endl;
                }
                else
                {
                    Move m = to_move(engine.get_position(), std::string(bm));
                    if (m != Move::none())
                        engine.apply_move(m);
                    sync_cout << "move " << bm << sync_endl;

                    if (bool(engine.get_options()["Ponder"]) && !p.empty() && p != "(none)")
                    {
                        {
                            std::lock_guard<std::mutex> lock(xbPonderMutex);
                            xbPendingPonder = std::string(p);
                        }
                        xbPonderCv.notify_one();
                    }
                }
            }
        }
        else
            on_bestmove(bm, p);
    });
    engine.set_on_verify_network([](const auto& s) { print_info_string(s); });
}

void UCIEngine::loop() {
    set_console_utf8();
    std::string token, cmd;

    for (int i = 1; i < cli.argc; ++i)
        cmd += std::string(cli.argv[i]) + " ";

    do
    {
        if (cli.argc == 1
            && !getline(std::cin, cmd))  // Wait for an input or an end-of-file (EOF) indication
            cmd = "quit";

        currentCmd = cmd;
        std::istringstream is(cmd);

        token.clear();  // Avoid a stale if getline() returns nothing or a blank line
        is >> token;

        if (token == "quit" || token == "stop")
        {
            if (CurrentProtocol == XBOARD_PROTOCOL)
            {
                std::lock_guard<std::mutex> lock(xbStateMutex);
                stop_xboard(true);
            }
            else
                engine.stop();
        }

        // The GUI sends 'ponderhit' to tell that the user has played the expected move.
        // So, 'ponderhit' is sent if pondering was done on the same move that the user
        // has played. The search should continue, but should also switch from pondering
        // to the normal search.
        else if (token == "ponderhit")
            engine.set_ponderhit(false);

        else if (token == "uci")
        {
            CurrentProtocol = UCI_PROTOCOL;
            sync_cout << "id name " << engine_info(true) << "\n"
                      << engine.get_options() << sync_endl;

            sync_cout << "uciok" << sync_endl;
        }
        else if (token == "xboard")
        {
            std::lock_guard<std::mutex> lock(xbStateMutex);
            stop_xboard(true);
            CurrentProtocol   = XBOARD_PROTOCOL;
            xbLimits          = {};
            xbPlayColor       = BLACK;
            xbPost            = true;
            xbAnalyze         = false;
            xbMoveAfterSearch = false;
            xbPondering       = false;
            xbPonderMove      = Move::none();
            engine.set_position(StartFEN, {});
            ensure_xboard_ponder_thread();
        }
        else if (CurrentProtocol == XBOARD_PROTOCOL)
        {
            if (!token.empty() && token[0] != '#')
                process_xboard_command(token, is);
        }

        else if (token == "setoption")
            setoption(is);
        else if (token == "go")
        {
            // send info strings after the go command is sent for old GUIs and python-chess
            print_info_string(engine.numa_config_information_as_string());
            print_info_string(engine.thread_allocation_information_as_string());
            go(is);
        }
        else if (token == "position")
            position(is);
        else if (token == "ucinewgame")
            engine.search_clear();
        else if (token == "isready")
            sync_cout << "readyok" << sync_endl;

        // Add custom non-UCI commands, mainly for debugging purposes.
        else if (token == "flip")
        {
            if (auto err = engine.flip())
                terminate_on_critical_error(err->what());
        }
        else if (token == "bench")
            bench(is);
        else if (token == BenchmarkCommand)
            benchmark(is);
        else if (token == "d")
            sync_cout << engine.visualize() << sync_endl;
        else if (token == "eval")
            engine.trace_eval();
        else if (token == "compiler")
            sync_cout << compiler_info() << sync_endl;
        else if (token == "--help" || token == "help" || token == "--license" || token == "license")
            sync_cout
              << "\nPikafish is a powerful xiangqi engine for playing and analyzing."
                 "\nIt is released as free software licensed under the GNU GPLv3 License."
                 "\nPikafish is normally used with a graphical user interface (GUI) and implements"
                 "\nthe Universal Chess Interface (UCI) protocol to communicate with a GUI, an API, etc."
                 "\nFor any further information, visit https://github.com/official-pikafish/Pikafish#readme"
                 "\nor read the corresponding README.md and Copying.txt files distributed along with this program.\n"
              << sync_endl;
        else if (!token.empty() && token[0] != '#')
            sync_cout << "Unknown command: '" << cmd << "'. Type help for more information."
                      << sync_endl;

    } while (token != "quit" && cli.argc <= 1);  // The command-line arguments are one-shot
}

Search::LimitsType UCIEngine::parse_limits(std::istream& is) {
    Search::LimitsType limits;
    std::string        token;

    limits.startTime = now();  // The search starts as early as possible

    while (is >> token)
    {
        if (token == "searchmoves")  // Needs to be the last command on the line
        {
            while (is >> token)
                limits.searchmoves.push_back(to_lower(token));
            break;
        }

        else if (token == "wtime")
            is >> limits.time[WHITE];
        else if (token == "btime")
            is >> limits.time[BLACK];
        else if (token == "winc")
            is >> limits.inc[WHITE];
        else if (token == "binc")
            is >> limits.inc[BLACK];
        else if (token == "movestogo")
            is >> limits.movestogo;
        else if (token == "depth")
            is >> limits.depth;
        else if (token == "nodes")
            is >> limits.nodes;
        else if (token == "softnodes" || token == "soft_nodes")
            is >> limits.softNodes;
        else if (token == "movetime")
            is >> limits.movetime;
        else if (token == "mate")
            is >> limits.mate;
        else if (token == "perft")
            is >> limits.perft;
        else if (token == "infinite")
            limits.infinite = 1;
        else if (token == "ponder")
            limits.ponderMode = true;

        if (is.fail())
            terminate_on_critical_error("Invalid argument for '" + token + "'");
    }

    // Sanitize negative time values, zero for stm means no TM
    for (auto* t : {&limits.time[WHITE], &limits.time[BLACK], &limits.movetime})
        if (*t < 0)
            *t = 1;

    return limits;
}

void UCIEngine::go(std::istringstream& is) {

    Search::LimitsType limits = parse_limits(is);

    if (limits.perft)
        perft(limits);
    else
        engine.go(limits);
}

void UCIEngine::bench(std::istream& args) {
    std::string token;
    u64         num, nodes = 0, cnt = 1;
    u64         nodesSearched = 0;
    const auto& options       = engine.get_options();

    engine.set_on_update_full([&](const auto& i) {
        nodesSearched = i.nodes;
        on_update_full(i, options["UCI_ShowWDL"]);
    });

    std::vector<std::string> list = Benchmark::setup_bench(engine.fen(), args);

    num = count_if(list.begin(), list.end(),
                   [](const std::string& s) { return s.find("go ") == 0 || s.find("eval") == 0; });

    TimePoint elapsed = now();

    for (const auto& cmd : list)
    {
        std::istringstream is(cmd);
        is >> token;

        if (token == "go" || token == "eval")
        {
            std::cerr << "\nPosition: " << cnt++ << '/' << num << " (" << engine.fen() << ")"
                      << std::endl;
            if (token == "go")
            {
                Search::LimitsType limits = parse_limits(is);

                if (limits.perft)
                    nodesSearched = perft(limits);
                else
                {
                    engine.go(limits);
                    engine.wait_for_search_finished();
                }

                nodes += nodesSearched;
                nodesSearched = 0;
            }
            else
                engine.trace_eval();
        }
        else if (token == "setoption")
            setoption(is);
        else if (token == "position")
            position(is);
        else if (token == "ucinewgame")
        {
            engine.search_clear();  // search_clear may take a while
            elapsed = now();
        }
    }

    elapsed = now() - elapsed + 1;  // Ensure positivity to avoid a 'divide by zero'

    dbg_print();

    std::cerr << "\n==========================="    //
              << "\nTotal time (ms) : " << elapsed  //
              << "\nNodes searched  : " << nodes    //
              << "\nNodes/second    : " << 1000 * nodes / elapsed << std::endl;

    // reset callback, to not capture a dangling reference to nodesSearched
    engine.set_on_update_full([&](const auto& i) { on_update_full(i, options["UCI_ShowWDL"]); });
}

void UCIEngine::benchmark(std::istream& args) {
    // Probably not very important for a test this long, but include for completeness and sanity.
    static constexpr int NUM_WARMUP_POSITIONS = 3;

    std::string token;
    u64         cnt = 1;

    engine.set_on_update_full([](const auto&) {});
    engine.set_on_iter([](const auto&) {});
    engine.set_on_update_no_moves([](const auto&) {});
    engine.set_on_bestmove([](const auto&, const auto&) {});
    engine.set_on_verify_network([](const auto&) {});

    Benchmark::BenchmarkSetup setup = Benchmark::setup_benchmark(args);

    const auto numGoCommands = count_if(setup.commands.begin(), setup.commands.end(),
                                        [](const std::string& s) { return s.find("go ") == 0; });


    // Set options once at the start.
    auto ss = std::istringstream("name Threads value " + std::to_string(setup.threads));
    setoption(ss);
    ss = std::istringstream("name Hash value " + std::to_string(setup.ttSize));
    setoption(ss);

    // Warmup
    for (const auto& cmd : setup.commands)
    {
        std::istringstream is(cmd);
        is >> token;

        if (token == "go")
        {
            // One new line is produced by the search, so omit it here
            std::cerr << "\rWarmup position " << cnt++ << '/' << NUM_WARMUP_POSITIONS;

            Search::LimitsType limits = parse_limits(is);

            // Run with silenced network verification
            engine.go(limits);
            engine.wait_for_search_finished();
        }
        else if (token == "position")
            position(is);
        else if (token == "ucinewgame")
            engine.search_clear();  // search_clear may take a while

        if (cnt > NUM_WARMUP_POSITIONS)
            break;
    }

    std::cerr << "\n";

    cnt = 1;

    int           numHashfullReadings = 0;
    constexpr int hashfullAges[]      = {0, 999};  // Only normal hashfull and touched hash.
    constexpr int hashfullAgeCount    = std::size(hashfullAges);
    int           totalHashfull[hashfullAgeCount] = {0};
    int           maxHashfull[hashfullAgeCount]   = {0};

    auto updateHashfullReadings = [&]() {
        numHashfullReadings += 1;

        for (int i = 0; i < hashfullAgeCount; ++i)
        {
            const int hashfull = engine.get_hashfull(hashfullAges[i]);
            maxHashfull[i]     = std::max(maxHashfull[i], hashfull);
            totalHashfull[i] += hashfull;
        }
    };

    engine.search_clear();  // search_clear may take a while

    Time::time_point elapsed;
    Time::duration   totalTime(0);

    u64 nodes = 0, nodesSearched = 0;

    engine.set_on_update_full([&](const Engine::InfoFull& i) { nodesSearched = i.nodes; });

    engine.set_on_start([&elapsed, &nodesSearched]() {
        elapsed       = Time::now();
        nodesSearched = 0;
    });

    engine.set_on_bestmove(
      [&totalTime, &elapsed, &nodes, &nodesSearched](const auto&, const auto&) {
          totalTime += Time::now() - elapsed;
          nodes += nodesSearched;
      });

    for (const auto& cmd : setup.commands)
    {
        std::istringstream is(cmd);
        is >> token;

        if (token == "go")
        {
            // One new line is produced by the search, so omit it here
            std::cerr << "\rPosition " << cnt++ << '/' << numGoCommands;

            Search::LimitsType limits = parse_limits(is);

            // Run with silenced network verification
            engine.go(limits);
            engine.wait_for_search_finished();

            updateHashfullReadings();
        }
        else if (token == "position")
            position(is);
        else if (token == "ucinewgame")
            engine.search_clear();  // search_clear may take a while
    }

    // Ensure positivity to avoid a 'divide by zero'
    const auto totalTimeMs = std::max<i64>(std::chrono::duration_cast<ms>(totalTime).count(), 1LL);

    dbg_print();

    std::cerr << "\n";

    static_assert(
      std::size(hashfullAges) == 2 && hashfullAges[0] == 0 && hashfullAges[1] == 999,
      "Hardcoded for display. Would complicate the code needlessly in the current state.");

    std::string threadBinding = engine.thread_binding_information_as_string();
    if (threadBinding.empty())
        threadBinding = "none";

    // clang-format off

    std::cerr << "==========================="
              << "\nVersion                    : "
              << engine_version_info()
              // "\nCompiled by                : "
              << compiler_info()
              << "Large pages                : " << (has_large_pages() ? "yes" : "no")
              << "\nUser invocation            : " << BenchmarkCommand << " "
              << setup.originalInvocation << "\nFilled invocation          : " << BenchmarkCommand
              << " " << setup.filledInvocation
              << "\nAvailable processors       : " << engine.get_numa_config_as_string()
              << "\nThread count               : " << setup.threads
              << "\nThread binding             : " << threadBinding
              << "\nTT size [MiB]              : " << setup.ttSize
              << "\nHash max, avg [per mille]  : "
              << "\n    single search          : " << maxHashfull[0] << ", "
              << totalHashfull[0] / numHashfullReadings
              << "\n    single game            : " << maxHashfull[1] << ", "
              << totalHashfull[1] / numHashfullReadings
              << "\nTotal nodes searched       : " << nodes
              << "\nTotal search time [s]      : " << totalTimeMs / 1000.0
              << "\nNodes/second               : " << 1000 * nodes / totalTimeMs << std::endl;

    // clang-format on

    init_search_update_listeners();
}

void UCIEngine::apply_idle(const std::function<void()>& mutate) {
    engine.stop();
    engine.wait_for_search_finished();
    mutate();
}

void UCIEngine::setoption(std::istringstream& is) {
    apply_idle([&] { engine.get_options().setoption(is); });
}

u64 UCIEngine::perft(const Search::LimitsType& limits) {
    auto nodes = engine.perft(limits.perft);
    sync_cout << "\nNodes searched: " << nodes << "\n" << sync_endl;
    return nodes;
}

void UCIEngine::position(std::istringstream& is) {
    std::string token, fen;

    is >> token;

    if (token == "startpos")
    {
        fen = StartFEN;
        is >> token;  // Consume the "moves" token, if any
    }
    else if (token == "fen")
        while (is >> token && token != "moves")
            fen += token + " ";
    else
        return;

    std::vector<std::string> moves;

    while (is >> token)
        moves.push_back(token);

    auto err = engine.set_position(fen, moves);
    if (err.has_value())
        terminate_on_critical_error(err->what());
}

namespace {

struct WinRateParams {
    double a;
    double b;
};

WinRateParams win_rate_params(const Position& pos) {

    int material = 10 * pos.count<ROOK>() + 5 * pos.count<KNIGHT>() + 5 * pos.count<CANNON>()
                 + 3 * pos.count<BISHOP>() + 2 * pos.count<ADVISOR>() + pos.count<PAWN>();

    // The fitted model only uses data for material counts in [17, 110], and is anchored at count 65.
    double m = std::clamp(material, 17, 110) / 65.0;

    // Return a = p_a(material) and b = p_b(material), see github.com/official-stockfish/WDL_model
    constexpr double as[] = {220.59891365, -810.35730430, 928.68185198, 79.83955423};
    constexpr double bs[] = {61.99287416, -233.72674182, 325.85508322, -68.72720854};

    double a = (((as[0] * m + as[1]) * m + as[2]) * m) + as[3];
    double b = (((bs[0] * m + bs[1]) * m + bs[2]) * m) + bs[3];

    return {a, b};
}

// The win rate model is 1 / (1 + exp((a - eval) / b)), where a = p_a(material) and b = p_b(material).
// It fits the LTC fishtest statistics rather accurately.
int win_rate_model(Value v, const Position& pos) {

    auto [a, b] = win_rate_params(pos);

    // Return the win rate in per mille units, rounded to the nearest integer.
    return int(0.5 + 1000 / (1 + std::exp((a - double(v)) / b)));
}
}

std::string UCIEngine::format_score(const Score& s) {
    const auto format = overload{[](Score::Mate mate) -> std::string {
                                     auto m = (mate.plies > 0 ? (mate.plies + 1) : mate.plies) / 2;
                                     return std::string("mate ") + std::to_string(m);
                                 },
                                 [](Score::InternalUnits units) -> std::string {
                                     return std::string("cp ") + std::to_string(units.value);
                                 }};

    return s.visit(format);
}

std::string UCIEngine::format_xboard_score(const Score& s) {
    const auto format = overload{
      [](Score::Mate mate) -> std::string {
          // Fairy-Stockfish XBoard mate convention: +/- (100000 + moves_to_mate)
          int plies = mate.plies;
          int v     = plies > 0 ? (XBOARD_VALUE_MATE + plies + 1) / 2
                                : (-XBOARD_VALUE_MATE + plies - 1) / 2;
          return std::to_string(v);
      },
      [](Score::InternalUnits units) -> std::string { return std::to_string(units.value); }};

    return s.visit(format);
}

// Turns a Value to an integer centipawn number matching Fairy-Stockfish janggimodern (v * 100 / 208).
int UCIEngine::to_cp(Value v, const Position&) { return int(v) * 100 / PawnValueEg; }

std::string UCIEngine::wdl(Value v, const Position& pos) {
    std::stringstream ss;

    int wdl_w = win_rate_model(v, pos);
    int wdl_l = win_rate_model(-v, pos);
    int wdl_d = 1000 - wdl_w - wdl_l;
    ss << wdl_w << " " << wdl_d << " " << wdl_l;

    return ss.str();
}

std::string UCIEngine::square(Square s) {
    if (CurrentProtocol == XBOARD_PROTOCOL)
        return std::string{char('a' + file_of(s)), char('0' + rank_of(s))};
    return std::string(1, char('a' + file_of(s))) + std::to_string(int(rank_of(s)) + 1);
}

std::string UCIEngine::move(Move m) {
    if (m == Move::none())
        return "(none)";

    if (m == Move::null())
        return "0000";

    if (m.is_pass() && CurrentProtocol == XBOARD_PROTOCOL)
        return "@@@@";

    Square from = m.from_sq();
    Square to   = m.to_sq();

    std::string move = square(from) + square(to);

    return move;
}


std::string UCIEngine::to_lower(std::string str) {
    std::transform(str.begin(), str.end(), str.begin(),
                   [](unsigned char c) { return std::tolower(c); });

    return str;
}

Move UCIEngine::to_move(const Position& pos, std::string str) {
    str = to_lower(std::move(str));
    for (const auto& m : MoveList<ALL>(pos))
    {
        if (str == move(m))
            return m;
        if (m.is_pass()
            && (str == "@@@@" || str == "0000"
                || str == square(m.from_sq()) + square(m.to_sq())))
            return m;
    }

    return Move::none();
}

bool UCIEngine::stop_xboard(bool abort) {
    {
        std::lock_guard<std::mutex> lock(xbPonderMutex);
        xbPendingPonder.clear();
    }
    if (xbPondering)
        abort = true;
    if (abort)
        xbAborted.store(true);
    engine.stop();
    engine.wait_for_search_finished();
    bool aborted = abort && xbMoveAfterSearch && !xbPondering;
    if (abort)
        xbMoveAfterSearch = false;
    if (xbPondering)
    {
        engine.undo_move();
        xbPondering  = false;
        xbPonderMove = Move::none();
    }
    return aborted;
}

void UCIEngine::go_xboard(Search::LimitsType lim, bool moveAfter) {
    lim.startTime     = now();
    xbMoveAfterSearch = moveAfter;
    xbAborted.store(false);
    engine.go(lim);
}

void UCIEngine::process_xboard_command(std::string token, std::istringstream& is) {
    std::lock_guard<std::mutex> stateLock(xbStateMutex);

    if (token == "protover")
    {
        sync_cout << "feature setboard=1 usermove=1 time=1 memory=1 smp=1 colors=0 draw=0 "
                  << "highlight=1 name=0 sigint=0 ping=1 myname=\"" << engine_info(true)
                  << "\" variants=\"janggi,janggimodern,janggitraditional,janggicasual\""
                  << engine.get_options() << sync_endl;
        sync_cout << "feature done=1" << sync_endl;
    }
    else if (token == "accepted" || token == "rejected" || token == "hover" || token == "put"
             || token == "random" || token == "computer" || token == "name" || token == "rating"
             || token == "nps")
    {}
    else if (token == "post")
        xbPost = true;
    else if (token == "nopost")
        xbPost = false;
    else if (token == "ping")
    {
        if (!(is >> token))
            token = "";
        sync_cout << "pong " << token << sync_endl;
    }
    else if (token == "lift")
    {
        if (is >> token)
        {
            if (xbPondering)
                stop_xboard(true);
            sync_cout << "highlight " << engine.highlight(token) << sync_endl;
        }
    }
    else if (token == "new")
    {
        stop_xboard(true);
        engine.search_clear();
        engine.set_position(StartFEN, {});
        xbPlayColor = ~engine.get_position().side_to_move();
        xbAnalyze   = false;
    }
    else if (token == "variant")
    {
        stop_xboard(true);
        if (is >> token)
        {
            std::istringstream ss("name UCI_Variant value " + token);
            engine.get_options().setoption(ss);
        }
        engine.set_position(StartFEN, {});
    }
    else if (token == "force" || token == "result")
    {
        stop_xboard(true);
        xbPlayColor = COLOR_NB;
    }
    else if (token == "?")
    {
        if (!xbPondering)
            stop_xboard(false);
    }
    else if (token == "go")
    {
        stop_xboard(true);
        xbPlayColor = engine.get_position().side_to_move();
        go_xboard(xbLimits, true);
    }
    else if (token == "level" || token == "st" || token == "sd" || token == "time"
             || token == "otim")
    {
        if (token == "level")
        {
            xbLimits.movetime = 0;
            is >> xbLimits.movestogo;
            std::string baseStr;
            is >> baseStr;
            int   num = 0;
            usize idx = baseStr.find(':');
            if (idx != std::string::npos)
                num = std::stoi(baseStr.substr(0, idx)) * 60 + std::stoi(baseStr.substr(idx + 1));
            else if (!baseStr.empty())
                num = std::stoi(baseStr) * 60;
            xbLimits.time[WHITE] = num * 1000;
            xbLimits.time[BLACK] = num * 1000;
            double inc           = 0.0;
            if (is >> inc)
            {
                xbLimits.inc[WHITE] = TimePoint(inc * 1000);
                xbLimits.inc[BLACK] = TimePoint(inc * 1000);
            }
        }
        else if (token == "sd")
            is >> xbLimits.depth;
        else if (token == "st")
        {
            double sec = 0.0;
            is >> sec;
            xbLimits.movetime    = TimePoint(sec * 1000);
            xbLimits.time[WHITE] = xbLimits.time[BLACK] = 0;
        }
        else if (token == "time")
        {
            int cs = 0;
            is >> cs;
            Color us = xbPlayColor != COLOR_NB ? xbPlayColor : engine.get_position().side_to_move();
            if (!xbLimits.movetime)
                xbLimits.time[us] = std::max(1, cs * 10);
        }
        else if (token == "otim")
        {
            int cs = 0;
            is >> cs;
            Color them =
              xbPlayColor != COLOR_NB ? ~xbPlayColor : ~engine.get_position().side_to_move();
            if (!xbLimits.movetime)
                xbLimits.time[them] = std::max(1, cs * 10);
        }
    }
    else if (token == "setboard")
    {
        stop_xboard(true);
        std::string fen;
        std::getline(is >> std::ws, fen);
        if (fen.empty())
            fen = StartFEN;

        // Check if WinBoard sent setboard to indicate a pass move (preserving move history)
        bool handledPass = false;
        Move passMove    = to_move(engine.get_position(), "@@@@");
        if (passMove != Move::none())
        {
            Position target;
            if (!target.set(fen))
            {
                engine.apply_move(passMove);
                if (engine.get_position().fen().substr(0, engine.get_position().fen().find(' '))
                      == target.fen().substr(0, target.fen().find(' '))
                    && engine.get_position().side_to_move() == target.side_to_move())
                    handledPass = true;
                else
                    engine.undo_move();
            }
        }
        if (!handledPass)
        {
            if (auto err = engine.set_position(fen, {}))
                sync_cout << "tellusererror " << err->what() << sync_endl;
        }

        if (xbAnalyze)
        {
            Search::LimitsType alim{};
            alim.infinite = 1;
            go_xboard(alim, false);
        }
        else if (engine.get_position().side_to_move() == xbPlayColor)
            go_xboard(xbLimits, true);
    }
    else if (token == "cores")
    {
        stop_xboard(true);
        if (is >> token)
        {
            std::istringstream ss("name Threads value " + token);
            engine.get_options().setoption(ss);
        }
    }
    else if (token == "memory")
    {
        stop_xboard(true);
        if (is >> token)
        {
            std::istringstream ss("name Hash value " + token);
            engine.get_options().setoption(ss);
        }
    }
    else if (token == "hard" || token == "easy")
    {
        std::istringstream ss(std::string("name Ponder value ") + (token == "hard" ? "true" : "false"));
        engine.get_options().setoption(ss);
    }
    else if (token == "option")
    {
        std::string rest;
        std::getline(is >> std::ws, rest);
        usize eq = rest.find('=');
        if (eq == std::string::npos)
        {
            if (rest == "Clear Hash")
            {
                stop_xboard(true);
                engine.search_clear();
            }
        }
        else
        {
            std::string name  = rest.substr(0, eq);
            std::string value = rest.substr(eq + 1);
            if (engine.get_options().count(name))
            {
                bool thinking = stop_xboard(true);
                if (engine.get_options()[name].get_type() == "check")
                    value = (value == "1" || value == "true") ? "true" : "false";
                std::istringstream ss("name " + name + " value " + value);
                engine.get_options().setoption(ss);
                if (xbAnalyze)
                {
                    Search::LimitsType alim{};
                    alim.infinite = 1;
                    go_xboard(alim, false);
                }
                else if (thinking)
                    go_xboard(xbLimits, true);
            }
        }
    }
    else if (token == "analyze")
    {
        stop_xboard(true);
        xbAnalyze = true;
        Search::LimitsType alim{};
        alim.infinite = 1;
        go_xboard(alim, false);
    }
    else if (token == "exit")
    {
        stop_xboard(true);
        xbAnalyze = false;
    }
    else if (token == "undo")
    {
        stop_xboard(true);
        engine.undo_move();
        if (xbAnalyze)
        {
            Search::LimitsType alim{};
            alim.infinite = 1;
            go_xboard(alim, false);
        }
    }
    else if (token == "remove")
    {
        stop_xboard(true);
        engine.undo_move();
        engine.undo_move();
        if (xbAnalyze)
        {
            Search::LimitsType alim{};
            alim.infinite = 1;
            go_xboard(alim, false);
        }
    }
    else if (token == "d")
        sync_cout << engine.visualize() << sync_endl;
    else if (token == "eval")
        engine.trace_eval();
    else if (token == "perft")
    {
        stop_xboard(true);
        Search::LimitsType lim{};
        is >> lim.perft;
        perft(lim);
    }
    else
    {
        bool isMove = false;
        if (token == "usermove")
        {
            is >> token;
            isMove = true;
        }

        // Handle XBoard ponderhit seamlessly
        if (xbPondering && xbPonderMove != Move::none() && to_lower(token) == move(xbPonderMove))
        {
            xbPondering  = false;
            xbPonderMove = Move::none();
            engine.set_ponderhit(false);
            return;
        }

        stop_xboard(xbPondering);

        Move m = to_move(engine.get_position(), token);
        if (m != Move::none())
        {
            engine.apply_move(m);
            if (xbAnalyze)
            {
                Search::LimitsType alim{};
                alim.infinite = 1;
                go_xboard(alim, false);
            }
            else if (engine.get_position().side_to_move() == xbPlayColor)
                go_xboard(xbLimits, true);
        }
        else
            sync_cout << (isMove ? "Illegal move: " : "Error (unknown command): ") << token
                      << sync_endl;
    }
}

void UCIEngine::on_update_no_moves(const Engine::InfoShort& info) {
    sync_cout << "info depth " << info.depth << " score " << format_score(info.score) << sync_endl;
}

void UCIEngine::on_update_full(const Engine::InfoFull& info, bool showWDL) {
    std::stringstream ss;

    ss << "info";
    ss << " depth " << info.depth                 //
       << " seldepth " << info.selDepth           //
       << " multipv " << info.multiPV             //
       << " score " << format_score(info.score);  //

    if (!info.bound.empty())
        ss << " " << info.bound;

    if (showWDL)
        ss << " wdl " << info.wdl;

    ss << " nodes " << info.nodes        //
       << " nps " << info.nps            //
       << " hashfull " << info.hashfull  //
       << " tbhits " << info.tbHits      //
       << " time " << info.timeMs        //
       << " pv " << info.pv;             //

    sync_cout << ss.str() << sync_endl;
}

void UCIEngine::on_iter(const Engine::InfoIter& info) {
    std::stringstream ss;

    ss << "info";
    ss << " depth " << info.depth                     //
       << " currmove " << info.currmove               //
       << " currmovenumber " << info.currmovenumber;  //

    sync_cout << ss.str() << sync_endl;
}

void UCIEngine::on_bestmove(std::string_view bestmove, std::string_view ponder) {
    sync_cout << "bestmove " << bestmove;
    if (!ponder.empty())
        std::cout << " ponder " << ponder;
    std::cout << sync_endl;
}

void UCIEngine::terminate_on_critical_error(const std::string& message) {
    sync_cout << "info string CRITICAL ERROR: Command `" << currentCmd
              << "` failed. Reason: " << message << '\n'
              << sync_endl;
    std::exit(1);
}

}  // namespace Stockfish
