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

#include "position.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <cctype>
#include <cstddef>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string_view>
#include <utility>

#include "attacks.h"
#include "bitboard.h"
#include "history.h"
#include "misc.h"
#include "movegen.h"
#include "uci.h"
#include "zobrist.h"

using std::string;

namespace Stockfish {

using namespace Attacks;

namespace Zobrist {

// The least significant bit of keys is used to store the side to move.
constexpr Key side = 1ULL;

static_assert(
  [] {
      bool any = false;
      for (auto& row : psq)
          for (Key e : row)
              any |= (e & 1ULL);
      return !any;
  }(),
  "Least significant bit of psq keys must be zero");
}

namespace {

constexpr std::string_view PieceToChar(" RACPNBK racpnbk");

static constexpr Piece Pieces[] = {W_ROOK, W_ADVISOR, W_CANNON, W_PAWN, W_KNIGHT, W_BISHOP, W_KING,
                                   B_ROOK, B_ADVISOR, B_CANNON, B_PAWN, B_KNIGHT, B_BISHOP, B_KING};

// Pack pieces into nibbles: lower half of the board to even nibbles, upper half to odd nibbles
inline std::array<u8, SQUARE_NB / 2> pack_pieces(const std::array<Piece, SQUARE_NB>& arr) {
    std::array<u8, SQUARE_NB / 2> p;
    int                           k = 0;
    for (; k + 8 <= SQUARE_NB / 2; k += 8)
    {
        u64 a, b;
        memcpy(&a, &arr[k], 8);
        memcpy(&b, &arr[k + SQUARE_NB / 2], 8);
        a |= b << 4;
        memcpy(&p[k], &a, 8);
    }
    for (; k < SQUARE_NB / 2; ++k)
        p[k] = u8(arr[k]) | (u8(arr[k + SQUARE_NB / 2]) << 4);
    return p;
}

inline Move reverse_move(Move m) { return m.is_ok() ? Move(m.to_sq(), m.from_sq()) : Move::none(); }

}  // namespace

// Returns an ASCII representation of the position (1-indexed ranks for Janggi)
std::ostream& operator<<(std::ostream& os, const Position& pos) {

    os << "\n +---+---+---+---+---+---+---+---+---+\n";

    for (Rank r = RANK_9;; --r)
    {
        for (File f = FILE_A; f <= FILE_I; ++f)
            os << " | " << PieceToChar[pos.piece_on(make_square(f, r))];

        os << " | " << (int(r) + 1) << "\n +---+---+---+---+---+---+---+---+---+\n";

        if (r == RANK_0)
            break;
    }

    os << "   a   b   c   d   e   f   g   h   i\n"
       << "\nFen: " << pos.fen() << "\nKey: " << std::hex << std::uppercase << std::setfill('0')
       << std::setw(16) << pos.key() << std::setfill(' ') << std::dec << "\nCheckers: ";

    for (Bitboard b = pos.checkers(); b;)
        os << UCIEngine::square(pop_lsb(b)) << " ";

    return os;
}


// Initializes the position object with the given Janggi FEN string.
std::optional<PositionSetError> Position::set(const string& fenStr) {

    unsigned char      token;
    std::istringstream ss(fenStr);
    std::memset(reinterpret_cast<char*>(this), 0, sizeof(Position));

    st = &stateInfos[stateIdx];

    ss >> std::noskipws;

    int numPieces = 0;
    int file      = FILE_A;
    int rank      = RANK_9;

    // 1. Piece placement
    for (;;)
    {
        if (!(ss >> token))
            return PositionSetError("Invalid FEN. Unexpected end of stream.");

        if (isspace(token))
            break;

        if (isdigit(token))
        {
            const int diff = (token - '0');
            if (diff < 1)
                return PositionSetError("Invalid FEN. Invalid number of squares to skip.");

            file += diff;
            if (file > FILE_NB)
                return PositionSetError("Invalid FEN. Invalid file reached.");
        }
        else if (token == '/')
        {
            if (file != FILE_NB)
                return PositionSetError(
                  "Invalid FEN. Trying to end rank when not at the end of it.");

            --rank;
            file = FILE_A;

            if (rank < RANK_0)
                return PositionSetError("Invalid FEN. Invalid rank reached.");
        }
        else
        {
            if (file >= FILE_NB)
                return PositionSetError("Invalid FEN. Invalid file reached.");

            // Accept WinBoard/XBoard Janggi piece letter synonyms:
            // 'E'/'e' -> Elephant ('B'/'b'), 'H'/'h' -> Horse ('N'/'n')
            if (token == 'E')
                token = 'B';
            else if (token == 'e')
                token = 'b';
            else if (token == 'H')
                token = 'N';
            else if (token == 'h')
                token = 'n';

            const usize idx = PieceToChar.find(token);
            if (idx == string::npos)
                return PositionSetError(std::string("Invalid FEN. Invalid piece: ")
                                        + std::string(1, token));

            if (++numPieces > 32)
                return PositionSetError("Invalid FEN. More than 32 pieces on the board.");

            const Square sq = make_square(File(file), Rank(rank));
            put_piece(Piece(idx), sq);

            ++file;
        }
    }

    if (rank != RANK_0 || file != FILE_NB)
        return PositionSetError("Invalid FEN. Board state encoding ended but cursor not at end.");

    if (count<KING>(WHITE) != 1 || count<KING>(BLACK) != 1)
        return PositionSetError("Unsupported position. Incorrect number of kings.");

    const std::string PieceTypeToStr[PIECE_TYPE_NB] = {"",     "rook",   "advisor", "cannon",
                                                       "pawn", "knight", "bishop",  "king"};
    constexpr int     MaxPieces[PIECE_TYPE_NB - 1]  = {0, 2, 2, 2, 5, 2, 2};
    for (Color c : {WHITE, BLACK})
    {
        for (PieceType pt = ROOK; pt < KING; ++pt)
            if (popcount(pieces(c, pt)) > MaxPieces[pt])
                return PositionSetError(std::string("Unsupported position. ")
                                        + (c == WHITE ? "WHITE " : "BLACK ") + "has more than "
                                        + std::to_string(MaxPieces[pt]) + " " + PieceTypeToStr[pt]
                                        + "s.");

        for (PieceType pt : {ADVISOR, KING})
            if (pieces(c, pt) & ~PalaceBB[c])
                return PositionSetError(std::string("Unsupported position. ")
                                        + (c == WHITE ? "WHITE " : "BLACK ") + PieceTypeToStr[pt]
                                        + "(s) outside palace.");
    }

    // 2. Active color
    if (!(ss >> token))
        return PositionSetError("Invalid FEN. Unexpected end of stream.");
    if (token != 'w' && token != 'b')
        return PositionSetError(std::string("Invalid FEN. Invalid side to move: ")
                                + std::string(1, token));
    sideToMove = (token == 'w' ? WHITE : BLACK);

    // Optional castling (-), ep (-), halfmove clock, fullmove number
    st->rule60 = 0;
    gamePly    = 1;
    std::string rest;
    if (std::getline(ss, rest))
    {
        std::istringstream rss(rest);
        std::string        tok1, tok2;
        if (rss >> tok1)
        {
            if (tok1 == "-" || !std::isdigit(static_cast<unsigned char>(tok1[0])))
            {
                if (rss >> tok2)
                {
                    if (tok2 == "-" || !std::isdigit(static_cast<unsigned char>(tok2[0])))
                        rss >> st->rule60 >> gamePly;
                    else
                    {
                        st->rule60 = std::stoi(tok2);
                        rss >> gamePly;
                    }
                }
            }
            else
            {
                st->rule60 = std::stoi(tok1);
                rss >> gamePly;
            }
        }
    }

    if (st->rule60 < 0 || st->rule60 > 300)
        return PositionSetError("Unsupported position. Rule50/100 counter out of range.");

    if (gamePly < 0 || gamePly > 100000)
        return PositionSetError("Unsupported position. Game ply out of range.");

    gamePly = std::max(2 * (gamePly - 1), 0) + (sideToMove == BLACK);

    set_state();

    if (checkers_to(sideToMove, king_square(~sideToMove)))
        return PositionSetError("Unsupported position. King can be captured.");

    assert(pos_is_ok());

    return std::nullopt;
}


// Sets where stm can give check. Squares threatened by ~stm are
// computed lazily by compute_threats().
void Position::set_check_squares() const {

    const Square   ksq     = king_square(~sideToMove);
    const Bitboard occ     = pieces();
    const Bitboard cannons = pieces(CANNON);

    st->checkSquares[PAWN]   = pieces(sideToMove, PAWN) ? attacks_bb(PAWN_TO, ksq, sideToMove) : Bitboard(0);
    st->checkSquares[KNIGHT] = pieces(sideToMove, KNIGHT) ? attacks_bb(KNIGHT_TO, ksq, occ) : Bitboard(0);
    st->checkSquares[BISHOP] =
      pieces(sideToMove, BISHOP) ? bishop_to_attacks_bb(ksq, occ, attacks_bb(BISHOP, ksq)) : Bitboard(0);
    st->checkSquares[CANNON]  = pieces(sideToMove, CANNON) ? cannon_reach_bb(ksq, occ, cannons) : Bitboard(0);
    st->checkSquares[ROOK]    = pieces(sideToMove, ROOK) ? attacks_bb(ROOK, ksq, occ) : Bitboard(0);
    st->checkSquares[KING]    = 0;
    st->checkSquares[ADVISOR] = 0;

    st->threats[ALL_PIECES] = 0;

    // Friendly hollow cannons (0 non-cannon pieces between cannon and enemy king):
    // placing a non-cannon piece onto empty between squares (or capturing a sole cannon between)
    // creates a valid non-cannon hurdle and gives check!
    Bitboard friendlyCannons = pieces(sideToMove, CANNON);
    if (friendlyCannons & attacks_bb(ROOK, ksq))
    {
        Bitboard hollowCannons = attacks_bb(ROOK, ksq, occ & ~cannons) & friendlyCannons;
        Bitboard discoverSq    = 0;
        while (hollowCannons)
        {
            Square   s              = pop_lsb(hollowCannons);
            Bitboard between        = between_bb(ksq, s) ^ square_bb(s);
            Bitboard cannonsBetween = between & cannons;
            if (!cannonsBetween)
                discoverSq |= between;
            else if (!more_than_one(cannonsBetween))
                discoverSq |= cannonsBetween;
        }
        if (discoverSq)
        {
            for (PieceType pt : {ROOK, ADVISOR, PAWN, KNIGHT, BISHOP, KING})
                st->checkSquares[pt] |= discoverSq;
        }
    }
}

void Position::set_extra_bitboards() const {

    update_blockers<WHITE>();
    update_blockers<BLACK>();
    set_check_squares();
}


void Position::compute_threats() const {

    Bitboard occ            = pieces() ^ king_square(sideToMove);
    st->threats[ALL_PIECES] = st->threats[PAWN]     = xattacks_by(PAWN, ~sideToMove, occ);
    st->threats[ALL_PIECES] |= st->threats[BISHOP]  = xattacks_by(BISHOP, ~sideToMove, occ);
    st->threats[ALL_PIECES] |= st->threats[ADVISOR] = xattacks_by(ADVISOR, ~sideToMove, occ);
    st->threats[ALL_PIECES] |= st->threats[KNIGHT]  = xattacks_by(KNIGHT, ~sideToMove, occ);
    st->threats[ALL_PIECES] |= st->threats[CANNON]  = xattacks_by(CANNON, ~sideToMove, occ);
    st->threats[ALL_PIECES] |= st->threats[ROOK]    = xattacks_by(ROOK, ~sideToMove, occ);
    st->threats[ALL_PIECES] |= st->threats[KING]    = xattacks_by(KING, ~sideToMove, occ);
}


void Position::set_state() const {

    st->key                   = sideToMove;
    st->minorPieceKey         = 0ULL;
    st->nonPawnKey[WHITE]     = st->nonPawnKey[BLACK] = 0ULL;
    st->pawnKey               = 0ULL;
    st->majorMaterial[WHITE]  = st->majorMaterial[BLACK] = VALUE_ZERO;
    st->nonPawnMaterial[WHITE] = st->nonPawnMaterial[BLACK] = VALUE_ZERO;
    st->checkersBB            = checkers_to(~sideToMove, king_square(sideToMove));
    st->move                  = Move::none();
    st->pass                  = false;
    st->pliesFromNull         = 0;

    set_extra_bitboards();

    for (Bitboard b = pieces(); b;)
    {
        Square    s  = pop_lsb(b);
        Piece     pc = piece_on(s);
        PieceType pt = type_of(pc);
        Color     c  = color_of(pc);
        st->key ^= Zobrist::psq[pc][s];

        if (pt != KING)
            st->nonPawnMaterial[c] += PieceValue[pc];

        if (pt == PAWN)
            st->pawnKey ^= Zobrist::psq[pc][s];
        else
        {
            st->nonPawnKey[c] ^= Zobrist::psq[pc][s];

            if (pt == ROOK || pt == CANNON || pt == KNIGHT || pt == BISHOP)
                st->majorMaterial[c] += PieceValue[pc];

            if (pt == CANNON || pt == KNIGHT || pt == BISHOP || pt == ADVISOR)
                st->minorPieceKey ^= Zobrist::psq[pc][s];
        }
    }

    st->piecePlacement = pack_pieces(board);
}


string Position::fen() const {

    int                emptyCnt;
    std::ostringstream ss;

    for (Rank r = RANK_9;; --r)
    {
        for (File f = FILE_A; f <= FILE_I; ++f)
        {
            for (emptyCnt = 0; f <= FILE_I && empty(make_square(f, r)); ++f)
                ++emptyCnt;

            if (emptyCnt)
                ss << emptyCnt;

            if (f <= FILE_I)
                ss << PieceToChar[piece_on(make_square(f, r))];
        }

        if (r == RANK_0)
            break;
        ss << '/';
    }

    ss << (sideToMove == WHITE ? " w " : " b ");
    ss << "- - " << st->rule60 << " " << 1 + (gamePly - (sideToMove == BLACK)) / 2;

    return ss.str();
}


// Calculates st->blockersForKing[c] and st->pinners[~c] for Korean Janggi
// (orthogonal + palace diagonal Rook/Cannon, Horse, Elephant 2-leg, NO flying general).
template<Color c>
void Position::update_blockers() const {

    const Square   ksq     = king_square(c);
    const Bitboard occ     = pieces();
    const Bitboard cannons = pieces(CANNON);
    st->blockersForKing[c] = 0;
    st->pinners[~c]        = 0;

    Bitboard snipers = ((attacks_bb(ROOK, ksq) & (pieces(ROOK) | cannons))
                        | (attacks_bb(KNIGHT, ksq) & pieces(KNIGHT))
                        | (attacks_bb(BISHOP, ksq) & pieces(BISHOP)))
                     & pieces(~c);

    while (snipers)
    {
        Square   sniperSq = pop_lsb(snipers);
        bool     isCannon = type_of(piece_on(sniperSq)) == CANNON;
        Bitboard b        = (between_bb(ksq, sniperSq) ^ square_bb(sniperSq)) & occ;

        if (!isCannon)
        {
            // Rook (orth/palace diag), Horse (1 leg), Elephant (2 legs):
            // exactly 1 occupied square strictly between sniper and king -> blocker!
            if (b && !more_than_one(b))
            {
                st->blockersForKing[c] |= b;
                if (b & pieces(c))
                    st->pinners[~c] |= sniperSq;
            }
        }
        else if (popcount(b) == 2)
        {
            // Janggi Cannon: if at least 1 of the 2 pieces between sniper and king is a non-cannon,
            // mark both as blockers (removing a cannon leaves a non-cannon hurdle, AND a non-cannon
            // capturing the other cannon replaces it with a non-cannon hurdle!).
            if (b & ~cannons)
            {
                st->blockersForKing[c] |= b;
                if (b & pieces(c))
                    st->pinners[~c] |= sniperSq;
            }
        }
    }
}


Bitboard Position::attackers_to(Square s, Bitboard occupied, Bitboard cannons) const {

    return (attacks_bb(PAWN_TO, s, WHITE) & pieces(WHITE, PAWN))
         | (attacks_bb(PAWN_TO, s, BLACK) & pieces(BLACK, PAWN))
         | (attacks_bb(KNIGHT_TO, s, occupied) & pieces(KNIGHT))
         | bishop_to_attacks_bb(s, occupied, pieces(BISHOP))
         | (attacks_bb(ROOK, s, occupied) & pieces(ROOK))
         | (cannon_reach_bb(s, occupied, cannons) & pieces(CANNON))
         | (attacks_bb(ADVISOR, s) & pieces(ADVISOR)) | (attacks_bb(KING, s) & pieces(KING));
}


Bitboard Position::checkers_to(Color c, Square s, Bitboard occupied, Bitboard cannons) const {

    return ((attacks_bb(PAWN_TO, s, c) & pieces(PAWN))
            | (attacks_bb(KNIGHT_TO, s, occupied) & pieces(KNIGHT))
            | bishop_to_attacks_bb(s, occupied, pieces(c, BISHOP))
            | (attacks_bb(ROOK, s, occupied) & pieces(ROOK))
            | (cannon_reach_bb(s, occupied, cannons) & pieces(CANNON)))
         & pieces(c);
}


bool Position::legal(Move m) const {

    if (!m.is_ok() || !is_ok(m.from_sq()) || !is_ok(m.to_sq()))
        return false;

    if (is_double_pass())
        return false;

    Color  us   = sideToMove;
    Square from = m.from_sq();
    Square to   = m.to_sq();

    // Pass move (한수쉼): Move(ksq, ksq), legal iff not in check
    if (from == to)
        return from == king_square(us) && !checkers();

    Piece pc = moved_piece(m);

    if (pc == NO_PIECE || color_of(pc) != us)
        return false;

    if (pieces(us) & to)
        return false;

    const PieceType pt       = type_of(pc);
    const Bitboard  occupied = pieces();
    const Bitboard  cannons  = pieces(CANNON);

    if (pt == PAWN)
    {
        if (!(attacks_bb(PAWN, from, us) & to))
            return false;
    }
    else if (pt == CANNON)
    {
        if (!(cannon_attacks_bb(from, occupied, cannons) & to))
            return false;
    }
    else if (!(attacks_bb(pt, from, occupied) & to))
        return false;

    // King move: destination cannot be attacked by opponent
    if (pt == KING)
        return !(to & threats_by(ALL_PIECES));

    const Bitboard occAfter = (occupied ^ from) | to;
    const Square   ksq      = king_square(us);

    // Fast path: not in check and moving piece is not pinned/blocking
    if (!checkers() && !(blockers_for_king(us) & from))
    {
        if (pt == CANNON || !(pieces(~us, CANNON) & attacks_bb(ROOK, ksq))
            || !(attacks_bb(ROOK, ksq) & to))
            return true;

        // Non-cannon stepping onto or capturing a cannon on an enemy cannon ray
        Bitboard cannonsAfter = cannons & ~square_bb(to);
        return !(cannon_reach_bb(ksq, occAfter, cannonsAfter) & pieces(~us, CANNON));
    }

    Bitboard cannonsAfter =
      (pt == CANNON) ? ((cannons ^ from) | to) : (cannons & ~square_bb(to));
    return !(checkers_to(~us, ksq, occAfter, cannonsAfter) & ~square_bb(to));
}


bool Position::gives_check(Move m) const {

    assert(m.is_ok());

    Square from = m.from_sq();
    Square to   = m.to_sq();

    if (from == to)
        return false;

    assert(color_of(moved_piece(m)) == sideToMove);

    const Color     us  = sideToMove;
    const Square    ksq = king_square(~us);
    const PieceType pt  = type_of(moved_piece(m));

    // Exact fallback for the rare cases where moving changes ray/blocker geometry:
    // - moving a discovered-check blocker (including elephant/knight legs & cannon screens)
    // - moving a cannon that starts on a king ray
    // - a non-cannon landing on a king ray while we have a cannon on a king ray
    if ((blockers_for_king(~us) & from)
        || (pt == CANNON && (attacks_bb(ROOK, ksq) & from))
        || (pt != CANNON && (pieces(us, CANNON) & attacks_bb(ROOK, ksq))
            && (attacks_bb(ROOK, ksq) & to)))
    {
        const Bitboard occAfter = (pieces() ^ from) | to;
        const Bitboard cannonsAfter =
          (pt == CANNON) ? ((pieces(CANNON) ^ from) | to) : (pieces(CANNON) & ~square_bb(to));

        // 1. Direct check by the moved piece at `to` with post-move occupancy & cannons
        bool direct = false;
        if (pt == PAWN)
            direct = bool(attacks_bb(PAWN_TO, ksq, us) & to);
        else if (pt == CANNON)
            direct = bool(cannon_reach_bb(to, occAfter, cannonsAfter) & ksq);
        else if (pt == ROOK || pt == KNIGHT || pt == BISHOP)
            direct = bool(attacks_bb(pt, to, occAfter) & ksq);

        if (direct)
            return true;

        // 2. Discovered or hurdle-created check by any other friendly piece
        return bool(checkers_to(us, ksq, occAfter, cannonsAfter) & ~square_bb(from));
    }

    return bool(check_squares(pt) & to);
}


void Position::do_move(Move m, bool givesCheck, Dirties& dirties, const SharedHistories* history) {

    assert(m.is_ok());

    // Update the bloom filter
    ++filter[st->key];

    StateInfo* previousSt = st;
    stateIdx              = (stateIdx + 1) & (MAX_HIST - 1);
    st                    = &stateInfos[stateIdx];

    std::memcpy(st, previousSt, offsetof(StateInfo, key));
    st->move = m;

    ++gamePly;
    ++st->rule60;
    ++st->pliesFromNull;
    st->repWindow = std::min(st->repWindow + 1, MAX_HIST - MAX_PLY - 10 - 1);

    auto& dp = dirties.dirtyPiece;

    const Color  us   = sideToMove;
    const Color  them = ~us;
    const Square from = m.from_sq();
    const Square to   = m.to_sq();

    // Pass move (한수쉼): board is completely unchanged, only side flips
    if (from == to)
    {
        dp.pc        = NO_PIECE;
        dp.from      = SQ_NONE;
        dp.to        = SQ_NONE;
        dp.remove_sq = SQ_NONE;

        st->key            = previousSt->key ^ Zobrist::side;
        st->capturedPiece  = NO_PIECE;
        st->pass           = true;
        st->checkersBB     = 0;
        st->piecePlacement = previousSt->piecePlacement;

        sideToMove = them;

        if (history)
        {
            prefetch(&history->pawn_correction_entry(*this));
            prefetch(&history->minor_piece_correction_entry(*this));
            prefetch(&history->nonpawn_correction_entry<WHITE>(*this));
            prefetch(&history->nonpawn_correction_entry<BLACK>(*this));
        }

        st->blockersForKing[WHITE] = previousSt->blockersForKing[WHITE];
        st->blockersForKing[BLACK] = previousSt->blockersForKing[BLACK];
        st->pinners[WHITE]         = previousSt->pinners[WHITE];
        st->pinners[BLACK]         = previousSt->pinners[BLACK];
        set_check_squares();
        assert(pos_is_ok());
        return;
    }

    Key         k        = previousSt->key ^ Zobrist::side;
    const Piece pc       = piece_on(from);
    const Piece captured = piece_on(to);

    st->pass = false;

    dp.pc   = pc;
    dp.from = from;
    dp.to   = to;

    assert(color_of(pc) == us);
    assert(captured == NO_PIECE || color_of(captured) == them);
    assert(type_of(captured) != KING);

    if (captured)
    {
        const Square    capsq = to;
        const PieceType cpt   = type_of(captured);

        st->nonPawnMaterial[them] -= PieceValue[captured];

        if (cpt == PAWN)
            st->pawnKey ^= Zobrist::psq[captured][capsq];
        else
        {
            st->nonPawnKey[them] ^= Zobrist::psq[captured][capsq];

            if (cpt == ROOK || cpt == CANNON || cpt == KNIGHT || cpt == BISHOP)
                st->majorMaterial[them] -= PieceValue[captured];

            if (cpt == CANNON || cpt == KNIGHT || cpt == BISHOP || cpt == ADVISOR)
                st->minorPieceKey ^= Zobrist::psq[captured][capsq];
        }

        dp.remove_pc = captured;
        dp.remove_sq = capsq;

        k ^= Zobrist::psq[captured][capsq];

        // Reset 100-move counter and repetition window on capture
        st->rule60 = st->repWindow = 0;
    }
    else
        dp.remove_sq = SQ_NONE;

    k ^= Zobrist::psq[pc][from] ^ Zobrist::psq[pc][to];
    st->key = k;

    const PieceType pt = type_of(pc);
    if (pt == PAWN)
        st->pawnKey ^= Zobrist::psq[pc][from] ^ Zobrist::psq[pc][to];
    else
    {
        st->nonPawnKey[us] ^= Zobrist::psq[pc][from] ^ Zobrist::psq[pc][to];

        if (pt == CANNON || pt == KNIGHT || pt == BISHOP || pt == ADVISOR)
            st->minorPieceKey ^= Zobrist::psq[pc][from] ^ Zobrist::psq[pc][to];
    }

    sideToMove = them;

    if (history)
    {
        prefetch(&history->pawn_entry(*this)[pc][to]);
        prefetch(&history->pawn_correction_entry(*this));
        prefetch(&history->minor_piece_correction_entry(*this));
        prefetch(&history->nonpawn_correction_entry<WHITE>(*this));
        prefetch(&history->nonpawn_correction_entry<BLACK>(*this));
    }

    if (captured)
    {
        remove_piece(from);
        swap_piece(to, pc);
    }
    else
        move_piece(from, to);

    st->capturedPiece = captured;
    st->checkersBB    = givesCheck ? checkers_to(us, king_square(them)) : Bitboard(0);
    assert(givesCheck == bool(checkers_to(us, king_square(them))));

    set_extra_bitboards();

    st->piecePlacement = pack_pieces(board);

    assert(pos_is_ok());
    assert(dp.pc != NO_PIECE);
    assert(!bool(captured) ^ (dp.remove_sq != SQ_NONE));
    assert(dp.from != SQ_NONE && dp.to != SQ_NONE);
}


void Position::undo_move(Move m) {

    assert(m.is_ok());

    sideToMove = ~sideToMove;

    Square from = m.from_sq();
    Square to   = m.to_sq();

    if (from != to)
    {
        assert(empty(from));
        assert(type_of(st->capturedPiece) != KING);

        move_piece(to, from);

        if (st->capturedPiece)
            put_piece(st->capturedPiece, to);
    }

    stateIdx = (stateIdx - 1) & (MAX_HIST - 1);
    st       = &stateInfos[stateIdx];
    --gamePly;

    --filter[st->key];

    assert(pos_is_ok());
}


Key Position::prefetch_key(Move m) const {
    Square from = m.from_sq();
    Square to   = m.to_sq();
    if (from == to)
        return adjust_key60<true>(st->key ^ Zobrist::side);

    Piece pc       = piece_on(from);
    Piece captured = piece_on(to);
    Key   k        = st->key ^ Zobrist::side;

    k ^= Zobrist::psq[captured][to] ^ Zobrist::psq[pc][to] ^ Zobrist::psq[pc][from];

    if (captured)
        return k;

    return adjust_key60<true>(k);
}


void Position::do_null_move() {

    assert(!checkers());

    ++filter[st->key];

    StateInfo* previousSt = st;
    stateIdx              = (stateIdx + 1) & (MAX_HIST - 1);
    st                    = &stateInfos[stateIdx];

    std::memcpy(st, previousSt, offsetof(StateInfo, blockersForKing));
    st->piecePlacement = previousSt->piecePlacement;
    st->move           = Move::null();
    st->pass           = false;
    st->pliesFromNull  = 0;

    st->key ^= Zobrist::side;
    st->repWindow     = 0;
    st->capturedPiece = NO_PIECE;

    sideToMove = ~sideToMove;

    st->blockersForKing[WHITE] = previousSt->blockersForKing[WHITE];
    st->blockersForKing[BLACK] = previousSt->blockersForKing[BLACK];
    st->pinners[WHITE]         = previousSt->pinners[WHITE];
    st->pinners[BLACK]         = previousSt->pinners[BLACK];
    set_check_squares();

    assert(pos_is_ok());
}


void Position::undo_null_move() {

    assert(!checkers());

    stateIdx   = (stateIdx - 1) & (MAX_HIST - 1);
    st         = &stateInfos[stateIdx];
    sideToMove = ~sideToMove;

    --filter[st->key];
}


// Korean Janggi Static Exchange Evaluation (SEE):
// Respects Janggi piece values (P<B<A<N<C<R<K), no flying general,
// no cannon-capturing-cannon, and rook/cannon/horse/elephant X-ray discoveries.
bool Position::see_ge(Move m, int threshold) const {

    assert(m.is_ok());

    Square from = m.from_sq(), to = m.to_sq();
    if (from == to)
        return 0 >= threshold;

    assert(piece_on(from) != NO_PIECE);

    int swap = PieceValue[piece_on(to)] - threshold;
    if (swap < 0)
        return false;

    swap = PieceValue[piece_on(from)] - swap;
    if (swap <= 0)
        return true;

    assert(color_of(piece_on(from)) == sideToMove);
    Bitboard  occupied   = pieces() ^ from ^ to;
    Bitboard  curCannons = pieces(CANNON) & occupied;
    PieceType occupant   = type_of(piece_on(from));
    Color     stm        = sideToMove;

    Bitboard attackers  = attackers_to(to, occupied, curCannons);
    Bitboard nonCannons = attackers & ~pieces(CANNON);
    Bitboard cannons    = attackers & pieces(CANNON);
    Bitboard stmAttackers, bb;
    int      res = 1;

    while (true)
    {
        stm = ~stm;
        attackers &= occupied;

        stmAttackers = attackers & pieces(stm);
        if (occupant == CANNON)
            stmAttackers &= ~pieces(CANNON);

        if (!stmAttackers)
            break;

        if (pinners(~stm) & occupied)
        {
            stmAttackers &= ~blockers_for_king(stm);
            if (!stmAttackers)
                break;
        }

        res ^= 1;

        auto update_rays = [&](Square removedSq) {
            occupied ^= removedSq;
            curCannons &= occupied;
            nonCannons |= (attacks_bb(ROOK, to, occupied) & pieces(ROOK))
                        | (attacks_bb(KNIGHT_TO, to, occupied) & pieces(KNIGHT))
                        | bishop_to_attacks_bb(to, occupied, pieces(BISHOP));
            cannons   = cannon_reach_bb(to, occupied, curCannons) & pieces(CANNON);
            attackers = nonCannons | cannons;
        };

        if ((bb = stmAttackers & pieces(PAWN)))
        {
            if ((swap = PawnValue - swap) < res)
                break;
            occupant = PAWN;
            update_rays(lsb(bb));
        }
        else if ((bb = stmAttackers & pieces(BISHOP)))
        {
            if ((swap = BishopValue - swap) < res)
                break;
            occupant = BISHOP;
            update_rays(lsb(bb));
        }
        else if ((bb = stmAttackers & pieces(ADVISOR)))
        {
            if ((swap = AdvisorValue - swap) < res)
                break;
            occupant = ADVISOR;
            update_rays(lsb(bb));
        }
        else if ((bb = stmAttackers & pieces(KNIGHT)))
        {
            if ((swap = KnightValue - swap) < res)
                break;
            occupant = KNIGHT;
            update_rays(lsb(bb));
        }
        else if ((bb = stmAttackers & pieces(CANNON)))
        {
            if ((swap = CannonValue - swap) < res)
                break;
            occupant = CANNON;
            update_rays(lsb(bb));
        }
        else if ((bb = stmAttackers & pieces(ROOK)))
        {
            swap     = RookValue - swap;
            occupant = ROOK;
            update_rays(lsb(bb));
        }
        else  // KING
        {
            Bitboard oppAtt = attackers & ~pieces(stm);
            return oppAtt ? (res ^ 1) : res;
        }
    }

    return bool(res);
}


// Korean Janggi (janggimodern) game-end adjudication:
// 1. Consecutive double-pass -> immediate material counting result (13/7/5/3/3/2, Black +1.5)
// 2. 100-move rule (rule60 >= 200) -> material counting result
// 3. Perpetual check illegal, move repetition illegal, 4-fold repetition -> material counting result
bool Position::rule_judge(Value& result, int ply) {

    const auto previous = [this](int d) -> const StateInfo& {
        return stateInfos[(stateIdx - d) & (MAX_HIST - 1)];
    };

    const auto convert_mate = [ply](Value v) -> Value {
        return v > VALUE_ZERO ? mate_in(ply) : v < VALUE_ZERO ? mated_in(ply) : VALUE_DRAW;
    };

    // 1. Consecutive double-pass (immediate game end by material counting)
    if (is_double_pass())
    {
        result = convert_mate(material_counting_result());
        return true;
    }

    // 2. 100-move rule (200 half-moves without capture)
    if (st->rule60 >= 200 && (!checkers() || MoveList<ALL>(*this).size()))
    {
        result = convert_mate(material_counting_result());
        return true;
    }

    // 3. Repetition rules (perpetual check illegal, move repetition illegal, 4-fold repetition)
    const int end = std::min(int(st->repWindow), int(st->pliesFromNull));
    if (end >= 4)
    {
        const StateInfo& prev2 = previous(2);
        const StateInfo& prev1 = previous(1);

        // Check if Kakao/janggimodern move repetition could be active
        int moveRepetition = 0;
        if (st->move.is_ok() && !st->pass
            && (prev2.move == reverse_move(st->move) || prev2.pass)
            && !prev1.checkersBB && !previous(3).checkersBB)
        {
            PieceType movedPt = type_of(piece_on(st->move.to_sq()));
            if (movedPt != KING && movedPt != ADVISOR)
                moveRepetition = (prev2.move == reverse_move(st->move)) ? 2 : 1;
        }

        if (filter[st->key] >= 1 || moveRepetition)
        {
            int  cnt           = 0;
            bool perpetualThem = st->checkersBB && prev2.checkersBB;
            bool perpetualUs   = prev1.checkersBB && previous(3).checkersBB;

            for (int i = 4; i <= end; i += 2)
            {
                if (moveRepetition > 0)
                {
                    if (i + 1 <= end && previous(i + 1).checkersBB)
                        moveRepetition = 0;
                    else if (moveRepetition < 4)
                    {
                        const Move refMove = (moveRepetition == 1) ? st->move : previous(i - 2).move;
                        if (previous(i).move == reverse_move(refMove))
                            moveRepetition++;
                        else
                            moveRepetition = 0;
                    }
                    else
                    {
                        assert(moveRepetition == 4);
                        const StateInfo& curSt  = previous(i - 2);
                        const StateInfo& prevSt = previous(i);
                        if (!prevSt.capturedPiece && curSt.move.is_ok() && prevSt.move.is_ok()
                            && curSt.move.from_sq() == prevSt.move.to_sq())
                        {
                            result = mate_in(ply);
                            return true;
                        }
                        else
                            moveRepetition = 0;
                    }
                }

                const StateInfo& stp = previous(i);
                perpetualThem &= bool(stp.checkersBB);

                if (stp.key == st->key && stp.piecePlacement == st->piecePlacement)
                {
                    ++cnt;
                    if (perpetualThem || perpetualUs)
                    {
                        // Perpetual check is illegal (adjudicate at 2-fold after root or 4-fold)
                        if (cnt >= 3 || ply > i)
                        {
                            result = !perpetualUs   ? mate_in(ply)
                                   : !perpetualThem ? mated_in(ply)
                                                    : convert_mate(material_counting_result());
                            return true;
                        }
                    }
                    else if (cnt >= 3)
                    {
                        // 4-fold repetition -> Janggi material counting
                        result = convert_mate(material_counting_result());
                        return true;
                    }
                }

                if (i + 1 <= end)
                    perpetualUs &= bool(previous(i + 1).checkersBB);
            }
        }
    }

    return false;
}


std::optional<PositionSetError> Position::flip() {

    string            f, token;
    std::stringstream ss(fen());

    for (Rank r = RANK_9;; --r)
    {
        std::getline(ss, token, r > RANK_0 ? '/' : ' ');
        f.insert(0, token + (f.empty() ? " " : "/"));

        if (r == RANK_0)
            break;
    }

    ss >> token;
    f += (token == "w" ? "B " : "W ");

    ss >> token;
    f += token + " ";

    std::transform(f.begin(), f.end(), f.begin(),
                   [](unsigned char c) { return char(islower(c) ? toupper(c) : tolower(c)); });

    ss >> token;
    f += token;

    std::getline(ss, token);
    f += token;

    return set(f);
}

void Position::copy_state_infos(const Position& other) {
    std::memcpy(stateInfos, other.stateInfos, sizeof(stateInfos));
    stateIdx = other.stateIdx;
    st       = &stateInfos[stateIdx];
}


bool Position::pos_is_ok() const {

    if ((sideToMove != WHITE && sideToMove != BLACK) || piece_on(king_square(WHITE)) != W_KING
        || piece_on(king_square(BLACK)) != B_KING)
        assert(0 && "pos_is_ok: Default");

    if (count<KING>(WHITE) != 1 || count<KING>(BLACK) != 1
        || checkers_to(sideToMove, king_square(~sideToMove)))
        assert(0 && "pos_is_ok: Kings");

    if (count<PAWN>(WHITE) > 5 || count<PAWN>(BLACK) > 5)
        assert(0 && "pos_is_ok: Pawns");

    if ((pieces(WHITE) & pieces(BLACK)) || (pieces(WHITE) | pieces(BLACK)) != pieces()
        || popcount(pieces(WHITE)) > 16 || popcount(pieces(BLACK)) > 16)
        assert(0 && "pos_is_ok: Bitboards");

    for (PieceType p1 = ROOK; p1 <= KING; ++p1)
        for (PieceType p2 = PieceType(p1 + 1); p2 <= KING; ++p2)
            if (pieces(p1) & pieces(p2))
                assert(0 && "pos_is_ok: Bitboards");

    for (Piece pc : Pieces)
        if (pieceCount[pc] != popcount(pieces(color_of(pc), type_of(pc)))
            || pieceCount[pc] != std::count(board.begin(), board.end(), pc))
            assert(0 && "pos_is_ok: Pieces");

    return true;
}

}  // namespace Stockfish
