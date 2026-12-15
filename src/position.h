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

#ifndef POSITION_H_INCLUDED
#define POSITION_H_INCLUDED

#include <array>
#include <cassert>
#include <cstring>
#include <iosfwd>
#include <optional>
#include <stdexcept>
#include <string>

#include "attacks.h"
#include "bitboard.h"
#include "misc.h"
#include "types.h"

namespace Stockfish {

struct SharedHistories;

// StateInfo struct stores information needed to restore a Position object to
// its previous state when we retract a move.
struct StateInfo {

    // Copied when making a move
    Key   pawnKey;
    Key   minorPieceKey;
    Key   nonPawnKey[COLOR_NB];
    Value majorMaterial[COLOR_NB];
    Value nonPawnMaterial[COLOR_NB];
    int   rule60;  // 100-move (200 halfmove) counter for janggimodern
    u16   repWindow;
    u16   pliesFromNull;

    // Not copied when making a move (will be recomputed anyhow)
    Key                           key;
    Bitboard                      checkersBB;
    Bitboard                      blockersForKing[COLOR_NB];
    Bitboard                      pinners[COLOR_NB];
    Bitboard                      checkSquares[PIECE_TYPE_NB];
    Bitboard                      threats[PIECE_TYPE_NB];
    Piece                         capturedPiece;
    bool                          pass;
    Move                          move;
    std::array<u8, SQUARE_NB / 2> piecePlacement;
};

struct PositionSetError: std::runtime_error {
    using std::runtime_error::runtime_error;
};

class Position {
   public:
    Position()                           = default;
    Position(const Position&)            = delete;
    Position& operator=(const Position&) = delete;

    // FEN string input/output
    std::optional<PositionSetError> set(const std::string& fenStr);
    std::optional<PositionSetError> set(const Position& pos);
    std::string                     fen() const;

    // Position representation
    Bitboard pieces() const;  // All pieces
    template<typename... PieceTypes>
    Bitboard pieces(PieceTypes... pts) const;
    Bitboard pieces(Color c) const;
    template<typename... PieceTypes>
    Bitboard                            pieces(Color c, PieceTypes... pts) const;
    Piece                               piece_on(Square s) const;
    const std::array<Piece, SQUARE_NB>& piece_array() const;
    bool                                empty(Square s) const;
    template<PieceType Pt>
    int count(Color c) const;
    template<PieceType Pt>
    int    count() const;
    Square king_square(Color c) const;

    // Checking
    Bitboard checkers() const;
    Bitboard blockers_for_king(Color c) const;
    Bitboard check_squares(PieceType pt) const;
    Bitboard pinners(Color c) const;

    // Attacks to/from a given square
    Bitboard attackers_to(Square s) const;
    Bitboard attackers_to(Square s, Bitboard occupied) const;
    Bitboard attackers_to(Square s, Bitboard occupied, Bitboard cannons) const;
    template<Color c>
    void     update_blockers() const;
    Bitboard checkers_to(Color c, Square s) const;
    Bitboard checkers_to(Color c, Square s, Bitboard occupied) const;
    Bitboard checkers_to(Color c, Square s, Bitboard occupied, Bitboard cannons) const;
    Bitboard xattacks_by(PieceType pt, Color c, Bitboard occupied) const;
    Bitboard threats_by(PieceType pt) const;

    // Properties of moves
    bool  legal(Move m) const;
    bool  capture(Move m) const;
    bool  gives_check(Move m) const;
    Piece moved_piece(Move m) const;
    Piece captured_piece() const;

    // Doing and undoing moves
    void do_move(Move m);
    void
    do_move(Move m, bool givesCheck, Dirties& dirties, const SharedHistories* worker = nullptr);
    void undo_move(Move m);
    void do_null_move();
    void undo_null_move();

    // Static Exchange Evaluation
    bool see_ge(Move m, int threshold = 0) const;

    // Accessing hash keys
    Key key() const;
    Key prefetch_key(Move m) const;
    Key pawn_key() const;
    Key minor_piece_key() const;
    Key non_pawn_key(Color c) const;

    // Other properties of the position
    Color side_to_move() const;
    int   game_ply() const;
    bool  rule_judge(Value& result, int ply = 0);
    int   rule60_count() const;
    Value major_material(Color c) const;
    Value major_material() const;
    Value non_pawn_material(Color c) const;
    Value non_pawn_material() const;
    Value material_counting_result() const;
    bool  is_double_pass() const;
    int   rep_window() const;

    // Position consistency check, for debugging
    bool                            pos_is_ok() const;
    std::optional<PositionSetError> flip();

    void copy_state_infos(const Position& other);

    void put_piece(Piece pc, Square s);
    void remove_piece(Square s);
    void swap_piece(Square s, Piece pc);

   private:
    // Initialization helpers
    void set_state() const;
    void set_extra_bitboards() const;
    void set_check_squares() const;
    void compute_threats() const;

    // Other helpers
    void move_piece(Square from, Square to);

    template<bool AfterMove = false>
    Key adjust_key60(Key k) const;

    // Data members
    std::array<Piece, SQUARE_NB>        board;
    std::array<Bitboard, PIECE_TYPE_NB> byTypeBB;
    std::array<Bitboard, COLOR_NB>      byColorBB;

    int   pieceCount[PIECE_NB];
    int   gamePly;
    Color sideToMove;

    // Bloom filter for fast repetition filtering
    BloomFilter filter;

    Dirties    scratchDirties;
    u16        stateIdx;
    StateInfo* st;
    StateInfo  stateInfos[MAX_HIST];
};

std::ostream& operator<<(std::ostream& os, const Position& pos);

inline Color Position::side_to_move() const { return sideToMove; }

inline Piece Position::piece_on(Square s) const {
    assert(is_ok(s));
    return board[s];
}

inline const std::array<Piece, SQUARE_NB>& Position::piece_array() const { return board; }

inline bool Position::empty(Square s) const { return piece_on(s) == NO_PIECE; }

inline Piece Position::moved_piece(Move m) const { return piece_on(m.from_sq()); }

inline Bitboard Position::pieces() const { return byTypeBB[ALL_PIECES]; }

template<typename... PieceTypes>
inline Bitboard Position::pieces(PieceTypes... pts) const {
    return (byTypeBB[pts] | ...);
}

inline Bitboard Position::pieces(Color c) const { return byColorBB[c]; }

template<typename... PieceTypes>
inline Bitboard Position::pieces(Color c, PieceTypes... pts) const {
    return pieces(c) & pieces(pts...);
}

template<PieceType Pt>
inline int Position::count(Color c) const {
    return pieceCount[make_piece(c, Pt)];
}

template<PieceType Pt>
inline int Position::count() const {
    return count<Pt>(WHITE) + count<Pt>(BLACK);
}

inline Square Position::king_square(Color c) const {
    return c == WHITE ? lsb(u64(pieces(KING))) : Square(64 + lsb(u64(pieces(KING) >> 64)));
}

inline Bitboard Position::attackers_to(Square s) const {
    return attackers_to(s, pieces(), pieces(CANNON));
}

inline Bitboard Position::attackers_to(Square s, Bitboard occupied) const {
    return attackers_to(s, occupied, pieces(CANNON) & occupied);
}

inline Bitboard Position::checkers_to(Color c, Square s) const {
    return checkers_to(c, s, pieces(), pieces(CANNON));
}

inline Bitboard Position::checkers_to(Color c, Square s, Bitboard occupied) const {
    return checkers_to(c, s, occupied, pieces(CANNON) & occupied);
}

// Includes X-ray attacks through the king of color ~c (Korean Janggi: NO flying general!).
inline Bitboard Position::xattacks_by(PieceType pt, Color c, Bitboard occupied) const {

    Bitboard threats   = 0;
    Bitboard attackers = pieces(c, pt);
    if (pt == PAWN)
    {
        threats = shift(attackers, c == WHITE ? NORTH : SOUTH) | shift(attackers, WEST)
                | shift(attackers, EAST);
        Bitboard pd = attackers & PalaceDiagBB;
        if (pd)
            threats |= (shift(pd, c == WHITE ? NORTH_EAST : SOUTH_EAST)
                        | shift(pd, c == WHITE ? NORTH_WEST : SOUTH_WEST))
                     & PalaceDiagBB;
        return threats;
    }
    if (pt == CANNON)
    {
        const Bitboard cannons = pieces(CANNON);
        // Enemy cannon defends friendly pieces (including friendly cannons against King capture!),
        // and cannot attack opponent cannons.
        const Bitboard oppCannons = pieces(~c, CANNON);
        while (attackers)
            threats |= Attacks::cannon_reach_bb(pop_lsb(attackers), occupied, cannons) & ~oppCannons;
        return threats;
    }
    while (attackers)
    {
        Square s = pop_lsb(attackers);
        if (pt == PAWN)
            threats |= Attacks::attacks_bb(PAWN, s, c);
        else if (pt == KING || pt == ADVISOR)
            threats |= Attacks::attacks_bb(pt, s);
        else
            threats |= Attacks::attacks_bb(pt, s, occupied);
    }
    return threats;
}

inline Bitboard Position::threats_by(PieceType pt) const {
    if (!st->threats[ALL_PIECES])
        compute_threats();
    return st->threats[pt];
}

inline Bitboard Position::checkers() const { return st->checkersBB; }

inline Bitboard Position::blockers_for_king(Color c) const { return st->blockersForKing[c]; }

inline Bitboard Position::pinners(Color c) const { return st->pinners[c]; }

inline Bitboard Position::check_squares(PieceType pt) const { return st->checkSquares[pt]; }

inline Key Position::key() const { return adjust_key60(st->key); }

template<bool AfterMove>
inline Key Position::adjust_key60(Key k) const {
    return (st->rule60 < (14 - AfterMove) ? k
                                          : k ^ make_key((st->rule60 - (14 - AfterMove)) / 8) << 1)
         ^ (filter[k] ? make_key(31) << 1 : 0);
}

inline Key Position::pawn_key() const { return st->pawnKey ^ sideToMove; }

inline Key Position::minor_piece_key() const { return st->minorPieceKey ^ sideToMove; }

inline Key Position::non_pawn_key(Color c) const { return st->nonPawnKey[c] ^ sideToMove; }

inline Value Position::major_material(Color c) const { return st->majorMaterial[c]; }

inline Value Position::major_material() const {
    return major_material(WHITE) + major_material(BLACK);
}

inline Value Position::non_pawn_material(Color c) const { return st->nonPawnMaterial[c]; }

inline Value Position::non_pawn_material() const {
    return non_pawn_material(WHITE) + non_pawn_material(BLACK);
}

// Korean Janggi material counting (13/7/5/3/3/2, Black +1.5 komi -> -1 integer offset)
// Returns VALUE_MATE if sideToMove wins on points, -VALUE_MATE otherwise.
inline Value Position::material_counting_result() const {
    int mc = 13 * (count<ROOK>(WHITE) - count<ROOK>(BLACK))
           + 7 * (count<CANNON>(WHITE) - count<CANNON>(BLACK))
           + 5 * (count<KNIGHT>(WHITE) - count<KNIGHT>(BLACK))
           + 3 * (count<BISHOP>(WHITE) - count<BISHOP>(BLACK))
           + 3 * (count<ADVISOR>(WHITE) - count<ADVISOR>(BLACK))
           + 2 * (count<PAWN>(WHITE) - count<PAWN>(BLACK)) - 1;
    Value res = mc > 0 ? VALUE_MATE : -VALUE_MATE;
    return sideToMove == WHITE ? res : -res;
}

inline bool Position::is_double_pass() const {
    return st->pliesFromNull > 0 && st->pass
        && stateInfos[(stateIdx - 1) & (MAX_HIST - 1)].pass;
}

inline int Position::rep_window() const { return st->repWindow; }

inline int Position::game_ply() const { return gamePly; }

inline int Position::rule60_count() const { return st->rule60; }

inline bool Position::capture(Move m) const {
    assert(m.is_ok());
    return m.from_sq() != m.to_sq() && !empty(m.to_sq());
}

inline Piece Position::captured_piece() const { return st->capturedPiece; }

inline void Position::put_piece(Piece pc, Square s) {
    board[s] = pc;
    byTypeBB[ALL_PIECES] |= byTypeBB[type_of(pc)] |= s;
    byColorBB[color_of(pc)] |= s;
    pieceCount[pc]++;
    pieceCount[make_piece(color_of(pc), ALL_PIECES)]++;
}

inline void Position::remove_piece(Square s) {
    Piece pc = board[s];
    byTypeBB[ALL_PIECES] ^= s;
    byTypeBB[type_of(pc)] ^= s;
    byColorBB[color_of(pc)] ^= s;
    board[s] = NO_PIECE;
    pieceCount[pc]--;
    pieceCount[make_piece(color_of(pc), ALL_PIECES)]--;
}

inline void Position::move_piece(Square from, Square to) {
    Piece    pc     = board[from];
    Bitboard fromTo = from | to;
    byTypeBB[ALL_PIECES] ^= fromTo;
    byTypeBB[type_of(pc)] ^= fromTo;
    byColorBB[color_of(pc)] ^= fromTo;
    board[from] = NO_PIECE;
    board[to]   = pc;
}

inline void Position::swap_piece(Square s, Piece pc) {
    remove_piece(s);
    put_piece(pc, s);
}

inline void Position::do_move(Move m) { do_move(m, gives_check(m), scratchDirties); }

inline std::optional<PositionSetError> Position::set(const Position& pos) {
    auto err = set(pos.fen());
    if (!err)
        std::memcpy(&filter, &pos.filter, sizeof(BloomFilter));
    return err;
}

}  // namespace Stockfish

#endif  // #ifndef POSITION_H_INCLUDED
