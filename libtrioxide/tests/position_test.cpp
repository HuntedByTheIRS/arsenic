#include <cstdint>
#include <iostream>
#include <string>
#include <string_view>

#include "trioxide/bitboard.hpp"
#include "trioxide/fen.hpp"
#include "trioxide/movegen.hpp"
#include "trioxide/position.hpp"
#include "trioxide/zobrist.hpp"

namespace {

int failures = 0;

void check(bool cond, std::string_view what) {
  if (!cond) {
    std::cerr << "FAIL: " << what << '\n';
    ++failures;
  }
}

struct Rng {
  std::uint64_t state;

  std::uint32_t next() noexcept {
    state ^= state << 13;
    state ^= state >> 7;
    state ^= state << 17;
    return static_cast<std::uint32_t>(state >> 16);
  }

  std::uint32_t below(std::uint32_t limit) noexcept {
    return next() % limit;
  }
};

void check_consistent(const trioxide::position::Position& pos,
                      const std::string& label, bool check_key = true) {
  using namespace trioxide::types;
  using namespace trioxide::position;
  using namespace trioxide::bitboard;

  for (int color_index = 0; color_index < 2; ++color_index) {
    const Color color = static_cast<Color>(color_index);
    Bitboard board_union = 0;
    for (int type_index = 0; type_index < 6; ++type_index) {
      const PieceType type = static_cast<PieceType>(type_index);
      Bitboard scanned = 0;
      for (unsigned square = 0; square < 64; ++square) {
        const Piece piece = pos.piece_on(static_cast<Square>(square));
        if (piece != Piece::None && color_of(piece) == color &&
            type_of(piece) == type) {
          scanned |= square_bb(static_cast<Square>(square));
        }
      }
      check(pos.pieces(color, type) == scanned,
            label + " pieces bitboard matches board");
      board_union |= scanned;
    }
    check(pos.occupancy(color) == board_union,
          label + " occupancy matches pieces");
    const Square king = pos.king_square(color);
    const Square expected_king = lsb(pos.pieces(color, PieceType::King));
    check(king == expected_king, label + " king square matches pieces");
    if (king != Square::None) {
      check(pos.piece_on(king) == make_piece(color, PieceType::King),
            label + " king square holds king");
    }
  }
  check(pos.occupancy() ==
            (pos.occupancy(Color::White) | pos.occupancy(Color::Black)),
        label + " total occupancy matches colors");
  if (check_key) {
    check(pos.key() == trioxide::zobrist::compute_key(pos),
          label + " key matches recompute");
  }
}

bool same_state(const trioxide::position::Position& a,
                const trioxide::position::Position& b) {
  using namespace trioxide::types;
  if (a.side_to_move() != b.side_to_move() ||
      a.castling_rights() != b.castling_rights() ||
      a.ep_square() != b.ep_square() ||
      a.halfmove_clock() != b.halfmove_clock() ||
      a.fullmove_number() != b.fullmove_number() ||
      a.occupancy() != b.occupancy()) {
    return false;
  }
  for (int color = 0; color < 2; ++color) {
    for (int type = 0; type < 6; ++type) {
      if (a.pieces(static_cast<Color>(color), static_cast<PieceType>(type)) !=
          b.pieces(static_cast<Color>(color), static_cast<PieceType>(type))) {
        return false;
      }
    }
  }
  for (unsigned square = 0; square < 64; ++square) {
    if (a.piece_on(static_cast<Square>(square)) !=
        b.piece_on(static_cast<Square>(square))) {
      return false;
    }
  }
  return true;
}

void check_random_mutations() {
  using namespace trioxide::types;
  using namespace trioxide::position;

  Position pos;
  Rng rng{0x123456789abcdef0ULL};
  for (int step = 0; step < 2000; ++step) {
    const Square square = static_cast<Square>(rng.below(65));
    if (rng.below(2) == 0) {
      const Piece piece = static_cast<Piece>(rng.below(13));
      pos.put_piece(square, piece);
    } else {
      pos.clear_square(square);
    }
    if (rng.below(4) == 0) {
      pos.set_side_to_move(rng.below(2) == 0 ? Color::White : Color::Black);
    }
    if (rng.below(4) == 0) {
      pos.set_castling_rights(static_cast<CastlingRight>(rng.below(16)));
    }
    if (rng.below(4) == 0) {
      pos.set_ep_square(static_cast<Square>(rng.below(65)));
    }
    check_consistent(pos, "random mutation step " + std::to_string(step));
    if (failures > 20) {
      break;
    }
  }
}

void check_random_games() {
  using namespace trioxide::types;
  using namespace trioxide::position;
  using namespace trioxide::movegen;

  const std::string_view fens[] = {
      trioxide::fen::kStartFen,
      "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
      "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
      "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
      "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
      "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
      "4k3/8/8/8/8/8/8/4K2R w K - 0 1",
      "4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1",
      "8/P7/8/8/8/8/7p/4K2k w - - 0 1",
  };
  for (const std::string_view fen : fens) {
    const auto parsed = trioxide::fen::parse_fen(fen);
    check(parsed.has_value(), "random game parse fen");
    if (!parsed.has_value()) {
      continue;
    }
    check_consistent(*parsed, "parsed fen");
    Position normal = *parsed;
    Position keyless = *parsed;
    Rng rng{0x9e3779b97f4a7c15ULL};
    for (int ply = 0; ply < 120; ++ply) {
      const auto moves = generate_legal(normal);
      if (moves.empty()) {
        break;
      }
      const auto move = moves[static_cast<std::size_t>(rng.below(
          static_cast<std::uint32_t>(moves.size())))];
      normal.apply_move(move);
      keyless.apply_move_no_key(move);
      check(same_state(normal, keyless), "key-free moves match full moves");
      check_consistent(normal, "game ply " + std::to_string(ply));
      check_consistent(keyless, "key-free game ply " + std::to_string(ply),
                       false);
      keyless.refresh_key();
      check(keyless.key() == normal.key(),
            "key-free refresh matches full key");
      if (failures > 20) {
        return;
      }
    }
  }
}

void check_null_and_empty_moves() {
  using namespace trioxide::position;
  using namespace trioxide::move;
  using namespace trioxide::types;

  const auto start = trioxide::fen::parse_fen(trioxide::fen::kStartFen);
  check(start.has_value(), "null test parse start");
  if (!start.has_value()) {
    return;
  }
  Position unchanged = *start;
  const auto key = unchanged.key();
  unchanged.apply_move(Move::none());
  check(same_state(unchanged, *start), "null move leaves board unchanged");
  check(unchanged.key() == key, "null move leaves key unchanged");
  unchanged.apply_move_no_key(Move::none());
  check(same_state(unchanged, *start),
        "key-free null move leaves board unchanged");
  check(unchanged.key() == key, "key-free null move leaves key unchanged");
  unchanged.apply_move(Move(Square::A3, Square::A4));
  check(same_state(unchanged, *start), "empty-source move leaves board unchanged");
  check(unchanged.key() == key, "empty-source move leaves key unchanged");
  check_consistent(unchanged, "after null and empty moves");
}

}  // namespace

int main() {
  using namespace trioxide::types;
  using namespace trioxide::position;
  using namespace trioxide::bitboard;
  using namespace trioxide::zobrist;

  static_assert(make_piece(Color::White, PieceType::King) == Piece::WhiteKing);
  static_assert(make_piece(Color::Black, PieceType::Pawn) == Piece::BlackPawn);
  static_assert(make_piece(Color::White, PieceType::None) == Piece::None);
  static_assert(type_of(Piece::WhiteKnight) == PieceType::Knight);
  static_assert(type_of(Piece::BlackQueen) == PieceType::Queen);
  static_assert(type_of(Piece::None) == PieceType::None);
  static_assert(color_of(Piece::WhiteRook) == Color::White);
  static_assert(color_of(Piece::BlackRook) == Color::Black);

  const CastlingRight both = CastlingRight::WhiteKingSide | CastlingRight::WhiteQueenSide;
  check(has_castling(both, CastlingRight::WhiteKingSide), "has_castling K");
  check(has_castling(both, CastlingRight::WhiteQueenSide), "has_castling Q");
  check(!has_castling(both, CastlingRight::BlackKingSide), "has_castling no k");

  Position pos;
  check(pos.side_to_move() == Color::White, "default side");
  check(pos.castling_rights() == CastlingRight::None, "default castling");
  check(pos.ep_square() == Square::None, "default ep");
  check(pos.halfmove_clock() == 0, "default halfmove");
  check(pos.fullmove_number() == 1, "default fullmove");
  check(pos.occupancy() == 0, "default occupancy");
  check(pos.piece_on(Square::A1) == Piece::None, "default A1 empty");
  check(pos.is_empty(Square::A1), "default A1 is_empty");
  check(pos.king_square(Color::White) == Square::None, "default white king");
  check(pos.pieces(Color::White, PieceType::None) == 0, "pieces none type");
  check(pos.key() == 0, "default key");
  check(pos.key() == compute_key(pos), "default key matches recompute");

  pos.put_piece(Square::E4, Piece::WhitePawn);
  check(pos.pieces(Color::White, PieceType::Pawn) == square_bb(Square::E4), "put white pawn");
  check(pos.occupancy(Color::White) == square_bb(Square::E4), "white occupancy");
  check(pos.occupancy() == square_bb(Square::E4), "total occupancy");
  check(pos.piece_on(Square::E4) == Piece::WhitePawn, "piece_on E4");
  check(!pos.is_empty(Square::E4), "E4 not empty");
  check(pos.key() == piece_key(Piece::WhitePawn, Square::E4), "put white pawn key");
  check(pos.key() == compute_key(pos), "put white pawn key matches recompute");

  pos.put_piece(Square::E4, Piece::BlackKnight);
  check(pos.pieces(Color::White, PieceType::Pawn) == 0, "replaced clears white pawn");
  check(pos.pieces(Color::Black, PieceType::Knight) == square_bb(Square::E4), "replaced sets black knight");
  check(pos.occupancy(Color::White) == 0, "replaced white occupancy");
  check(pos.occupancy(Color::Black) == square_bb(Square::E4), "replaced black occupancy");
  check(pos.piece_on(Square::E4) == Piece::BlackKnight, "replaced piece_on");
  check(pos.key() == piece_key(Piece::BlackKnight, Square::E4), "replaced piece key");
  check(pos.key() == compute_key(pos), "replaced piece key matches recompute");

  pos.put_piece(Square::None, Piece::WhitePawn);
  check(pos.occupancy() == square_bb(Square::E4), "put_piece None square ignored");
  pos.put_piece(Square::E4, Piece::None);
  check(pos.occupancy() == 0, "put_piece None clears");
  check(pos.piece_on(Square::E4) == Piece::None, "piece_on cleared");
  check(pos.key() == 0, "cleared piece key");
  check(pos.key() == compute_key(pos), "cleared piece key matches recompute");

  pos.put_piece(Square::D1, Piece::WhiteKing);
  pos.put_piece(Square::D8, Piece::BlackKing);
  check(pos.king_square(Color::White) == Square::D1, "white king square");
  check(pos.king_square(Color::Black) == Square::D8, "black king square");
  check(pos.key() == (piece_key(Piece::WhiteKing, Square::D1) ^
                      piece_key(Piece::BlackKing, Square::D8)),
        "two kings key");
  check(pos.key() == compute_key(pos), "two kings key matches recompute");

  pos.clear_square(Square::D1);
  check(pos.piece_on(Square::D1) == Piece::None, "clear_square D1");
  check(pos.king_square(Color::White) == Square::None, "king removed");
  pos.clear_square(Square::None);
  pos.clear_square(Square::E4);
  check(pos.piece_on(Square::D8) == Piece::BlackKing, "unrelated piece kept");
  check(pos.key() == piece_key(Piece::BlackKing, Square::D8), "cleared king key");
  check(pos.key() == compute_key(pos), "cleared king key matches recompute");

  const Key before_setters = pos.key();
  pos.set_side_to_move(Color::Black);
  pos.set_castling_rights(both);
  pos.set_ep_square(Square::E3);
  const Key before_clocks = pos.key();
  pos.set_halfmove_clock(12);
  pos.set_fullmove_number(34);
  check(pos.side_to_move() == Color::Black, "set side");
  check(pos.castling_rights() == both, "set castling");
  check(pos.ep_square() == Square::E3, "set ep");
  check(pos.halfmove_clock() == 12, "set halfmove");
  check(pos.fullmove_number() == 34, "set fullmove");
  check(pos.key() == (before_setters ^ side_key() ^ castling_key(both) ^
                      ep_key(Square::E3)),
        "setters update key incrementally");
  check(pos.key() == before_clocks, "clocks keep key");
  check(pos.key() == compute_key(pos), "setters key matches recompute");
  pos.refresh_key();
  check(pos.key() == before_clocks, "refresh_key reproduces key");

  check_random_mutations();
  check_random_games();
  check_null_and_empty_moves();

  if (failures != 0) {
    std::cerr << failures << " check(s) failed\n";
    return 1;
  }
  std::cout << "position_test passed\n";
  return 0;
}
