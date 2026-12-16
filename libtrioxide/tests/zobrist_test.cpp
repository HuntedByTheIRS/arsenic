#include <cstdint>
#include <iostream>
#include <string>
#include <string_view>

#include "trioxide/bitboard.hpp"
#include "trioxide/fen.hpp"
#include "trioxide/move.hpp"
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

void check_key_matches(const trioxide::position::Position& pos,
                       std::string_view what) {
  check(pos.key() == trioxide::zobrist::compute_key(pos), what);
}

void check_castle_move(std::string_view fen, trioxide::move::Move move,
                       trioxide::types::Piece king,
                       trioxide::types::Square king_to,
                       trioxide::types::Piece rook,
                       trioxide::types::Square rook_to,
                       std::string_view name) {
  using namespace trioxide::types;
  auto parsed = trioxide::fen::parse_fen(fen);
  check(parsed.has_value(), std::string(name) + " parse");
  if (!parsed.has_value()) {
    return;
  }
  check_key_matches(*parsed, std::string(name) + " initial key matches");
  const Key before = parsed->key();
  parsed->apply_move(move);
  check(parsed->key() != before, std::string(name) + " changes key");
  check_key_matches(*parsed, std::string(name) + " key matches after castle");
  check(parsed->piece_on(king_to) == king, std::string(name) + " king destination");
  check(parsed->piece_on(rook_to) == rook, std::string(name) + " rook destination");
  check(parsed->castling_rights() == CastlingRight::None,
        std::string(name) + " rights cleared");
}

std::uint64_t walk_keys(const trioxide::position::Position& pos, int depth,
                        std::uint64_t& bad_keys, std::uint64_t& unchanged) {
  std::uint64_t nodes = 0;
  const auto moves = trioxide::movegen::generate_legal(pos);
  for (const auto& move : moves) {
    trioxide::position::Position child = pos;
    child.apply_move(move);
    if (child.key() != trioxide::zobrist::compute_key(child)) {
      ++bad_keys;
    }
    if (child.key() == pos.key()) {
      ++unchanged;
    }
    if (depth > 1) {
      nodes += walk_keys(child, depth - 1, bad_keys, unchanged);
    } else {
      ++nodes;
    }
  }
  return nodes;
}

void check_walk_keys(std::string_view name, std::string_view fen, int depth,
                     std::uint64_t expected_nodes) {
  const auto parsed = trioxide::fen::parse_fen(fen);
  check(parsed.has_value(), std::string(name) + " parse");
  if (!parsed.has_value()) {
    return;
  }
  check_key_matches(*parsed, std::string(name) + " root key matches");
  std::uint64_t bad_keys = 0;
  std::uint64_t unchanged = 0;
  const std::uint64_t nodes = walk_keys(*parsed, depth, bad_keys, unchanged);
  check(nodes == expected_nodes, std::string(name) + " node count");
  check(bad_keys == 0, std::string(name) + " node keys match recompute");
  check(unchanged == 0, std::string(name) + " moves change key");
}

}  // namespace

int main() {
  using namespace trioxide::types;
  using namespace trioxide::position;
  using namespace trioxide::bitboard;
  using namespace trioxide::fen;
  using namespace trioxide::move;
  using namespace trioxide::zobrist;

  const auto start = parse_fen(kStartFen);
  check(start.has_value(), "parse start");
  if (!start.has_value()) {
    return 1;
  }

  const Key start_key = compute_key(*start);
  check(start_key != 0, "start key nonzero");
  check(start->key() == start_key, "start key() matches compute_key");
  check(compute_key(*start) == start_key, "start key deterministic");

  Position copy = *start;
  copy.put_piece(Square::E2, Piece::WhitePawn);
  check(compute_key(copy) == start_key, "put_piece does not change key");

  Position moved = *start;
  moved.clear_square(Square::E2);
  moved.put_piece(Square::E4, Piece::WhitePawn);
  const Key moved_key = compute_key(moved);
  check(moved_key != start_key, "pawn move changes key");
  check(moved_key == (start_key ^ piece_key(Piece::WhitePawn, Square::E2) ^
                      piece_key(Piece::WhitePawn, Square::E4)),
        "piece key xor matches incremental change");

  Position flipped = *start;
  flipped.set_side_to_move(Color::Black);
  check(compute_key(flipped) == (start_key ^ side_key()), "side key toggles");

  Position no_castling = *start;
  no_castling.set_castling_rights(CastlingRight::None);
  check(compute_key(no_castling) ==
            (start_key ^ castling_key(CastlingRight::WhiteKingSide |
                                      CastlingRight::WhiteQueenSide |
                                      CastlingRight::BlackKingSide |
                                      CastlingRight::BlackQueenSide)),
        "castling key changes");

  Position with_ep = *start;
  with_ep.set_ep_square(Square::E3);
  check(compute_key(with_ep) == (start_key ^ ep_key(Square::E3)), "ep key changes");

  Position clocks = *start;
  clocks.set_halfmove_clock(42);
  clocks.set_fullmove_number(99);
  check(compute_key(clocks) == start_key, "clocks do not affect key");

  check(start_key == 0x6520b8ea39f7ca92ULL, "start key known value");
  check(compute_key(*start) == 0x6520b8ea39f7ca92ULL,
        "start key known value deterministic");
  check(piece_key(Piece::WhitePawn, Square::E4) == 0xee521d7a0f4d3872ULL,
        "piece key known value");
  check(piece_key(Piece::BlackKing, Square::A8) == 0x5b92f7a78b315407ULL,
        "black king key known value");
  const CastlingRight all_castling =
      CastlingRight::WhiteKingSide | CastlingRight::WhiteQueenSide |
      CastlingRight::BlackKingSide | CastlingRight::BlackQueenSide;
  check(castling_key(all_castling) == 0xf1967332fb44fe31ULL,
        "castling key known value");
  check(ep_key(Square::E3) == 0x982fad98f4955b0bULL,
        "ep key known value");
  check(side_key() == 0x4329a1e75142a10eULL, "side key known value");
  check(castling_key(CastlingRight::None) == 0, "castling key none zero");
  check(ep_key(Square::None) == 0, "ep key none zero");
  check(piece_key(Piece::None, Square::E4) == 0, "piece key none zero");
  check(piece_key(Piece::WhitePawn, Square::E4) != piece_key(Piece::BlackPawn, Square::E4),
        "piece key color differs");
  check(piece_key(Piece::WhitePawn, Square::E4) != piece_key(Piece::WhitePawn, Square::D4),
        "piece key square differs");
  check(side_key() != 0, "side key nonzero");

  check(compute_key(*parse_fen(
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1")) ==
            0x4cfb72872d4ded3aULL,
        "kiwipete key known value");
  check(compute_key(*parse_fen(
            "rnbqkbnr/ppp1pppp/8/8/3pP3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 3")) ==
            0xdb89468b67cd2b7cULL,
        "en passant position key known value");

  Position empty;
  check(compute_key(empty) == 0, "empty position key zero");
  check(empty.key() == 0, "empty position key() zero");

  Position manual;
  check(manual.key() == 0, "manual empty key zero");
  manual.put_piece(Square::E4, Piece::WhitePawn);
  check(manual.key() == piece_key(Piece::WhitePawn, Square::E4),
        "put_piece sets incremental key");
  check_key_matches(manual, "put_piece key matches recompute");
  manual.put_piece(Square::E4, Piece::BlackKnight);
  check(manual.key() == piece_key(Piece::BlackKnight, Square::E4),
        "replacing piece replaces key");
  check_key_matches(manual, "replaced piece key matches recompute");
  manual.clear_square(Square::E4);
  check(manual.key() == 0, "clear_square removes key");
  check_key_matches(manual, "clear_square key matches recompute");
  manual.clear_square(Square::E4);
  manual.clear_square(Square::None);
  manual.put_piece(Square::None, Piece::WhitePawn);
  manual.put_piece(Square::E4, Piece::None);
  check(manual.key() == 0, "no-op piece mutations keep key");
  check_key_matches(manual, "no-op piece mutations key matches recompute");
  manual.put_piece(Square::D4, Piece::WhiteQueen);
  manual.put_piece(Square::D4, Piece::None);
  check(manual.key() == 0, "put_piece None clears piece key");
  check_key_matches(manual, "put_piece None key matches recompute");

  Position mutated = *start;
  const Key mutated_start = mutated.key();
  mutated.set_side_to_move(Color::Black);
  check(mutated.key() == (mutated_start ^ side_key()),
        "side toggle changes incremental key");
  check_key_matches(mutated, "side toggle key matches recompute");
  mutated.set_side_to_move(Color::Black);
  check(mutated.key() == (mutated_start ^ side_key()), "same side keeps key");
  mutated.set_side_to_move(Color::White);
  check(mutated.key() == mutated_start, "side toggle restores key");
  check_key_matches(mutated, "restored side key matches recompute");

  Position rights = *start;
  bool rights_ok = true;
  for (int mask = 0; mask < 16; ++mask) {
    const auto target = static_cast<CastlingRight>(mask);
    rights.set_castling_rights(target);
    const Key expected =
        start_key ^ castling_key(all_castling) ^ castling_key(target);
    if (rights.castling_rights() != target || rights.key() != expected ||
        rights.key() != compute_key(rights)) {
      rights_ok = false;
    }
  }
  check(rights_ok, "all castling rights transitions keep key in sync");

  Position ep = *start;
  bool ep_ok = true;
  for (int sq = 0; sq <= 64; ++sq) {
    const auto target = static_cast<Square>(sq);
    ep.set_ep_square(target);
    const Key expected = start_key ^ ep_key(target);
    if (ep.ep_square() != target || ep.key() != expected ||
        ep.key() != compute_key(ep)) {
      ep_ok = false;
    }
  }
  ep.set_ep_square(Square::None);
  check(ep.key() == start_key, "clearing ep restores key");
  check(ep_ok, "all ep square transitions keep key in sync");

  Position clock_pos = *start;
  const Key before_clocks = clock_pos.key();
  clock_pos.set_halfmove_clock(37);
  clock_pos.set_fullmove_number(58);
  check(clock_pos.key() == before_clocks, "clocks do not change incremental key");
  check_key_matches(clock_pos, "clocks key matches recompute");
  clock_pos.refresh_key();
  check(clock_pos.key() == before_clocks, "refresh_key reproduces key");

  Position push = *start;
  const Key push_before = push.key();
  push.apply_move(
      Move(Square::E2, Square::E4, PieceType::None, MoveFlags::DoublePush));
  check(push.ep_square() == Square::E3, "double push sets ep square");
  check(push.key() != push_before, "double push changes key");
  const Key expected_e4 =
      push_before ^ piece_key(Piece::WhitePawn, Square::E2) ^
      piece_key(Piece::WhitePawn, Square::E4) ^ ep_key(Square::E3) ^ side_key();
  check(push.key() == expected_e4, "double push key exact");
  check_key_matches(push, "double push key matches recompute");

  const Key before_e5 = push.key();
  push.apply_move(
      Move(Square::E7, Square::E5, PieceType::None, MoveFlags::DoublePush));
  check(push.ep_square() == Square::E6, "black double push sets ep square");
  check(push.key() != before_e5, "black double push changes key");
  check_key_matches(push, "black double push key matches recompute");
  push.apply_move(Move(Square::G1, Square::F3));
  check(push.ep_square() == Square::None, "knight move clears ep square");
  check_key_matches(push, "knight move key matches recompute");

  Position invalid = *start;
  const Key before_invalid = invalid.key();
  invalid.apply_move(Move(Square::E4, Square::E5));
  check(invalid.key() == before_invalid, "apply_move from empty square keeps key");
  check_key_matches(invalid, "invalid move key matches recompute");

  auto capture_pos = parse_fen("4k3/8/8/3p4/4P3/8/8/4K3 w - - 0 1");
  check(capture_pos.has_value(), "parse capture position");
  if (capture_pos.has_value()) {
    const Key before_capture = capture_pos->key();
    capture_pos->apply_move(Move(Square::E4, Square::D5, PieceType::None,
                                 MoveFlags::Capture));
    check(capture_pos->piece_on(Square::D5) == Piece::WhitePawn,
          "capture lands pawn");
    check(capture_pos->piece_on(Square::E4) == Piece::None,
          "capture empties origin");
    check(capture_pos->key() != before_capture, "capture changes key");
    check_key_matches(*capture_pos, "capture key matches recompute");
  }

  auto ep_capture =
      parse_fen("rnbqkbnr/ppp1pppp/8/8/3pP3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 3");
  check(ep_capture.has_value(), "parse en passant capture position");
  if (ep_capture.has_value()) {
    check_key_matches(*ep_capture, "ep capture root key matches recompute");
    const Key before_ep_capture = ep_capture->key();
    ep_capture->apply_move(Move(Square::D4, Square::E3, PieceType::None,
                                MoveFlags::Capture | MoveFlags::EnPassant));
    check(ep_capture->piece_on(Square::E3) == Piece::BlackPawn,
          "ep captures to E3");
    check(ep_capture->piece_on(Square::E4) == Piece::None,
          "ep removes E4 pawn");
    check(ep_capture->ep_square() == Square::None,
          "ep square cleared after ep capture");
    check(ep_capture->key() != before_ep_capture, "ep capture changes key");
    check_key_matches(*ep_capture, "ep capture key matches recompute");
  }

  auto white_ep = parse_fen("4k3/8/8/K2pP3/8/8/8/8 w - d6 0 1");
  check(white_ep.has_value(), "parse white en passant position");
  if (white_ep.has_value()) {
    check_key_matches(*white_ep, "white ep root key matches recompute");
    const Key before_white_ep = white_ep->key();
    white_ep->apply_move(Move(Square::E5, Square::D6, PieceType::None,
                              MoveFlags::Capture | MoveFlags::EnPassant));
    check(white_ep->piece_on(Square::D6) == Piece::WhitePawn,
          "white ep lands on D6");
    check(white_ep->piece_on(Square::D5) == Piece::None,
          "white ep removes D5 pawn");
    check(white_ep->key() != before_white_ep, "white ep changes key");
    check_key_matches(*white_ep, "white ep key matches recompute");
  }

  check_castle_move("4k3/8/8/8/8/8/8/4K2R w K - 0 1",
                    Move(Square::E1, Square::G1, PieceType::None,
                         MoveFlags::Castle),
                    Piece::WhiteKing, Square::G1, Piece::WhiteRook, Square::F1,
                    "white kingside castle");
  check_castle_move("4k3/8/8/8/8/8/8/R3K3 w Q - 0 1",
                    Move(Square::E1, Square::C1, PieceType::None,
                         MoveFlags::Castle),
                    Piece::WhiteKing, Square::C1, Piece::WhiteRook, Square::D1,
                    "white queenside castle");
  check_castle_move("r3k2r/8/8/8/8/8/8/4K3 b kq - 0 1",
                    Move(Square::E8, Square::G8, PieceType::None,
                         MoveFlags::Castle),
                    Piece::BlackKing, Square::G8, Piece::BlackRook, Square::F8,
                    "black kingside castle");
  check_castle_move("r3k2r/8/8/8/8/8/8/4K3 b kq - 0 1",
                    Move(Square::E8, Square::C8, PieceType::None,
                         MoveFlags::Castle),
                    Piece::BlackKing, Square::C8, Piece::BlackRook, Square::D8,
                    "black queenside castle");

  auto promo_white = parse_fen("1r2k3/P7/8/8/8/8/8/4K3 w - - 0 1");
  check(promo_white.has_value(), "parse white promotion position");
  if (promo_white.has_value()) {
    for (const PieceType type : {PieceType::Knight, PieceType::Bishop,
                                 PieceType::Rook, PieceType::Queen}) {
      Position quiet = *promo_white;
      const Key before_quiet = quiet.key();
      quiet.apply_move(Move(Square::A7, Square::A8, type));
      check(quiet.piece_on(Square::A8) == make_piece(Color::White, type),
            "white quiet promotion places piece");
      check(quiet.key() != before_quiet, "white quiet promotion changes key");
      check_key_matches(quiet, "white quiet promotion key matches recompute");

      Position capture = *promo_white;
      const Key before_capture_promo = capture.key();
      capture.apply_move(Move(Square::A7, Square::B8, type, MoveFlags::Capture));
      check(capture.piece_on(Square::B8) == make_piece(Color::White, type),
            "white capture promotion places piece");
      check(capture.piece_on(Square::A7) == Piece::None,
            "white capture promotion empties origin");
      check(capture.key() != before_capture_promo,
            "white capture promotion changes key");
      check_key_matches(capture,
                        "white capture promotion key matches recompute");
    }
  }

  auto promo_black = parse_fen("4k3/8/8/8/8/8/p7/1R2K3 b - - 0 1");
  check(promo_black.has_value(), "parse black promotion position");
  if (promo_black.has_value()) {
    for (const PieceType type : {PieceType::Knight, PieceType::Bishop,
                                 PieceType::Rook, PieceType::Queen}) {
      Position quiet = *promo_black;
      const Key before_quiet = quiet.key();
      quiet.apply_move(Move(Square::A2, Square::A1, type));
      check(quiet.piece_on(Square::A1) == make_piece(Color::Black, type),
            "black quiet promotion places piece");
      check(quiet.key() != before_quiet, "black quiet promotion changes key");
      check_key_matches(quiet, "black quiet promotion key matches recompute");

      Position capture = *promo_black;
      const Key before_capture_promo = capture.key();
      capture.apply_move(Move(Square::A2, Square::B1, type, MoveFlags::Capture));
      check(capture.piece_on(Square::B1) == make_piece(Color::Black, type),
            "black capture promotion places piece");
      check(capture.piece_on(Square::A2) == Piece::None,
            "black capture promotion empties origin");
      check(capture.key() != before_capture_promo,
            "black capture promotion changes key");
      check_key_matches(capture,
                        "black capture promotion key matches recompute");
    }
  }

  const auto rook_rights = parse_fen("4k3/8/8/8/8/8/8/R3K2R w KQ - 0 1");
  check(rook_rights.has_value(), "parse rook rights position");
  if (rook_rights.has_value()) {
    Position rook_move = *rook_rights;
    const Key before_rook = rook_move.key();
    rook_move.apply_move(Move(Square::A1, Square::A2));
    check(has_castling(rook_move.castling_rights(),
                       CastlingRight::WhiteKingSide),
          "queenside rook move keeps kingside right");
    check(!has_castling(rook_move.castling_rights(),
                        CastlingRight::WhiteQueenSide),
          "queenside rook move clears queenside right");
    check(rook_move.key() != before_rook, "rook move changes key");
    check_key_matches(rook_move, "rook rights loss key matches recompute");

    Position king_side_rook = *rook_rights;
    const Key before_ks_rook = king_side_rook.key();
    king_side_rook.apply_move(Move(Square::H1, Square::H2));
    check(has_castling(king_side_rook.castling_rights(),
                       CastlingRight::WhiteQueenSide),
          "kingside rook move keeps queenside right");
    check(!has_castling(king_side_rook.castling_rights(),
                        CastlingRight::WhiteKingSide),
          "kingside rook move clears kingside right");
    check(king_side_rook.key() != before_ks_rook, "kingside rook move changes key");
    check_key_matches(king_side_rook,
                      "kingside rook rights loss key matches recompute");

    Position king_move = *rook_rights;
    const Key before_king = king_move.key();
    king_move.apply_move(Move(Square::E1, Square::E2));
    check(king_move.castling_rights() == CastlingRight::None,
          "king move clears both rights");
    check(king_move.key() != before_king, "king move changes key");
    check_key_matches(king_move, "king rights loss key matches recompute");
  }

  auto corner_capture = parse_fen("r3k2r/8/8/8/8/8/8/R3K3 w kq - 0 1");
  check(corner_capture.has_value(), "parse corner capture position");
  if (corner_capture.has_value()) {
    const Key before_corner = corner_capture->key();
    corner_capture->apply_move(Move(Square::A1, Square::A8, PieceType::None,
                                    MoveFlags::Capture));
    check(corner_capture->piece_on(Square::A8) == Piece::WhiteRook,
          "corner capture lands rook");
    check(corner_capture->castling_rights() == CastlingRight::BlackKingSide,
          "corner capture strips captured rook right");
    check(corner_capture->key() != before_corner, "corner capture changes key");
    check_key_matches(*corner_capture,
                      "corner capture key matches recompute");
  }

  auto black_king_rights = parse_fen("r3k2r/8/8/8/8/8/8/R3K3 b KQkq - 0 1");
  check(black_king_rights.has_value(), "parse black king rights position");
  if (black_king_rights.has_value()) {
    const Key before_bk = black_king_rights->key();
    black_king_rights->apply_move(Move(Square::E8, Square::D8));
    check(black_king_rights->castling_rights() ==
              (CastlingRight::WhiteKingSide | CastlingRight::WhiteQueenSide),
          "black king move clears black rights only");
    check(black_king_rights->key() != before_bk, "black king move changes key");
    check_key_matches(*black_king_rights,
                      "black king move key matches recompute");
  }

  check_walk_keys("start", kStartFen, 3, 8902);
  check_walk_keys(
      "kiwipete",
      "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
      2, 2039);
  check_walk_keys("position 3", "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1", 3,
                  2812);
  check_walk_keys(
      "position 4",
      "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1", 2, 264);
  check_walk_keys(
      "position 5",
      "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8", 2, 1486);
  check_walk_keys(
      "position 6",
      "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10", 2,
      2079);

  if (failures != 0) {
    std::cerr << failures << " check(s) failed\n";
    return 1;
  }
  std::cout << "zobrist_test passed\n";
  return 0;
}
