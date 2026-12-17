#include <algorithm>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <string_view>
#include <vector>

#include "trioxide/book.hpp"
#include "trioxide/fen.hpp"
#include "trioxide/move.hpp"
#include "trioxide/position.hpp"
#include "trioxide/types.hpp"

namespace {

int failures = 0;

void check(bool cond, std::string_view what) {
  if (!cond) {
    std::cerr << "FAIL: " << what << '\n';
    ++failures;
  }
}

void write_u64(std::ofstream& out, std::uint64_t value) {
  for (int shift = 56; shift >= 0; shift -= 8) {
    out.put(static_cast<char>((value >> shift) & 0xFFU));
  }
}

void write_u32(std::ofstream& out, std::uint32_t value) {
  for (int shift = 24; shift >= 0; shift -= 8) {
    out.put(static_cast<char>((value >> shift) & 0xFFU));
  }
}

void write_u16(std::ofstream& out, std::uint16_t value) {
  out.put(static_cast<char>((value >> 8) & 0xFFU));
  out.put(static_cast<char>(value & 0xFFU));
}

struct RawEntry {
  std::uint64_t key;
  std::uint16_t move;
  std::uint16_t weight;
  std::uint32_t learn;
};

void write_book(const std::string& path, std::vector<RawEntry> entries) {
  std::stable_sort(entries.begin(), entries.end(),
                   [](const RawEntry& a, const RawEntry& b) {
                     return a.key < b.key;
                   });
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  for (const RawEntry& entry : entries) {
    write_u64(out, entry.key);
    write_u16(out, entry.move);
    write_u16(out, entry.weight);
    write_u32(out, entry.learn);
  }
}

std::string make_temp_path(std::string_view tag) {
  const auto stamp = static_cast<unsigned long long>(
      std::chrono::steady_clock::now().time_since_epoch().count());
  return (std::filesystem::temp_directory_path() /
          ("trioxide_book_" + std::string(tag) + "_" +
           std::to_string(stamp) + ".bin"))
      .string();
}

bool contains_move(const std::vector<trioxide::move::Move>& moves,
                   trioxide::types::Square from,
                   trioxide::types::Square to) {
  for (const auto& move : moves) {
    if (move.from() == from && move.to() == to) {
      return true;
    }
  }
  return false;
}

}  // namespace

int main() {
  using namespace trioxide::types;
  using namespace trioxide::move;
  using namespace trioxide::position;

  const auto parse = [](std::string_view fen) {
    return trioxide::fen::parse_fen(fen);
  };

  const auto start = parse(trioxide::fen::kStartFen);
  const auto after_e4 = parse(
      "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1");
  const auto kiwipete = parse(
      "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1");
  const auto ep_capture = parse(
      "rnbqkbnr/ppp1pppp/8/8/3pP3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 3");
  const auto ep_no_capture = parse(
      "rnbqkbnr/pppp1ppp/8/4p3/8/8/PPPPPPPP/RNBQKBNR w KQkq e6 0 2");
  const auto promotion = parse("1r2k3/P7/8/8/8/8/8/4K3 w - - 0 1");
  const auto castle_position = parse("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1");

  check(start.has_value(), "parse start");
  check(after_e4.has_value(), "parse after e4");
  check(kiwipete.has_value(), "parse kiwipete");
  check(ep_capture.has_value(), "parse ep capture");
  check(ep_no_capture.has_value(), "parse ep no capture");
  check(promotion.has_value(), "parse promotion");
  check(castle_position.has_value(), "parse castle");
  if (!start.has_value() || !after_e4.has_value() || !kiwipete.has_value() ||
      !ep_capture.has_value() || !ep_no_capture.has_value() ||
      !promotion.has_value() || !castle_position.has_value()) {
    return 1;
  }

  check(trioxide::book::polyglot_key(*start) == 0x463B96181691FC9CULL,
        "polyglot hash start known value");
  check(trioxide::book::polyglot_key(*after_e4) == 0x823C9B50FD114196ULL,
        "polyglot hash after e4 known value");
  check(trioxide::book::polyglot_key(*kiwipete) == 0xC3CE103F01D15E1DULL,
        "polyglot hash kiwipete known value");
  check(trioxide::book::polyglot_key(*ep_capture) == 0x2A0A96F4A72767DEULL,
        "polyglot hash ep capture known value");
  check(trioxide::book::polyglot_key(*ep_no_capture) == 0x3495B8F82A5381A3ULL,
        "polyglot hash ignores unreachable ep");
  check(trioxide::book::polyglot_key(*promotion) == 0xA1EB6D9F7436E918ULL,
        "polyglot hash promotion position known value");
  check(trioxide::book::polyglot_key(*castle_position) ==
            0xFDA239CC692A6053ULL,
        "polyglot hash castling position known value");

  const Move e2e4 = Move(Square::E2, Square::E4, PieceType::None,
                         MoveFlags::DoublePush);
  const Move d2d4 = Move(Square::D2, Square::D4, PieceType::None,
                         MoveFlags::DoublePush);
  const Move g1f3(Square::G1, Square::F3);
  const Move c2c4 = Move(Square::C2, Square::C4, PieceType::None,
                         MoveFlags::DoublePush);
  const Move e7e5 = Move(Square::E7, Square::E5, PieceType::None,
                         MoveFlags::DoublePush);

  check(trioxide::book::encode_move(e2e4) == 0x031CU,
        "encode e2e4 known value");
  check(trioxide::book::encode_move(
            Move(Square::E7, Square::E8, PieceType::Queen)) == 0x4D3CU,
        "encode promotion known value");
  check(trioxide::book::encode_move(
            Move(Square::E1, Square::G1, PieceType::None,
                 MoveFlags::Castle)) == 0x0106U,
        "encode castle known value");
  check(trioxide::book::encode_move(Move::none()) == 0,
        "encode null move is zero");

  const auto decoded_e4 = trioxide::book::decode_move(*start, 0x031CU);
  check(decoded_e4.has_value() && *decoded_e4 == e2e4,
        "decode e2e4 with double push flag");
  const auto decoded_f3 =
      trioxide::book::decode_move(*start,
                                  trioxide::book::encode_move(g1f3));
  check(decoded_f3.has_value() && *decoded_f3 == g1f3,
        "decode g1f3");
  check(!trioxide::book::decode_move(*start, 0x031CU | 0x3000U).has_value(),
        "decode rejects promotion code five");
  const std::uint16_t illegal_raw =
      static_cast<std::uint16_t>(static_cast<unsigned>(Square::E5) |
                                 (static_cast<unsigned>(Square::E2) << 6));
  check(!trioxide::book::decode_move(*start, illegal_raw).has_value(),
        "decode rejects illegal move");
  const Move castle_move(Square::E1, Square::G1, PieceType::None,
                         MoveFlags::Castle);
  const auto decoded_castle = trioxide::book::decode_move(
      *castle_position, trioxide::book::encode_move(castle_move));
  check(decoded_castle.has_value() && *decoded_castle == castle_move,
        "decode castling move keeps castle flag");
  const Move ep_move(Square::D4, Square::E3, PieceType::None,
                     MoveFlags::Capture | MoveFlags::EnPassant);
  const auto decoded_ep = trioxide::book::decode_move(
      *ep_capture, trioxide::book::encode_move(ep_move));
  check(decoded_ep.has_value() && *decoded_ep == ep_move,
        "decode en passant move keeps flags");
  const Move promote_queen(Square::A7, Square::A8, PieceType::Queen);
  const auto decoded_promotion = trioxide::book::decode_move(
      *promotion, trioxide::book::encode_move(promote_queen));
  check(decoded_promotion.has_value() && *decoded_promotion == promote_queen,
        "decode promotion move");

  const std::string book_path = make_temp_path("synthetic");
  const std::string empty_path = make_temp_path("empty");
  const std::string broken_path = make_temp_path("broken");

  const Key start_key = trioxide::book::polyglot_key(*start);
  const Key after_e4_key = trioxide::book::polyglot_key(*after_e4);
  const Key castle_key = trioxide::book::polyglot_key(*castle_position);
  const Key ep_key = trioxide::book::polyglot_key(*ep_capture);
  const Key promotion_key = trioxide::book::polyglot_key(*promotion);

  const std::uint16_t illegal_book_move =
      static_cast<std::uint16_t>(static_cast<unsigned>(Square::E5) |
                                 (static_cast<unsigned>(Square::E2) << 6));
  write_book(
      book_path,
      {
          {start_key, trioxide::book::encode_move(e2e4), 3, 11},
          {start_key, trioxide::book::encode_move(d2d4), 1, 22},
          {start_key, trioxide::book::encode_move(g1f3), 2, 33},
          {start_key, illegal_book_move, 100, 44},
          {start_key, trioxide::book::encode_move(c2c4), 0, 55},
          {start_key,
           static_cast<std::uint16_t>(
               trioxide::book::encode_move(e2e4) | 0x5000U),
           500, 66},
          {after_e4_key, trioxide::book::encode_move(e7e5), 4, 77},
          {castle_key, trioxide::book::encode_move(castle_move), 5, 88},
          {ep_key, trioxide::book::encode_move(ep_move), 6, 99},
          {promotion_key, trioxide::book::encode_move(promote_queen), 7, 111},
      });

  {
    std::ofstream empty_out(empty_path, std::ios::binary | std::ios::trunc);
    empty_out.close();
    std::ofstream broken_out(broken_path, std::ios::binary | std::ios::trunc);
    broken_out << "not a book";
    broken_out.close();
  }

  check(!trioxide::book::open_book(make_temp_path("missing")).has_value(),
        "open missing book fails");
  check(!trioxide::book::open_book(broken_path).has_value(),
        "open misaligned book fails");
  const auto opened_empty = trioxide::book::open_book(empty_path);
  check(opened_empty.has_value() && opened_empty->entry_count == 0,
        "open empty book succeeds with zero entries");
  if (opened_empty.has_value()) {
    check(!trioxide::book::best_move(*opened_empty, *start).has_value(),
          "empty book has no moves");
  }

  const auto opened = trioxide::book::open_book(book_path);
  check(opened.has_value(), "open synthetic book");
  if (!opened.has_value()) {
    std::filesystem::remove(book_path);
    std::filesystem::remove(empty_path);
    std::filesystem::remove(broken_path);
    return 1;
  }
  check(opened->entry_count == 10, "synthetic book entry count");

  const auto entries = trioxide::book::find_entries(*opened, start_key);
  check(entries.size() == 6, "find entries for start key");
  if (entries.size() == 6) {
    check(entries[0].move == trioxide::book::encode_move(e2e4) &&
              entries[0].weight == 3 && entries[0].learn == 11,
          "entry fields round trip");
    check(entries[4].weight == 0, "zero weight entry is readable");
  }
  check(trioxide::book::find_entries(*opened,
                                     trioxide::book::polyglot_key(*kiwipete))
            .empty(),
        "find entries misses absent key");

  const auto legal_moves = trioxide::book::find_legal_moves(*opened, *start);
  check(legal_moves.size() == 3, "legal book moves skip illegal and zero");
  check(contains_move(legal_moves, Square::E2, Square::E4) &&
            contains_move(legal_moves, Square::D2, Square::D4) &&
            contains_move(legal_moves, Square::G1, Square::F3),
        "legal book moves contain expected moves");

  const auto best_start = trioxide::book::best_move(*opened, *start);
  check(best_start.has_value() && *best_start == e2e4,
        "best move picks heaviest legal entry");
  const auto best_after_e4 = trioxide::book::best_move(*opened, *after_e4);
  check(best_after_e4.has_value() &&
            best_after_e4->from() == Square::E7 &&
            best_after_e4->to() == Square::E5,
        "best move finds continuation");
  const auto best_castle =
      trioxide::book::best_move(*opened, *castle_position);
  check(best_castle.has_value() && *best_castle == castle_move,
        "best move finds castling");
  const auto best_ep = trioxide::book::best_move(*opened, *ep_capture);
  check(best_ep.has_value() && *best_ep == ep_move,
        "best move finds en passant");
  const auto best_promotion =
      trioxide::book::best_move(*opened, *promotion);
  check(best_promotion.has_value() && *best_promotion == promote_queen,
        "best move finds promotion");
  check(!trioxide::book::best_move(*opened, *kiwipete).has_value(),
        "best move returns nothing on miss");

  const auto first_choice =
      trioxide::book::choose_move(*opened, *start, 12345);
  const auto second_choice =
      trioxide::book::choose_move(*opened, *start, 12345);
  check(first_choice.has_value() && first_choice == second_choice,
        "choose move is deterministic for a seed");
  int e4_count = 0;
  int d4_count = 0;
  int f3_count = 0;
  bool choices_legal = true;
  for (std::uint64_t seed = 0; seed < 300; ++seed) {
    const auto chosen = trioxide::book::choose_move(*opened, *start, seed);
    if (!chosen.has_value()) {
      choices_legal = false;
      continue;
    }
    if (chosen->from() == Square::E2 && chosen->to() == Square::E4) {
      ++e4_count;
    } else if (chosen->from() == Square::D2 && chosen->to() == Square::D4) {
      ++d4_count;
    } else if (chosen->from() == Square::G1 && chosen->to() == Square::F3) {
      ++f3_count;
    } else {
      choices_legal = false;
    }
  }
  check(choices_legal, "choose move only picks legal entries");
  check(e4_count > d4_count, "choose move respects weights");
  check(e4_count > 0 && d4_count > 0 && f3_count > 0,
        "choose move varies with seed");
  check(e4_count + d4_count + f3_count == 300,
        "choose move covers only live entries");
  check(!trioxide::book::choose_move(*opened, *kiwipete, 7).has_value(),
        "choose move returns nothing on miss");

  std::filesystem::remove(book_path);
  std::filesystem::remove(empty_path);
  std::filesystem::remove(broken_path);

  if (failures != 0) {
    std::cerr << failures << " check(s) failed\n";
    return 1;
  }
  std::cout << "book_test passed\n";
  return 0;
}
