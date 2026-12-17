#include "trioxide/book.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <optional>
#include <string>
#include <vector>

#include "polyglot_random.hpp"
#include "trioxide/bitboard.hpp"
#include "trioxide/movegen.hpp"
#include "trioxide/types.hpp"

namespace trioxide::book {

using types::Bitboard;
using types::CastlingRight;
using types::Color;
using types::Key;
using types::PieceType;
using types::Square;
using types::file_of;
using types::has_castling;
using types::make_square;
using types::rank_of;
using bitboard::pop_lsb;

namespace {

constexpr std::size_t kPieceRandom = 0;
constexpr std::size_t kCastleRandom = 768;
constexpr std::size_t kEpRandom = 772;
constexpr std::size_t kTurnRandom = 780;

bool read_entry(std::ifstream& file, Entry& entry) {
  std::array<unsigned char, kEntrySize> bytes{};
  if (!file.read(reinterpret_cast<char*>(bytes.data()),
                 static_cast<std::streamsize>(kEntrySize))) {
    return false;
  }
  const auto byte = [&bytes](std::size_t index) -> std::uint64_t {
    return static_cast<std::uint64_t>(bytes[index]);
  };
  entry.key = (byte(0) << 56) | (byte(1) << 48) | (byte(2) << 40) |
              (byte(3) << 32) | (byte(4) << 24) | (byte(5) << 16) |
              (byte(6) << 8) | byte(7);
  entry.move = static_cast<std::uint16_t>((byte(8) << 8) | byte(9));
  entry.weight = static_cast<std::uint16_t>((byte(10) << 8) | byte(11));
  entry.learn = static_cast<std::uint32_t>((byte(12) << 24) | (byte(13) << 16) |
                                           (byte(14) << 8) | byte(15));
  return true;
}

bool seek_entry(std::ifstream& file, std::size_t index) {
  file.clear();
  const std::streamoff offset =
      static_cast<std::streamoff>(index) *
      static_cast<std::streamoff>(kEntrySize);
  file.seekg(offset, std::ios::beg);
  return file.good();
}

struct DecodedMove {
  Square from = Square::None;
  Square to = Square::None;
  PieceType promotion = PieceType::None;
};

std::optional<DecodedMove> decode_raw(std::uint16_t raw_move) noexcept {
  const unsigned promotion_code = (static_cast<unsigned>(raw_move) >> 12) & 0x7U;
  if (promotion_code > 4) {
    return std::nullopt;
  }
  PieceType promotion = PieceType::None;
  switch (promotion_code) {
    case 1:
      promotion = PieceType::Knight;
      break;
    case 2:
      promotion = PieceType::Bishop;
      break;
    case 3:
      promotion = PieceType::Rook;
      break;
    case 4:
      promotion = PieceType::Queen;
      break;
    default:
      break;
  }
  const auto to = static_cast<Square>(raw_move & 0x3FU);
  const auto from = static_cast<Square>((raw_move >> 6) & 0x3FU);
  return DecodedMove{from, to, promotion};
}

std::optional<move::Move> match_legal(const std::vector<move::Move>& legal,
                                      std::uint16_t raw_move) noexcept {
  const auto decoded = decode_raw(raw_move);
  if (!decoded.has_value()) {
    return std::nullopt;
  }
  for (const move::Move& move : legal) {
    if (move.from() == decoded->from && move.to() == decoded->to &&
        move.promotion() == decoded->promotion) {
      return move;
    }
  }
  return std::nullopt;
}

std::uint64_t mix_seed(std::uint64_t state) noexcept {
  state += 0x9e3779b97f4a7c15ULL;
  state = (state ^ (state >> 30)) * 0xbf58476d1ce4e5b9ULL;
  state = (state ^ (state >> 27)) * 0x94d049bb133111ebULL;
  return state ^ (state >> 31);
}

}  // namespace

Key polyglot_key(const position::Position& position) noexcept {
  Key key = 0;
  for (const Color color : {Color::White, Color::Black}) {
    const std::size_t color_index = color == Color::White ? 1 : 0;
    for (const PieceType type :
         {PieceType::Pawn, PieceType::Knight, PieceType::Bishop,
          PieceType::Rook, PieceType::Queen, PieceType::King}) {
      Bitboard pieces = position.pieces(color, type);
      const std::size_t piece_index =
          static_cast<std::size_t>(type) * 2 + color_index;
      const std::size_t base =
          kPieceRandom + static_cast<std::size_t>(64) * piece_index;
      while (pieces != 0) {
        const Square square = pop_lsb(pieces);
        key ^= detail::kPolyglotRandom[base + static_cast<std::size_t>(square)];
      }
    }
  }

  const CastlingRight rights = position.castling_rights();
  if (has_castling(rights, CastlingRight::WhiteKingSide)) {
    key ^= detail::kPolyglotRandom[kCastleRandom + 0];
  }
  if (has_castling(rights, CastlingRight::WhiteQueenSide)) {
    key ^= detail::kPolyglotRandom[kCastleRandom + 1];
  }
  if (has_castling(rights, CastlingRight::BlackKingSide)) {
    key ^= detail::kPolyglotRandom[kCastleRandom + 2];
  }
  if (has_castling(rights, CastlingRight::BlackQueenSide)) {
    key ^= detail::kPolyglotRandom[kCastleRandom + 3];
  }

  const Square ep_square = position.ep_square();
  if (ep_square != Square::None) {
    const Color side = position.side_to_move();
    const int ep_file = file_of(ep_square);
    const int ep_rank = rank_of(ep_square);
    const int pawn_rank = side == Color::White ? ep_rank - 1 : ep_rank + 1;
    if (pawn_rank >= 0 && pawn_rank < 8) {
      const Bitboard own_pawns = position.pieces(side, PieceType::Pawn);
      bool can_capture = false;
      if (ep_file > 0) {
        can_capture |= (own_pawns &
                        bitboard::square_bb(make_square(ep_file - 1, pawn_rank))) != 0;
      }
      if (ep_file < 7) {
        can_capture |= (own_pawns &
                        bitboard::square_bb(make_square(ep_file + 1, pawn_rank))) != 0;
      }
      if (can_capture) {
        key ^= detail::kPolyglotRandom[kEpRandom +
                                       static_cast<std::size_t>(ep_file)];
      }
    }
  }

  if (position.side_to_move() == Color::White) {
    key ^= detail::kPolyglotRandom[kTurnRandom];
  }
  return key;
}

std::uint16_t encode_move(const move::Move& move) noexcept {
  if (move.is_null()) {
    return 0;
  }
  std::uint16_t promotion = 0;
  switch (move.promotion()) {
    case PieceType::Knight:
      promotion = 1;
      break;
    case PieceType::Bishop:
      promotion = 2;
      break;
    case PieceType::Rook:
      promotion = 3;
      break;
    case PieceType::Queen:
      promotion = 4;
      break;
    default:
      break;
  }
  const auto from = static_cast<std::uint16_t>(move.from()) & 0x3FU;
  const auto to = static_cast<std::uint16_t>(move.to()) & 0x3FU;
  return static_cast<std::uint16_t>(to | (from << 6) | (promotion << 12));
}

std::optional<move::Move> decode_move(const position::Position& position,
                                      std::uint16_t raw_move) noexcept {
  const std::vector<move::Move> legal = movegen::generate_legal(position);
  return match_legal(legal, raw_move);
}

std::optional<Book> open_book(std::string_view path) {
  std::ifstream file{std::string(path), std::ios::binary | std::ios::ate};
  if (!file.is_open()) {
    return std::nullopt;
  }
  const std::streamoff size = static_cast<std::streamoff>(file.tellg());
  if (size < 0 ||
      size % static_cast<std::streamoff>(kEntrySize) != 0) {
    return std::nullopt;
  }
  Book book;
  book.path = std::string(path);
  book.entry_count = static_cast<std::size_t>(size) / kEntrySize;
  return book;
}

std::vector<Entry> find_entries(const Book& book, Key key) {
  std::vector<Entry> result;
  std::ifstream file(book.path, std::ios::binary);
  if (!file.is_open()) {
    return result;
  }

  std::size_t low = 0;
  std::size_t high = book.entry_count;
  while (low < high) {
    const std::size_t mid = low + (high - low) / 2;
    if (!seek_entry(file, mid)) {
      return result;
    }
    Entry entry;
    if (!read_entry(file, entry)) {
      return result;
    }
    if (entry.key < key) {
      low = mid + 1;
    } else {
      high = mid;
    }
  }

  if (!seek_entry(file, low)) {
    return result;
  }
  while (low < book.entry_count) {
    Entry entry;
    if (!read_entry(file, entry)) {
      break;
    }
    if (entry.key != key) {
      break;
    }
    result.push_back(entry);
    ++low;
  }
  return result;
}

std::vector<move::Move> find_legal_moves(
    const Book& book, const position::Position& position) {
  std::vector<move::Move> moves;
  const std::vector<move::Move> legal = movegen::generate_legal(position);
  for (const Entry& entry : find_entries(book, polyglot_key(position))) {
    if (entry.weight == 0) {
      continue;
    }
    const auto move = match_legal(legal, entry.move);
    if (move.has_value()) {
      moves.push_back(*move);
    }
  }
  return moves;
}

std::optional<move::Move> best_move(const Book& book,
                                    const position::Position& position) {
  const std::vector<move::Move> legal = movegen::generate_legal(position);
  std::optional<move::Move> best;
  std::uint16_t best_weight = 0;
  for (const Entry& entry : find_entries(book, polyglot_key(position))) {
    if (entry.weight == 0 || entry.weight <= best_weight) {
      continue;
    }
    const auto move = match_legal(legal, entry.move);
    if (move.has_value()) {
      best = *move;
      best_weight = entry.weight;
    }
  }
  return best;
}

std::optional<move::Move> choose_move(const Book& book,
                                      const position::Position& position,
                                      std::uint64_t seed) {
  struct Candidate {
    std::uint16_t weight;
    move::Move move;
  };
  const std::vector<move::Move> legal = movegen::generate_legal(position);
  std::vector<Candidate> candidates;
  std::uint64_t total_weight = 0;
  for (const Entry& entry : find_entries(book, polyglot_key(position))) {
    if (entry.weight == 0) {
      continue;
    }
    const auto move = match_legal(legal, entry.move);
    if (move.has_value()) {
      candidates.push_back(Candidate{entry.weight, *move});
      total_weight += entry.weight;
    }
  }
  if (total_weight == 0) {
    return std::nullopt;
  }
  const std::uint64_t roll = mix_seed(seed) % total_weight;
  std::uint64_t cumulative = 0;
  for (const Candidate& candidate : candidates) {
    cumulative += candidate.weight;
    if (roll < cumulative) {
      return candidate.move;
    }
  }
  return candidates.empty() ? std::nullopt
                            : std::optional<move::Move>(candidates.back().move);
}

}  // namespace trioxide::book
