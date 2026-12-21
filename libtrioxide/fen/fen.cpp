#include "trioxide/fen.hpp"

#include <array>
#include <charconv>
#include <cstdint>
#include <string>
#include <string_view>

#include "trioxide/util.hpp"

namespace trioxide::fen {

using types::CastlingRight;
using types::Color;
using types::Piece;
using types::PieceType;
using types::Square;
using types::file_of;
using types::has_castling;
using types::make_square;
using types::rank_of;
using bitboard::popcount;
using position::Position;
using util::parse_unsigned;

namespace {

constexpr std::string_view kPieceLetters = "PNBRQKpnbrqk";

constexpr std::array<Piece, 128> make_piece_lookup() noexcept {
  std::array<Piece, 128> table{};
  for (std::size_t index = 0; index < kPieceLetters.size(); ++index) {
    table[static_cast<unsigned char>(kPieceLetters[index])] =
        static_cast<Piece>(index + 1);
  }
  return table;
}

constexpr std::array<Piece, 128> kPieceFromChar = make_piece_lookup();

char piece_to_char(Piece piece) noexcept {
  if (piece == Piece::None) {
    return '?';
  }
  return kPieceLetters[static_cast<std::uint8_t>(piece) - 1];
}

Piece piece_from_char(char c) noexcept {
  const auto code = static_cast<unsigned char>(c);
  if (code >= kPieceFromChar.size()) {
    return Piece::None;
  }
  return kPieceFromChar[code];
}

Square parse_square(std::string_view text) noexcept {
  if (text.size() != 2 || text[0] < 'a' || text[0] > 'h' || text[1] < '1' || text[1] > '8') {
    return Square::None;
  }
  return make_square(text[0] - 'a', text[1] - '1');
}

void append_uint(std::string& text, std::uint32_t value) {
  char buffer[16];
  const auto result = std::to_chars(buffer, buffer + sizeof(buffer), value);
  text.append(buffer, result.ptr);
}

bool parse_castling(std::string_view field, CastlingRight& rights) {
  if (field == "-") {
    rights = CastlingRight::None;
    return true;
  }
  if (field.empty()) {
    return false;
  }
  CastlingRight result = CastlingRight::None;
  for (const char c : field) {
    CastlingRight right = CastlingRight::None;
    switch (c) {
      case 'K': right = CastlingRight::WhiteKingSide; break;
      case 'Q': right = CastlingRight::WhiteQueenSide; break;
      case 'k': right = CastlingRight::BlackKingSide; break;
      case 'q': right = CastlingRight::BlackQueenSide; break;
      default: return false;
    }
    if (has_castling(result, right)) {
      return false;
    }
    result = result | right;
  }
  rights = result;
  return true;
}

}  // namespace

std::optional<Position> parse_fen(std::string_view text) {
  std::string_view fields[6];
  std::size_t field_count = 0;
  for (std::size_t index = 0; index < text.size();) {
    while (index < text.size() && text[index] == ' ') {
      ++index;
    }
    if (index >= text.size()) {
      break;
    }
    const std::size_t start = index;
    while (index < text.size() && text[index] != ' ') {
      ++index;
    }
    if (field_count < 6) {
      fields[field_count] = text.substr(start, index - start);
    }
    ++field_count;
  }
  if (field_count < 4 || field_count > 6) {
    return std::nullopt;
  }

  Position position;

  int rank = 7;
  int file = 0;
  for (const char c : fields[0]) {
    if (c == '/') {
      if (file != 8 || rank == 0) {
        return std::nullopt;
      }
      --rank;
      file = 0;
      continue;
    }
    if (c >= '1' && c <= '8') {
      file += c - '0';
      if (file > 8) {
        return std::nullopt;
      }
      continue;
    }
    const Piece piece = piece_from_char(c);
    if (piece == Piece::None || file >= 8) {
      return std::nullopt;
    }
    position.put_piece(make_square(file, rank), piece);
    ++file;
  }
  if (rank != 0 || file != 8) {
    return std::nullopt;
  }

  const std::string_view side = fields[1];
  if (side.size() != 1 || (side[0] != 'w' && side[0] != 'b')) {
    return std::nullopt;
  }
  position.set_side_to_move(side[0] == 'w' ? Color::White : Color::Black);

  CastlingRight rights = CastlingRight::None;
  if (!parse_castling(fields[2], rights)) {
    return std::nullopt;
  }
  position.set_castling_rights(rights);

  if (fields[3] == "-") {
    position.set_ep_square(Square::None);
  } else {
    const Square ep = parse_square(fields[3]);
    if (ep == Square::None) {
      return std::nullopt;
    }
    const int expected_rank = position.side_to_move() == Color::White ? 5 : 2;
    if (rank_of(ep) != expected_rank) {
      return std::nullopt;
    }
    position.set_ep_square(ep);
  }

  if (field_count >= 5) {
    std::uint32_t halfmove = 0;
    if (!parse_unsigned(fields[4], 0, halfmove)) {
      return std::nullopt;
    }
    position.set_halfmove_clock(halfmove);
  }
  if (field_count >= 6) {
    std::uint32_t fullmove = 0;
    if (!parse_unsigned(fields[5], 1, fullmove)) {
      return std::nullopt;
    }
    position.set_fullmove_number(fullmove);
  }

  if (popcount(position.pieces(Color::White, PieceType::King)) != 1 ||
      popcount(position.pieces(Color::Black, PieceType::King)) != 1) {
    return std::nullopt;
  }

  return position;
}

std::string to_fen(const Position& position) {
  std::string fen;
  fen.reserve(96);
  for (int rank = 7; rank >= 0; --rank) {
    int empty_count = 0;
    for (int file = 0; file < 8; ++file) {
      const Piece piece = position.piece_on(make_square(file, rank));
      if (piece == Piece::None) {
        ++empty_count;
        continue;
      }
      if (empty_count > 0) {
        fen += static_cast<char>('0' + empty_count);
        empty_count = 0;
      }
      fen += piece_to_char(piece);
    }
    if (empty_count > 0) {
      fen += static_cast<char>('0' + empty_count);
    }
    if (rank > 0) {
      fen += '/';
    }
  }

  fen += position.side_to_move() == Color::White ? " w " : " b ";

  const CastlingRight rights = position.castling_rights();
  if (rights == CastlingRight::None) {
    fen += '-';
  } else {
    if (has_castling(rights, CastlingRight::WhiteKingSide)) {
      fen += 'K';
    }
    if (has_castling(rights, CastlingRight::WhiteQueenSide)) {
      fen += 'Q';
    }
    if (has_castling(rights, CastlingRight::BlackKingSide)) {
      fen += 'k';
    }
    if (has_castling(rights, CastlingRight::BlackQueenSide)) {
      fen += 'q';
    }
  }

  fen += ' ';
  if (position.ep_square() == Square::None) {
    fen += '-';
  } else {
    const Square ep = position.ep_square();
    fen.push_back(static_cast<char>('a' + file_of(ep)));
    fen.push_back(static_cast<char>('1' + rank_of(ep)));
  }

  fen += ' ';
  append_uint(fen, position.halfmove_clock());
  fen += ' ';
  append_uint(fen, position.fullmove_number());
  return fen;
}

}  // namespace trioxide::fen
