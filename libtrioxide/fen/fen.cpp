#include "trioxide/fen.hpp"

#include <charconv>
#include <cstdint>
#include <string>
#include <system_error>
#include <vector>

namespace trioxide {
namespace {

constexpr std::string_view kPieceLetters = "PNBRQKpnbrqk";

char piece_to_char(Piece piece) noexcept {
  if (piece == Piece::None) {
    return '?';
  }
  return kPieceLetters[static_cast<std::uint8_t>(piece) - 1];
}

Piece piece_from_char(char c) noexcept {
  const auto index = kPieceLetters.find(c);
  if (index == std::string_view::npos) {
    return Piece::None;
  }
  return static_cast<Piece>(index + 1);
}

std::vector<std::string_view> split_fields(std::string_view text) {
  std::vector<std::string_view> fields;
  std::size_t i = 0;
  while (i < text.size()) {
    while (i < text.size() && text[i] == ' ') {
      ++i;
    }
    if (i >= text.size()) {
      break;
    }
    const std::size_t start = i;
    while (i < text.size() && text[i] != ' ') {
      ++i;
    }
    fields.push_back(text.substr(start, i - start));
  }
  return fields;
}

bool parse_unsigned(std::string_view text, std::uint32_t minimum, std::uint32_t& value) {
  if (text.empty()) {
    return false;
  }
  for (const char c : text) {
    if (c < '0' || c > '9') {
      return false;
    }
  }
  std::uint32_t parsed = 0;
  const auto result = std::from_chars(text.data(), text.data() + text.size(), parsed);
  if (result.ec != std::errc{} || result.ptr != text.data() + text.size() || parsed < minimum) {
    return false;
  }
  value = parsed;
  return true;
}

Square parse_square(std::string_view text) noexcept {
  if (text.size() != 2 || text[0] < 'a' || text[0] > 'h' || text[1] < '1' || text[1] > '8') {
    return Square::None;
  }
  return make_square(text[0] - 'a', text[1] - '1');
}

std::string square_to_string(Square square) {
  std::string text(2, ' ');
  text[0] = static_cast<char>('a' + file_of(square));
  text[1] = static_cast<char>('1' + rank_of(square));
  return text;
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

std::optional<Position> parse_fen(std::string_view fen) {
  const auto fields = split_fields(fen);
  if (fields.size() < 4 || fields.size() > 6) {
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

  if (fields.size() >= 5) {
    std::uint32_t halfmove = 0;
    if (!parse_unsigned(fields[4], 0, halfmove)) {
      return std::nullopt;
    }
    position.set_halfmove_clock(halfmove);
  }
  if (fields.size() >= 6) {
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
    fen += square_to_string(position.ep_square());
  }

  fen += ' ';
  fen += std::to_string(position.halfmove_clock());
  fen += ' ';
  fen += std::to_string(position.fullmove_number());
  return fen;
}

}  // namespace trioxide
