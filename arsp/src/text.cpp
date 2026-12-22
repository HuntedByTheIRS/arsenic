#include "arsp/text.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <string>
#include <string_view>

#include "arsp/format.hpp"
#include "trioxide/fen.hpp"
#include "trioxide/position.hpp"
#include "trioxide/types.hpp"

namespace arsp {

namespace {

constexpr std::string_view kPieceLetters = "PNBRQKpnbrqk";

std::string_view trim(std::string_view text) {
  while (!text.empty() &&
         (text.front() == ' ' || text.front() == '\t' ||
          text.front() == '\r' || text.front() == '\n')) {
    text.remove_prefix(1);
  }
  while (!text.empty() &&
         (text.back() == ' ' || text.back() == '\t' ||
          text.back() == '\r' || text.back() == '\n')) {
    text.remove_suffix(1);
  }
  return text;
}

std::string lower_copy(std::string_view text) {
  std::string lower;
  lower.reserve(text.size());
  for (const char c : text) {
    lower.push_back(static_cast<char>(
        std::tolower(static_cast<unsigned char>(c))));
  }
  return lower;
}

bool parse_score(std::string_view text, std::int32_t& score) {
  std::int64_t parsed = 0;
  const char* begin = text.data();
  const char* end = begin + text.size();
  const auto result = std::from_chars(begin, end, parsed);
  if (result.ec != std::errc{} || result.ptr != end ||
      parsed < std::numeric_limits<std::int32_t>::min() ||
      parsed > std::numeric_limits<std::int32_t>::max()) {
    return false;
  }
  score = static_cast<std::int32_t>(parsed);
  return true;
}

bool parse_result_basis(std::string_view text, std::uint16_t& basis) {
  const std::string lower = lower_copy(trim(text));
  if (lower == "1-0") {
    basis = 10000;
    return true;
  }
  if (lower == "0-1") {
    basis = 0;
    return true;
  }
  if (lower == "1/2-1/2" || lower == "draw") {
    basis = 5000;
    return true;
  }
  std::string copy(lower);
  char* end = nullptr;
  const double value = std::strtod(copy.c_str(), &end);
  if (end == copy.c_str() || *end != '\0' || !std::isfinite(value) ||
      value < 0.0 || value > 1.0) {
    return false;
  }
  const long rounded = std::lround(value * 10000.0);
  basis = static_cast<std::uint16_t>(
      std::clamp<long>(rounded, 0L, 10000L));
  return true;
}

unsigned char swap_color_code(unsigned char code) {
  if (code == 0) {
    return 0;
  }
  if (code <= 6) {
    return static_cast<unsigned char>(code + 6);
  }
  return static_cast<unsigned char>(code - 6);
}

}  // namespace

bool parse_text_line(std::string_view line, Record& record, std::string& error,
                     bool preserve_original) {
  const std::string_view cleaned = trim(line);
  if (cleaned.empty()) {
    error = "empty line";
    return false;
  }

  std::array<std::string_view, 3> fields{};
  std::size_t start = 0;
  std::size_t field_index = 0;
  while (true) {
    const std::size_t bar = cleaned.find('|', start);
    const std::string_view field =
        trim(bar == std::string_view::npos
                 ? cleaned.substr(start)
                 : cleaned.substr(start, bar - start));
    if (field_index >= fields.size()) {
      error = "expected FEN | score | result or FEN | result";
      return false;
    }
    fields[field_index++] = field;
    if (bar == std::string_view::npos) {
      break;
    }
    start = bar + 1;
  }
  if (field_index < 2) {
    error = "expected FEN | score | result or FEN | result";
    return false;
  }

  const auto parsed =
      trioxide::fen::parse_fen(std::string(fields[0]));
  if (!parsed.has_value()) {
    error = "invalid FEN";
    return false;
  }

  bool has_score = field_index == 3;
  std::int32_t score = 0;
  if (has_score && !parse_score(fields[1], score)) {
    error = "invalid score";
    return false;
  }
  std::uint16_t basis = 5000;
  if (!parse_result_basis(fields[field_index - 1], basis)) {
    error = "invalid result";
    return false;
  }

  Record result;
  for (int square = 0; square < 64; ++square) {
    const auto piece = parsed->piece_on(static_cast<trioxide::types::Square>(
        static_cast<std::uint8_t>(square)));
    result.board[static_cast<std::size_t>(square)] =
        static_cast<std::uint8_t>(piece);
  }

  const bool black_to_move =
      parsed->side_to_move() == trioxide::types::Color::Black;
  std::uint8_t castling =
      static_cast<std::uint8_t>(parsed->castling_rights());
  std::int8_t ep_file = -1;
  std::uint8_t original_ep = 0;
  if (parsed->ep_square() != trioxide::types::Square::None) {
    ep_file = static_cast<std::int8_t>(
        trioxide::types::file_of(parsed->ep_square()));
    original_ep = static_cast<std::uint8_t>(
        static_cast<int>(parsed->ep_square()) + 1);
  }
  const std::uint8_t original_castling = castling;
  const bool original_black_to_move = black_to_move;

  if (black_to_move) {
    Board flipped{};
    for (int rank = 0; rank < 8; ++rank) {
      for (int file = 0; file < 8; ++file) {
        const std::uint8_t code =
            result.board[static_cast<std::size_t>(rank * 8 + file)];
        flipped[static_cast<std::size_t>((7 - rank) * 8 + file)] =
            swap_color_code(code);
      }
    }
    result.board = flipped;
    if (has_score) {
      if (score == std::numeric_limits<std::int32_t>::min()) {
        error = "score cannot be negated in int32";
        return false;
      }
      score = -score;
    }
    basis = static_cast<std::uint16_t>(10000 - basis);
    castling = static_cast<std::uint8_t>(((castling & 0x3u) << 2) |
                                         ((castling & 0xCu) >> 2));
  }

  const std::uint8_t feasible = feasible_castling_mask(result.board);
  castling = static_cast<std::uint8_t>(castling & feasible);
  const std::uint8_t ep_mask = ep_candidate_mask(result.board);
  if (ep_file >= 0 &&
      (ep_mask & static_cast<std::uint8_t>(1u << ep_file)) == 0) {
    ep_file = -1;
  }

  result.has_score = has_score;
  result.score = score;
  result.result_basis = basis;
  result.castling = castling;
  result.ep_file = ep_file;
  if (preserve_original) {
    result.has_original_fen = true;
    result.original_black_to_move = original_black_to_move;
    result.original_castling = original_castling;
    result.original_ep = original_ep;
    result.halfmove_clock = parsed->halfmove_clock();
    result.fullmove_number = parsed->fullmove_number();
  }
  if (!validate_record(result, error)) {
    return false;
  }
  record = result;
  return true;
}

bool record_supported_by_schema(const Record& record, std::uint16_t schema_id) {
  if (!is_supported_schema(schema_id)) {
    return false;
  }
  if (record.has_original_fen && schema_id != kSchemaIdV3) {
    return false;
  }
  return schema_id != kSchemaIdV1 || record.has_score;
}

std::string format_fen(const Record& record) {
  const bool original_black =
      record.has_original_fen && record.original_black_to_move;
  const auto display_code = [&](int rank, int file) -> std::uint8_t {
    if (!original_black) {
      return record.board[static_cast<std::size_t>(rank * 8 + file)];
    }
    const std::uint8_t code = record.board[static_cast<std::size_t>(
        (7 - rank) * 8 + file)];
    return swap_color_code(code);
  };
  std::string fen;
  fen.reserve(96);
  for (int rank = 7; rank >= 0; --rank) {
    int empty = 0;
    for (int file = 0; file < 8; ++file) {
      const std::uint8_t code = display_code(rank, file);
      if (code == 0) {
        ++empty;
        continue;
      }
      if (empty > 0) {
        fen.push_back(static_cast<char>('0' + empty));
        empty = 0;
      }
      fen.push_back(kPieceLetters[static_cast<std::size_t>(code - 1)]);
    }
    if (empty > 0) {
      fen.push_back(static_cast<char>('0' + empty));
    }
    if (rank > 0) {
      fen.push_back('/');
    }
  }
  fen += original_black ? " b " : " w ";
  const std::uint8_t castling =
      record.has_original_fen ? record.original_castling : record.castling;
  if (castling == 0) {
    fen.push_back('-');
  } else {
    static constexpr std::string_view kCastleLetters = "KQkq";
    for (int bit = 0; bit < 4; ++bit) {
      if ((castling & (1u << bit)) != 0) {
        fen.push_back(kCastleLetters[static_cast<std::size_t>(bit)]);
      }
    }
  }
  fen.push_back(' ');
  if (record.has_original_fen) {
    if (record.original_ep == 0) {
      fen.push_back('-');
    } else {
      const int square = static_cast<int>(record.original_ep) - 1;
      fen.push_back(static_cast<char>('a' + square % 8));
      fen.push_back(static_cast<char>('1' + square / 8));
    }
  } else if (record.ep_file < 0) {
    fen.push_back('-');
  } else {
    fen.push_back(static_cast<char>('a' + record.ep_file));
    fen.push_back('6');
  }
  fen.push_back(' ');
  if (record.has_original_fen) {
    fen += std::to_string(record.halfmove_clock);
    fen.push_back(' ');
    fen += std::to_string(record.fullmove_number);
  } else {
    fen += "0 1";
  }
  return fen;
}

std::string format_text_line(const Record& record) {
  std::string line = format_fen(record);
  const bool invert =
      record.has_original_fen && record.original_black_to_move;
  if (record.has_score) {
    line += " | ";
    if (invert) {
      const std::int64_t negated =
          -static_cast<std::int64_t>(record.score);
      line += std::to_string(negated);
    } else {
      line += std::to_string(record.score);
    }
  }
  line += " | ";
  const std::uint16_t basis =
      invert ? static_cast<std::uint16_t>(10000 - record.result_basis)
             : record.result_basis;
  if (basis == 0) {
    line += "0-1";
  } else if (basis == 5000) {
    line += "1/2-1/2";
  } else if (basis == 10000) {
    line += "1-0";
  } else {
    char buffer[32];
    std::snprintf(buffer, sizeof(buffer), "%.4f",
                  static_cast<double>(basis) / 10000.0);
    line += buffer;
  }
  return line;
}

}  // namespace arsp
