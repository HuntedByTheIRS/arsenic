#include "datagen/openings.hpp"

#include <cctype>
#include <fstream>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

#include "trioxide/book.hpp"
#include "trioxide/fen.hpp"
#include "trioxide/move.hpp"
#include "trioxide/uci.hpp"
#include "trioxide/util.hpp"

namespace datagen {

using trioxide::move::Move;
using trioxide::position::Position;
using trioxide::types::Key;

namespace {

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

bool looks_like_uci(std::string_view token) {
  if (token.size() != 4 && token.size() != 5) {
    return false;
  }
  const auto valid_square = [](char file, char rank) {
    return file >= 'a' && file <= 'h' && rank >= '1' && rank <= '8';
  };
  if (!valid_square(token[0], token[1]) ||
      !valid_square(token[2], token[3])) {
    return false;
  }
  if (token.size() == 5) {
    const char promotion = token[4];
    return promotion == 'q' || promotion == 'r' || promotion == 'b' ||
           promotion == 'n';
  }
  return true;
}

bool parse_move_line(std::string_view line, std::size_t line_number,
                     Opening& opening, std::string& error) {
  std::string name;
  const std::size_t colon = line.find(':');
  if (colon != std::string_view::npos) {
    name = std::string(trim(line.substr(0, colon)));
    line = trim(line.substr(colon + 1));
  }

  std::vector<std::string_view> tokens = trioxide::util::split_fields(line);
  if (!tokens.empty() && tokens.front() == "startpos") {
    tokens.erase(tokens.begin());
    if (!tokens.empty() && tokens.front() == "moves") {
      tokens.erase(tokens.begin());
    }
  }
  if (name.empty() && tokens.size() >= 2 && !looks_like_uci(tokens.front())) {
    bool rest_look_like_moves = true;
    for (std::size_t index = 1; index < tokens.size(); ++index) {
      rest_look_like_moves =
          rest_look_like_moves && looks_like_uci(tokens[index]);
    }
    if (rest_look_like_moves) {
      name = std::string(tokens.front());
      tokens.erase(tokens.begin());
    }
  }
  if (tokens.empty()) {
    error = "line " + std::to_string(line_number) + ": no moves";
    return false;
  }

  const auto parsed_start = trioxide::fen::parse_fen(trioxide::fen::kStartFen);
  if (!parsed_start.has_value()) {
    error = "failed to initialize the start position";
    return false;
  }
  Position position = *parsed_start;
  std::vector<Key> keys;
  keys.push_back(position.key());
  for (const std::string_view token : tokens) {
    const std::optional<Move> move =
        trioxide::uci::parse_uci_move(position, token);
    if (!move.has_value()) {
      error = "line " + std::to_string(line_number) + ": invalid or illegal move '" +
              std::string(token) + "'";
      return false;
    }
    position.apply_move(*move);
    keys.push_back(position.key());
  }
  opening.name = name.empty() ? "line " + std::to_string(line_number) : name;
  opening.position = position;
  opening.keys = std::move(keys);
  opening.plies = static_cast<int>(tokens.size());
  return true;
}

}  // namespace

Opening make_startpos_opening() {
  Opening opening;
  const auto start = trioxide::fen::parse_fen(trioxide::fen::kStartFen);
  if (start.has_value()) {
    opening.position = *start;
    opening.keys.push_back(opening.position.key());
  }
  opening.name = "startpos";
  opening.plies = 0;
  return opening;
}

bool parse_openings_text(std::string_view text, std::vector<Opening>& openings,
                         std::string& error) {
  openings.clear();
  std::size_t line_number = 0;
  std::size_t start = 0;
  while (start <= text.size()) {
    const std::size_t newline = text.find('\n', start);
    const std::string_view raw =
        newline == std::string_view::npos ? text.substr(start)
                                          : text.substr(start, newline - start);
    ++line_number;
    const std::string_view line = trim(raw);
    if (!line.empty() && line.front() != '#') {
      Opening opening;
      if (line.find('/') != std::string_view::npos) {
        const auto parsed = trioxide::fen::parse_fen(line);
        if (!parsed.has_value()) {
          error = "line " + std::to_string(line_number) + ": invalid FEN";
          return false;
        }
        opening.name = "line " + std::to_string(line_number);
        opening.position = *parsed;
        opening.keys.push_back(opening.position.key());
        opening.plies = 0;
      } else {
        if (!parse_move_line(line, line_number, opening, error)) {
          return false;
        }
      }
      openings.push_back(std::move(opening));
    }
    if (newline == std::string_view::npos) {
      break;
    }
    start = newline + 1;
  }
  return true;
}

bool load_openings_file(const std::string& path,
                        std::vector<Opening>& openings, std::string& error) {
  std::ifstream input(path);
  if (!input) {
    error = "opening file not found or unreadable: " + path;
    return false;
  }
  std::ostringstream content;
  content << input.rdbuf();
  if (!input.good() && !input.eof()) {
    error = "failed while reading opening file: " + path;
    return false;
  }
  if (!parse_openings_text(content.str(), openings, error)) {
    error = path + ": " + error;
    return false;
  }
  if (openings.empty()) {
    error = "no openings found in " + path;
    return false;
  }
  return true;
}

bool is_polyglot_book_file(const std::string& path) {
  std::string lowered = path;
  for (char& character : lowered) {
    character = static_cast<char>(
        std::tolower(static_cast<unsigned char>(character)));
  }
  if (lowered.size() >= 4 &&
      lowered.compare(lowered.size() - 4, 4, ".bin") == 0) {
    return true;
  }
  std::ifstream input(path, std::ios::binary);
  if (!input) {
    return false;
  }
  char buffer[512];
  input.read(buffer, static_cast<std::streamsize>(sizeof(buffer)));
  const std::streamsize count = input.gcount();
  for (std::streamsize index = 0; index < count; ++index) {
    if (static_cast<unsigned char>(buffer[index]) == 0) {
      return true;
    }
  }
  return false;
}

std::optional<trioxide::book::Book> open_polyglot_book(
    const std::string& path, const trioxide::position::Position& start,
    std::string& error) {
  std::optional<trioxide::book::Book> book = trioxide::book::open_book(path);
  if (!book.has_value()) {
    error = "not a valid Polyglot opening book (missing file or size is not "
            "a multiple of 16 bytes): " + path;
    return std::nullopt;
  }
  if (!trioxide::book::choose_move(*book, start, 0).has_value()) {
    error = "opening book has no legal move for the starting position: " +
            path;
    return std::nullopt;
  }
  return book;
}

Opening sample_book_opening(const trioxide::book::Book& book,
                            const Opening& start, int max_plies, Rng& rng) {
  Opening opening = start;
  opening.name = "book";
  for (int ply = 0; ply < max_plies; ++ply) {
    const std::optional<Move> move =
        trioxide::book::choose_move(book, opening.position, rng.next_u64());
    if (!move.has_value()) {
      break;
    }
    opening.position.apply_move(*move);
    opening.keys.push_back(opening.position.key());
    ++opening.plies;
  }
  return opening;
}

}  // namespace datagen
