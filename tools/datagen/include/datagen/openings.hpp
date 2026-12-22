#pragma once

#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "datagen/rng.hpp"
#include "trioxide/book.hpp"
#include "trioxide/position.hpp"
#include "trioxide/types.hpp"

namespace datagen {

struct Opening {
  std::string name;
  trioxide::position::Position position;
  // Keys of every position from the starting point through position, oldest
  // first. Used for repetition tracking and search history.
  std::vector<trioxide::types::Key> keys;
  int plies = 0;
};

// Parses an opening file body in the tools/match.py format: one opening per
// line, either a FEN or a UCI move sequence with an optional leading name.
bool parse_openings_text(std::string_view text, std::vector<Opening>& openings,
                         std::string& error);

bool load_openings_file(const std::string& path,
                        std::vector<Opening>& openings, std::string& error);

// True when path is a Polyglot opening book, detected by a .bin suffix or a
// NUL byte in the first 512 bytes.
bool is_polyglot_book_file(const std::string& path);

// Open a Polyglot book and require a legal move for start.
std::optional<trioxide::book::Book> open_polyglot_book(
    const std::string& path, const trioxide::position::Position& start,
    std::string& error);

// Weighted walk of up to max_plies book moves starting from start.
Opening sample_book_opening(const trioxide::book::Book& book,
                            const Opening& start, int max_plies, Rng& rng);

Opening make_startpos_opening();

}  // namespace datagen
