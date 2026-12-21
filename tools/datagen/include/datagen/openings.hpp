#pragma once

#include <string>
#include <string_view>
#include <vector>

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

Opening make_startpos_opening();

}  // namespace datagen
