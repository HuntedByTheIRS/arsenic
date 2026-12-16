#pragma once

#include <optional>
#include <string>
#include <string_view>

#include "trioxide/position.hpp"

namespace trioxide::fen {

inline constexpr std::string_view kStartFen =
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";

std::optional<position::Position> parse_fen(std::string_view fen);
std::string to_fen(const position::Position& position);

}  // namespace trioxide::fen
