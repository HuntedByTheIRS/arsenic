#pragma once

#include <istream>
#include <optional>
#include <ostream>
#include <string>
#include <string_view>

#include "trioxide/move.hpp"
#include "trioxide/position.hpp"
#include "trioxide/search.hpp"
#include "trioxide/time.hpp"

namespace trioxide::uci {

struct EngineInfo {
  std::string_view name;
  std::string_view author;
  std::string_view version;
  time::Values time_values{};
};

std::string move_to_uci(const move::Move& move);
std::optional<move::Move> parse_uci_move(const position::Position& position,
                                        std::string_view text);

void run(const EngineInfo& info, std::istream& input, std::ostream& output,
         search::EvalFunction eval = evaluation::evaluate);

}  // namespace trioxide::uci
