#pragma once

#include <functional>
#include <istream>
#include <optional>
#include <ostream>
#include <span>
#include <string>
#include <string_view>

#include "trioxide/move.hpp"
#include "trioxide/position.hpp"
#include "trioxide/search.hpp"
#include "trioxide/time.hpp"

namespace trioxide::uci {
struct SpinOption {
  std::string_view name;
  int default_value = 0;
  int min_value = 0;
  int max_value = 0;
};

struct StringOption {
  std::string_view name;
  std::string_view default_value;
};

using SpinOptionHandler = std::function<void(std::string_view, int)>;
using StringOptionHandler =
    std::function<void(std::string_view, std::string_view)>;
using SearchHook = std::function<void(search::Limits&, const position::Position&,
                                      const time::Clock&)>;
using TraceHandler = std::function<std::string(const position::Position&)>;

struct EngineInfo {
  std::string_view name;
  std::string_view author;
  std::string_view version;
  time::Values time_values{};
  std::span<const SpinOption> spin_options{};
  SpinOptionHandler on_spin_option{};
  SearchHook on_search_limits{};
  search::EvalFunction skeleton_eval = nullptr;
  search::Evaluator evaluator{};
  std::span<const StringOption> string_options{};
  StringOptionHandler on_string_option{};
  TraceHandler on_eval_trace{};
};

std::string move_to_uci(const move::Move& move);
std::optional<move::Move> parse_uci_move(const position::Position& position,
                                        std::string_view text);

void run(const EngineInfo& info, std::istream& input, std::ostream& output,
         search::EvalFunction eval = evaluation::evaluate);

}  // namespace trioxide::uci
