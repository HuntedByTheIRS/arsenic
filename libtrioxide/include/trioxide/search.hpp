#pragma once

#include <atomic>
#include <cstdint>
#include <functional>

#include "trioxide/evaluation.hpp"
#include "trioxide/move.hpp"
#include "trioxide/position.hpp"
#include "trioxide/types.hpp"

namespace trioxide::search {

using EvalFunction = types::Score (*)(const position::Position&);

inline constexpr types::Score kMateScore = 30000;

struct Limits {
  types::Depth max_depth = 4;
  std::uint64_t max_nodes = 0;
  std::uint64_t max_time_ms = 0;
  const std::atomic<bool>* stop_flag = nullptr;
  // When set, the search ponders until the flag turns true: it ignores node and
  // time limits and holds its result instead of returning early.
  const std::atomic<bool>* ponderhit_flag = nullptr;
};

struct Info {
  types::Depth depth = 0;
  types::Score score = 0;
  std::uint64_t nodes = 0;
  std::uint64_t nps = 0;
  move::Move best_move;
};

struct Result {
  move::Move best_move;
  types::Score score = 0;
  types::Depth depth = 0;
  std::uint64_t nodes = 0;
  std::uint64_t nps = 0;
};

using InfoCallback = std::function<void(const Info&)>;

Result search(const position::Position& position, const Limits& limits = {},
              EvalFunction eval = evaluation::evaluate,
              const InfoCallback& info = {});

}  // namespace trioxide::search
