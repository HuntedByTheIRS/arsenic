#pragma once

#include <cstddef>
#include <cstdint>
#include <string_view>
#include <vector>

#include "trioxide/move.hpp"
#include "trioxide/position.hpp"
#include "trioxide/types.hpp"

namespace trioxide::plan {

// A goal is one step of a long-term objective, kept outside the board state.
// Options are the current best candidate goals for the side to move.
enum class GoalKind : std::uint8_t {
  Outpost,
  OpenFile,
  PassedPawn,
  KingAttack,
};

struct PlanMove {
  move::Move move;
  int progress_gain = 0;
  bool clears_blocker = false;
};

struct PlanOption {
  GoalKind kind = GoalKind::Outpost;
  types::Color color = types::Color::White;
  types::PieceType piece = types::PieceType::None;
  types::Square piece_square = types::Square::None;
  types::Square target = types::Square::None;
  int distance = 0;
  int value = 0;
  types::Bitboard route = 0;
  types::Bitboard blockers = 0;
};

std::string_view name(GoalKind kind) noexcept;

// Generate plan options for one side. Results are ordered by descending value.
// A zero limit returns every option found.
std::vector<PlanOption> options(const position::Position& position,
                                types::Color color, std::size_t limit = 8);
std::vector<PlanOption> options(const position::Position& position,
                                std::size_t limit = 8);

// Remaining number of moves for a piece of the option's type to reach the
// target. Returns zero when a matching piece already stands on the target and
// -1 when the target is unreachable.
int remaining_distance(const position::Position& position,
                       const PlanOption& option) noexcept;

// Legal moves that shorten an option's route or remove one of its blockers.
// Results are ordered by progress gain, then blocker clearing.
std::vector<PlanMove> advancing_moves(const position::Position& position,
                                      const PlanOption& option);

}  // namespace trioxide::plan
