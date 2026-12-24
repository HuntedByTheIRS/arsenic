#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "scent/format.hpp"
#include "trioxide/position.hpp"

namespace scent {

struct ConceptTrace {
  std::string name;
  std::int32_t anchor = 0;
  std::int32_t residual = 0;
  std::int32_t bound = 0;
  std::int32_t term = 0;
  bool disabled = false;
};

struct EvaluationTrace {
  int bucket = 0;
  bool kpk_override = false;
  std::uint32_t disabled_mask = 0;
  std::vector<ConceptTrace> concepts;
  std::int32_t pre_scale_total = 0;
  std::int32_t score = 0;
};

int output_bucket(const Network& network,
                  const trioxide::position::Position& position) noexcept;

// Evaluates the ledger. A bit set in disabled_mask switches that concept's
// term to zero for this evaluation.
EvaluationTrace evaluate_trace(const Network& network,
                               const trioxide::position::Position& position,
                               std::uint32_t disabled_mask = 0);

std::int32_t evaluate(const Network& network,
                      const trioxide::position::Position& position);

std::string format_trace(const Network& network,
                         const EvaluationTrace& trace);

}  // namespace scent
