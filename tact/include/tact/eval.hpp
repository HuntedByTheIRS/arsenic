#pragma once

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "tact/format.hpp"
#include "trioxide/position.hpp"

namespace tact {

struct HeadTrace {
  std::string name;
  std::int64_t raw = 0;
};

struct EvaluationTrace {
  int bucket = 0;
  std::int64_t raw_total = 0;
  // Side-to-move perspective, in centipawns.
  std::int32_t score = 0;
  std::vector<HeadTrace> heads;
};

int output_bucket(const Network& network,
                  const trioxide::position::Position& position) noexcept;

// Dual-perspective evaluator. The folded output head is cached on bind; the
// weighted score is the exact sum of the named head terms in a trace. Calls
// recompute a content fingerprint and rebind when the network pointer or
// contents change, clearing the stack on rebind. One evaluator is not
// thread-safe; keep one per search thread.
class IncrementalEvaluator {
 public:
  IncrementalEvaluator();
  ~IncrementalEvaluator();
  IncrementalEvaluator(const IncrementalEvaluator&) = delete;
  IncrementalEvaluator& operator=(const IncrementalEvaluator&) = delete;

  void bind(const Network& network);
  void reset();

  bool valid() const noexcept;
  const std::string& error() const noexcept;

  void push_root(const Network& network,
                 const trioxide::position::Position& position);
  void push_child(const Network& network,
                  const trioxide::position::Position& position);
  void pop();
  bool stack_active() const noexcept;
  int depth() const noexcept;

  std::int32_t evaluate(const Network& network,
                        const trioxide::position::Position& position);
  EvaluationTrace trace(const Network& network,
                        const trioxide::position::Position& position);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

std::int32_t evaluate(const Network& network,
                      const trioxide::position::Position& position);
EvaluationTrace evaluate_trace(const Network& network,
                               const trioxide::position::Position& position);
std::string format_trace(const Network& network, const EvaluationTrace& trace);

// Piecewise-linear interpolated win probability in permille, or nullopt when
// the network fails validation or has no calibration table.
std::optional<std::int32_t> calibrate(const Network& network,
                                      std::int32_t score_cp);

}  // namespace tact
