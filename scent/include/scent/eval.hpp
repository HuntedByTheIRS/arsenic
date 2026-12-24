#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "scent/anchor_provider.hpp"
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

// Block-diagonal incremental evaluator. Bind once, then either evaluate
// statelessly or maintain a search-aligned accumulator stack with push_root,
// push_child, and pop. When depth() is nonzero, evaluate() and trace() use the
// top stack entry when the supplied position matches that entry and fall back
// to stateless evaluation otherwise. One evaluator is not thread-safe; keep
// one per search thread.
class IncrementalEvaluator {
 public:
  IncrementalEvaluator();
  ~IncrementalEvaluator();
  IncrementalEvaluator(const IncrementalEvaluator&) = delete;
  IncrementalEvaluator& operator=(const IncrementalEvaluator&) = delete;

  void bind(const Network& network);
  void reset();
  void use_anchor_provider(AnchorProvider* provider) noexcept;
  AnchorProvider* anchor_provider() const noexcept;

  void push_root(const Network& network,
                 const trioxide::position::Position& position);
  void push_child(const Network& network,
                  const trioxide::position::Position& position);
  void pop();
  bool stack_active() const noexcept;
  int depth() const noexcept;

  std::int32_t evaluate(const Network& network,
                        const trioxide::position::Position& position,
                        std::uint32_t disabled_mask = 0);
  EvaluationTrace trace(const Network& network,
                        const trioxide::position::Position& position,
                        std::uint32_t disabled_mask = 0);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

// Stateless convenience wrappers backed by a thread-local evaluator.
EvaluationTrace evaluate_trace(const Network& network,
                               const trioxide::position::Position& position,
                               std::uint32_t disabled_mask = 0);

std::int32_t evaluate(const Network& network,
                      const trioxide::position::Position& position,
                      std::uint32_t disabled_mask = 0);

std::string format_trace(const Network& network,
                         const EvaluationTrace& trace);

}  // namespace scent
