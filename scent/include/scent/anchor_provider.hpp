#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>

#include "trioxide/evaluation.hpp"
#include "trioxide/position.hpp"

namespace scent {

struct AnchorStateSignature {
  std::uint64_t a = 0;
  std::uint64_t b = 0;
};

AnchorStateSignature anchor_state_signature(
    const trioxide::position::Position& position) noexcept;

// Per-thread cache of handcrafted anchor breakdowns. Search worker threads own
// one provider and keep it across searches, so anchor work is shared across
// evaluations instead of living inside one evaluator object.
class AnchorProvider {
 public:
  struct Stats {
    std::uint64_t lookups = 0;
    std::uint64_t hits = 0;
    std::uint64_t misses = 0;
  };

  explicit AnchorProvider(std::size_t capacity = 4096);
  ~AnchorProvider();
  AnchorProvider(const AnchorProvider&) = delete;
  AnchorProvider& operator=(const AnchorProvider&) = delete;

  void clear() noexcept;
  void reset_stats() noexcept;
  Stats stats() const noexcept;
  std::size_t capacity() const noexcept;

  trioxide::evaluation::ConceptBreakdown get(
      const trioxide::position::Position& position,
      const trioxide::evaluation::Parameters& parameters) noexcept;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace scent
