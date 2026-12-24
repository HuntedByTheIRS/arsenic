#include "scent/anchor_provider.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <vector>

#include "trioxide/evaluation.hpp"

namespace scent {

namespace {

struct CacheEntry {
  std::uint64_t signature_a = 0;
  std::uint64_t signature_b = 0;
  std::uint64_t parameter_tag = 0;
  std::array<std::int32_t, trioxide::evaluation::kConceptCount> values{};
  bool endgame_override = false;
  bool valid = false;
};

std::size_t round_capacity(std::size_t requested) noexcept {
  std::size_t capacity = 16;
  while (capacity < requested && capacity < (1u << 20)) {
    capacity <<= 1;
  }
  return capacity;
}

std::uint64_t parameter_tag_for(
    const trioxide::evaluation::Parameters& parameters) noexcept {
  if (parameters.pawn_cache_tag != 0) {
    return parameters.pawn_cache_tag;
  }
  return trioxide::evaluation::parameter_cache_tag(parameters) | 1ULL;
}

}  // namespace

struct AnchorProvider::Impl {
  explicit Impl(std::size_t requested)
      : capacity(round_capacity(requested)), entries(capacity) {}

  void clear() noexcept {
    for (CacheEntry& entry : entries) {
      entry.valid = false;
    }
  }

  std::size_t capacity = 0;
  std::vector<CacheEntry> entries;
  Stats stats;
};

AnchorStateSignature anchor_state_signature(
    const trioxide::position::Position& position) noexcept {
  std::array<std::uint64_t, 8> words{};
  static_assert(sizeof(position.board()[0]) == 1);
  std::memcpy(words.data(), position.board().data(), sizeof(words));
  std::uint64_t a = 1469598103934665603ULL;
  std::uint64_t b = 0x9E3779B97F4A7C15ULL;
  for (const std::uint64_t word : words) {
    a = (a ^ word) * 1099511628211ULL;
    b ^= word + 0x9E3779B97F4A7C15ULL + (b << 6) + (b >> 2);
  }
  const std::uint64_t extra =
      static_cast<std::uint64_t>(
          static_cast<unsigned>(position.side_to_move())) |
      (static_cast<std::uint64_t>(
           static_cast<unsigned>(position.castling_rights()))
       << 8) |
      (static_cast<std::uint64_t>(
           static_cast<unsigned>(position.ep_square()))
       << 20);
  a = (a ^ extra) * 1099511628211ULL;
  b ^= extra + 0x9E3779B97F4A7C15ULL + (b << 6) + (b >> 2);
  return {a, b};
}

AnchorProvider::AnchorProvider(std::size_t capacity)
    : impl_(std::make_unique<Impl>(capacity)) {}

AnchorProvider::~AnchorProvider() = default;

void AnchorProvider::clear() noexcept { impl_->clear(); }

void AnchorProvider::reset_stats() noexcept {
  impl_->stats = Stats{};
}

AnchorProvider::Stats AnchorProvider::stats() const noexcept {
  return impl_->stats;
}

std::size_t AnchorProvider::capacity() const noexcept {
  return impl_->capacity;
}

trioxide::evaluation::ConceptBreakdown AnchorProvider::get(
    const trioxide::position::Position& position,
    const trioxide::evaluation::Parameters& parameters) noexcept {
  const AnchorStateSignature signature = anchor_state_signature(position);
  const std::uint64_t tag = parameter_tag_for(parameters);
  const std::size_t slot =
      static_cast<std::size_t>(signature.a ^ signature.b ^ tag) &
      (impl_->capacity - 1);
  CacheEntry& entry = impl_->entries[slot];
  ++impl_->stats.lookups;
  if (entry.valid && entry.signature_a == signature.a &&
      entry.signature_b == signature.b && entry.parameter_tag == tag) {
    ++impl_->stats.hits;
    trioxide::evaluation::ConceptBreakdown breakdown;
    breakdown.values = entry.values;
    breakdown.endgame_override = entry.endgame_override;
    return breakdown;
  }
  ++impl_->stats.misses;
  const trioxide::evaluation::ConceptBreakdown breakdown =
      trioxide::evaluation::evaluate_breakdown(position, parameters);
  entry.signature_a = signature.a;
  entry.signature_b = signature.b;
  entry.parameter_tag = tag;
  entry.values = breakdown.values;
  entry.endgame_override = breakdown.endgame_override;
  entry.valid = true;
  return breakdown;
}

}  // namespace scent
