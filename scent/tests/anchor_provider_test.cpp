#include <iostream>
#include <string>
#include <string_view>

#include "scent/anchor_provider.hpp"
#include "scent/eval.hpp"
#include "scent/format.hpp"
#include "trioxide/evaluation.hpp"
#include "trioxide/fen.hpp"

namespace {

int failures = 0;

void check(bool condition, std::string_view what) {
  if (!condition) {
    std::cerr << "FAIL: " << what << '\n';
    ++failures;
  }
}

}  // namespace

int main() {
  using namespace trioxide;
  const auto start = fen::parse_fen(
      "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1");
  const auto mid = fen::parse_fen(
      "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1");
  check(start.has_value() && mid.has_value(), "parse positions");
  if (!start.has_value() || !mid.has_value()) {
    return 1;
  }
  const auto& parameters = evaluation::default_parameters();
  const evaluation::ConceptBreakdown direct =
      evaluation::evaluate_breakdown(*start, parameters);

  scent::AnchorProvider provider(128);
  check(provider.capacity() == 128, "capacity is power of two");
  provider.reset_stats();
  const evaluation::ConceptBreakdown first = provider.get(*start, parameters);
  check(first.values == direct.values &&
            first.endgame_override == direct.endgame_override,
        "provider returns direct breakdown values");
  auto stats = provider.stats();
  check(stats.lookups == 1 && stats.hits == 0 && stats.misses == 1,
        "first lookup is a miss");
  const evaluation::ConceptBreakdown second = provider.get(*start, parameters);
  check(second.values == direct.values, "second lookup matches");
  stats = provider.stats();
  check(stats.lookups == 2 && stats.hits == 1 && stats.misses == 1,
        "second lookup is a hit");
  provider.get(*mid, parameters);
  stats = provider.stats();
  check(stats.misses == 2, "new position is a miss");
  provider.clear();
  provider.get(*start, parameters);
  stats = provider.stats();
  check(stats.misses == 3, "clear drops cached entries");
  provider.reset_stats();
  stats = provider.stats();
  check(stats.lookups == 0 && stats.hits == 0 && stats.misses == 0,
        "reset_stats zeroes counters");

  evaluation::Parameters changed = parameters;
  changed.tempo_bonus += 10;
  changed.pawn_cache_tag = evaluation::parameter_cache_tag(changed);
  const evaluation::ConceptBreakdown changed_direct =
      evaluation::evaluate_breakdown(*start, changed);
  provider.clear();
  const evaluation::ConceptBreakdown baseline = provider.get(*start, parameters);
  const evaluation::ConceptBreakdown changed_value =
      provider.get(*start, changed);
  check(baseline.values == direct.values &&
            changed_value.values == changed_direct.values,
        "parameter tag changes bypass stale entries");
  check(provider.stats().misses == 2, "parameter change causes a miss");

  const scent::Network network = scent::make_default_network();
  scent::IncrementalEvaluator evaluator;
  evaluator.use_anchor_provider(&provider);
  check(evaluator.anchor_provider() == &provider,
        "evaluator reports bound provider");
  provider.clear();
  provider.reset_stats();
  const std::int32_t score_one = evaluator.evaluate(network, *start);
  const std::int32_t score_two = evaluator.evaluate(network, *start);
  check(score_one == score_two, "provided anchor scores are stable");
  check(provider.stats().lookups == 2 && provider.stats().hits == 1 &&
            provider.stats().misses == 1,
        "evaluator uses the provided anchor cache");
  const scent::EvaluationTrace trace = evaluator.trace(network, *mid);
  const evaluation::ConceptBreakdown mid_breakdown =
      evaluation::evaluate_breakdown(*mid, network.anchor_parameters);
  check(trace.concepts.size() == network.concepts.size(),
        "trace still lists every concept");
  for (std::size_t index = 0; index < trace.concepts.size(); ++index) {
    check(trace.concepts[index].anchor == mid_breakdown.values[index],
          "trace anchor matches provider breakdown");
  }
  evaluator.use_anchor_provider(nullptr);
  check(evaluator.anchor_provider() == nullptr,
        "provider can be detached");

  if (failures != 0) {
    std::cerr << failures << " check(s) failed\n";
    return 1;
  }
  std::cout << "scent anchor_provider_test passed\n";
  return 0;
}
