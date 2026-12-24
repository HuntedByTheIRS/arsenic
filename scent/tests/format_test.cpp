#include <array>
#include <chrono>
#include <cstdint>
#include <iostream>
#include <string>
#include <string_view>
#include <vector>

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
  using namespace scent;
  using trioxide::position::Position;
  using trioxide::types::Score;

  const Network baseline = make_default_network();
  const ValidationReport baseline_report = validate(baseline);
  check(baseline_report.valid, "default network validates");
  if (!baseline_report.valid) {
    std::cerr << "detail: " << baseline_report.error << '\n';
    return 1;
  }
  check(baseline.concepts.size() == 8, "default network has eight concepts");
  check(baseline.input_count == 901, "default input count is 901");

  const std::vector<std::uint8_t> bytes = serialize(baseline);
  check(!bytes.empty(), "default network serializes");
  std::string error;
  const auto round_trip = deserialize(bytes, &error);
  check(round_trip.has_value(), "default network deserializes");
  if (!round_trip.has_value()) {
    std::cerr << "detail: " << error << '\n';
    return 1;
  }
  check(round_trip->concepts.size() == baseline.concepts.size(),
        "concept count survives round trip");
  check(round_trip->anchor_parameters.tempo_bonus ==
            baseline.anchor_parameters.tempo_bonus,
        "anchor parameters survive round trip");
  check(round_trip->concepts[1].name_view() == "pawns",
        "concept names survive round trip");

  std::vector<std::uint8_t> corrupted = bytes;
  corrupted[bytes.size() / 2] ^= 0x5A;
  check(!deserialize(corrupted).has_value(),
        "corrupted bytes fail checksum validation");

  const std::vector<std::string> fens = {
      "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
      "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
      "rnbqkbnr/pp1ppppp/8/2p5/4P3/8/PPPP1PPP/RNBQKBNR w KQkq c6 0 2",
      "4k3/8/8/4P3/3N4/2P5/8/4K2R w - - 0 1",
      "8/3P4/8/8/8/8/8/4K2k w - - 0 1",
      "4k3/8/4K3/4P3/8/8/8/8 w - - 0 1",
      "k7/P7/K7/8/8/8/8/8 w - - 0 1",
      "4k3/2p2ppp/8/3n4/8/5N2/PPP2PPP/4K3 b - - 0 1",
  };
  for (const std::string& fen : fens) {
    const auto position = trioxide::fen::parse_fen(fen);
    check(position.has_value(), fen);
    if (!position.has_value()) {
      continue;
    }
    const Score expected =
        trioxide::evaluation::evaluate(*position, baseline.anchor_parameters);
    const EvaluationTrace trace = evaluate_trace(baseline, *position);
    check(trace.score == expected, "default SCENT matches handcrafted eval");
    check(trace.pre_scale_total == expected,
          "default pre-scale total matches handcrafted eval");
    Score term_sum = 0;
    for (const ConceptTrace& entry : trace.concepts) {
      term_sum += entry.term;
    }
    check(term_sum == trace.pre_scale_total,
          "concept terms sum to pre-scale total");
  }

  const auto kpk_position =
      trioxide::fen::parse_fen("4k3/8/4K3/4P3/8/8/8/8 w - - 0 1");
  check(kpk_position.has_value(), "parse kpk position");
  if (kpk_position.has_value()) {
    const EvaluationTrace trace = evaluate_trace(baseline, *kpk_position);
    check(trace.kpk_override, "kpk position triggers override");
    check(trace.score ==
              trioxide::evaluation::evaluate(*kpk_position,
                                             baseline.anchor_parameters),
          "kpk score matches handcrafted lookup");
    for (const ConceptTrace& entry : trace.concepts) {
      if (entry.name == "endgame") {
        check(entry.term == trace.score, "kpk term is the endgame anchor");
      } else {
        check(entry.term == 0, "kpk zeroes non-endgame terms");
      }
    }
  }

  Network scaled = baseline;
  scaled.anchor_parameters.eval_scale_permille = 2000;
  const auto scaled_position =
      trioxide::fen::parse_fen("4k3/8/8/8/8/8/8/4KQ2 w - - 0 1");
  if (scaled_position.has_value()) {
    const EvaluationTrace trace = evaluate_trace(scaled, *scaled_position);
    check(trace.pre_scale_total * 2000 / 1000 == trace.score,
          "trace applies eval scale permille to the total");
    check(trace.score ==
              trioxide::evaluation::evaluate(*scaled_position,
                                             scaled.anchor_parameters),
          "scaled SCENT matches scaled handcrafted eval");
  }

  // Residual block with a controlled feature row.
  Network residual_net = baseline;
  Concept& pawns_block = residual_net.concepts[1];
  check(pawns_block.name_view() == "pawns", "concept order has pawns at one");
  pawns_block.hidden = 1;
  pawns_block.feature_bias.assign(1, 0);
  pawns_block.feature_weights.assign(pawns_block.feature_row_count, 0);
  pawns_block.feature_weights[28] = 255;  // white pawn on e4 relative square
  pawns_block.output_bias.assign(residual_net.output_buckets, 0);
  pawns_block.output_weights.assign(residual_net.output_buckets * 2, 0);
  for (std::uint32_t bucket = 0; bucket < residual_net.output_buckets;
       ++bucket) {
    pawns_block.output_weights[static_cast<std::size_t>(bucket) * 2] = 64;
    pawns_block.residual_bound_cp[static_cast<std::size_t>(bucket)] = 1000;
  }
  const ValidationReport residual_report = validate(residual_net);
  check(residual_report.valid, "residual test network validates");
  if (!residual_report.valid) {
    std::cerr << "detail: " << residual_report.error << '\n';
  }
  const auto residual_position =
      trioxide::fen::parse_fen("4k3/8/8/8/4P3/8/8/4K1N1 w - - 0 1");
  check(residual_position.has_value(), "parse residual position");
  if (residual_position.has_value() && residual_report.valid) {
    const EvaluationTrace trace =
        evaluate_trace(residual_net, *residual_position);
    const ConceptTrace* pawn_trace = nullptr;
    for (const ConceptTrace& entry : trace.concepts) {
      if (entry.name == "pawns") {
        pawn_trace = &entry;
      }
    }
    check(pawn_trace != nullptr, "pawns trace present");
    if (pawn_trace != nullptr) {
      check(pawn_trace->residual == 400,
            "single feature residual computes 400 cp");
      check(pawn_trace->term == pawn_trace->anchor + 400,
            "pawn term adds residual to anchor");
    }
    Score term_sum = 0;
    for (const ConceptTrace& entry : trace.concepts) {
      term_sum += entry.term;
    }
    check(term_sum == trace.pre_scale_total,
          "nonzero residual still sums in the ledger");
    check(trace.score ==
              trioxide::evaluation::evaluate(*residual_position,
                                             residual_net.anchor_parameters) +
                  400,
          "score equals handcrafted eval plus residual");
    check(evaluate(residual_net, *residual_position) == trace.score,
          "evaluate wrapper returns trace score");

    Network clamped = residual_net;
    clamped.concepts[1].residual_bound_cp.assign(
        clamped.output_buckets, 60);
    const EvaluationTrace clamped_trace =
        evaluate_trace(clamped, *residual_position);
    check(clamped_trace.concepts[1].residual == 60,
          "residual clamps to the bucket bound");

    Network bucketed = residual_net;
    bucketed.concepts[1].active_buckets = 2;  // bucket 1 only
    const EvaluationTrace bucket_trace =
        evaluate_trace(bucketed, *residual_position);
    check(bucket_trace.concepts[1].residual == 0,
          "inactive bucket skips the residual");

    const EvaluationTrace masked_trace =
        evaluate_trace(residual_net, *residual_position, 1u << 1);
    check(masked_trace.concepts[1].term == 0,
          "disabled mask zeroes the concept term");
    check(masked_trace.concepts[1].disabled,
          "disabled mask sets the trace flag");
    check(masked_trace.score == masked_trace.pre_scale_total,
          "masked trace score matches its total");

    scaled = residual_net;
    scaled.anchor_parameters.eval_scale_permille = 500;
    const EvaluationTrace scaled_trace =
        evaluate_trace(scaled, *residual_position);
    check(scaled_trace.score == scaled_trace.pre_scale_total * 500 / 1000,
          "scaled trace includes residual in its total");
  }

  // Round trip a network with weights and non-zero residual arrays.
  const std::vector<std::uint8_t> residual_bytes = serialize(residual_net);
  check(!residual_bytes.empty(), "residual network serializes");
  if (!residual_bytes.empty()) {
    const auto loaded = deserialize(residual_bytes, &error);
    check(loaded.has_value(), "residual network deserializes");
    if (loaded.has_value() && residual_position.has_value()) {
      check(evaluate(*loaded, *residual_position) ==
                evaluate(residual_net, *residual_position),
            "loaded network evaluates identically");
    }
  }

  if (failures != 0) {
    std::cerr << failures << " check(s) failed\n";
    return 1;
  }
  std::cout << "scent format_test passed\n";
  return 0;
}
