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
#include "trioxide/uci.hpp"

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
  for (const int percent : {25, 50, 150, 200}) {
    const Network scaled = make_default_network(percent);
    check(validate(scaled).valid, "scaled-width network validates");
    const int expected = (512 * percent + 50) / 100;
    int total = 0;
    for (const auto& block : scaled.concepts) {
      total += static_cast<int>(block.hidden);
    }
    check(total == expected, "scaled-width network has expected total hidden");
    check(scaled.concepts[5].hidden == 0 && scaled.concepts[7].hidden == 0,
          "scaled-width network keeps zero-width concepts zero");
  }

  const Network v2 = make_v2_network();
  std::string error;
  const Network v3 = make_v3_global_network();
  const ValidationReport v3_report = validate(v3);
  check(v3_report.valid, "v3 network validates");
  if (!v3_report.valid) {
    std::cerr << "detail: " << v3_report.error << '\n';
    return 1;
  }
  check(v3.input_count == 901, "v3 input count is 901");
  check(v3.concepts.size() == 9, "v3 network has eight anchors plus global");
  check(v3.concepts.back().name_view() == "global" &&
            v3.concepts.back().hidden == 512 &&
            v3.concepts.back().feature_row_offset == 0 &&
            v3.concepts.back().feature_row_count == 901,
        "v3 global concept owns all feature rows");
  check(v3.concepts.back().residual_bound_cp[0] == 4000,
        "v3 global residual bound is 4000");
  const auto v3_bytes = serialize(v3);
  if (!v3_bytes.empty()) {
    const auto v3_loaded = deserialize(v3_bytes, &error);
    check(v3_loaded.has_value() && validate(*v3_loaded).valid,
          "v3 network round trips and validates");
  }
  Network v3_weighted = make_v3_global_network(1);
  Concept& v3_global = v3_weighted.concepts.back();
  for (std::size_t row = 0; row < v3_global.feature_row_count; ++row) {
    for (std::uint32_t unit = 0; unit < v3_global.hidden; ++unit) {
      v3_global.feature_weights[row * v3_global.hidden + unit] =
          static_cast<std::int16_t>(
              static_cast<int>((row * 7 + unit * 13) % 19) - 9);
    }
  }
  for (std::uint32_t unit = 0; unit < v3_global.hidden; ++unit) {
    v3_global.feature_bias[unit] =
        static_cast<std::int16_t>(static_cast<int>(unit % 7) - 3);
  }
  for (std::uint32_t bucket = 0; bucket < v3_weighted.output_buckets;
       ++bucket) {
    for (std::uint32_t index = 0; index < 2 * v3_global.hidden; ++index) {
      v3_global.output_weights[static_cast<std::size_t>(bucket) * 2 *
                                   v3_global.hidden +
                               index] = static_cast<std::int16_t>(
          static_cast<int>((bucket * 5 + index * 3) % 11) - 5);
    }
  }
  check(validate(v3_weighted).valid, "weighted v3 network validates");
  const ValidationReport v2_report = validate(v2);
  check(v2_report.valid, "v2 network validates");
  if (!v2_report.valid) {
    std::cerr << "detail: " << v2_report.error << '\n';
    return 1;
  }
  check(v2.input_count == 909, "v2 input count is 909");
  check(v2.feature_groups.size() == 4 &&
            v2.feature_groups.back().extractor_id == kExtractorActivityMotifs,
        "v2 network carries the activity motif group");
  check(v2.concepts.size() == 8 && v2.concepts[5].name_view() == "activity" &&
            v2.concepts[5].hidden == 64 &&
            v2.concepts[5].feature_row_offset == 901 &&
            v2.concepts[5].feature_row_count == 8,
        "v2 activity concept owns the motif block");
  int v2_hidden = 0;
  for (const auto& block : v2.concepts) {
    v2_hidden += static_cast<int>(block.hidden);
  }
  check(v2_hidden == 576, "v2 network adds 64 activity hidden units");
  const auto v2_bytes = serialize(v2);
  check(!v2_bytes.empty(), "v2 network serializes");
  if (!v2_bytes.empty()) {
    const auto v2_loaded = deserialize(v2_bytes, &error);
    check(v2_loaded.has_value() && validate(*v2_loaded).valid,
          "v2 network round trips and validates");
  }
  const auto v2_motif_a = trioxide::fen::parse_fen(
      "4k3/8/8/8/8/8/PPPPPPPP/4K3 w - - 0 1");
  const auto v2_motif_b = trioxide::fen::parse_fen(
      "4k3/8/8/8/8/8/8/4K3 w - - 0 1");
  check(v2_motif_a.has_value() && v2_motif_b.has_value(),
        "parse v2 motif positions");
  if (v2_motif_a.has_value()) {
    check(evaluate_trace(v2, *v2_motif_a).score ==
              trioxide::evaluation::evaluate(*v2_motif_a,
                                             v2.anchor_parameters),
          "zero-residual v2 network matches handcrafted eval");
  }
  if (v2_motif_a.has_value() && v2_motif_b.has_value()) {
    Network motif = v2;
    Concept& activity = motif.concepts[5];
    const std::size_t bucket_count = motif.output_buckets;
    for (std::size_t bucket = 0; bucket < bucket_count; ++bucket) {
      activity.output_weights[bucket * 2 * activity.hidden] = 127;
      activity.output_weights[bucket * 2 * activity.hidden + activity.hidden] =
          127;
    }
    activity.feature_weights[0] = 30000;
    check(evaluate_trace(motif, *v2_motif_a).score !=
              evaluate_trace(v2, *v2_motif_a).score,
          "active semi-open bucket changes v2 score");
    check(evaluate_trace(motif, *v2_motif_b).score ==
              evaluate_trace(v2, *v2_motif_b).score,
          "inactive semi-open bucket leaves v2 score unchanged");
  }

  const std::vector<std::uint8_t> bytes = serialize(baseline);
  check(!bytes.empty(), "default network serializes");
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

  Network duplicate_anchor = baseline;
  duplicate_anchor.concepts[0].anchor_mask = baseline.concepts[1].anchor_mask;
  check(!validate(duplicate_anchor).valid,
        "duplicate anchor mask slot is rejected");
  Network missing_anchor = baseline;
  missing_anchor.concepts[0].anchor_mask = 0;
  check(!validate(missing_anchor).valid,
        "incomplete anchor mask coverage is rejected");
  Network wrong_range = baseline;
  wrong_range.concepts[1].feature_row_offset = 64;
  check(!validate(wrong_range).valid,
        "non-manifest concept feature range is rejected");
  Network huge_scale = baseline;
  huge_scale.eval_scale_q8 = kMaxEvalScaleQ8 + 1;
  check(!validate(huge_scale).valid,
        "eval_scale_q8 above the cap is rejected");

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

  // Incremental search stack matches stateless evaluation through moves that
  // include captures, castling, and promotion.
  const auto traces_match = [](const EvaluationTrace& left,
                               const EvaluationTrace& right) {
    if (left.score != right.score ||
        left.pre_scale_total != right.pre_scale_total ||
        left.bucket != right.bucket ||
        left.kpk_override != right.kpk_override ||
        left.concepts.size() != right.concepts.size()) {
      return false;
    }
    for (std::size_t index = 0; index < left.concepts.size(); ++index) {
      const ConceptTrace& a = left.concepts[index];
      const ConceptTrace& b = right.concepts[index];
      if (a.name != b.name || a.anchor != b.anchor ||
          a.residual != b.residual || a.term != b.term ||
          a.bound != b.bound || a.disabled != b.disabled) {
        return false;
      }
    }
    return true;
  };
  const auto run_incremental_sequence = [&](const std::string& start_fen,
                                             const std::vector<std::string>& moves,
                                             const Network& network) {
    auto root = trioxide::fen::parse_fen(start_fen);
    check(root.has_value(), "parse incremental start");
    if (!root.has_value()) {
      return;
    }
    IncrementalEvaluator evaluator;
    evaluator.push_root(network, *root);
    check(evaluator.stack_active() && evaluator.depth() == 1,
          "push_root activates one stack level");
    check(evaluator.evaluate(network, *root) == evaluate(network, *root),
          "stack root matches stateless evaluation");
    check(traces_match(evaluator.trace(network, *root),
                       evaluate_trace(network, *root)),
          "stack root trace matches stateless trace");
    const std::int32_t root_score = evaluator.evaluate(network, *root);
    Position position = *root;
    for (const std::string& uci : moves) {
      const auto move = trioxide::uci::parse_uci_move(position, uci);
      check(move.has_value(), uci);
      if (!move.has_value()) {
        break;
      }
      position.apply_move(*move);
      evaluator.push_child(network, position);
      check(evaluator.depth() >= 2, "push_child advances the stack");
      const std::int32_t stack_score = evaluator.evaluate(network, position);
      const std::int32_t stateless_score = evaluate(network, position);
      check(stack_score == stateless_score,
            "incremental score matches stateless after " + uci);
      check(traces_match(evaluator.trace(network, position),
                         evaluate_trace(network, position)),
            "incremental trace matches stateless after " + uci);
    }
    while (evaluator.depth() > 1) {
      evaluator.pop();
    }
    check(evaluator.depth() == 1, "pop returns to the root depth");
    check(evaluator.evaluate(network, *root) == root_score,
          "popped root score is unchanged");
    evaluator.pop();
    check(!evaluator.stack_active(), "pop clears the stack");
  };

  run_incremental_sequence(
      "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
      {"e2e4", "e7e5", "g1f3", "b8c6", "f1b5", "a7a6", "b5c6", "d7c6",
       "e1g1", "g8f6", "d2d4", "e5d4"},
      baseline);
  run_incremental_sequence("8/P7/8/8/8/8/7k/4K2R w - - 0 1",
                           {"a7a8q"}, baseline);
  run_incremental_sequence(
      "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
      {"e2e4", "d7d5", "e4d5", "d8d5", "b1c3", "d5a5", "d2d4", "a5d5",
       "g1f3", "d5d4", "f3d4"},
      v3_weighted);

  {
    const auto root = trioxide::fen::parse_fen(
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1");
    check(root.has_value(), "parse mismatch probe start");
    if (root.has_value()) {
      IncrementalEvaluator evaluator;
      evaluator.push_root(baseline, *root);
      Position moved = *root;
      const auto move = trioxide::uci::parse_uci_move(moved, "e2e4");
      check(move.has_value(), "parse mismatch probe move");
      if (move.has_value()) {
        moved.apply_move(*move);
        check(evaluator.evaluate(baseline, moved) ==
                  evaluate(baseline, moved),
              "stack mismatch falls back to stateless score");
        check(traces_match(evaluator.trace(baseline, moved),
                           evaluate_trace(baseline, moved)),
              "stack mismatch falls back to stateless trace");
      }
      Position modified = *root;
      for (int square = 8; square <= 12; ++square) {
        modified.clear_square(static_cast<trioxide::types::Square>(square));
        modified.clear_square(
            static_cast<trioxide::types::Square>(square + 40));
      }
      evaluator.push_child(baseline, modified);
      check(evaluator.evaluate(baseline, modified) ==
                evaluate(baseline, modified),
            "more than eight changes falls back to stateless score");
      check(traces_match(evaluator.trace(baseline, modified),
                         evaluate_trace(baseline, modified)),
            "more than eight changes falls back to stateless trace");
    }
  }

  Network residual_scaled = residual_net;
  residual_scaled.anchor_parameters.eval_scale_permille = 500;
  run_incremental_sequence("4k3/8/8/8/4P3/8/8/4K1N1 w - - 0 1",
                           {"e4e5"}, residual_scaled);

  // A network whose worst-case accumulator sum exceeds int16 must take the
  // int32 stack fallback and still match stateless evaluation.
  Network int32_stack = residual_net;
  for (auto& block : int32_stack.concepts) {
    if (block.hidden == 0) {
      continue;
    }
    std::fill(block.feature_weights.begin(), block.feature_weights.end(),
              static_cast<std::int16_t>(1000));
  }
  run_incremental_sequence(
      "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
      {"e2e4", "e7e5", "g1f3", "b8c6", "f1b5", "a7a6", "b5c6", "d7c6",
       "e1g1", "g8f6", "d2d4", "e5d4"},
      int32_stack);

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
    std::vector<std::uint8_t> bad_metadata = residual_bytes;
    bad_metadata[bad_metadata.size() - 8] ^= 0x01;
    const std::uint32_t repaired_checksum =
        fnv1a(std::span<const std::uint8_t>(
            bad_metadata.data(), bad_metadata.size() - 4));
    bad_metadata[bad_metadata.size() - 4] = static_cast<std::uint8_t>(repaired_checksum & 0xFF);
    bad_metadata[bad_metadata.size() - 3] = static_cast<std::uint8_t>((repaired_checksum >> 8) & 0xFF);
    bad_metadata[bad_metadata.size() - 2] = static_cast<std::uint8_t>((repaired_checksum >> 16) & 0xFF);
    bad_metadata[bad_metadata.size() - 1] = static_cast<std::uint8_t>((repaired_checksum >> 24) & 0xFF);
    check(!deserialize(bad_metadata, &error).has_value(),
          "snapshot metadata mismatch is rejected");
  }

  Network bad_invariant = residual_net;
  bad_invariant.concepts[0].invariant_mask |= 1u << 31;
  check(!validate(bad_invariant).valid,
        "invariant mask outside concept count is rejected");
  Network zero_rows = residual_net;
  zero_rows.concepts[0].feature_row_count = 0;
  zero_rows.concepts[0].feature_weights.clear();
  check(!validate(zero_rows).valid,
        "nonzero-hidden concept with zero feature rows is rejected");

  if (failures != 0) {
    std::cerr << failures << " check(s) failed\n";
    return 1;
  }
  std::cout << "scent format_test passed\n";
  return 0;
}
