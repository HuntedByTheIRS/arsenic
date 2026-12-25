#include <array>
#include <cstdint>
#include <iostream>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

#include "tact/eval.hpp"
#include "tact/features.hpp"
#include "tact/format.hpp"
#include "tact/schema.hpp"
#include "trioxide/fen.hpp"

namespace {

int failures = 0;

void check(bool condition, std::string_view what) {
  if (!condition) {
    std::cerr << "FAIL: " << what << '\n';
    ++failures;
  }
}

tact::Network make_tiny(std::uint32_t hidden, std::uint32_t buckets,
                        std::uint32_t heads) {
  tact::Network network = tact::make_default_network(hidden, false, heads);
  network.output_buckets = buckets;
  network.output_weights.assign(
      static_cast<std::size_t>(heads) * buckets * 2 * hidden, 0);
  network.output_bias.assign(static_cast<std::size_t>(heads) * buckets, 0);
  return network;
}

void set_output(tact::Network& network, std::size_t head, std::size_t bucket,
                std::size_t perspective, std::size_t unit,
                std::int16_t value) {
  const std::size_t index =
      (((head * network.output_buckets) + bucket) * 2 + perspective) *
          network.hidden +
      unit;
  network.output_weights[index] = value;
}

bool contains_row(const tact::ActiveRows& rows, std::uint32_t row) {
  for (std::uint32_t index = 0; index < rows.count; ++index) {
    if (rows.rows[index] == row) {
      return true;
    }
  }
  return false;
}

}  // namespace

int main() {
  using namespace tact;
  const std::string start_fen =
      "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";
  const std::string black_start_fen =
      "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR b KQkq - 0 1";
  const std::string kings_fen = "4k3/8/8/8/8/8/8/4K3 w - - 0 1";
  const auto start = trioxide::fen::parse_fen(start_fen);
  const auto black_start = trioxide::fen::parse_fen(black_start_fen);
  const auto kings = trioxide::fen::parse_fen(kings_fen);
  check(start.has_value() && black_start.has_value() && kings.has_value(),
        "parse test FENs");

  {
    Network network = make_tiny(1, 1, 1);
    check(validate(network).valid, "tiny network validates");
    network.feature_bias[0] = 255;
    set_output(network, 0, 0, 0, 0, 64);
    check(evaluate(network, *start) == 400, "activation and scale produce 400");
    const EvaluationTrace trace = evaluate_trace(network, *start);
    check(trace.score == 400, "trace score matches evaluation");
    check(trace.raw_total == 4161600, "trace raw total");
    check(trace.heads.size() == 1 && trace.heads[0].raw == 4161600,
          "single head raw");
    network.feature_bias[0] = 300;
    check(evaluate(network, *start) == 400, "activation clamps above 255");
    network.feature_bias[0] = -10;
    check(evaluate(network, *start) == 0, "negative accumulator clamps to zero");
  }

  {
    Network network = make_tiny(1, 1, 2);
    network.feature_bias[0] = 255;
    set_output(network, 0, 0, 0, 0, 32);
    set_output(network, 1, 0, 0, 0, 32);
    network.output_bias[1] = 520200;
    check(validate(network).valid, "two-head network validates");
    const EvaluationTrace trace = evaluate_trace(network, *start);
    check(trace.heads.size() == 2, "two trace heads");
    check(trace.raw_total == 4681800, "two-head raw total");
    check(trace.heads[0].raw + trace.heads[1].raw == trace.raw_total,
          "head raws sum to raw total");
    check(trace.score == 450, "two-head folded score");
    check(evaluate(network, *start) == trace.score,
          "folded evaluation equals head sum");
  }

  {
    Network network = make_tiny(1, 1, 1);
    network.feature_weights[12 * 1 + 0] = 255;  // white pawn e2, white view
    set_output(network, 0, 0, 0, 0, 64);
    const auto lone_pawn =
        trioxide::fen::parse_fen("4k3/8/8/8/8/8/4P3/4K3 w - - 0 1");
    const auto lone_pawn_black =
        trioxide::fen::parse_fen("4k3/8/8/8/8/8/4P3/4K3 b - - 0 1");
    check(lone_pawn.has_value() && lone_pawn_black.has_value(),
          "parse lone pawn positions");
    check(evaluate(network, *lone_pawn) == 400,
          "white-to-move perspective score");
    check(evaluate(network, *lone_pawn_black) == 0,
          "black-to-move swaps stm and ntm accumulators");
  }

  {
    Network network = make_tiny(1, 8, 1);
    for (std::uint32_t bucket = 0; bucket < 8; ++bucket) {
      network.output_bias[bucket] =
          static_cast<std::int32_t>(bucket) * 1'040'400;
    }
    check(validate(network).valid, "bucket network validates");
    check(output_bucket(network, *start) == 7, "start position bucket");
    check(evaluate(network, *start) == 700, "bucket 7 score");
    check(evaluate(network, *kings) == 0, "kings-only bucket 0 score");
    const auto six = trioxide::fen::parse_fen(
        "4k3/8/8/8/8/3PPP2/8/4K2R w - - 0 1");
    check(six.has_value(), "parse six-piece position");
    if (six.has_value()) {
      check(output_bucket(network, *six) == 1, "six-piece bucket");
      check(evaluate(network, *six) == 100, "bucket 1 score");
    }
    for (std::uint32_t buckets = 2; buckets <= 8; ++buckets) {
      const int pieces = 32;
      check(schema::bucket_for_piece_count(pieces, buckets) ==
                static_cast<int>(buckets) - 1,
            "maximum piece count reaches the last bucket");
      for (int p = 2; p <= 32; ++p) {
        const int expected =
            (p - 2) / static_cast<int>(schema::bucket_divisor_for(buckets));
        check(schema::bucket_for_piece_count(p, buckets) == expected,
              "piece-count bucket table");
      }
    }
    check(schema::bucket_divisor_for(7) == 5, "seven-bucket divisor is reachable");
    Network seven = make_tiny(1, 7, 1);
    for (std::uint32_t bucket = 0; bucket < 7; ++bucket) {
      seven.output_bias[bucket] =
          static_cast<std::int32_t>(bucket) * 1'040'400;
    }
    check(output_bucket(seven, *start) == 6,
          "seven-bucket start position uses bucket 6");
    check(evaluate(seven, *start) == 600, "seven-bucket bucket 6 score");
  }

  {
    Network network = make_default_network(2, true, 1);
    ActiveRows white;
    ActiveRows black;
    check(extract_active_rows(network, *start, true, white),
          "extract white rows with activity");
    check(extract_active_rows(network, *start, false, black),
          "extract black rows with activity");
    check(white.count == 47, "start position white active row count");
    check(black.count == 46, "start position black active row count");
    check(contains_row(white, 900) && !contains_row(black, 900),
          "side-to-move row exists only in the moving perspective");
    check(contains_row(white, 901) && contains_row(white, 904),
          "start position activity rows block both sides");
    check(!contains_row(white, 902) && !contains_row(white, 907),
          "start position has no semi-open activity rows");
    check(extract_active_rows(network, *kings, true, white),
          "extract kings rows");
    check(extract_active_rows(network, *kings, false, black),
          "extract kings black rows");
    check(white.count == 17 && black.count == 16,
          "kings active row counts respect the moving perspective");
    check(contains_row(white, 903) && contains_row(white, 906),
          "open files map to the maximum activity bucket");
    check(contains_row(white, 644), "white king e1 piece-square row");

    const auto black_tempo =
        trioxide::fen::parse_fen("4k3/8/8/8/8/8/8/4K3 b - - 0 1");
    check(black_tempo.has_value(), "parse black-to-move kings");
    if (black_tempo.has_value()) {
      check(extract_active_rows(network, *black_tempo, true, white),
            "extract white rows for black to move");
      check(extract_active_rows(network, *black_tempo, false, black),
            "extract black rows for black to move");
      check(!contains_row(white, 900) && contains_row(black, 900),
            "black-to-move rows place tempo in the black perspective");
    }

    const std::array<std::tuple<const char*, int, int>, 5> piece_fens = {{
        {"4k3/8/8/8/3P4/8/8/4K3 w - - 0 1", 0, 0},
        {"4k3/8/8/8/3N4/8/8/4K3 w - - 0 1", 128, 1},
        {"4k3/8/8/8/3B4/8/8/4K3 w - - 0 1", 256, 2},
        {"4k3/8/8/8/3R4/8/8/4K3 w - - 0 1", 384, 3},
        {"4k3/8/8/8/3Q4/8/8/4K3 w - - 0 1", 512, 4},
    }};
    for (const auto& [fen, base_row, type_index] : piece_fens) {
      const auto parsed = trioxide::fen::parse_fen(fen);
      check(parsed.has_value(), std::string("parse piece FEN: ") + fen);
      if (!parsed.has_value()) {
        continue;
      }
      check(extract_active_rows(network, *parsed, true, white) &&
                extract_active_rows(network, *parsed, false, black),
            "extract single piece rows");
      const std::uint32_t own_row = static_cast<std::uint32_t>(base_row + 27);
      const std::uint32_t enemy_row =
          static_cast<std::uint32_t>(base_row + 64 + 35);
      check(contains_row(white, own_row),
            "white perspective owns the white piece block");
      check(contains_row(black, enemy_row),
            "black perspective maps the white piece to the enemy block");
      check(contains_row(white, static_cast<std::uint32_t>(
                                    768 + type_index * 11 + 1)),
            "white perspective own piece count row");
      check(contains_row(black, static_cast<std::uint32_t>(
                                    768 + (type_index + 6) * 11 + 1)),
            "black perspective enemy piece count row");
    }

    const auto rook_activity = trioxide::fen::parse_fen(
        "4k3/8/8/8/8/8/1P6/4K2R w - - 0 1");
    check(rook_activity.has_value(), "parse rook activity FEN");
    if (rook_activity.has_value()) {
      check(extract_active_rows(network, *rook_activity, true, white),
            "extract white rook activity");
      check(extract_active_rows(network, *rook_activity, false, black),
            "extract black rook activity");
      check(contains_row(white, 903) && contains_row(white, 906) &&
                contains_row(white, 907) && !contains_row(white, 908),
            "white perspective rook activity row");
      check(contains_row(black, 903) && contains_row(black, 906) &&
                contains_row(black, 908) && !contains_row(black, 907),
            "black perspective enemy rook activity row");
    }

    const auto bucket_one = trioxide::fen::parse_fen(
        "4k3/8/8/8/8/8/1PPPPPPP/4K3 w - - 0 1");
    check(bucket_one.has_value(), "parse bucket-one activity FEN");
    if (bucket_one.has_value()) {
      check(extract_active_rows(network, *bucket_one, true, white),
            "extract bucket-one activity");
      check(contains_row(white, 902),
            "one semi-open file maps to activity bucket one");
    }

    Network base = make_default_network(2, false, 1);
    check(extract_active_rows(base, *start, true, white),
          "extract base rows");
    check(white.count == 45, "base active row count has no activity rows");
  }

  {
    Network network = make_tiny(4, 8, 3);
    for (std::size_t index = 0; index < network.feature_weights.size();
         ++index) {
      network.feature_weights[index] =
          static_cast<std::int16_t>((index * 7) % 23 - 11);
    }
    for (std::size_t index = 0; index < network.feature_bias.size(); ++index) {
      network.feature_bias[index] = static_cast<std::int16_t>(index * 5 - 7);
    }
    for (std::size_t index = 0; index < network.output_weights.size();
         ++index) {
      network.output_weights[index] =
          static_cast<std::int16_t>((index * 11) % 31 - 15);
    }
    for (std::size_t index = 0; index < network.output_bias.size(); ++index) {
      network.output_bias[index] = static_cast<std::int32_t>(index * 777 - 9000);
    }
    check(validate(network).valid, "three-head weighted network validates");
    const EvaluationTrace trace = evaluate_trace(network, *start);
    check(evaluate(network, *start) == trace.score,
          "weighted evaluation equals trace score");
    std::int64_t head_sum = 0;
    for (std::size_t head = 0; head < trace.heads.size(); ++head) {
      head_sum += trace.heads[head].raw;
      Network single = make_tiny(4, 8, 1);
      single.feature_weights = network.feature_weights;
      single.feature_bias = network.feature_bias;
      for (std::uint32_t bucket = 0; bucket < 8; ++bucket) {
        for (std::size_t perspective = 0; perspective < 2; ++perspective) {
          for (std::size_t unit = 0; unit < 4; ++unit) {
            const std::size_t index =
                (((head * 8) + bucket) * 2 + perspective) * 4 + unit;
            set_output(single, 0, bucket, perspective, unit,
                       network.output_weights[index]);
          }
        }
        single.output_bias[bucket] =
            network.output_bias[head * 8 + bucket];
      }
      const EvaluationTrace single_trace = evaluate_trace(single, *start);
      check(single_trace.raw_total == trace.heads[head].raw,
            "per-head raw matches isolated head");
    }
    check(head_sum == trace.raw_total, "weighted head sum matches total");
  }

  {
    Network network = make_tiny(4, 8, 2);
    for (std::size_t index = 0; index < network.feature_weights.size();
         ++index) {
      network.feature_weights[index] =
          static_cast<std::int16_t>((index * 13) % 19 - 9);
    }
    for (std::size_t index = 0; index < network.output_weights.size();
         ++index) {
      network.output_weights[index] =
          static_cast<std::int16_t>((index * 5) % 17 - 8);
    }
    check(validate(network).valid, "incremental test network validates");
    const std::vector<std::string> fens = {
        start_fen,
        "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1",
        "rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2",
        "rnbqkbnr/pppp1ppp/8/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R b KQkq - 1 2",
        "4k3/8/8/8/8/8/8/4K2R w K - 0 1",
        "4k3/8/8/8/8/8/8/5RK1 b - - 1 1",
        "4k3/8/8/3p4/4P3/8/8/4K3 w - - 0 1",
        "4k3/8/8/3P4/8/8/8/4K3 b - - 0 1",
        "4k3/P7/8/8/8/8/8/4K3 w - - 0 1",
        "Q3k3/8/8/8/8/8/8/4K3 b - - 0 1",
        "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1",
        "r3k2r/8/8/8/8/8/8/R4RK1 b kq - 2 1",
        "4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1",
        "4k3/8/3P4/8/8/8/8/4K3 b - - 0 2",
    };
    std::vector<trioxide::position::Position> positions;
    for (const std::string& fen : fens) {
      const auto parsed = trioxide::fen::parse_fen(fen);
      check(parsed.has_value(), "parse incremental FEN: " + fen);
      if (parsed.has_value()) {
        positions.push_back(*parsed);
      }
    }
    IncrementalEvaluator evaluator;
    evaluator.push_root(network, positions[0]);
    check(evaluator.stack_active() && evaluator.depth() == 1, "push root");
    for (std::size_t index = 0; index < positions.size(); ++index) {
      if (index > 0) {
        evaluator.push_child(network, positions[index]);
      }
      const std::int32_t expected = evaluate(network, positions[index]);
      check(evaluator.evaluate(network, positions[index]) == expected,
            "incremental score matches stateless");
      const EvaluationTrace incremental_trace =
          evaluator.trace(network, positions[index]);
      const EvaluationTrace stateless_trace =
          evaluate_trace(network, positions[index]);
      check(incremental_trace.score == stateless_trace.score &&
                incremental_trace.raw_total == stateless_trace.raw_total,
            "incremental trace matches stateless");
    }
    check(evaluator.depth() == static_cast<int>(positions.size()),
          "stack depth after pushes");
    evaluator.pop();
    check(evaluator.depth() == static_cast<int>(positions.size()) - 1,
          "pop shrinks stack");
    check(evaluator.evaluate(network, positions[4]) ==
              evaluate(network, positions[4]),
          "top frame after pop matches parent");
    check(evaluator.evaluate(network, positions[0]) ==
              evaluate(network, positions[0]),
          "mismatched position falls back to stateless");
    evaluator.reset();
    check(!evaluator.stack_active() && evaluator.depth() == 0, "reset clears");
    evaluator.push_child(network, positions[1]);
    check(evaluator.depth() == 1 &&
              evaluator.evaluate(network, positions[1]) ==
                  evaluate(network, positions[1]),
          "push_child on empty stack builds a root frame");
    evaluator.pop();
    evaluator.push_root(network, positions[0]);
    evaluator.push_child(network, positions[1]);
    evaluator.pop();
    evaluator.push_child(network, positions[2]);
    check(evaluator.depth() == 2 &&
              evaluator.evaluate(network, positions[2]) ==
                  evaluate(network, positions[2]),
          "push_child after pop extends the remaining top frame");
  }

  {
    Network network = make_default_network(4);
    check(!calibrate(network, 100).has_value(),
          "uncalibrated network has no probability");
    network.calibration = {
        {-1000, 100, 0},
        {0, 500, 0},
        {1000, 900, 0},
    };
    check(calibrate(network, -2000) == 100, "calibration clamps low");
    check(calibrate(network, -1000) == 100, "calibration first point");
    check(calibrate(network, 0) == 500, "calibration middle point");
    check(calibrate(network, 500) == 700, "calibration interpolates");
    check(calibrate(network, 1000) == 900, "calibration last point");
    check(calibrate(network, 2000) == 900, "calibration clamps high");
  }

  {
    Network network = make_tiny(1, 1, 1);
    network.output_bias[0] = 1'500'000'000;
    check(evaluate(network, *start) == schema::kMaxScoreCp,
          "large score saturates high");
    network.output_bias[0] = -1'500'000'000;
    check(evaluate(network, *start) == -schema::kMaxScoreCp,
          "large score saturates low");
  }

  {
    Network bad = make_default_network();
    bad.feature_weights.pop_back();
    check(!validate(bad).valid, "invalid network known to validation");
    check(evaluate(bad, *start) == 0,
          "stateless evaluation rejects an invalid network");
    check(evaluate_trace(bad, *start).heads.empty(),
          "stateless trace rejects an invalid network");
    check(format_trace(bad, evaluate_trace(bad, *start)) ==
              "TACT trace: unavailable\n",
          "empty trace prints an error line");
    IncrementalEvaluator evaluator;
    evaluator.bind(bad);
    check(!evaluator.valid() && !evaluator.error().empty(),
          "evaluator records the validation error");
    evaluator.push_root(bad, *start);
    check(evaluator.depth() == 0 && evaluator.evaluate(bad, *start) == 0,
          "invalid bound evaluator does not build a stack or score");
    const Network good = make_default_network(1);
    evaluator.bind(good);
    check(evaluator.valid() && evaluator.error().empty(),
          "rebinding a valid network clears the error");
  }

  {
    ActiveRows rows;
    bool ok = true;
    for (std::uint32_t index = 0; index < schema::kMaxActiveRows; ++index) {
      ok = rows.push(index) && ok;
    }
    check(ok && rows.count == schema::kMaxActiveRows,
          "active rows fill to the limit");
    check(!rows.push(schema::kMaxActiveRows) &&
              rows.count == schema::kMaxActiveRows,
          "active rows reject overflow without changing the count");
  }

  {
    Network network = make_tiny(1, 1, 1);
    network.feature_bias[0] = 255;
    set_output(network, 0, 0, 0, 0, 64);
    check(evaluate(network, *start) == 400, "binding test baseline");
    IncrementalEvaluator evaluator;
    evaluator.push_root(network, *start);
    check(evaluator.depth() == 1 &&
              evaluator.evaluate(network, *start) == 400,
          "bound evaluation matches the baseline");
    set_output(network, 0, 0, 0, 0, 0);
    network.output_bias[0] = 1'040'400;
    check(evaluate(network, *start) == 100,
          "stateless evaluation reflects mutation");
    check(evaluator.evaluate(network, *start) == 100,
          "in-place mutation triggers a rebind");
    check(evaluator.depth() == 0, "rebind clears the stale stack");
    check(evaluator.valid(), "rebind after mutation stays valid");
  }

  {
    Network reordered = make_default_network(2, false, 1);
    reordered.feature_groups = {
        {schema::kExtractorPieceCount, 1, 0, schema::kPieceCountRows},
        {schema::kExtractorSideToMove, 1, 132, schema::kSideToMoveRows},
        {schema::kExtractorPieceSquare, 1, 133, schema::kPieceSquareRows},
    };
    reordered.output_bias.assign(8, 1'040'400);
    check(validate(reordered).valid, "reordered layout validates for eval");
    check(evaluate(reordered, *start) == 100,
          "reordered layout evaluates with table-driven dispatch");
    const EvaluationTrace trace = evaluate_trace(reordered, *start);
    check(trace.heads.size() == 1 && trace.score == 100,
          "reordered layout trace works");
  }

  {
    Network bad_calibration = make_default_network(4);
    bad_calibration.calibration = {{0, 600, 0}, {100, 500, 0}};
    check(!calibrate(bad_calibration, 50).has_value(),
          "calibrate rejects a decreasing table");
    Network short_weights = make_default_network(4);
    short_weights.calibration = {{0, 500, 0}, {100, 600, 0}};
    short_weights.feature_weights.pop_back();
    check(!calibrate(short_weights, 50).has_value(),
          "calibrate rejects an invalid network");
    Network rounding = make_default_network(4);
    rounding.calibration = {{-1000, 100, 0}, {0, 501, 0}};
    check(calibrate(rounding, -500) == 301,
          "calibration rounds half up");
    rounding.calibration = {{-1000, 100, 0}, {-500, 200, 0}};
    check(calibrate(rounding, -750) == 150,
          "calibration interpolates negative scores");
  }

  if (failures != 0) {
    std::cerr << failures << " check(s) failed\n";
    return 1;
  }
  std::cout << "tact eval_test passed\n";
  return 0;
}
