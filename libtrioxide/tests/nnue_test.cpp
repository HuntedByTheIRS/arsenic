#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "trioxide/fen.hpp"
#include "trioxide/move.hpp"
#include "trioxide/movegen.hpp"
#include "trioxide/nnue.hpp"
#include "trioxide/position.hpp"
#include "trioxide/types.hpp"

namespace {

int failures = 0;

void check(bool cond, std::string_view what) {
  if (!cond) {
    std::cerr << "FAIL: " << what << '\n';
    ++failures;
  }
}

trioxide::nnue::Network make_network(int hidden) {
  trioxide::nnue::Network network;
  network.hidden = hidden;
  network.feature_weights.assign(
      static_cast<std::size_t>(trioxide::nnue::kInputs) *
          static_cast<std::size_t>(hidden),
      0);
  network.feature_bias.assign(static_cast<std::size_t>(hidden), 0);
  network.output_weights.assign(static_cast<std::size_t>(hidden), 0);
  return network;
}

trioxide::nnue::Network make_v5_network(int hidden, int king_buckets,
                                        int output_buckets) {
  trioxide::nnue::Network network;
  network.hidden = hidden;
  network.format_version =
      static_cast<int>(trioxide::nnue::kFormatVersionV5);
  network.output_buckets = output_buckets;
  network.eval_scale = trioxide::nnue::kDualEvalScaleQ8;
  network.king_buckets = king_buckets;
  network.king_bucket_layout =
      trioxide::nnue::make_uniform_king_bucket_layout(king_buckets);
  network.feature_weights.assign(
      static_cast<std::size_t>(trioxide::nnue::kInputs) *
          static_cast<std::size_t>(king_buckets) *
          static_cast<std::size_t>(hidden),
      0);
  network.feature_bias.assign(static_cast<std::size_t>(hidden), 0);
  network.output_weights.assign(
      static_cast<std::size_t>(output_buckets) * 2 *
          static_cast<std::size_t>(hidden),
      0);
  network.output_biases.assign(static_cast<std::size_t>(output_buckets), 0);
  return network;
}

void set_feature_weight(trioxide::nnue::Network& network, int feature,
                        int hidden_index, std::int16_t value) {
  network.feature_weights[static_cast<std::size_t>(feature) *
                               static_cast<std::size_t>(network.hidden) +
                           static_cast<std::size_t>(hidden_index)] = value;
}

std::string make_temp_path(std::string_view tag) {
  const auto stamp = static_cast<unsigned long long>(
      std::chrono::steady_clock::now().time_since_epoch().count());
  return (std::filesystem::temp_directory_path() /
          ("trioxide_nnue_" + std::string(tag) + "_" +
           std::to_string(stamp) + ".nnue"))
      .string();
}

}  // namespace

int main() {
  using namespace trioxide;
  using namespace trioxide::nnue;
  using types::Color;
  using types::Piece;
  using types::Square;

  check(feature_index(Piece::WhitePawn, Square::E4, Color::White) == 28,
        "white pawn e4 from white");
  check(feature_index(Piece::WhitePawn, Square::E4, Color::Black) == 36,
        "white pawn e4 is mirrored from black");
  check(feature_index(Piece::BlackPawn, Square::E7, Color::Black) == 396,
        "black pawn e7 from black");
  check(feature_index(Piece::WhitePawn, Square::E4, Color::White, true) == 28,
        "v2 white pawn e4 from white");
  check(feature_index(Piece::WhitePawn, Square::E4, Color::Black, true) == 420,
        "v2 white pawn e4 is opponent from black");
  check(feature_index(Piece::BlackPawn, Square::E7, Color::Black, true) == 12,
        "v2 black pawn e7 is own pawn from black");
  check(feature_index(Piece::None, Square::E4, Color::White) == -1,
        "empty piece has no feature");
  check(feature_index(Piece::WhiteKing, Square::None, Color::White) == -1,
        "missing square has no feature");

  const auto embedded = embedded_bytes();
  check(embedded.size() > kMagicSize &&
            std::memcmp(embedded.data(), kMagic, kMagicSize) == 0,
        "embedded network bytes are present");
  const auto embedded_network = load_embedded();
  check(embedded_network.has_value() && embedded_network->is_loaded(),
        "embedded network loads");
  if (embedded_network.has_value()) {
    check(embedded_network->accumulator_fits_int16,
          "embedded network fits the int16 accumulator");
    const auto roundtrip = serialize(*embedded_network);
    check(roundtrip == std::vector<std::uint8_t>(embedded.begin(), embedded.end()),
          "embedded network round trips");
  }

  const auto white_pawn =
      fen::parse_fen("4k3/8/8/8/4P3/8/8/4K3 w - - 0 1");
  const auto black_to_move =
      fen::parse_fen("4k3/8/8/8/4P3/8/8/4K3 b - - 0 1");
  check(white_pawn.has_value() && black_to_move.has_value(),
        "parse single pawn positions");
  if (white_pawn.has_value() && black_to_move.has_value()) {
    Network network = make_network(1);
    set_feature_weight(network, feature_index(Piece::WhitePawn, Square::E4,
                                              Color::White),
                       0, 1024);
    network.output_weights[0] = 1024;
    check(evaluate(network, *white_pawn) == 1,
          "one feature and one hidden unit yields one centipawn");
    check(evaluate(network, *black_to_move) == 0,
          "black perspective uses mirrored feature");
    set_feature_weight(network, feature_index(Piece::WhitePawn, Square::E4,
                                              Color::Black),
                       0, 1024);
    check(evaluate(network, *black_to_move) == 1,
          "mirrored feature weight restores side symmetry");

    set_feature_weight(network, feature_index(Piece::WhitePawn, Square::E4,
                                              Color::White),
                       0, 32767);
    check(evaluate(network, *white_pawn) == 3,
          "hidden activation clamps at 127");
    set_feature_weight(network, feature_index(Piece::WhitePawn, Square::E4,
                                              Color::White),
                       0, -1024);
    check(evaluate(network, *white_pawn) == 0,
          "negative hidden activation clamps to zero");

    Network color_relative = make_network(1);
    color_relative.format_version = 2;
    set_feature_weight(color_relative,
                       feature_index(Piece::WhitePawn, Square::E4,
                                     Color::Black, true),
                       0, 1024);
    color_relative.output_weights[0] = 1024;
    check(evaluate(color_relative, *black_to_move) == 1,
          "v2 color-relative layout uses the own-color weight row");
  }

  // Accumulator updates must match a from-scratch evaluation and survive a
  // remove and re-add of the same piece.
  const auto kiwipete = fen::parse_fen(
      "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1");
  check(kiwipete.has_value(), "parse kiwipete");
  if (kiwipete.has_value()) {
    Network network = make_network(4);
    for (std::size_t index = 0; index < network.feature_weights.size();
         ++index) {
      network.feature_weights[index] =
          static_cast<std::int16_t>(static_cast<int>(index % 17) - 8);
    }
    network.feature_bias = {12, -34, 56, -78};
    network.output_weights = {1024, -512, 768, 256};
    network.output_bias = 4096;

    Accumulator accumulator;
    reset_accumulator(accumulator, network);
    const Color perspective = kiwipete->side_to_move();
    for (int index = 0; index < 64; ++index) {
      const Square square = static_cast<Square>(index);
      const Piece piece = kiwipete->piece_on(square);
      if (piece != Piece::None) {
        add_piece(accumulator, network, piece, square, perspective);
      }
    }
    check(evaluate(network, accumulator) == evaluate(network, *kiwipete),
          "accumulator score matches position score");

    const Piece pawn = kiwipete->piece_on(Square::E4);
    check(pawn == Piece::WhitePawn, "kiwipete e4 pawn");
    const std::int32_t before_remove = accumulator.values[0];
    const int pawn_feature =
        feature_index(pawn, Square::E4, perspective);
    remove_piece(accumulator, network, pawn, Square::E4, perspective);
    check(accumulator.values[0] ==
              before_remove -
                  network.feature_weights[static_cast<std::size_t>(
                      pawn_feature) *
                      static_cast<std::size_t>(network.hidden)],
          "remove subtracts the feature row");
    add_piece(accumulator, network, pawn, Square::E4, perspective);
    check(accumulator.values[0] == before_remove,
          "add restores the removed feature row");
    check(evaluate(network, accumulator) == evaluate(network, *kiwipete),
          "remove and re-add restores accumulator");
    remove_piece(accumulator, network, Piece::None, Square::E4, perspective);
    check(evaluate(network, accumulator) == evaluate(network, *kiwipete),
          "removing an empty piece is ignored");
  }

  // Incremental evaluator matches full evaluation across position changes.
  {
    Network incremental_network = make_network(4);
    for (std::size_t index = 0;
         index < incremental_network.feature_weights.size(); ++index) {
      incremental_network.feature_weights[index] =
          static_cast<std::int16_t>((static_cast<int>(index) * 53) % 4001 -
                                    2000);
    }
    incremental_network.feature_bias = {17, -31, 59, -73};
    incremental_network.output_weights = {1024, -768, 512, -256};
    incremental_network.output_bias = 2048;
    incremental_network.format_version =
        static_cast<int>(kFormatVersionV2);
    IncrementalEvaluator incremental;
    incremental.bind(incremental_network);
    const std::string_view fens[] = {
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR b KQkq - 0 1",
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R b KQkq - 0 1",
        "4k3/8/8/8/4P3/8/8/4K3 w - - 0 1",
        "4k3/8/8/8/4P3/8/8/4K3 b - - 0 1",
        "8/8/8/8/8/8/4P3/4K2k w - - 0 1",
        "4k3/8/8/8/4P3/8/8/4K3 w - - 0 1"};
    for (const std::string_view fen_text : fens) {
      const auto parsed_position = fen::parse_fen(std::string(fen_text));
      check(parsed_position.has_value(), "incremental test FEN parses");
      if (!parsed_position.has_value()) {
        continue;
      }
      const types::Score expected =
          evaluate(incremental_network, *parsed_position);
      check(incremental.evaluate(incremental_network, *parsed_position) ==
                expected,
            "incremental evaluator matches full board evaluation");
    }
    incremental.reset();
    check(incremental.evaluate(incremental_network, *white_pawn) ==
              evaluate(incremental_network, *white_pawn),
          "incremental evaluator rebuilds after reset");
    Network other = make_network(3);
    for (std::size_t index = 0; index < other.feature_weights.size();
         ++index) {
      other.feature_weights[index] =
          static_cast<std::int16_t>((static_cast<int>(index) * 29) % 3001 -
                                    1500);
    }
    other.feature_bias = {7, -13, 21};
    other.output_weights = {2048, -1024, 512};
    incremental.bind(other);
    check(incremental.evaluate(other, *white_pawn) ==
              evaluate(other, *white_pawn),
          "incremental evaluator rebinds to a new network");
  }

  // Dual-perspective SCReLU networks, output buckets, serialization and
  // incremental evaluation.
  {
    Network dual = make_network(2);
    dual.format_version = static_cast<int>(kFormatVersionV4);
    dual.output_buckets = 2;
    dual.eval_scale = 400 * 256;
    dual.feature_weights.assign(
        static_cast<std::size_t>(kInputs) * 2, 0);
    dual.feature_bias = {10, -20};
    dual.output_weights.assign(2 * 2 * 2, 0);
    dual.output_biases = {0, 0};
    const int own_pawn = feature_index(Piece::WhitePawn, Square::E4,
                                       Color::White, true);
    const int opponent_pawn =
        feature_index(Piece::WhitePawn, Square::E4, Color::Black, true);
    dual.feature_weights[static_cast<std::size_t>(own_pawn) * 2] = 300;
    dual.feature_weights[static_cast<std::size_t>(own_pawn) * 2 + 1] = -100;
    dual.feature_weights[static_cast<std::size_t>(opponent_pawn) * 2] =
        -50;
    dual.feature_weights[static_cast<std::size_t>(opponent_pawn) * 2 + 1] =
        200;
    // Bucket 0: stm weights [1024, 512], ntm weights [256, 768].
    dual.output_weights[0] = 1024;
    dual.output_weights[1] = 512;
    dual.output_weights[2] = 256;
    dual.output_weights[3] = 768;
    // Bucket 1: different weights.
    dual.output_weights[4] = 0;
    dual.output_weights[5] = 1024;
    dual.output_weights[6] = -512;
    dual.output_weights[7] = 256;
    dual.output_biases = {100, 200};
    check(dual.is_loaded(), "dual network is loaded");
    check(evaluate(dual, *white_pawn) != 0, "dual evaluation runs");
    {
      Network small_dual = make_network(20);
      small_dual.format_version = static_cast<int>(kFormatVersionV4);
      small_dual.output_buckets = 2;
      small_dual.eval_scale = 400 * 256;
      for (std::size_t index = 0;
           index < small_dual.feature_weights.size(); ++index) {
        small_dual.feature_weights[index] =
            static_cast<std::int16_t>((static_cast<int>(index) * 97) % 601 -
                                      300);
      }
      small_dual.feature_bias.assign(20, 11);
      small_dual.output_weights.resize(2 * 2 * 20);
      for (std::size_t index = 0; index < small_dual.output_weights.size();
           ++index) {
        small_dual.output_weights[index] =
            static_cast<std::int16_t>((static_cast<int>(index) * 37) % 255 -
                                      127);
      }
      small_dual.output_biases = {321, -222};
      Network wide = small_dual;
      wide.output_weights_fit_int8 = false;
      Network fast = small_dual;
      fast.output_weights_fit_int8 = true;
      check(evaluate(fast, *white_pawn) == evaluate(wide, *white_pawn),
            "lizard dual kernel matches wide kernel");
      check(evaluate(fast, *kiwipete) == evaluate(wide, *kiwipete),
            "lizard dual kernel matches on kiwipete");
      const auto roundtrip = serialize(small_dual);
      const auto parsed_fast = deserialize(roundtrip);
      check(parsed_fast.has_value() &&
                parsed_fast->output_weights_fit_int8,
            "deserialize detects int8-fittable output weights");
    }
    check(make_network(kMaxHidden).is_loaded(),
          "maximum hidden network is loaded");
    const auto serialized_dual = serialize(dual);
    check(!serialized_dual.empty(), "serialize dual network");
    const auto parsed_dual = deserialize(serialized_dual);
    check(parsed_dual.has_value() &&
              parsed_dual->format_version ==
                  static_cast<int>(kFormatVersionV4) &&
              parsed_dual->output_buckets == 2 &&
              parsed_dual->eval_scale == 400 * 256 &&
              parsed_dual->output_weights == dual.output_weights &&
              parsed_dual->output_biases == dual.output_biases,
          "dual network round trips");

    const auto startpos = fen::parse_fen(
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1");
    const auto endgame = fen::parse_fen(
        "4k3/8/8/8/4P3/8/8/4K3 w - - 0 1");
    check(startpos.has_value() && endgame.has_value(),
          "dual test FENs parse");
    if (startpos.has_value() && endgame.has_value()) {
      Accumulator white;
      Accumulator black;
      reset_accumulator(white, dual);
      reset_accumulator(black, dual);
      for (int index = 0; index < 64; ++index) {
        const auto square = static_cast<Square>(index);
        const Piece piece = startpos->piece_on(square);
        if (piece != Piece::None) {
          add_piece(white, dual, piece, square, Color::White);
          add_piece(black, dual, piece, square, Color::Black);
        }
      }
      const auto expected_start =
          evaluate_dual(dual, white, black, 1);
      check(evaluate(dual, *startpos) == expected_start,
            "dual full evaluation selects the material bucket");
      IncrementalEvaluator dual_incremental;
      dual_incremental.bind(dual);
      check(dual_incremental.evaluate(dual, *startpos) ==
                expected_start,
            "dual incremental evaluation matches full evaluation");
      const auto expected_end = evaluate(dual, *endgame);
      check(expected_end != expected_start,
            "dual output bucket changes the score");
      check(dual_incremental.evaluate(dual, *endgame) == expected_end,
            "dual incremental evaluator diffs between positions");
    }
  }

  // Search-aligned path stack matches full evaluation for every legal move.
  {
    Network stack_network = make_network(5);
    for (std::size_t index = 0;
         index < stack_network.feature_weights.size(); ++index) {
      stack_network.feature_weights[index] =
          static_cast<std::int16_t>((static_cast<int>(index) * 61) % 4001 -
                                    2000);
    }
    stack_network.feature_bias = {23, -41, 17, -59, 31};
    stack_network.output_weights = {1024, -768, 512, -256, 128};
    stack_network.output_bias = 4096;
    stack_network.format_version = static_cast<int>(kFormatVersionV2);
    const auto startpos = fen::parse_fen(
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1");
    check(startpos.has_value(), "stack test FEN parses");
    if (startpos.has_value()) {
      IncrementalEvaluator path;
      path.bind(stack_network);
      path.push_root(stack_network, *startpos);
      check(path.stack_active(), "stack is active after root push");
      check(path.evaluate(stack_network, *startpos) ==
                evaluate(stack_network, *startpos),
            "stack root evaluation matches full evaluation");
      const auto moves = movegen::generate_legal(*startpos);
      int compared = 0;
      for (const move::Move& move : moves) {
        position::Position child = *startpos;
        child.apply_move(move);
        path.push_child(stack_network, child);
        check(path.evaluate(stack_network, child) ==
                  evaluate(stack_network, child),
              "stack child evaluation matches full evaluation");
        const auto replies = movegen::generate_legal(child);
        if (!replies.empty()) {
          position::Position grandchild = child;
          grandchild.apply_move(replies.front());
          path.push_child(stack_network, grandchild);
          check(path.evaluate(stack_network, grandchild) ==
                    evaluate(stack_network, grandchild),
                "stack grandchild evaluation matches full evaluation");
          path.pop();
        }
        path.pop();
        check(path.evaluate(stack_network, *startpos) ==
                  evaluate(stack_network, *startpos),
              "stack pop restores parent evaluation");
        ++compared;
      }
      check(compared > 0, "stack test compared legal moves");
      path.pop();
      check(!path.stack_active(), "stack is empty after root pop");
    }
  }

  // Sixteen-bit accumulator fast path matches the 32-bit path only when the
  // network's conservative worst-case bound fits signed int16.
  {
    auto reload = [](const Network& network) {
      const auto bytes = serialize(network);
      const auto parsed = deserialize(bytes);
      check(parsed.has_value(), "reload serialized network");
      return parsed.has_value() ? *parsed : Network{};
    };

    const auto make_changes = [](const position::Position& pos) {
      std::vector<FeatureChange> changes;
      for (int index = 0; index < 64; ++index) {
        const auto square = static_cast<Square>(index);
        const Piece piece = pos.piece_on(square);
        if (piece != Piece::None) {
          changes.push_back(FeatureChange{piece, square, true});
        }
      }
      return changes;
    };

    const auto startpos = fen::parse_fen(
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1");
    const auto startpos_black = fen::parse_fen(
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR b KQkq - 0 1");
    const auto endgame = fen::parse_fen(
        "4k3/8/8/8/4P3/8/8/4K3 w - - 0 1");
    check(startpos.has_value() && startpos_black.has_value() &&
              endgame.has_value(),
          "16-bit test FENs parse");

    const position::Position* positions[] = {
        white_pawn.has_value() ? &*white_pawn : nullptr,
        black_to_move.has_value() ? &*black_to_move : nullptr,
        kiwipete.has_value() ? &*kiwipete : nullptr,
        startpos.has_value() ? &*startpos : nullptr,
        endgame.has_value() ? &*endgame : nullptr,
    };

    for (const int version : {1, 2}) {
      Network small = make_network(37);
      small.format_version = version;
      for (std::size_t index = 0; index < small.feature_weights.size();
           ++index) {
        small.feature_weights[index] =
            static_cast<std::int16_t>((static_cast<int>(index) * 53) % 1001 -
                                      500);
      }
      for (std::size_t index = 0; index < small.feature_bias.size();
           ++index) {
        small.feature_bias[index] =
            static_cast<std::int16_t>((static_cast<int>(index) * 29) % 401 -
                                      200);
      }
      for (std::size_t index = 0; index < small.output_weights.size();
           ++index) {
        small.output_weights[index] =
            static_cast<std::int16_t>((static_cast<int>(index) * 43) % 4001 -
                                      2000);
      }
      small.output_bias = 1234;
      check(!small.accumulator_fits_int16,
            "manual network defaults to the 32-bit accumulator path");
      const Network loaded = reload(small);
      check(loaded.accumulator_fits_int16,
            "deserialized small v1/v2 network fits int16");

      for (const position::Position* pos : positions) {
        if (pos == nullptr) {
          continue;
        }
        const auto changes = make_changes(*pos);
        Accumulator wide_white;
        Accumulator wide_black;
        reset_accumulator(wide_white, loaded);
        reset_accumulator(wide_black, loaded);
        update_accumulators(wide_white, wide_black, loaded, changes.data(),
                            static_cast<int>(changes.size()));
        Accumulator16 narrow_white;
        Accumulator16 narrow_black;
        reset_accumulator(narrow_white, loaded);
        reset_accumulator(narrow_black, loaded);
        update_accumulators(narrow_white, narrow_black, loaded,
                            changes.data(),
                            static_cast<int>(changes.size()));
        for (int index = 0; index < loaded.hidden; ++index) {
          check(narrow_white.values[static_cast<std::size_t>(index)] ==
                    wide_white.values[static_cast<std::size_t>(index)] &&
                    narrow_black.values[static_cast<std::size_t>(index)] ==
                        wide_black.values[static_cast<std::size_t>(index)],
                "16-bit accumulator values match 32-bit values");
        }
        const bool white_to_move = pos->side_to_move() == Color::White;
        const Accumulator& active_wide = white_to_move ? wide_white : wide_black;
        const Accumulator16& active_narrow =
            white_to_move ? narrow_white : narrow_black;
        check(evaluate(loaded, active_narrow) ==
                  evaluate(loaded, active_wide),
              "v1/v2 16-bit evaluation matches 32-bit evaluation");
        check(evaluate(loaded, *pos) == evaluate(loaded, active_narrow),
              "v1/v2 16-bit evaluation matches full evaluation");
      }

      // Boundary network: one hidden unit reaches +32767 and one reaches
      // -32768 on a 32-feature board.
      Network boundary = make_network(37);
      boundary.format_version = version;
      for (int feature = 0; feature < 31; ++feature) {
        set_feature_weight(boundary, feature, 0, 1024);
      }
      set_feature_weight(boundary, 31, 0, 1023);
      for (int feature = 0; feature < 32; ++feature) {
        set_feature_weight(boundary, feature, 1, -1024);
      }
      boundary.feature_bias.assign(37, 0);
      boundary.output_weights.assign(37, 0);
      for (int index = 0; index < 37; ++index) {
        boundary.output_weights[static_cast<std::size_t>(index)] =
            static_cast<std::int16_t>(1024 - index * 17);
      }
      boundary.output_bias = -4096;
      const Network loaded_boundary = reload(boundary);
      check(loaded_boundary.accumulator_fits_int16,
            "deserialized boundary v1/v2 network fits int16");

      std::vector<FeatureChange> boundary_changes;
      for (int square = 0; square < 32; ++square) {
        boundary_changes.push_back(FeatureChange{Piece::WhitePawn,
                                                 static_cast<Square>(square),
                                                 true});
      }
      Accumulator16 boundary16_white;
      Accumulator16 boundary16_black;
      Accumulator boundary32_white;
      Accumulator boundary32_black;
      reset_accumulator(boundary16_white, loaded_boundary);
      reset_accumulator(boundary16_black, loaded_boundary);
      reset_accumulator(boundary32_white, loaded_boundary);
      reset_accumulator(boundary32_black, loaded_boundary);
      update_accumulators(boundary16_white, boundary16_black,
                          loaded_boundary, boundary_changes.data(),
                          static_cast<int>(boundary_changes.size()));
      update_accumulators(boundary32_white, boundary32_black,
                          loaded_boundary, boundary_changes.data(),
                          static_cast<int>(boundary_changes.size()));
      check(boundary16_white.values[0] == 32767 &&
                boundary16_white.values[1] == -32768,
            "boundary accumulators hit both int16 limits");
      check(evaluate(loaded_boundary, boundary16_white) ==
                evaluate(loaded_boundary, boundary32_white),
            "boundary v1/v2 scores match 32-bit");

      Accumulator16 fused_src_white;
      Accumulator16 fused_src_black;
      Accumulator16 fused_dst_white;
      Accumulator16 fused_dst_black;
      reset_accumulator(fused_src_white, loaded_boundary);
      reset_accumulator(fused_src_black, loaded_boundary);
      update_accumulators(fused_dst_white, fused_dst_black, fused_src_white,
                          fused_src_black, loaded_boundary,
                          boundary_changes.data(),
                          static_cast<int>(boundary_changes.size()));
      bool fused_match = true;
      for (int index = 0; index < loaded_boundary.hidden; ++index) {
        fused_match =
            fused_match &&
            fused_dst_white.values[static_cast<std::size_t>(index)] ==
                boundary16_white.values[static_cast<std::size_t>(index)] &&
            fused_dst_black.values[static_cast<std::size_t>(index)] ==
                boundary16_black.values[static_cast<std::size_t>(index)];
      }
      check(fused_match, "fused source-to-destination updates match in place");
      for (FeatureChange& change : boundary_changes) {
        change.add = false;
      }
      Accumulator16 restore_white;
      Accumulator16 restore_black;
      reset_accumulator(restore_white, loaded_boundary);
      reset_accumulator(restore_black, loaded_boundary);
      Accumulator16 removed_white;
      Accumulator16 removed_black;
      update_accumulators(removed_white, removed_black, boundary16_white,
                          boundary16_black, loaded_boundary,
                          boundary_changes.data(),
                          static_cast<int>(boundary_changes.size()));
      bool removed_match = true;
      for (int index = 0; index < loaded_boundary.hidden; ++index) {
        removed_match =
            removed_match &&
            removed_white.values[static_cast<std::size_t>(index)] ==
                restore_white.values[static_cast<std::size_t>(index)] &&
            removed_black.values[static_cast<std::size_t>(index)] ==
                restore_black.values[static_cast<std::size_t>(index)];
      }
      check(removed_match, "multi-chunk removal returns to the bias");
    }

    // Dual v4 networks: small int8-fittable output weights, wide output
    // weights, and boundary accumulators.
    {
      Network dual = make_network(37);
      dual.format_version = static_cast<int>(kFormatVersionV4);
      dual.output_buckets = 2;
      dual.eval_scale = 400 * 256;
      for (std::size_t index = 0; index < dual.feature_weights.size();
           ++index) {
        dual.feature_weights[index] =
            static_cast<std::int16_t>((static_cast<int>(index) * 59) % 1001 -
                                      500);
      }
      for (std::size_t index = 0; index < dual.feature_bias.size(); ++index) {
        dual.feature_bias[index] =
            static_cast<std::int16_t>((static_cast<int>(index) * 31) % 301 -
                                      150);
      }
      dual.output_weights.resize(
          static_cast<std::size_t>(2) * 2 *
          static_cast<std::size_t>(dual.hidden));
      for (std::size_t index = 0; index < dual.output_weights.size();
           ++index) {
        dual.output_weights[index] =
            static_cast<std::int16_t>((static_cast<int>(index) * 37) % 255 -
                                      127);
      }
      dual.output_biases = {250, -125};
      const Network small_loaded = reload(dual);
      check(small_loaded.accumulator_fits_int16,
            "deserialized small dual network fits int16");
      check(small_loaded.output_weights_fit_int8,
            "deserialized small dual output weights fit int8");

      Network wide = dual;
      for (std::size_t index = 0; index < wide.output_weights.size();
           ++index) {
        wide.output_weights[index] =
            static_cast<std::int16_t>((static_cast<int>(index) * 97) % 2001 -
                                      1000);
      }
      const Network wide_loaded = reload(wide);
      check(wide_loaded.accumulator_fits_int16,
            "deserialized wide-output dual network fits int16");
      check(!wide_loaded.output_weights_fit_int8,
            "deserialized wide-output dual network does not fit int8");

      const position::Position* dual_positions[] = {
          startpos.has_value() ? &*startpos : nullptr,
          startpos_black.has_value() ? &*startpos_black : nullptr,
          endgame.has_value() ? &*endgame : nullptr,
          kiwipete.has_value() ? &*kiwipete : nullptr,
      };
      for (const Network* candidate : {&small_loaded, &wide_loaded}) {
        for (const position::Position* pos : dual_positions) {
          if (pos == nullptr) {
            continue;
          }
          const auto changes = make_changes(*pos);
          Accumulator wide_white;
          Accumulator wide_black;
          reset_accumulator(wide_white, *candidate);
          reset_accumulator(wide_black, *candidate);
          update_accumulators(wide_white, wide_black, *candidate,
                              changes.data(),
                              static_cast<int>(changes.size()));
          Accumulator16 narrow_white;
          Accumulator16 narrow_black;
          reset_accumulator(narrow_white, *candidate);
          reset_accumulator(narrow_black, *candidate);
          update_accumulators(narrow_white, narrow_black, *candidate,
                              changes.data(),
                              static_cast<int>(changes.size()));
          for (int bucket = 0; bucket < candidate->output_buckets;
               ++bucket) {
            check(evaluate_dual(*candidate, narrow_white, narrow_black,
                                bucket) ==
                      evaluate_dual(*candidate, wide_white, wide_black,
                                    bucket),
                  "dual 16-bit evaluation matches 32-bit evaluation");
          }
          const bool white_to_move = pos->side_to_move() == Color::White;
          const Accumulator16& stm16 =
              white_to_move ? narrow_white : narrow_black;
          const Accumulator16& ntm16 =
              white_to_move ? narrow_black : narrow_white;
          const Accumulator& stm32 = white_to_move ? wide_white : wide_black;
          const Accumulator& ntm32 = white_to_move ? wide_black : wide_white;
          const int pieces = static_cast<int>(changes.size());
          const int divisor = (32 + candidate->output_buckets - 1) /
                              candidate->output_buckets;
          const int bucket =
              std::clamp((pieces - 2) / divisor, 0,
                         candidate->output_buckets - 1);
          check(evaluate_dual(*candidate, stm16, ntm16, bucket) ==
                    evaluate_dual(*candidate, stm32, ntm32, bucket),
                "dual 16-bit perspective order matches 32-bit");
          check(evaluate(*candidate, *pos) ==
                    evaluate_dual(*candidate, stm16, ntm16, bucket),
                "dual 16-bit full evaluation matches position evaluation");
        }
      }

      Network boundary_dual = make_network(37);
      boundary_dual.format_version =
          static_cast<int>(kFormatVersionV4);
      boundary_dual.output_buckets = 2;
      boundary_dual.eval_scale = 400 * 256;
      for (int feature = 0; feature < 31; ++feature) {
        set_feature_weight(boundary_dual, feature, 0, 1024);
      }
      set_feature_weight(boundary_dual, 31, 0, 1023);
      for (int feature = 0; feature < 32; ++feature) {
        set_feature_weight(boundary_dual, feature, 1, -1024);
      }
      boundary_dual.feature_bias.assign(37, 0);
      boundary_dual.output_weights.resize(
          static_cast<std::size_t>(2) * 2 * 37);
      for (std::size_t index = 0; index < boundary_dual.output_weights.size();
           ++index) {
        boundary_dual.output_weights[index] =
            static_cast<std::int16_t>((static_cast<int>(index) * 23) % 255 -
                                      127);
      }
      boundary_dual.output_biases = {100, -200};
      const Network boundary_loaded = reload(boundary_dual);
      check(boundary_loaded.accumulator_fits_int16,
            "deserialized boundary dual network fits int16");
      std::vector<FeatureChange> boundary_changes;
      for (int square = 0; square < 32; ++square) {
        boundary_changes.push_back(FeatureChange{Piece::WhitePawn,
                                                 static_cast<Square>(square),
                                                 true});
      }
      Accumulator16 boundary16_white;
      Accumulator16 boundary16_black;
      Accumulator boundary32_white;
      Accumulator boundary32_black;
      reset_accumulator(boundary16_white, boundary_loaded);
      reset_accumulator(boundary16_black, boundary_loaded);
      reset_accumulator(boundary32_white, boundary_loaded);
      reset_accumulator(boundary32_black, boundary_loaded);
      update_accumulators(boundary16_white, boundary16_black,
                          boundary_loaded, boundary_changes.data(),
                          static_cast<int>(boundary_changes.size()));
      update_accumulators(boundary32_white, boundary32_black,
                          boundary_loaded, boundary_changes.data(),
                          static_cast<int>(boundary_changes.size()));
      check(boundary16_white.values[0] == 32767 &&
                boundary16_white.values[1] == -32768,
            "dual boundary accumulators hit both int16 limits");
      for (int bucket = 0; bucket < 2; ++bucket) {
        check(evaluate_dual(boundary_loaded, boundary16_white,
                            boundary16_black, bucket) ==
                  evaluate_dual(boundary_loaded, boundary32_white,
                                boundary32_black, bucket),
              "boundary dual scores match 32-bit");
      }
    }

    // Search-stack and arbitrary-order diff paths agree with full evaluation
    // for compatible networks, and the stack uses the int16 state.
    if (kiwipete.has_value() && startpos.has_value()) {
      Network stack_network = make_network(37);
      stack_network.format_version = static_cast<int>(kFormatVersionV2);
      for (std::size_t index = 0;
           index < stack_network.feature_weights.size(); ++index) {
        stack_network.feature_weights[index] =
            static_cast<std::int16_t>((static_cast<int>(index) * 61) % 1001 -
                                      500);
      }
      for (std::size_t index = 0; index < stack_network.feature_bias.size();
           ++index) {
        stack_network.feature_bias[index] =
            static_cast<std::int16_t>((static_cast<int>(index) * 17) % 301 -
                                      150);
      }
      for (std::size_t index = 0; index < stack_network.output_weights.size();
           ++index) {
        stack_network.output_weights[index] =
            static_cast<std::int16_t>((static_cast<int>(index) * 41) % 4001 -
                                      2000);
      }
      stack_network.output_bias = 2048;
      const Network loaded = reload(stack_network);
      check(loaded.accumulator_fits_int16,
            "deserialized stack network fits int16");
      IncrementalEvaluator evaluator;
      evaluator.bind(loaded);
      for (const std::string_view fen_text :
           {"r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "4k3/8/8/8/4P3/8/8/4K3 b - - 0 1",
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"}) {
        const auto pos = fen::parse_fen(std::string(fen_text));
        check(pos.has_value(), "stack 16-bit FEN parses");
        if (pos.has_value()) {
          check(evaluator.evaluate(loaded, *pos) ==
                    evaluate(loaded, *pos),
                "arbitrary-order diff path matches full evaluation");
        }
      }
      evaluator.bind(loaded);
      evaluator.push_root(loaded, *kiwipete);
      check(evaluator.evaluate(loaded, *kiwipete) ==
                evaluate(loaded, *kiwipete),
            "16-bit stack root evaluation matches full evaluation");
      const auto moves = movegen::generate_legal(*kiwipete);
      int compared = 0;
      for (const move::Move& move : moves) {
        position::Position child = *kiwipete;
        child.apply_move(move);
        evaluator.push_child(loaded, child);
        check(evaluator.evaluate(loaded, child) ==
                  evaluate(loaded, child),
              "16-bit stack child evaluation matches full evaluation");
        const auto replies = movegen::generate_legal(child);
        if (!replies.empty()) {
          position::Position grandchild = child;
          grandchild.apply_move(replies.front());
          evaluator.push_child(loaded, grandchild);
          check(evaluator.evaluate(loaded, grandchild) ==
                    evaluate(loaded, grandchild),
                "16-bit stack grandchild evaluation matches full evaluation");
          evaluator.pop();
        }
        evaluator.pop();
        ++compared;
      }
      check(compared > 0, "16-bit stack test compared legal moves");
    }

    // A network whose feature weights can overflow int16 falls back to the
    // 32-bit path and still matches full evaluation on the stack.
    if (kiwipete.has_value()) {
      Network incompatible = make_network(37);
      incompatible.format_version = static_cast<int>(kFormatVersionV2);
      for (int feature = 0; feature < 32; ++feature) {
        set_feature_weight(incompatible, feature, 0, 2000);
      }
      for (std::size_t index = 0; index < incompatible.output_weights.size();
           ++index) {
        incompatible.output_weights[index] =
            static_cast<std::int16_t>(((static_cast<int>(index) * 7) % 11) -
                                      5);
      }
      const Network loaded_incompatible = reload(incompatible);
      check(!loaded_incompatible.accumulator_fits_int16,
            "wide feature weights disable the int16 fast path");
      IncrementalEvaluator fallback;
      fallback.bind(loaded_incompatible);
      fallback.push_root(loaded_incompatible, *kiwipete);
      check(fallback.evaluate(loaded_incompatible, *kiwipete) ==
                evaluate(loaded_incompatible, *kiwipete),
            "incompatible network root matches full evaluation");
      const auto moves = movegen::generate_legal(*kiwipete);
      for (const move::Move& move : moves) {
        position::Position child = *kiwipete;
        child.apply_move(move);
        fallback.push_child(loaded_incompatible, child);
        check(fallback.evaluate(loaded_incompatible, child) ==
                  evaluate(loaded_incompatible, child),
              "incompatible network child matches full evaluation");
        fallback.pop();
      }
    }
  }

  // Version 5 mirrored king buckets and Finny-table refreshes.
  {
    check(mirrored_king_index(Square::A1) == 0, "mirror half a1");
    check(mirrored_king_index(Square::H1) == 0, "mirror half h1");
    check(mirrored_king_index(Square::D1) == 3, "mirror half d1");
    check(mirrored_king_index(Square::E1) == 3, "mirror half e1");
    check(mirrored_king_index(Square::B2) == 5, "mirror half b2");
    check(mirrored_king_index(Square::G2) == 5, "mirror half g2");
    check(mirrored_king_index(Square::None) == -1,
          "mirror half rejects missing square");
    const auto layout8 = make_uniform_king_bucket_layout(8);
    const auto layout16 = make_uniform_king_bucket_layout(16);
    check(layout8[0] == 0 && layout8[3] == 0 && layout8[4] == 1 &&
              layout8[31] == 7,
          "eight uniform king buckets divide ranks");
    check(layout16[0] == 0 && layout16[1] == 0 && layout16[2] == 1 &&
              layout16[31] == 15,
          "sixteen uniform king buckets divide half ranks");

    Network bucket_network = make_v5_network(1, 8, 1);
    const BucketContext white_e1 =
        king_bucket_context(bucket_network, Color::White, Square::E1);
    const BucketContext white_d1 =
        king_bucket_context(bucket_network, Color::White, Square::D1);
    const BucketContext black_e8 =
        king_bucket_context(bucket_network, Color::Black, Square::E8);
    const BucketContext black_e7 =
        king_bucket_context(bucket_network, Color::Black, Square::E7);
    check(white_e1.bucket == 0 && white_e1.flip == 7,
          "white e1 selects bucket zero and mirrors files");
    check(white_d1.bucket == 0 && white_d1.flip == 0,
          "white d1 selects bucket zero without mirror");
    check(black_e8.bucket == 0 && black_e8.flip == 7,
          "black e8 mirrors rank and file into bucket zero");
    check(black_e7.bucket == 1 && black_e7.flip == 7,
          "black e7 selects the second king bucket");

    // Feature weights are indexed by each perspective's own king bucket and
    // horizontal mirror side.
    bucket_network.feature_bias = {0};
    bucket_network.output_weights = {1024, 0};
    bucket_network.output_biases = {0};
    const int base_pawn = feature_index(Piece::WhitePawn, Square::E4,
                                        Color::White, true);
    bucket_network.feature_weights[static_cast<std::size_t>(base_pawn ^ 7)] =
        255;
    const auto king_e1 = fen::parse_fen("4k3/8/8/8/4P3/8/8/4K3 w - - 0 1");
    const auto king_d1 = fen::parse_fen("4k3/8/8/8/4P3/8/8/3K4 w - - 0 1");
    const auto king_e2 = fen::parse_fen("4k3/8/8/8/4P3/8/4K3/8 w - - 0 1");
    check(king_e1.has_value() && king_d1.has_value() && king_e2.has_value(),
          "v5 indexing FENs parse");
    if (king_e1.has_value() && king_d1.has_value() && king_e2.has_value()) {
      check(evaluate(bucket_network, *king_e1) == 6400,
            "v5 feature row uses mirrored king context");
      check(evaluate(bucket_network, *king_d1) == 0,
            "v5 feature row changes with horizontal mirror");
      check(evaluate(bucket_network, *king_e2) == 0,
            "v5 feature row selects the king bucket");
      bucket_network.feature_weights[
          static_cast<std::size_t>(kInputs + (base_pawn ^ 7))] = 255;
      check(evaluate(bucket_network, *king_e2) == 6400,
            "v5 second king bucket has its own weight copy");
    }

    Network v5 = make_v5_network(6, 8, 2);
    for (std::size_t index = 0; index < v5.feature_weights.size(); ++index) {
      v5.feature_weights[index] =
          static_cast<std::int16_t>((static_cast<int>(index) * 89) % 601 -
                                    300);
    }
    for (std::size_t index = 0; index < v5.feature_bias.size(); ++index) {
      v5.feature_bias[index] =
          static_cast<std::int16_t>((static_cast<int>(index) * 31) % 201 -
                                    100);
    }
    for (std::size_t index = 0; index < v5.output_weights.size(); ++index) {
      v5.output_weights[index] =
          static_cast<std::int16_t>((static_cast<int>(index) * 47) % 255 -
                                    127);
    }
    v5.output_biases = {123, -77};
    check(v5.is_loaded(), "manual v5 network is loaded");
    const auto v5_bytes = serialize(v5);
    check(!v5_bytes.empty(), "serialize v5 network");
    check(v5_bytes.size() ==
              static_cast<std::size_t>(64) +
                  v5.feature_weights.size() * 2 + v5.feature_bias.size() * 2 +
                  v5.output_weights.size() * 2 + v5.output_biases.size() * 4 +
                  4,
          "v5 serialized size includes the king bucket header");
    const auto v5_parsed = deserialize(v5_bytes);
    check(v5_parsed.has_value() &&
              v5_parsed->format_version ==
                  static_cast<int>(kFormatVersionV5) &&
              v5_parsed->king_buckets == 8 &&
              v5_parsed->king_bucket_layout == v5.king_bucket_layout &&
              v5_parsed->feature_weights == v5.feature_weights &&
              v5_parsed->feature_bias == v5.feature_bias &&
              v5_parsed->output_weights == v5.output_weights &&
              v5_parsed->output_biases == v5.output_biases &&
              v5_parsed->accumulator_fits_int16 &&
              v5_parsed->output_weights_fit_int8,
          "v5 network round trips with metadata and fast-path flags");

    {
      std::vector<std::uint8_t> bad_layout = v5_bytes;
      for (int index = 0; index < kKingBucketLayoutSize; ++index) {
        bad_layout[32 + static_cast<std::size_t>(index)] = 0;
      }
      check(!deserialize(bad_layout).has_value(),
            "v5 validation rejects unused king buckets");
      std::vector<std::uint8_t> bad_count = v5_bytes;
      bad_count[28] = 0;
      check(!deserialize(bad_count).has_value(),
            "v5 validation rejects zero king buckets");
      std::vector<std::uint8_t> extra = v5_bytes;
      extra.push_back(0);
      check(!deserialize(extra).has_value(),
            "v5 validation rejects trailing bytes");
      std::vector<std::uint8_t> broken = v5_bytes;
      broken[72] ^= 0xFFU;
      check(!deserialize(broken).has_value(),
            "v5 checksum rejects corrupted weights");
      std::vector<std::uint8_t> truncated = v5_bytes;
      truncated.pop_back();
      check(!deserialize(truncated).has_value(),
            "v5 validation rejects truncated file");
    }

    Network layout_sixteen = make_v5_network(3, 16, 4);
    layout_sixteen.king_bucket_layout =
        make_uniform_king_bucket_layout(16);
    layout_sixteen.output_biases = {1, 2, 3, 4};
    const auto sixteen_parsed = deserialize(serialize(layout_sixteen));
    check(sixteen_parsed.has_value() &&
              sixteen_parsed->king_buckets == 16 &&
              sixteen_parsed->output_buckets == 4 &&
              sixteen_parsed->king_bucket_layout ==
                  layout_sixteen.king_bucket_layout,
          "sixteen king bucket network round trips");

    const std::string_view v5_fens[] = {
        "4k3/8/8/8/8/8/8/4K3 w - - 0 1",
        "4k3/8/8/8/8/8/8/4K3 b - - 0 1",
        "8/8/5k2/8/3K4/8/8/8 w - - 0 1",
        "8/8/5k2/8/3K4/8/8/8 b - - 0 1",
        "4k3/pppppppp/8/8/8/8/PPPPPPPP/4K3 w - - 0 1",
        "4k3/pppppppp/8/8/8/8/PPPPPPPP/4K3 b - - 0 1",
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R b KQkq - 0 1"};
    const Network* v5_candidates[2] = {
        &v5, v5_parsed.has_value() ? &*v5_parsed : nullptr};
    for (const Network* candidate : v5_candidates) {
      if (candidate == nullptr) {
        continue;
      }
      for (const std::string_view fen_text : v5_fens) {
        const auto root = fen::parse_fen(std::string(fen_text));
        check(root.has_value(), "v5 parity FEN parses");
        if (!root.has_value()) {
          continue;
        }
        const types::Score root_score = evaluate(*candidate, *root);
        IncrementalEvaluator path;
        path.bind(*candidate);
        path.push_root(*candidate, *root);
        check(path.evaluate(*candidate, *root) == root_score,
              "v5 stack root matches full evaluation");
        IncrementalEvaluator walk;
        walk.bind(*candidate);
        check(walk.evaluate(*candidate, *root) == root_score,
              "v5 warm evaluator matches full evaluation");
        const auto moves = movegen::generate_legal(*root);
        int compared = 0;
        for (const move::Move& move : moves) {
          position::Position child = *root;
          child.apply_move(move);
          const types::Score child_score = evaluate(*candidate, child);
          path.push_child(*candidate, child);
          check(path.evaluate(*candidate, child) == child_score,
                "v5 stack child matches full evaluation");
          check(walk.evaluate(*candidate, child) == child_score,
                "v5 warm evaluator matches across king moves");
          const auto replies = movegen::generate_legal(child);
          if (!replies.empty()) {
            position::Position grandchild = child;
            grandchild.apply_move(replies.front());
            path.push_child(*candidate, grandchild);
            check(path.evaluate(*candidate, grandchild) ==
                      evaluate(*candidate, grandchild),
                  "v5 stack grandchild matches full evaluation");
            path.pop();
          }
          path.pop();
          check(path.evaluate(*candidate, *root) == root_score,
                "v5 stack pop restores parent");
          ++compared;
        }
        check(compared > 0, "v5 parity checked legal moves");
        check(walk.evaluate(*candidate, *root) == root_score,
              "v5 warm evaluator returns to root");
      }
    }
  }

  // Serialization round trip, file IO, and corruption handling.
  Network network = make_network(3);
  for (std::size_t index = 0; index < network.feature_weights.size();
       ++index) {
    network.feature_weights[index] =
        static_cast<std::int16_t>((static_cast<int>(index) * 37) % 4001 -
                                  2000);
  }
  network.feature_bias = {111, -222, 333};
  network.output_weights = {-1000, 2000, -3000};
  network.output_bias = -12345;
  const std::vector<std::uint8_t> bytes = serialize(network);
  check(!bytes.empty(), "serialize valid network");
  const auto parsed = deserialize(bytes);
  check(parsed.has_value(), "deserialize valid network");
  if (parsed.has_value()) {
    check(parsed->hidden == network.hidden, "hidden size round trip");
    check(parsed->format_version == network.format_version,
          "format version round trip");
    check(parsed->feature_weights == network.feature_weights,
          "feature weights round trip");
    check(parsed->feature_bias == network.feature_bias,
          "feature bias round trip");
    check(parsed->output_weights == network.output_weights,
          "output weights round trip");
    check(parsed->output_bias == network.output_bias,
          "output bias round trip");
  }

  check(serialize(Network{}).empty(), "reject serializing empty network");
  std::vector<std::uint8_t> corrupted = bytes;
  corrupted[kMagicSize + 12] ^= 0xFFU;
  check(!deserialize(corrupted).has_value(),
        "checksum rejects corrupted weights");
  std::vector<std::uint8_t> bad_magic = bytes;
  bad_magic[0] ^= 0xFFU;
  check(!deserialize(bad_magic).has_value(), "magic check rejects bad file");
  std::vector<std::uint8_t> truncated = bytes;
  truncated.pop_back();
  check(!deserialize(truncated).has_value(),
        "size check rejects truncated file");

  const std::string path = make_temp_path("roundtrip");
  check(save(network, path), "save network file");
  const auto loaded = load(path);
  check(loaded.has_value() && loaded->feature_weights == network.feature_weights,
        "load network file");
  std::error_code ec;
  std::filesystem::remove(path, ec);
  check(!load(path).has_value(), "missing file fails to load");

  std::cout << "nnue_test passed\n";
  return failures == 0 ? 0 : 1;
}
