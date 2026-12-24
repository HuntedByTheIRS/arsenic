#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "axcp/format.hpp"
#include "axcp/manifest.hpp"
#include "axcp/sha256.hpp"
#include "axcp/shard.hpp"
#include "datagen/format.hpp"
#include "datagen/game.hpp"
#include "datagen/openings.hpp"
#include "datagen/rng.hpp"
#include "trioxide/book.hpp"
#include "trioxide/evaluation.hpp"
#include "trioxide/fen.hpp"
#include "trioxide/move.hpp"
#include "trioxide/position.hpp"
#include "trioxide/search.hpp"
#include "trioxide/types.hpp"

namespace {

int failures = 0;

void check(bool condition, std::string_view what) {
  if (!condition) {
    std::cerr << "FAIL: " << what << '\n';
    ++failures;
  }
}

trioxide::position::Position must_parse(std::string_view fen) {
  const auto parsed = trioxide::fen::parse_fen(fen);
  check(parsed.has_value(), "parse test FEN");
  return parsed.has_value() ? *parsed : trioxide::position::Position{};
}

void test_quiet_filter() {
  using namespace trioxide::types;
  using namespace trioxide::move;

  const auto start = must_parse(trioxide::fen::kStartFen);
  check(datagen::is_quiet_position(start, Move(Square::E2, Square::E4)),
        "startpos quiet pawn move is quiet");
  check(!datagen::is_quiet_position(start, Move::none()),
        "null move is not quiet");

  const auto in_check =
      must_parse("4k3/8/8/8/8/8/4r3/4K3 w - - 0 1");
  check(!datagen::is_quiet_position(in_check,
                                    Move(Square::E1, Square::F1)),
        "position in check is not quiet");

  const auto capture_position =
      must_parse("4k3/8/8/3p4/4P3/8/8/4K3 w - - 0 1");
  const Move capture(Square::E4, Square::D5, PieceType::None,
                     MoveFlags::Capture);
  check(!datagen::is_quiet_position(capture_position, capture),
        "capture move is not quiet");
  check(datagen::is_quiet_position(capture_position,
                                   Move(Square::E4, Square::E5)),
        "quiet pawn move in capture position is quiet");

  const auto promotion_position =
      must_parse("4k3/P7/8/8/8/8/8/4K3 w - - 0 1");
  check(!datagen::is_quiet_position(
            promotion_position,
            Move(Square::A7, Square::A8, PieceType::Queen)),
        "promotion move is not quiet");
  check(datagen::is_quiet_position(promotion_position,
                                   Move(Square::E1, Square::D1)),
        "king move in promotion position is quiet");
}

void test_fen_keys_and_text() {
  using trioxide::types::Score;
  const std::string start = std::string(trioxide::fen::kStartFen);
  check(datagen::fen_key(start) ==
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq -",
        "start FEN key uses first four fields");
  check(datagen::fen_key("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq")
            .empty(),
        "short FEN has no key");

  std::string fen;
  std::optional<Score> score;
  double result = -1.0;
  check(datagen::parse_text_line(start + " | 25 | 1-0", fen, score, result),
        "parse three-column line");
  check(fen == start, "parse keeps full FEN");
  check(score.has_value() && *score == 25, "parse score");
  check(result == 1.0, "parse 1-0 result");

  check(datagen::parse_text_line(start + " | 0.25", fen, score, result),
        "parse two-column line");
  check(!score.has_value(), "two-column line has no score");
  check(result == 0.25, "parse decimal result");

  check(!datagen::parse_text_line(start + " | 25 | 2.0", fen, score, result),
        "reject out of range result");
  check(!datagen::parse_text_line(start + " | x | 1-0", fen, score, result),
        "reject bad score");
  check(!datagen::parse_text_line("not a fen | 1-0", fen, score, result),
        "reject invalid FEN");
  check(!datagen::parse_text_line("fen | 1 | 1-0 | extra", fen, score, result),
        "reject too many fields");

  datagen::AggregateEntry entry;
  entry.fen = start;
  entry.score_sum = 10;
  entry.score_count = 2;
  entry.result_sum = 1.0;
  entry.result_count = 2;
  check(datagen::format_text_line(entry) == start + " | 5 | 1/2-1/2",
        "format average draw line");
  entry.result_sum = 2.0;
  entry.result_count = 2;
  check(datagen::format_text_line(entry) == start + " | 5 | 1-0",
        "format 1-0 line");
  entry.result_sum = 0.0;
  check(datagen::format_text_line(entry) == start + " | 5 | 0-1",
        "format 0-1 line");
  entry.result_sum = 0.25;
  entry.result_count = 1;
  check(datagen::format_text_line(entry) == start + " | 5 | 0.2500",
        "format decimal result line");
  entry.score_count = 0;
  check(datagen::format_text_line(entry) == start + " | 0.2500",
        "format line without score");
}

void test_merge_and_text_roundtrip() {
  datagen::OutcomeMap outcomes;
  const std::string fen_a = std::string(trioxide::fen::kStartFen);
  std::string fen_b = fen_a;
  fen_b[fen_b.size() - 1] = '3';
  fen_b[fen_b.size() - 3] = '4';
  datagen::merge_sample(outcomes, fen_b, 10, 1.0);
  datagen::merge_sample(outcomes, fen_a, -10, 0.0);
  check(outcomes.size() == 1, "dedup merges first four FEN fields");
  const auto iterator = outcomes.begin();
  if (iterator != outcomes.end()) {
    const auto& entry = iterator->second;
    check(entry.result_count == 2, "dedup counts results");
    check(entry.score_count == 2, "dedup counts scores");
    check(entry.result_sum == 1.0, "dedup sums results");
    check(entry.score_sum == 0, "dedup sums scores");
    check(entry.fen == fen_a, "dedup keeps lexicographically smaller FEN");
    check(datagen::format_text_line(entry) == fen_a + " | 0 | 1/2-1/2",
          "dedup averages score and result");
  }

  const auto second = must_parse("4k3/8/8/8/8/8/8/4K2R w K - 0 1");
  const std::string second_fen = trioxide::fen::to_fen(second);
  datagen::merge_sample(outcomes, second_fen, 42, 0.25);
  check(outcomes.size() == 2, "different key creates new entry");

  const std::string text = "# comment\n\n" + fen_a + " | 12 | 1-0\n" +
                           fen_b + " | -12 | 0-1\n" + second_fen +
                           " | 40 | 0.3000\n";
  datagen::OutcomeMap parsed;
  std::string error;
  check(datagen::parse_text(text, parsed, error), "parse full text");
  check(parsed.size() == 2, "parse text deduplicates");
  const std::string serialized = datagen::format_text(parsed);
  datagen::OutcomeMap reparsed;
  check(datagen::parse_text(serialized, reparsed, error),
        "parse formatted text");
  check(datagen::format_text(reparsed) == serialized,
        "text format round trip is stable");
}

void test_binary_roundtrip() {
  datagen::OutcomeMap outcomes;
  const std::string start = std::string(trioxide::fen::kStartFen);
  datagen::merge_sample(outcomes, start, 20, 1.0);
  datagen::merge_sample(outcomes, start, -40, 0.5);
  const auto second = must_parse("4k3/8/8/8/8/8/8/4K2R w K - 0 1");
  datagen::merge_sample(outcomes, trioxide::fen::to_fen(second), 7, 0.25);

  const std::vector<std::uint8_t> bytes = datagen::encode_binary(outcomes);
  check(bytes.size() > 12, "binary encoding has header and records");
  check(bytes[0] == 'A' && bytes[1] == 'R' && bytes[2] == 'S' &&
            bytes[3] == 'D',
        "binary magic is ARSD");
  datagen::OutcomeMap decoded;
  std::string error;
  check(datagen::decode_binary(bytes, decoded, error),
        "decode binary round trip");
  check(decoded.size() == outcomes.size(), "binary round trip count");
  check(datagen::format_text(decoded) == datagen::format_text(outcomes),
        "binary round trip preserves formatted data");
  const std::vector<std::uint8_t> reencoded = datagen::encode_binary(decoded);
  check(reencoded == bytes, "binary re-encode is identical");

  std::vector<std::uint8_t> bad_magic = bytes;
  bad_magic[0] = 'X';
  bad_magic[0] = 'X';
  datagen::OutcomeMap scratch;
  check(!datagen::decode_binary(bad_magic, scratch, error),
        "reject bad binary magic");
  std::vector<std::uint8_t> truncated(bytes.begin(), bytes.end() - 1);
  check(!datagen::decode_binary(truncated, scratch, error),
        "reject truncated binary");
  std::vector<std::uint8_t> trailing = bytes;
  trailing.push_back(0);
  check(!datagen::decode_binary(trailing, scratch, error),
        "reject trailing binary bytes");
  std::vector<std::uint8_t> bad_version = bytes;
  bad_version[4] = 2;
  check(!datagen::decode_binary(bad_version, scratch, error),
        "reject unsupported binary version");
  std::vector<std::uint8_t> bad_result = bytes;
  bad_result[bad_result.size() - 2] = 0x11;
  bad_result[bad_result.size() - 1] = 0x27;  // 10001
  check(!datagen::decode_binary(bad_result, scratch, error),
        "reject out of range binary result");
  std::vector<std::uint8_t> short_file(bytes.begin(), bytes.begin() + 8);
  check(!datagen::decode_binary(short_file, scratch, error),
        "reject short binary header");
  check(datagen::decode_binary(bytes, scratch, error) &&
            !scratch.empty(),
        "binary decode works after failures");

  const auto stamp = static_cast<unsigned long long>(
      std::chrono::steady_clock::now().time_since_epoch().count());
  const std::filesystem::path directory =
      std::filesystem::temp_directory_path() /
      ("trioxide_datagen_test_" + std::to_string(stamp));
  const std::string text_path = (directory / "out.txt").string();
  const std::string binary_path = (directory / "out.bin").string();
  check(datagen::write_outcomes_file(text_path, false, outcomes, error),
        "write text output file");
  check(datagen::write_outcomes_file(binary_path, true, outcomes, error),
        "write binary output file");
  datagen::OutcomeMap text_read;
  check(datagen::read_outcomes_file(text_path, false, text_read, error),
        "read text output file");
  check(datagen::format_text(text_read) == datagen::format_text(outcomes),
        "text file round trip");
  datagen::OutcomeMap binary_read;
  check(datagen::read_outcomes_file(binary_path, true, binary_read, error),
        "read binary output file");
  check(datagen::format_text(binary_read) == datagen::format_text(outcomes),
        "binary file round trip");
  std::error_code ignored;
  std::filesystem::remove_all(directory, ignored);
}

void test_openings() {
  const std::string text =
      "# openings\n"
      "italian: e2e4 e7e5 g1f3\n"
      "startpos moves d2d4 d7d5\n"
      "kings-pawn e2e4 e7e5\n"
      "4k3/8/8/8/8/8/8/4K2R w K - 0 1\n";
  std::vector<datagen::Opening> openings;
  std::string error;
  check(datagen::parse_openings_text(text, openings, error),
        "parse openings body");
  check(openings.size() == 4, "parse all opening lines");
  if (openings.size() == 4) {
    check(openings[0].name == "italian", "named opening with colon");
    check(openings[0].plies == 3, "opening move count");
    check(openings[0].keys.size() == 4, "opening history keys");
    check(openings[0].position.side_to_move() ==
              trioxide::types::Color::Black,
          "opening side after three plies");
    check(openings[1].plies == 2, "startpos moves opening");
    check(openings[2].name == "kings-pawn",
          "named opening without colon");
    check(openings[2].plies == 2, "named opening move count");
    check(openings[3].plies == 0, "FEN opening has no moves");
    check(trioxide::fen::to_fen(openings[3].position) ==
              "4k3/8/8/8/8/8/8/4K2R w K - 0 1",
          "FEN opening round trip");
    check(openings[3].keys.size() == 1, "FEN opening key");
  }

  std::vector<datagen::Opening> invalid;
  check(!datagen::parse_openings_text("e2e4 e2e4", invalid, error),
        "reject illegal opening move");
  check(!datagen::parse_openings_text("notamove", invalid, error),
        "reject malformed opening move");
  check(!datagen::parse_openings_text("startpos", invalid, error),
        "reject opening with no moves");
  check(!datagen::parse_openings_text("8/8/8/8/8/8/8/8 w - - 0 1", invalid,
                                      error),
        "reject invalid opening FEN");
  std::vector<datagen::Opening> empty;
  check(datagen::parse_openings_text("# only a comment\n\n", empty, error),
        "parse empty opening body");
  check(empty.empty(), "empty opening body has no entries");
}

void write_book_u16(std::ofstream& out, std::uint16_t value) {
  out.put(static_cast<char>((value >> 8) & 0xFF));
  out.put(static_cast<char>(value & 0xFF));
}

void write_book_u32(std::ofstream& out, std::uint32_t value) {
  for (int shift = 24; shift >= 0; shift -= 8) {
    out.put(static_cast<char>((value >> shift) & 0xFF));
  }
}

void write_book_u64(std::ofstream& out, std::uint64_t value) {
  for (int shift = 56; shift >= 0; shift -= 8) {
    out.put(static_cast<char>((value >> shift) & 0xFF));
  }
}

void test_polyglot_book(const char* argv0) {
  using namespace trioxide::types;
  using trioxide::move::Move;
  using trioxide::position::Position;
  namespace fs = std::filesystem;
  const auto start_position = must_parse(trioxide::fen::kStartFen);
  const auto stamp =
      std::chrono::system_clock::now().time_since_epoch().count();
  const fs::path book_path =
      fs::temp_directory_path() /
      ("datagen-book-test-" + std::to_string(stamp) + ".bin");
  const fs::path text_path =
      fs::temp_directory_path() /
      ("datagen-book-test-" + std::to_string(stamp) + ".txt");
  const fs::path bad_path =
      fs::temp_directory_path() /
      ("datagen-book-test-" + std::to_string(stamp) + "-bad.bin");
  const Move e4(Square::E2, Square::E4, PieceType::None,
                trioxide::move::MoveFlags::DoublePush);
  const Move d4(Square::D2, Square::D4, PieceType::None,
                trioxide::move::MoveFlags::DoublePush);
  {
    std::ofstream out(book_path, std::ios::binary);
    const Key key = trioxide::book::polyglot_key(start_position);
    write_book_u64(out, key);
    write_book_u16(out, trioxide::book::encode_move(e4));
    write_book_u16(out, 1);
    write_book_u32(out, 0);
    write_book_u64(out, key);
    write_book_u16(out, trioxide::book::encode_move(d4));
    write_book_u16(out, 3);
    write_book_u32(out, 0);
  }
  {
    std::ofstream out(text_path);
    out << "e2e4 e7e5\n";
  }
  {
    std::ofstream out(bad_path, std::ios::binary);
    out.put('\0');
    out.put('\0');
  }
  check(datagen::is_polyglot_book_file(book_path.string()),
        "detects .bin Polyglot opening book");
  check(!datagen::is_polyglot_book_file(text_path.string()),
        "text opening file is not a Polyglot book");
  std::string error;
  const auto book =
      datagen::open_polyglot_book(book_path.string(), start_position, error);
  check(book.has_value(), "opens Polyglot book: " + error);
  if (book.has_value()) {
    const datagen::Opening base = datagen::make_startpos_opening();
    Position after_e4 = start_position;
    after_e4.apply_move(e4);
    Position after_d4 = start_position;
    after_d4.apply_move(d4);
    datagen::Rng rng_a(17);
    datagen::Rng rng_b(17);
    const datagen::Opening first =
        datagen::sample_book_opening(*book, base, 4, rng_a);
    const datagen::Opening second =
        datagen::sample_book_opening(*book, base, 4, rng_b);
    check(first.plies == 1, "book walk stops at the last book move");
    check(first.keys.size() == 2, "book opening keeps start and move keys");
    check(first.position.side_to_move() == Color::Black,
          "book opening applies the move");
    check(first.position.key() == after_e4.key() ||
              first.position.key() == after_d4.key(),
          "book opening plays a book move");
    check(first.position.key() == second.position.key(),
          "book opening is deterministic per seed");
    bool saw_e4 = false;
    bool saw_d4 = false;
    for (int seed = 0; seed < 64; ++seed) {
      datagen::Rng rng(static_cast<std::uint64_t>(seed));
      const datagen::Opening sample =
          datagen::sample_book_opening(*book, base, 1, rng);
      saw_e4 = saw_e4 || sample.position.key() == after_e4.key();
      saw_d4 = saw_d4 || sample.position.key() == after_d4.key();
    }
    check(saw_e4 && saw_d4, "book sampling follows move weights");
    const auto other = must_parse("4k3/8/8/8/8/8/8/4K3 w - - 0 1");
    error.clear();
    check(!datagen::open_polyglot_book(book_path.string(), other, error)
               .has_value(),
          "rejects book with no move for the start position");
    check(!error.empty(), "missing book move has an error message");
  }
  error.clear();
  check(!datagen::open_polyglot_book(bad_path.string(), start_position, error)
             .has_value(),
        "rejects truncated Polyglot book");
  check(!error.empty(), "truncated book has an error message");

  const fs::path test_binary = fs::weakly_canonical(fs::path(argv0));
#ifdef _WIN32
  const fs::path datagen = test_binary.parent_path().parent_path() / "datagen.exe";
#else
  const fs::path datagen = test_binary.parent_path().parent_path() / "datagen";
#endif
  const fs::path output =
      fs::temp_directory_path() /
      ("datagen-book-output-" + std::to_string(stamp) + ".txt");
  const std::string command =
      "\"" + datagen.string() + "\" --out \"" + output.string() +
      "\" --openings \"" + book_path.string() +
      "\" --book-plies 1 --games 2 --depth 1 --eval handcrafted"
      " --random-plies 0 --skip-plies 0 --positions-per-game 2 --seed 5";
  check(std::system(command.c_str()) == 0,
        "datagen runs with a Polyglot opening book");
  check(fs::is_regular_file(output) && fs::file_size(output) > 0,
        "datagen writes positions from a Polyglot opening book");
  std::error_code ignored;
  fs::remove(book_path, ignored);
  fs::remove(text_path, ignored);
  fs::remove(bad_path, ignored);
  fs::remove(output, ignored);
}

void test_games() {
  using namespace trioxide::types;
  trioxide::search::Evaluator evaluator;
  evaluator.evaluate = &trioxide::evaluation::evaluate;

  const datagen::Opening start = datagen::make_startpos_opening();
  datagen::GameSettings settings;
  settings.max_depth = 1;
  settings.max_plies = 6;
  settings.skip_plies = 0;
  settings.random_plies = 0;
  settings.positions_per_game = 0;
  settings.filter_quiet = false;

  datagen::Rng first_rng(1234);
  datagen::Rng second_rng(1234);
  const datagen::GameResult first =
      datagen::play_game(start, settings, first_rng, evaluator);
  const datagen::GameResult second =
      datagen::play_game(start, settings, second_rng, evaluator);
  check(first.samples.size() == second.samples.size(),
        "seeded game sample count is deterministic");
  check(first.result == second.result, "seeded game result is deterministic");
  check(first.samples.size() == 6, "samples one position per searched ply");
  bool same = first.samples.size() == second.samples.size();
  for (std::size_t index = 0; index < first.samples.size() && same; ++index) {
    same = first.samples[index].fen == second.samples[index].fen &&
           first.samples[index].score == second.samples[index].score;
  }
  check(same, "seeded game samples are deterministic");
  for (const auto& sample : first.samples) {
    check(trioxide::fen::parse_fen(sample.fen).has_value(),
          "game sample FEN parses");
  }

  const auto mate_position =
      must_parse("6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1");
  const datagen::Opening mate_opening =
      datagen::make_fen_opening(mate_position);
  datagen::GameSettings mate_settings = settings;
  mate_settings.max_plies = 4;
  datagen::Rng mate_rng(7);
  const datagen::GameResult mate =
      datagen::play_game(mate_opening, mate_settings, mate_rng, evaluator);
  check(mate.result == 1.0, "checkmate labels the winner");
  check(mate.samples.size() == 1, "checkmate game records searching position");
  if (!mate.samples.empty()) {
    check(mate.samples[0].fen ==
              "6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1",
          "mate game sample FEN");
    check(mate.samples[0].score > 0, "white-relative winning score");
  }
  check(datagen::derive_game_seed(99, 0) !=
            datagen::derive_game_seed(99, 1),
        "game seeds differ by index");

  datagen::GameSettings interval_settings = settings;
  interval_settings.max_depth = 1;
  interval_settings.max_plies = 6;
  interval_settings.skip_plies = 0;
  interval_settings.random_plies = 0;
  interval_settings.positions_per_game = 0;
  interval_settings.filter_quiet = false;
  interval_settings.label_interval = 2;
  datagen::Rng interval_rng(1234);
  const datagen::GameResult interval_game =
      datagen::play_game(start, interval_settings, interval_rng, evaluator);
  check(interval_game.samples.size() == 3,
        "label interval samples every second ply");

  datagen::GameSettings label_settings = interval_settings;
  label_settings.label_interval = 1;
  label_settings.label_max_depth = 1;
  datagen::Rng label_rng(1234);
  const datagen::GameResult label_game =
      datagen::play_game(start, label_settings, label_rng, evaluator);
  check(label_game.samples.size() == first.samples.size(),
        "label search keeps the sample count");
  bool label_same = label_game.samples.size() == first.samples.size();
  for (std::size_t index = 0;
       index < label_game.samples.size() && label_same; ++index) {
    label_same = label_game.samples[index].fen == first.samples[index].fen &&
                 label_game.samples[index].score ==
                     first.samples[index].score;
  }
  check(label_same, "label search at the play budget matches play labels");

  datagen::GameSettings adaptive_settings = label_settings;
  adaptive_settings.label_endgame_depth = 3;
  adaptive_settings.label_endgame_pieces = 10;
  check(datagen::label_depth_for_position(adaptive_settings, 4) == 3,
        "endgame label depth applies to low-piece positions");
  check(datagen::label_depth_for_position(adaptive_settings, 10) == 3,
        "endgame label depth includes the piece threshold");
  check(datagen::label_depth_for_position(adaptive_settings, 11) == 1,
        "base label depth applies above the piece threshold");
  check(datagen::label_depth_for_position(label_settings, 4) == 1,
        "base label depth applies when adaptive labeling is off");
  datagen::GameSettings deep_label_settings = label_settings;
  deep_label_settings.label_max_depth = 3;
  datagen::Rng adaptive_low_rng(1234);
  const datagen::GameResult adaptive_low =
      datagen::play_game(mate_opening, adaptive_settings, adaptive_low_rng,
                         evaluator);
  datagen::Rng deep_low_rng(1234);
  const datagen::GameResult deep_low =
      datagen::play_game(mate_opening, deep_label_settings, deep_low_rng,
                         evaluator);
  check(adaptive_low.samples.size() == deep_low.samples.size(),
        "adaptive endgame labels keep the sample count");
  bool adaptive_same = adaptive_low.samples.size() == deep_low.samples.size();
  for (std::size_t index = 0;
       index < adaptive_low.samples.size() && adaptive_same; ++index) {
    adaptive_same =
        adaptive_low.samples[index].fen == deep_low.samples[index].fen &&
        adaptive_low.samples[index].score == deep_low.samples[index].score;
  }
  check(adaptive_same,
        "adaptive endgame labels match the configured deeper search");

  datagen::GameSettings random_move_settings = settings;
  random_move_settings.random_move_permille = 1000;
  datagen::Rng random_move_rng_a(1234);
  datagen::Rng random_move_rng_b(1234);
  const datagen::GameResult random_move_a =
      datagen::play_game(start, random_move_settings, random_move_rng_a,
                         evaluator);
  const datagen::GameResult random_move_b =
      datagen::play_game(start, random_move_settings, random_move_rng_b,
                         evaluator);
  check(random_move_a.samples.size() == second.samples.size(),
        "random move game keeps the sample count");
  bool random_move_same_seed = random_move_a.samples.size() ==
                               random_move_b.samples.size();
  for (std::size_t index = 0;
       index < random_move_a.samples.size() && random_move_same_seed;
       ++index) {
    random_move_same_seed =
        random_move_a.samples[index].fen ==
            random_move_b.samples[index].fen &&
        random_move_a.samples[index].score ==
            random_move_b.samples[index].score;
  }
  check(random_move_same_seed, "random move game is deterministic per seed");
  bool random_move_differs = false;
  for (std::size_t index = 0;
       index < random_move_a.samples.size() &&
       index < second.samples.size(); ++index) {
    if (random_move_a.samples[index].fen != second.samples[index].fen) {
      random_move_differs = true;
      break;
    }
  }
  check(random_move_differs,
        "full random move probability changes played positions");
}

void test_axcp_output(const char* argv0) {
  namespace fs = std::filesystem;
  const fs::path test_binary = fs::weakly_canonical(fs::path(argv0));
#ifdef _WIN32
  const fs::path datagen = test_binary.parent_path().parent_path() / "datagen.exe";
#else
  const fs::path datagen = test_binary.parent_path().parent_path() / "datagen";
#endif
  const auto stamp = std::chrono::system_clock::now().time_since_epoch().count();
  const fs::path dataset =
      fs::temp_directory_path() /
      ("datagen-axcp-test-" + std::to_string(stamp));
  const auto quote = [](const fs::path& path) {
    return std::string("\"") + path.string() + "\"";
  };
  const std::string command =
      quote(datagen) + " --out " + quote(dataset) +
      " --format axcp --eval handcrafted --games 2 --depth 1"
      " --skip-plies 1 --positions-per-game 2 --random-plies 1 --seed 7"
      " --workers 2";
  check(std::system(command.c_str()) == 0, "datagen axcp command succeeds");

  std::string error;
  axcp::DatasetManifest manifest;
  const fs::path manifest_path = dataset / "manifest.json";
  check(axcp::load_manifest(manifest_path.string(), manifest, error),
        "datagen axcp manifest: " + error);
  check(manifest.schema_id == axcp::kCurrentSchemaId,
        "datagen axcp schema");
  check(manifest.shards.size() == 1, "datagen axcp first shard count");
  check(manifest.positions > 0, "datagen axcp positions");
  check(manifest.models.size() == 1, "datagen axcp model count");
  if (!manifest.shards.empty()) {
    const fs::path shard_path = dataset / manifest.shards[0].file;
    axcp::ShardReader reader;
    check(reader.open(shard_path.string(), error),
          "datagen axcp shard opens: " + error);
    check(reader.record_count() == manifest.shards[0].positions,
          "datagen axcp shard record count");
  }
  axcp::Sha256Digest first_hash{};
  if (!manifest.shards.empty()) {
    check(axcp::sha256_file((dataset / manifest.shards[0].file).string(),
                            first_hash, error),
          "datagen axcp first shard hash: " + error);
  }

  check(std::system(command.c_str()) == 0,
        "datagen axcp append command succeeds");
  check(axcp::load_manifest(manifest_path.string(), manifest, error),
        "datagen axcp appended manifest: " + error);
  check(manifest.shards.size() == 2, "datagen axcp appended shard count");
  check(manifest.positions > 0, "datagen axcp appended positions");
  if (!manifest.shards.empty()) {
    axcp::Sha256Digest after_hash{};
    check(axcp::sha256_file((dataset / manifest.shards[0].file).string(),
                            after_hash, error),
          "datagen axcp first shard hash after append: " + error);
    check(after_hash == first_hash,
          "datagen axcp append leaves old shard unchanged");
  }
  std::error_code remove_error;
  fs::remove_all(dataset, remove_error);
}

}  // namespace

int main(int argc, char** argv) {
  test_quiet_filter();
  test_fen_keys_and_text();
  test_merge_and_text_roundtrip();
  test_binary_roundtrip();
  test_openings();
  test_polyglot_book(argc > 0 ? argv[0] : "datagen_test");
  test_games();
  test_axcp_output(argc > 0 ? argv[0] : "datagen_test");
  if (failures != 0) {
    std::cerr << failures << " check(s) failed\n";
    return 1;
  }
  std::cout << "datagen_test passed\n";
  return 0;
}
