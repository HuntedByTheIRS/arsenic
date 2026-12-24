#include <algorithm>
#include <array>
#include <atomic>
#include <charconv>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <deque>
#include <filesystem>
#include <iostream>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <vector>

#include "axcp/dataset_writer.hpp"
#include "axcp/model.hpp"
#include "axcp/text.hpp"
#include "datagen/format.hpp"
#include "datagen/game.hpp"
#include "datagen/openings.hpp"
#include "datagen/rng.hpp"
#include "scent/eval.hpp"
#include "scent/format.hpp"
#include "trioxide/book.hpp"
#include "trioxide/eval_file.hpp"
#include "trioxide/evaluation.hpp"
#include "trioxide/fen.hpp"
#include "trioxide/nnue.hpp"
#include "trioxide/position.hpp"
#include "trioxide/search.hpp"
#include "trioxide/types.hpp"
#include "trioxide/version.hpp"

namespace {

struct Config {
  std::string out;
  std::string format = "text";
  std::string openings;
  std::string model;
  std::string dedup = "shard";
  int frame_records = 16384;
  std::uint64_t shard_bytes = 67108864;
  std::string start_fen;
  std::string eval = "nnue";
  std::string net;
  int games = 20;
  int depth = 4;
  std::uint64_t nodes = 0;
  int label_depth = 0;
  std::uint64_t label_nodes = 0;
  int label_endgame_depth = 0;
  int label_endgame_pieces = 0;
  int label_interval = 1;
  int max_plies = 160;
  int skip_plies = 8;
  int random_plies = 8;
  int random_move_permille = 0;
  int positions_per_game = 32;
  int book_plies = 8;
  std::uint64_t seed = 20261219;
  int workers = 1;
  std::uint64_t hash_mb = 0;
  bool append = false;
  bool filter_quiet = true;
  int resign_score = 0;
  int resign_plies = 3;
  bool help = false;
  bool build_info = false;
};

void print_build_info(std::ostream& out) {
#if defined(DEBUG)
  constexpr const char* kMode = "debug";
#elif defined(NDEBUG)
  constexpr const char* kMode = "release";
#else
  constexpr const char* kMode = "unknown";
#endif
#if defined(TRIOXIDE_SANITIZERS)
  constexpr bool kSanitizers = true;
#else
  constexpr bool kSanitizers = false;
#endif
#if defined(TRIOXIDE_NATIVE)
  constexpr bool kNative = true;
#else
  constexpr bool kNative = false;
#endif
  out << "build_mode=" << kMode
      << " sanitizers=" << (kSanitizers ? 1 : 0)
      << " native=" << (kNative ? 1 : 0)
      << " version=" << trioxide::util::kVersion << '\n';
}

void print_usage(std::ostream& out) {
  out << "usage: datagen --out PATH [options]\n"
      << "\n"
      << "Play deterministic self-play games with libtrioxide's search and\n"
      << "write labeled quiet positions for NNUE training.\n"
      << "\n"
      << "Output:\n"
      << "  --out PATH              output file, or dataset directory for axcp (required)\n"
      << "  --format text|bin|axcp  text lines, binary records, or AXCP dataset (default text)\n"
      << "  --append                merge into an existing output file (axcp always appends a shard)\n"
      << "  --model FILE            AXCP model file (default axcp/models/default-v4.axcpm)\n"
      << "  --frame-records N       AXCP records per frame (default 16384)\n"
      << "  --shard-bytes N         AXCP shard target bytes (default 67108864, 0 unlimited)\n"
      << "  --dedup none|frame|shard  AXCP duplicate scope (default shard)\n"
      << "\n"
      << "Games and search:\n"
      << "  --games N               games to play (default 20)\n"
      << "  --depth N               maximum search depth (default 4)\n"
      << "  --nodes N               maximum search nodes, 0 unlimited (default 0)\n"
      << "  --label-depth N         deeper search depth for sampled labels (default 0)\n"
      << "  --label-nodes N         deeper node budget for sampled labels (default 0)\n"
      << "  --label-endgame-depth N deeper label depth for low-piece positions\n"
      << "  --label-endgame-pieces N use --label-endgame-depth at or below this\n"
      << "                          piece count (0 disables the adaptive budget)\n"
      << "  --label-interval N      sample one position every N plies (default 1)\n"
      << "  --max-plies N           stop a game after this many plies (default 160)\n"
      << "  --skip-plies N          do not sample before this ply (default 8)\n"
      << "  --random-plies N        play random legal moves for this many plies (default 8)\n"
      << "  --random-move-permille N  after the opening, play a random legal move\n"
      << "                          instead of the search best with probability N/1000\n"
      << "                          (default 0)\n"
      << "  --positions-per-game N  sample at most N positions per game, 0 all (default 32)\n"
      << "  --openings FILE         named UCI move lines, FEN lines, or a Polyglot .bin book\n"
      << "  --book-plies N          plies sampled from a Polyglot book (default 8)\n"
      << "  --start-fen FEN         starting position when no openings are loaded\n"
      << "  --seed N                base random seed (default 20261219)\n"
      << "  --workers N             parallel game workers (default 1)\n"
      << "  --hash MB               shared transposition table size in MB (default 0;\n"
      << "                          keep 0 for identical results across worker counts)\n"
      << "  --eval nnue|handcrafted evaluation source (default nnue, embedded)\n"
      << "  --net FILE              TROXNNUE network for --eval nnue (default embedded)\n"
      << "  --resign-score CP       resign after losing by this many centipawns (0 off)\n"
      << "  --resign-plies N        consecutive losing plies before resigning (default 3)\n"
      << "  --filter-quiet          skip checks, captures, and promotions (default)\n"
      << "  --no-filter-quiet       keep all searched positions\n"
      << "  --build-info            print the compiler mode and exit\n"
      << "  --help                  show this help\n"
      << "\n"
      << "Text lines are FEN | white-relative score | result. Binary files use\n"
      << "the ARSD magic, version 1, little-endian records.\n";
}

bool parse_u64(std::string_view text, std::uint64_t& value) {
  if (text.empty()) {
    return false;
  }
  std::uint64_t parsed = 0;
  const char* begin = text.data();
  const char* end = begin + text.size();
  const auto result = std::from_chars(begin, end, parsed);
  if (result.ec != std::errc{} || result.ptr != end) {
    return false;
  }
  value = parsed;
  return true;
}

bool parse_int(std::string_view text, int& value) {
  if (text.empty()) {
    return false;
  }
  int parsed = 0;
  const char* begin = text.data();
  const char* end = begin + text.size();
  const auto result = std::from_chars(begin, end, parsed);
  if (result.ec != std::errc{} || result.ptr != end) {
    return false;
  }
  value = parsed;
  return true;
}

bool parse_config(int argc, char** argv, Config& config, std::string& error) {
  for (int index = 1; index < argc; ++index) {
    std::string argument = argv[index];
    std::string inline_value;
    bool has_inline = false;
    const std::size_t equal = argument.find('=');
    if (argument.rfind("--", 0) == 0 && equal != std::string::npos) {
      inline_value = argument.substr(equal + 1);
      argument = argument.substr(0, equal);
      has_inline = true;
    }
    std::string value;
    const auto take_value = [&]() -> bool {
      if (has_inline) {
        value = inline_value;
        return true;
      }
      if (index + 1 >= argc) {
        error = argument + " requires a value";
        return false;
      }
      value = argv[++index];
      return true;
    };
    const auto reject_inline = [&]() -> bool {
      if (has_inline) {
        error = argument + " does not take a value";
        return false;
      }
      return true;
    };

    if (argument == "--help" || argument == "-h") {
      config.help = true;
      continue;
    }
    if (argument == "--build-info") {
      if (!reject_inline()) return false;
      config.build_info = true;
      continue;
    }
    if (argument == "--out") {
      if (!take_value()) return false;
      config.out = value;
    } else if (argument == "--format") {
      if (!take_value()) return false;
      config.format = value;
    } else if (argument == "--model") {
      if (!take_value()) return false;
      config.model = value;
    } else if (argument == "--frame-records") {
      if (!take_value() || !parse_int(value, config.frame_records)) {
        error = "invalid --frame-records value: " + value;
        return false;
      }
    } else if (argument == "--shard-bytes") {
      if (!take_value() || !parse_u64(value, config.shard_bytes)) {
        error = "invalid --shard-bytes value: " + value;
        return false;
      }
    } else if (argument == "--dedup") {
      if (!take_value()) return false;
      config.dedup = value;
    } else if (argument == "--games") {
      if (!take_value() || !parse_int(value, config.games)) {
        error = "invalid --games value: " + value;
        return false;
      }
    } else if (argument == "--depth") {
      if (!take_value() || !parse_int(value, config.depth)) {
        error = "invalid --depth value: " + value;
        return false;
      }
    } else if (argument == "--nodes") {
      if (!take_value() || !parse_u64(value, config.nodes)) {
        error = "invalid --nodes value: " + value;
        return false;
      }
    } else if (argument == "--label-depth") {
      if (!take_value() || !parse_int(value, config.label_depth)) {
        error = "invalid --label-depth value: " + value;
        return false;
      }
    } else if (argument == "--label-nodes") {
      if (!take_value() || !parse_u64(value, config.label_nodes)) {
        error = "invalid --label-nodes value: " + value;
        return false;
      }
    } else if (argument == "--label-endgame-depth") {
      if (!take_value() || !parse_int(value, config.label_endgame_depth)) {
        error = "invalid --label-endgame-depth value: " + value;
        return false;
      }
    } else if (argument == "--label-endgame-pieces") {
      if (!take_value() || !parse_int(value, config.label_endgame_pieces)) {
        error = "invalid --label-endgame-pieces value: " + value;
        return false;
      }
    } else if (argument == "--label-interval") {
      if (!take_value() || !parse_int(value, config.label_interval)) {
        error = "invalid --label-interval value: " + value;
        return false;
      }
    } else if (argument == "--max-plies") {
      if (!take_value() || !parse_int(value, config.max_plies)) {
        error = "invalid --max-plies value: " + value;
        return false;
      }
    } else if (argument == "--skip-plies") {
      if (!take_value() || !parse_int(value, config.skip_plies)) {
        error = "invalid --skip-plies value: " + value;
        return false;
      }
    } else if (argument == "--random-plies") {
      if (!take_value() || !parse_int(value, config.random_plies)) {
        error = "invalid --random-plies value: " + value;
        return false;
      }
    } else if (argument == "--random-move-permille") {
      if (!take_value() || !parse_int(value, config.random_move_permille)) {
        error = "invalid --random-move-permille value: " + value;
        return false;
      }
    } else if (argument == "--positions-per-game") {
      if (!take_value() || !parse_int(value, config.positions_per_game)) {
        error = "invalid --positions-per-game value: " + value;
        return false;
      }
    } else if (argument == "--openings") {
      if (!take_value()) return false;
      config.openings = value;
    } else if (argument == "--book-plies") {
      if (!take_value() || !parse_int(value, config.book_plies)) {
        error = "invalid --book-plies value: " + value;
        return false;
      }
    } else if (argument == "--start-fen") {
      if (!take_value()) return false;
      config.start_fen = value;
    } else if (argument == "--seed") {
      if (!take_value() || !parse_u64(value, config.seed)) {
        error = "invalid --seed value: " + value;
        return false;
      }
    } else if (argument == "--workers") {
      if (!take_value() || !parse_int(value, config.workers)) {
        error = "invalid --workers value: " + value;
        return false;
      }
    } else if (argument == "--hash") {
      if (!take_value() || !parse_u64(value, config.hash_mb)) {
        error = "invalid --hash value: " + value;
        return false;
      }
    } else if (argument == "--eval") {
      if (!take_value()) return false;
      config.eval = value;
    } else if (argument == "--net") {
      if (!take_value()) return false;
      config.net = value;
    } else if (argument == "--resign-score") {
      if (!take_value() || !parse_int(value, config.resign_score)) {
        error = "invalid --resign-score value: " + value;
        return false;
      }
    } else if (argument == "--resign-plies") {
      if (!take_value() || !parse_int(value, config.resign_plies)) {
        error = "invalid --resign-plies value: " + value;
        return false;
      }
    } else if (argument == "--append") {
      if (!reject_inline()) return false;
      config.append = true;
    } else if (argument == "--filter-quiet") {
      if (!reject_inline()) return false;
      config.filter_quiet = true;
    } else if (argument == "--no-filter-quiet") {
      if (!reject_inline()) return false;
      config.filter_quiet = false;
    } else {
      error = "unknown argument: " + std::string(argv[index]);
      return false;
    }
  }
  return true;
}

bool validate_config(const Config& config, std::string& error) {
  if (config.out.empty()) {
    error = "--out is required";
    return false;
  }
  if (config.format != "text" && config.format != "bin" &&
      config.format != "binary" && config.format != "axcp") {
    error = "--format must be text, bin, or axcp";
    return false;
  }
  if (config.frame_records < 1) {
    error = "--frame-records must be positive";
    return false;
  }
  if (config.dedup != "none" && config.dedup != "frame" &&
      config.dedup != "shard") {
    error = "--dedup must be none, frame, or shard";
    return false;
  }
  if (config.games < 1) {
    error = "--games must be positive";
    return false;
  }
  if (config.depth < 1) {
    error = "--depth must be positive";
    return false;
  }
  if (config.max_plies < 1) {
    error = "--max-plies must be positive";
    return false;
  }
  if (config.skip_plies < 0 || config.skip_plies > config.max_plies) {
    error = "--skip-plies must be in [0, max-plies]";
    return false;
  }
  if (config.random_plies < 0) {
    error = "--random-plies must be non-negative";
    return false;
  }
  if (config.random_move_permille < 0 || config.random_move_permille > 1000) {
    error = "--random-move-permille must be in [0, 1000]";
    return false;
  }
  if (config.positions_per_game < 0) {
    error = "--positions-per-game must be non-negative";
    return false;
  }
  if (config.book_plies < 1) {
    error = "--book-plies must be positive";
    return false;
  }
  if (config.workers < 1) {
    error = "--workers must be positive";
    return false;
  }
  if (config.resign_score < 0) {
    error = "--resign-score must be non-negative";
    return false;
  }
  if (config.resign_plies < 1) {
    error = "--resign-plies must be positive";
    return false;
  }
  if (config.eval != "nnue" && config.eval != "handcrafted") {
    error = "--eval must be nnue or handcrafted";
    return false;
  }
  if (!config.net.empty() && config.eval != "nnue") {
    error = "--net requires --eval nnue";
    return false;
  }
  if (config.label_depth < 0) {
    error = "--label-depth must be non-negative";
    return false;
  }
  if (config.label_endgame_depth < 0) {
    error = "--label-endgame-depth must be non-negative";
    return false;
  }
  if (config.label_endgame_pieces < 0 || config.label_endgame_pieces > 32) {
    error = "--label-endgame-pieces must be in [0, 32]";
    return false;
  }
  if ((config.label_endgame_depth > 0) != (config.label_endgame_pieces > 0)) {
    error = "--label-endgame-depth and --label-endgame-pieces must be set together";
    return false;
  }
  if (config.label_interval < 1) {
    error = "--label-interval must be positive";
    return false;
  }
  return true;
}

std::optional<trioxide::nnue::Network> active_network;
std::optional<scent::Network> active_scent;

// Direct-mapped evaluation cache: 64-bit key plus a 16-bit score. Scores
// outside the stored range bypass the cache, so the optimization never
// changes the returned value.
constexpr std::size_t kHandcraftedCacheSize = 1u << 17;
thread_local std::array<std::uint64_t, kHandcraftedCacheSize>
    handcrafted_cache_keys{};
thread_local std::array<std::int16_t, kHandcraftedCacheSize>
    handcrafted_cache_scores{};

trioxide::types::Score evaluate_handcrafted(
    const trioxide::position::Position& position) noexcept {
  const std::uint64_t key = position.key();
  if (key == 0) {
    return trioxide::evaluation::evaluate(position);
  }
  const std::size_t slot =
      static_cast<std::size_t>(key) & (kHandcraftedCacheSize - 1);
  if (handcrafted_cache_keys[slot] == key) {
    return handcrafted_cache_scores[slot];
  }
  const trioxide::types::Score score = trioxide::evaluation::evaluate(position);
  if (score >= -32768 && score <= 32767) {
    handcrafted_cache_keys[slot] = key;
    handcrafted_cache_scores[slot] = static_cast<std::int16_t>(score);
  }
  return score;
}

struct NnueThreadState {
  trioxide::nnue::IncrementalEvaluator evaluator;
  bool bound = false;
  scent::IncrementalEvaluator scent_evaluator;
  bool scent_bound = false;
};

thread_local NnueThreadState nnue_state;

void ensure_nnue_bound() noexcept {
  if (!nnue_state.bound && active_network.has_value()) {
    nnue_state.evaluator.bind(*active_network);
    nnue_state.bound = true;
  }
}

void ensure_scent_bound() noexcept {
  if (!nnue_state.scent_bound && active_scent.has_value()) {
    nnue_state.scent_evaluator.bind(*active_scent);
    nnue_state.scent_bound = true;
  }
}

trioxide::types::Score evaluate_nnue(
    const trioxide::position::Position& position) noexcept {
  ensure_nnue_bound();
  return nnue_state.evaluator.evaluate(*active_network, position);
}

void push_nnue(const trioxide::position::Position& position) noexcept {
  ensure_nnue_bound();
  nnue_state.evaluator.push_child(*active_network, position);
}

void pop_nnue() noexcept { nnue_state.evaluator.pop(); }

trioxide::types::Score evaluate_scent(
    const trioxide::position::Position& position) noexcept {
  ensure_scent_bound();
  return static_cast<trioxide::types::Score>(
      nnue_state.scent_evaluator.evaluate(*active_scent, position));
}

void push_scent(const trioxide::position::Position& position) noexcept {
  ensure_scent_bound();
  nnue_state.scent_evaluator.push_child(*active_scent, position);
}

void pop_scent() noexcept { nnue_state.scent_evaluator.pop(); }

}  // namespace

int main(int argc, char** argv) {
  Config config;
  std::string error;
  if (!parse_config(argc, argv, config, error)) {
    std::cerr << "datagen: " << error << '\n';
    std::cerr << "usage: datagen --out PATH [options] (try --help)\n";
    return 2;
  }
  if (config.help) {
    print_usage(std::cout);
    return 0;
  }
  if (config.build_info) {
    print_build_info(std::cout);
    return 0;
  }
  if (!validate_config(config, error)) {
    std::cerr << "datagen: " << error << '\n';
    return 2;
  }

  datagen::Opening start_opening = datagen::make_startpos_opening();
  if (!config.start_fen.empty()) {
    const auto parsed = trioxide::fen::parse_fen(config.start_fen);
    if (!parsed.has_value()) {
      std::cerr << "datagen: invalid --start-fen\n";
      return 2;
    }
    start_opening = datagen::make_fen_opening(*parsed);
  }
  std::vector<datagen::Opening> openings;
  std::optional<trioxide::book::Book> opening_book;
  if (!config.openings.empty()) {
    if (datagen::is_polyglot_book_file(config.openings)) {
      opening_book = datagen::open_polyglot_book(
          config.openings, start_opening.position, error);
      if (!opening_book.has_value()) {
        std::cerr << "datagen: " << error << '\n';
        return 2;
      }
    } else if (!datagen::load_openings_file(config.openings, openings, error)) {
      std::cerr << "datagen: " << error << '\n';
      return 2;
    }
  }

  trioxide::search::set_hash_size(static_cast<std::size_t>(config.hash_mb));

  trioxide::search::Evaluator evaluator;
  if (config.eval == "nnue") {
    bool loaded = false;
    if (config.net.empty()) {
      active_network = trioxide::nnue::load_embedded();
      loaded = active_network.has_value();
    } else if (trioxide::eval_file::detect(config.net) ==
               trioxide::eval_file::Format::Scent) {
      std::string scent_error;
      auto network = scent::load(config.net, &scent_error);
      if (network.has_value()) {
        active_scent = std::move(*network);
        loaded = true;
      } else {
        std::cerr << "datagen: could not load SCENT network " << config.net
                  << ": " << scent_error << '\n';
        return 1;
      }
    } else {
      active_network = trioxide::nnue::load(config.net);
      loaded = active_network.has_value();
    }
    if (!loaded) {
      std::cerr << "datagen: could not load "
                << (config.net.empty() ? std::string("the embedded NNUE network")
                                       : config.net)
                << "; check the network file or use --eval handcrafted\n";
      return 1;
    }
    if (active_scent.has_value()) {
      evaluator.evaluate = &evaluate_scent;
      evaluator.push = &push_scent;
      evaluator.pop = &pop_scent;
    } else {
      evaluator.evaluate = &evaluate_nnue;
      evaluator.push = &push_nnue;
      evaluator.pop = &pop_nnue;
    }
  } else {
    evaluator.evaluate = &evaluate_handcrafted;
    evaluator.push = nullptr;
    evaluator.pop = nullptr;
  }

  const bool binary =
      config.format == "bin" || config.format == "binary";
  const bool axcp_output = config.format == "axcp";
  datagen::OutcomeMap outcomes;
  if (!axcp_output && config.append && std::filesystem::exists(config.out)) {
    if (!datagen::read_outcomes_file(config.out, binary, outcomes, error)) {
      std::cerr << "datagen: " << error << '\n';
      return 1;
    }
  }

  std::unique_ptr<axcp::DatasetWriter> axcp_writer;
  if (axcp_output) {
    const std::string model_path =
        config.model.empty()
            ? axcp::default_model_path(argv[0], axcp::kCurrentSchemaId)
            : config.model;
    axcp::Model model;
    if (!axcp::load_model_file(model_path, model, error)) {
      std::cerr << "datagen: " << error << '\n';
      return 1;
    }
    axcp::DatasetWriteOptions options;
    options.frame_records = static_cast<std::uint32_t>(config.frame_records);
    options.shard_bytes = config.shard_bytes;
    if (config.dedup == "none") {
      options.dedup = axcp::DedupMode::None;
    } else if (config.dedup == "frame") {
      options.dedup = axcp::DedupMode::Frame;
    } else {
      options.dedup = axcp::DedupMode::Shard;
    }
    axcp_writer = std::make_unique<axcp::DatasetWriter>();
    if (!axcp_writer->open(config.out, model, std::move(options), error)) {
      std::cerr << "datagen: " << error << '\n';
      return 1;
    }
  }

  datagen::GameSettings settings;
  settings.max_depth = config.depth;
  settings.max_nodes = config.nodes;
  settings.label_max_depth = static_cast<trioxide::types::Depth>(config.label_depth);
  settings.label_max_nodes = config.label_nodes;
  settings.label_endgame_depth =
      static_cast<trioxide::types::Depth>(config.label_endgame_depth);
  settings.label_endgame_pieces = config.label_endgame_pieces;
  settings.label_interval = config.label_interval;
  settings.max_plies = config.max_plies;
  settings.skip_plies = config.skip_plies;
  settings.random_plies = config.random_plies;
  settings.random_move_permille = config.random_move_permille;
  settings.positions_per_game = config.positions_per_game;
  settings.filter_quiet = config.filter_quiet;
  settings.resign_score = config.resign_score;
  settings.resign_plies = config.resign_plies;

  std::atomic<int> games_done{0};
  std::mutex outcomes_mutex;
  std::uint64_t sampled_positions = 0;
  const int progress_interval =
      config.games >= 10 ? std::max(1, config.games / 10) : config.games;

  struct GameState {
    std::vector<datagen::Sample> samples;
    double result = 0.5;
    int plies = 0;
    int game_index = -1;
    std::atomic<int> pending_labels{0};
  };
  struct LabelTask {
    std::shared_ptr<GameState> state;
    std::size_t index = 0;
  };

  const bool labels_enabled =
      settings.label_max_depth > 0 || settings.label_max_nodes > 0 ||
      settings.label_endgame_depth > 0;
  std::mutex task_mutex;
  std::condition_variable task_condition;
  std::deque<LabelTask> label_tasks;
  int next_game_index = 0;
  int active_tasks = 0;
  std::map<int, std::shared_ptr<GameState>> completed_games;
  int next_write_index = 0;
  std::string write_error;

  const auto flush_game_samples = [&](const GameState& state) {
    if (!axcp_writer || !write_error.empty()) {
      return;
    }
    char result_buffer[16];
    std::snprintf(result_buffer, sizeof(result_buffer), "%.4f",
                  state.result);
    for (const datagen::Sample& sample : state.samples) {
      if (datagen::fen_key(sample.fen).empty()) {
        continue;
      }
      std::string line;
      line.reserve(sample.fen.size() + 32);
      line += sample.fen;
      line += " | ";
      line += std::to_string(sample.score);
      line += " | ";
      line += result_buffer;
      axcp::Record record;
      std::string parse_error;
      if (!axcp::parse_text_line(line, record, parse_error)) {
        write_error = "cannot encode sample: " + parse_error;
        return;
      }
      std::string add_error;
      if (!axcp_writer->add(record, add_error)) {
        write_error = add_error;
        return;
      }
      ++sampled_positions;
    }
  };

  const auto finalize_game = [&](const std::shared_ptr<GameState>& state) {
    std::lock_guard<std::mutex> lock(outcomes_mutex);
    if (axcp_output) {
      if (write_error.empty()) {
        completed_games.emplace(state->game_index, state);
        for (;;) {
          const auto current = completed_games.find(next_write_index);
          if (current == completed_games.end()) {
            break;
          }
          const std::shared_ptr<GameState> game_state = current->second;
          completed_games.erase(current);
          ++next_write_index;
          flush_game_samples(*game_state);
          if (!write_error.empty()) {
            break;
          }
        }
      }
    } else {
      for (const datagen::Sample& sample : state->samples) {
        if (datagen::fen_key(sample.fen).empty()) {
          continue;
        }
        datagen::merge_sample(outcomes, sample.fen, sample.score,
                              state->result);
        ++sampled_positions;
      }
    }
    const int completed = games_done.fetch_add(1) + 1;
    if (config.games >= 10 &&
        (completed % progress_interval == 0 || completed == config.games)) {
      if (axcp_output) {
        std::cerr << "datagen " << completed << '/' << config.games
                  << " games, " << sampled_positions << " positions\n";
      } else {
        std::cerr << "datagen " << completed << '/' << config.games
                  << " games, " << outcomes.size() << " unique positions\n";
      }
    }
  };

  const auto worker = [&]() {
    for (;;) {
      LabelTask label_task;
      bool have_label = false;
      int game_index = -1;
      {
        std::unique_lock<std::mutex> lock(task_mutex);
        task_condition.wait(lock, [&] {
          return !label_tasks.empty() || next_game_index < config.games ||
                 active_tasks == 0;
        });
        if (!label_tasks.empty()) {
          label_task = std::move(label_tasks.front());
          label_tasks.pop_front();
          have_label = true;
        } else if (next_game_index < config.games) {
          game_index = next_game_index++;
        } else {
          return;
        }
        ++active_tasks;
      }
      if (have_label) {
        datagen::label_sample(label_task.state->samples[label_task.index],
                              settings, evaluator);
        const bool finished =
            label_task.state->pending_labels.fetch_sub(
                1, std::memory_order_acq_rel) == 1;
        {
          std::lock_guard<std::mutex> lock(task_mutex);
          --active_tasks;
        }
        task_condition.notify_all();
        if (finished) {
          finalize_game(label_task.state);
        }
        continue;
      }

      datagen::Rng rng(
          datagen::derive_game_seed(config.seed,
                                    static_cast<std::uint64_t>(game_index)));
      const datagen::Opening* opening = &start_opening;
      datagen::Opening book_opening;
      if (opening_book.has_value()) {
        book_opening = datagen::sample_book_opening(
            *opening_book, start_opening, config.book_plies, rng);
        opening = &book_opening;
      } else if (!openings.empty()) {
        opening = &openings[static_cast<std::size_t>(
            rng.below(openings.size()))];
      }
      datagen::GameResult game =
          datagen::play_game_unlabeled(*opening, settings, rng, evaluator);
      auto state = std::make_shared<GameState>();
      state->samples = std::move(game.samples);
      state->result = game.result;
      state->plies = game.plies;
      state->game_index = game_index;
      const int label_count =
          labels_enabled ? static_cast<int>(state->samples.size()) : 0;
      if (label_count > 0) {
        state->pending_labels.store(label_count,
                                    std::memory_order_relaxed);
        {
          std::lock_guard<std::mutex> lock(task_mutex);
          for (int index = 0; index < label_count; ++index) {
            label_tasks.push_back(
                LabelTask{state, static_cast<std::size_t>(index)});
          }
          --active_tasks;
        }
        task_condition.notify_all();
      } else {
        {
          std::lock_guard<std::mutex> lock(task_mutex);
          --active_tasks;
        }
        task_condition.notify_all();
        finalize_game(state);
      }
    }
  };

  const int thread_count = std::min(config.workers, config.games);
  std::vector<std::thread> threads;
  threads.reserve(static_cast<std::size_t>(thread_count));
  for (int index = 0; index < thread_count; ++index) {
    threads.emplace_back(worker);
  }
  for (std::thread& thread : threads) {
    thread.join();
  }

  if (axcp_output) {
    if (!write_error.empty()) {
      std::cerr << "datagen: " << write_error << '\n';
      return 1;
    }
    if (!axcp_writer->finish(error)) {
      std::cerr << "datagen: " << error << '\n';
      return 1;
    }
    const axcp::DatasetWriteStats& stats = axcp_writer->stats();
    std::cout << "wrote " << config.out << " with "
              << axcp_writer->dataset_positions() << " positions ("
              << stats.appended_positions << " appended in "
              << stats.appended_shards << " shard(s), "
              << stats.skipped_duplicates << " duplicates skipped, "
              << stats.input_positions << " sampled from " << config.games
              << " self-play games)\n";
    return 0;
  }

  if (!datagen::write_outcomes_file(config.out, binary, outcomes, error)) {
    std::cerr << "datagen: " << error << '\n';
    return 1;
  }
  std::cout << "wrote " << config.out << " with " << outcomes.size()
            << " unique positions from " << config.games
            << " self-play games (" << sampled_positions << " sampled)\n";
  return 0;
}
