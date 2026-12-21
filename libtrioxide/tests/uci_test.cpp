#include <array>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "trioxide/book.hpp"
#include "trioxide/fen.hpp"
#include "trioxide/move.hpp"
#include "trioxide/movegen.hpp"
#include "trioxide/position.hpp"
#include "trioxide/uci.hpp"

namespace {

int failures = 0;

void check(bool cond, std::string_view what) {
  if (!cond) {
    std::cerr << "FAIL: " << what << '\n';
    ++failures;
  }
}

bool contains(std::string_view text, std::string_view needle) {
  return text.find(needle) != std::string_view::npos;
}

std::vector<std::string> bestmoves(std::string_view text) {
  std::vector<std::string> moves;
  std::istringstream stream{std::string(text)};
  std::string line;
  while (std::getline(stream, line)) {
    if (line.rfind("bestmove ", 0) == 0) {
      std::istringstream fields(line);
      std::string tag;
      std::string move;
      fields >> tag >> move;
      moves.push_back(move);
    }
  }
  return moves;
}

std::vector<std::string> pondermoves(std::string_view text) {
  std::vector<std::string> moves;
  std::istringstream stream{std::string(text)};
  std::string line;
  while (std::getline(stream, line)) {
    if (line.rfind("bestmove ", 0) == 0) {
      std::istringstream fields(line);
      std::string tag;
      std::string move;
      std::string ponder_key;
      std::string ponder_move;
      fields >> tag >> move >> ponder_key >> ponder_move;
      if (ponder_key == "ponder") {
        moves.push_back(ponder_move);
      }
    }
  }
  return moves;
}

bool has_positive_field(std::string_view text, std::string_view key) {
  const std::string needle = " " + std::string(key) + " ";
  std::istringstream stream{std::string(text)};
  std::string line;
  while (std::getline(stream, line)) {
    const auto pos = line.find(needle);
    if (pos == std::string::npos) {
      continue;
    }
    std::uint64_t value = 0;
    std::istringstream number(line.substr(pos + needle.size()));
    if (number >> value && value > 0) {
      return true;
    }
  }
  return false;
}

bool is_legal_in(const trioxide::position::Position& position,
                 std::string_view text) {
  return trioxide::uci::parse_uci_move(position, text).has_value();
}

void write_book_u64(std::ofstream& out, std::uint64_t value) {
  for (int shift = 56; shift >= 0; shift -= 8) {
    out.put(static_cast<char>((value >> shift) & 0xFFU));
  }
}

void write_book_u16(std::ofstream& out, std::uint16_t value) {
  out.put(static_cast<char>((value >> 8) & 0xFFU));
  out.put(static_cast<char>(value & 0xFFU));
}

void write_book_u32(std::ofstream& out, std::uint32_t value) {
  for (int shift = 24; shift >= 0; shift -= 8) {
    out.put(static_cast<char>((value >> shift) & 0xFFU));
  }
}

void write_single_entry_book(const std::string& path, std::uint64_t key,
                             std::uint16_t move, std::uint16_t weight) {
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  write_book_u64(out, key);
  write_book_u16(out, move);
  write_book_u16(out, weight);
  write_book_u32(out, 0);
}

std::string make_book_temp_path(std::string_view tag) {
  const auto stamp = static_cast<unsigned long long>(
      std::chrono::steady_clock::now().time_since_epoch().count());
  return (std::filesystem::temp_directory_path() /
          ("trioxide_uci_book_" + std::string(tag) + "_" +
           std::to_string(stamp) + ".bin"))
      .string();
}

}  // namespace

int main() {
  using namespace trioxide::types;
  using namespace trioxide::move;
  using namespace trioxide::position;
  using namespace trioxide::uci;

  check(move_to_uci(Move(Square::E2, Square::E4)) == "e2e4", "move_to_uci quiet");
  check(move_to_uci(Move(Square::E7, Square::E8, PieceType::Queen)) == "e7e8q",
        "move_to_uci queen promotion");
  check(move_to_uci(Move(Square::A7, Square::A8, PieceType::Knight)) == "a7a8n",
        "move_to_uci knight promotion");
  check(move_to_uci(Move(Square::H2, Square::H1, PieceType::Bishop)) == "h2h1b",
        "move_to_uci bishop promotion");
  check(move_to_uci(Move(Square::E1, Square::G1, PieceType::None,
                         MoveFlags::Castle)) == "e1g1",
        "move_to_uci castle");
  check(move_to_uci(Move::none()) == "0000", "move_to_uci none");

  const auto start = trioxide::fen::parse_fen(trioxide::fen::kStartFen);
  check(start.has_value(), "parse start");
  if (start.has_value()) {
    const auto e2e4 = parse_uci_move(*start, "e2e4");
    check(e2e4.has_value(), "parse e2e4");
    check(e2e4 == Move(Square::E2, Square::E4, PieceType::None,
                       MoveFlags::DoublePush),
          "parse e2e4 sets double push");
    check(parse_uci_move(*start, "g1f3") == Move(Square::G1, Square::F3),
          "parse g1f3");
    check(!parse_uci_move(*start, "e2e5").has_value(), "reject illegal move");
    check(!parse_uci_move(*start, "e2e4q").has_value(), "reject bogus promotion");
    check(!parse_uci_move(*start, "z2e4").has_value(), "reject bad file");
    check(!parse_uci_move(*start, "e2e").has_value(), "reject short move");
  }

  const auto promotion =
      trioxide::fen::parse_fen("1r2k3/P7/8/8/8/8/8/4K3 w - - 0 1");
  check(promotion.has_value(), "parse promotion");
  if (promotion.has_value()) {
    const auto queen = parse_uci_move(*promotion, "a7a8q");
    check(queen.has_value() && queen->promotion() == PieceType::Queen,
          "parse promotion queen");
    const auto capture = parse_uci_move(*promotion, "a7b8n");
    check(capture.has_value() && capture->is_capture() &&
              capture->promotion() == PieceType::Knight,
          "parse capture promotion knight");
    check(!parse_uci_move(*promotion, "a7a8").has_value(),
          "reject promotion without piece");
  }

  const auto castle =
      trioxide::fen::parse_fen("4k3/8/8/8/8/8/8/4K2R w K - 0 1");
  check(castle.has_value(), "parse castle");
  if (castle.has_value()) {
    const auto move = parse_uci_move(*castle, "e1g1");
    check(move.has_value() && move->is_castle(), "parse castle move");
  }

  const auto ep = trioxide::fen::parse_fen(
      "rnbqkbnr/ppp1pppp/8/8/3pP3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 3");
  check(ep.has_value(), "parse ep");
  if (ep.has_value()) {
    const auto move = parse_uci_move(*ep, "d4e3");
    check(move.has_value() && move->is_en_passant(), "parse en passant move");
  }

  std::istringstream input(
      "uci\n"
      "isready\n"
      "position startpos\n"
      "go\n"
      "position startpos moves e2e4 e7e5 g1f3\n"
      "go\n"
      "position fen 4k3/8/8/8/8/8/8/4K2R w K - 0 1 moves e1g1\n"
      "go\n"
      "position fen 7k/6Q1/6K1/8/8/8/8/8 b - - 0 1\n"
      "go\n"
      "stop\n"
      "quit\n");
  std::ostringstream output;
  run(EngineInfo{"TestEngine", "tester", "1.2.3"}, input, output);
  const std::string text = output.str();
  check(contains(text, "id name TestEngine 1.2.3"), "uci id name");
  check(contains(text, "id author tester"), "uci id author");
  check(contains(text, "option name Hash type spin default 16 min 1 max 4096"),
        "advertises Hash option");
  check(contains(text, "option name Threads type spin default 1 min 1 max 256"),
        "advertises Threads option");
  check(contains(
            text,
            "option name Move Overhead type spin default 30 min 0 max 5000"),
        "advertises Move Overhead option");
  check(contains(text, "option name Ponder type check default false"),
        "advertises Ponder option");
  check(contains(text, "option name UCI_ShowWDL type check default false"),
        "advertises UCI_ShowWDL option");
  check(contains(text, "option name OwnBook type check default false"),
        "advertises OwnBook option");
  check(contains(text, "option name BookFile type string default <empty>"),
        "advertises BookFile option");
  check(!contains(text, " wdl "), "wdl is hidden by default");
  check(contains(text, "uciok"), "uciok reply");
  check(contains(text, "readyok"), "readyok reply");

  const std::vector<std::string> replies = bestmoves(text);
  check(replies.size() == 4, "four bestmove replies");
  if (replies.size() == 4) {
    check(start.has_value() && is_legal_in(*start, replies[0]),
          "start bestmove is legal");
    Position after_moves = *start;
    for (const std::string_view move_text :
         {"e2e4", "e7e5", "g1f3"}) {
      const auto move = parse_uci_move(after_moves, move_text);
      check(move.has_value(), "setup move parsed");
      if (move.has_value()) {
        after_moves.apply_move(*move);
      }
    }
    check(is_legal_in(after_moves, replies[1]), "after moves bestmove is legal");
    Position castled = *castle;
    castled.apply_move(Move(Square::E1, Square::G1, PieceType::None,
                            MoveFlags::Castle));
    check(is_legal_in(castled, replies[2]), "castled position bestmove is legal");
    check(replies[3] == "0000", "checkmate gives 0000");
  }

  const auto ponders = pondermoves(text);
  check(ponders.size() == 3, "legal positions include a ponder move");
  if (ponders.size() == 3 && replies.size() == 4 && start.has_value()) {
    Position after_best = *start;
    const auto best = parse_uci_move(*start, replies[0]);
    check(best.has_value(), "bestmove parsed for ponder check");
    if (best.has_value()) {
      after_best.apply_move(*best);
      check(is_legal_in(after_best, ponders[0]),
            "ponder move is legal after bestmove");
    }
  }

  std::istringstream search_script(
      "position fen 6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1\n"
      "go depth 2\n"
      "position startpos\n"
      "go nodes 50\n"
      "quit\n");
  std::ostringstream search_output;
  run(EngineInfo{"TestEngine", "tester", "1.2.3"}, search_script, search_output);
  const std::string search_text = search_output.str();
  check(contains(search_text, "info depth 1 score mate 1"), "reports mate info");
  check(contains(search_text, " nps "), "info includes nps");
  check(contains(search_text, " seldepth "), "info includes seldepth");
  check(contains(search_text, " hashfull "), "info includes hashfull");
  check(contains(search_text, " pv "), "info includes pv");
  check(has_positive_field(search_text, "nps"), "reported nps is positive");
  check(contains(search_text, "bestmove a1a8"), "prints mating bestmove");
  const auto limited_moves = bestmoves(search_text);
  check(limited_moves.size() == 2 && start.has_value() &&
            is_legal_in(*start, limited_moves[1]),
        "go nodes returns a legal bestmove");

  std::istringstream time_script(
      "position startpos\n"
      "go movetime 20\n"
      "go wtime 1000 btime 1000 winc 10 binc 10 movestogo 10\n"
      "go depth 1 wtime 1000 btime 1000\n"
      "quit\n");
  std::ostringstream time_output;
  run(EngineInfo{"TestEngine", "tester", "1.2.3"}, time_script, time_output);
  const std::string time_text = time_output.str();
  check(contains(time_text, "info depth"), "timed go reports search info");
  const auto time_moves = bestmoves(time_text);
  check(time_moves.size() == 3, "three timed bestmove replies");
  for (const std::string& move : time_moves) {
    check(start.has_value() && is_legal_in(*start, move),
          "timed bestmove is legal");
  }

  std::istringstream recovery(
      "position fen 7k/6Q1/6K1/8/8/8/8/8 b - - 0 1\n"
      "position startpos moves e2e5\n"
      "go\n"
      "quit\n");
  std::ostringstream recovery_output;
  run(EngineInfo{"TestEngine", "tester", "1.2.3"}, recovery, recovery_output);
  const auto recovery_moves = bestmoves(recovery_output.str());
  check(recovery_moves.size() == 1 && recovery_moves[0] == "0000",
        "malformed position command keeps previous position");

  std::istringstream newgame(
      "position fen 7k/6Q1/6K1/8/8/8/8/8 b - - 0 1\n"
      "ucinewgame\n"
      "go\n"
      "quit\n");
  std::ostringstream newgame_output;
  run(EngineInfo{"TestEngine", "tester", "1.2.3"}, newgame, newgame_output);
  const auto newgame_moves = bestmoves(newgame_output.str());
  check(newgame_moves.size() == 1 && start.has_value() &&
            is_legal_in(*start, newgame_moves[0]),
        "ucinewgame resets to start position");

  std::istringstream infinite_script(
      "position startpos\n"
      "go infinite\n"
      "isready\n"
      "stop\n"
      "quit\n");
  std::ostringstream infinite_output;
  run(EngineInfo{"TestEngine", "tester", "1.2.3"}, infinite_script,
      infinite_output);
  const std::string infinite_text = infinite_output.str();
  check(contains(infinite_text, "readyok"),
        "isready replies while infinite search runs");
  const auto infinite_moves = bestmoves(infinite_text);
  check(infinite_moves.size() == 1 && start.has_value() &&
            is_legal_in(*start, infinite_moves[0]),
        "go infinite stops with a legal bestmove");

  std::istringstream ponder_script(
      "position startpos\n"
      "go ponder\n"
      "isready\n"
      "ponderhit\n"
      "quit\n");
  std::ostringstream ponder_output;
  run(EngineInfo{"TestEngine", "tester", "1.2.3"}, ponder_script,
      ponder_output);
  const std::string ponder_text = ponder_output.str();
  check(contains(ponder_text, "readyok"),
        "isready replies while pondering");
  const auto ready_pos = ponder_text.find("readyok");
  const auto best_pos = ponder_text.find("bestmove ");
  check(ready_pos != std::string::npos && best_pos != std::string::npos &&
            ready_pos < best_pos,
        "ponder search waits for ponderhit before bestmove");
  const auto ponder_moves = bestmoves(ponder_text);
  check(ponder_moves.size() == 1 && start.has_value() &&
            is_legal_in(*start, ponder_moves[0]),
        "go ponder followed by ponderhit returns a legal bestmove");

  std::istringstream ponder_stop(
      "position startpos\n"
      "go ponder\n"
      "stop\n"
      "quit\n");
  std::ostringstream ponder_stop_output;
  run(EngineInfo{"TestEngine", "tester", "1.2.3"}, ponder_stop,
      ponder_stop_output);
  const auto ponder_stop_moves = bestmoves(ponder_stop_output.str());
  check(ponder_stop_moves.size() == 1 && start.has_value() &&
            is_legal_in(*start, ponder_stop_moves[0]),
        "stop ends pondering with a legal bestmove");

  std::istringstream wdl_script(
      "uci\n"
      "setoption name UCI_ShowWDL value true\n"
      "position fen 6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1\n"
      "go depth 1\n"
      "position startpos\n"
      "setoption name uci_showwdl value false\n"
      "position startpos\n"
      "go depth 1\n"
      "position startpos\n"
      "quit\n");
  std::ostringstream wdl_output;
  run(EngineInfo{"TestEngine", "tester", "1.2.3"}, wdl_script, wdl_output);
  const std::string wdl_text = wdl_output.str();
  const auto wdl_pos = wdl_text.find(" wdl ");
  check(wdl_pos != std::string::npos, "UCI_ShowWDL adds wdl to info lines");
  if (wdl_pos != std::string::npos) {
    const std::string_view tail =
        std::string_view(wdl_text).substr(wdl_pos + 5);
    check(tail.rfind("1000 0 0 ", 0) == 0,
          "winning mate reports certain win in wdl");
  }
  const auto second_info = wdl_text.rfind("info depth 1");
  check(second_info != std::string::npos &&
            wdl_text.find(" wdl ", second_info) == std::string::npos,
        "turning UCI_ShowWDL off hides wdl again");

  std::istringstream perft_script(
      "position startpos\n"
      "go perft 2\n"
      "quit\n");
  std::ostringstream perft_output;
  run(EngineInfo{"TestEngine", "tester", "1.2.3"}, perft_script, perft_output);
  const std::string perft_text = perft_output.str();
  check(contains(perft_text, "e2e4: 20"), "perft prints divide counts");
  check(contains(perft_text, "nodes 400"), "perft prints total nodes");
  check(!contains(perft_text, "bestmove"), "perft does not start a search");

  std::istringstream perft_bad_script(
      "position startpos\n"
      "go perft\n"
      "go perft x\n"
      "go perft -1\n"
      "quit\n");
  std::ostringstream perft_bad_output;
  run(EngineInfo{"TestEngine", "tester", "1.2.3"}, perft_bad_script,
      perft_bad_output);
  check(contains(perft_bad_output.str(), "info string invalid perft depth"),
        "invalid perft depth is reported");

  std::istringstream debug_script(
      "position startpos\n"
      "d\n"
      "quit\n");
  std::ostringstream debug_output;
  run(EngineInfo{"TestEngine", "tester", "1.2.3"}, debug_script, debug_output);
  check(contains(debug_output.str(),
                 "info string fen "
                 "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"),
        "d prints position fen");

  std::istringstream options_script(
      "uci\n"
      "setoption name Hash value 64\n"
      "setoption name Move Overhead value 100\n"
      "setoption name Ponder value true\n"
      "setoption name hash value 32\n"
      "setoption name Unknown value 1\n"
      "setoption name Hash value abc\n"
      "setoption\n"
      "boguscommand\n"
      "ucinewgame\n"
      "position startpos\n"
      "go depth 1\n"
      "quit\n");
  std::ostringstream options_output;
  run(EngineInfo{"TestEngine", "tester", "1.2.3"}, options_script,
      options_output);
  const std::string options_text = options_output.str();
  check(contains(options_text, "option name Hash type spin default 16 min 1 max 4096"),
        "options script advertises Hash");
  check(contains(options_text, "option name Move Overhead type spin default 30 min 0 max 5000"),
        "options script advertises Move Overhead");
  const auto options_moves = bestmoves(options_text);
  check(options_moves.size() == 1 && start.has_value() &&
            is_legal_in(*start, options_moves[0]),
        "malformed setoption and unknown commands are ignored safely");

  std::istringstream threads_script(
      "uci\n"
      "setoption name Threads value 4\n"
      "position startpos\n"
      "go depth 2\n"
      "setoption name Threads value 0\n"
      "setoption name Threads value 999\n"
      "setoption name threads value 2\n"
      "go depth 2\n"
      "quit\n");
  std::ostringstream threads_output;
  run(EngineInfo{"TestEngine", "tester", "1.2.3"}, threads_script,
      threads_output);
  const std::string threads_text = threads_output.str();
  check(contains(threads_text,
                 "option name Threads type spin default 1 min 1 max 256"),
        "threads script advertises Threads");
  const auto threads_moves = bestmoves(threads_text);
  check(threads_moves.size() == 2 && start.has_value() &&
            is_legal_in(*start, threads_moves[0]) &&
            is_legal_in(*start, threads_moves[1]),
        "threads option accepts valid values and ignores invalid ones");

  std::istringstream mate_script(
      "position fen 6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1\n"
      "go mate 1\n"
      "position fen 8/8/8/8/3Q4/k7/8/1K6 w - - 0 1\n"
      "go mate 2\n"
      "position startpos\n"
      "quit\n");
  std::ostringstream mate_output;
  run(EngineInfo{"TestEngine", "tester", "1.2.3"}, mate_script, mate_output);
  const std::string mate_text = mate_output.str();
  check(contains(mate_text, "info depth 1 score mate 1"),
        "go mate 1 finds mate in one");
  check(contains(mate_text, "bestmove a1a8"),
        "go mate 1 returns the mating move");
  check(contains(mate_text, "info depth 3 score mate 2"),
        "go mate 2 finds mate in two at depth three");
  const auto mate_moves = bestmoves(mate_text);
  const auto mate2_position =
      trioxide::fen::parse_fen("8/8/8/8/3Q4/k7/8/1K6 w - - 0 1");
  check(mate_moves.size() == 2 && mate2_position.has_value() &&
            is_legal_in(*mate2_position, mate_moves[1]),
        "go mate 2 returns a legal move");

  std::istringstream searchmoves_script(
      "position startpos\n"
      "go depth 1 searchmoves e2e4\n"
      "go depth 1 searchmoves e2e4 z9z9\n"
      "go depth 1 searchmoves notamove\n"
      "quit\n");
  std::ostringstream searchmoves_output;
  run(EngineInfo{"TestEngine", "tester", "1.2.3"}, searchmoves_script,
      searchmoves_output);
  const auto searchmoves_replies = bestmoves(searchmoves_output.str());
  check(searchmoves_replies.size() == 3, "searchmoves returns bestmoves");
  if (searchmoves_replies.size() == 3 && start.has_value()) {
    check(searchmoves_replies[0] == "e2e4" &&
              searchmoves_replies[1] == "e2e4",
          "searchmoves restricts the root choices");
    check(is_legal_in(*start, searchmoves_replies[2]),
          "invalid searchmoves falls back to a legal search");
  }

  std::istringstream ratsbane_options(
      "uci\n"
      "quit\n");
  std::ostringstream ratsbane_options_output;
  trioxide::uci::EngineInfo fast{"TestEngine", "tester", "1.2.3"};
  fast.time_values.move_overhead_ms = 10;
  run(fast, ratsbane_options, ratsbane_options_output);
  check(contains(ratsbane_options_output.str(),
                 "option name Move Overhead type spin default 10 min 0 max 5000"),
        "engine time values set the advertised overhead default");

  std::istringstream bench_script(
      "bench 2\n"
      "bench x\n"
      "bench 0\n"
      "position startpos\n"
      "go depth 1\n"
      "position startpos\n"
      "quit\n");
  std::ostringstream bench_output;
  run(EngineInfo{"TestEngine", "tester", "1.2.3"}, bench_script, bench_output);
  const std::string bench_text = bench_output.str();
  check(contains(bench_text, "info string bench 1/12"),
        "bench prints per-position lines");
  check(contains(bench_text, "info string bench 12/12"),
        "bench covers the full position list");
  check(contains(bench_text,
                 "info string bench summary positions 12 depth 2 nodes "),
        "bench prints a compact summary");
  check(contains(bench_text, " time_ms ") && contains(bench_text, " nps "),
        "bench summary includes timing and nps");
  check(contains(bench_text, "info string invalid bench depth"),
        "invalid bench depth is reported");
  const auto bench_moves = bestmoves(bench_text);
  check(bench_moves.size() == 1 && start.has_value() &&
            is_legal_in(*start, bench_moves[0]),
        "bench does not emit bestmove and later searches still work");

  std::istringstream bench_stop_script(
      "position startpos\n"
      "go infinite\n"
      "bench 1\n"
      "go depth 1\n"
      "position startpos\n"
      "quit\n");
  std::ostringstream bench_stop_output;
  run(EngineInfo{"TestEngine", "tester", "1.2.3"}, bench_stop_script,
      bench_stop_output);
  const std::string bench_stop_text = bench_stop_output.str();
  const auto bench_stop_moves = bestmoves(bench_stop_text);
  check(contains(bench_stop_text, "info string bench summary positions 12 depth 1"),
        "bench runs after stopping an active search");
  check(bench_stop_moves.size() == 2 && start.has_value() &&
            is_legal_in(*start, bench_stop_moves[0]) &&
            is_legal_in(*start, bench_stop_moves[1]),
        "bench leaves the uci search loop usable");

  std::istringstream benchstats_script(
      "benchstats 1\n"
      "benchstats x\n"
      "benchstats 0\n"
      "quit\n");
  std::ostringstream benchstats_output;
  run(EngineInfo{"TestEngine", "tester", "1.2.3"}, benchstats_script,
      benchstats_output);
  const std::string benchstats_text = benchstats_output.str();
  check(contains(benchstats_text, "info string benchstats 1/12"),
        "benchstats prints per-position lines");
  check(contains(benchstats_text, "info string benchstats 12/12"),
        "benchstats covers the full position list");
  check(contains(benchstats_text,
                 "info string benchstats summary positions 12 depth 1 nodes "),
        "benchstats prints a summary");
  check(contains(benchstats_text, " quiescence_nodes ") &&
            contains(benchstats_text, " tt_probes ") &&
            contains(benchstats_text, " tt_hits ") &&
            contains(benchstats_text, " tt_cutoffs ") &&
            contains(benchstats_text, " cutoffs ") &&
            contains(benchstats_text, " first_move_cutoffs ") &&
            contains(benchstats_text, " null_move_attempts ") &&
            contains(benchstats_text, " null_move_successes ") &&
            contains(benchstats_text, " reverse_futility_attempts ") &&
            contains(benchstats_text, " reverse_futility_successes ") &&
            contains(benchstats_text, " probcut_attempts ") &&
            contains(benchstats_text, " probcut_successes ") &&
            contains(benchstats_text, " late_move_pruning_attempts ") &&
            contains(benchstats_text, " late_move_pruning_successes "),
        "benchstats output includes all search counters");
  check(contains(benchstats_text, "info string invalid benchstats depth"),
        "invalid benchstats depth is reported");
  std::size_t benchstats_lines = 0;
  for (std::size_t pos = benchstats_text.find("info string benchstats ");
       pos != std::string::npos;
       pos = benchstats_text.find("info string benchstats ", pos + 1)) {
    ++benchstats_lines;
  }
  check(benchstats_lines == 13,
        "benchstats prints twelve positions and one summary");
  check(bestmoves(benchstats_text).empty(),
        "benchstats does not emit bestmove");

  std::istringstream whitespace_script(
      "\r\n"
      "   uci   \r\n"
      "\tisready\r\n"
      "position   startpos  moves  e2e4\r\n"
      "go    depth   1\r\n"
      "position startpos\r\n"
      "   \r\n"
      "bogus   command\r\n"
      "quit\r\n");
  std::ostringstream whitespace_output;
  run(EngineInfo{"TestEngine", "tester", "1.2.3"}, whitespace_script,
      whitespace_output);
  const std::string whitespace_text = whitespace_output.str();
  check(contains(whitespace_text, "uciok"),
        "uci parses with surrounding whitespace");
  check(contains(whitespace_text, "readyok"),
        "isready parses with tabs and CRLF");
  const auto whitespace_moves = bestmoves(whitespace_text);
  check(whitespace_moves.size() == 1 && start.has_value(),
        "whitespace script returns one bestmove");
  if (whitespace_moves.size() == 1 && start.has_value()) {
    Position after_e4 = *start;
    const auto e4 = parse_uci_move(after_e4, "e2e4");
    check(e4.has_value(), "whitespace position move parses");
    if (e4.has_value()) {
      after_e4.apply_move(*e4);
    }
    check(is_legal_in(after_e4, whitespace_moves[0]),
          "command tokens ignore extra whitespace");
  }

  std::istringstream default_go_script(
      "position startpos\n"
      "go\n"
      "position startpos\n"
      "quit\n");
  std::ostringstream default_go_output;
  run(EngineInfo{"TestEngine", "tester", "1.2.3"}, default_go_script,
      default_go_output);
  const std::string default_go_text = default_go_output.str();
  check(contains(default_go_text, "info depth 4"),
        "go with no arguments defaults to depth four");
  const auto default_go_moves = bestmoves(default_go_text);
  check(default_go_moves.size() == 1 && start.has_value() &&
            is_legal_in(*start, default_go_moves[0]),
        "default go returns a legal bestmove");

  std::istringstream mate_edge_script(
      "position fen 6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1\n"
      "go mate\n"
      "position startpos\n"
      "position fen 6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1\n"
      "go mate 0\n"
      "position startpos\n"
      "position fen 6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1\n"
      "go mate x\n"
      "position startpos\n"
      "position fen 6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1\n"
      "go mate 99999999999999999999\n"
      "position startpos\n"
      "quit\n");
  std::ostringstream mate_edge_output;
  run(EngineInfo{"TestEngine", "tester", "1.2.3"}, mate_edge_script,
      mate_edge_output);
  const std::string mate_edge_text = mate_edge_output.str();
  const auto mate_edge_moves = bestmoves(mate_edge_text);
  check(mate_edge_moves.size() == 4,
        "invalid go mate values fall back to a default search");
  for (const std::string& move : mate_edge_moves) {
    check(move == "a1a8", "invalid go mate fallback finds mate in one");
  }

  std::istringstream repeat_script(
      "position startpos\n"
      "stop\n"
      "go infinite\n"
      "stop\n"
      "stop\n"
      "go depth 1\n"
      "position startpos\n"
      "go infinite\n"
      "go depth 1\n"
      "position startpos\n"
      "ucinewgame\n"
      "go infinite\n"
      "ucinewgame\n"
      "isready\n"
      "quit\n");
  std::ostringstream repeat_output;
  run(EngineInfo{"TestEngine", "tester", "1.2.3"}, repeat_script,
      repeat_output);
  const std::string repeat_text = repeat_output.str();
  check(contains(repeat_text, "readyok"),
        "isready replies after stopping active searches");
  const auto repeat_moves = bestmoves(repeat_text);
  check(repeat_moves.size() == 5,
        "repeated go and stop calls each end with one bestmove");
  for (const std::string& move : repeat_moves) {
    check(start.has_value() && is_legal_in(*start, move),
          "repeated go and stop moves are legal");
  }

  std::istringstream hash_search_script(
      "position startpos\n"
      "setoption name Hash value 32\n"
      "go infinite\n"
      "setoption name Hash value 64\n"
      "isready\n"
      "go depth 1\n"
      "position startpos\n"
      "quit\n");
  std::ostringstream hash_search_output;
  run(EngineInfo{"TestEngine", "tester", "1.2.3"}, hash_search_script,
      hash_search_output);
  const std::string hash_search_text = hash_search_output.str();
  check(contains(hash_search_text, "readyok"),
        "hash change during search completes without blocking");
  const auto hash_search_moves = bestmoves(hash_search_text);
  check(hash_search_moves.size() == 2 &&
            start.has_value() &&
            is_legal_in(*start, hash_search_moves[0]) &&
            is_legal_in(*start, hash_search_moves[1]),
        "hash change during search leaves the engine usable");

  std::istringstream eof_script(
      "position startpos\n"
      "go infinite\n");
  std::ostringstream eof_output;
  run(EngineInfo{"TestEngine", "tester", "1.2.3"}, eof_script, eof_output);
  const auto eof_moves = bestmoves(eof_output.str());
  check(eof_moves.size() == 1 && start.has_value() &&
            is_legal_in(*start, eof_moves[0]),
        "eof stops an active search");

  const std::string book_path = make_book_temp_path("hit");
  const std::string illegal_book_path = make_book_temp_path("illegal");
  const auto after_e4 = trioxide::fen::parse_fen(
      "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1");
  if (start.has_value()) {
    write_single_entry_book(
        book_path, trioxide::book::polyglot_key(*start),
        trioxide::book::encode_move(Move(Square::E2, Square::E4,
                                         PieceType::None,
                                         MoveFlags::DoublePush)),
        1);
    write_single_entry_book(
        illegal_book_path, trioxide::book::polyglot_key(*start),
        static_cast<std::uint16_t>(
            static_cast<unsigned>(Square::E5) |
            (static_cast<unsigned>(Square::E2) << 6)),
        1);
  }

  std::istringstream book_script(
      std::string("uci\n"
                  "setoption name OwnBook value true\n"
                  "setoption name BookFile value ") +
      book_path +
      "\n"
      "position startpos\n"
      "go depth 1\n"
      "quit\n");
  std::ostringstream book_output;
  run(EngineInfo{"TestEngine", "tester", "1.2.3"}, book_script, book_output);
  const std::string book_text = book_output.str();
  check(contains(book_text, "info string book move e2e4"),
        "OwnBook reports the book move");
  check(!contains(book_text, "info depth"),
        "OwnBook skips the search on a hit");
  const auto book_moves = bestmoves(book_text);
  check(book_moves.size() == 1 && book_moves[0] == "e2e4",
        "OwnBook returns the book bestmove");
  const auto book_ponders = pondermoves(book_text);
  check(book_ponders.size() == 1 && after_e4.has_value() &&
            is_legal_in(*after_e4, book_ponders[0]),
        "OwnBook includes a legal ponder reply");

  std::istringstream book_miss_script(
      std::string("setoption name OwnBook value true\n"
                  "setoption name BookFile value ") +
      book_path +
      "\n"
      "position startpos moves e2e4\n"
      "go depth 1\n"
      "position startpos\n"
      "quit\n");
  std::ostringstream book_miss_output;
  run(EngineInfo{"TestEngine", "tester", "1.2.3"}, book_miss_script,
      book_miss_output);
  const std::string book_miss_text = book_miss_output.str();
  check(!contains(book_miss_text, "info string book move"),
        "OwnBook miss does not report a book move");
  check(contains(book_miss_text, "info depth"),
        "OwnBook miss falls back to search");
  const auto book_miss_moves = bestmoves(book_miss_text);
  check(book_miss_moves.size() == 1 && after_e4.has_value() &&
            is_legal_in(*after_e4, book_miss_moves[0]),
        "OwnBook miss returns a search bestmove");

  std::istringstream book_default_script(
      std::string("setoption name BookFile value ") +
      book_path +
      "\n"
      "position startpos\n"
      "go depth 1\n"
      "position startpos\n"
      "quit\n");
  std::ostringstream book_default_output;
  run(EngineInfo{"TestEngine", "tester", "1.2.3"}, book_default_script,
      book_default_output);
  const std::string book_default_text = book_default_output.str();
  check(!contains(book_default_text, "info string book move"),
        "OwnBook is disabled by default");
  check(contains(book_default_text, "info depth"),
        "disabled OwnBook falls back to search");

  std::istringstream book_illegal_script(
      std::string("setoption name OwnBook value true\n"
                  "setoption name BookFile value ") +
      illegal_book_path +
      "\n"
      "position startpos\n"
      "go depth 1\n"
      "position startpos\n"
      "quit\n");
  std::ostringstream book_illegal_output;
  run(EngineInfo{"TestEngine", "tester", "1.2.3"}, book_illegal_script,
      book_illegal_output);
  const std::string book_illegal_text = book_illegal_output.str();
  check(!contains(book_illegal_text, "info string book move"),
        "illegal book move is ignored");
  check(contains(book_illegal_text, "info depth"),
        "illegal book move falls back to search");
  const auto book_illegal_moves = bestmoves(book_illegal_text);
  check(book_illegal_moves.size() == 1 && start.has_value() &&
            is_legal_in(*start, book_illegal_moves[0]),
        "illegal book move returns a legal search bestmove");

  std::istringstream book_toggle_script(
      std::string("setoption name OwnBook value true\n"
                  "setoption name BookFile value ") +
      book_path +
      "\n"
      "setoption name OwnBook value false\n"
      "position startpos\n"
      "go depth 1\n"
      "position startpos\n"
      "setoption name OwnBook value true\n"
      "setoption name BookFile value <empty>\n"
      "go depth 1\n"
      "position startpos\n"
      "quit\n");
  std::ostringstream book_toggle_output;
  run(EngineInfo{"TestEngine", "tester", "1.2.3"}, book_toggle_script,
      book_toggle_output);
  const std::string book_toggle_text = book_toggle_output.str();
  check(!contains(book_toggle_text, "info string book move"),
        "OwnBook off and cleared BookFile skip book lookup");
  const auto book_toggle_moves = bestmoves(book_toggle_text);
  check(book_toggle_moves.size() == 2 && start.has_value() &&
            is_legal_in(*start, book_toggle_moves[0]) &&
            is_legal_in(*start, book_toggle_moves[1]),
        "OwnBook toggles leave the engine usable");

  std::filesystem::remove(book_path);
  std::filesystem::remove(illegal_book_path);

  {
    static constexpr std::array<trioxide::uci::SpinOption, 1> options{{
        {"Test Scale", 10, 0, 20},
    }};
    int seen_value = -1;
    const EngineInfo extra{
        "ExtraEngine",
        "tester",
        "1.0",
        {},
        options,
        [&seen_value](std::string_view name, int value) {
          if (name == "Test Scale") {
            seen_value = value;
          }
        }};
    std::istringstream extra_input(
        "uci\n"
        "setoption name Test Scale value 15\n"
        "setoption name Test Scale value 99\n"
        "isready\n"
        "quit\n");
    std::ostringstream extra_output;
    run(extra, extra_input, extra_output);
    const std::string extra_text = extra_output.str();
    check(contains(extra_text,
                   "option name Test Scale type spin default 10 min 0 max 20"),
          "advertises extra spin option");
    check(seen_value == 15, "extra spin option calls handler with valid value");
  }

  {
    static constexpr std::array<StringOption, 2> options{{
        {"EvalFile", "<empty>"},
        {"Model Path", "none"},
    }};
    std::vector<std::string> seen_names;
    std::vector<std::string> seen_values;
    EngineInfo info{"ExtraEngine", "tester", "1.0"};
    info.string_options = options;
    info.on_string_option = [&seen_names, &seen_values](
                                std::string_view name,
                                std::string_view value) {
      seen_names.emplace_back(name);
      seen_values.emplace_back(value);
    };
    std::istringstream string_input(
        "uci\n"
        "setoption name EvalFile value weights/model.nnue\n"
        "setoption name Model Path value a b c\n"
        "quit\n");
    std::ostringstream string_output;
    run(info, string_input, string_output);
    const std::string string_text = string_output.str();
    check(contains(string_text,
                   "option name EvalFile type string default <empty>"),
          "advertises string option");
    check(contains(string_text,
                   "option name Model Path type string default none"),
          "advertises string option with spaces");
    check(seen_names.size() == 2 && seen_values.size() == 2 &&
              seen_names[0] == "EvalFile" &&
              seen_values[0] == "weights/model.nnue" &&
              seen_names[1] == "Model Path" &&
              seen_values[1] == "a b c",
          "string option handler receives names and full values");
  }

  if (failures != 0) {
    std::cerr << failures << " check(s) failed\n";
    return 1;
  }
  std::cout << "uci_test passed\n";
  return 0;
}
