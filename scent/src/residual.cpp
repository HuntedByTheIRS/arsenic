#include "scent/residual.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <map>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "scent/eval.hpp"
#include "trioxide/attack.hpp"
#include "trioxide/bitboard.hpp"
#include "trioxide/fen.hpp"
#include "trioxide/position.hpp"
#include "trioxide/types.hpp"

namespace scent {

namespace {

using trioxide::types::Color;
using trioxide::types::Piece;
using trioxide::types::PieceType;
using trioxide::types::Square;

std::string trim(std::string_view text) {
  std::size_t begin = 0;
  while (begin < text.size() &&
         (text[begin] == ' ' || text[begin] == '\t' ||
          text[begin] == '\r' || text[begin] == '\n')) {
    ++begin;
  }
  std::size_t end = text.size();
  while (end > begin &&
         (text[end - 1] == ' ' || text[end - 1] == '\t' ||
          text[end - 1] == '\r' || text[end - 1] == '\n')) {
    --end;
  }
  return std::string(text.substr(begin, end - begin));
}

int position_material_balance(const trioxide::position::Position& position) {
  constexpr std::array<int, 6> values = {100, 320, 330, 500, 900, 0};
  int balance = 0;
  for (int index = 0; index < 64; ++index) {
    const Piece piece =
        position.piece_on(static_cast<Square>(index));
    if (piece == Piece::None) {
      continue;
    }
    const int value =
        values[static_cast<std::size_t>(trioxide::types::type_of(piece))];
    balance +=
        trioxide::types::color_of(piece) == Color::White ? value : -value;
  }
  return balance;
}

int phase_score(const trioxide::position::Position& position) {
  const int knights = trioxide::bitboard::popcount(
      position.pieces(Color::White, PieceType::Knight) |
      position.pieces(Color::Black, PieceType::Knight));
  const int bishops = trioxide::bitboard::popcount(
      position.pieces(Color::White, PieceType::Bishop) |
      position.pieces(Color::Black, PieceType::Bishop));
  const int rooks = trioxide::bitboard::popcount(
      position.pieces(Color::White, PieceType::Rook) |
      position.pieces(Color::Black, PieceType::Rook));
  const int queens = trioxide::bitboard::popcount(
      position.pieces(Color::White, PieceType::Queen) |
      position.pieces(Color::Black, PieceType::Queen));
  return knights + bishops + 2 * rooks + 4 * queens;
}

std::string phase_name(int phase) {
  if (phase <= 4) {
    return "endgame";
  }
  if (phase <= 10) {
    return "middlegame";
  }
  return "opening";
}

std::string piece_count_bucket(int pieces) {
  if (pieces <= 8) {
    return "0-8";
  }
  if (pieces <= 16) {
    return "9-16";
  }
  if (pieces <= 24) {
    return "17-24";
  }
  return "25-32";
}

std::string castling_name(std::uint8_t rights) {
  const bool white = (rights & 0x03u) != 0;
  const bool black = (rights & 0x0Cu) != 0;
  if (white && black) {
    return "both";
  }
  if (white) {
    return "white";
  }
  if (black) {
    return "black";
  }
  return "none";
}

bool has_doubled_pawns(const trioxide::position::Position& position,
                       Color color) {
  const auto pawns = position.pieces(color, PieceType::Pawn);
  for (int file = 0; file < 8; ++file) {
    const auto mask = trioxide::bitboard::file_bb(file);
    if (trioxide::bitboard::popcount(pawns & mask) > 1) {
      return true;
    }
  }
  return false;
}

bool has_isolated_pawns(const trioxide::position::Position& position,
                        Color color) {
  const auto pawns = position.pieces(color, PieceType::Pawn);
  for (int square = 0; square < 64; ++square) {
    if ((pawns & (1ULL << square)) == 0) {
      continue;
    }
    const int file = trioxide::types::file_of(static_cast<Square>(square));
    auto adjacent = 0ULL;
    if (file > 0) {
      adjacent |= trioxide::bitboard::file_bb(file - 1);
    }
    if (file < 7) {
      adjacent |= trioxide::bitboard::file_bb(file + 1);
    }
    if ((pawns & adjacent) == 0) {
      return true;
    }
  }
  return false;
}

bool has_passed_pawns(const trioxide::position::Position& position,
                      Color color) {
  const auto pawns = position.pieces(color, PieceType::Pawn);
  const auto enemy_pawns =
      position.pieces(trioxide::types::opposite(color), PieceType::Pawn);
  const int direction = color == Color::White ? 1 : -1;
  for (int square = 0; square < 64; ++square) {
    if ((pawns & (1ULL << square)) == 0) {
      continue;
    }
    const int file = trioxide::types::file_of(static_cast<Square>(square));
    const int rank = trioxide::types::rank_of(static_cast<Square>(square));
    auto blockers = 0ULL;
    for (int offset = -1; offset <= 1; ++offset) {
      const int f = file + offset;
      if (f < 0 || f > 7) {
        continue;
      }
      for (int r = rank + direction; r >= 0 && r <= 7; r += direction) {
        blockers |= 1ULL << static_cast<int>(
                         trioxide::types::make_square(f, r));
      }
    }
    if ((enemy_pawns & blockers) == 0) {
      return true;
    }
  }
  return false;
}

int open_file_count(const trioxide::position::Position& position) {
  const auto pawns =
      position.pieces(Color::White, PieceType::Pawn) |
      position.pieces(Color::Black, PieceType::Pawn);
  int count = 0;
  for (int file = 0; file < 8; ++file) {
    if ((pawns & trioxide::bitboard::file_bb(file)) == 0) {
      ++count;
    }
  }
  return count;
}

int king_zone_attackers(const trioxide::position::Position& position,
                        Color color) {
  const Square king = position.king_square(color);
  if (king == Square::None) {
    return 0;
  }
  const auto zone =
      trioxide::bitboard::square_bb(king) | trioxide::attack::king_attacks(king);
  const Color enemy = trioxide::types::opposite(color);
  const auto occupied = position.occupancy();
  int attackers = 0;
  for (int type_index = static_cast<int>(PieceType::Pawn);
       type_index <= static_cast<int>(PieceType::Queen); ++type_index) {
    const auto type = static_cast<PieceType>(type_index);
    auto pieces = position.pieces(enemy, type);
    while (pieces != 0) {
      const Square square = trioxide::bitboard::pop_lsb(pieces);
      if ((trioxide::attack::attacks_from(type, enemy, square, occupied) &
           zone) != 0) {
        ++attackers;
      }
    }
  }
  return attackers;
}

std::string king_attacker_bucket(int attackers) {
  if (attackers == 0) {
    return "0";
  }
  if (attackers == 1) {
    return "1";
  }
  return "2+";
}

struct ClusterAccumulator {
  std::string predicate;
  std::string value;
  std::vector<double> errors;
};

std::string cluster_key(const std::string& predicate,
                        const std::string& value) {
  return predicate + '\0' + value;
}

}  // namespace

std::optional<ResidualReport> analyze_residual(
    const Network& network, std::string_view data_path,
    std::size_t min_count, std::string* error) {
  auto fail = [&](std::string message) -> std::optional<ResidualReport> {
    if (error != nullptr) {
      *error = std::move(message);
    }
    return std::nullopt;
  };
  std::ifstream input{std::string(data_path)};
  if (!input) {
    return fail("cannot open dataset");
  }
  std::map<std::string, ClusterAccumulator> accumulators;
  auto add = [&](const std::string& predicate, const std::string& value,
                 double error_cp) {
    const std::string key = cluster_key(predicate, value);
    auto found = accumulators.find(key);
    if (found == accumulators.end()) {
      ClusterAccumulator entry;
      entry.predicate = predicate;
      entry.value = value;
      entry.errors.push_back(error_cp);
      accumulators.emplace(key, std::move(entry));
    } else {
      found->second.errors.push_back(error_cp);
    }
  };
  std::vector<double> errors;
  std::string line;
  std::size_t line_number = 0;
  while (std::getline(input, line)) {
    ++line_number;
    const std::string trimmed = trim(line);
    if (trimmed.empty() || trimmed[0] == '#') {
      continue;
    }
    const std::size_t first_bar = line.find('|');
    if (first_bar == std::string::npos) {
      return fail("line " + std::to_string(line_number) +
                  ": missing score separator");
    }
    const std::string fen = trim(std::string_view(line).substr(0, first_bar));
    const std::string after_fen = line.substr(first_bar + 1);
    const std::size_t second_bar = after_fen.find('|');
    const std::string score_text = trim(std::string_view(after_fen).substr(
        0, second_bar == std::string::npos ? after_fen.size() : second_bar));
    char* end = nullptr;
    const long score = std::strtol(score_text.c_str(), &end, 10);
    if (end == score_text.c_str() || *end != '\0') {
      return fail("line " + std::to_string(line_number) +
                  ": invalid centipawn score");
    }
    if (std::abs(score) >= 29000) {
      continue;
    }
    const auto parsed = trioxide::fen::parse_fen(fen);
    if (!parsed.has_value()) {
      return fail("line " + std::to_string(line_number) + ": invalid FEN");
    }
    const trioxide::position::Position& position = *parsed;
    const EvaluationTrace trace = evaluate_trace(network, position);
    const int sign = position.side_to_move() == Color::White ? 1 : -1;
    const double predicted = static_cast<double>(trace.score * sign);
    const double error_cp = predicted - static_cast<double>(score);
    errors.push_back(error_cp);
    const int pieces = trioxide::bitboard::popcount(position.occupancy());
    add("phase", phase_name(phase_score(position)), error_cp);
    add("piece_count", piece_count_bucket(pieces), error_cp);
    add("castling",
        castling_name(static_cast<std::uint8_t>(position.castling_rights())),
        error_cp);
    const bool doubled =
        has_doubled_pawns(position, Color::White) ||
        has_doubled_pawns(position, Color::Black);
    const bool isolated =
        has_isolated_pawns(position, Color::White) ||
        has_isolated_pawns(position, Color::Black);
    const bool passed =
        has_passed_pawns(position, Color::White) ||
        has_passed_pawns(position, Color::Black);
    add("doubled_pawns", doubled ? "yes" : "no", error_cp);
    add("isolated_pawns", isolated ? "yes" : "no", error_cp);
    add("passed_pawns", passed ? "yes" : "no", error_cp);
    const int open_files = open_file_count(position);
    add("open_files", open_files == 0 ? "0" : (open_files == 1 ? "1" : "2+"),
        error_cp);
    const int balance = position_material_balance(position);
    std::string balance_name = "equal";
    if (balance >= 200) {
      balance_name = "white_up_200+";
    } else if (balance > 0) {
      balance_name = "white_up_0_200";
    } else if (balance <= -200) {
      balance_name = "black_up_200+";
    } else if (balance < 0) {
      balance_name = "black_up_0_200";
    }
    add("material_balance", balance_name, error_cp);
    const int attackers =
        king_zone_attackers(position, position.side_to_move());
    add("king_attackers", king_attacker_bucket(attackers), error_cp);
  }
  if (errors.empty()) {
    return fail("no positions with a centipawn label");
  }
  ResidualReport report;
  report.positions = errors.size();
  double sum = 0.0;
  double sum_abs = 0.0;
  for (const double value : errors) {
    sum += value;
    sum_abs += std::abs(value);
  }
  report.mean_signed_cp = sum / static_cast<double>(errors.size());
  report.mean_abs_cp = sum_abs / static_cast<double>(errors.size());
  for (const auto& [key, accumulator] : accumulators) {
    (void)key;
    const auto count = accumulator.errors.size();
    if (count < min_count) {
      continue;
    }
    double count_sum = 0.0;
    double count_abs = 0.0;
    for (const double value : accumulator.errors) {
      count_sum += value;
      count_abs += std::abs(value);
    }
    const double mean = count_sum / static_cast<double>(count);
    double centered_abs = 0.0;
    for (const double value : accumulator.errors) {
      centered_abs += std::abs(value - mean);
    }
    ResidualCluster cluster;
    cluster.predicate = accumulator.predicate;
    cluster.value = accumulator.value;
    cluster.count = count;
    cluster.mean_signed_cp = mean;
    cluster.mean_abs_cp = count_abs / static_cast<double>(count);
    cluster.potential_mae_reduction_cp =
        (count_abs - centered_abs) / static_cast<double>(errors.size());
    report.clusters.push_back(std::move(cluster));
  }
  std::sort(report.clusters.begin(), report.clusters.end(),
            [](const ResidualCluster& left, const ResidualCluster& right) {
              if (left.potential_mae_reduction_cp !=
                  right.potential_mae_reduction_cp) {
                return left.potential_mae_reduction_cp >
                       right.potential_mae_reduction_cp;
              }
              return left.count > right.count;
            });
  return report;
}

}  // namespace scent
