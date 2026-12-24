#include "scent/audit.hpp"

#include <algorithm>
#include <array>
#include <cstdlib>
#include <sstream>
#include <string_view>

#include "scent/eval.hpp"
#include "trioxide/evaluation.hpp"
#include "trioxide/fen.hpp"

namespace scent {

namespace {

using trioxide::types::Color;
using trioxide::types::Score;

int concept_by_anchor(const Network& network, int slot) {
  for (std::size_t index = 0; index < network.concepts.size(); ++index) {
    if (network.concepts[index].anchor_mask == (1u << slot)) {
      return static_cast<int>(index);
    }
  }
  return -1;
}

Score white_term(const EvaluationTrace& trace, int concept_index,
                 const trioxide::position::Position& position) {
  if (concept_index < 0) {
    return 0;
  }
  const Score term =
      trace.concepts[static_cast<std::size_t>(concept_index)].term;
  return position.side_to_move() == Color::White ? term : -term;
}

std::string mirror_fen(std::string_view fen) {
  std::string out;
  std::string_view board = fen;
  const std::size_t space = fen.find(' ');
  if (space != std::string_view::npos) {
    board = fen.substr(0, space);
  }
  std::array<std::string, 8> ranks{};
  int rank_index = 7;
  std::string current;
  for (const char c : board) {
    if (c == '/') {
      ranks[static_cast<std::size_t>(rank_index--)] = current;
      current.clear();
    } else if (c >= '1' && c <= '8') {
      current.append(static_cast<std::size_t>(c - '0'), ' ');
    } else {
      current.push_back(c);
    }
  }
  ranks[static_cast<std::size_t>(rank_index)] = current;
  std::string mirrored;
  for (int r = 7; r >= 0; --r) {
    if (!mirrored.empty()) {
      mirrored.push_back('/');
    }
    const std::string& line = ranks[static_cast<std::size_t>(r)];
    int empty = 0;
    for (int f = 7; f >= 0; --f) {
      const char c = line[static_cast<std::size_t>(f)];
      if (c == ' ') {
        ++empty;
      } else {
        if (empty != 0) {
          mirrored.push_back(static_cast<char>('0' + empty));
          empty = 0;
        }
        mirrored.push_back(c);
      }
    }
    if (empty != 0) {
      mirrored.push_back(static_cast<char>('0' + empty));
    }
  }
  std::string_view rest;
  if (space != std::string_view::npos) {
    rest = fen.substr(space + 1);
  }
  std::istringstream fields{std::string(rest)};
  std::string side;
  std::string castling;
  std::string ep;
  fields >> side >> castling >> ep;
  std::string mirrored_castling;
  for (const char c : castling) {
    if (c == '-') {
      mirrored_castling = "-";
      break;
    }
    if (c == 'K') {
      mirrored_castling.push_back('Q');
    } else if (c == 'Q') {
      mirrored_castling.push_back('K');
    } else if (c == 'k') {
      mirrored_castling.push_back('q');
    } else if (c == 'q') {
      mirrored_castling.push_back('k');
    }
  }
  std::string mirrored_ep = ep;
  if (ep.size() == 2 && ep[0] >= 'a' && ep[0] <= 'h') {
    mirrored_ep[0] = static_cast<char>('a' + ('h' - ep[0]));
  }
  std::string result = mirrored + " " + side + " " +
                       (mirrored_castling.empty() ? "-" : mirrored_castling) +
                       " " + mirrored_ep + " 0 1";
  return result;
}

const std::array<std::string_view, 6> kSymmetryFens = {
    "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1",
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    "r1bqk2r/pppp1ppp/2n2n2/2b1p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 0 1",
    "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
    "4k3/8/8/4P3/3N4/2P5/8/4K2R w - - 0 1",
    "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1",
};

}  // namespace

std::vector<AuditResult> audit(const Network& network) {
  std::vector<AuditResult> results;
  const bool anchors_enabled =
      (network.flags & kFlagAnchorsEnabled) != 0;
  const int material = concept_by_anchor(
      network, static_cast<int>(trioxide::evaluation::Concept::Material));
  const int king = concept_by_anchor(
      network, static_cast<int>(trioxide::evaluation::Concept::King));
  const int tempo = concept_by_anchor(
      network, static_cast<int>(trioxide::evaluation::Concept::Tempo));
  const int endgame = concept_by_anchor(
      network, static_cast<int>(trioxide::evaluation::Concept::Endgame));

  // Material invariant: a free queen capture moves the material concept by at
  // least the anchor gain minus twice the bucket bound.
  {
    AuditResult result;
    result.name = "material";
    const auto before_pos = trioxide::fen::parse_fen(
        "q6k/8/8/8/8/8/8/R6K w - - 0 1");
    const auto after_pos = trioxide::fen::parse_fen(
        "R6k/8/8/8/8/8/8/7K b - - 0 1");
    if (!before_pos.has_value() || !after_pos.has_value() || material < 0) {
      result.detail = "invalid audit position or missing material concept";
    } else {
      const EvaluationTrace before = evaluate_trace(network, *before_pos);
      const EvaluationTrace after = evaluate_trace(network, *after_pos);
      const Score before_term = white_term(before, material, *before_pos);
      const Score after_term = white_term(after, material, *after_pos);
      const Score before_anchor =
          before.concepts[static_cast<std::size_t>(material)].anchor *
          (before_pos->side_to_move() == Color::White ? 1 : -1);
      const Score after_anchor =
          after.concepts[static_cast<std::size_t>(material)].anchor *
          (after_pos->side_to_move() == Color::White ? 1 : -1);
      const Score anchor_gain = after_anchor - before_anchor;
      const Score bound = std::max(
          network.concepts[static_cast<std::size_t>(material)]
              .residual_bound_cp[static_cast<std::size_t>(before.bucket)],
          network.concepts[static_cast<std::size_t>(material)]
              .residual_bound_cp[static_cast<std::size_t>(after.bucket)]);
      const Score gain = after_term - before_term;
      result.passed = gain >= anchor_gain - 2 * bound;
      std::ostringstream detail;
      detail << "gain=" << gain << " anchor_gain=" << anchor_gain
             << " minimum=" << anchor_gain - 2 * bound;
      result.detail = detail.str();
    }
    results.push_back(result);
  }

  // Symmetry invariant: residuals mirror horizontally within tolerance zero.
  {
    AuditResult result;
    result.name = "symmetry";
    int worst = 0;
    bool ok = true;
    for (const std::string_view fen : kSymmetryFens) {
      const auto position = trioxide::fen::parse_fen(std::string(fen));
      const auto mirrored =
          trioxide::fen::parse_fen(mirror_fen(fen));
      if (!position.has_value() || !mirrored.has_value()) {
        ok = false;
        result.detail = "invalid symmetry FEN";
        break;
      }
      const EvaluationTrace left = evaluate_trace(network, *position);
      const EvaluationTrace right = evaluate_trace(network, *mirrored);
      for (std::size_t index = 0; index < network.concepts.size(); ++index) {
        const int diff = std::abs(
            left.concepts[index].residual - right.concepts[index].residual);
        worst = std::max(worst, diff);
        if (diff > 0) {
          ok = false;
        }
      }
    }
    result.passed = ok;
    if (result.detail.empty()) {
      result.detail = "max_residual_mirror_delta=" + std::to_string(worst);
    }
    results.push_back(result);
  }

  // King shield invariant: removing the castled king pawn shield does not
  // raise the king concept term by more than twice the bucket bound.
  {
    AuditResult result;
    result.name = "kings";
    const auto shield = trioxide::fen::parse_fen(
        "4k3/8/8/8/8/8/5PPP/6K1 w - - 0 1");
    const auto open = trioxide::fen::parse_fen(
        "4k3/8/8/8/8/8/8/6K1 w - - 0 1");
    if (!shield.has_value() || !open.has_value() || king < 0) {
      result.detail = "invalid shield position or missing king concept";
    } else {
      const EvaluationTrace shielded = evaluate_trace(network, *shield);
      const EvaluationTrace open_trace = evaluate_trace(network, *open);
      const Score shielded_term = white_term(shielded, king, *shield);
      const Score open_term = white_term(open_trace, king, *open);
      const Score bound = std::max(
          network.concepts[static_cast<std::size_t>(king)]
              .residual_bound_cp[static_cast<std::size_t>(shielded.bucket)],
          network.concepts[static_cast<std::size_t>(king)]
              .residual_bound_cp[static_cast<std::size_t>(open_trace.bucket)]);
      const Score change = open_term - shielded_term;
      result.passed = change <= 2 * bound;
      std::ostringstream detail;
      detail << "shielded=" << shielded_term << " open=" << open_term
             << " max_rise=" << 2 * bound;
      result.detail = detail.str();
    }
    results.push_back(result);
  }

  // Passed-pawn anchor table monotonicity across ranks 1 through 6.
  {
    AuditResult result;
    result.name = "passed_pawns";
    bool ok = true;
    std::ostringstream detail;
    const auto& table = network.anchor_parameters.passed_pawn_bonus;
    for (int rank = 2; rank <= 6; ++rank) {
      const auto& previous = table[static_cast<std::size_t>(rank - 1)];
      const auto& current = table[static_cast<std::size_t>(rank)];
      if (current.middlegame < previous.middlegame ||
          current.endgame < previous.endgame) {
        ok = false;
        detail << "nonmonotone_at_rank_" << rank << ' ';
      }
    }
    result.passed = ok;
    result.detail = ok ? "nondecreasing ranks 1..6"
                       : detail.str();
    results.push_back(result);
  }

  // Tempo residual is clamped inside its bound on every symmetry position.
  {
    AuditResult result;
    result.name = "tempo";
    bool ok = tempo >= 0;
    int worst = 0;
    int allowed = 0;
    for (const std::string_view fen : kSymmetryFens) {
      const auto position = trioxide::fen::parse_fen(std::string(fen));
      if (!position.has_value()) {
        continue;
      }
      const EvaluationTrace trace = evaluate_trace(network, *position);
      if (tempo < 0) {
        break;
      }
      const auto& entry = trace.concepts[static_cast<std::size_t>(tempo)];
      const int bound = entry.bound;
      allowed = std::max(allowed, bound);
      worst = std::max(worst, std::abs(entry.residual));
      if (std::abs(entry.residual) > bound) {
        ok = false;
      }
    }
    result.passed = ok;
    result.detail = "max_residual=" + std::to_string(worst) +
                    " max_bound=" + std::to_string(allowed);
    results.push_back(result);
  }

  // Endgame KPK override invariant.
  {
    AuditResult result;
    result.name = "endgame";
    const auto position = trioxide::fen::parse_fen(
        "4k3/8/4K3/4P3/8/8/8/8 w - - 0 1");
    if (!position.has_value() || endgame < 0) {
      result.detail = "invalid KPK position or missing endgame concept";
    } else {
      const EvaluationTrace trace = evaluate_trace(network, *position);
      bool ok = trace.kpk_override;
      for (const ConceptTrace& entry : trace.concepts) {
        if (entry.name == "endgame") {
          ok = ok && entry.term == trace.score && entry.residual == 0;
        } else {
          ok = ok && entry.term == 0 && entry.residual == 0;
        }
      }
      result.passed = ok;
      result.detail = "score=" + std::to_string(trace.score) +
                      " kpk_override=" + (trace.kpk_override ? "1" : "0");
    }
    results.push_back(result);
  }
  for (AuditResult& result : results) {
    if (!anchors_enabled &&
        (result.name == "material" || result.name == "kings" ||
         result.name == "passed_pawns")) {
      result.skipped = true;
      result.detail = "anchors disabled";
    }
    if (result.name == "endgame" &&
        (!anchors_enabled || (network.flags & kFlagKpkOverride) == 0)) {
      result.skipped = true;
      result.detail = "kpk override disabled";
    }
  }
  return results;
}

}  // namespace scent
