#include <iostream>
#include <string_view>
#include <vector>

#include "trioxide/attack.hpp"
#include "trioxide/bitboard.hpp"
#include "trioxide/fen.hpp"
#include "trioxide/plan.hpp"

namespace {

int failures = 0;

void check(bool cond, std::string_view what) {
  if (!cond) {
    std::cerr << "FAIL: " << what << '\n';
    ++failures;
  }
}

bool has_option(const std::vector<trioxide::plan::PlanOption>& options,
                trioxide::plan::GoalKind kind) {
  for (const auto& option : options) {
    if (option.kind == kind) {
      return true;
    }
  }
  return false;
}

}  // namespace

int main() {
  using namespace trioxide::types;
  using namespace trioxide::position;
  using namespace trioxide::fen;
  using namespace trioxide::plan;

  const auto start = parse_fen(kStartFen);
  check(start.has_value(), "parse start position");
  if (start.has_value()) {
    const auto options = trioxide::plan::options(*start, 4);
    check(options.size() <= 4, "limit caps options");
    check(!options.empty(), "start position has options");
    for (std::size_t i = 0; i < options.size(); ++i) {
      check(options[i].target != Square::None, "option has target");
      check(options[i].target != options[i].piece_square,
            "option target differs from piece square");
      check(options[i].distance > 0, "option has positive distance");
      check(trioxide::bitboard::test(options[i].route,
                           options[i].target),
            "route reaches target");
      check(options[i].color == Color::White, "start options are white");
      if (i > 0) {
        check(options[i - 1].value >= options[i].value,
              "options sorted by value");
      }
    }
    const auto all = trioxide::plan::options(*start, 0);
    check(all.size() >= options.size(), "zero limit returns all options");
  }

  // A knight on b1 finds a central outpost in two moves.
  const auto knight_pos = parse_fen("4k3/8/8/8/8/8/8/1N2K3 w - - 0 1");
  check(knight_pos.has_value(), "parse knight position");
  if (knight_pos.has_value()) {
    const auto options = trioxide::plan::options(*knight_pos);
    bool found = false;
    for (const auto& option : options) {
      if (option.kind == GoalKind::Outpost && option.piece == PieceType::Knight &&
          option.piece_square == Square::B1) {
        found = true;
        check(option.distance == 2, "knight outpost distance");
        check(option.target == Square::D5 || option.target == Square::E4,
              "knight picks a central outpost");
        check(trioxide::bitboard::test(option.route, option.target),
              "knight route reaches outpost");
      }
    }
    check(found, "knight outpost option exists");
  }

  // Enemy pawns deny an otherwise attractive outpost square.
  const auto denied_pos = parse_fen("4k3/8/5p2/8/3N4/8/8/4K3 w - - 0 1");
  check(denied_pos.has_value(), "parse denied outpost position");
  if (denied_pos.has_value()) {
    const auto options = trioxide::plan::options(*denied_pos);
    for (const auto& option : options) {
      if (option.kind == GoalKind::Outpost) {
        check(option.target != Square::E5,
              "enemy pawn denies outpost e5");
      }
    }
  }

  // A rook takes an open file, and a 7th-rank target scores above a lower one.
  const auto rook_pos = parse_fen("4k3/8/8/8/8/8/1P6/R3K3 w - - 0 1");
  check(rook_pos.has_value(), "parse rook position");
  if (rook_pos.has_value()) {
    const auto options = trioxide::plan::options(*rook_pos);
    bool found = false;
    for (const auto& option : options) {
      if (option.kind == GoalKind::OpenFile &&
          option.piece == PieceType::Rook) {
        found = true;
        check(trioxide::types::file_of(option.target) == trioxide::types::file_of(Square::A1),
              "rook targets its open file");
        check(option.distance >= 1 && option.distance <= 3,
              "rook target near enough");
      }
    }
    check(found, "rook open-file option exists");
  }

  // Own pawns close a file to the plan, so the rook looks elsewhere.
  const auto closed_pos = parse_fen("4k3/8/8/8/8/8/P7/R3K3 w - - 0 1");
  check(closed_pos.has_value(), "parse closed file position");
  if (closed_pos.has_value()) {
    const auto options = trioxide::plan::options(*closed_pos);
    for (const auto& option : options) {
      if (option.kind == GoalKind::OpenFile) {
        check(trioxide::types::file_of(option.target) != trioxide::types::file_of(Square::A1),
              "closed file is not targeted");
      }
    }
  }

  // A passed pawn plans a route to promotion; an enemy pawn ahead cancels it.
  const auto passed_pos = parse_fen("k7/8/8/4P3/8/8/8/4K3 w - - 0 1");
  check(passed_pos.has_value(), "parse passed pawn position");
  if (passed_pos.has_value()) {
    const auto options = trioxide::plan::options(*passed_pos);
    bool found = false;
    for (const auto& option : options) {
      if (option.kind == GoalKind::PassedPawn &&
          option.piece_square == Square::E5) {
        found = true;
        check(option.target == Square::E8, "passed pawn targets promotion");
        check(option.distance == 3, "passed pawn distance to promotion");
        check(option.blockers == 0, "clear passed pawn has no blockers");
        check(trioxide::plan::remaining_distance(*passed_pos, option) == 3,
              "remaining distance equals planner distance");
      }
    }
    check(found, "passed pawn option exists");
  }

  const auto blocked_pass = parse_fen("k7/8/3p4/4P3/8/8/8/4K3 w - - 0 1");
  check(blocked_pass.has_value(), "parse blocked passer position");
  if (blocked_pass.has_value()) {
    check(!has_option(trioxide::plan::options(*blocked_pass), GoalKind::PassedPawn),
          "enemy pawn cancels passed pawn plan");
  }

  // A queen near the enemy king finds a ring square that checks the king.
  const auto attack_pos = parse_fen("6k1/8/8/7Q/8/8/8/4K3 w - - 0 1");
  check(attack_pos.has_value(), "parse king attack position");
  if (attack_pos.has_value()) {
    const auto options = trioxide::plan::options(*attack_pos);
    bool found = false;
    for (const auto& option : options) {
      if (option.kind == GoalKind::KingAttack &&
          option.piece == PieceType::Queen) {
        found = true;
        check(option.distance == 1, "queen reaches the king ring in one move");
        check((trioxide::attack::attacks_from(
                   option.piece, option.color, option.target,
                   attack_pos->occupancy()) &
               trioxide::bitboard::square_bb(Square::G8)) != 0,
              "king attack target checks the king");
      }
    }
    check(found, "queen king-attack option exists");
  }

  // A matching piece already on the target shows zero remaining distance.
  const auto done_pos = parse_fen("4k3/8/8/3N4/8/8/8/4K3 w - - 0 1");
  check(done_pos.has_value(), "parse completed plan position");
  if (done_pos.has_value()) {
    PlanOption done;
    done.kind = GoalKind::Outpost;
    done.color = Color::White;
    done.piece = PieceType::Knight;
    done.piece_square = Square::B1;
    done.target = Square::D5;
    done.distance = 2;
    check(trioxide::plan::remaining_distance(*done_pos, done) == 0,
          "remaining distance zero when piece is on target");
  }

  // Black plans with its own orientation.
  const auto black_pos = parse_fen("1n2k3/8/8/8/8/8/8/4K3 b - - 0 1");
  check(black_pos.has_value(), "parse black planner position");
  if (black_pos.has_value()) {
    const auto options = trioxide::plan::options(*black_pos);
    check(!options.empty(), "black position has options");
    for (const auto& option : options) {
      check(option.color == Color::Black, "black options use black pieces");
    }
  }

  // Passed pawn moves that shorten the route are plan-advancing moves.
  if (passed_pos.has_value()) {
    for (const auto& option : trioxide::plan::options(*passed_pos)) {
      if (option.kind == GoalKind::PassedPawn &&
          option.piece_square == Square::E5) {
        const auto moves = trioxide::plan::advancing_moves(*passed_pos, option);
        check(!moves.empty(), "passed pawn has advancing moves");
        bool push = false;
        for (const auto& plan_move : moves) {
          if (plan_move.move.from() == Square::E5 &&
              plan_move.move.to() == Square::E6) {
            push = true;
            check(plan_move.progress_gain == 1, "pawn push gains one step");
          }
        }
        check(push, "pawn push is listed as plan advancing");
      }
    }
  }

  if (failures != 0) {
    std::cerr << failures << " failure(s)\n";
    return 1;
  }
  std::cout << "plan tests passed\n";
  return 0;
}
