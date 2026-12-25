#include "tact/features.hpp"

#include <algorithm>
#include <array>
#include <cstdint>

#include "tact/schema.hpp"
#include "trioxide/types.hpp"

namespace tact {

namespace {

using trioxide::types::Color;
using trioxide::types::Piece;
using trioxide::types::PieceType;

static_assert(static_cast<int>(PieceType::Pawn) == 0 &&
              static_cast<int>(PieceType::Knight) == 1 &&
              static_cast<int>(PieceType::Bishop) == 2 &&
              static_cast<int>(PieceType::Rook) == 3 &&
              static_cast<int>(PieceType::Queen) == 4 &&
              static_cast<int>(PieceType::King) == 5,
              "TACT feature rows depend on the PieceType order");

// Block bases for own pieces; enemy pieces add 64.
constexpr std::array<int, 6> kPieceBlockBase = {0, 128, 256, 384, 512, 640};

int piece_square_local_row(Piece piece, int square, bool white_perspective) {
  const Color piece_color = trioxide::types::color_of(piece);
  const PieceType type = trioxide::types::type_of(piece);
  const int type_index = static_cast<int>(type);
  if (type_index < 0 || type_index >= 6) {
    return -1;
  }
  const bool own = (piece_color == Color::White) == white_perspective;
  const int relative_square = white_perspective ? square : (square ^ 56);
  return kPieceBlockBase[static_cast<std::size_t>(type_index)] +
         (own ? 0 : 64) + relative_square;
}

bool extract_piece_square(const trioxide::position::Position& position,
                          bool white_perspective, std::uint32_t offset,
                          ActiveRows& active) {
  for (int index = 0; index < 64; ++index) {
    const auto square = static_cast<trioxide::types::Square>(index);
    const Piece piece = position.piece_on(square);
    if (piece == Piece::None) {
      continue;
    }
    const int local = piece_square_local_row(piece, index, white_perspective);
    if (local < 0 || !active.push(offset + static_cast<std::uint32_t>(local))) {
      return false;
    }
  }
  return true;
}

bool extract_piece_count(const trioxide::position::Position& position,
                         bool white_perspective, std::uint32_t offset,
                         ActiveRows& active) {
  std::array<int, 12> counts{};
  for (int index = 0; index < 64; ++index) {
    const auto square = static_cast<trioxide::types::Square>(index);
    const Piece piece = position.piece_on(square);
    if (piece == Piece::None) {
      continue;
    }
    const bool own =
        (trioxide::types::color_of(piece) == Color::White) == white_perspective;
    const int relative_type =
        static_cast<int>(trioxide::types::type_of(piece)) + (own ? 0 : 6);
    ++counts[static_cast<std::size_t>(relative_type)];
  }
  for (int relative = 0; relative < 12; ++relative) {
    const int bucket =
        std::min(counts[static_cast<std::size_t>(relative)], 10);
    const std::uint32_t local =
        static_cast<std::uint32_t>(relative * 11 + bucket);
    if (!active.push(offset + local)) {
      return false;
    }
  }
  return true;
}

bool extract_activity_motifs(const trioxide::position::Position& position,
                             bool white_perspective, std::uint32_t offset,
                             ActiveRows& active) {
  std::array<std::array<bool, 8>, 2> pawn_files{};
  std::array<std::array<bool, 8>, 2> rook_files{};
  for (int index = 0; index < 64; ++index) {
    const auto square = static_cast<trioxide::types::Square>(index);
    const Piece piece = position.piece_on(square);
    if (piece == Piece::None) {
      continue;
    }
    const int color_index =
        trioxide::types::color_of(piece) == Color::White ? 0 : 1;
    const int file = index & 7;
    if (trioxide::types::type_of(piece) == PieceType::Pawn) {
      pawn_files[static_cast<std::size_t>(color_index)]
                [static_cast<std::size_t>(file)] = true;
    } else if (trioxide::types::type_of(piece) == PieceType::Rook) {
      rook_files[static_cast<std::size_t>(color_index)]
                [static_cast<std::size_t>(file)] = true;
    }
  }
  const int own_color = white_perspective ? 0 : 1;
  const int enemy_color = 1 - own_color;
  for (int side = 0; side < 2; ++side) {
    const int color_index = side == 0 ? own_color : enemy_color;
    int semi_open = 0;
    bool rook_semi_open = false;
    for (int file = 0; file < 8; ++file) {
      const bool blocked =
          pawn_files[static_cast<std::size_t>(color_index)]
                    [static_cast<std::size_t>(file)];
      if (!blocked) {
        ++semi_open;
        if (rook_files[static_cast<std::size_t>(color_index)]
                      [static_cast<std::size_t>(file)]) {
          rook_semi_open = true;
        }
      }
    }
    const int bucket = std::min(semi_open, 2);
    if (!active.push(offset + static_cast<std::uint32_t>(side * 3 + bucket))) {
      return false;
    }
    if (rook_semi_open &&
        !active.push(offset + static_cast<std::uint32_t>(6 + side))) {
      return false;
    }
  }
  return true;
}

}  // namespace

bool extract_active_rows(const Network& network,
                         const trioxide::position::Position& position,
                         bool white_perspective,
                         ActiveRows& active) noexcept {
  active.clear();
  for (const FeatureGroup& group : network.feature_groups) {
    if (group.extractor_version != schema::kExtractorVersionV1) {
      return false;
    }
    bool ok = false;
    switch (group.extractor_id) {
      case schema::kExtractorPieceSquare:
        ok = extract_piece_square(position, white_perspective, group.row_offset,
                                  active);
        break;
      case schema::kExtractorPieceCount:
        ok = extract_piece_count(position, white_perspective, group.row_offset,
                                 active);
        break;
      case schema::kExtractorSideToMove: {
        const bool white_to_move =
            position.side_to_move() == trioxide::types::Color::White;
        ok = white_perspective == white_to_move
                 ? active.push(group.row_offset)
                 : true;
        break;
      }
      case schema::kExtractorActivityMotifs:
        ok = extract_activity_motifs(position, white_perspective,
                                     group.row_offset, active);
        break;
      default:
        return false;
    }
    if (!ok) {
      return false;
    }
  }
  return true;
}

}  // namespace tact
