#include "arsp/bullet.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>

#include "arsp/binary.hpp"
#include "arsp/record.hpp"

namespace arsp {

namespace {

std::int32_t score_from_probability(std::uint16_t basis_points) {
  double probability = static_cast<double>(basis_points) / 10000.0;
  probability = std::clamp(probability, 1e-4, 1.0 - 1e-4);
  const double value =
      std::log(probability / (1.0 - probability)) / kArsenicWdlScale;
  const long rounded = std::lround(value);
  const long clipped = std::clamp<long>(rounded, -kBulletScoreClip,
                                        kBulletScoreClip);
  return static_cast<std::int32_t>(clipped);
}

std::uint8_t bullet_result(std::uint16_t basis_points) {
  if (basis_points >= 7500) {
    return 2;
  }
  if (basis_points <= 2500) {
    return 0;
  }
  return 1;
}

}  // namespace

bool encode_bullet_record(const Record& record,
                          std::array<std::uint8_t, kBulletRecordBytes>& out,
                          std::string& error) {
  std::uint64_t occupancy = 0;
  std::array<std::uint8_t, 16> pieces{};
  std::size_t piece_index = 0;
  std::uint8_t own_king = 0;
  std::uint8_t opponent_king = 0;

  for (std::size_t square = 0; square < record.board.size(); ++square) {
    const std::uint8_t code = record.board[square];
    if (code == 0) {
      continue;
    }
    if (code > 12) {
      error = "board code out of range";
      return false;
    }
    if (piece_index >= 32) {
      error = "position has more than 32 pieces";
      return false;
    }
    const std::uint8_t model_symbol =
        static_cast<std::uint8_t>(code - 1);
    const std::uint8_t bullet_code = static_cast<std::uint8_t>(
        ((model_symbol / 6) << 3) | (model_symbol % 6));
    if (bullet_code == 5) {
      own_king = static_cast<std::uint8_t>(square);
    } else if (bullet_code == 13) {
      opponent_king = static_cast<std::uint8_t>(square ^ 56);
    }
    occupancy |= std::uint64_t{1} << square;
    pieces[piece_index / 2] = static_cast<std::uint8_t>(
        pieces[piece_index / 2] |
        (bullet_code << (4 * (piece_index & 1))));
    ++piece_index;
  }

  std::int32_t score = 0;
  std::uint8_t result = 0;
  if (record.has_score) {
    score = std::clamp(record.score, -kBulletScoreClip, kBulletScoreClip);
    result = bullet_result(record.result_basis);
  } else {
    score = score_from_probability(record.result_basis);
    result = 1;
  }

  out.fill(0);
  Bytes bytes;
  bytes.reserve(kBulletRecordBytes);
  append_u64(bytes, occupancy);
  append_bytes(bytes, pieces);
  append_u16(bytes, static_cast<std::uint16_t>(score));
  bytes.push_back(result);
  bytes.push_back(own_king);
  bytes.push_back(opponent_king);
  bytes.push_back(0);
  bytes.push_back(0);
  bytes.push_back(0);
  if (bytes.size() != kBulletRecordBytes) {
    error = "internal BulletFormat record size mismatch";
    return false;
  }
  for (std::size_t index = 0; index < out.size(); ++index) {
    out[index] = bytes[index];
  }
  return true;
}

}  // namespace arsp
