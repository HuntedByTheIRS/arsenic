#pragma once

#include <array>
#include <cstdint>
#include <string>

#include "arsp/record.hpp"

namespace arsp {

inline constexpr std::size_t kBulletRecordBytes = 32;
// BulletFormat stores ChessBoard.score as i16 and the fast kernel expects a
// bounded range. Scores, including mate labels near +/-30000 in ARSP, are
// clamped here. The three extra bytes stay reserved and zero.
inline constexpr std::int32_t kBulletScoreClip = 10000;
inline constexpr double kArsenicWdlScale = 0.00368208;

// Encodes a canonical record as a BulletFormat ChessBoard record, matching
// bullet_data.py conversion.
bool encode_bullet_record(const Record& record,
                          std::array<std::uint8_t, kBulletRecordBytes>& out,
                          std::string& error);

}  // namespace arsp
