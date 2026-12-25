#pragma once

#include <array>
#include <cstdint>

namespace tact::schema {

inline constexpr std::uint32_t kFormatVersion = 1;

inline constexpr std::array<std::uint8_t, 8> kMagic = {
    'T', 'A', 'C', 'T', 'N', 'E', 'T', '\0'};

inline constexpr std::uint32_t kExtractorPieceSquare = 1;
inline constexpr std::uint32_t kExtractorPieceCount = 2;
inline constexpr std::uint32_t kExtractorSideToMove = 3;
inline constexpr std::uint32_t kExtractorActivityMotifs = 4;

inline constexpr std::uint32_t kExtractorVersionV1 = 1;

inline constexpr std::uint32_t kPieceSquareRows = 768;
inline constexpr std::uint32_t kPieceCountRows = 132;
inline constexpr std::uint32_t kSideToMoveRows = 1;
inline constexpr std::uint32_t kActivityMotifRows = 8;

inline constexpr std::uint32_t kMaterialOffset = kPieceSquareRows;
inline constexpr std::uint32_t kTempoRow = kMaterialOffset + kPieceCountRows;
inline constexpr std::uint32_t kActivityOffset = kTempoRow + 1;

inline constexpr std::uint32_t kBaseInputRows = kTempoRow + 1;
inline constexpr std::uint32_t kActivityInputRows =
    kBaseInputRows + kActivityMotifRows;

inline constexpr std::uint32_t kMaxActiveRows = 64;
inline constexpr std::uint32_t kQuantActivation = 255;
inline constexpr std::uint32_t kQuantOutput = 64;
// score = raw_total * eval_scale_q8 / kScoreDenominator. Output bias is stored
// in raw units; at the default scale 1 cp equals 10,404 raw units.
inline constexpr std::uint64_t kScoreDenominator =
    static_cast<std::uint64_t>(kQuantActivation) * kQuantActivation *
    kQuantOutput * 256u;
inline constexpr std::uint32_t kDefaultEvalScaleQ8 = 400u * 256u;

inline constexpr std::uint32_t kBucketRulePieceCount = 1;
inline constexpr std::uint32_t kDefaultBucketRule = kBucketRulePieceCount;

inline constexpr std::uint32_t kMaxHidden = 1024;
inline constexpr std::uint32_t kMaxOutputBuckets = 8;
inline constexpr std::uint32_t kMaxInputRows = 4096;
inline constexpr std::uint32_t kMaxFeatureGroups = 64;
inline constexpr std::uint32_t kMaxHeads = 32;
inline constexpr std::uint32_t kMaxCalibrationPoints = 1024;
inline constexpr std::uint32_t kMaxEvalScaleQ8 = 1'000'000;
inline constexpr std::int32_t kMaxScoreCp = 28000;

inline constexpr std::size_t kHeaderBytes = 64;
inline constexpr std::size_t kFeatureGroupBytes = 16;
inline constexpr std::size_t kHeadBytes = 24;
inline constexpr std::size_t kCalibrationPointBytes = 8;
inline constexpr std::size_t kChecksumBytes = 4;
inline constexpr std::size_t kMaxHeadName = 16;
inline constexpr std::size_t kMaxFileBytes =
    kHeaderBytes + kChecksumBytes +
    static_cast<std::size_t>(kMaxFeatureGroups) * kFeatureGroupBytes +
    static_cast<std::size_t>(kMaxHeads) * kHeadBytes +
    static_cast<std::size_t>(kMaxCalibrationPoints) *
        kCalibrationPointBytes +
    static_cast<std::size_t>(kActivityInputRows) * kMaxHidden *
        sizeof(std::int16_t) +
    static_cast<std::size_t>(kMaxHidden) * sizeof(std::int16_t) +
    static_cast<std::size_t>(kMaxHeads) * kMaxOutputBuckets * 2u *
        kMaxHidden * sizeof(std::int16_t) +
    static_cast<std::size_t>(kMaxHeads) * kMaxOutputBuckets *
        sizeof(std::int32_t);

constexpr bool is_supported_extractor(std::uint32_t extractor_id,
                                      std::uint32_t extractor_version) noexcept {
  return extractor_version == kExtractorVersionV1 &&
         (extractor_id == kExtractorPieceSquare ||
          extractor_id == kExtractorPieceCount ||
          extractor_id == kExtractorSideToMove ||
          extractor_id == kExtractorActivityMotifs);
}

inline constexpr std::uint32_t extractor_row_count(std::uint32_t extractor_id) noexcept {
  switch (extractor_id) {
    case kExtractorPieceSquare:
      return kPieceSquareRows;
    case kExtractorPieceCount:
      return kPieceCountRows;
    case kExtractorSideToMove:
      return kSideToMoveRows;
    case kExtractorActivityMotifs:
      return kActivityMotifRows;
    default:
      return 0;
  }
}

inline constexpr std::uint32_t bucket_divisor_for(std::uint32_t buckets) noexcept {
  switch (buckets) {
    case 2: return 16;
    case 3: return 11;
    case 4: return 8;
    case 5: return 7;
    case 6: return 6;
    case 7: return 5;
    case 8: return 4;
    default: return buckets == 0 ? 1 : (32 + buckets - 1) / buckets;
  }
}

inline constexpr int bucket_for_piece_count(int pieces,
                                           std::uint32_t buckets) noexcept {
  if (buckets <= 1) {
    return 0;
  }
  const int divisor = static_cast<int>(bucket_divisor_for(buckets));
  const int raw = (pieces - 2) / divisor;
  if (raw < 0) {
    return 0;
  }
  const int last = static_cast<int>(buckets) - 1;
  return raw > last ? last : raw;
}

}  // namespace tact::schema
