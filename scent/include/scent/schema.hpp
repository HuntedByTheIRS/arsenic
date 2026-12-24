#pragma once

#include <array>
#include <cstdint>

namespace scent::schema {

inline constexpr std::uint32_t kExtractorPieceSquare = 1;
inline constexpr std::uint32_t kExtractorPieceCount = 2;
inline constexpr std::uint32_t kExtractorSideToMove = 3;
inline constexpr std::uint32_t kExtractorActivityMotifs = 4;

inline constexpr int kPieceSquareRows = 768;
inline constexpr int kPieceCountRows = 132;
inline constexpr int kInputCount = kPieceSquareRows + kPieceCountRows + 1;
inline constexpr int kActivityMotifRows = 8;
inline constexpr int kInputCountV2 = kInputCount + kActivityMotifRows;
inline constexpr int kMaterialOffset = kPieceSquareRows;
inline constexpr int kTempoRow = kMaterialOffset + kPieceCountRows;
inline constexpr int kActivityRowOffset = kTempoRow + 1;
inline constexpr int kMaxActiveRows = 64;

inline constexpr int kQuantActivation = 255;
inline constexpr int kQuantOutput = 64;
inline constexpr int kOutputDenominator =
    kQuantActivation * kQuantOutput * 256;

struct FeatureGroupLayout {
  std::uint32_t extractor_id = 0;
  std::uint32_t extractor_version = 1;
  std::uint32_t row_offset = 0;
  std::uint32_t row_count = 0;
};

struct ConceptLayout {
  const char* name = "";
  std::uint32_t hidden = 0;
  std::uint32_t row_offset = 0;
  std::uint32_t row_count = 0;
  std::int32_t bound = 0;
};

inline constexpr std::array<FeatureGroupLayout, 3> kFeatureGroups = {{
    {kExtractorPieceSquare, 1, 0, kPieceSquareRows},
    {kExtractorPieceCount, 1, kMaterialOffset, kPieceCountRows},
    {kExtractorSideToMove, 1, kTempoRow, 1},
}};

inline constexpr std::array<FeatureGroupLayout, 4> kFeatureGroupsV2 = {{
    {kExtractorPieceSquare, 1, 0, kPieceSquareRows},
    {kExtractorPieceCount, 1, kMaterialOffset, kPieceCountRows},
    {kExtractorSideToMove, 1, kTempoRow, 1},
    {kExtractorActivityMotifs, 1, kActivityRowOffset, kActivityMotifRows},
}};

inline constexpr std::array<ConceptLayout, 8> kDefaultConcepts = {{
    {"material", 48, kMaterialOffset, kPieceCountRows, 100},
    {"pawns", 96, 0, 128, 60},
    {"minors", 128, 128, 256, 80},
    {"heavies", 128, 384, 256, 80},
    {"king", 96, 640, 128, 120},
    {"activity", 0, 0, 0, 0},
    {"tempo", 16, kTempoRow, 1, 20},
    {"endgame", 0, 0, 0, 0},
}};

inline constexpr std::array<ConceptLayout, 8> kDefaultConceptsV2 = {{
    {"material", 48, kMaterialOffset, kPieceCountRows, 100},
    {"pawns", 96, 0, 128, 60},
    {"minors", 128, 128, 256, 80},
    {"heavies", 128, 384, 256, 80},
    {"king", 96, 640, 128, 120},
    {"activity", 64, kActivityRowOffset, kActivityMotifRows, 60},
    {"tempo", 16, kTempoRow, 1, 20},
    {"endgame", 0, 0, 0, 0},
}};

}  // namespace scent::schema
