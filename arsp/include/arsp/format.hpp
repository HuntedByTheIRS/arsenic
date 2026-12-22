#pragma once

#include <cstdint>
#include <span>

namespace arsp {

inline constexpr std::uint16_t kFormatVersion = 1;
inline constexpr std::uint16_t kSchemaId = 1;
inline constexpr std::uint16_t kModelVersion = 1;
inline constexpr std::uint16_t kModelNormalizeTotal = 32768;

inline constexpr std::size_t kShardHeaderBytes = 64;
inline constexpr std::size_t kFrameHeaderBytes = 52;
inline constexpr std::size_t kFrameColumnCount = 5;
inline constexpr std::size_t kColumnDescriptorBytes = 8;
inline constexpr std::size_t kDirectoryEntryBytes = 16;
inline constexpr std::size_t kShardTrailerBytes = 32;
inline constexpr std::uint32_t kDefaultFrameRecords = 16384;

inline constexpr std::uint32_t kNModelSymbols = 33;
inline constexpr std::uint32_t kOccupancySymbols = 256;
inline constexpr std::uint32_t kPieceModelSymbols = 12;
inline constexpr std::uint32_t kCastlingContexts = 16;
inline constexpr std::uint32_t kCastlingSymbols = 16;
inline constexpr std::uint32_t kEpContexts = 256;
inline constexpr std::uint32_t kEpSymbols = 9;
inline constexpr std::uint32_t kScoreSymbols = 34;
inline constexpr std::uint32_t kResultBuckets = 16;
inline constexpr std::uint32_t kResultContexts =
    kNModelSymbols * kResultBuckets;
inline constexpr std::uint32_t kResultSymbols = 4;

inline constexpr std::uint32_t kOccupancyRows = 8 * kNModelSymbols;
inline constexpr std::uint32_t kPieceRows = 64 * kNModelSymbols;

inline constexpr std::size_t kNEntries = kNModelSymbols;
inline constexpr std::size_t kOccupancyEntries =
    static_cast<std::size_t>(kOccupancyRows) * kOccupancySymbols;
inline constexpr std::size_t kPieceEntries =
    static_cast<std::size_t>(kPieceRows) * kPieceModelSymbols;
inline constexpr std::size_t kCastlingEntries =
    static_cast<std::size_t>(kCastlingContexts) * kCastlingSymbols;
inline constexpr std::size_t kEpEntries =
    static_cast<std::size_t>(kEpContexts) * kEpSymbols;
inline constexpr std::size_t kScoreEntries = kScoreSymbols;
inline constexpr std::size_t kResultEntries =
    static_cast<std::size_t>(kResultContexts) * kResultSymbols;

inline constexpr std::size_t kModelTableEntries =
    kNEntries + kOccupancyEntries + kPieceEntries + kCastlingEntries +
    kEpEntries + kScoreEntries + kResultEntries;

inline constexpr std::size_t kModelHeaderBytes = 64;
inline constexpr std::size_t kModelFileBytes =
    kModelHeaderBytes + kModelTableEntries * sizeof(std::uint16_t);

enum class ColumnId : std::uint8_t {
  Occupancy = 1,
  Pieces = 2,
  Meta = 3,
  Score = 4,
  Result = 5,
};

inline constexpr std::uint8_t kCodecStaticArithmetic = 1;

inline constexpr std::array<std::uint8_t, 4> kShardMagic = {
    0x41, 0x52, 0x53, 0x50};
inline constexpr std::array<std::uint8_t, 4> kModelMagic = {
    0x41, 0x52, 0x53, 0x4D};
inline constexpr std::array<std::uint8_t, 8> kShardEndMagic = {
    0x41, 0x52, 0x53, 0x50, 0x45, 0x4E, 0x44, 0x00};

}  // namespace arsp
