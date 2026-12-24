#pragma once

#include <array>
#include <cstdint>

namespace arsp {

inline constexpr std::uint16_t kFormatVersion = 1;
inline constexpr std::uint16_t kSchemaIdV1 = 1;
inline constexpr std::uint16_t kSchemaIdV2 = 2;
inline constexpr std::uint16_t kSchemaIdV3 = 3;
inline constexpr std::uint16_t kSchemaIdV4 = 4;
inline constexpr std::uint16_t kCurrentSchemaId = kSchemaIdV4;
inline constexpr std::uint16_t kModelVersionV1 = 1;
inline constexpr std::uint16_t kModelVersionV2 = 2;
inline constexpr std::uint16_t kModelVersionV3 = 3;
inline constexpr std::uint16_t kModelVersionV4 = 4;
inline constexpr std::uint16_t kCurrentModelVersion = kModelVersionV4;
inline constexpr std::uint16_t kModelNormalizeTotal = 32768;

inline constexpr std::size_t kShardHeaderBytes = 64;
inline constexpr std::size_t kFrameHeaderBytes = 52;
inline constexpr std::size_t kFrameColumnCount = 5;
inline constexpr std::size_t kFrameColumnCountV3 = 6;
inline constexpr std::size_t kFrameColumnCountV4 = 1;
inline constexpr std::size_t kFrameMaxColumns = 6;
inline constexpr std::size_t kColumnDescriptorBytes = 8;
inline constexpr std::size_t kDirectoryEntryBytes = 16;
inline constexpr std::size_t kShardTrailerBytes = 32;
inline constexpr std::uint32_t kDefaultFrameRecords = 16384;

constexpr std::size_t frame_header_bytes(std::size_t column_count) {
  return 12 + column_count * kColumnDescriptorBytes;
}

inline constexpr std::uint32_t kNModelSymbols = 33;
inline constexpr std::uint32_t kOccupancySymbols = 256;
inline constexpr std::uint32_t kPieceModelSymbols = 12;
inline constexpr std::uint32_t kCastlingContexts = 16;
inline constexpr std::uint32_t kCastlingSymbols = 16;
inline constexpr std::uint32_t kEpContexts = 256;
inline constexpr std::uint32_t kEpSymbols = 9;
inline constexpr std::uint32_t kScoreSymbolsV1 = 34;
inline constexpr std::uint32_t kMissingScoreSymbol = 34;
inline constexpr std::uint32_t kScoreSymbolsV2 = 35;
inline constexpr std::uint32_t kResultBuckets = 16;
inline constexpr std::uint32_t kResultBucketsV2 = 17;
inline constexpr std::uint32_t kResultSymbols = 4;
inline constexpr std::uint32_t kResultContextsV1 =
    kNModelSymbols * kResultBuckets;
inline constexpr std::uint32_t kResultContextsV2 =
    kNModelSymbols * kResultBucketsV2;

inline constexpr std::uint32_t kOccupancyRows = 8 * kNModelSymbols;
inline constexpr std::uint32_t kPieceRows = 64 * kNModelSymbols;

// Schema 4 sequence codec constants.
inline constexpr std::uint32_t kSequenceMaxLink = 4;
inline constexpr std::uint32_t kSequenceModeSymbols = kSequenceMaxLink + 1;
inline constexpr std::uint32_t kSequenceScoreContexts = 1 + 4 * 8;
inline constexpr std::uint32_t kSequenceScoreSymbols = kScoreSymbolsV2;
inline constexpr std::uint32_t kSequenceOccContexts =
    64 * kNModelSymbols * 4;
inline constexpr std::uint32_t kSequenceOccRows = kSequenceOccContexts;
inline constexpr std::uint32_t kSequenceOccSymbols = 2;
inline constexpr std::uint32_t kSequenceModeRows = kSequenceModeSymbols;
inline constexpr std::uint32_t kSequenceResultFlagRows = kSequenceModeSymbols;
inline constexpr std::uint32_t kSequenceResultFlagSymbols = 2;

inline constexpr std::size_t kNEntries = kNModelSymbols;
inline constexpr std::size_t kOccupancyEntries =
    static_cast<std::size_t>(kOccupancyRows) * kOccupancySymbols;
inline constexpr std::size_t kSequenceOccEntries =
    static_cast<std::size_t>(kSequenceOccContexts) * kSequenceOccSymbols;
inline constexpr std::size_t kPieceEntries =
    static_cast<std::size_t>(kPieceRows) * kPieceModelSymbols;
inline constexpr std::size_t kCastlingEntries =
    static_cast<std::size_t>(kCastlingContexts) * kCastlingSymbols;
inline constexpr std::size_t kEpEntries =
    static_cast<std::size_t>(kEpContexts) * kEpSymbols;
inline constexpr std::size_t kScoreEntriesV1 = kScoreSymbolsV1;
inline constexpr std::size_t kScoreEntriesV2 = kScoreSymbolsV2;
inline constexpr std::size_t kSequenceScoreEntries =
    static_cast<std::size_t>(kSequenceScoreContexts) * kSequenceScoreSymbols;
inline constexpr std::size_t kResultEntriesV1 =
    static_cast<std::size_t>(kResultContextsV1) * kResultSymbols;
inline constexpr std::size_t kResultEntriesV2 =
    static_cast<std::size_t>(kResultContextsV2) * kResultSymbols;
inline constexpr std::size_t kSequenceModeEntries =
    static_cast<std::size_t>(kSequenceModeRows) * kSequenceModeSymbols;
inline constexpr std::size_t kSequenceResultFlagEntries =
    static_cast<std::size_t>(kSequenceResultFlagRows) *
    kSequenceResultFlagSymbols;

inline constexpr std::size_t kModelTableEntriesV1 =
    kNEntries + kOccupancyEntries + kPieceEntries + kCastlingEntries +
    kEpEntries + kScoreEntriesV1 + kResultEntriesV1;
inline constexpr std::size_t kModelTableEntriesV2 =
    kNEntries + kOccupancyEntries + kPieceEntries + kCastlingEntries +
    kEpEntries + kScoreEntriesV2 + kResultEntriesV2;
inline constexpr std::size_t kModelTableEntriesV3 = kModelTableEntriesV2;
inline constexpr std::size_t kModelTableEntriesV4 =
    kNEntries + kSequenceOccEntries + kPieceEntries + kCastlingEntries +
    kEpEntries + kSequenceScoreEntries + kResultEntriesV2 +
    kSequenceModeEntries + kSequenceResultFlagEntries;

inline constexpr std::size_t kModelHeaderBytes = 64;

constexpr bool is_supported_schema(std::uint16_t schema_id) {
  return schema_id == kSchemaIdV1 || schema_id == kSchemaIdV2 ||
         schema_id == kSchemaIdV3 || schema_id == kSchemaIdV4;
}

constexpr std::size_t model_table_entries(std::uint16_t schema_id) {
  if (schema_id == kSchemaIdV1) {
    return kModelTableEntriesV1;
  }
  if (schema_id == kSchemaIdV2) {
    return kModelTableEntriesV2;
  }
  if (schema_id == kSchemaIdV3) {
    return kModelTableEntriesV3;
  }
  if (schema_id == kSchemaIdV4) {
    return kModelTableEntriesV4;
  }
  return 0;
}

constexpr std::size_t model_file_bytes(std::uint16_t schema_id) {
  return kModelHeaderBytes + model_table_entries(schema_id) * 2;
}

constexpr std::uint16_t model_version_for_schema(std::uint16_t schema_id) {
  if (schema_id == kSchemaIdV1) {
    return kModelVersionV1;
  }
  if (schema_id == kSchemaIdV2) {
    return kModelVersionV2;
  }
  if (schema_id == kSchemaIdV3) {
    return kModelVersionV3;
  }
  return schema_id == kSchemaIdV4 ? kModelVersionV4 : 0;
}

constexpr std::uint32_t score_symbols_for_schema(std::uint16_t schema_id) {
  return schema_id == kSchemaIdV1 ? kScoreSymbolsV1 : kScoreSymbolsV2;
}

constexpr std::uint32_t result_buckets_for_schema(std::uint16_t schema_id) {
  return schema_id == kSchemaIdV1 ? kResultBuckets : kResultBucketsV2;
}

constexpr std::uint32_t result_contexts_for_schema(std::uint16_t schema_id) {
  return schema_id == kSchemaIdV1 ? kResultContextsV1 : kResultContextsV2;
}

enum class ColumnId : std::uint8_t {
  Occupancy = 1,
  Pieces = 2,
  Meta = 3,
  Score = 4,
  Result = 5,
  OriginalFen = 6,
};

inline constexpr std::uint8_t kCodecStaticArithmetic = 1;
inline constexpr std::uint8_t kCodecRawMetadata = 2;
inline constexpr std::uint8_t kCodecSequenceArithmetic = 3;

inline constexpr std::array<std::uint8_t, 4> kShardMagic = {
    0x41, 0x52, 0x53, 0x50};
inline constexpr std::array<std::uint8_t, 4> kModelMagic = {
    0x41, 0x52, 0x53, 0x4D};
inline constexpr std::array<std::uint8_t, 8> kShardEndMagic = {
    0x41, 0x52, 0x53, 0x50, 0x45, 0x4E, 0x44, 0x00};

}  // namespace arsp
