#pragma once

#include <array>
#include <cstdint>
#include <fstream>
#include <span>
#include <string>
#include <vector>

#include "arsp/frame.hpp"
#include "arsp/model.hpp"
#include "arsp/record.hpp"
#include "arsp/sha256.hpp"

namespace arsp {

struct ShardHeader {
  std::uint16_t version = kFormatVersion;
  std::uint16_t schema_id = kCurrentSchemaId;
  std::uint16_t flags = 0;
  std::uint32_t nominal_frame_records = kDefaultFrameRecords;
  std::uint64_t shard_id = 0;
  Sha256Digest model_sha256{};
};

struct FrameDirectoryEntry {
  std::uint64_t frame_offset = 0;
  std::uint32_t frame_bytes = 0;
  std::uint32_t record_count = 0;
};

std::array<std::uint8_t, kShardHeaderBytes> serialize_shard_header(
    const ShardHeader& header);
bool parse_shard_header(std::span<const std::uint8_t> bytes,
                        ShardHeader& header, std::string& error);

class ShardWriter {
 public:
  ShardWriter() = default;
  ShardWriter(const ShardWriter&) = delete;
  ShardWriter& operator=(const ShardWriter&) = delete;
  ~ShardWriter();

  bool open(const std::string& path, const ShardHeader& header,
            std::string& error);
  bool write_frame(std::span<const Record> records, const Model& model,
                   std::string& error);
  bool write_encoded_frame(const EncodedFrame& frame, std::string& error);
  bool finish(std::string& error);

  bool is_open() const { return open_; }
  bool is_finished() const { return finished_; }
  std::uint32_t frame_count() const {
    return static_cast<std::uint32_t>(directory_.size());
  }
  std::uint64_t record_count() const { return record_count_; }
  std::uint64_t bytes_written() const { return offset_; }

 private:
  std::ofstream output_;
  bool open_ = false;
  bool finished_ = false;
  ShardHeader header_;
  std::uint64_t offset_ = 0;
  std::uint64_t record_count_ = 0;
  std::vector<FrameDirectoryEntry> directory_;
};

class ShardReader {
 public:
  bool open(const std::string& path, std::string& error);

  const ShardHeader& header() const { return header_; }
  std::uint64_t record_count() const { return record_count_; }
  std::uint32_t frame_count() const {
    return static_cast<std::uint32_t>(directory_.size());
  }
  const std::vector<FrameDirectoryEntry>& directory() const {
    return directory_;
  }
  std::uint64_t file_size() const { return file_size_; }

  bool read_frame(std::uint32_t index, const Model& model,
                  std::vector<Record>& records, std::string& error);

 private:
  std::ifstream input_;
  ShardHeader header_;
  std::uint64_t record_count_ = 0;
  std::uint64_t file_size_ = 0;
  std::vector<FrameDirectoryEntry> directory_;
};

}  // namespace arsp
