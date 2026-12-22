#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "arsp/dedup.hpp"
#include "arsp/format.hpp"
#include "arsp/manifest.hpp"
#include "arsp/model.hpp"
#include "arsp/record.hpp"
#include "arsp/shard.hpp"

namespace arsp {

inline constexpr std::uint64_t kDefaultShardBytes = 64ull * 1024ull * 1024ull;

enum class DedupMode : std::uint8_t { None, Frame, Shard };

struct DatasetWriteOptions {
  std::uint32_t frame_records = kDefaultFrameRecords;
  std::uint64_t shard_bytes = kDefaultShardBytes;
  DedupMode dedup = DedupMode::Frame;
  std::function<void(const ShardEntry&)> on_shard_sealed;
};

struct DatasetWriteStats {
  std::uint64_t input_positions = 0;
  std::uint64_t appended_positions = 0;
  std::uint64_t appended_bytes = 0;
  std::uint64_t skipped_duplicates = 0;
  std::uint32_t appended_shards = 0;
};

// Streaming append-only ARSP dataset writer. It buffers frames, seals shards,
// updates the manifest atomically after each shard, and never rewrites old
// shards. The model file is serialized into the dataset on first use.
class DatasetWriter {
 public:
  DatasetWriter();
  ~DatasetWriter();
  DatasetWriter(const DatasetWriter&) = delete;
  DatasetWriter& operator=(const DatasetWriter&) = delete;

  bool open(const std::string& dataset_dir, const Model& model,
            DatasetWriteOptions options, std::string& error);
  bool add(const Record& record, std::string& error);
  bool finish(std::string& error);

  const DatasetWriteStats& stats() const { return stats_; }
  std::uint64_t dataset_positions() const { return manifest_.positions; }
  std::uint16_t schema_id() const { return model_.schema_id; }

 private:
  bool ensure_ready(std::string& error);
  bool start_shard(std::string& error);
  bool seal_shard(std::string& error);
  bool flush_frame(std::string& error);
  std::uint64_t generate_shard_id();

  bool opened_ = false;
  bool ready_ = false;
  std::string dataset_dir_;
  Model model_;
  Sha256Digest model_digest_{};
  std::string model_hex_;
  DatasetManifest manifest_;
  DatasetWriteOptions options_;
  std::unique_ptr<ShardWriter> writer_;
  std::string writer_final_;
  std::string writer_temp_;
  std::string writer_relative_;
  std::uint64_t current_shard_id_ = 0;
  std::vector<Record> frame_;
  PositionKeySet dedup_;
  DatasetWriteStats stats_;
};

}  // namespace arsp
