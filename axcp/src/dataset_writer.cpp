#include "axcp/dataset_writer.hpp"

#include <array>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

#include "axcp/binary.hpp"
#include "axcp/format.hpp"
#include "axcp/manifest.hpp"
#include "axcp/model.hpp"
#include "axcp/record.hpp"
#include "axcp/sha256.hpp"
#include "axcp/shard.hpp"
#include "axcp/text.hpp"

namespace fs = std::filesystem;

namespace axcp {

namespace {

std::string format_hex_u64(std::uint64_t value) {
  std::array<std::uint8_t, 8> bytes{};
  for (int index = 0; index < 8; ++index) {
    bytes[static_cast<std::size_t>(index)] = static_cast<std::uint8_t>(
        (value >> (56 - index * 8)) & 0xFFu);
  }
  return to_hex(bytes);
}

}  // namespace

DatasetWriter::DatasetWriter() = default;

DatasetWriter::~DatasetWriter() {
  writer_.reset();
  if (!writer_temp_.empty()) {
    std::error_code remove_error;
    fs::remove(writer_temp_, remove_error);
  }
}

bool DatasetWriter::open(const std::string& dataset_dir, const Model& model,
                         DatasetWriteOptions options, std::string& error) {
  if (opened_) {
    error = "dataset writer is already open";
    return false;
  }
  if (!is_supported_schema(model.schema_id)) {
    error = "unsupported model schema";
    return false;
  }
  if (options.frame_records == 0) {
    error = "frame_records must be nonzero";
    return false;
  }
  dataset_dir_ = dataset_dir;
  model_ = model;
  options_ = std::move(options);
  const std::vector<std::uint8_t> serialized = serialize_model(model_);
  model_digest_ = sha256(serialized);
  model_hex_ = to_hex(model_digest_);
  manifest_ = DatasetManifest{};
  manifest_.schema_id = model_.schema_id;

  const fs::path manifest_path = fs::path(dataset_dir_) / "manifest.json";
  std::error_code ec;
  if (fs::exists(manifest_path, ec)) {
    if (!load_manifest(manifest_path.string(), manifest_, error)) {
      return false;
    }
    if (manifest_.schema_id != model_.schema_id) {
      error = "dataset schema " + std::to_string(manifest_.schema_id) +
              " does not match model schema " +
              std::to_string(model_.schema_id);
      return false;
    }
  }
  frame_.clear();
  dedup_.clear();
  writer_.reset();
  writer_final_.clear();
  writer_temp_.clear();
  writer_relative_.clear();
  current_shard_id_ = 0;
  stats_ = DatasetWriteStats{};
  ready_ = false;
  opened_ = true;
  return true;
}

bool DatasetWriter::ensure_ready(std::string& error) {
  if (ready_) {
    return true;
  }
  const fs::path dataset(dataset_dir_);
  std::error_code ec;
  fs::create_directories(dataset / "shards", ec);
  if (ec) {
    error = "cannot create " + (dataset / "shards").string() + ": " +
            ec.message();
    return false;
  }
  fs::create_directories(dataset / "models", ec);
  if (ec) {
    error = "cannot create " + (dataset / "models").string() + ": " +
            ec.message();
    return false;
  }

  const ModelEntry* existing = nullptr;
  for (const ModelEntry& entry : manifest_.models) {
    if (entry.sha256 == model_hex_) {
      existing = &entry;
      break;
    }
  }
  if (existing != nullptr) {
    const fs::path path = dataset / existing->file;
    Sha256Digest digest{};
    if (!sha256_file(path.string(), digest, error)) {
      return false;
    }
    if (to_hex(digest) != model_hex_) {
      error = path.string() + ": existing model file does not match SHA-256";
      return false;
    }
  } else {
    const std::string relative = "models/" + model_hex_ + ".axcpm";
    const fs::path target = dataset / relative;
    bool write_file = true;
    if (fs::exists(target, ec)) {
      Sha256Digest digest{};
      if (!sha256_file(target.string(), digest, error)) {
        return false;
      }
      if (to_hex(digest) != model_hex_) {
        error = target.string() + ": model file exists with different contents";
        return false;
      }
      write_file = false;
    }
    if (write_file) {
      const std::vector<std::uint8_t> serialized = serialize_model(model_);
      const fs::path temporary = fs::path(target.string() + ".tmp");
      {
        std::ofstream output(temporary, std::ios::binary | std::ios::trunc);
        if (!output) {
          error = "cannot write " + temporary.string();
          return false;
        }
        output.write(reinterpret_cast<const char*>(serialized.data()),
                     static_cast<std::streamsize>(serialized.size()));
        output.flush();
        if (!output) {
          error = "failed while writing " + temporary.string();
          return false;
        }
      }
      std::error_code rename_error;
      fs::rename(temporary, target, rename_error);
      if (rename_error) {
        std::error_code remove_error;
        fs::remove(temporary, remove_error);
        error = "cannot write " + target.string() + ": " +
                rename_error.message();
        return false;
      }
    }
    ModelEntry entry;
    entry.file = relative;
    entry.sha256 = model_hex_;
    entry.bytes = model_file_bytes(model_.schema_id);
    manifest_.models.push_back(std::move(entry));
  }
  ready_ = true;
  return true;
}

std::uint64_t DatasetWriter::generate_shard_id() {
  const auto now = std::chrono::system_clock::now().time_since_epoch();
  std::uint64_t candidate = static_cast<std::uint64_t>(
      std::chrono::duration_cast<std::chrono::nanoseconds>(now).count());
  if (candidate == 0) {
    candidate = 1;
  }
  std::error_code ec;
  while (true) {
    bool duplicate = false;
    for (const ShardEntry& entry : manifest_.shards) {
      if (entry.shard_id == candidate) {
        duplicate = true;
        break;
      }
    }
    if (!duplicate) {
      const fs::path path =
          fs::path(dataset_dir_) / "shards" /
          ("shard-" + format_hex_u64(candidate) + ".axcp");
      if (!fs::exists(path, ec)) {
        return candidate;
      }
    }
    ++candidate;
    if (candidate == 0) {
      candidate = 1;
    }
  }
}

bool DatasetWriter::start_shard(std::string& error) {
  if (!ensure_ready(error)) {
    return false;
  }
  current_shard_id_ = generate_shard_id();
  const std::string name =
      "shard-" + format_hex_u64(current_shard_id_) + ".axcp";
  writer_final_ = (fs::path(dataset_dir_) / "shards" / name).string();
  writer_temp_ = writer_final_ + ".tmp";
  writer_relative_ = "shards/" + name;
  ShardHeader header;
  header.schema_id = model_.schema_id;
  header.nominal_frame_records = options_.frame_records;
  header.shard_id = current_shard_id_;
  header.model_sha256 = model_digest_;
  writer_ = std::make_unique<ShardWriter>();
  if (!writer_->open(writer_temp_, header, error)) {
    writer_.reset();
    return false;
  }
  return true;
}

bool DatasetWriter::seal_shard(std::string& error) {
  if (!writer_) {
    return true;
  }
  if (!writer_->finish(error)) {
    return false;
  }
  const std::uint64_t positions = writer_->record_count();
  const std::uint32_t frames = writer_->frame_count();
  writer_.reset();
  Sha256Digest digest{};
  if (!sha256_file(writer_temp_, digest, error)) {
    return false;
  }
  std::error_code size_error;
  const std::uintmax_t bytes = fs::file_size(writer_temp_, size_error);
  if (size_error) {
    error = "cannot size " + writer_temp_;
    return false;
  }
  std::error_code rename_error;
  fs::rename(writer_temp_, writer_final_, rename_error);
  if (rename_error) {
    error = "cannot publish " + writer_final_ + ": " +
            rename_error.message();
    return false;
  }
  ShardEntry entry;
  entry.file = writer_relative_;
  entry.sha256 = to_hex(digest);
  entry.bytes = static_cast<std::uint64_t>(bytes);
  entry.positions = positions;
  entry.frames = frames;
  entry.shard_id = current_shard_id_;
  entry.model = model_hex_;
  manifest_.shards.push_back(entry);
  recompute_manifest_positions(manifest_);
  const fs::path manifest_path = fs::path(dataset_dir_) / "manifest.json";
  if (!save_manifest(manifest_path.string(), manifest_, error)) {
    return false;
  }
  stats_.appended_positions += positions;
  stats_.appended_bytes += entry.bytes;
  ++stats_.appended_shards;
  if (options_.on_shard_sealed) {
    options_.on_shard_sealed(entry);
  }
  return true;
}

bool DatasetWriter::flush_frame(std::string& error) {
  if (frame_.empty()) {
    return true;
  }
  if (!writer_) {
    if (!start_shard(error)) {
      return false;
    }
  } else if (options_.shard_bytes > 0 &&
             writer_->bytes_written() >= options_.shard_bytes) {
    if (!seal_shard(error)) {
      return false;
    }
    if (!start_shard(error)) {
      return false;
    }
    if (options_.dedup == DedupMode::Shard) {
      dedup_.clear();
      for (const Record& record : frame_) {
        dedup_.insert(record);
      }
    }
  }
  if (!writer_->write_frame(frame_, model_, error)) {
    return false;
  }
  frame_.clear();
  if (options_.dedup == DedupMode::Frame) {
    dedup_.clear();
  }
  return true;
}

bool DatasetWriter::add(const Record& record, std::string& error) {
  if (!opened_) {
    error = "dataset writer is not open";
    return false;
  }
  if (!validate_record(record, error)) {
    return false;
  }
  if (!record_supported_by_schema(record, model_.schema_id)) {
    error = "missing score is not supported by schema " +
            std::to_string(model_.schema_id);
    return false;
  }
  ++stats_.input_positions;
  if (options_.dedup != DedupMode::None && !dedup_.insert(record)) {
    ++stats_.skipped_duplicates;
    return true;
  }
  frame_.push_back(record);
  if (frame_.size() >= options_.frame_records) {
    return flush_frame(error);
  }
  return true;
}

bool DatasetWriter::finish(std::string& error) {
  if (!opened_) {
    error = "dataset writer is not open";
    return false;
  }
  if (!frame_.empty() && !flush_frame(error)) {
    return false;
  }
  if (!seal_shard(error)) {
    return false;
  }
  if (stats_.appended_shards == 0) {
    error = "no positions were written";
    return false;
  }
  opened_ = false;
  return true;
}

}  // namespace axcp
