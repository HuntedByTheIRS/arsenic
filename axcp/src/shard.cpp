#include "axcp/shard.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <span>
#include <string>
#include <system_error>
#include <vector>

#include "axcp/binary.hpp"
#include "axcp/format.hpp"
#include "axcp/frame.hpp"
#include "axcp/model.hpp"
#include "axcp/record.hpp"

namespace axcp {

namespace {

std::vector<std::uint8_t> read_exact(std::ifstream& input, std::uint64_t offset,
                                     std::uint64_t length, bool& ok) {
  std::vector<std::uint8_t> bytes(static_cast<std::size_t>(length));
  input.clear();
  input.seekg(static_cast<std::streamoff>(offset), std::ios::beg);
  if (!input) {
    ok = false;
    return {};
  }
  if (length > 0) {
    input.read(reinterpret_cast<char*>(bytes.data()),
               static_cast<std::streamsize>(length));
    if (!input) {
      ok = false;
      return {};
    }
  }
  ok = true;
  return bytes;
}

}  // namespace

std::array<std::uint8_t, kShardHeaderBytes> serialize_shard_header(
    const ShardHeader& header) {
  Bytes out;
  out.reserve(kShardHeaderBytes);
  append_bytes(out, kShardMagic);
  append_u16(out, header.version);
  append_u16(out, static_cast<std::uint16_t>(kShardHeaderBytes));
  append_u16(out, header.schema_id);
  append_u16(out, header.flags);
  append_u32(out, header.nominal_frame_records);
  append_u64(out, header.shard_id);
  append_bytes(out, header.model_sha256);
  append_u64(out, 0);
  std::array<std::uint8_t, kShardHeaderBytes> result{};
  for (std::size_t index = 0; index < result.size() && index < out.size();
       ++index) {
    result[index] = out[index];
  }
  return result;
}

bool parse_shard_header(std::span<const std::uint8_t> bytes,
                        ShardHeader& header, std::string& error) {
  if (bytes.size() < kShardHeaderBytes) {
    error = "shard header is truncated";
    return false;
  }
  for (std::size_t index = 0; index < kShardMagic.size(); ++index) {
    if (bytes[index] != kShardMagic[index]) {
      error = "shard file has invalid magic";
      return false;
    }
  }
  std::size_t offset = kShardMagic.size();
  std::uint16_t header_bytes = 0;
  ShardHeader parsed;
  if (!read_u16(bytes, offset, parsed.version) ||
      !read_u16(bytes, offset, header_bytes) ||
      !read_u16(bytes, offset, parsed.schema_id) ||
      !read_u16(bytes, offset, parsed.flags) ||
      !read_u32(bytes, offset, parsed.nominal_frame_records) ||
      !read_u64(bytes, offset, parsed.shard_id)) {
    error = "shard header fields are truncated";
    return false;
  }
  if (parsed.version != kFormatVersion) {
    error = "unsupported shard version " + std::to_string(parsed.version);
    return false;
  }
  if (header_bytes != kShardHeaderBytes ||
      !is_supported_schema(parsed.schema_id) || parsed.flags != 0) {
    error = "invalid shard header fields";
    return false;
  }
  if (parsed.shard_id == 0) {
    error = "shard id is zero";
    return false;
  }
  if (offset + parsed.model_sha256.size() > bytes.size()) {
    error = "shard model hash is truncated";
    return false;
  }
  for (std::size_t index = 0; index < parsed.model_sha256.size(); ++index) {
    parsed.model_sha256[index] = bytes[offset++];
  }
  std::uint64_t reserved = 0;
  if (!read_u64(bytes, offset, reserved) || reserved != 0) {
    error = "shard reserved header field is invalid";
    return false;
  }
  if (offset != kShardHeaderBytes) {
    error = "shard header byte count is invalid";
    return false;
  }
  header = parsed;
  return true;
}

ShardWriter::~ShardWriter() {
  if (output_.is_open()) {
    output_.close();
  }
}

bool ShardWriter::open(const std::string& path, const ShardHeader& header,
                       std::string& error) {
  if (open_) {
    error = "shard writer is already open";
    return false;
  }
  if (header.version != kFormatVersion ||
      !is_supported_schema(header.schema_id) || header.flags != 0 ||
      header.shard_id == 0 || header.nominal_frame_records == 0) {
    error = "invalid shard header";
    return false;
  }
  output_.open(path, std::ios::binary | std::ios::trunc);
  if (!output_) {
    error = "cannot write " + path;
    return false;
  }
  header_ = header;
  const auto header_bytes = serialize_shard_header(header);
  output_.write(reinterpret_cast<const char*>(header_bytes.data()),
                static_cast<std::streamsize>(header_bytes.size()));
  if (!output_) {
    error = "failed while writing " + path;
    return false;
  }
  offset_ = kShardHeaderBytes;
  record_count_ = 0;
  directory_.clear();
  open_ = true;
  finished_ = false;
  return true;
}

bool ShardWriter::write_frame(std::span<const Record> records,
                              const Model& model, std::string& error) {
  if (!open_ || finished_) {
    error = "shard writer is not open";
    return false;
  }
  if (model.schema_id != header_.schema_id) {
    error = "model schema does not match shard schema";
    return false;
  }
  EncodedFrame frame;
  if (!encode_frame(records, model, frame, error)) {
    return false;
  }
  return write_encoded_frame(frame, error);
}

bool ShardWriter::write_encoded_frame(const EncodedFrame& frame,
                                      std::string& error) {
  if (!open_ || finished_) {
    error = "shard writer is not open";
    return false;
  }
  if (frame.record_count == 0 || frame.bytes.empty()) {
    error = "encoded frame is empty";
    return false;
  }
  if (frame.bytes.size() > 0xFFFFFFFFu) {
    error = "frame is too large";
    return false;
  }
  if (offset_ > 0xFFFFFFFFFFFFFFFFu - frame.bytes.size()) {
    error = "shard is too large";
    return false;
  }
  output_.write(reinterpret_cast<const char*>(frame.bytes.data()),
                static_cast<std::streamsize>(frame.bytes.size()));
  if (!output_) {
    error = "failed while writing frame";
    return false;
  }
  FrameDirectoryEntry entry;
  entry.frame_offset = offset_;
  entry.frame_bytes = static_cast<std::uint32_t>(frame.bytes.size());
  entry.record_count = frame.record_count;
  directory_.push_back(entry);
  offset_ += frame.bytes.size();
  record_count_ += frame.record_count;
  return true;
}

bool ShardWriter::finish(std::string& error) {
  if (!open_ || finished_) {
    error = "shard writer is not open";
    return false;
  }
  if (directory_.empty()) {
    error = "shard has no frames";
    return false;
  }
  Bytes footer;
  footer.reserve(directory_.size() * kDirectoryEntryBytes +
                 kShardTrailerBytes);
  for (const FrameDirectoryEntry& entry : directory_) {
    append_u64(footer, entry.frame_offset);
    append_u32(footer, entry.frame_bytes);
    append_u32(footer, entry.record_count);
  }
  const std::uint64_t directory_offset = offset_;
  append_u64(footer, record_count_);
  append_u32(footer, static_cast<std::uint32_t>(directory_.size()));
  append_u32(footer, 0);
  append_u64(footer, directory_offset);
  append_bytes(footer, kShardEndMagic);
  output_.write(reinterpret_cast<const char*>(footer.data()),
                static_cast<std::streamsize>(footer.size()));
  output_.flush();
  if (!output_) {
    error = "failed while writing shard footer";
    return false;
  }
  output_.close();
  open_ = false;
  finished_ = true;
  return true;
}

bool ShardReader::open(const std::string& path, std::string& error) {
  input_.open(path, std::ios::binary);
  if (!input_) {
    error = "cannot read " + path;
    return false;
  }
  std::error_code size_error;
  const std::uintmax_t size = std::filesystem::file_size(path, size_error);
  if (size_error) {
    error = "cannot size " + path;
    return false;
  }
  file_size_ = static_cast<std::uint64_t>(size);
  if (file_size_ < kShardHeaderBytes + kDirectoryEntryBytes +
                       kShardTrailerBytes) {
    error = "shard file is too short";
    return false;
  }

  bool ok = false;
  const std::vector<std::uint8_t> header_bytes =
      read_exact(input_, 0, kShardHeaderBytes, ok);
  if (!ok) {
    error = "cannot read shard header";
    return false;
  }
  if (!parse_shard_header(header_bytes, header_, error)) {
    return false;
  }

  const std::vector<std::uint8_t> trailer_bytes =
      read_exact(input_, file_size_ - kShardTrailerBytes, kShardTrailerBytes,
                 ok);
  if (!ok) {
    error = "cannot read shard trailer";
    return false;
  }
  std::size_t offset = 0;
  std::uint64_t trailer_records = 0;
  std::uint32_t frame_count = 0;
  std::uint32_t trailer_flags = 0;
  std::uint64_t directory_offset = 0;
  if (!read_u64(trailer_bytes, offset, trailer_records) ||
      !read_u32(trailer_bytes, offset, frame_count) ||
      !read_u32(trailer_bytes, offset, trailer_flags) ||
      !read_u64(trailer_bytes, offset, directory_offset)) {
    error = "shard trailer is truncated";
    return false;
  }
  for (std::size_t index = 0; index < kShardEndMagic.size(); ++index) {
    if (trailer_bytes[24 + index] != kShardEndMagic[index]) {
      error = "shard file has invalid end magic";
      return false;
    }
  }
  if (trailer_flags != 0 || frame_count == 0 || directory_offset < 64 ||
      directory_offset > file_size_) {
    error = "invalid shard trailer fields";
    return false;
  }
  const std::uint64_t expected_size =
      directory_offset +
      static_cast<std::uint64_t>(frame_count) * kDirectoryEntryBytes +
      kShardTrailerBytes;
  if (expected_size != file_size_) {
    error = "shard footer size does not match file size";
    return false;
  }

  const std::uint64_t directory_bytes =
      static_cast<std::uint64_t>(frame_count) * kDirectoryEntryBytes;
  const std::vector<std::uint8_t> directory_data =
      read_exact(input_, directory_offset, directory_bytes, ok);
  if (!ok) {
    error = "cannot read frame directory";
    return false;
  }

  directory_.clear();
  directory_.reserve(frame_count);
  std::size_t directory_cursor = 0;
  std::uint64_t expected_offset = kShardHeaderBytes;
  std::uint64_t observed_records = 0;
  const std::uint64_t minimum_frame_bytes =
      header_.schema_id == kSchemaIdV4
          ? frame_header_bytes(kFrameColumnCountV4)
          : kFrameHeaderBytes;
  for (std::uint32_t index = 0; index < frame_count; ++index) {
    FrameDirectoryEntry entry;
    if (!read_u64(directory_data, directory_cursor, entry.frame_offset) ||
        !read_u32(directory_data, directory_cursor, entry.frame_bytes) ||
        !read_u32(directory_data, directory_cursor, entry.record_count)) {
      error = "frame directory entry is truncated";
      return false;
    }
    if (entry.frame_offset != expected_offset ||
        entry.frame_bytes < minimum_frame_bytes || entry.record_count == 0 ||
        entry.frame_offset > directory_offset ||
        entry.frame_bytes > directory_offset - entry.frame_offset) {
      error = "frame directory entry is invalid";
      return false;
    }
    expected_offset = entry.frame_offset + entry.frame_bytes;
    observed_records += entry.record_count;
    directory_.push_back(entry);
  }
  if (expected_offset != directory_offset ||
      observed_records != trailer_records) {
    error = "shard directory does not match trailer counts";
    return false;
  }
  record_count_ = trailer_records;
  return true;
}

bool ShardReader::read_frame(std::uint32_t index, const Model& model,
                             std::vector<Record>& records,
                             std::string& error) {
  if (index >= directory_.size()) {
    error = "frame index is out of range";
    return false;
  }
  if (model.schema_id != header_.schema_id) {
    error = "model schema does not match shard schema";
    return false;
  }
  const FrameDirectoryEntry& entry = directory_[index];
  bool ok = false;
  const std::vector<std::uint8_t> bytes =
      read_exact(input_, entry.frame_offset, entry.frame_bytes, ok);
  if (!ok) {
    error = "cannot read frame " + std::to_string(index);
    return false;
  }
  if (!decode_frame(bytes, model, records, error)) {
    error = "frame " + std::to_string(index) + ": " + error;
    return false;
  }
  if (records.size() != entry.record_count) {
    error = "frame " + std::to_string(index) +
            ": record count does not match directory";
    return false;
  }
  return true;
}

}  // namespace axcp
