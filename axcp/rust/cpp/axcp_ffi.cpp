#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <memory>
#include <new>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

#include "axcp/bullet.hpp"
#include "axcp/dataset_writer.hpp"
#include "axcp/format.hpp"
#include "axcp/frame.hpp"
#include "axcp/manifest.hpp"
#include "axcp/model.hpp"
#include "axcp/record.hpp"
#include "axcp/sequence.hpp"
#include "axcp/sha256.hpp"
#include "axcp/shard.hpp"
#include "axcp/text.hpp"

struct AxcpRecord {
  std::uint8_t board[64];
  bool has_score;
  std::int32_t score;
  std::uint16_t result_basis;
  std::uint8_t castling;
  std::int8_t ep_file;
  bool has_original_fen;
  bool original_black_to_move;
  std::uint8_t original_castling;
  std::uint8_t original_ep;
  std::uint32_t halfmove_clock;
  std::uint32_t fullmove_number;
};

static_assert(sizeof(bool) == 1);
static_assert(std::is_trivially_copyable_v<axcp::Record>);
static_assert(sizeof(AxcpRecord) == sizeof(axcp::Record));
static_assert(offsetof(AxcpRecord, board) == offsetof(axcp::Record, board));
static_assert(offsetof(AxcpRecord, has_score) ==
              offsetof(axcp::Record, has_score));
static_assert(offsetof(AxcpRecord, score) == offsetof(axcp::Record, score));
static_assert(offsetof(AxcpRecord, result_basis) ==
              offsetof(axcp::Record, result_basis));
static_assert(offsetof(AxcpRecord, castling) ==
              offsetof(axcp::Record, castling));
static_assert(offsetof(AxcpRecord, ep_file) == offsetof(axcp::Record, ep_file));
static_assert(offsetof(AxcpRecord, has_original_fen) ==
              offsetof(axcp::Record, has_original_fen));
static_assert(offsetof(AxcpRecord, original_black_to_move) ==
              offsetof(axcp::Record, original_black_to_move));
static_assert(offsetof(AxcpRecord, original_castling) ==
              offsetof(axcp::Record, original_castling));
static_assert(offsetof(AxcpRecord, original_ep) ==
              offsetof(axcp::Record, original_ep));
static_assert(offsetof(AxcpRecord, halfmove_clock) ==
              offsetof(axcp::Record, halfmove_clock));
static_assert(offsetof(AxcpRecord, fullmove_number) ==
              offsetof(axcp::Record, fullmove_number));

struct AxcpShardHeader {
  std::uint16_t version;
  std::uint16_t schema_id;
  std::uint16_t flags;
  std::uint32_t nominal_frame_records;
  std::uint64_t shard_id;
  std::uint8_t model_sha256[32];
};

struct AxcpFrameDirectoryEntry {
  std::uint64_t frame_offset;
  std::uint32_t frame_bytes;
  std::uint32_t record_count;
};

static_assert(sizeof(AxcpFrameDirectoryEntry) ==
              sizeof(axcp::FrameDirectoryEntry));
static_assert(offsetof(AxcpFrameDirectoryEntry, frame_offset) ==
              offsetof(axcp::FrameDirectoryEntry, frame_offset));
static_assert(offsetof(AxcpFrameDirectoryEntry, frame_bytes) ==
              offsetof(axcp::FrameDirectoryEntry, frame_bytes));
static_assert(offsetof(AxcpFrameDirectoryEntry, record_count) ==
              offsetof(axcp::FrameDirectoryEntry, record_count));

struct AxcpDatasetOptions {
  std::uint32_t frame_records;
  std::uint64_t shard_bytes;
  std::uint8_t dedup;
};

struct AxcpDatasetWriteStats {
  std::uint64_t input_positions;
  std::uint64_t appended_positions;
  std::uint64_t appended_bytes;
  std::uint64_t skipped_duplicates;
  std::uint32_t appended_shards;
};

struct AxcpModelEntry {
  char *file;
  char *sha256;
  std::uint64_t bytes;
};

struct AxcpShardEntry {
  char *file;
  char *sha256;
  std::uint64_t bytes;
  std::uint64_t positions;
  std::uint32_t frames;
  std::uint64_t shard_id;
  char *model;
};

struct AxcpManifest {
  char *format;
  std::uint16_t version;
  std::uint16_t schema_id;
  std::uint64_t positions;
  AxcpModelEntry *models;
  std::size_t model_count;
  AxcpShardEntry *shards;
  std::size_t shard_count;
};

namespace {

void clear_error(char **error) {
  if (error != nullptr) {
    *error = nullptr;
  }
}

void set_error(char **error, const std::string &message) {
  if (error == nullptr) {
    return;
  }
  const std::size_t size = message.size();
  char *copy = static_cast<char *>(std::malloc(size + 1));
  if (copy == nullptr) {
    *error = nullptr;
    return;
  }
  if (size != 0) {
    std::memcpy(copy, message.data(), size);
  }
  copy[size] = '\0';
  *error = copy;
}

template <typename Result, typename Function>
Result guarded(char **error, Result failure, Function &&function) {
  clear_error(error);
  try {
    return function();
  } catch (const std::exception &exception) {
    set_error(error, exception.what());
    return failure;
  } catch (...) {
    set_error(error, "unknown C++ exception");
    return failure;
  }
}

const axcp::Model *as_model(const void *model) {
  return static_cast<const axcp::Model *>(model);
}

axcp::Model *as_model_mut(void *model) {
  return static_cast<axcp::Model *>(model);
}

axcp::Record copy_record(const AxcpRecord &record) {
  axcp::Record result;
  std::copy(record.board, record.board + 64, result.board.begin());
  result.has_score = record.has_score;
  result.score = record.score;
  result.result_basis = record.result_basis;
  result.castling = record.castling;
  result.ep_file = record.ep_file;
  result.has_original_fen = record.has_original_fen;
  result.original_black_to_move = record.original_black_to_move;
  result.original_castling = record.original_castling;
  result.original_ep = record.original_ep;
  result.halfmove_clock = record.halfmove_clock;
  result.fullmove_number = record.fullmove_number;
  return result;
}

std::vector<axcp::Record> copy_record_slice(const AxcpRecord *records,
                                            std::size_t count) {
  std::vector<axcp::Record> result;
  result.reserve(count);
  for (std::size_t index = 0; index < count; ++index) {
    result.push_back(copy_record(records[index]));
  }
  return result;
}

AxcpRecord to_c_record(const axcp::Record &record) {
  AxcpRecord result{};
  std::copy(record.board.begin(), record.board.end(), result.board);
  result.has_score = record.has_score;
  result.score = record.score;
  result.result_basis = record.result_basis;
  result.castling = record.castling;
  result.ep_file = record.ep_file;
  result.has_original_fen = record.has_original_fen;
  result.original_black_to_move = record.original_black_to_move;
  result.original_castling = record.original_castling;
  result.original_ep = record.original_ep;
  result.halfmove_clock = record.halfmove_clock;
  result.fullmove_number = record.fullmove_number;
  return result;
}

int copy_bytes(const std::uint8_t *data, std::size_t length, std::uint8_t **out,
               std::size_t *out_len, char **error) {
  if (out == nullptr || out_len == nullptr) {
    set_error(error, "output pointer is null");
    return 1;
  }
  *out = nullptr;
  *out_len = 0;
  if (length == 0) {
    return 0;
  }
  void *block = std::malloc(length);
  if (block == nullptr) {
    set_error(error, "out of memory");
    return 1;
  }
  std::memcpy(block, data, length);
  *out = static_cast<std::uint8_t *>(block);
  *out_len = length;
  return 0;
}

int copy_string(const std::string &value, std::uint8_t **out,
                std::size_t *out_len, char **error) {
  return copy_bytes(reinterpret_cast<const std::uint8_t *>(value.data()),
                    value.size(), out, out_len, error);
}

int copy_records(const std::vector<axcp::Record> &records, AxcpRecord **out,
                 std::size_t *out_len, char **error) {
  if (out == nullptr || out_len == nullptr) {
    set_error(error, "output pointer is null");
    return 1;
  }
  *out = nullptr;
  *out_len = 0;
  if (records.empty()) {
    return 0;
  }
  AxcpRecord *block = static_cast<AxcpRecord *>(
      std::malloc(records.size() * sizeof(AxcpRecord)));
  if (block == nullptr) {
    set_error(error, "out of memory");
    return 1;
  }
  for (std::size_t index = 0; index < records.size(); ++index) {
    block[index] = to_c_record(records[index]);
  }
  *out = block;
  *out_len = records.size();
  return 0;
}

char *duplicate_string(const std::string &value) {
  char *copy = static_cast<char *>(std::malloc(value.size() + 1));
  if (copy == nullptr) {
    return nullptr;
  }
  if (!value.empty()) {
    std::memcpy(copy, value.data(), value.size());
  }
  copy[value.size()] = '\0';
  return copy;
}

bool require_string(char *&destination, const std::string &value,
                    char **error) {
  destination = duplicate_string(value);
  if (destination == nullptr) {
    set_error(error, "out of memory");
    return false;
  }
  return true;
}

void clear_manifest(AxcpManifest *manifest) {
  if (manifest == nullptr) {
    return;
  }
  std::free(manifest->format);
  manifest->format = nullptr;
  if (manifest->models != nullptr) {
    for (std::size_t index = 0; index < manifest->model_count; ++index) {
      std::free(manifest->models[index].file);
      std::free(manifest->models[index].sha256);
    }
    std::free(manifest->models);
    manifest->models = nullptr;
  }
  manifest->model_count = 0;
  if (manifest->shards != nullptr) {
    for (std::size_t index = 0; index < manifest->shard_count; ++index) {
      std::free(manifest->shards[index].file);
      std::free(manifest->shards[index].sha256);
      std::free(manifest->shards[index].model);
    }
    std::free(manifest->shards);
    manifest->shards = nullptr;
  }
  manifest->shard_count = 0;
  manifest->version = 0;
  manifest->schema_id = 0;
  manifest->positions = 0;
}

AxcpShardHeader to_c_header(const axcp::ShardHeader &header) {
  AxcpShardHeader result{};
  result.version = header.version;
  result.schema_id = header.schema_id;
  result.flags = header.flags;
  result.nominal_frame_records = header.nominal_frame_records;
  result.shard_id = header.shard_id;
  std::memcpy(result.model_sha256, header.model_sha256.data(),
              header.model_sha256.size());
  return result;
}

axcp::ShardHeader from_c_header(const AxcpShardHeader &header) {
  axcp::ShardHeader result;
  result.version = header.version;
  result.schema_id = header.schema_id;
  result.flags = header.flags;
  result.nominal_frame_records = header.nominal_frame_records;
  result.shard_id = header.shard_id;
  std::memcpy(result.model_sha256.data(), header.model_sha256,
              result.model_sha256.size());
  return result;
}

} // namespace

extern "C" {

void axcp_free(void *pointer) { std::free(pointer); }

void axcp_error_free(char *pointer) { std::free(pointer); }

void *axcp_model_new(std::uint16_t schema, char **error) {
  return guarded<void *>(error, nullptr, [&]() -> void * {
    if (!axcp::is_supported_schema(schema)) {
      set_error(error, "unsupported schema");
      return nullptr;
    }
    return new axcp::Model(schema);
  });
}

void *axcp_model_parse(const std::uint8_t *data, std::size_t length,
                       char **error) {
  return guarded<void *>(error, nullptr, [&]() -> void * {
    if (data == nullptr && length != 0) {
      set_error(error, "model data pointer is null");
      return nullptr;
    }
    axcp::Model model;
    std::string message;
    if (!axcp::parse_model(std::span<const std::uint8_t>(data, length), model,
                           message)) {
      set_error(error, message);
      return nullptr;
    }
    return new axcp::Model(std::move(model));
  });
}

void *axcp_model_clone(const void *model, char **error) {
  return guarded<void *>(error, nullptr, [&]() -> void * {
    if (model == nullptr) {
      set_error(error, "model is null");
      return nullptr;
    }
    return new axcp::Model(*as_model(model));
  });
}

void axcp_model_free(void *model) { delete as_model_mut(model); }

std::uint16_t axcp_model_schema(const void *model) {
  return as_model(model)->schema_id;
}

int axcp_model_serialize(const void *model, std::uint8_t **out,
                         std::size_t *out_len, char **error) {
  return guarded<int>(error, 1, [&]() -> int {
    if (model == nullptr) {
      set_error(error, "model is null");
      return 1;
    }
    const std::vector<std::uint8_t> bytes =
        axcp::serialize_model(*as_model(model));
    return copy_bytes(bytes.data(), bytes.size(), out, out_len, error);
  });
}

int axcp_model_save(const void *model, const char *path, char **error) {
  return guarded<int>(error, 1, [&]() -> int {
    if (model == nullptr || path == nullptr) {
      set_error(error, "model or path is null");
      return 1;
    }
    std::string message;
    if (!axcp::save_model_file(path, *as_model(model), message)) {
      set_error(error, message);
      return 1;
    }
    return 0;
  });
}

int axcp_model_sha256(const void *model, std::uint8_t out[32], char **error) {
  return guarded<int>(error, 1, [&]() -> int {
    if (model == nullptr || out == nullptr) {
      set_error(error, "model or output is null");
      return 1;
    }
    const axcp::Sha256Digest digest = axcp::model_sha256(*as_model(model));
    std::memcpy(out, digest.data(), digest.size());
    return 0;
  });
}

void *axcp_trainer_new(std::uint16_t schema, char **error) {
  return guarded<void *>(error, nullptr, [&]() -> void * {
    if (!axcp::is_supported_schema(schema)) {
      set_error(error, "unsupported schema");
      return nullptr;
    }
    return new axcp::ModelTrainer(schema);
  });
}

void axcp_trainer_free(void *trainer) {
  delete static_cast<axcp::ModelTrainer *>(trainer);
}

int axcp_trainer_add(void *trainer, const AxcpRecord *record, char **error) {
  return guarded<int>(error, 1, [&]() -> int {
    if (trainer == nullptr || record == nullptr) {
      set_error(error, "trainer or record is null");
      return 1;
    }
    std::string message;
    const axcp::Record value = copy_record(*record);
    if (!axcp::validate_record(value, message)) {
      set_error(error, message);
      return 1;
    }
    static_cast<axcp::ModelTrainer *>(trainer)->add(value);
    return 0;
  });
}

int axcp_trainer_add_many(void *trainer, const AxcpRecord *records,
                          std::size_t count, char **error) {
  return guarded<int>(error, 1, [&]() -> int {
    if (trainer == nullptr || (records == nullptr && count != 0)) {
      set_error(error, "trainer or records is null");
      return 1;
    }
    auto *target = static_cast<axcp::ModelTrainer *>(trainer);
    const std::vector<axcp::Record> values = copy_record_slice(records, count);
    for (std::size_t index = 0; index < count; ++index) {
      std::string message;
      if (!axcp::validate_record(values[index], message)) {
        set_error(error, "record " + std::to_string(index) + ": " + message);
        return 1;
      }
      target->add(values[index]);
    }
    return 0;
  });
}

void *axcp_trainer_finish(void *trainer, char **error) {
  return guarded<void *>(error, nullptr, [&]() -> void * {
    if (trainer == nullptr) {
      set_error(error, "trainer is null");
      return nullptr;
    }
    axcp::Model model = static_cast<axcp::ModelTrainer *>(trainer)->finish();
    return new axcp::Model(std::move(model));
  });
}

int axcp_record_parse(const std::uint8_t *line, std::size_t length,
                      std::uint8_t preserve, AxcpRecord *out, char **error) {
  return guarded<int>(error, 1, [&]() -> int {
    if (out == nullptr || (line == nullptr && length != 0)) {
      set_error(error, "record parse input or output is null");
      return 1;
    }
    axcp::Record record;
    std::string message;
    const std::string_view text(reinterpret_cast<const char *>(line), length);
    if (!axcp::parse_text_line(text, record, message, preserve != 0)) {
      set_error(error, message);
      return 1;
    }
    std::memcpy(out, &record, sizeof(AxcpRecord));
    return 0;
  });
}

int axcp_record_validate(const AxcpRecord *record, char **error) {
  return guarded<int>(error, 1, [&]() -> int {
    if (record == nullptr) {
      set_error(error, "record is null");
      return 1;
    }
    std::string message;
    if (!axcp::validate_record(copy_record(*record), message)) {
      set_error(error, message);
      return 1;
    }
    return 0;
  });
}

std::uint8_t axcp_record_supported(const AxcpRecord *record,
                                   std::uint16_t schema) {
  if (record == nullptr) {
    return 0;
  }
  return axcp::record_supported_by_schema(copy_record(*record), schema) ? 1 : 0;
}

int axcp_record_format_fen(const AxcpRecord *record, std::uint8_t **out,
                           std::size_t *out_len, char **error) {
  return guarded<int>(error, 1, [&]() -> int {
    if (record == nullptr) {
      set_error(error, "record is null");
      return 1;
    }
    const std::string text = axcp::format_fen(copy_record(*record));
    return copy_string(text, out, out_len, error);
  });
}

int axcp_record_format_text(const AxcpRecord *record, std::uint8_t **out,
                            std::size_t *out_len, char **error) {
  return guarded<int>(error, 1, [&]() -> int {
    if (record == nullptr) {
      set_error(error, "record is null");
      return 1;
    }
    const std::string text = axcp::format_text_line(copy_record(*record));
    return copy_string(text, out, out_len, error);
  });
}

int axcp_encode_frame(const AxcpRecord *records, std::size_t count,
                      const void *model, std::uint8_t **out,
                      std::size_t *out_len, char **error) {
  return guarded<int>(error, 1, [&]() -> int {
    if ((records == nullptr && count != 0) || model == nullptr) {
      set_error(error, "frame input or model is null");
      return 1;
    }
    axcp::EncodedFrame frame;
    std::string message;
    const std::vector<axcp::Record> input = copy_record_slice(records, count);
    if (!axcp::encode_frame(input, *as_model(model), frame, message)) {
      set_error(error, message);
      return 1;
    }
    return copy_bytes(frame.bytes.data(), frame.bytes.size(), out, out_len,
                      error);
  });
}

int axcp_decode_frame(const std::uint8_t *data, std::size_t length,
                      const void *model, AxcpRecord **out, std::size_t *out_len,
                      char **error) {
  return guarded<int>(error, 1, [&]() -> int {
    if ((data == nullptr && length != 0) || model == nullptr) {
      set_error(error, "frame input or model is null");
      return 1;
    }
    std::vector<axcp::Record> records;
    std::string message;
    if (!axcp::decode_frame(std::span<const std::uint8_t>(data, length),
                            *as_model(model), records, message)) {
      set_error(error, message);
      return 1;
    }
    return copy_records(records, out, out_len, error);
  });
}

int axcp_encode_sequence_frame(const AxcpRecord *records, std::size_t count,
                               const void *model, std::uint8_t **out,
                               std::size_t *out_len, char **error) {
  return guarded<int>(error, 1, [&]() -> int {
    if ((records == nullptr && count != 0) || model == nullptr) {
      set_error(error, "frame input or model is null");
      return 1;
    }
    axcp::EncodedFrame frame;
    std::string message;
    const std::vector<axcp::Record> input = copy_record_slice(records, count);
    if (!axcp::encode_sequence_frame(input, *as_model(model), frame, message)) {
      set_error(error, message);
      return 1;
    }
    return copy_bytes(frame.bytes.data(), frame.bytes.size(), out, out_len,
                      error);
  });
}

int axcp_decode_sequence_frame(const std::uint8_t *data, std::size_t length,
                               const void *model, AxcpRecord **out,
                               std::size_t *out_len, char **error) {
  return guarded<int>(error, 1, [&]() -> int {
    if ((data == nullptr && length != 0) || model == nullptr) {
      set_error(error, "frame input or model is null");
      return 1;
    }
    std::vector<axcp::Record> records;
    std::string message;
    if (!axcp::decode_sequence_frame(
            std::span<const std::uint8_t>(data, length), *as_model(model),
            records, message)) {
      set_error(error, message);
      return 1;
    }
    return copy_records(records, out, out_len, error);
  });
}

std::uint8_t axcp_find_sequence_mode(const AxcpRecord *previous,
                                     const AxcpRecord *target) {
  if (previous == nullptr || target == nullptr) {
    return 0;
  }
  return axcp::find_sequence_mode(copy_record(*previous), copy_record(*target));
}

int axcp_encode_bullet(const AxcpRecord *record, std::uint8_t out[32],
                       char **error) {
  return guarded<int>(error, 1, [&]() -> int {
    if (record == nullptr || out == nullptr) {
      set_error(error, "record or output is null");
      return 1;
    }
    std::array<std::uint8_t, axcp::kBulletRecordBytes> bytes{};
    std::string message;
    if (!axcp::encode_bullet_record(copy_record(*record), bytes, message)) {
      set_error(error, message);
      return 1;
    }
    std::memcpy(out, bytes.data(), bytes.size());
    return 0;
  });
}

int axcp_encode_bullet_many(const AxcpRecord *records, std::size_t count,
                            std::uint8_t **out, std::size_t *out_len,
                            char **error) {
  return guarded<int>(error, 1, [&]() -> int {
    if (records == nullptr && count != 0) {
      set_error(error, "records is null");
      return 1;
    }
    std::vector<std::uint8_t> bytes(count * axcp::kBulletRecordBytes);
    const std::vector<axcp::Record> values = copy_record_slice(records, count);
    for (std::size_t index = 0; index < count; ++index) {
      std::array<std::uint8_t, axcp::kBulletRecordBytes> record_bytes{};
      std::string message;
      if (!axcp::encode_bullet_record(values[index], record_bytes, message)) {
        set_error(error, "record " + std::to_string(index) + ": " + message);
        return 1;
      }
      std::memcpy(bytes.data() + index * axcp::kBulletRecordBytes,
                  record_bytes.data(), record_bytes.size());
    }
    return copy_bytes(bytes.data(), bytes.size(), out, out_len, error);
  });
}

int axcp_serialize_shard_header(const AxcpShardHeader *header,
                                std::uint8_t out[64], char **error) {
  return guarded<int>(error, 1, [&]() -> int {
    if (header == nullptr || out == nullptr) {
      set_error(error, "header or output is null");
      return 1;
    }
    const auto bytes = axcp::serialize_shard_header(from_c_header(*header));
    std::memcpy(out, bytes.data(), bytes.size());
    return 0;
  });
}

int axcp_parse_shard_header(const std::uint8_t *bytes, std::size_t length,
                            AxcpShardHeader *out, char **error) {
  return guarded<int>(error, 1, [&]() -> int {
    if ((bytes == nullptr && length != 0) || out == nullptr) {
      set_error(error, "header input or output is null");
      return 1;
    }
    axcp::ShardHeader header;
    std::string message;
    if (!axcp::parse_shard_header(std::span<const std::uint8_t>(bytes, length),
                                  header, message)) {
      set_error(error, message);
      return 1;
    }
    *out = to_c_header(header);
    return 0;
  });
}

void *axcp_shard_writer_new(char **error) {
  return guarded<void *>(error, nullptr,
                         [&]() -> void * { return new axcp::ShardWriter(); });
}

void axcp_shard_writer_free(void *writer) {
  delete static_cast<axcp::ShardWriter *>(writer);
}

int axcp_shard_writer_open(void *writer, const char *path,
                           const AxcpShardHeader *header, char **error) {
  return guarded<int>(error, 1, [&]() -> int {
    if (writer == nullptr || path == nullptr || header == nullptr) {
      set_error(error, "shard writer input is null");
      return 1;
    }
    std::string message;
    if (!static_cast<axcp::ShardWriter *>(writer)->open(
            path, from_c_header(*header), message)) {
      set_error(error, message);
      return 1;
    }
    return 0;
  });
}

int axcp_shard_writer_write_frame(void *writer, const AxcpRecord *records,
                                  std::size_t count, const void *model,
                                  char **error) {
  return guarded<int>(error, 1, [&]() -> int {
    if (writer == nullptr || (records == nullptr && count != 0) ||
        model == nullptr) {
      set_error(error, "shard writer input is null");
      return 1;
    }
    std::string message;
    const std::vector<axcp::Record> input = copy_record_slice(records, count);
    if (!static_cast<axcp::ShardWriter *>(writer)->write_frame(
            input, *as_model(model), message)) {
      set_error(error, message);
      return 1;
    }
    return 0;
  });
}

int axcp_shard_writer_write_encoded_frame(void *writer,
                                          const std::uint8_t *bytes,
                                          std::size_t length,
                                          std::uint32_t record_count,
                                          char **error) {
  return guarded<int>(error, 1, [&]() -> int {
    if (writer == nullptr || (bytes == nullptr && length != 0)) {
      set_error(error, "shard writer input is null");
      return 1;
    }
    axcp::EncodedFrame frame;
    frame.bytes.assign(bytes, bytes + length);
    frame.record_count = record_count;
    std::string message;
    if (!static_cast<axcp::ShardWriter *>(writer)->write_encoded_frame(
            frame, message)) {
      set_error(error, message);
      return 1;
    }
    return 0;
  });
}

int axcp_shard_writer_finish(void *writer, char **error) {
  return guarded<int>(error, 1, [&]() -> int {
    if (writer == nullptr) {
      set_error(error, "shard writer is null");
      return 1;
    }
    std::string message;
    if (!static_cast<axcp::ShardWriter *>(writer)->finish(message)) {
      set_error(error, message);
      return 1;
    }
    return 0;
  });
}

std::uint8_t axcp_shard_writer_is_open(const void *writer) {
  return static_cast<const axcp::ShardWriter *>(writer)->is_open() ? 1 : 0;
}

std::uint8_t axcp_shard_writer_is_finished(const void *writer) {
  return static_cast<const axcp::ShardWriter *>(writer)->is_finished() ? 1 : 0;
}

std::uint32_t axcp_shard_writer_frame_count(const void *writer) {
  return static_cast<const axcp::ShardWriter *>(writer)->frame_count();
}

std::uint64_t axcp_shard_writer_record_count(const void *writer) {
  return static_cast<const axcp::ShardWriter *>(writer)->record_count();
}

std::uint64_t axcp_shard_writer_bytes_written(const void *writer) {
  return static_cast<const axcp::ShardWriter *>(writer)->bytes_written();
}

void *axcp_shard_reader_new(char **error) {
  return guarded<void *>(error, nullptr,
                         [&]() -> void * { return new axcp::ShardReader(); });
}

void axcp_shard_reader_free(void *reader) {
  delete static_cast<axcp::ShardReader *>(reader);
}

int axcp_shard_reader_open(void *reader, const char *path, char **error) {
  return guarded<int>(error, 1, [&]() -> int {
    if (reader == nullptr || path == nullptr) {
      set_error(error, "shard reader or path is null");
      return 1;
    }
    std::string message;
    if (!static_cast<axcp::ShardReader *>(reader)->open(path, message)) {
      set_error(error, message);
      return 1;
    }
    return 0;
  });
}

void axcp_shard_reader_header(const void *reader, AxcpShardHeader *out) {
  if (reader == nullptr || out == nullptr) {
    return;
  }
  *out = to_c_header(static_cast<const axcp::ShardReader *>(reader)->header());
}

std::uint64_t axcp_shard_reader_record_count(const void *reader) {
  return static_cast<const axcp::ShardReader *>(reader)->record_count();
}

std::uint32_t axcp_shard_reader_frame_count(const void *reader) {
  return static_cast<const axcp::ShardReader *>(reader)->frame_count();
}

std::uint64_t axcp_shard_reader_file_size(const void *reader) {
  return static_cast<const axcp::ShardReader *>(reader)->file_size();
}

int axcp_shard_reader_directory(const void *reader,
                                AxcpFrameDirectoryEntry **out,
                                std::size_t *out_len, char **error) {
  return guarded<int>(error, 1, [&]() -> int {
    if (reader == nullptr) {
      set_error(error, "shard reader is null");
      return 1;
    }
    if (out == nullptr || out_len == nullptr) {
      set_error(error, "output pointer is null");
      return 1;
    }
    const auto &directory =
        static_cast<const axcp::ShardReader *>(reader)->directory();
    *out = nullptr;
    *out_len = 0;
    if (directory.empty()) {
      return 0;
    }
    void *block =
        std::malloc(directory.size() * sizeof(AxcpFrameDirectoryEntry));
    if (block == nullptr) {
      set_error(error, "out of memory");
      return 1;
    }
    std::memcpy(block, directory.data(),
                directory.size() * sizeof(AxcpFrameDirectoryEntry));
    *out = static_cast<AxcpFrameDirectoryEntry *>(block);
    *out_len = directory.size();
    return 0;
  });
}

int axcp_shard_reader_read_frame(void *reader, std::uint32_t index,
                                 const void *model, AxcpRecord **out,
                                 std::size_t *out_len, char **error) {
  return guarded<int>(error, 1, [&]() -> int {
    if (reader == nullptr || model == nullptr) {
      set_error(error, "shard reader or model is null");
      return 1;
    }
    std::vector<axcp::Record> records;
    std::string message;
    if (!static_cast<axcp::ShardReader *>(reader)->read_frame(
            index, *as_model(model), records, message)) {
      set_error(error, message);
      return 1;
    }
    return copy_records(records, out, out_len, error);
  });
}

void *axcp_dataset_writer_new(char **error) {
  return guarded<void *>(error, nullptr,
                         [&]() -> void * { return new axcp::DatasetWriter(); });
}

void axcp_dataset_writer_free(void *writer) {
  delete static_cast<axcp::DatasetWriter *>(writer);
}

int axcp_dataset_writer_open(void *writer, const char *directory,
                             const void *model,
                             const AxcpDatasetOptions *options, char **error) {
  return guarded<int>(error, 1, [&]() -> int {
    if (writer == nullptr || directory == nullptr || model == nullptr ||
        options == nullptr) {
      set_error(error, "dataset writer input is null");
      return 1;
    }
    if (options->dedup > 2) {
      set_error(error, "invalid dedup mode");
      return 1;
    }
    axcp::DatasetWriteOptions parsed;
    parsed.frame_records = options->frame_records;
    parsed.shard_bytes = options->shard_bytes;
    parsed.dedup = static_cast<axcp::DedupMode>(options->dedup);
    std::string message;
    if (!static_cast<axcp::DatasetWriter *>(writer)->open(
            directory, *as_model(model), parsed, message)) {
      set_error(error, message);
      return 1;
    }
    return 0;
  });
}

int axcp_dataset_writer_add(void *writer, const AxcpRecord *record,
                            char **error) {
  return guarded<int>(error, 1, [&]() -> int {
    if (writer == nullptr || record == nullptr) {
      set_error(error, "dataset writer or record is null");
      return 1;
    }
    std::string message;
    if (!static_cast<axcp::DatasetWriter *>(writer)->add(copy_record(*record),
                                                         message)) {
      set_error(error, message);
      return 1;
    }
    return 0;
  });
}

int axcp_dataset_writer_add_many(void *writer, const AxcpRecord *records,
                                 std::size_t count, char **error) {
  return guarded<int>(error, 1, [&]() -> int {
    if (writer == nullptr || (records == nullptr && count != 0)) {
      set_error(error, "dataset writer or records is null");
      return 1;
    }
    auto *target = static_cast<axcp::DatasetWriter *>(writer);
    const std::vector<axcp::Record> values = copy_record_slice(records, count);
    for (std::size_t index = 0; index < count; ++index) {
      std::string message;
      if (!target->add(values[index], message)) {
        set_error(error, "record " + std::to_string(index) + ": " + message);
        return 1;
      }
    }
    return 0;
  });
}

int axcp_dataset_writer_add_text(void *writer, const std::uint8_t *line,
                                 std::size_t length, std::uint8_t preserve,
                                 char **error) {
  return guarded<int>(error, 1, [&]() -> int {
    if (writer == nullptr || (line == nullptr && length != 0)) {
      set_error(error, "dataset writer or line is null");
      return 1;
    }
    axcp::Record record;
    std::string message;
    const std::string_view text(reinterpret_cast<const char *>(line), length);
    if (!axcp::parse_text_line(text, record, message, preserve != 0)) {
      set_error(error, message);
      return 1;
    }
    if (!static_cast<axcp::DatasetWriter *>(writer)->add(record, message)) {
      set_error(error, message);
      return 1;
    }
    return 0;
  });
}

int axcp_dataset_writer_finish(void *writer, char **error) {
  return guarded<int>(error, 1, [&]() -> int {
    if (writer == nullptr) {
      set_error(error, "dataset writer is null");
      return 1;
    }
    std::string message;
    if (!static_cast<axcp::DatasetWriter *>(writer)->finish(message)) {
      set_error(error, message);
      return 1;
    }
    return 0;
  });
}

void axcp_dataset_writer_stats(const void *writer, AxcpDatasetWriteStats *out) {
  if (writer == nullptr || out == nullptr) {
    return;
  }
  const axcp::DatasetWriteStats &stats =
      static_cast<const axcp::DatasetWriter *>(writer)->stats();
  out->input_positions = stats.input_positions;
  out->appended_positions = stats.appended_positions;
  out->appended_bytes = stats.appended_bytes;
  out->skipped_duplicates = stats.skipped_duplicates;
  out->appended_shards = stats.appended_shards;
}

std::uint64_t axcp_dataset_writer_dataset_positions(const void *writer) {
  return static_cast<const axcp::DatasetWriter *>(writer)->dataset_positions();
}

std::uint16_t axcp_dataset_writer_schema(const void *writer) {
  return static_cast<const axcp::DatasetWriter *>(writer)->schema_id();
}

int axcp_manifest_load(const char *path, AxcpManifest *out, char **error) {
  return guarded<int>(error, 1, [&]() -> int {
    if (path == nullptr || out == nullptr) {
      set_error(error, "manifest path or output is null");
      return 1;
    }
    axcp::DatasetManifest manifest;
    std::string message;
    if (!axcp::load_manifest(path, manifest, message)) {
      set_error(error, message);
      return 1;
    }
    clear_manifest(out);
    if (!require_string(out->format, manifest.format, error)) {
      return 1;
    }
    out->version = manifest.version;
    out->schema_id = manifest.schema_id;
    out->positions = manifest.positions;
    if (!manifest.models.empty()) {
      out->models = static_cast<AxcpModelEntry *>(
          std::calloc(manifest.models.size(), sizeof(AxcpModelEntry)));
      if (out->models == nullptr) {
        set_error(error, "out of memory");
        clear_manifest(out);
        return 1;
      }
      out->model_count = manifest.models.size();
      for (std::size_t index = 0; index < manifest.models.size(); ++index) {
        AxcpModelEntry &entry = out->models[index];
        if (!require_string(entry.file, manifest.models[index].file, error) ||
            !require_string(entry.sha256, manifest.models[index].sha256,
                            error)) {
          clear_manifest(out);
          return 1;
        }
        entry.bytes = manifest.models[index].bytes;
      }
    }
    if (!manifest.shards.empty()) {
      out->shards = static_cast<AxcpShardEntry *>(
          std::calloc(manifest.shards.size(), sizeof(AxcpShardEntry)));
      if (out->shards == nullptr) {
        set_error(error, "out of memory");
        clear_manifest(out);
        return 1;
      }
      out->shard_count = manifest.shards.size();
      for (std::size_t index = 0; index < manifest.shards.size(); ++index) {
        AxcpShardEntry &entry = out->shards[index];
        const axcp::ShardEntry &source = manifest.shards[index];
        if (!require_string(entry.file, source.file, error) ||
            !require_string(entry.sha256, source.sha256, error) ||
            !require_string(entry.model, source.model, error)) {
          clear_manifest(out);
          return 1;
        }
        entry.bytes = source.bytes;
        entry.positions = source.positions;
        entry.frames = source.frames;
        entry.shard_id = source.shard_id;
      }
    }
    return 0;
  });
}

int axcp_manifest_save(const char *path, const AxcpManifest *manifest,
                       char **error) {
  return guarded<int>(error, 1, [&]() -> int {
    if (path == nullptr || manifest == nullptr) {
      set_error(error, "manifest path or value is null");
      return 1;
    }
    if (manifest->format == nullptr) {
      set_error(error, "manifest format is null");
      return 1;
    }
    axcp::DatasetManifest out;
    out.format = manifest->format;
    out.version = manifest->version;
    out.schema_id = manifest->schema_id;
    out.positions = manifest->positions;
    if (manifest->model_count != 0 && manifest->models == nullptr) {
      set_error(error, "manifest models pointer is null");
      return 1;
    }
    if (manifest->shard_count != 0 && manifest->shards == nullptr) {
      set_error(error, "manifest shards pointer is null");
      return 1;
    }
    out.models.reserve(manifest->model_count);
    for (std::size_t index = 0; index < manifest->model_count; ++index) {
      const AxcpModelEntry &entry = manifest->models[index];
      if (entry.file == nullptr || entry.sha256 == nullptr) {
        set_error(error, "manifest model entry string is null");
        return 1;
      }
      axcp::ModelEntry converted;
      converted.file = entry.file;
      converted.sha256 = entry.sha256;
      converted.bytes = entry.bytes;
      out.models.push_back(std::move(converted));
    }
    out.shards.reserve(manifest->shard_count);
    for (std::size_t index = 0; index < manifest->shard_count; ++index) {
      const AxcpShardEntry &entry = manifest->shards[index];
      if (entry.file == nullptr || entry.sha256 == nullptr ||
          entry.model == nullptr) {
        set_error(error, "manifest shard entry string is null");
        return 1;
      }
      axcp::ShardEntry converted;
      converted.file = entry.file;
      converted.sha256 = entry.sha256;
      converted.bytes = entry.bytes;
      converted.positions = entry.positions;
      converted.frames = entry.frames;
      converted.shard_id = entry.shard_id;
      converted.model = entry.model;
      out.shards.push_back(std::move(converted));
    }
    std::string message;
    if (!axcp::save_manifest(path, out, message)) {
      set_error(error, message);
      return 1;
    }
    return 0;
  });
}

void axcp_manifest_free(AxcpManifest *manifest) { clear_manifest(manifest); }

int axcp_sha256_bytes(const std::uint8_t *data, std::size_t length,
                      std::uint8_t out[32], char **error) {
  return guarded<int>(error, 1, [&]() -> int {
    if ((data == nullptr && length != 0) || out == nullptr) {
      set_error(error, "hash input or output is null");
      return 1;
    }
    const axcp::Sha256Digest digest =
        axcp::sha256(std::span<const std::uint8_t>(data, length));
    std::memcpy(out, digest.data(), digest.size());
    return 0;
  });
}

int axcp_sha256_file(const char *path, std::uint8_t out[32], char **error) {
  return guarded<int>(error, 1, [&]() -> int {
    if (path == nullptr || out == nullptr) {
      set_error(error, "hash path or output is null");
      return 1;
    }
    axcp::Sha256Digest digest{};
    std::string message;
    if (!axcp::sha256_file(path, digest, message)) {
      set_error(error, message);
      return 1;
    }
    std::memcpy(out, digest.data(), digest.size());
    return 0;
  });
}

} // extern "C"
