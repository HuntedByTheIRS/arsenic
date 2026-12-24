#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <filesystem>
#include <fstream>
#include <functional>
#include <future>
#include <iostream>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <random>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

#include "axcp/binary.hpp"
#include "axcp/bullet.hpp"
#include "axcp/dedup.hpp"
#include "axcp/format.hpp"
#include "axcp/frame.hpp"
#include "axcp/manifest.hpp"
#include "axcp/model.hpp"
#include "axcp/record.hpp"
#include "axcp/sha256.hpp"
#include "axcp/shard.hpp"
#include "axcp/text.hpp"

namespace fs = std::filesystem;

namespace {

using axcp::Bytes;
using axcp::DatasetManifest;
using axcp::Model;
using axcp::ModelEntry;
using axcp::Record;
using axcp::Sha256Digest;
using axcp::ShardEntry;
using axcp::ShardHeader;

constexpr std::uint64_t kDefaultShardBytes = 64u * 1024u * 1024u;

void print_usage(std::ostream& out) {
  out << "usage: axcp <command> [options]\n"
      << "\n"
      << "Commands:\n"
      << "  pack     encode FEN | score | result lines into a dataset directory\n"
      << "  decode   decode a dataset or shard to canonical text lines\n"
      << "  inspect  print dataset or shard metadata\n"
      << "  verify   check checksums and decode every record\n"
      << "  bullet   convert a dataset to 32-byte BulletFormat records\n"
      << "  model    train or inspect a model file\n"
      << "\n"
      << "pack options:\n"
      << "  --input FILE            input text file, or - for standard input\n"
      << "  --dataset DIR           dataset directory (created or appended)\n"
      << "  --model FILE            model file (default axcp/models/default-v4.axcpm)\n"
      << "  --frame-records N       records per frame (default 16384)\n"
      << "  --shard-bytes N         start a new shard past this size (default 67108864,\n"
      << "                          0 means one shard for the whole run)\n"
      << "  --dedup none|frame|shard  drop duplicate canonical keys (default frame)\n"
      << "  --preserve-fen          store schema 3 original-FEN metadata columns\n"
      << "  --jobs N                frame encoding workers (default hardware threads;\n"
      << "                          --dedup shard stays single-threaded)\n"
      << "\n"
      << "decode options:\n"
      << "  --dataset DIR | --shard FILE\n"
      << "  --model FILE            model for --shard (default model if omitted)\n"
      << "  --out FILE              output path (default standard output)\n"
      << "  --limit N               stop after N records\n"
      << "  --jobs N                frame decoding workers (default hardware threads)\n"
      << "\n"
      << "inspect options:\n"
      << "  --dataset DIR | --shard FILE\n"
      << "\n"
      << "verify options:\n"
      << "  --dataset DIR | --shard FILE\n"
      << "  --model FILE            model for --shard\n"
      << "  --jobs N                frame verification workers (default hardware threads)\n"
      << "\n"
      << "bullet options:\n"
      << "  --dataset DIR\n"
      << "  --output FILE\n"
      << "  --shuffle-seed N        shuffle frame order and records with seed N\n"
      << "  --limit N               stop after N records\n"
      << "\n"
      << "model options:\n"
      << "  train --input FILE --output FILE [--schema 1|2|3|4] [--limit N]\n"
      << "  inspect --model FILE\n";
}

std::string_view trim_view(std::string_view text) {
  while (!text.empty() &&
         (text.front() == ' ' || text.front() == '\t' ||
          text.front() == '\r' || text.front() == '\n')) {
    text.remove_prefix(1);
  }
  while (!text.empty() &&
         (text.back() == ' ' || text.back() == '\t' ||
          text.back() == '\r' || text.back() == '\n')) {
    text.remove_suffix(1);
  }
  return text;
}

bool parse_u64(std::string_view text, std::uint64_t& value) {
  if (text.empty()) {
    return false;
  }
  std::uint64_t parsed = 0;
  const char* begin = text.data();
  const char* end = begin + text.size();
  const auto result = std::from_chars(begin, end, parsed);
  if (result.ec != std::errc{} || result.ptr != end) {
    return false;
  }
  value = parsed;
  return true;
}

bool take_value(int argc, char** argv, int& index, const std::string& flag,
                std::string& value, std::string& error) {
  if (index + 1 >= argc) {
    error = "missing value for " + flag;
    return false;
  }
  value = argv[++index];
  return true;
}

std::string format_ratio(std::uint64_t bytes, std::uint64_t positions) {
  if (positions == 0) {
    return "n/a";
  }
  char buffer[32];
  std::snprintf(buffer, sizeof(buffer), "%.2f",
                static_cast<double>(bytes) / static_cast<double>(positions));
  return buffer;
}

std::string format_hex_u64(std::uint64_t value) {
  std::array<std::uint8_t, 8> bytes{};
  for (int index = 0; index < 8; ++index) {
    bytes[static_cast<std::size_t>(index)] = static_cast<std::uint8_t>(
        (value >> (56 - index * 8)) & 0xFFu);
  }
  return axcp::to_hex(bytes);
}

std::size_t default_jobs() {
  const unsigned threads = std::thread::hardware_concurrency();
  return threads == 0 ? 1 : static_cast<std::size_t>(threads);
}

class ThreadPool {
 public:
  explicit ThreadPool(std::size_t workers) {
    if (workers == 0) {
      workers = 1;
    }
    workers_.reserve(workers);
    for (std::size_t index = 0; index < workers; ++index) {
      workers_.emplace_back([this]() { run(); });
    }
  }

  ThreadPool(const ThreadPool&) = delete;
  ThreadPool& operator=(const ThreadPool&) = delete;

  ~ThreadPool() {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      stop_ = true;
    }
    condition_.notify_all();
    for (std::thread& worker : workers_) {
      worker.join();
    }
  }

  template <typename Function>
  auto submit(Function&& function) -> std::future<std::invoke_result_t<Function>> {
    using Result = std::invoke_result_t<Function>;
    auto task = std::make_shared<std::packaged_task<Result()>>(
        std::forward<Function>(function));
    std::future<Result> future = task->get_future();
    {
      std::lock_guard<std::mutex> lock(mutex_);
      jobs_.emplace_back([task]() mutable { (*task)(); });
    }
    condition_.notify_one();
    return future;
  }

 private:
  void run() {
    for (;;) {
      std::function<void()> job;
      {
        std::unique_lock<std::mutex> lock(mutex_);
        condition_.wait(lock, [this]() { return stop_ || !jobs_.empty(); });
        if (stop_ && jobs_.empty()) {
          return;
        }
        job = std::move(jobs_.front());
        jobs_.pop_front();
      }
      job();
    }
  }

  std::vector<std::thread> workers_;
  std::deque<std::function<void()>> jobs_;
  std::mutex mutex_;
  std::condition_variable condition_;
  bool stop_ = false;
};

bool ensure_parent_directory(const fs::path& path, std::string& error) {
  if (path.has_parent_path() && !path.parent_path().empty()) {
    std::error_code directory_error;
    fs::create_directories(path.parent_path(), directory_error);
    if (directory_error) {
      error = "cannot create directory for " + path.string() + ": " +
              directory_error.message();
      return false;
    }
  }
  return true;
}

bool load_model_file_with_digest(const std::string& path, Model& model,
                                 Sha256Digest& digest, std::string& error) {
  if (!axcp::sha256_file(path, digest, error)) {
    return false;
  }
  if (!axcp::load_model_file(path, model, error)) {
    return false;
  }
  return true;
}

bool check_model_digest(const Sha256Digest& digest,
                        const Sha256Digest& expected, const std::string& what,
                        std::string& error) {
  if (digest != expected) {
    error = what + ": model SHA-256 mismatch";
    return false;
  }
  return true;
}

bool load_dataset_model(const fs::path& dataset, const DatasetManifest& manifest,
                        const std::string& model_sha,
                        std::map<std::string, Model>& cache, Model*& model,
                        std::string& error) {
  const auto found = cache.find(model_sha);
  if (found != cache.end()) {
    model = &found->second;
    return true;
  }
  const ModelEntry* entry = nullptr;
  for (const ModelEntry& candidate : manifest.models) {
    if (candidate.sha256 == model_sha) {
      entry = &candidate;
      break;
    }
  }
  if (entry == nullptr) {
    error = "manifest shard references unknown model " + model_sha;
    return false;
  }
  const fs::path model_path = dataset / entry->file;
  Sha256Digest digest{};
  if (!axcp::sha256_file(model_path.string(), digest, error)) {
    return false;
  }
  if (axcp::to_hex(digest) != entry->sha256) {
    error = model_path.string() + ": model SHA-256 does not match manifest";
    return false;
  }
  Model loaded;
  if (!axcp::load_model_file(model_path.string(), loaded, error)) {
    return false;
  }
  if (loaded.schema_id != manifest.schema_id) {
    error = model_path.string() + ": model schema does not match manifest";
    return false;
  }
  auto [iterator, inserted] = cache.emplace(model_sha, std::move(loaded));
  (void)inserted;
  model = &iterator->second;
  return true;
}

enum class DedupMode { None, Frame, Shard };

struct PackState {
  fs::path dataset;
  std::string model_path;
  Model model;
  Sha256Digest model_digest{};
  std::string model_hex;
  DatasetManifest manifest;
  bool ready = false;
  std::unique_ptr<axcp::ShardWriter> writer;
  fs::path writer_final;
  fs::path writer_temp;
  std::string writer_relative;
  std::uint64_t shard_id = 0;
  std::uint32_t frame_records = axcp::kDefaultFrameRecords;
  std::uint64_t shard_bytes = kDefaultShardBytes;
  std::vector<Record> frame;
  DedupMode dedup_mode = DedupMode::Frame;
  axcp::PositionKeySet dedup;
  std::uint64_t skipped_duplicates = 0;
  std::uint64_t appended_positions = 0;
  std::uint64_t appended_bytes = 0;
  std::uint32_t appended_shards = 0;
};

std::uint64_t generate_shard_id(const PackState& state) {
  const auto now = std::chrono::system_clock::now().time_since_epoch();
  std::uint64_t candidate =
      static_cast<std::uint64_t>(
          std::chrono::duration_cast<std::chrono::nanoseconds>(now).count());
  if (candidate == 0) {
    candidate = 1;
  }
  std::error_code ec;
  while (true) {
    bool duplicate = false;
    for (const ShardEntry& entry : state.manifest.shards) {
      if (entry.shard_id == candidate) {
        duplicate = true;
        break;
      }
    }
    if (!duplicate) {
      const fs::path path =
          state.dataset / "shards" /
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

bool prepare_dataset(PackState& state, std::string& error) {
  if (state.ready) {
    return true;
  }
  std::error_code ec;
  fs::create_directories(state.dataset / "shards", ec);
  if (ec) {
    error = "cannot create " + (state.dataset / "shards").string() + ": " +
            ec.message();
    return false;
  }
  fs::create_directories(state.dataset / "models", ec);
  if (ec) {
    error = "cannot create " + (state.dataset / "models").string() + ": " +
            ec.message();
    return false;
  }

  const std::string relative = "models/" + state.model_hex + ".axcpm";
  const ModelEntry* existing = nullptr;
  for (const ModelEntry& entry : state.manifest.models) {
    if (entry.sha256 == state.model_hex) {
      existing = &entry;
      break;
    }
  }
  if (existing != nullptr) {
    const fs::path path = state.dataset / existing->file;
    Sha256Digest digest{};
    if (!axcp::sha256_file(path.string(), digest, error)) {
      return false;
    }
    if (axcp::to_hex(digest) != state.model_hex) {
      error = path.string() + ": existing model file does not match SHA-256";
      return false;
    }
  } else {
    const fs::path target = state.dataset / relative;
    bool copy = true;
    if (fs::exists(target, ec)) {
      Sha256Digest digest{};
      if (!axcp::sha256_file(target.string(), digest, error)) {
        return false;
      }
      if (axcp::to_hex(digest) != state.model_hex) {
        error = target.string() + ": model file exists with different contents";
        return false;
      }
      copy = false;
    }
    if (copy) {
      std::error_code copy_error;
      fs::copy_file(state.model_path, target,
                    fs::copy_options::overwrite_existing, copy_error);
      if (copy_error) {
        error = "cannot copy model to " + target.string() + ": " +
                copy_error.message();
        return false;
      }
      Sha256Digest verify{};
      if (!axcp::sha256_file(target.string(), verify, error)) {
        return false;
      }
      if (verify != state.model_digest) {
        error = target.string() + ": copied model SHA-256 mismatch";
        return false;
      }
    }
    ModelEntry entry;
    entry.file = relative;
    entry.sha256 = state.model_hex;
    entry.bytes = axcp::model_file_bytes(state.model.schema_id);
    state.manifest.models.push_back(std::move(entry));
  }
  state.ready = true;
  return true;
}

bool start_shard(PackState& state, std::string& error) {
  if (!prepare_dataset(state, error)) {
    return false;
  }
  state.shard_id = generate_shard_id(state);
  const std::string name = "shard-" + format_hex_u64(state.shard_id) + ".axcp";
  state.writer_final = state.dataset / "shards" / name;
  state.writer_temp = state.writer_final;
  state.writer_temp += ".tmp";
  state.writer_relative = "shards/" + name;
  ShardHeader header;
  header.schema_id = state.model.schema_id;
  header.nominal_frame_records = state.frame_records;
  header.shard_id = state.shard_id;
  header.model_sha256 = state.model_digest;
  state.writer = std::make_unique<axcp::ShardWriter>();
  if (!state.writer->open(state.writer_temp.string(), header, error)) {
    state.writer.reset();
    return false;
  }
  return true;
}

bool seal_shard(PackState& state, std::string& error) {
  if (!state.writer) {
    return true;
  }
  if (!state.writer->finish(error)) {
    return false;
  }
  const std::uint64_t positions = state.writer->record_count();
  const std::uint32_t frames = state.writer->frame_count();
  state.writer.reset();
  Sha256Digest digest{};
  if (!axcp::sha256_file(state.writer_temp.string(), digest, error)) {
    return false;
  }
  std::error_code size_error;
  const std::uintmax_t bytes = fs::file_size(state.writer_temp, size_error);
  if (size_error) {
    error = "cannot size " + state.writer_temp.string();
    return false;
  }
  std::error_code rename_error;
  fs::rename(state.writer_temp, state.writer_final, rename_error);
  if (rename_error) {
    error = "cannot publish " + state.writer_final.string() + ": " +
            rename_error.message();
    return false;
  }
  ShardEntry entry;
  entry.file = state.writer_relative;
  entry.sha256 = axcp::to_hex(digest);
  entry.bytes = static_cast<std::uint64_t>(bytes);
  entry.positions = positions;
  entry.frames = frames;
  entry.shard_id = state.shard_id;
  entry.model = state.model_hex;
  state.manifest.shards.push_back(entry);
  axcp::recompute_manifest_positions(state.manifest);
  const fs::path manifest_path = state.dataset / "manifest.json";
  if (!axcp::save_manifest(manifest_path.string(), state.manifest, error)) {
    return false;
  }
  state.appended_positions += positions;
  state.appended_bytes += entry.bytes;
  ++state.appended_shards;
  std::cout << "sealed " << entry.file << ": " << positions << " positions, "
            << entry.bytes << " bytes (" << format_ratio(entry.bytes, positions)
            << " B/pos)\n";
  return true;
}

bool flush_frame(PackState& state, std::string& error) {
  if (state.frame.empty()) {
    return true;
  }
  if (!state.writer) {
    if (!start_shard(state, error)) {
      return false;
    }
  } else if (state.shard_bytes > 0 &&
             state.writer->bytes_written() >= state.shard_bytes) {
    if (!seal_shard(state, error)) {
      return false;
    }
    if (!start_shard(state, error)) {
      return false;
    }
    if (state.dedup_mode == DedupMode::Shard) {
      state.dedup.clear();
      for (const Record& record : state.frame) {
        state.dedup.insert(record);
      }
    }
  }
  if (!state.writer->write_frame(state.frame, state.model, error)) {
    return false;
  }
  state.frame.clear();
  if (state.dedup_mode == DedupMode::Frame) {
    state.dedup.clear();
  }
  return true;
}

struct EncodedFrameResult {
  bool ok = false;
  axcp::EncodedFrame frame;
  std::string error;
};

bool write_encoded_frame_state(PackState& state, axcp::EncodedFrame&& encoded,
                               std::string& error) {
  if (!state.writer) {
    if (!start_shard(state, error)) {
      return false;
    }
  } else if (state.shard_bytes > 0 &&
             state.writer->bytes_written() >= state.shard_bytes) {
    if (!seal_shard(state, error)) {
      return false;
    }
    if (!start_shard(state, error)) {
      return false;
    }
  }
  return state.writer->write_encoded_frame(encoded, error);
}

bool read_line_error(std::string_view source, std::uint64_t line_number,
                     const std::string& message, std::string& error) {
  error = std::string(source) + ":" + std::to_string(line_number) + ": " +
          message;
  return false;
}

int command_pack(int argc, char** argv) {
  const char* argv0 = argc > 0 ? argv[0] : "axcp";
  PackState state;
  std::string input_path;
  std::string model_path;
  bool have_input = false;
  bool preserve_fen = false;
  std::uint64_t frame_records = state.frame_records;
  std::uint64_t shard_bytes = state.shard_bytes;
  std::uint64_t jobs = default_jobs();
  std::string error;
  for (int index = 2; index < argc; ++index) {
    const std::string flag = argv[index];
    std::string value;
    if (flag == "--input") {
      if (!take_value(argc, argv, index, flag, value, error)) {
        std::cerr << "error: " << error << '\n';
        return 1;
      }
      input_path = value;
      have_input = true;
    } else if (flag == "--dataset") {
      if (!take_value(argc, argv, index, flag, value, error)) {
        std::cerr << "error: " << error << '\n';
        return 1;
      }
      state.dataset = value;
    } else if (flag == "--model") {
      if (!take_value(argc, argv, index, flag, value, error)) {
        std::cerr << "error: " << error << '\n';
        return 1;
      }
      model_path = value;
    } else if (flag == "--frame-records") {
      if (!take_value(argc, argv, index, flag, value, error) ||
          !parse_u64(value, frame_records) || frame_records == 0 ||
          frame_records > 0xFFFFFFFFu) {
        std::cerr << "error: invalid --frame-records value\n";
        return 1;
      }
      state.frame_records = static_cast<std::uint32_t>(frame_records);
    } else if (flag == "--shard-bytes") {
      if (!take_value(argc, argv, index, flag, value, error) ||
          !parse_u64(value, shard_bytes)) {
        std::cerr << "error: invalid --shard-bytes value\n";
        return 1;
      }
      state.shard_bytes = shard_bytes;
    } else if (flag == "--dedup") {
      if (!take_value(argc, argv, index, flag, value, error)) {
        std::cerr << "error: " << error << '\n';
        return 1;
      }
      if (value == "none") {
        state.dedup_mode = DedupMode::None;
      } else if (value == "frame") {
        state.dedup_mode = DedupMode::Frame;
      } else if (value == "shard") {
        state.dedup_mode = DedupMode::Shard;
      } else {
        std::cerr << "error: --dedup must be none, frame, or shard\n";
        return 1;
      }
    } else if (flag == "--preserve-fen") {
      preserve_fen = true;
    } else if (flag == "--jobs") {
      if (!take_value(argc, argv, index, flag, value, error) ||
          !parse_u64(value, jobs) || jobs == 0) {
        std::cerr << "error: invalid --jobs value\n";
        return 1;
      }
    } else {
      std::cerr << "error: unknown pack option: " << flag << '\n';
      return 1;
    }
  }
  if (!have_input || state.dataset.empty()) {
    std::cerr << "error: pack needs --input FILE and --dataset DIR\n";
    return 1;
  }
  const fs::path manifest_path = state.dataset / "manifest.json";
  std::error_code ec;
  const bool manifest_exists = fs::exists(manifest_path, ec);
  if (manifest_exists) {
    if (!axcp::load_manifest(manifest_path.string(), state.manifest, error)) {
      std::cerr << "error: " << error << '\n';
      return 1;
    }
  }
  const std::uint16_t desired_schema =
      manifest_exists ? state.manifest.schema_id
                      : (preserve_fen ? axcp::kSchemaIdV3
                                      : axcp::kCurrentSchemaId);
  if (model_path.empty()) {
    model_path = axcp::default_model_path(argv0, desired_schema);
  }
  state.model_path = model_path;
  if (!load_model_file_with_digest(model_path, state.model, state.model_digest,
                                   error)) {
    std::cerr << "error: " << error << '\n';
    return 1;
  }
  state.model_hex = axcp::to_hex(state.model_digest);
  if (manifest_exists) {
    if (state.manifest.schema_id != state.model.schema_id) {
      std::cerr << "error: dataset uses schema " << state.manifest.schema_id
                << " but model uses schema " << state.model.schema_id << '\n';
      return 1;
    }
  } else {
    state.manifest.schema_id = state.model.schema_id;
  }
  if (preserve_fen && state.model.schema_id != axcp::kSchemaIdV3) {
    std::cerr << "error: --preserve-fen requires a schema 3 model\n";
    return 1;
  }

  std::ifstream file_input;
  std::istream* input = nullptr;
  if (input_path == "-") {
    input = &std::cin;
  } else {
    file_input.open(input_path, std::ios::binary);
    if (!file_input) {
      std::cerr << "error: cannot read " << input_path << '\n';
      return 1;
    }
    input = &file_input;
  }

  std::string line;
  std::uint64_t line_number = 0;
  std::uint64_t parsed_records = 0;
  bool ok = true;
  const bool parallel =
      jobs > 1 && state.dedup_mode != DedupMode::Shard;
  std::unique_ptr<ThreadPool> pool;
  std::deque<std::future<EncodedFrameResult>> pending_frames;
  const std::size_t max_pending =
      parallel ? std::max<std::size_t>(static_cast<std::size_t>(jobs) * 2, 2)
               : 0;
  const Model* model_pointer = &state.model;
  if (parallel) {
    pool = std::make_unique<ThreadPool>(static_cast<std::size_t>(jobs));
    state.frame.reserve(state.frame_records);
  }
  const auto submit_frame = [&]() {
    std::vector<Record> records;
    records.swap(state.frame);
    state.frame.reserve(state.frame_records);
    if (state.dedup_mode == DedupMode::Frame) {
      state.dedup.clear();
    }
    pending_frames.push_back(pool->submit(
        [records = std::move(records), model_pointer]() mutable {
          EncodedFrameResult result;
          result.ok = axcp::encode_frame(records, *model_pointer, result.frame,
                                         result.error);
          return result;
        }));
  };
  const auto drain_frame = [&](std::string& drain_error) -> bool {
    EncodedFrameResult result = pending_frames.front().get();
    pending_frames.pop_front();
    if (!result.ok) {
      drain_error = result.error;
      return false;
    }
    return write_encoded_frame_state(state, std::move(result.frame),
                                     drain_error);
  };
  while (std::getline(*input, line)) {
    ++line_number;
    const std::string_view cleaned = trim_view(line);
    if (cleaned.empty() || cleaned.front() == '#') {
      continue;
    }
    Record record;
    if (!axcp::parse_text_line(cleaned, record, error, preserve_fen)) {
      const std::string detail = error;
      read_line_error(input_path, line_number, detail, error);
      std::cerr << "error: " << error << '\n';
      ok = false;
      break;
    }
    if (!axcp::record_supported_by_schema(record, state.model.schema_id)) {
      const std::string detail =
          record.has_original_fen && state.model.schema_id != axcp::kSchemaIdV3
              ? "original FEN metadata is not supported by schema " +
                    std::to_string(state.model.schema_id)
              : "missing score is not supported by schema " +
                    std::to_string(state.model.schema_id);
      read_line_error(input_path, line_number, detail, error);
      std::cerr << "error: " << error << '\n';
      ok = false;
      break;
    }
    ++parsed_records;
    if (state.dedup_mode != DedupMode::None &&
        !state.dedup.insert(record)) {
      ++state.skipped_duplicates;
      continue;
    }
    state.frame.push_back(record);
    if (state.frame.size() >= state.frame_records) {
      if (parallel) {
        submit_frame();
        if (pending_frames.size() >= max_pending &&
            !drain_frame(error)) {
          std::cerr << "error: " << error << '\n';
          ok = false;
          break;
        }
      } else if (!flush_frame(state, error)) {
        std::cerr << "error: " << error << '\n';
        ok = false;
        break;
      }
    }
  }
  if (ok && !input->good() && !input->eof()) {
    std::cerr << "error: failed while reading " << input_path << '\n';
    ok = false;
  }
  if (ok && parallel) {
    if (!state.frame.empty()) {
      submit_frame();
    }
    while (!pending_frames.empty()) {
      if (!drain_frame(error)) {
        std::cerr << "error: " << error << '\n';
        ok = false;
        break;
      }
    }
  }
  if (ok && !parallel && !flush_frame(state, error)) {
    std::cerr << "error: " << error << '\n';
    ok = false;
  }
  if (ok && !seal_shard(state, error)) {
    std::cerr << "error: " << error << '\n';
    ok = false;
  }
  if (ok && parsed_records == 0) {
    std::cerr << "error: input contains no positions\n";
    return 1;
  }
  if (!ok) {
    state.writer.reset();
    if (!state.writer_temp.empty()) {
      std::error_code remove_error;
      fs::remove(state.writer_temp, remove_error);
    }
    return 1;
  }
  std::cout << "appended " << state.appended_positions << " positions in "
            << state.appended_shards << " shard(s), " << state.appended_bytes
            << " bytes (" << format_ratio(state.appended_bytes,
                                           state.appended_positions)
            << " B/pos)";
  if (state.skipped_duplicates != 0) {
    std::cout << ", skipped " << state.skipped_duplicates << " duplicates";
  }
  std::cout << "; dataset has " << state.manifest.positions
            << " positions\n";
  return 0;
}

struct OutputTarget {
  std::ofstream file;
  std::ostream* stream = nullptr;

  bool open(const std::string& path, std::string& error) {
    if (path.empty()) {
      stream = &std::cout;
      return true;
    }
    if (!ensure_parent_directory(fs::path(path), error)) {
      return false;
    }
    file.open(path, std::ios::binary | std::ios::trunc);
    if (!file) {
      error = "cannot write " + path;
      return false;
    }
    stream = &file;
    return true;
  }

  bool finish(std::string& error) {
    if (stream == nullptr) {
      return true;
    }
    stream->flush();
    if (!*stream) {
      error = "failed while writing output";
      return false;
    }
    return true;
  }
};

bool write_record(std::ostream& out, const Record& record) {
  out << axcp::format_text_line(record) << '\n';
  return static_cast<bool>(out);
}

struct DecodeFrameRef {
  std::string path;
  std::uint64_t offset = 0;
  std::uint32_t frame_bytes = 0;
  std::uint32_t record_count = 0;
  const axcp::Model* model = nullptr;
};

struct DecodedFrameResult {
  bool ok = false;
  std::vector<Record> records;
  std::string error;
};

DecodedFrameResult decode_frame_ref(const DecodeFrameRef& ref) {
  DecodedFrameResult result;
  std::ifstream input(ref.path, std::ios::binary);
  if (!input) {
    result.error = "cannot read " + ref.path;
    return result;
  }
  std::vector<std::uint8_t> bytes(ref.frame_bytes);
  input.seekg(static_cast<std::streamoff>(ref.offset), std::ios::beg);
  if (!input) {
    result.error = "cannot seek in " + ref.path;
    return result;
  }
  if (ref.frame_bytes > 0) {
    input.read(reinterpret_cast<char*>(bytes.data()),
               static_cast<std::streamsize>(ref.frame_bytes));
  }
  if (!input) {
    result.error = "cannot read frame from " + ref.path;
    return result;
  }
  result.ok = axcp::decode_frame(bytes, *ref.model, result.records, result.error);
  if (result.ok && result.records.size() != ref.record_count) {
    result.ok = false;
    result.error = "frame record count does not match shard directory";
  }
  return result;
}

void append_frame_refs(const axcp::ShardReader& reader, const std::string& path,
                       const axcp::Model* model,
                       std::vector<DecodeFrameRef>& refs) {
  for (const axcp::FrameDirectoryEntry& entry : reader.directory()) {
    DecodeFrameRef ref;
    ref.path = path;
    ref.offset = entry.frame_offset;
    ref.frame_bytes = entry.frame_bytes;
    ref.record_count = entry.record_count;
    ref.model = model;
    refs.push_back(std::move(ref));
  }
}

bool decode_frame_refs(const std::vector<DecodeFrameRef>& refs,
                       std::ostream* out, std::uint64_t limit,
                       std::uint64_t& written, std::size_t jobs,
                       std::string& error) {
  if (refs.empty()) {
    return true;
  }
  std::size_t frame_count = refs.size();
  if (limit > 0) {
    std::uint64_t planned = 0;
    std::size_t needed = 0;
    for (; needed < refs.size() && planned < limit; ++needed) {
      planned += refs[needed].record_count;
    }
    frame_count = needed;
  }
  const auto consume = [&](DecodedFrameResult&& result) -> bool {
    if (!result.ok) {
      error = result.error;
      return false;
    }
    if (out != nullptr) {
      for (const Record& record : result.records) {
        if (limit > 0 && written >= limit) {
          return true;
        }
        if (!write_record(*out, record)) {
          error = "failed while writing output";
          return false;
        }
        ++written;
      }
    }
    return true;
  };
  if (jobs <= 1 || frame_count <= 1) {
    for (std::size_t index = 0; index < frame_count; ++index) {
      if (!consume(decode_frame_ref(refs[index]))) {
        return false;
      }
      if (limit > 0 && written >= limit) {
        return true;
      }
    }
    return true;
  }
  ThreadPool pool(jobs);
  const std::size_t max_pending = std::max<std::size_t>(jobs * 2, 2);
  std::deque<std::future<DecodedFrameResult>> pending;
  const auto submit = [&](const DecodeFrameRef& ref) {
    return pool.submit([ref]() { return decode_frame_ref(ref); });
  };
  for (std::size_t index = 0; index < frame_count; ++index) {
    pending.push_back(submit(refs[index]));
    if (pending.size() >= max_pending) {
      DecodedFrameResult result = pending.front().get();
      pending.pop_front();
      if (!consume(std::move(result))) {
        return false;
      }
      if (limit > 0 && written >= limit) {
        return true;
      }
    }
  }
  while (!pending.empty()) {
    DecodedFrameResult result = pending.front().get();
    pending.pop_front();
    if (!consume(std::move(result))) {
      return false;
    }
    if (limit > 0 && written >= limit) {
      return true;
    }
  }
  return true;
}

int command_decode(int argc, char** argv) {
  const char* argv0 = argc > 0 ? argv[0] : "axcp";
  std::string dataset_path;
  std::string shard_path;
  std::string model_path;
  std::string out_path;
  std::uint64_t limit = 0;
  std::uint64_t jobs = default_jobs();
  std::string error;
  for (int index = 2; index < argc; ++index) {
    const std::string flag = argv[index];
    std::string value;
    if (flag == "--dataset") {
      if (!take_value(argc, argv, index, flag, value, error)) {
        std::cerr << "error: " << error << '\n';
        return 1;
      }
      dataset_path = value;
    } else if (flag == "--shard") {
      if (!take_value(argc, argv, index, flag, value, error)) {
        std::cerr << "error: " << error << '\n';
        return 1;
      }
      shard_path = value;
    } else if (flag == "--model") {
      if (!take_value(argc, argv, index, flag, value, error)) {
        std::cerr << "error: " << error << '\n';
        return 1;
      }
      model_path = value;
    } else if (flag == "--out") {
      if (!take_value(argc, argv, index, flag, value, error)) {
        std::cerr << "error: " << error << '\n';
        return 1;
      }
      out_path = value;
    } else if (flag == "--limit") {
      if (!take_value(argc, argv, index, flag, value, error) ||
          !parse_u64(value, limit)) {
        std::cerr << "error: invalid --limit value\n";
        return 1;
      }
    } else if (flag == "--jobs") {
      if (!take_value(argc, argv, index, flag, value, error) ||
          !parse_u64(value, jobs) || jobs == 0) {
        std::cerr << "error: invalid --jobs value\n";
        return 1;
      }
    } else {
      std::cerr << "error: unknown decode option: " << flag << '\n';
      return 1;
    }
  }
  if (dataset_path.empty() == shard_path.empty()) {
    std::cerr << "error: decode needs exactly one of --dataset or --shard\n";
    return 1;
  }
  OutputTarget output;
  if (!output.open(out_path, error)) {
    std::cerr << "error: " << error << '\n';
    return 1;
  }
  std::uint64_t written = 0;
  if (!dataset_path.empty()) {
    const fs::path dataset(dataset_path);
    DatasetManifest manifest;
    if (!axcp::load_manifest((dataset / "manifest.json").string(), manifest,
                             error)) {
      std::cerr << "error: " << error << '\n';
      return 1;
    }
    std::map<std::string, Model> cache;
    std::vector<DecodeFrameRef> refs;
    std::uint64_t planned_records = 0;
    bool enough = false;
    for (const ShardEntry& entry : manifest.shards) {
      if (limit > 0 && planned_records >= limit) {
        break;
      }
      Model* model = nullptr;
      if (!load_dataset_model(dataset, manifest, entry.model, cache, model,
                              error)) {
        std::cerr << "error: " << error << '\n';
        return 1;
      }
      axcp::ShardReader reader;
      const fs::path shard_file = dataset / entry.file;
      if (!reader.open(shard_file.string(), error)) {
        std::cerr << "error: " << error << '\n';
        return 1;
      }
      if (reader.file_size() != entry.bytes ||
          reader.record_count() != entry.positions ||
          reader.frame_count() != entry.frames ||
          reader.header().schema_id != manifest.schema_id ||
          axcp::to_hex(reader.header().model_sha256) != entry.model ||
          reader.header().shard_id != entry.shard_id) {
        std::cerr << "error: " << shard_file.string()
                  << ": shard metadata does not match manifest\n";
        return 1;
      }
      for (const axcp::FrameDirectoryEntry& frame : reader.directory()) {
        if (limit > 0 && planned_records >= limit) {
          enough = true;
          break;
        }
        DecodeFrameRef ref;
        ref.path = shard_file.string();
        ref.offset = frame.frame_offset;
        ref.frame_bytes = frame.frame_bytes;
        ref.record_count = frame.record_count;
        ref.model = model;
        refs.push_back(std::move(ref));
        planned_records += frame.record_count;
      }
      if (enough) {
        break;
      }
    }
    if (!decode_frame_refs(refs, output.stream, limit, written,
                           static_cast<std::size_t>(jobs), error)) {
      std::cerr << "error: " << error << '\n';
      return 1;
    }
  } else {
    axcp::ShardReader reader;
    if (!reader.open(shard_path, error)) {
      std::cerr << "error: " << error << '\n';
      return 1;
    }
    if (model_path.empty()) {
      model_path = axcp::default_model_path(argv0, reader.header().schema_id);
    }
    Model model;
    Sha256Digest digest{};
    if (!load_model_file_with_digest(model_path, model, digest, error)) {
      std::cerr << "error: " << error << '\n';
      return 1;
    }
    if (model.schema_id != reader.header().schema_id) {
      std::cerr << "error: model schema does not match shard schema\n";
      return 1;
    }
    if (!check_model_digest(digest, reader.header().model_sha256,
                            shard_path, error)) {
      std::cerr << "error: " << error << '\n';
      return 1;
    }
    std::vector<DecodeFrameRef> refs;
    append_frame_refs(reader, shard_path, &model, refs);
    if (!decode_frame_refs(refs, output.stream, limit, written,
                           static_cast<std::size_t>(jobs), error)) {
      std::cerr << "error: " << error << '\n';
      return 1;
    }
  }
  if (!output.finish(error)) {
    std::cerr << "error: " << error << '\n';
    return 1;
  }
  return 0;
}

int command_inspect(int argc, char** argv) {
  std::string dataset_path;
  std::string shard_path;
  std::string error;
  for (int index = 2; index < argc; ++index) {
    const std::string flag = argv[index];
    std::string value;
    if (flag == "--dataset") {
      if (!take_value(argc, argv, index, flag, value, error)) {
        std::cerr << "error: " << error << '\n';
        return 1;
      }
      dataset_path = value;
    } else if (flag == "--shard") {
      if (!take_value(argc, argv, index, flag, value, error)) {
        std::cerr << "error: " << error << '\n';
        return 1;
      }
      shard_path = value;
    } else {
      std::cerr << "error: unknown inspect option: " << flag << '\n';
      return 1;
    }
  }
  if (dataset_path.empty() == shard_path.empty()) {
    std::cerr << "error: inspect needs exactly one of --dataset or --shard\n";
    return 1;
  }
  if (!dataset_path.empty()) {
    const fs::path dataset(dataset_path);
    DatasetManifest manifest;
    if (!axcp::load_manifest((dataset / "manifest.json").string(), manifest,
                             error)) {
      std::cerr << "error: " << error << '\n';
      return 1;
    }
    std::uint64_t shard_bytes = 0;
    for (const ShardEntry& entry : manifest.shards) {
      shard_bytes += entry.bytes;
    }
    std::cout << "dataset: " << dataset.string() << '\n'
              << "format: " << manifest.format << " version "
              << manifest.version << " schema " << manifest.schema_id << '\n'
              << "models: " << manifest.models.size() << '\n';
    for (const ModelEntry& entry : manifest.models) {
      std::cout << "  " << entry.file << " sha256 " << entry.sha256 << " "
                << entry.bytes << " bytes\n";
    }
    std::cout << "shards: " << manifest.shards.size() << '\n';
    for (const ShardEntry& entry : manifest.shards) {
      std::cout << "  " << entry.file << " " << entry.positions
                << " positions " << entry.frames << " frames " << entry.bytes
                << " bytes " << format_ratio(entry.bytes, entry.positions)
                << " B/pos model "
                << entry.model.substr(0, 12) << '\n';
    }
    std::cout << "positions: " << manifest.positions << " shard bytes: "
              << shard_bytes << " average: "
              << format_ratio(shard_bytes, manifest.positions) << " B/pos\n";
    return 0;
  }
  axcp::ShardReader reader;
  if (!reader.open(shard_path, error)) {
    std::cerr << "error: " << error << '\n';
    return 1;
  }
  std::uint32_t min_frame = 0;
  std::uint32_t max_frame = 0;
  for (std::size_t index = 0; index < reader.directory().size(); ++index) {
    const std::uint32_t bytes = reader.directory()[index].frame_bytes;
    if (index == 0 || bytes < min_frame) {
      min_frame = bytes;
    }
    if (index == 0 || bytes > max_frame) {
      max_frame = bytes;
    }
  }
  std::cout << "shard: " << shard_path << '\n'
            << "version: " << reader.header().version << '\n'
            << "schema: " << reader.header().schema_id << '\n'
            << "shard_id: " << format_hex_u64(reader.header().shard_id) << '\n'
            << "model: " << axcp::to_hex(reader.header().model_sha256) << '\n'
            << "frames: " << reader.frame_count() << '\n'
            << "positions: " << reader.record_count() << '\n'
            << "bytes: " << reader.file_size() << '\n'
            << "average: " << format_ratio(reader.file_size(),
                                            reader.record_count())
            << " B/pos\n"
            << "frame bytes: " << min_frame << " to " << max_frame << '\n';
  return 0;
}

int command_verify(int argc, char** argv) {
  const char* argv0 = argc > 0 ? argv[0] : "axcp";
  std::string dataset_path;
  std::string shard_path;
  std::string model_path;
  std::uint64_t jobs = default_jobs();
  std::string error;
  for (int index = 2; index < argc; ++index) {
    const std::string flag = argv[index];
    std::string value;
    if (flag == "--dataset") {
      if (!take_value(argc, argv, index, flag, value, error)) {
        std::cerr << "error: " << error << '\n';
        return 1;
      }
      dataset_path = value;
    } else if (flag == "--shard") {
      if (!take_value(argc, argv, index, flag, value, error)) {
        std::cerr << "error: " << error << '\n';
        return 1;
      }
      shard_path = value;
    } else if (flag == "--model") {
      if (!take_value(argc, argv, index, flag, value, error)) {
        std::cerr << "error: " << error << '\n';
        return 1;
      }
      model_path = value;
    } else if (flag == "--jobs") {
      if (!take_value(argc, argv, index, flag, value, error) ||
          !parse_u64(value, jobs) || jobs == 0) {
        std::cerr << "error: invalid --jobs value\n";
        return 1;
      }
    } else {
      std::cerr << "error: unknown verify option: " << flag << '\n';
      return 1;
    }
  }
  if (dataset_path.empty() == shard_path.empty()) {
    std::cerr << "error: verify needs exactly one of --dataset or --shard\n";
    return 1;
  }
  if (!dataset_path.empty()) {
    const fs::path dataset(dataset_path);
    DatasetManifest manifest;
    if (!axcp::load_manifest((dataset / "manifest.json").string(), manifest,
                             error)) {
      std::cerr << "error: " << error << '\n';
      return 1;
    }
    for (const ModelEntry& entry : manifest.models) {
      const fs::path path = dataset / entry.file;
      Sha256Digest digest{};
      if (!axcp::sha256_file(path.string(), digest, error)) {
        std::cerr << "error: " << error << '\n';
        return 1;
      }
      if (axcp::to_hex(digest) != entry.sha256) {
        std::cerr << "error: " << path.string()
                  << ": model SHA-256 does not match manifest\n";
        return 1;
      }
      Model model;
      if (!axcp::load_model_file(path.string(), model, error)) {
        std::cerr << "error: " << error << '\n';
        return 1;
      }
    }
    std::map<std::string, Model> cache;
    std::vector<DecodeFrameRef> refs;
    std::uint64_t total_positions = 0;
    std::uint64_t total_bytes = 0;
    for (const ShardEntry& entry : manifest.shards) {
      const fs::path shard_file = dataset / entry.file;
      std::error_code size_error;
      const std::uintmax_t size = fs::file_size(shard_file, size_error);
      if (size_error || static_cast<std::uint64_t>(size) != entry.bytes) {
        std::cerr << "error: " << shard_file.string()
                  << ": shard byte count does not match manifest\n";
        return 1;
      }
      Sha256Digest digest{};
      if (!axcp::sha256_file(shard_file.string(), digest, error)) {
        std::cerr << "error: " << error << '\n';
        return 1;
      }
      if (axcp::to_hex(digest) != entry.sha256) {
        std::cerr << "error: " << shard_file.string()
                  << ": shard SHA-256 does not match manifest\n";
        return 1;
      }
      Model* model = nullptr;
      if (!load_dataset_model(dataset, manifest, entry.model, cache, model,
                              error)) {
        std::cerr << "error: " << error << '\n';
        return 1;
      }
      axcp::ShardReader reader;
      if (!reader.open(shard_file.string(), error)) {
        std::cerr << "error: " << error << '\n';
        return 1;
      }
      Sha256Digest expected_model{};
      axcp::parse_hex(entry.model, expected_model);
      if (reader.header().shard_id != entry.shard_id ||
          reader.header().schema_id != manifest.schema_id ||
          reader.header().model_sha256 != expected_model ||
          reader.record_count() != entry.positions ||
          reader.frame_count() != entry.frames) {
        std::cerr << "error: " << shard_file.string()
                  << ": shard metadata does not match manifest\n";
        return 1;
      }
      append_frame_refs(reader, shard_file.string(), model, refs);
      total_positions += entry.positions;
      total_bytes += entry.bytes;
    }
    if (total_positions != manifest.positions) {
      std::cerr << "error: manifest position total does not match shards\n";
      return 1;
    }
    std::uint64_t decoded = 0;
    if (!decode_frame_refs(refs, nullptr, 0, decoded,
                           static_cast<std::size_t>(jobs), error)) {
      std::cerr << "error: " << error << '\n';
      return 1;
    }
    std::cout << "verified " << manifest.shards.size() << " shards, "
              << total_positions << " positions, " << total_bytes
              << " bytes\n";
    return 0;
  }
  axcp::ShardReader reader;
  if (!reader.open(shard_path, error)) {
    std::cerr << "error: " << error << '\n';
    return 1;
  }
  if (model_path.empty()) {
    model_path = axcp::default_model_path(argv0, reader.header().schema_id);
  }
  Model model;
  Sha256Digest digest{};
  if (!load_model_file_with_digest(model_path, model, digest, error)) {
    std::cerr << "error: " << error << '\n';
    return 1;
  }
  if (model.schema_id != reader.header().schema_id) {
    std::cerr << "error: model schema does not match shard schema\n";
    return 1;
  }
  if (!check_model_digest(digest, reader.header().model_sha256, shard_path,
                          error)) {
    std::cerr << "error: " << error << '\n';
    return 1;
  }
  std::vector<DecodeFrameRef> refs;
  append_frame_refs(reader, shard_path, &model, refs);
  std::uint64_t decoded = 0;
  if (!decode_frame_refs(refs, nullptr, 0, decoded,
                         static_cast<std::size_t>(jobs), error)) {
    std::cerr << "error: " << error << '\n';
    return 1;
  }
  std::cout << "verified shard " << shard_path << ": "
            << reader.record_count() << " positions in " << reader.frame_count()
            << " frames, " << reader.file_size() << " bytes\n";
  return 0;
}

int command_bullet(int argc, char** argv) {
  std::string dataset_path;
  std::string output_path;
  std::uint64_t limit = 0;
  std::uint64_t shuffle_seed = 0;
  bool shuffle = false;
  std::string error;
  for (int index = 2; index < argc; ++index) {
    const std::string flag = argv[index];
    std::string value;
    if (flag == "--dataset") {
      if (!take_value(argc, argv, index, flag, value, error)) {
        std::cerr << "error: " << error << '\n';
        return 1;
      }
      dataset_path = value;
    } else if (flag == "--output") {
      if (!take_value(argc, argv, index, flag, value, error)) {
        std::cerr << "error: " << error << '\n';
        return 1;
      }
      output_path = value;
    } else if (flag == "--shuffle-seed") {
      if (!take_value(argc, argv, index, flag, value, error) ||
          !parse_u64(value, shuffle_seed)) {
        std::cerr << "error: invalid --shuffle-seed value\n";
        return 1;
      }
      shuffle = true;
    } else if (flag == "--limit") {
      if (!take_value(argc, argv, index, flag, value, error) ||
          !parse_u64(value, limit)) {
        std::cerr << "error: invalid --limit value\n";
        return 1;
      }
    } else {
      std::cerr << "error: unknown bullet option: " << flag << '\n';
      return 1;
    }
  }
  if (dataset_path.empty() || output_path.empty()) {
    std::cerr << "error: bullet needs --dataset DIR and --output FILE\n";
    return 1;
  }
  const fs::path dataset(dataset_path);
  DatasetManifest manifest;
  if (!axcp::load_manifest((dataset / "manifest.json").string(), manifest,
                           error)) {
    std::cerr << "error: " << error << '\n';
    return 1;
  }

  struct ShardSource {
    std::unique_ptr<axcp::ShardReader> reader;
    Model* model = nullptr;
  };
  struct FrameRef {
    std::uint32_t shard = 0;
    std::uint32_t frame = 0;
  };
  std::map<std::string, Model> cache;
  std::vector<ShardSource> sources;
  std::vector<FrameRef> frames;
  sources.reserve(manifest.shards.size());
  for (const ShardEntry& entry : manifest.shards) {
    Model* model = nullptr;
    if (!load_dataset_model(dataset, manifest, entry.model, cache, model,
                            error)) {
      std::cerr << "error: " << error << '\n';
      return 1;
    }
    auto reader = std::make_unique<axcp::ShardReader>();
    const fs::path shard_file = dataset / entry.file;
    if (!reader->open(shard_file.string(), error)) {
      std::cerr << "error: " << error << '\n';
      return 1;
    }
    if (reader->file_size() != entry.bytes ||
        reader->record_count() != entry.positions ||
        reader->frame_count() != entry.frames ||
        reader->header().schema_id != manifest.schema_id ||
        axcp::to_hex(reader->header().model_sha256) != entry.model ||
        reader->header().shard_id != entry.shard_id) {
      std::cerr << "error: " << shard_file.string()
                << ": shard metadata does not match manifest\n";
      return 1;
    }
    const std::uint32_t source_index =
        static_cast<std::uint32_t>(sources.size());
    for (std::uint32_t frame = 0; frame < reader->frame_count(); ++frame) {
      frames.push_back(FrameRef{source_index, frame});
    }
    sources.push_back(ShardSource{std::move(reader), model});
  }

  std::mt19937_64 rng(shuffle_seed);
  if (shuffle) {
    std::shuffle(frames.begin(), frames.end(), rng);
  }

  const fs::path temporary = fs::path(output_path + ".tmp");
  if (!ensure_parent_directory(temporary, error)) {
    std::cerr << "error: " << error << '\n';
    return 1;
  }
  std::ofstream output(temporary, std::ios::binary | std::ios::trunc);
  if (!output) {
    std::cerr << "error: cannot write " << temporary.string() << '\n';
    return 1;
  }

  std::uint64_t written = 0;
  bool ok = true;
  std::vector<Record> records;
  std::array<std::uint8_t, axcp::kBulletRecordBytes> bytes{};
  for (const FrameRef& ref : frames) {
    if (limit > 0 && written >= limit) {
      break;
    }
    ShardSource& source = sources[ref.shard];
    if (!source.reader->read_frame(ref.frame, *source.model, records, error)) {
      std::cerr << "error: " << error << '\n';
      ok = false;
      break;
    }
    if (shuffle) {
      std::shuffle(records.begin(), records.end(), rng);
    }
    for (const Record& record : records) {
      if (limit > 0 && written >= limit) {
        break;
      }
      if (!axcp::encode_bullet_record(record, bytes, error)) {
        std::cerr << "error: " << error << '\n';
        ok = false;
        break;
      }
      output.write(reinterpret_cast<const char*>(bytes.data()),
                   static_cast<std::streamsize>(bytes.size()));
      if (!output) {
        std::cerr << "error: failed while writing " << temporary.string()
                  << '\n';
        ok = false;
        break;
      }
      ++written;
    }
    if (!ok) {
      break;
    }
  }
  output.flush();
  if (ok && !output) {
    std::cerr << "error: failed while writing " << temporary.string() << '\n';
    ok = false;
  }
  output.close();
  if (!ok) {
    std::error_code remove_error;
    fs::remove(temporary, remove_error);
    return 1;
  }
  std::error_code rename_error;
  fs::rename(temporary, output_path, rename_error);
  if (rename_error) {
    std::error_code remove_error;
    fs::remove(output_path, remove_error);
    rename_error.clear();
    fs::rename(temporary, output_path, rename_error);
    if (rename_error) {
      fs::remove(temporary, remove_error);
      std::cerr << "error: cannot replace " << output_path << ": "
                << rename_error.message() << '\n';
      return 1;
    }
  }
  std::cout << "wrote " << written << " BulletFormat records to "
            << output_path << " (" << written * axcp::kBulletRecordBytes
            << " bytes)\n";
  return 0;
}

int command_model(int argc, char** argv) {
  if (argc < 3) {
    std::cerr << "error: model needs train or inspect\n";
    return 1;
  }
  const std::string action = argv[2];
  std::string error;
  if (action == "train") {
    std::string input_path;
    std::string output_path;
    std::uint64_t limit = 0;
    std::uint16_t schema_id = axcp::kCurrentSchemaId;
    bool have_input = false;
    for (int index = 3; index < argc; ++index) {
      const std::string flag = argv[index];
      std::string value;
      if (flag == "--input") {
        if (!take_value(argc, argv, index, flag, value, error)) {
          std::cerr << "error: " << error << '\n';
          return 1;
        }
        input_path = value;
        have_input = true;
      } else if (flag == "--output") {
        if (!take_value(argc, argv, index, flag, value, error)) {
          std::cerr << "error: " << error << '\n';
          return 1;
        }
        output_path = value;
      } else if (flag == "--limit") {
        if (!take_value(argc, argv, index, flag, value, error) ||
            !parse_u64(value, limit)) {
          std::cerr << "error: invalid --limit value\n";
          return 1;
        }
      } else if (flag == "--schema") {
        std::uint64_t parsed_schema = 0;
        if (!take_value(argc, argv, index, flag, value, error) ||
            !parse_u64(value, parsed_schema) || parsed_schema > 0xFFFFu ||
            !axcp::is_supported_schema(
                static_cast<std::uint16_t>(parsed_schema))) {
          std::cerr << "error: invalid --schema value\n";
          return 1;
        }
        schema_id = static_cast<std::uint16_t>(parsed_schema);
      } else {
        std::cerr << "error: unknown model train option: " << flag << '\n';
        return 1;
      }
    }
    if (!have_input || output_path.empty()) {
      std::cerr << "error: model train needs --input FILE and --output FILE\n";
      return 1;
    }
    std::ifstream input(input_path, std::ios::binary);
    if (!input) {
      std::cerr << "error: cannot read " << input_path << '\n';
      return 1;
    }
    axcp::ModelTrainer trainer(schema_id);
    std::string line;
    std::uint64_t line_number = 0;
    std::uint64_t records = 0;
    while (std::getline(input, line)) {
      ++line_number;
      if (limit > 0 && records >= limit) {
        break;
      }
      const std::string_view cleaned = trim_view(line);
      if (cleaned.empty() || cleaned.front() == '#') {
        continue;
      }
      Record record;
      if (!axcp::parse_text_line(cleaned, record, error)) {
        const std::string detail = error;
        read_line_error(input_path, line_number, detail, error);
        std::cerr << "error: " << error << '\n';
        return 1;
      }
      if (!axcp::record_supported_by_schema(record, schema_id)) {
        const std::string detail =
            "missing score is not supported by schema " +
            std::to_string(schema_id);
        read_line_error(input_path, line_number, detail, error);
        std::cerr << "error: " << error << '\n';
        return 1;
      }
      trainer.add(record);
      ++records;
    }
    if (!input.eof() && !input) {
      std::cerr << "error: failed while reading " << input_path << '\n';
      return 1;
    }
    if (records == 0) {
      std::cerr << "error: no training records read\n";
      return 1;
    }
    if (!ensure_parent_directory(fs::path(output_path), error)) {
      std::cerr << "error: " << error << '\n';
      return 1;
    }
    const Model model = trainer.finish();
    if (!axcp::save_model_file(output_path, model, error)) {
      std::cerr << "error: " << error << '\n';
      return 1;
    }
    Sha256Digest digest{};
    if (!axcp::sha256_file(output_path, digest, error)) {
      std::cerr << "error: " << error << '\n';
      return 1;
    }
    std::cout << "trained model " << output_path << " (schema "
              << static_cast<unsigned>(schema_id) << ") on " << records
              << " positions, " << axcp::model_file_bytes(schema_id)
              << " bytes, sha256 " << axcp::to_hex(digest) << '\n';
    return 0;
  }
  if (action == "inspect") {
    std::string model_path;
    for (int index = 3; index < argc; ++index) {
      const std::string flag = argv[index];
      std::string value;
      if (flag == "--model") {
        if (!take_value(argc, argv, index, flag, value, error)) {
          std::cerr << "error: " << error << '\n';
          return 1;
        }
        model_path = value;
      } else {
        std::cerr << "error: unknown model inspect option: " << flag << '\n';
        return 1;
      }
    }
    if (model_path.empty()) {
      std::cerr << "error: model inspect needs --model FILE\n";
      return 1;
    }
    Model model;
    Sha256Digest digest{};
    if (!load_model_file_with_digest(model_path, model, digest, error)) {
      std::cerr << "error: " << error << '\n';
      return 1;
    }
    std::cout << "model: " << model_path << '\n'
              << "version: "
              << axcp::model_version_for_schema(model.schema_id) << '\n'
              << "schema: " << model.schema_id << '\n'
              << "normalize_total: " << axcp::kModelNormalizeTotal << '\n'
              << "table_entries: " << axcp::model_table_entries(model.schema_id)
              << '\n'
              << "bytes: " << axcp::model_file_bytes(model.schema_id) << '\n'
              << "sha256: " << axcp::to_hex(digest) << '\n'
              << "material:";
    for (const std::uint16_t value : model.material) {
      std::cout << ' ' << value;
    }
    std::cout << '\n';
    return 0;
  }
  std::cerr << "error: unknown model action: " << action << '\n';
  return 1;
}

}  // namespace

int main(int argc, char** argv) {
  std::ios::sync_with_stdio(false);
  if (argc < 2) {
    print_usage(std::cerr);
    return 2;
  }
  const std::string command = argv[1];
  if (command == "--help" || command == "-h" || command == "help") {
    print_usage(std::cout);
    return 0;
  }
  if (command == "pack") {
    return command_pack(argc, argv);
  }
  if (command == "decode") {
    return command_decode(argc, argv);
  }
  if (command == "inspect") {
    return command_inspect(argc, argv);
  }
  if (command == "verify") {
    return command_verify(argc, argv);
  }
  if (command == "bullet") {
    return command_bullet(argc, argv);
  }
  if (command == "model") {
    return command_model(argc, argv);
  }
  std::cerr << "error: unknown command: " << command << '\n';
  print_usage(std::cerr);
  return 2;
}
