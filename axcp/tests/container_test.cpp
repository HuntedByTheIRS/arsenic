#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "axcp/binary.hpp"
#include "axcp/dataset_writer.hpp"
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

int failures = 0;

void check(bool condition, std::string_view what) {
  if (!condition) {
    std::cerr << "FAIL: " << what << '\n';
    ++failures;
  }
}

fs::path test_directory() {
  const auto stamp =
      std::chrono::system_clock::now().time_since_epoch().count();
  const fs::path directory =
      fs::temp_directory_path() / ("axcp-container-test-" + std::to_string(stamp));
  std::error_code error;
  fs::create_directories(directory, error);
  return directory;
}

std::vector<axcp::Record> sample_records() {
  const std::vector<std::string_view> lines = {
      "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1 | 25 | 1-0",
      "r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 1 | -15 | 0-1",
      "4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1 | 120 | 1/2-1/2",
      "4k3/8/8/8/8/8/8/4K3 b - - 0 1 | 50 | 0.2500",
      "r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4 | 30 | 1/2-1/2",
  };
  std::vector<axcp::Record> records;
  for (const std::string_view line : lines) {
    axcp::Record record;
    std::string error;
    check(axcp::parse_text_line(line, record, error), "parse test line");
    records.push_back(record);
  }
  return records;
}

void test_shard_roundtrip(const fs::path& directory) {
  const std::vector<axcp::Record> records = sample_records();
  axcp::ModelTrainer trainer;
  for (const axcp::Record& record : records) {
    trainer.add(record);
  }
  const axcp::Model model = trainer.finish();
  const axcp::Sha256Digest model_digest = axcp::model_sha256(model);

  const std::string shard_path = (directory / "shard.axcp").string();
  const std::string partial_path = (directory / "partial.axcp").string();
  axcp::ShardHeader header;
  header.shard_id = 0x123456789ABCDEF0ull;
  header.model_sha256 = model_digest;
  axcp::ShardWriter writer;
  std::string error;
  check(writer.open(partial_path, header, error), "shard writer open");
  check(writer.write_frame(std::span<const axcp::Record>(records.data(), 3),
                           model, error),
        "write first frame: " + error);
  check(writer.write_frame(std::span<const axcp::Record>(records.data() + 3,
                                                         records.size() - 3),
                           model, error),
        "write second frame: " + error);
  check(writer.record_count() == records.size(), "writer record count");
  check(writer.frame_count() == 2, "writer frame count");
  check(writer.finish(error), "shard writer finish: " + error);
  std::error_code rename_error;
  fs::rename(partial_path, shard_path, rename_error);
  check(!rename_error, "rename sealed shard");

  axcp::ShardReader reader;
  check(reader.open(shard_path, error), "shard reader open: " + error);
  check(reader.header().shard_id == header.shard_id, "reader shard id");
  check(reader.header().model_sha256 == model_digest, "reader model hash");
  check(reader.frame_count() == 2, "reader frame count");
  check(reader.record_count() == records.size(), "reader record count");
  check(reader.file_size() == writer.bytes_written() +
                                  reader.frame_count() * 16 + 32,
        "shard file size");

  std::vector<axcp::Record> decoded;
  check(reader.read_frame(0, model, decoded, error),
        "read frame 0: " + error);
  check(decoded.size() == 3, "frame 0 record count");
  std::vector<axcp::Record> all;
  all.insert(all.end(), decoded.begin(), decoded.end());
  check(reader.read_frame(1, model, decoded, error),
        "read frame 1: " + error);
  all.insert(all.end(), decoded.begin(), decoded.end());
  check(all.size() == records.size(), "all records decoded");
  for (std::size_t index = 0; index < records.size() && index < all.size();
       ++index) {
    check(all[index].board == records[index].board, "record board");
    check(all[index].score == records[index].score, "record score");
    check(all[index].result_basis == records[index].result_basis,
          "record result");
    check(all[index].castling == records[index].castling, "record castling");
    check(all[index].ep_file == records[index].ep_file, "record ep");
  }
  const std::array<axcp::FrameDirectoryEntry, 2> expected_directory = {
      reader.directory()[0], reader.directory()[1]};
  check(expected_directory[0].frame_offset == axcp::kShardHeaderBytes,
        "first frame offset");
  check(expected_directory[1].frame_offset ==
            expected_directory[0].frame_offset +
                expected_directory[0].frame_bytes,
        "contiguous frame offsets");

  // Corrupt copies must fail to open.
  std::ifstream input(shard_path, std::ios::binary);
  const std::vector<std::uint8_t> bytes(
      (std::istreambuf_iterator<char>(input)),
      std::istreambuf_iterator<char>());
  const auto write_copy = [&](const std::string& name,
                              std::span<const std::uint8_t> data) {
    std::ofstream out(directory / name, std::ios::binary | std::ios::trunc);
    out.write(reinterpret_cast<const char*>(data.data()),
              static_cast<std::streamsize>(data.size()));
  };
  std::vector<std::uint8_t> bad_magic = bytes;
  bad_magic[0] = 'X';
  write_copy("bad-magic.axcp", bad_magic);
  axcp::ShardReader bad_reader;
  check(!bad_reader.open((directory / "bad-magic.axcp").string(), error),
        "bad magic rejected");

  std::vector<std::uint8_t> bad_trailer = bytes;
  bad_trailer[bad_trailer.size() - 1] = 'X';
  write_copy("bad-trailer.axcp", bad_trailer);
  check(!bad_reader.open((directory / "bad-trailer.axcp").string(), error),
        "bad trailer magic rejected");

  std::ofstream truncated(directory / "truncated.axcp",
                          std::ios::binary | std::ios::trunc);
  truncated.write(reinterpret_cast<const char*>(bytes.data()), 100);
  truncated.close();
  check(!bad_reader.open((directory / "truncated.axcp").string(), error),
        "truncated shard rejected");

  // Header serialization roundtrip.
  const auto header_bytes = axcp::serialize_shard_header(header);
  axcp::ShardHeader parsed_header;
  check(axcp::parse_shard_header(header_bytes, parsed_header, error),
        "parse shard header: " + error);
  check(parsed_header.shard_id == header.shard_id, "parsed shard id");
  check(parsed_header.model_sha256 == header.model_sha256,
        "parsed shard model hash");
}

void test_manifest_roundtrip(const fs::path& directory) {
  axcp::DatasetManifest manifest;
  axcp::ModelEntry model_entry;
  model_entry.file = "models/abc.axcpm";
  model_entry.sha256 =
      "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad";
  model_entry.bytes = axcp::model_file_bytes(axcp::kCurrentSchemaId);
  manifest.models.push_back(model_entry);
  axcp::ShardEntry shard_entry;
  shard_entry.file = "shards/shard-0000000000000001.axcp";
  shard_entry.sha256 =
      "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad";
  shard_entry.bytes = 1234;
  shard_entry.positions = 10;
  shard_entry.frames = 2;
  shard_entry.shard_id = 1;
  shard_entry.model = model_entry.sha256;
  manifest.shards.push_back(shard_entry);
  axcp::recompute_manifest_positions(manifest);

  const std::string path = (directory / "manifest.json").string();
  std::string error;
  check(axcp::save_manifest(path, manifest, error),
        "save manifest: " + error);
  axcp::DatasetManifest loaded;
  check(axcp::load_manifest(path, loaded, error),
        "load manifest: " + error);
  check(loaded.models.size() == 1 && loaded.shards.size() == 1,
        "manifest entry counts");
  check(loaded.positions == 10, "manifest positions");
  check(loaded.shards[0].shard_id == 1, "manifest shard id");
  check(loaded.models[0].sha256 == model_entry.sha256, "manifest model sha");

  manifest.positions = 11;
  check(axcp::save_manifest(path, manifest, error),
        "save invalid manifest");
  check(!axcp::load_manifest(path, loaded, error),
        "manifest with mismatched positions rejected");
  check(!axcp::valid_manifest_relative_path("/absolute/path"),
        "absolute manifest path rejected");
  check(!axcp::valid_manifest_relative_path("../escape"),
        "parent manifest path rejected");
  check(axcp::valid_manifest_relative_path("shards/shard-1.axcp"),
        "valid manifest path accepted");

  const fs::path provenance_path = directory / "provenance-manifest.json";
  {
    std::ofstream out(provenance_path, std::ios::binary | std::ios::trunc);
    out << "{\n"
        << "  \"format\": \"axcp\",\n"
        << "  \"version\": 1,\n"
        << "  \"schema_id\": " << axcp::kCurrentSchemaId << ",\n"
        << "  \"models\": [{\"file\": \"models/abc.axcpm\", \"sha256\": \""
        << model_entry.sha256 << "\", \"bytes\": " << model_entry.bytes
        << "}],\n"
        << "  \"shards\": [{\"file\": \"shards/shard-0000000000000001.axcp\", "
        << "\"sha256\": \"" << shard_entry.sha256
        << "\", \"bytes\": 1234, \"positions\": 10, \"frames\": 2, "
        << "\"shard_id\": \"0000000000000001\", \"model\": \""
        << model_entry.sha256 << "\", "
        << "\"recipe_sha256\": \"\", \"openings_sha256\": \"\", "
        << "\"worker_version\": \"1.7\", \"contributor\": \"alice\", "
        << "\"created_at\": 1797965983.5}],\n"
        << "  \"positions\": 10\n"
        << "}\n";
  }
  axcp::DatasetManifest provenance_loaded;
  check(axcp::load_manifest(provenance_path.string(), provenance_loaded, error),
        "manifest with provenance metadata loads: " + error);
  check(provenance_loaded.shards.size() == 1,
        "provenance manifest shard count");
}

void test_dataset_writer(const fs::path& directory) {
  const std::vector<axcp::Record> records = sample_records();
  axcp::ModelTrainer trainer;
  for (const axcp::Record& record : records) {
    trainer.add(record);
  }
  const axcp::Model model = trainer.finish();
  const std::string dataset_dir = (directory / "writer-dataset").string();
  std::string error;

  axcp::DatasetWriteOptions options;
  options.frame_records = 2;
  options.shard_bytes = 1;
  options.dedup = axcp::DedupMode::Shard;
  axcp::DatasetWriter writer;
  check(writer.open(dataset_dir, model, options, error),
        "dataset writer open: " + error);
  check(writer.add(records[0], error), "writer add record 0: " + error);
  check(writer.add(records[0], error), "writer add duplicate: " + error);
  check(writer.add(records[1], error), "writer add record 1: " + error);
  check(writer.add(records[2], error), "writer add record 2: " + error);
  check(writer.finish(error), "dataset writer finish: " + error);
  check(writer.stats().input_positions == 4, "writer input positions");
  check(writer.stats().appended_positions == 3, "writer appended positions");
  check(writer.stats().skipped_duplicates == 1, "writer duplicate count");
  check(writer.stats().appended_shards == 2, "writer shard count");

  axcp::DatasetManifest manifest;
  const std::string manifest_path = (fs::path(dataset_dir) / "manifest.json").string();
  check(axcp::load_manifest(manifest_path, manifest, error),
        "writer manifest load: " + error);
  check(manifest.shards.size() == 2, "writer manifest shards");
  check(manifest.positions == 3, "writer manifest positions");
  check(manifest.models.size() == 1, "writer manifest models");
  axcp::Sha256Digest first_hash{};
  check(axcp::sha256_file((fs::path(dataset_dir) / manifest.shards[0].file).string(),
                          first_hash, error),
        "hash first shard: " + error);

  axcp::DatasetWriteOptions append_options;
  append_options.frame_records = 2;
  append_options.shard_bytes = 0;
  append_options.dedup = axcp::DedupMode::Frame;
  axcp::DatasetWriter appender;
  check(appender.open(dataset_dir, model, append_options, error),
        "dataset appender open: " + error);
  check(appender.add(records[3], error), "appender add record: " + error);
  check(appender.add(records[3], error), "appender duplicate: " + error);
  check(appender.finish(error), "dataset appender finish: " + error);
  check(appender.dataset_positions() == 4, "appender dataset positions");
  check(appender.stats().skipped_duplicates == 1,
        "appender duplicate count");
  check(appender.stats().appended_shards == 1, "appender shard count");

  check(axcp::load_manifest(manifest_path, manifest, error),
        "appended manifest load: " + error);
  check(manifest.shards.size() == 3, "appended manifest shards");
  check(manifest.positions == 4, "appended manifest positions");
  axcp::Sha256Digest after_hash{};
  check(axcp::sha256_file((fs::path(dataset_dir) / manifest.shards[0].file).string(),
                          after_hash, error),
        "hash first shard after append: " + error);
  check(after_hash == first_hash, "appending leaves old shard unchanged");

  axcp::Model old_model(axcp::kSchemaIdV1);
  axcp::DatasetWriter wrong_schema;
  check(!wrong_schema.open(dataset_dir, old_model, options, error),
        "dataset writer rejects schema mismatch");
}

}  // namespace

int main() {
  const fs::path directory = test_directory();
  test_shard_roundtrip(directory);
  test_manifest_roundtrip(directory);
  test_dataset_writer(directory);
  std::error_code error;
  fs::remove_all(directory, error);
  if (failures != 0) {
    std::cerr << failures << " failure(s)\n";
    return 1;
  }
  std::cout << "axcp container tests passed\n";
  return 0;
}
