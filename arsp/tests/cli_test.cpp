#include <array>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <string>
#include <string_view>
#include <vector>

#include "arsp/binary.hpp"
#include "arsp/format.hpp"
#include "arsp/manifest.hpp"

namespace fs = std::filesystem;

namespace {

int failures = 0;

void check(bool condition, std::string_view what) {
  if (!condition) {
    std::cerr << "FAIL: " << what << '\n';
    ++failures;
  }
}

std::string quote(const fs::path& path) {
  return "\"" + path.string() + "\"";
}

int run_command(const std::string& command) {
  return std::system(command.c_str());
}

fs::path cli_path(const char* argv0) {
#if defined(_WIN32)
  const fs::path exe_name = "arsp.exe";
#else
  const fs::path exe_name = "arsp";
#endif
  std::error_code error;
  const fs::path resolved = fs::weakly_canonical(fs::path(argv0), error);
  if (error) {
    return fs::path(argv0).parent_path().parent_path() / exe_name;
  }
  return resolved.parent_path().parent_path() / exe_name;
}

std::size_t count_lines(const fs::path& path) {
  std::ifstream input(path, std::ios::binary);
  return static_cast<std::size_t>(std::count(
      std::istreambuf_iterator<char>(input),
      std::istreambuf_iterator<char>(), '\n'));
}

bool files_equal(const fs::path& left, const fs::path& right) {
  std::ifstream left_input(left, std::ios::binary);
  std::ifstream right_input(right, std::ios::binary);
  return std::equal(std::istreambuf_iterator<char>(left_input),
                    std::istreambuf_iterator<char>(),
                    std::istreambuf_iterator<char>(right_input),
                    std::istreambuf_iterator<char>());
}

}  // namespace

int main(int argc, char** argv) {
  const char* argv0 = argc > 0 ? argv[0] : "arsp";
  const fs::path cli = cli_path(argv0);
  std::error_code error;
  if (!fs::is_regular_file(cli, error)) {
    std::cerr << "FAIL: missing arsp binary at " << cli.string() << '\n';
    return 1;
  }

  const auto stamp =
      std::chrono::system_clock::now().time_since_epoch().count();
  const fs::path directory =
      fs::temp_directory_path() / ("arsp-cli-test-" + std::to_string(stamp));
  fs::create_directories(directory, error);

  const fs::path input = directory / "positions.txt";
  {
    std::ofstream out(input, std::ios::binary | std::ios::trunc);
    out << "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1 | 25 | 1-0\n"
        << "r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 1 | -15 | 0-1\n"
        << "4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1 | 120 | 1/2-1/2\n"
        << "4k3/8/8/8/8/8/8/4K3 b - - 0 1 | 50 | 0.2500\n"
        << "r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4 | 30 | 1/2-1/2\n"
        << "8/8/8/8/8/8/4P3/4K1k1 w - - 0 1 | 50 | 1-0\n"
        << "8/8/8/8/8/8/4p3/4K1k1 w - - 0 1 | -40 | 0-1\n"
        << "4k3/8/8/8/8/8/8/R3K3 w Q - 0 1 | 5 | 1-0\n"
        << "4k3/8/8/8/8/8/8/4K3 w - - 0 1 | 0.2500\n";
  }
  constexpr std::size_t kInputRecords = 9;

  const fs::path model = directory / "model.arspm";
  const fs::path dataset = directory / "dataset";
  const std::string cli_q = quote(cli);
  const std::string model_q = quote(model);
  const std::string input_q = quote(input);
  const std::string dataset_q = quote(dataset);

  check(run_command(cli_q + " model train --input " + input_q +
                    " --output " + model_q) == 0,
        "cli model train");
  check(fs::file_size(model, error) ==
            arsp::model_file_bytes(arsp::kCurrentSchemaId),
        "cli model file size");

  check(run_command(cli_q + " pack --input " + input_q + " --dataset " +
                    dataset_q + " --model " + model_q +
                    " --frame-records 2 --shard-bytes 0") == 0,
        "cli pack");
  arsp::DatasetManifest manifest;
  std::string manifest_error;
  check(arsp::load_manifest((dataset / "manifest.json").string(), manifest,
                            manifest_error),
        "cli manifest after pack: " + manifest_error);
  check(manifest.shards.size() == 1, "cli first pack shard count");
  check(manifest.positions == kInputRecords, "cli first pack positions");
  check(manifest.shards.size() == 1 && manifest.shards[0].frames == 5,
        "cli frame count");
  const std::string first_shard = manifest.shards[0].file;
  const std::string first_sha = manifest.shards[0].sha256;

  check(run_command(cli_q + " pack --input " + input_q + " --dataset " +
                    dataset_q + " --model " + model_q +
                    " --frame-records 2 --shard-bytes 0") == 0,
        "cli append");
  check(arsp::load_manifest((dataset / "manifest.json").string(), manifest,
                            manifest_error),
        "cli manifest after append: " + manifest_error);
  check(manifest.shards.size() == 2, "cli append shard count");
  check(manifest.positions == kInputRecords * 2, "cli append positions");
  check(manifest.shards[0].file == first_shard &&
            manifest.shards[0].sha256 == first_sha,
        "cli append leaves old shard untouched");

  check(run_command(cli_q + " inspect --dataset " + dataset_q) == 0,
        "cli inspect dataset");
  check(run_command(cli_q + " verify --dataset " + dataset_q) == 0,
        "cli verify dataset");

  const fs::path decoded = directory / "decoded.txt";
  check(run_command(cli_q + " decode --dataset " + dataset_q + " --out " +
                    quote(decoded)) == 0,
        "cli decode");
  check(count_lines(decoded) == kInputRecords * 2, "cli decode line count");
  const fs::path decoded_parallel = directory / "decoded_parallel.txt";
  check(run_command(cli_q + " decode --dataset " + dataset_q + " --out " +
                    quote(decoded_parallel) + " --jobs 2") == 0,
        "cli decode parallel");
  check(files_equal(decoded, decoded_parallel),
        "parallel decode matches sequential output");
  check(run_command(cli_q + " verify --dataset " + dataset_q +
                    " --jobs 2") == 0,
        "cli verify parallel");
  const fs::path limited = directory / "limited.txt";
  check(run_command(cli_q + " decode --dataset " + dataset_q + " --out " +
                    quote(limited) + " --limit 3") == 0,
        "cli decode limit");
  check(count_lines(limited) == 3, "cli decode limit count");
  const fs::path limited_parallel = directory / "limited_parallel.txt";
  check(run_command(cli_q + " decode --dataset " + dataset_q + " --out " +
                    quote(limited_parallel) + " --limit 3 --jobs 2") == 0,
        "cli decode limit parallel");
  check(files_equal(limited, limited_parallel),
        "parallel limited decode matches sequential output");

  // Schema 3 original-FEN metadata.
  const fs::path preserve_input = directory / "preserve.txt";
  {
    std::ofstream out(preserve_input, std::ios::binary | std::ios::trunc);
    out << "r3k2r/8/8/8/8/8/8/R3K2R b KQkq e3 5 12 | 50 | 1/2-1/2\n"
        << "4k3/8/8/8/8/8/8/4K3 w - - 17 99 | 0 | 1-0\n";
  }
  const fs::path model3 = directory / "model3.arspm";
  check(run_command(cli_q + " model train --schema 3 --input " +
                    quote(preserve_input) + " --output " + quote(model3)) ==
            0,
        "cli schema 3 model train");
  const fs::path preserve_dataset = directory / "preserve_dataset";
  check(run_command(cli_q + " pack --input " + quote(preserve_input) +
                    " --dataset " + quote(preserve_dataset) + " --model " +
                    quote(model3) + " --preserve-fen --dedup none") == 0,
        "cli pack preserve fen");
  check(arsp::load_manifest((preserve_dataset / "manifest.json").string(),
                            manifest, manifest_error),
        "cli preserve manifest: " + manifest_error);
  check(manifest.schema_id == arsp::kSchemaIdV3, "cli preserve schema 3");
  const fs::path preserve_out = directory / "preserve_out.txt";
  check(run_command(cli_q + " decode --dataset " + quote(preserve_dataset) +
                    " --out " + quote(preserve_out)) == 0,
        "cli decode preserve fen");
  check(files_equal(preserve_input, preserve_out),
        "preserve fen text roundtrip");
  check(run_command(cli_q + " verify --dataset " + quote(preserve_dataset) +
                    " --jobs 2") == 0,
        "cli verify preserve fen");
  check(run_command(cli_q + " pack --input " + quote(preserve_input) +
                    " --dataset " + quote(directory / "preserve_bad") +
                    " --model " + model_q + " --preserve-fen") != 0,
        "cli preserve fen rejects schema 2 model");
  check(arsp::load_manifest((dataset / "manifest.json").string(), manifest,
                            manifest_error),
        "cli manifest reload after preserve: " + manifest_error);
  check(run_command(cli_q + " model train --schema 1 --input " + input_q +
                    " --output " + quote(directory / "legacy.arspm")) != 0,
        "cli schema 1 model rejects two-column input");

  const fs::path bullet_out = directory / "out.data";
  check(run_command(cli_q + " bullet --dataset " + dataset_q + " --output " +
                    quote(bullet_out)) == 0,
        "cli bullet");
  check(fs::file_size(bullet_out, error) == kInputRecords * 2 * 32,
        "cli bullet output size");
  {
    std::ifstream in(bullet_out, std::ios::binary);
    std::array<std::uint8_t, 32> record{};
    in.read(reinterpret_cast<char*>(record.data()), 32);
    check(arsp::to_hex(record) ==
              "ffff00000000ffff1342253100000000888888889bcaadb91900020404000000",
          "cli bullet first record");
  }
  const fs::path bullet_shuffled = directory / "shuffled.data";
  check(run_command(cli_q + " bullet --dataset " + dataset_q + " --output " +
                    quote(bullet_shuffled) + " --shuffle-seed 7 --limit 5") == 0,
        "cli bullet shuffle");
  check(fs::file_size(bullet_shuffled, error) == 5 * 32,
        "cli bullet shuffle limit size");

  const fs::path shard_file = dataset / manifest.shards[1].file;
  check(run_command(cli_q + " inspect --shard " + quote(shard_file)) == 0,
        "cli inspect shard");
  check(run_command(cli_q + " verify --shard " + quote(shard_file) +
                    " --model " + model_q) == 0,
        "cli verify shard");

  // Deduplication scopes.
  const fs::path dedup_input = directory / "dedup.txt";
  {
    std::ofstream out(dedup_input, std::ios::binary | std::ios::trunc);
    out << "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1 | 10 | 1-0\n"
        << "4k3/8/8/8/8/8/8/4K3 w - - 0 1 | 0 | 1/2-1/2\n"
        << "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1 | 20 | 0-1\n"
        << "4k3/8/8/8/8/8/8/R3K3 w Q - 0 1 | 5 | 1-0\n"
        << "4k3/8/8/8/8/8/8/4K3 w - - 0 1 | 7 | 0-1\n"
        << "8/8/8/8/8/8/4P3/4K1k1 w - - 0 1 | 0 | 1-0\n";
  }
  const fs::path shard_dedup_dataset = directory / "dedup_shard";
  check(run_command(cli_q + " pack --input " + quote(dedup_input) +
                    " --dataset " + quote(shard_dedup_dataset) + " --model " +
                    model_q + " --frame-records 2 --shard-bytes 0 --dedup shard") ==
            0,
        "cli pack dedup shard");
  check(arsp::load_manifest((shard_dedup_dataset / "manifest.json").string(),
                            manifest, manifest_error),
        "cli dedup manifest: " + manifest_error);
  check(manifest.positions == 4, "cli dedup shard positions");
  const fs::path shard_dedup_out = directory / "dedup_shard.txt";
  check(run_command(cli_q + " decode --dataset " +
                    quote(shard_dedup_dataset) + " --out " +
                    quote(shard_dedup_out)) == 0,
        "cli decode dedup shard");
  {
    std::ifstream in(shard_dedup_out, std::ios::binary);
    std::string first_line;
    std::getline(in, first_line);
    check(first_line.find(" | 10 | 1-0") != std::string::npos,
          "cli dedup keeps first duplicate record");
  }
  const fs::path frame_dedup_dataset = directory / "dedup_frame";
  check(run_command(cli_q + " pack --input " + quote(dedup_input) +
                    " --dataset " + quote(frame_dedup_dataset) + " --model " +
                    model_q + " --frame-records 2 --shard-bytes 0 --dedup frame") ==
            0,
        "cli pack dedup frame");
  check(arsp::load_manifest((frame_dedup_dataset / "manifest.json").string(),
                            manifest, manifest_error),
        "cli frame dedup manifest: " + manifest_error);
  check(manifest.positions == 6, "cli dedup frame positions");
  const fs::path parallel_frame_dataset = directory / "dedup_frame_parallel";
  check(run_command(cli_q + " pack --input " + quote(dedup_input) +
                    " --dataset " + quote(parallel_frame_dataset) + " --model " +
                    model_q +
                    " --frame-records 2 --shard-bytes 0 --dedup frame --jobs 2") ==
            0,
        "cli pack dedup frame parallel");
  check(arsp::load_manifest((parallel_frame_dataset / "manifest.json").string(),
                            manifest, manifest_error),
        "cli parallel frame dedup manifest: " + manifest_error);
  check(manifest.positions == 6, "cli parallel dedup frame positions");
  const fs::path none_dedup_dataset = directory / "dedup_none";
  check(run_command(cli_q + " pack --input " + quote(dedup_input) +
                    " --dataset " + quote(none_dedup_dataset) + " --model " +
                    model_q + " --frame-records 2 --shard-bytes 0 --dedup none") ==
            0,
        "cli pack dedup none");
  check(arsp::load_manifest((none_dedup_dataset / "manifest.json").string(),
                            manifest, manifest_error),
        "cli none dedup manifest: " + manifest_error);
  check(manifest.positions == 6, "cli dedup none positions");

  // Corrupt a payload byte and expect verification to fail.
  {
    std::fstream file(shard_file, std::ios::binary | std::ios::in | std::ios::out);
    file.seekg(0, std::ios::end);
    const std::streamoff size = file.tellg();
    file.seekg(size / 2);
    char byte = 0;
    file.read(&byte, 1);
    byte = static_cast<char>(byte ^ 0xFF);
    file.seekp(size / 2);
    file.write(&byte, 1);
  }
  check(run_command(cli_q + " verify --dataset " + dataset_q) != 0,
        "cli verify detects corrupted shard");

  const fs::path bad_input = directory / "bad.txt";
  {
    std::ofstream out(bad_input, std::ios::binary | std::ios::trunc);
    out << "not a position | 1 | 1-0\n";
  }
  check(run_command(cli_q + " pack --input " + quote(bad_input) +
                    " --dataset " + quote(directory / "bad_dataset") +
                    " --model " + model_q) != 0,
        "cli pack rejects invalid input");

  const fs::path empty_input = directory / "empty.txt";
  {
    std::ofstream out(empty_input, std::ios::binary | std::ios::trunc);
  }
  check(run_command(cli_q + " pack --input " + quote(empty_input) +
                    " --dataset " + quote(directory / "empty_dataset") +
                    " --model " + model_q) != 0,
        "cli pack rejects empty input");

  fs::remove_all(directory, error);
  if (failures != 0) {
    std::cerr << failures << " failure(s)\n";
    return 1;
  }
  std::cout << "arsp cli tests passed\n";
  return 0;
}
