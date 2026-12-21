#include "datagen/format.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <system_error>
#include <utility>

#include "trioxide/attack.hpp"
#include "trioxide/fen.hpp"
#include "trioxide/util.hpp"

namespace datagen {

using trioxide::types::Score;

namespace {

constexpr std::uint32_t kBinaryMagic = 0x44535241u;  // "ARSD" little-endian
constexpr std::uint16_t kBinaryVersion = 1;
constexpr std::size_t kMaxFenLength = 256;
constexpr std::uint32_t kMaxBinaryRecords = 100000000u;
constexpr std::uint16_t kMaxResultBasisPoints = 10000;

std::string_view trim(std::string_view text) {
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

bool parse_score(std::string_view text, Score& score) {
  const std::string_view value = trim(text);
  if (value.empty()) {
    return false;
  }
  std::int64_t parsed = 0;
  const char* begin = value.data();
  const char* end = begin + value.size();
  const auto result = std::from_chars(begin, end, parsed);
  if (result.ec != std::errc{} || result.ptr != end ||
      parsed < static_cast<std::int64_t>(INT32_MIN) ||
      parsed > static_cast<std::int64_t>(INT32_MAX)) {
    return false;
  }
  score = static_cast<Score>(parsed);
  return true;
}

bool parse_result(std::string_view text, double& result) {
  const std::string_view value = trim(text);
  if (value.empty()) {
    return false;
  }
  std::string lower;
  lower.reserve(value.size());
  for (const char c : value) {
    lower.push_back(c >= 'A' && c <= 'Z' ? static_cast<char>(c - 'A' + 'a')
                                         : c);
  }
  if (lower == "1-0") {
    result = 1.0;
    return true;
  }
  if (lower == "0-1") {
    result = 0.0;
    return true;
  }
  if (lower == "1/2-1/2" || lower == "draw") {
    result = 0.5;
    return true;
  }
  double parsed = 0.0;
  const char* begin = value.data();
  const char* end = begin + value.size();
  const auto conversion = std::from_chars(begin, end, parsed);
  if (conversion.ec != std::errc{} || conversion.ptr != end ||
      !std::isfinite(parsed) || parsed < 0.0 || parsed > 1.0) {
    return false;
  }
  result = parsed;
  return true;
}

double mean_result(const AggregateEntry& entry) {
  if (entry.result_count == 0) {
    return 0.5;
  }
  return entry.result_sum / static_cast<double>(entry.result_count);
}

Score mean_score(const AggregateEntry& entry) {
  if (entry.score_count == 0) {
    return 0;
  }
  const double mean = static_cast<double>(entry.score_sum) /
                      static_cast<double>(entry.score_count);
  return static_cast<Score>(std::llround(mean));
}

std::string result_token(double mean) {
  if (mean <= 0.001) {
    return "0-1";
  }
  if (mean >= 0.999) {
    return "1-0";
  }
  if (std::fabs(mean - 0.5) <= 0.001) {
    return "1/2-1/2";
  }
  char buffer[32];
  std::snprintf(buffer, sizeof(buffer), "%.4f", mean);
  return buffer;
}

void write_u16(std::vector<std::uint8_t>& out, std::uint16_t value) {
  out.push_back(static_cast<std::uint8_t>(value & 0xFFU));
  out.push_back(static_cast<std::uint8_t>((value >> 8) & 0xFFU));
}

void write_u32(std::vector<std::uint8_t>& out, std::uint32_t value) {
  for (int shift = 0; shift < 32; shift += 8) {
    out.push_back(static_cast<std::uint8_t>((value >> shift) & 0xFFU));
  }
}

void write_i32(std::vector<std::uint8_t>& out, std::int32_t value) {
  write_u32(out, static_cast<std::uint32_t>(value));
}

bool read_u16(std::span<const std::uint8_t> bytes, std::size_t& offset,
              std::uint16_t& value) {
  if (bytes.size() - offset < 2) {
    return false;
  }
  value = static_cast<std::uint16_t>(bytes[offset]) |
          static_cast<std::uint16_t>(bytes[offset + 1] << 8);
  offset += 2;
  return true;
}

bool read_u32(std::span<const std::uint8_t> bytes, std::size_t& offset,
              std::uint32_t& value) {
  if (bytes.size() - offset < 4) {
    return false;
  }
  value = 0;
  for (int shift = 0; shift < 32; shift += 8) {
    value |= static_cast<std::uint32_t>(bytes[offset]) << shift;
    ++offset;
  }
  return true;
}

bool read_i32(std::span<const std::uint8_t> bytes, std::size_t& offset,
              std::int32_t& value) {
  std::uint32_t raw = 0;
  if (!read_u32(bytes, offset, raw)) {
    return false;
  }
  std::memcpy(&value, &raw, sizeof(value));
  return true;
}

void add_entry(OutcomeMap& outcomes, std::string_view fen,
               std::optional<Score> score, double result) {
  std::string key = fen_key(fen);
  if (key.empty()) {
    return;
  }
  auto [iterator, inserted] = outcomes.try_emplace(key);
  AggregateEntry& entry = iterator->second;
  if (inserted) {
    entry.fen = std::string(fen);
  } else if (fen < entry.fen) {
    entry.fen = std::string(fen);
  }
  entry.result_sum += result;
  ++entry.result_count;
  if (score.has_value()) {
    entry.score_sum += *score;
    ++entry.score_count;
  }
}

}  // namespace

std::string fen_key(std::string_view fen) {
  std::string key;
  int fields = 0;
  std::size_t index = 0;
  while (index < fen.size() && fields < 4) {
    while (index < fen.size() &&
           (fen[index] == ' ' || fen[index] == '\t' || fen[index] == '\r' ||
            fen[index] == '\n')) {
      ++index;
    }
    if (index >= fen.size()) {
      break;
    }
    const std::size_t start = index;
    while (index < fen.size() && fen[index] != ' ' && fen[index] != '\t' &&
           fen[index] != '\r' && fen[index] != '\n') {
      ++index;
    }
    if (!key.empty()) {
      key.push_back(' ');
    }
    key.append(fen.substr(start, index - start));
    ++fields;
  }
  if (fields < 4) {
    return {};
  }
  return key;
}

bool is_quiet_position(const trioxide::position::Position& position,
                       const trioxide::move::Move& best_move) noexcept {
  if (best_move.is_null()) {
    return false;
  }
  if (trioxide::attack::is_in_check(position, position.side_to_move())) {
    return false;
  }
  return !best_move.is_capture() && !best_move.is_promotion();
}

void merge_sample(OutcomeMap& outcomes, std::string_view fen, Score score,
                  double result) {
  add_entry(outcomes, fen, score, result);
}

bool parse_text_line(std::string_view line, std::string& fen,
                     std::optional<Score>& score, double& result) {
  fen.clear();
  score.reset();
  result = 0.5;
  const std::string_view cleaned = trim(line);
  if (cleaned.empty()) {
    return false;
  }
  if (cleaned.find('|') != std::string_view::npos) {
    std::vector<std::string_view> fields;
    std::size_t start = 0;
    while (true) {
      const std::size_t bar = cleaned.find('|', start);
      if (bar == std::string_view::npos) {
        fields.push_back(trim(cleaned.substr(start)));
        break;
      }
      fields.push_back(trim(cleaned.substr(start, bar - start)));
      start = bar + 1;
    }
    if (fields.size() == 2) {
      fen = std::string(fields[0]);
      if (!parse_result(fields[1], result)) {
        return false;
      }
    } else if (fields.size() == 3) {
      fen = std::string(fields[0]);
      Score parsed_score = 0;
      if (!parse_score(fields[1], parsed_score)) {
        return false;
      }
      score = parsed_score;
      if (!parse_result(fields[2], result)) {
        return false;
      }
    } else {
      return false;
    }
  } else {
    const std::vector<std::string_view> fields =
        trioxide::util::split_fields(cleaned);
    if (fields.size() < 7) {
      return false;
    }
    std::string full_fen;
    for (std::size_t i = 0; i + 1 < fields.size(); ++i) {
      if (!full_fen.empty()) {
        full_fen.push_back(' ');
      }
      full_fen.append(fields[i]);
    }
    fen = std::move(full_fen);
    if (!parse_result(fields.back(), result)) {
      return false;
    }
  }
  if (fen.empty() || !trioxide::fen::parse_fen(fen).has_value()) {
    return false;
  }
  return true;
}

bool parse_text(std::string_view text, OutcomeMap& outcomes,
                std::string& error) {
  std::size_t line_number = 0;
  std::size_t start = 0;
  while (start <= text.size()) {
    const std::size_t newline = text.find('\n', start);
    const std::string_view line =
        newline == std::string_view::npos ? text.substr(start)
                                          : text.substr(start, newline - start);
    ++line_number;
    const std::string_view cleaned = trim(line);
    if (!cleaned.empty() && cleaned.front() != '#') {
      std::string fen;
      std::optional<Score> score;
      double result = 0.5;
      if (!parse_text_line(cleaned, fen, score, result)) {
        error = "line " + std::to_string(line_number) +
                ": invalid position line";
        return false;
      }
      add_entry(outcomes, fen, score, result);
    }
    if (newline == std::string_view::npos) {
      break;
    }
    start = newline + 1;
  }
  return true;
}

std::string format_text_line(const AggregateEntry& entry) {
  std::string line = entry.fen;
  if (entry.score_count > 0) {
    line += " | ";
    line += std::to_string(mean_score(entry));
  }
  line += " | ";
  line += result_token(mean_result(entry));
  return line;
}

std::string format_text(const OutcomeMap& outcomes) {
  std::vector<const AggregateEntry*> entries;
  entries.reserve(outcomes.size());
  for (const auto& [key, entry] : outcomes) {
    (void)key;
    entries.push_back(&entry);
  }
  std::sort(entries.begin(), entries.end(),
            [](const AggregateEntry* a, const AggregateEntry* b) {
              return a->fen < b->fen;
            });
  std::string text;
  for (const AggregateEntry* entry : entries) {
    text += format_text_line(*entry);
    text.push_back('\n');
  }
  return text;
}

std::vector<std::uint8_t> encode_binary(const OutcomeMap& outcomes) {
  std::vector<const AggregateEntry*> entries;
  entries.reserve(outcomes.size());
  for (const auto& [key, entry] : outcomes) {
    (void)key;
    entries.push_back(&entry);
  }
  std::sort(entries.begin(), entries.end(),
            [](const AggregateEntry* a, const AggregateEntry* b) {
              return a->fen < b->fen;
            });

  std::vector<std::uint8_t> bytes;
  for (const char c : std::string_view("ARSD")) {
    bytes.push_back(static_cast<std::uint8_t>(c));
  }
  write_u16(bytes, kBinaryVersion);
  write_u16(bytes, 0);
  write_u32(bytes, static_cast<std::uint32_t>(entries.size()));
  for (const AggregateEntry* entry : entries) {
    const std::size_t length =
        std::min(entry->fen.size(), kMaxFenLength);
    write_u16(bytes, static_cast<std::uint16_t>(length));
    bytes.insert(bytes.end(), entry->fen.begin(),
                 entry->fen.begin() + static_cast<std::ptrdiff_t>(length));
    write_i32(bytes, static_cast<std::int32_t>(mean_score(*entry)));
    const double mean = mean_result(*entry);
    const long basis = std::lround(mean * static_cast<double>(kMaxResultBasisPoints));
    const std::uint16_t clamped =
        static_cast<std::uint16_t>(std::clamp<long>(
            basis, 0L, static_cast<long>(kMaxResultBasisPoints)));
    write_u16(bytes, clamped);
  }
  return bytes;
}

bool decode_binary(std::span<const std::uint8_t> bytes, OutcomeMap& outcomes,
                   std::string& error) {
  outcomes.clear();
  if (bytes.size() < 12) {
    error = "binary file is too short";
    return false;
  }
  std::uint32_t magic = 0;
  std::size_t offset = 0;
  if (!read_u32(bytes, offset, magic) || magic != kBinaryMagic) {
    error = "binary file has invalid magic";
    return false;
  }
  std::uint16_t version = 0;
  std::uint16_t reserved = 0;
  std::uint32_t count = 0;
  if (!read_u16(bytes, offset, version) || !read_u16(bytes, offset, reserved) ||
      !read_u32(bytes, offset, count)) {
    error = "binary header is truncated";
    return false;
  }
  (void)reserved;
  if (version != kBinaryVersion) {
    error = "unsupported binary version " + std::to_string(version);
    return false;
  }
  if (count > kMaxBinaryRecords) {
    error = "binary record count is too large";
    return false;
  }
  // Each record needs at least 2 + 4 + 2 bytes plus a nonempty FEN.
  if (static_cast<std::uint64_t>(count) * 9u >
      static_cast<std::uint64_t>(bytes.size() - offset)) {
    error = "binary record count exceeds file size";
    return false;
  }
  for (std::uint32_t index = 0; index < count; ++index) {
    std::uint16_t length = 0;
    if (!read_u16(bytes, offset, length) || length == 0 ||
        length > kMaxFenLength) {
      error = "invalid FEN length in binary record";
      return false;
    }
    if (bytes.size() - offset < length) {
      error = "truncated FEN in binary record";
      return false;
    }
    std::string fen(
        reinterpret_cast<const char*>(bytes.data() + offset), length);
    offset += length;
    std::int32_t score = 0;
    std::uint16_t basis_points = 0;
    if (!read_i32(bytes, offset, score) ||
        !read_u16(bytes, offset, basis_points)) {
      error = "truncated score or result in binary record";
      return false;
    }
    if (basis_points > kMaxResultBasisPoints) {
      error = "result out of range in binary record";
      return false;
    }
    const std::string key = fen_key(fen);
    if (key.empty() || !trioxide::fen::parse_fen(fen).has_value()) {
      error = "invalid FEN in binary record";
      return false;
    }
    if (outcomes.contains(key)) {
      error = "duplicate position key in binary file";
      return false;
    }
    AggregateEntry entry;
    entry.fen = std::move(fen);
    entry.score_sum = score;
    entry.score_count = 1;
    entry.result_sum =
        static_cast<double>(basis_points) / static_cast<double>(kMaxResultBasisPoints);
    entry.result_count = 1;
    outcomes.emplace(key, std::move(entry));
  }
  if (offset != bytes.size()) {
    error = "trailing bytes in binary file";
    return false;
  }
  return true;
}

bool read_outcomes_file(const std::string& path, bool binary,
                        OutcomeMap& outcomes, std::string& error) {
  std::ifstream input(path, std::ios::binary);
  if (!input) {
    error = "cannot read " + path;
    return false;
  }
  std::ostringstream content;
  content << input.rdbuf();
  if (!input.good() && !input.eof()) {
    error = "failed while reading " + path;
    return false;
  }
  const std::string text = content.str();
  if (binary) {
    std::vector<std::uint8_t> bytes(text.begin(), text.end());
    if (!decode_binary(bytes, outcomes, error)) {
      error = path + ": " + error;
      return false;
    }
    return true;
  }
  if (text.rfind("ARSD", 0) == 0) {
    error = path + ": existing file is binary; pass --format bin";
    return false;
  }
  if (!parse_text(text, outcomes, error)) {
    error = path + ": " + error;
    return false;
  }
  return true;
}

bool write_outcomes_file(const std::string& path, bool binary,
                         const OutcomeMap& outcomes, std::string& error) {
  try {
    const std::filesystem::path target(path);
    if (target.has_parent_path() && !target.parent_path().empty()) {
      std::error_code directory_error;
      std::filesystem::create_directories(target.parent_path(),
                                          directory_error);
      if (directory_error) {
        error = "cannot create directory for " + path + ": " +
                directory_error.message();
        return false;
      }
    }
    std::filesystem::path temporary = target;
    temporary += ".tmp";
    {
      std::ofstream output(temporary, std::ios::binary | std::ios::trunc);
      if (!output) {
        error = "cannot write " + temporary.string();
        return false;
      }
      if (binary) {
        const std::vector<std::uint8_t> bytes = encode_binary(outcomes);
        output.write(reinterpret_cast<const char*>(bytes.data()),
                     static_cast<std::streamsize>(bytes.size()));
      } else {
        const std::string text = format_text(outcomes);
        output.write(text.data(), static_cast<std::streamsize>(text.size()));
      }
      output.flush();
      if (!output) {
        error = "failed while writing " + temporary.string();
        return false;
      }
    }
    std::error_code rename_error;
    std::filesystem::rename(temporary, target, rename_error);
    if (rename_error) {
      std::error_code remove_error;
      std::filesystem::remove(temporary, remove_error);
      error = "cannot replace " + path + ": " + rename_error.message();
      return false;
    }
  } catch (const std::exception& exception) {
    error = std::string("output error: ") + exception.what();
    return false;
  }
  return true;
}

}  // namespace datagen
