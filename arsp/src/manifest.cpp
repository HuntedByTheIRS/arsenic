#include "arsp/manifest.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <map>
#include <set>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#include "arsp/binary.hpp"
#include "arsp/format.hpp"
#include "arsp/sha256.hpp"

namespace arsp {

namespace {

struct JsonValue {
  enum class Type { Null, Bool, Number, Float, String, Array, Object };

  Type type = Type::Null;
  bool boolean = false;
  std::int64_t number = 0;
  double real = 0.0;
  std::string string;
  std::vector<JsonValue> array;
  std::map<std::string, JsonValue> object;

  const JsonValue* find(const std::string& key) const {
    if (type != Type::Object) {
      return nullptr;
    }
    const auto iterator = object.find(key);
    return iterator == object.end() ? nullptr : &iterator->second;
  }
};

class JsonParser {
 public:
  explicit JsonParser(std::string_view text) : text_(text) {}

  bool parse(JsonValue& value, std::string& error) {
    if (!parse_value(value, 0)) {
      error = error_;
      return false;
    }
    skip_space();
    if (position_ != text_.size()) {
      error = "trailing characters after JSON value";
      return false;
    }
    return true;
  }

 private:
  void skip_space() {
    while (position_ < text_.size() &&
           (text_[position_] == ' ' || text_[position_] == '\n' ||
            text_[position_] == '\r' || text_[position_] == '\t')) {
      ++position_;
    }
  }

  bool fail(const std::string& message) {
    if (error_.empty()) {
      error_ = message + " at byte " + std::to_string(position_);
    }
    return false;
  }

  bool parse_value(JsonValue& value, int depth) {
    if (depth > 64) {
      return fail("JSON nesting is too deep");
    }
    skip_space();
    if (position_ >= text_.size()) {
      return fail("unexpected end of JSON");
    }
    const char c = text_[position_];
    if (c == '{') {
      return parse_object(value, depth);
    }
    if (c == '[') {
      return parse_array(value, depth);
    }
    if (c == '"') {
      value.type = JsonValue::Type::String;
      return parse_string(value.string);
    }
    if (c == '-' || (c >= '0' && c <= '9')) {
      return parse_number(value);
    }
    if (text_.substr(position_, 4) == "true") {
      position_ += 4;
      value.type = JsonValue::Type::Bool;
      value.boolean = true;
      return true;
    }
    if (text_.substr(position_, 5) == "false") {
      position_ += 5;
      value.type = JsonValue::Type::Bool;
      value.boolean = false;
      return true;
    }
    if (text_.substr(position_, 4) == "null") {
      position_ += 4;
      value.type = JsonValue::Type::Null;
      return true;
    }
    return fail("unexpected JSON token");
  }

  bool parse_string(std::string& out) {
    if (position_ >= text_.size() || text_[position_] != '"') {
      return fail("expected string");
    }
    ++position_;
    out.clear();
    while (position_ < text_.size()) {
      const char c = text_[position_++];
      if (c == '"') {
        return true;
      }
      if (static_cast<unsigned char>(c) < 0x20) {
        return fail("control character in string");
      }
      if (c != '\\') {
        out.push_back(c);
        continue;
      }
      if (position_ >= text_.size()) {
        return fail("truncated escape");
      }
      const char escape = text_[position_++];
      switch (escape) {
        case '"':
          out.push_back('"');
          break;
        case '\\':
          out.push_back('\\');
          break;
        case '/':
          out.push_back('/');
          break;
        case 'b':
          out.push_back('\b');
          break;
        case 'f':
          out.push_back('\f');
          break;
        case 'n':
          out.push_back('\n');
          break;
        case 'r':
          out.push_back('\r');
          break;
        case 't':
          out.push_back('\t');
          break;
        case 'u': {
          if (position_ + 4 > text_.size()) {
            return fail("truncated unicode escape");
          }
          unsigned code = 0;
          for (int index = 0; index < 4; ++index) {
            const char digit = text_[position_++];
            code <<= 4;
            if (digit >= '0' && digit <= '9') {
              code |= static_cast<unsigned>(digit - '0');
            } else if (digit >= 'a' && digit <= 'f') {
              code |= static_cast<unsigned>(digit - 'a' + 10);
            } else if (digit >= 'A' && digit <= 'F') {
              code |= static_cast<unsigned>(digit - 'A' + 10);
            } else {
              return fail("invalid unicode escape");
            }
          }
          if (code < 0x80) {
            out.push_back(static_cast<char>(code));
          } else {
            return fail("only ASCII unicode escapes are supported");
          }
          break;
        }
        default:
          return fail("invalid escape");
      }
    }
    return fail("unterminated string");
  }

  bool parse_number(JsonValue& value) {
    const std::size_t start = position_;
    if (text_[position_] == '-') {
      ++position_;
    }
    if (position_ >= text_.size() ||
        !std::isdigit(static_cast<unsigned char>(text_[position_]))) {
      return fail("invalid number");
    }
    if (text_[position_] == '0') {
      ++position_;
    } else {
      while (position_ < text_.size() &&
             std::isdigit(static_cast<unsigned char>(text_[position_]))) {
        ++position_;
      }
    }
    bool fractional = false;
    if (position_ < text_.size() && text_[position_] == '.') {
      fractional = true;
      ++position_;
      if (position_ >= text_.size() ||
          !std::isdigit(static_cast<unsigned char>(text_[position_]))) {
        return fail("invalid number");
      }
      while (position_ < text_.size() &&
             std::isdigit(static_cast<unsigned char>(text_[position_]))) {
        ++position_;
      }
    }
    if (position_ < text_.size() &&
        (text_[position_] == 'e' || text_[position_] == 'E')) {
      fractional = true;
      ++position_;
      if (position_ < text_.size() &&
          (text_[position_] == '+' || text_[position_] == '-')) {
        ++position_;
      }
      if (position_ >= text_.size() ||
          !std::isdigit(static_cast<unsigned char>(text_[position_]))) {
        return fail("invalid number");
      }
      while (position_ < text_.size() &&
             std::isdigit(static_cast<unsigned char>(text_[position_]))) {
        ++position_;
      }
    }
    const std::string digits(text_.substr(start, position_ - start));
    if (fractional) {
      char* end = nullptr;
      const double parsed = std::strtod(digits.c_str(), &end);
      if (end != digits.c_str() + digits.size() || !std::isfinite(parsed)) {
        return fail("invalid number");
      }
      value.type = JsonValue::Type::Float;
      value.real = parsed;
      return true;
    }
    try {
      std::size_t consumed = 0;
      const long long parsed = std::stoll(digits, &consumed, 10);
      if (consumed != digits.size()) {
        return fail("invalid number");
      }
      value.type = JsonValue::Type::Number;
      value.number = static_cast<std::int64_t>(parsed);
      return true;
    } catch (const std::exception&) {
      return fail("number is out of range");
    }
  }

  bool parse_array(JsonValue& value, int depth) {
    value.type = JsonValue::Type::Array;
    ++position_;
    skip_space();
    if (position_ < text_.size() && text_[position_] == ']') {
      ++position_;
      return true;
    }
    while (true) {
      JsonValue element;
      if (!parse_value(element, depth + 1)) {
        return false;
      }
      value.array.push_back(std::move(element));
      skip_space();
      if (position_ >= text_.size()) {
        return fail("unterminated array");
      }
      if (text_[position_] == ']') {
        ++position_;
        return true;
      }
      if (text_[position_] != ',') {
        return fail("expected comma or closing bracket");
      }
      ++position_;
    }
  }

  bool parse_object(JsonValue& value, int depth) {
    value.type = JsonValue::Type::Object;
    ++position_;
    skip_space();
    if (position_ < text_.size() && text_[position_] == '}') {
      ++position_;
      return true;
    }
    while (true) {
      skip_space();
      std::string key;
      if (!parse_string(key)) {
        return false;
      }
      skip_space();
      if (position_ >= text_.size() || text_[position_] != ':') {
        return fail("expected colon");
      }
      ++position_;
      JsonValue element;
      if (!parse_value(element, depth + 1)) {
        return false;
      }
      if (value.object.contains(key)) {
        return fail("duplicate object key");
      }
      value.object.emplace(std::move(key), std::move(element));
      skip_space();
      if (position_ >= text_.size()) {
        return fail("unterminated object");
      }
      if (text_[position_] == '}') {
        ++position_;
        return true;
      }
      if (text_[position_] != ',') {
        return fail("expected comma or closing brace");
      }
      ++position_;
    }
  }

  std::string_view text_;
  std::size_t position_ = 0;
  std::string error_;
};

bool get_string(const JsonValue& object, const std::string& key,
                std::string& value, std::string& error) {
  const JsonValue* field = object.find(key);
  if (field == nullptr || field->type != JsonValue::Type::String) {
    error = "manifest field '" + key + "' must be a string";
    return false;
  }
  value = field->string;
  return true;
}

bool get_uint(const JsonValue& object, const std::string& key,
              std::uint64_t& value, std::string& error) {
  const JsonValue* field = object.find(key);
  if (field == nullptr || field->type != JsonValue::Type::Number ||
      field->number < 0) {
    error = "manifest field '" + key + "' must be a nonnegative integer";
    return false;
  }
  value = static_cast<std::uint64_t>(field->number);
  return true;
}

bool valid_sha256_text(const std::string& text) {
  if (text.size() != 64) {
    return false;
  }
  for (const char c : text) {
    if (!is_hex_digit(c)) {
      return false;
    }
  }
  return true;
}

bool parse_hex_u64(const std::string& text, std::uint64_t& value) {
  if (text.size() != 16) {
    return false;
  }
  value = 0;
  for (const char c : text) {
    if (!is_hex_digit(c)) {
      return false;
    }
    value = (value << 4) |
            static_cast<std::uint64_t>(c <= '9' ? c - '0' : c - 'a' + 10);
  }
  return true;
}

std::string format_hex_u64(std::uint64_t value) {
  std::array<std::uint8_t, 8> bytes{};
  for (int index = 0; index < 8; ++index) {
    bytes[index] = static_cast<std::uint8_t>(
        (value >> (56 - index * 8)) & 0xFFu);
  }
  return to_hex(bytes);
}

void append_json_string(std::string& out, const std::string& value) {
  out.push_back('"');
  for (const char c : value) {
    switch (c) {
      case '"':
        out += "\\\"";
        break;
      case '\\':
        out += "\\\\";
        break;
      case '\b':
        out += "\\b";
        break;
      case '\f':
        out += "\\f";
        break;
      case '\n':
        out += "\\n";
        break;
      case '\r':
        out += "\\r";
        break;
      case '\t':
        out += "\\t";
        break;
      default:
        if (static_cast<unsigned char>(c) < 0x20) {
          char buffer[8];
          std::snprintf(buffer, sizeof(buffer), "\\u%04x",
                        static_cast<unsigned>(static_cast<unsigned char>(c)));
          out += buffer;
        } else {
          out.push_back(c);
        }
        break;
    }
  }
  out.push_back('"');
}

}  // namespace

bool valid_manifest_relative_path(const std::string& path) {
  if (path.empty() || path.front() == '/' || path.front() == '\\') {
    return false;
  }
  if (path.find('\\') != std::string::npos) {
    return false;
  }
  std::size_t start = 0;
  while (start <= path.size()) {
    const std::size_t slash = path.find('/', start);
    const std::string_view part =
        slash == std::string::npos
            ? std::string_view(path).substr(start)
            : std::string_view(path).substr(start, slash - start);
    if (part.empty() || part == "." || part == "..") {
      return false;
    }
    if (slash == std::string::npos) {
      break;
    }
    start = slash + 1;
  }
  return true;
}

bool parse_shard_array(const JsonValue& shards,
                       const std::set<std::string>& model_hashes,
                       std::set<std::string>& shard_hashes,
                       std::vector<ShardEntry>& out,
                       std::uint64_t& total_positions,
                       const std::string& path, std::string& error) {
  for (const JsonValue& item : shards.array) {
    if (item.type != JsonValue::Type::Object) {
      error = path + ": shard entry must be an object";
      return false;
    }
    ShardEntry entry;
    std::uint64_t bytes = 0;
    std::uint64_t positions_value = 0;
    std::uint64_t frames = 0;
    std::string shard_id_text;
    if (!get_string(item, "file", entry.file, error) ||
        !get_string(item, "sha256", entry.sha256, error) ||
        !get_uint(item, "bytes", bytes, error) ||
        !get_uint(item, "positions", positions_value, error) ||
        !get_uint(item, "frames", frames, error) ||
        !get_string(item, "shard_id", shard_id_text, error) ||
        !get_string(item, "model", entry.model, error)) {
      error = path + ": " + error;
      return false;
    }
    if (!valid_manifest_relative_path(entry.file) ||
        !valid_sha256_text(entry.sha256) || frames == 0 ||
        frames > 0xFFFFFFFFu ||
        !parse_hex_u64(shard_id_text, entry.shard_id) ||
        !model_hashes.contains(entry.model) ||
        !shard_hashes.insert(entry.sha256).second) {
      error = path + ": invalid shard entry";
      return false;
    }
    entry.bytes = bytes;
    entry.positions = positions_value;
    entry.frames = static_cast<std::uint32_t>(frames);
    total_positions += entry.positions;
    out.push_back(std::move(entry));
  }
  return true;
}

bool load_manifest(const std::string& path, DatasetManifest& manifest,
                   std::string& error) {
  std::ifstream input(path, std::ios::binary);
  if (!input) {
    error = "cannot read " + path;
    return false;
  }
  std::string text((std::istreambuf_iterator<char>(input)),
                   std::istreambuf_iterator<char>());
  if (!input.good() && !input.eof()) {
    error = "failed while reading " + path;
    return false;
  }
  JsonValue root;
  JsonParser parser(text);
  if (!parser.parse(root, error)) {
    error = path + ": " + error;
    return false;
  }
  if (root.type != JsonValue::Type::Object) {
    error = path + ": manifest root must be an object";
    return false;
  }

  DatasetManifest parsed;
  if (!get_string(root, "format", parsed.format, error)) {
    error = path + ": " + error;
    return false;
  }
  std::uint64_t version = 0;
  std::uint64_t schema = 0;
  std::uint64_t positions = 0;
  if (!get_uint(root, "version", version, error) ||
      !get_uint(root, "schema_id", schema, error) ||
      !get_uint(root, "positions", positions, error)) {
    error = path + ": " + error;
    return false;
  }
  if (parsed.format != "arsp" ||
      (version != kFormatVersion && version != 2) || schema > 0xFFFFu ||
      !is_supported_schema(static_cast<std::uint16_t>(schema))) {
    error = path + ": unsupported manifest format or version";
    return false;
  }
  parsed.version = static_cast<std::uint16_t>(version);
  parsed.schema_id = static_cast<std::uint16_t>(schema);
  parsed.positions = positions;

  const JsonValue* models = root.find("models");
  if (models == nullptr || models->type != JsonValue::Type::Array) {
    error = path + ": manifest models must be an array";
    return false;
  }

  std::set<std::string> model_hashes;
  for (const JsonValue& item : models->array) {
    if (item.type != JsonValue::Type::Object) {
      error = path + ": model entry must be an object";
      return false;
    }
    ModelEntry entry;
    std::uint64_t bytes = 0;
    if (!get_string(item, "file", entry.file, error) ||
        !get_string(item, "sha256", entry.sha256, error) ||
        !get_uint(item, "bytes", bytes, error)) {
      error = path + ": " + error;
      return false;
    }
    if (!valid_manifest_relative_path(entry.file) ||
        !valid_sha256_text(entry.sha256) ||
        bytes != model_file_bytes(parsed.schema_id)) {
      error = path + ": invalid model entry";
      return false;
    }
    if (!model_hashes.insert(entry.sha256).second) {
      error = path + ": duplicate model entry";
      return false;
    }
    entry.bytes = bytes;
    parsed.models.push_back(std::move(entry));
  }

  std::set<std::string> shard_hashes;
  std::uint64_t total_positions = 0;
  if (version == kFormatVersion) {
    const JsonValue* shards = root.find("shards");
    if (shards == nullptr || shards->type != JsonValue::Type::Array) {
      error = path + ": manifest shards must be an array";
      return false;
    }
    if (!parse_shard_array(*shards, model_hashes, shard_hashes, parsed.shards,
                           total_positions, path, error)) {
      return false;
    }
  } else {
    const JsonValue* pages = root.find("shard_pages");
    if (pages == nullptr || pages->type != JsonValue::Type::Array) {
      error = path + ": manifest shard_pages must be an array";
      return false;
    }
    const std::filesystem::path manifest_dir =
        std::filesystem::path(path).parent_path();
    for (const JsonValue& descriptor : pages->array) {
      if (descriptor.type != JsonValue::Type::Object) {
        error = path + ": shard page descriptor must be an object";
        return false;
      }
      std::string page_file;
      std::string page_sha;
      std::uint64_t page_bytes = 0;
      std::uint64_t page_shards = 0;
      std::uint64_t page_positions = 0;
      if (!get_string(descriptor, "file", page_file, error) ||
          !get_string(descriptor, "sha256", page_sha, error) ||
          !get_uint(descriptor, "bytes", page_bytes, error) ||
          !get_uint(descriptor, "shards", page_shards, error) ||
          !get_uint(descriptor, "positions", page_positions, error)) {
        error = path + ": " + error;
        return false;
      }
      if (!valid_manifest_relative_path(page_file) ||
          !valid_sha256_text(page_sha) || page_bytes == 0 ||
          page_shards == 0 || page_positions == 0) {
        error = path + ": invalid shard page descriptor";
        return false;
      }
      const std::filesystem::path page_path = manifest_dir / page_file;
      std::ifstream page_input(page_path, std::ios::binary);
      if (!page_input) {
        error = path + ": cannot read shard page " + page_file;
        return false;
      }
      std::string page_text((std::istreambuf_iterator<char>(page_input)),
                            std::istreambuf_iterator<char>());
      if (!page_input.good() && !page_input.eof()) {
        error = path + ": failed while reading shard page " + page_file;
        return false;
      }
      if (page_text.size() != page_bytes) {
        error = path + ": shard page size mismatch for " + page_file;
        return false;
      }
      const Sha256Digest digest = sha256(std::span<const std::uint8_t>(
          reinterpret_cast<const std::uint8_t*>(page_text.data()),
          page_text.size()));
      if (to_hex(digest) != page_sha) {
        error = path + ": shard page SHA-256 mismatch for " + page_file;
        return false;
      }
      JsonValue page_root;
      JsonParser page_parser(page_text);
      if (!page_parser.parse(page_root, error)) {
        error = page_file + ": " + error;
        return false;
      }
      if (page_root.type != JsonValue::Type::Object) {
        error = page_file + ": page root must be an object";
        return false;
      }
      std::string page_format;
      std::uint64_t page_version = 0;
      std::uint64_t page_schema = 0;
      std::uint64_t page_declared_positions = 0;
      if (!get_string(page_root, "format", page_format, error) ||
          !get_uint(page_root, "version", page_version, error) ||
          !get_uint(page_root, "schema_id", page_schema, error) ||
          !get_uint(page_root, "positions", page_declared_positions, error)) {
        error = page_file + ": " + error;
        return false;
      }
      if (page_format != "arsp-shard-page" || page_version != 1 ||
          page_schema != parsed.schema_id ||
          page_declared_positions != page_positions) {
        error = page_file + ": invalid shard page header";
        return false;
      }
      const JsonValue* page_shards_value = page_root.find("shards");
      if (page_shards_value == nullptr ||
          page_shards_value->type != JsonValue::Type::Array) {
        error = page_file + ": page shards must be an array";
        return false;
      }
      const std::size_t before = parsed.shards.size();
      const std::uint64_t positions_before = total_positions;
      if (!parse_shard_array(*page_shards_value, model_hashes, shard_hashes,
                             parsed.shards, total_positions, page_file,
                             error)) {
        return false;
      }
      if (parsed.shards.size() - before != page_shards ||
          total_positions - positions_before != page_positions) {
        error = page_file + ": shard page count mismatch";
        return false;
      }
    }
  }
  if (total_positions != parsed.positions) {
    error = path + ": manifest positions total does not match shards";
    return false;
  }
  manifest = std::move(parsed);
  return true;
}

bool save_manifest(const std::string& path, const DatasetManifest& manifest,
                   std::string& error) {
  std::string out;
  out += "{\n";
  out += "  \"format\": \"arsp\",\n";
  out += "  \"version\": " + std::to_string(manifest.version) + ",\n";
  out += "  \"schema_id\": " + std::to_string(manifest.schema_id) + ",\n";
  out += "  \"models\": [";
  if (!manifest.models.empty()) {
    out += "\n";
  }
  for (std::size_t index = 0; index < manifest.models.size(); ++index) {
    const ModelEntry& entry = manifest.models[index];
    out += "    {\n";
    out += "      \"file\": ";
    append_json_string(out, entry.file);
    out += ",\n";
    out += "      \"sha256\": ";
    append_json_string(out, entry.sha256);
    out += ",\n";
    out += "      \"bytes\": " + std::to_string(entry.bytes) + "\n";
    out += "    }";
    out += index + 1 < manifest.models.size() ? ",\n" : "\n";
  }
  out += manifest.models.empty() ? "],\n" : "  ],\n";
  out += "  \"shards\": [";
  if (!manifest.shards.empty()) {
    out += "\n";
  }
  for (std::size_t index = 0; index < manifest.shards.size(); ++index) {
    const ShardEntry& entry = manifest.shards[index];
    out += "    {\n";
    out += "      \"file\": ";
    append_json_string(out, entry.file);
    out += ",\n";
    out += "      \"sha256\": ";
    append_json_string(out, entry.sha256);
    out += ",\n";
    out += "      \"bytes\": " + std::to_string(entry.bytes) + ",\n";
    out += "      \"positions\": " + std::to_string(entry.positions) + ",\n";
    out += "      \"frames\": " + std::to_string(entry.frames) + ",\n";
    out += "      \"shard_id\": ";
    append_json_string(out, format_hex_u64(entry.shard_id));
    out += ",\n";
    out += "      \"model\": ";
    append_json_string(out, entry.model);
    out += "\n";
    out += "    }";
    out += index + 1 < manifest.shards.size() ? ",\n" : "\n";
  }
  out += manifest.shards.empty() ? "],\n" : "  ],\n";
  out += "  \"positions\": " + std::to_string(manifest.positions) + "\n";
  out += "}\n";

  const std::string temporary = path + ".tmp";
  {
    std::ofstream output(temporary, std::ios::binary | std::ios::trunc);
    if (!output) {
      error = "cannot write " + temporary;
      return false;
    }
    output.write(out.data(), static_cast<std::streamsize>(out.size()));
    output.flush();
    if (!output) {
      error = "failed while writing " + temporary;
      return false;
    }
  }
  std::error_code rename_error;
  std::filesystem::rename(temporary, path, rename_error);
  if (rename_error) {
    std::error_code remove_error;
    std::filesystem::remove(path, remove_error);
    rename_error.clear();
    std::filesystem::rename(temporary, path, rename_error);
    if (rename_error) {
      std::filesystem::remove(temporary, remove_error);
      error = "cannot replace " + path + ": " + rename_error.message();
      return false;
    }
  }
  return true;
}

void recompute_manifest_positions(DatasetManifest& manifest) {
  manifest.positions = 0;
  for (const ShardEntry& entry : manifest.shards) {
    manifest.positions += entry.positions;
  }
}

}  // namespace arsp
