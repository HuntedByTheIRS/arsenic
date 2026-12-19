#include "trioxide/tablebase.hpp"

#include <cctype>
#include <cerrno>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <iostream>
#include <sys/wait.h>
#include <unistd.h>

#include "trioxide/bitboard.hpp"
#include "trioxide/fen.hpp"
#include "trioxide/types.hpp"

namespace trioxide::tablebase {

namespace {

std::string trim(std::string_view text) {
  std::size_t begin = 0;
  while (begin < text.size() &&
         std::isspace(static_cast<unsigned char>(text[begin])) != 0) {
    ++begin;
  }
  std::size_t end = text.size();
  while (end > begin &&
         std::isspace(static_cast<unsigned char>(text[end - 1])) != 0) {
    --end;
  }
  return std::string(text.substr(begin, end - begin));
}

std::vector<std::string> split_endpoints(std::string_view endpoints) {
  std::vector<std::string> result;
  std::size_t start = 0;
  while (start <= endpoints.size()) {
    const std::size_t comma = endpoints.find(',', start);
    const std::size_t end =
        comma == std::string_view::npos ? endpoints.size() : comma;
    std::string endpoint = trim(endpoints.substr(start, end - start));
    if (!endpoint.empty()) {
      result.push_back(std::move(endpoint));
    }
    if (comma == std::string_view::npos) {
      break;
    }
    start = comma + 1;
  }
  return result;
}

bool is_unreserved(unsigned char ch) noexcept {
  return std::isalnum(ch) != 0 || ch == '-' || ch == '_' || ch == '.' ||
         ch == '~';
}

std::string quote_string(std::string_view json, std::size_t quote_index,
                         std::size_t& end_index) {
  if (quote_index >= json.size() || json[quote_index] != '"') {
    return {};
  }
  std::string value;
  for (std::size_t i = quote_index + 1; i < json.size(); ++i) {
    const char ch = json[i];
    if (ch == '\\' && i + 1 < json.size()) {
      ++i;
      value.push_back(json[i]);
      continue;
    }
    if (ch == '"') {
      end_index = i + 1;
      return value;
    }
    value.push_back(ch);
  }
  return {};
}

std::optional<std::string> json_string_field(std::string_view json,
                                             std::string_view key) {
  const std::string needle = "\"" + std::string(key) + "\"";
  const std::size_t position = json.find(needle);
  if (position == std::string_view::npos) {
    return std::nullopt;
  }
  std::size_t index = position + needle.size();
  while (index < json.size() &&
         std::isspace(static_cast<unsigned char>(json[index])) != 0) {
    ++index;
  }
  if (index >= json.size() || json[index] != ':') {
    return std::nullopt;
  }
  ++index;
  while (index < json.size() &&
         std::isspace(static_cast<unsigned char>(json[index])) != 0) {
    ++index;
  }
  std::size_t end = index;
  std::string value = quote_string(json, index, end);
  if (end == index) {
    return std::nullopt;
  }
  return value;
}

std::optional<int> json_int_field(std::string_view json,
                                  std::string_view key) {
  const std::string needle = "\"" + std::string(key) + "\"";
  const std::size_t position = json.find(needle);
  if (position == std::string_view::npos) {
    return std::nullopt;
  }
  std::size_t index = position + needle.size();
  while (index < json.size() &&
         std::isspace(static_cast<unsigned char>(json[index])) != 0) {
    ++index;
  }
  if (index >= json.size() || json[index] != ':') {
    return std::nullopt;
  }
  ++index;
  while (index < json.size() &&
         std::isspace(static_cast<unsigned char>(json[index])) != 0) {
    ++index;
  }
  if (json.compare(index, 4, "null") == 0) {
    return std::nullopt;
  }
  const std::size_t start = index;
  if (index < json.size() && json[index] == '-') {
    ++index;
  }
  while (index < json.size() &&
         std::isdigit(static_cast<unsigned char>(json[index])) != 0) {
    ++index;
  }
  if (index == start) {
    return std::nullopt;
  }
  try {
    return std::stoi(std::string(json.substr(start, index - start)));
  } catch (...) {
    return std::nullopt;
  }
}

std::string curl_get(const std::string& url, int timeout_ms) {
  int pipe_fds[2];
  if (pipe(pipe_fds) != 0) {
    return {};
  }
  const pid_t pid = fork();
  if (pid < 0) {
    close(pipe_fds[0]);
    close(pipe_fds[1]);
    return {};
  }
  if (pid == 0) {
    close(pipe_fds[0]);
    if (dup2(pipe_fds[1], STDOUT_FILENO) < 0) {
      _exit(127);
    }
    close(pipe_fds[1]);
    const int devnull = open("/dev/null", O_WRONLY);
    if (devnull >= 0) {
      dup2(devnull, STDERR_FILENO);
      close(devnull);
    }
    const double seconds =
        static_cast<double>(timeout_ms > 0 ? timeout_ms : 1500) / 1000.0;
    char time_buffer[32];
    std::snprintf(time_buffer, sizeof(time_buffer), "%.3f", seconds);
    execlp("curl", "curl", "--silent", "--show-error", "--fail", "--location",
           "--connect-timeout", "0.5", "--max-time", time_buffer, "--",
           url.c_str(), static_cast<char*>(nullptr));
    _exit(127);
  }
  close(pipe_fds[1]);
  std::string output;
  char buffer[4096];
  while (true) {
    const ssize_t count = read(pipe_fds[0], buffer, sizeof(buffer));
    if (count < 0) {
      if (errno == EINTR) {
        continue;
      }
      break;
    }
    if (count == 0) {
      break;
    }
    if (output.size() + static_cast<std::size_t>(count) > 4U * 1024U * 1024U) {
      break;
    }
    output.append(buffer, static_cast<std::size_t>(count));
  }
  close(pipe_fds[0]);
  int status = 0;
  while (waitpid(pid, &status, 0) < 0 && errno == EINTR) {
  }
  if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) {
    return {};
  }
  return output;
}

}  // namespace

std::string encode_fen(const position::Position& position) {
  const std::string fen = fen::to_fen(position);
  std::string encoded;
  encoded.reserve(fen.size() + 16);
  static constexpr char kHex[] = "0123456789ABCDEF";
  for (const unsigned char ch : fen) {
    if (is_unreserved(ch)) {
      encoded.push_back(static_cast<char>(ch));
    } else {
      encoded.push_back('%');
      encoded.push_back(kHex[ch >> 4]);
      encoded.push_back(kHex[ch & 0x0F]);
    }
  }
  return encoded;
}

std::string endpoint_url(std::string_view endpoint,
                         const position::Position& position) {
  std::string base = trim(endpoint);
  while (!base.empty() && base.back() == '/') {
    base.pop_back();
  }
  if (base.find("/standard") == std::string::npos) {
    base += "/standard";
  }
  return base + "?fen=" + encode_fen(position);
}

std::optional<ProbeResult> parse_response(std::string_view json) {
  const auto category = json_string_field(json, "category");
  if (!category.has_value() || category->empty()) {
    return std::nullopt;
  }
  ProbeResult result;
  result.category = *category;
  result.dtz = json_int_field(json, "dtz").value_or(0);
  result.dtm = json_int_field(json, "dtm").value_or(0);

  const std::size_t moves_position = json.find("\"moves\"");
  if (moves_position != std::string_view::npos) {
    const std::string needle = "\"uci\"";
    std::size_t cursor = moves_position + 7;
    while (result.moves_uci.size() < 256) {
      const std::size_t position = json.find(needle, cursor);
      if (position == std::string_view::npos) {
        break;
      }
      std::size_t index = position + needle.size();
      while (index < json.size() &&
             std::isspace(static_cast<unsigned char>(json[index])) != 0) {
        ++index;
      }
      if (index >= json.size() || json[index] != ':') {
        cursor = position + needle.size();
        continue;
      }
      ++index;
      while (index < json.size() &&
             std::isspace(static_cast<unsigned char>(json[index])) != 0) {
        ++index;
      }
      std::size_t end = index;
      std::string move = quote_string(json, index, end);
      if (end == index) {
        cursor = position + needle.size();
        continue;
      }
      if (!move.empty()) {
        result.moves_uci.push_back(std::move(move));
      }
      cursor = end;
    }
  }
  return result;
}

std::optional<ProbeResult> probe(const position::Position& position,
                                 std::string_view endpoints, int max_pieces,
                                 int timeout_ms) {
  if (max_pieces < 2 || max_pieces > 7) {
    return std::nullopt;
  }
  const int piece_count = bitboard::popcount(position.occupancy());
  if (piece_count > max_pieces) {
    return std::nullopt;
  }
  for (const std::string& endpoint : split_endpoints(endpoints)) {
    const std::string url = endpoint_url(endpoint, position);
    const std::string response = curl_get(url, timeout_ms);
    if (response.empty()) {
      continue;
    }
    auto result = parse_response(response);
    if (result.has_value()) {
      result->source = endpoint;
      return result;
    }
  }
  return std::nullopt;
}

}  // namespace trioxide::tablebase
