#pragma once

#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "trioxide/position.hpp"

namespace trioxide::tablebase {

inline constexpr std::string_view kDefaultEndpoints =
    "https://tablebase.lichess.ovh,https://tablebase.lichess.org";

struct ProbeResult {
  std::string category;
  int dtz = 0;
  int dtm = 0;
  std::vector<std::string> moves_uci;
  std::string source;
};

// Percent-encodes the FEN for a tablebase query.
std::string encode_fen(const position::Position& position);

// Joins a base endpoint with /standard and the encoded FEN query.
std::string endpoint_url(std::string_view endpoint,
                         const position::Position& position);

// Parses the JSON returned by the Lichess tablebase API. Exposed for tests.
std::optional<ProbeResult> parse_response(std::string_view json);

// Probes endpoints in order until one returns a usable standard tablebase
// response. Returns no value when the position is outside max_pieces, every
// endpoint fails, or curl is unavailable.
std::optional<ProbeResult> probe(const position::Position& position,
                                 std::string_view endpoints, int max_pieces,
                                 int timeout_ms);

}  // namespace trioxide::tablebase
