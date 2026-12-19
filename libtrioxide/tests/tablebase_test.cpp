#include <cassert>
#include <iostream>
#include <string>
#include <string_view>

#include "trioxide/fen.hpp"
#include "trioxide/tablebase.hpp"

namespace {

void check(bool condition, const char* message) {
  if (!condition) {
    std::cerr << "tablebase test failed: " << message << '\n';
    std::abort();
  }
}

}  // namespace

int main() {
  const auto position = trioxide::fen::parse_fen(
      "8/8/8/8/8/8/5K2/7k w - - 0 1");
  check(position.has_value(), "parse position");
  const std::string encoded = trioxide::tablebase::encode_fen(*position);
  check(encoded.find(' ') == std::string::npos, "FEN spaces are encoded");
  check(encoded.find("%2F") != std::string::npos, "FEN slashes are encoded");
  check(trioxide::tablebase::endpoint_url("https://tablebase.lichess.ovh/",
                                          *position) ==
            "https://tablebase.lichess.ovh/standard?fen=" + encoded,
        "endpoint URL joins base and FEN");
  check(trioxide::tablebase::endpoint_url(
            "https://tablebase.lichess.org/standard", *position) ==
            "https://tablebase.lichess.org/standard?fen=" + encoded,
        "endpoint URL keeps an existing standard path");

  constexpr std::string_view sample =
      R"({"checkmate":false,"stalemate":false,"variant_win":false,"variant_loss":false,"insufficient_material":false,"dtz":1,"precise_dtz":1,"dtm":17,"dtw":null,"dtc":null,"category":"win","moves":[{"uci":"e2e4","san":"e4","zeroing":true,"conversion":false,"checkmate":false,"stalemate":false,"variant_win":false,"variant_loss":false,"insufficient_material":false,"dtz":1,"precise_dtz":1,"dtm":17,"dtw":null,"dtc":null,"category":"win"},{"uci":"d2d4","san":"d4","zeroing":true,"conversion":false,"checkmate":false,"stalemate":false,"variant_win":false,"variant_loss":false,"insufficient_material":false,"dtz":1,"precise_dtz":1,"dtm":17,"dtw":null,"dtc":null,"category":"win"}]})";
  const auto parsed = trioxide::tablebase::parse_response(sample);
  check(parsed.has_value(), "parse tablebase response");
  check(parsed->category == "win", "category parsed");
  check(parsed->dtz == 1, "dtz parsed");
  check(parsed->dtm == 17, "dtm parsed");
  check(parsed->moves_uci.size() == 2, "moves parsed");
  check(parsed->moves_uci[0] == "e2e4", "first move parsed");
  check(parsed->moves_uci[1] == "d2d4", "second move parsed");

  check(!trioxide::tablebase::parse_response(R"({"error":"invalid"})"),
        "error response has no result");
  check(!trioxide::tablebase::parse_response("not json"),
        "garbage has no result");

  std::cout << "tablebase tests passed\n";
  return 0;
}
