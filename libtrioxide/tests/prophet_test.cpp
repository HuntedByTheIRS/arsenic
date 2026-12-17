#include <array>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <string_view>

#include "trioxide/fen.hpp"
#include "trioxide/prophet.hpp"

namespace {

int failures = 0;

void check(bool cond, std::string_view what) {
  if (!cond) {
    std::cerr << "FAIL: " << what << '\n';
    ++failures;
  }
}

void compare_features(const trioxide::prophet::Features& actual,
                      const std::array<float, 30>& expected,
                      std::string_view label) {
  for (std::size_t i = 0; i < expected.size(); ++i) {
    if (std::fabs(actual[i] - expected[i]) > 1e-3F) {
      std::cerr << "FAIL: " << label << " feature " << i << " got "
                << actual[i] << " expected " << expected[i] << '\n';
      ++failures;
    }
  }
}

}  // namespace

int main() {
  using namespace trioxide::fen;
  using namespace trioxide::prophet;

  const auto start = parse_fen(kStartFen);
  check(start.has_value(), "parse start FEN");
  if (start.has_value()) {
    const std::array<float, 30> expected{
        0.0F, 1.0F, 1.0F, 1.0F, 1.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F,
        0.0F, 0.0F, 0.5F, 0.5F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 1.0F,
        1.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 1.0F, 1.0F, 0.0F,
    };
    compare_features(extract_features(*start), expected, "start");
  }

  const auto kiwipete = parse_fen(
      "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1");
  check(kiwipete.has_value(), "parse Kiwipete FEN");
  if (kiwipete.has_value()) {
    const std::array<float, 30> expected{
        0.0F, 1.0F, 1.0F, 1.0F, 1.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F,
        0.0F, 0.0F, 1.2F, 1.075F, 0.0F, 0.8F, 0.0F, 0.2F, 0.2F, 0.333333F,
        1.0F, 0.266667F, 0.266667F, 0.833333F, 1.16667F, 0.166667F, 0.0F,
        1.0F, 1.0F, 0.0F,
    };
    compare_features(extract_features(*kiwipete), expected, "kiwipete");
  }

  Model missing;
  check(!missing.load("definitely-not-a-prophet-model.sprp"), "missing model fails");
  check(!missing.loaded(), "missing model stays unloaded");

  const char* path = "prophet_test_model.sprp";
  {
    std::ofstream out(path);
    out << "SPRP1\n30 1 1000 150\n";
    for (int i = 0; i < 30; ++i) {
      out << "0 ";
    }
    out << "\n";
    for (int i = 0; i < 30; ++i) {
      out << "1 ";
    }
    out << "\n1 30\n0\n";
    for (int i = 0; i < 30; ++i) {
      out << (i == 12 ? "1 " : "0 ");
    }
    out << "\n";
  }
  Model model;
  check(model.load(path), "load temporary model");
  check(model.loaded(), "temporary model loaded");
  check(model.threshold() == 150, "model threshold");
  if (start.has_value()) {
    const float prediction = model.predict(extract_features(*start));
    check(std::fabs(prediction - 0.622459F) < 1e-3F, "start model prediction");
  }
  if (kiwipete.has_value()) {
    const float prediction = model.predict(extract_features(*kiwipete));
    check(std::fabs(prediction - 0.768525F) < 1e-3F, "kiwipete model prediction");
  }
  std::remove(path);

  if (failures != 0) {
    std::cerr << failures << " failure(s)\n";
    return 1;
  }
  std::cout << "prophet tests passed\n";
  return 0;
}
