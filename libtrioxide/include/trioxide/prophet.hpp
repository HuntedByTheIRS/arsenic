#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string_view>
#include <vector>

#include "trioxide/position.hpp"

namespace trioxide::prophet {

// Feature order matches tools/search_prophet/features.py.
inline constexpr std::size_t kFeatureCount = 30;

using Features = std::array<float, kFeatureCount>;

Features extract_features(const position::Position& position);

// Inference for the exported Search Prophet network. The runtime file format is
// written by tools/search_prophet/train.py.
class Model {
 public:
  bool load(std::string_view path);
  bool loaded() const noexcept { return loaded_; }
  float predict(const Features& features) const noexcept;
  double predict_cp(const Features& features) const noexcept;
  double target_cap() const noexcept { return target_cap_; }
  int threshold() const noexcept { return threshold_; }

 private:
  struct Layer {
    std::size_t input_size = 0;
    std::size_t output_size = 0;
    std::vector<float> weights;
    std::vector<float> bias;
  };

  std::vector<float> mean_;
  std::vector<float> scale_;
  std::vector<Layer> layers_;
  double target_cap_ = 1000.0;
  int threshold_ = 150;
  bool loaded_ = false;
};

}  // namespace trioxide::prophet
