#pragma once

#include <cstddef>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "scent/format.hpp"

namespace scent {

struct ResidualCluster {
  std::string predicate;
  std::string value;
  std::size_t count = 0;
  double mean_signed_cp = 0.0;
  double mean_abs_cp = 0.0;
  double potential_mae_reduction_cp = 0.0;
};

struct ResidualReport {
  std::size_t positions = 0;
  double mean_signed_cp = 0.0;
  double mean_abs_cp = 0.0;
  std::vector<ResidualCluster> clusters;
};

std::optional<ResidualReport> analyze_residual(
    const Network& network, std::string_view data_path,
    std::size_t min_count = 20, std::string* error = nullptr);

}  // namespace scent
