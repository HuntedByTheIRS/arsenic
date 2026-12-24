#pragma once

#include <string>
#include <vector>

#include "scent/format.hpp"

namespace scent {

struct AuditResult {
  std::string name;
  bool passed = false;
  std::string detail;
};

// Runs the v1 concept invariant suite against a network.
std::vector<AuditResult> audit(const Network& network);

}  // namespace scent
