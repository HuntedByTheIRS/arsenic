#include <iostream>
#include <string_view>

#include "scent/audit.hpp"
#include "scent/format.hpp"

namespace {

int failures = 0;

void check(bool condition, std::string_view what) {
  if (!condition) {
    std::cerr << "FAIL: " << what << '\n';
    ++failures;
  }
}

}  // namespace

int main() {
  using namespace scent;
  const Network network = make_default_network();
  const std::vector<AuditResult> results = audit(network);
  check(!results.empty(), "audit returns results");
  for (const AuditResult& result : results) {
    check(result.passed, result.name + ": " + result.detail);
  }
  bool saw_material = false;
  bool saw_endgame = false;
  for (const AuditResult& result : results) {
    saw_material = saw_material || result.name == "material";
    saw_endgame = saw_endgame || result.name == "endgame";
  }
  check(saw_material, "audit covers material");
  check(saw_endgame, "audit covers endgame");
  Network anchorless = make_default_network();
  anchorless.flags = 0;
  const std::vector<AuditResult> anchorless_results = audit(anchorless);
  bool saw_skipped_endgame = false;
  for (const AuditResult& result : anchorless_results) {
    check(result.passed || result.skipped,
          "anchorless " + result.name + ": " + result.detail);
    if (result.name == "endgame") {
      saw_skipped_endgame = result.skipped;
    }
  }
  check(saw_skipped_endgame, "anchorless audit skips endgame invariant");
  if (failures != 0) {
    std::cerr << failures << " check(s) failed\n";
    return 1;
  }
  std::cout << "scent audit_test passed\n";
  return 0;
}
