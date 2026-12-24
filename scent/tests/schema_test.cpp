#include <iostream>
#include <string>
#include <string_view>

#include "scent/format.hpp"
#include "scent/schema.hpp"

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
  check(network.input_count == schema::kInputCount,
        "default input_count matches schema");
  check(network.feature_groups.size() == schema::kFeatureGroups.size(),
        "default feature group count matches schema");
  for (std::size_t index = 0; index < schema::kFeatureGroups.size(); ++index) {
    const auto& expected = schema::kFeatureGroups[index];
    const FeatureGroup& actual = network.feature_groups[index];
    check(actual.extractor_id == expected.extractor_id &&
              actual.extractor_version == expected.extractor_version &&
              actual.row_offset == expected.row_offset &&
              actual.row_count == expected.row_count,
          "feature group matches schema");
  }
  check(network.concepts.size() == schema::kDefaultConcepts.size(),
        "default concept count matches schema");
  for (std::size_t index = 0; index < schema::kDefaultConcepts.size();
       ++index) {
    const auto& expected = schema::kDefaultConcepts[index];
    const Concept& actual = network.concepts[index];
    check(actual.name_view() == expected.name, "concept name matches schema");
    check(actual.hidden == expected.hidden, "concept hidden matches schema");
    check(actual.feature_row_offset == expected.row_offset &&
              actual.feature_row_count == expected.row_count,
          "concept feature range matches schema");
    check(!actual.residual_bound_cp.empty() &&
              actual.residual_bound_cp[0] == expected.bound,
          "concept bound matches schema");
  }
  const Network v2 = make_v2_network();
  check(v2.input_count == schema::kInputCountV2,
        "v2 input_count matches schema");
  check(v2.feature_groups.size() == schema::kFeatureGroupsV2.size(),
        "v2 feature group count matches schema");
  for (std::size_t index = 0; index < schema::kFeatureGroupsV2.size(); ++index) {
    const auto& expected = schema::kFeatureGroupsV2[index];
    const FeatureGroup& actual = v2.feature_groups[index];
    check(actual.extractor_id == expected.extractor_id &&
              actual.extractor_version == expected.extractor_version &&
              actual.row_offset == expected.row_offset &&
              actual.row_count == expected.row_count,
          "v2 feature group matches schema");
  }
  check(v2.concepts.size() == schema::kDefaultConceptsV2.size(),
        "v2 concept count matches schema");
  for (std::size_t index = 0; index < schema::kDefaultConceptsV2.size();
       ++index) {
    const auto& expected = schema::kDefaultConceptsV2[index];
    const Concept& actual = v2.concepts[index];
    check(actual.name_view() == expected.name, "v2 concept name matches schema");
    check(actual.hidden == expected.hidden, "v2 concept hidden matches schema");
    check(actual.feature_row_offset == expected.row_offset &&
              actual.feature_row_count == expected.row_count,
          "v2 concept feature range matches schema");
    check(!actual.residual_bound_cp.empty() &&
              actual.residual_bound_cp[0] == expected.bound,
          "v2 concept bound matches schema");
  }
  const Network v3 = make_v3_global_network();
  const ValidationReport v3_report = validate(v3);
  check(v3_report.valid, "v3 network validates");
  check(v3.concepts.size() == 9, "v3 network has nine concepts");
  check(v3.concepts.back().name_view() == "global" &&
            v3.concepts.back().hidden == 512 &&
            v3.concepts.back().feature_row_count == 901,
        "v3 global concept layout matches");
  check(v3.input_count == schema::kInputCount, "v3 input count matches schema");
  if (failures != 0) {
    std::cerr << failures << " check(s) failed\n";
    return 1;
  }
  std::cout << "scent schema_test passed\n";
  return 0;
}
