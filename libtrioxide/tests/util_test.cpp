#include <cstdint>
#include <iostream>
#include <string_view>

#include "trioxide/util.hpp"

namespace {

int failures = 0;

void check(bool cond, std::string_view what) {
  if (!cond) {
    std::cerr << "FAIL: " << what << '\n';
    ++failures;
  }
}

}  // namespace

int main() {
  using namespace trioxide::util;

  const auto fields = split_fields("alpha  beta gamma");
  check(fields.size() == 3, "split_fields count");
  if (fields.size() == 3) {
    check(fields[0] == "alpha", "split_fields field 0");
    check(fields[1] == "beta", "split_fields field 1");
    check(fields[2] == "gamma", "split_fields field 2");
  }
  check(split_fields("").empty(), "split_fields empty");
  check(split_fields("   ").empty(), "split_fields delimiters only");

  const auto csv = split_fields("a,b,,c", ',');
  check(csv.size() == 3, "split_fields custom delimiter count");
  if (csv.size() == 3) {
    check(csv[0] == "a" && csv[1] == "b" && csv[2] == "c", "split_fields custom delimiter");
  }

  std::uint32_t value = 999;
  check(parse_unsigned("123", 1, value) && value == 123, "parse_unsigned 123");
  check(parse_unsigned("0", 0, value) && value == 0, "parse_unsigned zero");
  check(!parse_unsigned("0", 1, value), "parse_unsigned below minimum");
  check(!parse_unsigned("", 0, value), "parse_unsigned empty");
  check(!parse_unsigned("12x", 0, value), "parse_unsigned trailing character");
  check(!parse_unsigned("-1", 0, value), "parse_unsigned negative");
  check(!parse_unsigned("999999999999", 0, value), "parse_unsigned overflow");

  if (failures != 0) {
    std::cerr << failures << " check(s) failed\n";
    return 1;
  }
  std::cout << "util_test passed\n";
  return 0;
}
