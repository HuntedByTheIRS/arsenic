#include "scent/ledger.hpp"

#include <cmath>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <utility>

namespace scent {

namespace {

std::string sanitize(std::string_view text) {
  std::string result;
  result.reserve(text.size());
  for (const char character : text) {
    if (character == '\t' || character == '\r' || character == '\n') {
      result.push_back(' ');
    } else {
      result.push_back(character);
    }
  }
  return result;
}

std::string format_record(const LedgerRecord& record) {
  std::ostringstream out;
  out << sanitize(record.date) << '\t' << sanitize(record.concept_name) << '\t'
      << sanitize(record.feature_group) << '\t' << sanitize(record.parent)
      << '\t';
  if (record.cp_mae.has_value()) {
    out << *record.cp_mae;
  }
  out << '\t';
  if (record.tactics_passed.has_value()) {
    out << *record.tactics_passed;
  }
  out << '\t';
  if (record.tactics_total.has_value()) {
    out << *record.tactics_total;
  }
  out << '\t';
  if (record.elo.has_value()) {
    out << *record.elo;
  }
  out << '\t' << sanitize(record.verdict) << '\t' << sanitize(record.notes)
      << '\n';
  return out.str();
}

bool validate(const LedgerRecord& record, std::string* error) {
  auto fail = [&](std::string message) {
    if (error != nullptr) {
      *error = std::move(message);
    }
    return false;
  };
  if (record.date.empty()) {
    return fail("date is required");
  }
  if (record.concept_name.empty()) {
    return fail("concept is required");
  }
  if (record.feature_group.empty()) {
    return fail("feature_group is required");
  }
  if (record.parent.empty()) {
    return fail("parent is required");
  }
  if (record.verdict != "PASS" && record.verdict != "FAIL" &&
      record.verdict != "PROPOSED" && record.verdict != "PENDING") {
    return fail("verdict must be PASS, FAIL, PROPOSED, or PENDING");
  }
  if (record.cp_mae.has_value() &&
      (!std::isfinite(*record.cp_mae) || *record.cp_mae < 0.0)) {
    return fail("cp_mae must be finite and nonnegative");
  }
  if (record.elo.has_value() && !std::isfinite(*record.elo)) {
    return fail("elo must be finite");
  }
  if (record.tactics_passed.has_value() !=
      record.tactics_total.has_value()) {
    return fail("tactics_passed and tactics_total must be supplied together");
  }
  if (record.tactics_passed.has_value() &&
      *record.tactics_passed > *record.tactics_total) {
    return fail("tactics_passed exceeds tactics_total");
  }
  return true;
}

}  // namespace

std::string_view ledger_header() noexcept {
  return "date\tconcept\tfeature_group\tparent\tcp_mae\ttactics_passed"
         "\ttactics_total\telo\tverdict\tnotes";
}

bool append_ledger_record(std::string_view path, const LedgerRecord& record,
                          std::string* error) {
  if (!validate(record, error)) {
    return false;
  }
  const std::filesystem::path ledger_path{std::string(path)};
  const bool exists = std::filesystem::exists(ledger_path);
  if (exists && std::filesystem::file_size(ledger_path) > 0) {
    std::ifstream input{ledger_path};
    std::string header;
    std::getline(input, header);
    if (header != ledger_header()) {
      if (error != nullptr) {
        *error = "ledger header does not match";
      }
      return false;
    }
  }
  std::ofstream output{ledger_path, std::ios::app};
  if (!output) {
    if (error != nullptr) {
      *error = "cannot open ledger for append";
    }
    return false;
  }
  if (!exists || std::filesystem::file_size(ledger_path) == 0) {
    output << ledger_header() << '\n';
  }
  output << format_record(record);
  if (!output) {
    if (error != nullptr) {
      *error = "cannot write ledger record";
    }
    return false;
  }
  return true;
}

std::optional<std::string> read_ledger(std::string_view path,
                                       std::string* error) {
  std::ifstream input{std::string(path)};
  if (!input) {
    if (error != nullptr) {
      *error = "cannot open ledger";
    }
    return std::nullopt;
  }
  std::ostringstream contents;
  contents << input.rdbuf();
  const std::string text = contents.str();
  if (!text.empty()) {
    std::istringstream lines{text};
    std::string header;
    std::getline(lines, header);
    if (header != ledger_header()) {
      if (error != nullptr) {
        *error = "ledger header does not match";
      }
      return std::nullopt;
    }
  }
  return text;
}

}  // namespace scent
