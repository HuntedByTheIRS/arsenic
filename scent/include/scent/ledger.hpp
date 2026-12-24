#pragma once

#include <optional>
#include <string>
#include <string_view>

namespace scent {

struct LedgerRecord {
  std::string date;
  std::string concept_name;
  std::string feature_group;
  std::string parent;
  std::optional<double> cp_mae;
  std::optional<unsigned> tactics_passed;
  std::optional<unsigned> tactics_total;
  std::optional<double> elo;
  std::string verdict;
  std::string notes;
};

std::string_view ledger_header() noexcept;

bool append_ledger_record(std::string_view path, const LedgerRecord& record,
                          std::string* error = nullptr);

std::optional<std::string> read_ledger(std::string_view path,
                                       std::string* error = nullptr);

}  // namespace scent
