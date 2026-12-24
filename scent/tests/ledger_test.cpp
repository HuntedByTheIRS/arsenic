#include <filesystem>
#include <iostream>
#include <string>
#include <string_view>

#include "scent/ledger.hpp"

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
  const std::filesystem::path path =
      std::filesystem::temp_directory_path() / "scent_ledger_test.tsv";
  std::filesystem::remove(path);
  LedgerRecord record;
  record.date = "2026-12-24";
  record.concept_name = "pawns";
  record.feature_group = "pawn_structure_motifs";
  record.parent = "default_v2.scent";
  record.cp_mae = 81.0;
  record.tactics_passed = 13;
  record.tactics_total = 20;
  record.elo = 12.5;
  record.verdict = "PENDING";
  record.notes = "residual cluster isolated_pawns=no";
  std::string error;
  check(append_ledger_record(path.string(), record, &error),
        "append ledger record: " + error);
  const auto contents = read_ledger(path.string(), &error);
  check(contents.has_value(), "read ledger: " + error);
  if (contents.has_value()) {
    check(contents->find(ledger_header()) == 0, "ledger header");
    check(contents->find("pawn_structure_motifs") != std::string::npos,
          "ledger contains record");
    check(contents->find("residual cluster isolated_pawns=no") !=
              std::string::npos,
          "ledger notes");
  }
  LedgerRecord bad = record;
  bad.verdict = "MAYBE";
  check(!append_ledger_record(path.string(), bad, &error),
        "invalid verdict rejected");
  LedgerRecord bad_tactics = record;
  bad_tactics.tactics_passed = 21;
  check(!append_ledger_record(path.string(), bad_tactics, &error),
        "invalid tactics rejected");
  std::filesystem::remove(path);
  if (failures != 0) {
    std::cerr << failures << " check(s) failed\n";
    return 1;
  }
  std::cout << "scent ledger_test passed\n";
  return 0;
}
