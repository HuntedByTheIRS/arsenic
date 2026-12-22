#pragma once

#include <array>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

#include "arsp/format.hpp"
#include "arsp/record.hpp"
#include "arsp/sha256.hpp"

namespace arsp {

struct Model {
  std::uint16_t schema_id = kCurrentSchemaId;
  std::array<std::uint16_t, 6> material = {100, 320, 330, 500, 900, 0};
  std::vector<std::uint16_t> n_freq;
  std::vector<std::uint16_t> occ_freq;
  std::vector<std::uint16_t> piece_freq;
  std::vector<std::uint16_t> castling_freq;
  std::vector<std::uint16_t> ep_freq;
  std::vector<std::uint16_t> score_freq;
  std::vector<std::uint16_t> result_freq;

  explicit Model(std::uint16_t schema = kCurrentSchemaId);

  const std::uint16_t* n_row() const { return n_freq.data(); }
  const std::uint16_t* occ_row(std::uint32_t rank,
                               std::uint32_t remaining) const {
    return occ_freq.data() +
           (static_cast<std::size_t>(rank) * kNModelSymbols + remaining) *
               kOccupancySymbols;
  }
  const std::uint16_t* piece_row(std::uint32_t square,
                                 std::uint32_t piece_count) const {
    return piece_freq.data() +
           (static_cast<std::size_t>(square) * kNModelSymbols + piece_count) *
               kPieceModelSymbols;
  }
  const std::uint16_t* castling_row(std::uint32_t feasible) const {
    return castling_freq.data() +
           static_cast<std::size_t>(feasible) * kCastlingSymbols;
  }
  const std::uint16_t* ep_row(std::uint32_t mask) const {
    return ep_freq.data() + static_cast<std::size_t>(mask) * kEpSymbols;
  }
  const std::uint16_t* score_row() const { return score_freq.data(); }
  const std::uint16_t* result_row(std::uint32_t context) const {
    return result_freq.data() +
           static_cast<std::size_t>(context) * kResultSymbols;
  }
};

class ModelTrainer {
 public:
  explicit ModelTrainer(std::uint16_t schema_id = kCurrentSchemaId);
  void add(const Record& record);
  Model finish() const;

 private:
  std::uint16_t schema_id_ = kCurrentSchemaId;
  std::array<std::uint16_t, 6> material_ = {100, 320, 330, 500, 900, 0};
  std::vector<std::uint64_t> n_counts_;
  std::vector<std::uint64_t> occ_counts_;
  std::vector<std::uint64_t> piece_counts_;
  std::vector<std::uint64_t> castling_counts_;
  std::vector<std::uint64_t> ep_counts_;
  std::vector<std::uint64_t> score_counts_;
  std::vector<std::uint64_t> result_counts_;
};

std::vector<std::uint8_t> serialize_model(const Model& model);
bool parse_model(std::span<const std::uint8_t> bytes, Model& model,
                 std::string& error);
bool load_model_file(const std::string& path, Model& model, std::string& error);
bool save_model_file(const std::string& path, const Model& model,
                     std::string& error);
Sha256Digest model_sha256(const Model& model);
std::string default_model_path(const char* argv0, std::uint16_t schema_id);

}  // namespace arsp
