#pragma once

#include <cstdint>
#include <span>
#include <string>
#include <vector>

#include "axcp/frame.hpp"
#include "axcp/model.hpp"
#include "axcp/record.hpp"

namespace axcp {

// Returns 0 when the target record needs an anchor position.  Otherwise
// returns 1..kSequenceMaxLink for the number of canonical plies between prev
// and target that the encoder (or model trainer) can represent.
std::uint8_t find_sequence_mode(const Record& prev, const Record& target);

// Schema 4 frame codec: one arithmetic stream per frame carrying anchor
// positions, reconstruction links, score residuals, and results.
bool encode_sequence_frame(std::span<const Record> records, const Model& model,
                           EncodedFrame& output, std::string& error);
bool decode_sequence_frame(std::span<const std::uint8_t> bytes,
                           const Model& model, std::vector<Record>& records,
                           std::string& error);

}  // namespace axcp
