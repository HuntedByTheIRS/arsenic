#pragma once

#include <cstdint>
#include <string>
#include <string_view>

#include "axcp/record.hpp"

namespace axcp {

// Parses one `FEN | score | result` line with white-relative labels and
// fills a canonical record. Returns false with an error message on failure.
bool parse_text_line(std::string_view line, Record& record, std::string& error,
                     bool preserve_original = false);
bool record_supported_by_schema(const Record& record, std::uint16_t schema_id);

// Formats the canonical placement with white to move and 0 1 counters.
std::string format_fen(const Record& record);

// Formats `canonical FEN | score | result`.
std::string format_text_line(const Record& record);

}  // namespace axcp
