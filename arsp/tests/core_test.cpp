#include <algorithm>
#include <array>
#include <cstdint>
#include <iostream>
#include <optional>
#include <random>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "arsp/arithmetic.hpp"
#include "arsp/binary.hpp"
#include "arsp/bullet.hpp"
#include "arsp/coding.hpp"
#include "arsp/dedup.hpp"
#include "arsp/format.hpp"
#include "arsp/frame.hpp"
#include "arsp/model.hpp"
#include "arsp/record.hpp"
#include "arsp/sha256.hpp"
#include "arsp/text.hpp"

namespace {

int failures = 0;

void check(bool condition, std::string_view what) {
  if (!condition) {
    std::cerr << "FAIL: " << what << '\n';
    ++failures;
  }
}

arsp::Record must_parse(std::string_view line) {
  arsp::Record record;
  std::string error;
  const bool ok = arsp::parse_text_line(line, record, error);
  if (!ok) {
    std::cerr << "FAIL: parse " << line << ": " << error << '\n';
    ++failures;
    return {};
  }
  return record;
}

void check_same_record(const arsp::Record& a, const arsp::Record& b,
                       std::string_view what) {
  check(a.board == b.board, std::string(what) + " board");
  check(a.has_score == b.has_score, std::string(what) + " has_score");
  check(a.score == b.score, std::string(what) + " score");
  check(a.result_basis == b.result_basis, std::string(what) + " result");
  check(a.castling == b.castling, std::string(what) + " castling");
  check(a.ep_file == b.ep_file, std::string(what) + " ep");
}

void test_sha256_and_hex() {
  const std::string abc = "abc";
  const arsp::Sha256Digest digest = arsp::sha256(std::span<const std::uint8_t>(
      reinterpret_cast<const std::uint8_t*>(abc.data()), abc.size()));
  check(arsp::to_hex(digest) ==
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
        "sha256 abc");
  std::array<std::uint8_t, 4> bytes{};
  check(arsp::parse_hex("41525350", bytes), "parse hex");
  check(bytes[0] == 0x41 && bytes[1] == 0x52 && bytes[2] == 0x53 &&
            bytes[3] == 0x50,
        "parse hex values");
  check(arsp::to_hex(arsp::kShardMagic) == "41525350", "shard magic hex");
}

void test_arithmetic_roundtrip() {
  std::mt19937 rng(12345);
  const std::array<std::uint16_t, 5> frequencies = {1, 2, 10, 100, 32555};
  std::vector<std::uint32_t> symbols;
  arsp::ArithmeticEncoder encoder;
  for (int index = 0; index < 5000; ++index) {
    const std::uint32_t symbol = rng() % frequencies.size();
    symbols.push_back(symbol);
    arsp::encode_symbol(encoder, frequencies.data(), frequencies.size(),
                        symbol, [](std::uint32_t) { return true; });
  }
  const std::vector<std::uint8_t> bytes = encoder.finish();
  arsp::ArithmeticDecoder decoder(bytes);
  for (std::size_t index = 0; index < symbols.size(); ++index) {
    const std::uint32_t symbol = arsp::decode_symbol(
        decoder, frequencies.data(), frequencies.size(),
        [](std::uint32_t) { return true; });
    if (symbol != symbols[index]) {
      check(false, "arithmetic symbol roundtrip");
      break;
    }
  }
  check(symbols.size() == 5000, "arithmetic symbol count");

  for (int count = 0; count <= 32; ++count) {
    const std::uint64_t value =
        count == 0 ? 0 : (rng() & ((std::uint64_t{1} << count) - 1));
    arsp::ArithmeticEncoder bit_encoder;
    bit_encoder.encode_bits(value, count);
    const std::vector<std::uint8_t> bit_bytes = bit_encoder.finish();
    arsp::ArithmeticDecoder bit_decoder(bit_bytes);
    check(bit_decoder.decode_bits(count) == value,
          "arithmetic bits roundtrip");
  }

  // Allowed masks: only even symbols are valid.
  const std::array<std::uint16_t, 8> masked = {3, 5, 7, 11, 13, 17, 19, 23};
  const auto allowed = [](std::uint32_t value) { return (value & 1u) == 0; };
  std::vector<std::uint32_t> masked_symbols;
  arsp::ArithmeticEncoder masked_encoder;
  for (int index = 0; index < 1000; ++index) {
    const std::uint32_t symbol = (rng() % 4) * 2;
    masked_symbols.push_back(symbol);
    arsp::encode_symbol(masked_encoder, masked.data(), masked.size(), symbol,
                        allowed);
  }
  const std::vector<std::uint8_t> masked_bytes = masked_encoder.finish();
  arsp::ArithmeticDecoder masked_decoder(masked_bytes);
  for (const std::uint32_t expected : masked_symbols) {
    const std::uint32_t symbol = arsp::decode_symbol(
        masked_decoder, masked.data(), masked.size(), allowed);
    if (symbol != expected) {
      check(false, "masked arithmetic roundtrip");
      break;
    }
  }
}

void test_text_canonicalization() {
  const std::string start_line =
      "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1 | 25 | 1-0";
  const arsp::Record start = must_parse(start_line);
  check(arsp::format_fen(start) ==
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        "start FEN");
  check(arsp::format_text_line(start) ==
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1 | 25 | 1-0",
        "start text");
  check(start.castling == 0x0F, "start castling bits");

  const arsp::Record flipped =
      must_parse("4k3/8/8/8/8/8/8/4K3 b - - 0 1 | 50 | 0-1");
  check(flipped.score == -50, "black to move score negates");
  check(flipped.result_basis == 10000, "black to move result reflects");
  check(arsp::format_text_line(flipped) ==
            "4k3/8/8/8/8/8/8/4K3 w - - 0 1 | -50 | 1-0",
        "black to move canonical text");
  check_same_record(flipped, must_parse(arsp::format_text_line(flipped)),
                    "canonical idempotence");

  const arsp::Record castling_drop =
      must_parse("4k3/8/8/8/8/8/8/4K3 w KQ - 0 1 | 0 | 1/2-1/2");
  check(castling_drop.castling == 0, "infeasible castling dropped");
  check(arsp::format_fen(castling_drop) ==
            "4k3/8/8/8/8/8/8/4K3 w - - 0 1",
        "infeasible castling FEN");

  const arsp::Record castling_flip =
      must_parse("r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 1 | 10 | 1-0");
  check(castling_flip.castling == 0x0F, "castling flips sides");
  check(castling_flip.score == -10, "castling position score");
  check(castling_flip.result_basis == 0, "castling position result");

  const arsp::Record ep_keep =
      must_parse("4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1 | 0 | 1/2-1/2");
  check(ep_keep.ep_file == 3, "en passant candidate kept");
  check(arsp::format_fen(ep_keep) ==
            "4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1",
        "en passant FEN");
  const arsp::Record ep_drop =
      must_parse("4k3/8/8/3p4/8/8/8/4K3 w - d6 0 1 | 0 | 1/2-1/2");
  check(ep_drop.ep_file == -1, "en passant without capturer dropped");
  check(arsp::format_fen(ep_drop) ==
            "4k3/8/8/3p4/8/8/8/4K3 w - - 0 1",
        "dropped en passant FEN");

  const arsp::Record decimal =
      must_parse("4k3/8/8/8/8/8/8/4K3 w - - 0 1 | -12 | 0.2500");
  check(decimal.result_basis == 2500, "decimal result basis");
  check(arsp::format_text_line(decimal) ==
            "4k3/8/8/8/8/8/8/4K3 w - - 0 1 | -12 | 0.2500",
        "decimal result text");
  const arsp::Record decimal_flipped =
      must_parse("4k3/8/8/8/8/8/8/4K3 b - - 0 1 | 0 | 0.2500");
  check(decimal_flipped.result_basis == 7500, "decimal result reflects");

  const arsp::Record two_column =
      must_parse("4k3/8/8/8/8/8/8/4K3 b - - 0 1 | 0.2500");
  check(!two_column.has_score, "two-column record has no score");
  check(two_column.result_basis == 7500, "two-column result reflects");
  check(arsp::format_text_line(two_column) ==
            "4k3/8/8/8/8/8/8/4K3 w - - 0 1 | 0.7500",
        "two-column text output");
  check_same_record(two_column,
                    must_parse(arsp::format_text_line(two_column)),
                    "two-column idempotence");
  check(arsp::record_supported_by_schema(two_column, arsp::kSchemaIdV2),
        "schema 2 supports missing score");
  check(!arsp::record_supported_by_schema(two_column, arsp::kSchemaIdV1),
        "schema 1 rejects missing score");

  arsp::Record bad;
  std::string error;
  check(!arsp::parse_text_line("not a position | 1 | 1-0", bad, error),
        "invalid FEN rejected");
  check(!arsp::parse_text_line("4k3/8/8/8/8/8/8/4K3 w - - 0 1 | x | 1-0",
                               bad, error),
        "invalid score rejected");
  check(arsp::validate_record(start, error), "start validates");
}

void test_dedup_keys() {
  const arsp::Record a =
      must_parse("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1 | 25 | 1-0");
  arsp::Record b = a;
  b.score = 99;
  b.result_basis = 0;
  b.has_score = false;
  arsp::PositionKeySet set;
  check(set.insert(a), "dedup first insert");
  check(set.size() == 1, "dedup size one");
  check(!set.insert(b), "dedup ignores labels and score presence");
  arsp::Record c = a;
  c.castling = 0;
  check(set.insert(c), "dedup key includes castling");
  arsp::Record d = c;
  d.ep_file = 3;
  check(set.insert(d), "dedup key includes en passant");
  arsp::Record e = d;
  e.board[0] = 7;
  check(set.insert(e), "dedup key includes board");
  check(set.size() == 4, "dedup size four");
  set.clear();
  check(set.size() == 0, "dedup clear");
  check(set.insert(b), "dedup insert after clear");
}

std::vector<arsp::Record> sample_records() {
  const std::array<std::string_view, 14> lines = {
      "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1 | 25 | 1-0",
      "r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 1 | -15 | 0-1",
      "4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1 | 120 | 1/2-1/2",
      "4k3/8/8/8/8/8/8/4K3 b - - 0 1 | 50 | 0.2500",
      "8/8/8/8/8/8/8/4K1k1 w - - 0 1 | -300 | 0-1",
      "8/8/8/8/8/8/4P3/4K1k1 w - - 0 1 | 50 | 1-0",
      "8/8/8/8/8/8/4P3/4K1k1 b - - 0 1 | 0 | 1/2-1/2",
      "8/8/8/8/8/8/4p3/4K1k1 w - - 0 1 | -40 | 0-1",
      "4k3/8/8/8/8/8/8/R3K3 w Q - 0 1 | 5 | 1-0",
      "4k3/8/8/8/8/8/8/R3K3 b - - 0 1 | -5 | 0-1",
      "8/8/8/8/8/8/8/4K1k1 w - - 0 1 | 0 | 1/2-1/2",
      "r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4 | 30 | 1/2-1/2",
      "8/8/8/8/8/8/8/4K1k1 w - - 0 1 | 32767 | 1-0",
      "8/8/8/8/8/8/4P3/4K1k1 w - - 0 1 | 0.7500",
  };
  std::vector<arsp::Record> records;
  for (const std::string_view line : lines) {
    records.push_back(must_parse(line));
  }
  return records;
}

void test_bullet_encoding() {
  const std::vector<std::pair<std::string_view, std::string_view>> cases = {
      {"rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1 | 25 | 1-0",
       "ffff00000000ffff1342253100000000888888889bcaadb91900020404000000"},
      {"r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 1 | -15 | 0-1",
       "910000000000009153b3bd000000000000000000000000000f00020404000000"},
      {"4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1 | 120 | 1/2-1/2",
       "100000001800001085d000000000000000000000000000007800010404000000"},
      {"4k3/8/8/8/8/8/8/4K3 b - - 0 1 | 50 | 0.2500",
       "1000000000000010d5000000000000000000000000000000ceff020404000000"},
      {"4k3/8/8/8/8/8/8/4K3 w - - 0 1 | 0.75",
       "1000000000000010d50000000000000000000000000000002a01010404000000"},
  };
  for (const auto& [line, expected] : cases) {
    const arsp::Record record = must_parse(line);
    std::array<std::uint8_t, arsp::kBulletRecordBytes> bytes{};
    std::string error;
    const bool ok = arsp::encode_bullet_record(record, bytes, error);
    check(ok, "bullet encode: " + error);
    check(arsp::to_hex(bytes) == expected,
          "bullet encoding for " + std::string(line));
  }
}

void test_model_and_frame_roundtrip() {
  const std::vector<arsp::Record> records = sample_records();
  arsp::ModelTrainer trainer;
  for (const arsp::Record& record : records) {
    trainer.add(record);
  }
  arsp::Model model = trainer.finish();
  check(model.schema_id == arsp::kCurrentSchemaId, "model schema id");
  const std::vector<std::uint8_t> serialized = arsp::serialize_model(model);
  check(serialized.size() == arsp::model_file_bytes(arsp::kCurrentSchemaId),
        "serialized model size");
  arsp::Model parsed;
  std::string error;
  check(arsp::parse_model(serialized, parsed, error),
        "parse serialized model: " + error);
  check(parsed.material == model.material, "model material roundtrip");
  check(parsed.schema_id == model.schema_id, "model schema roundtrip");

  arsp::EncodedFrame frame;
  const bool encoded = arsp::encode_frame(records, model, frame, error);
  check(encoded, "encode frame: " + error);
  std::vector<arsp::Record> decoded;
  error.clear();
  const bool frame_ok = arsp::decode_frame(frame.bytes, parsed, decoded, error);
  check(frame_ok, "decode frame: " + error);
  check(decoded.size() == records.size(), "frame record count");
  for (std::size_t index = 0; index < records.size() && index < decoded.size();
       ++index) {
    check_same_record(records[index], decoded[index],
                      "frame record " + std::to_string(index));
  }
  std::string ignored;
  check(arsp::encode_frame({}, model, frame, ignored) == false,
        "empty frame rejected");

  // Schema 1 models keep the old table layout and reject missing scores.
  std::vector<arsp::Record> scored;
  for (const arsp::Record& record : records) {
    if (record.has_score) {
      scored.push_back(record);
    }
  }
  arsp::ModelTrainer legacy_trainer(arsp::kSchemaIdV1);
  for (const arsp::Record& record : scored) {
    legacy_trainer.add(record);
  }
  const arsp::Model legacy_model = legacy_trainer.finish();
  const std::vector<std::uint8_t> legacy_bytes =
      arsp::serialize_model(legacy_model);
  check(legacy_bytes.size() == 195398, "legacy model file size");
  check(arsp::parse_model(legacy_bytes, parsed, error),
        "parse legacy model: " + error);
  check(parsed.schema_id == arsp::kSchemaIdV1, "legacy schema roundtrip");
  check(!arsp::encode_frame(records, legacy_model, frame, error),
        "schema 1 rejects missing score frame");
  check(arsp::encode_frame(scored, legacy_model, frame, error),
        "schema 1 encodes scored frame: " + error);
  check(arsp::decode_frame(frame.bytes, parsed, decoded, error),
        "schema 1 decodes scored frame: " + error);
  check(decoded.size() == scored.size(), "schema 1 record count");
  for (std::size_t index = 0; index < scored.size() && index < decoded.size();
       ++index) {
    check_same_record(scored[index], decoded[index],
                      "schema 1 record " + std::to_string(index));
  }
}

void test_original_fen_metadata() {
  const std::vector<std::string_view> lines = {
      "r3k2r/8/8/8/8/8/8/R3K2R b KQkq e3 5 12 | 50 | 1/2-1/2",
      "4k3/8/8/8/8/8/8/4K3 w - - 17 99 | 0 | 1-0",
  };
  std::vector<arsp::Record> records;
  std::string error;
  for (const std::string_view line : lines) {
    arsp::Record record;
    check(arsp::parse_text_line(line, record, error, true),
          "parse original FEN line: " + error);
    check(record.has_original_fen, "original FEN flag");
    check(arsp::format_text_line(record) == line,
          "original FEN text roundtrip");
    records.push_back(record);
  }
  arsp::Record canonical;
  check(arsp::parse_text_line(lines[0], canonical, error, false),
        "parse without original FEN: " + error);
  check(!canonical.has_original_fen, "original FEN disabled by default");
  check(!arsp::record_supported_by_schema(records[0], arsp::kSchemaIdV2),
        "schema 2 rejects original FEN metadata");
  check(arsp::record_supported_by_schema(records[0], arsp::kSchemaIdV3),
        "schema 3 supports original FEN metadata");

  arsp::ModelTrainer trainer(arsp::kSchemaIdV3);
  for (const arsp::Record& record : records) {
    trainer.add(record);
  }
  const arsp::Model model = trainer.finish();
  check(model.schema_id == arsp::kSchemaIdV3, "schema 3 model id");
  const std::vector<std::uint8_t> serialized = arsp::serialize_model(model);
  check(serialized.size() == arsp::model_file_bytes(arsp::kSchemaIdV3),
        "schema 3 model file size");
  arsp::Model parsed;
  check(arsp::parse_model(serialized, parsed, error),
        "parse schema 3 model: " + error);
  check(parsed.schema_id == arsp::kSchemaIdV3, "schema 3 model roundtrip");

  records.push_back(canonical);
  arsp::EncodedFrame frame;
  check(arsp::encode_frame(records, model, frame, error),
        "encode schema 3 frame: " + error);
  std::vector<arsp::Record> decoded;
  check(arsp::decode_frame(frame.bytes, parsed, decoded, error),
        "decode schema 3 frame: " + error);
  check(decoded.size() == records.size(), "schema 3 frame count");
  for (std::size_t index = 0;
       index < records.size() && index < decoded.size(); ++index) {
    check_same_record(records[index], decoded[index],
                      "schema 3 record " + std::to_string(index));
    check(records[index].has_original_fen == decoded[index].has_original_fen,
          "schema 3 metadata presence");
    if (records[index].has_original_fen) {
      check(records[index].original_black_to_move ==
                decoded[index].original_black_to_move,
            "schema 3 original side");
      check(records[index].original_castling ==
                decoded[index].original_castling,
            "schema 3 original castling");
      check(records[index].original_ep == decoded[index].original_ep,
            "schema 3 original ep");
      check(records[index].halfmove_clock == decoded[index].halfmove_clock,
            "schema 3 halfmove clock");
      check(records[index].fullmove_number == decoded[index].fullmove_number,
            "schema 3 fullmove number");
      check(arsp::format_text_line(decoded[index]) ==
                arsp::format_text_line(records[index]),
            "schema 3 original text format");
    }
  }
  arsp::ModelTrainer legacy_trainer(arsp::kSchemaIdV2);
  for (const arsp::Record& record : records) {
    if (!record.has_original_fen) {
      legacy_trainer.add(record);
    }
  }
  const arsp::Model legacy = legacy_trainer.finish();
  check(!arsp::encode_frame(records, legacy, frame, error),
        "schema 2 rejects original FEN frame");
}

void test_sequence_schema() {
  const std::array<std::string_view, 8> lines = {
      "r2qkbnr/pppbpppp/8/2np4/8/NP1P4/P1PKPPPP/R1BQ1BNR w kq - 0 1 | -121 | 1/2-1/2",
      "r1bq1bnr/p1pkpppp/n2p4/1p6/2NP4/8/PPPBPPPP/R2QKBNR w KQ - 0 1 | 62 | 1/2-1/2",
      "r2qkbnr/pppbpppp/n7/3p4/1P6/N2P4/P1PKPPPP/R1BQ1BNR w kq - 0 1 | -137 | 1/2-1/2",
      "r1bq1bnr/p2kpppp/n1pp4/1p6/3P4/N7/PPPBPPPP/R2QKBNR w KQ - 0 1 | 69 | 1/2-1/2",
      "r2qkb1r/pppbpppp/n4n2/3p4/1P6/N1PP4/P2KPPPP/R1BQ1BNR w kq - 0 1 | -98 | 1/2-1/2",
      "r1bq1b1r/p2kpppp/n1pp1n2/1p6/3P4/N4N2/PPPBPPPP/R2QKB1R w KQ - 0 1 | 62 | 1/2-1/2",
      "r2qkb1r/pppb1ppp/n3pn2/3p4/1P6/N1PP1N2/P2KPPPP/R1BQ1B1R w kq - 0 1 | -96 | 1/2-1/2",
      "r1bq1b1r/p2k1ppp/n1pppn2/1p6/3P4/N3PN2/PPPB1PPP/R2QKB1R w KQ - 0 1 | 77 | 1/2-1/2",
  };
  std::vector<arsp::Record> records;
  for (const std::string_view line : lines) {
    records.push_back(must_parse(line));
  }
  arsp::ModelTrainer trainer(arsp::kSchemaIdV4);
  for (const arsp::Record& record : records) {
    trainer.add(record);
  }
  const arsp::Model model = trainer.finish();
  check(model.schema_id == arsp::kSchemaIdV4, "schema 4 model id");
  std::string error;
  arsp::EncodedFrame frame;
  check(arsp::encode_frame(records, model, frame, error),
        "encode sequence frame: " + error);
  std::vector<arsp::Record> decoded;
  check(arsp::decode_frame(frame.bytes, model, decoded, error),
        "decode sequence frame: " + error);
  check(decoded.size() == records.size(), "sequence frame count");
  for (std::size_t index = 0; index < records.size() && index < decoded.size();
       ++index) {
    check_same_record(records[index], decoded[index],
                      "sequence record " + std::to_string(index));
  }
  std::reverse(records.begin(), records.end());
  check(arsp::encode_frame(records, model, frame, error),
        "encode reversed sequence frame: " + error);
  check(arsp::decode_frame(frame.bytes, model, decoded, error),
        "decode reversed sequence frame: " + error);
  check(decoded.size() == records.size(), "reversed sequence frame count");
  for (std::size_t index = 0; index < records.size() && index < decoded.size();
       ++index) {
    check_same_record(records[index], decoded[index],
                      "reversed sequence record " + std::to_string(index));
  }
}

}  // namespace

int main() {
  test_sha256_and_hex();
  test_arithmetic_roundtrip();
  test_text_canonicalization();
  test_dedup_keys();
  test_bullet_encoding();
  test_original_fen_metadata();
  test_model_and_frame_roundtrip();
  test_sequence_schema();
  if (failures != 0) {
    std::cerr << failures << " failure(s)\n";
    return 1;
  }
  std::cout << "arsp core tests passed\n";
  return 0;
}
