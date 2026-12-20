#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string_view>
#include <vector>

#include "trioxide/position.hpp"
#include "trioxide/types.hpp"

namespace trioxide::nnue {

// Features are 768 binary inputs from the side-to-move perspective: 12 piece
// types times 64 squares. Version 1 uses absolute piece colors (white pawn
// through black king) and only mirrors squares for Black. Version 2 uses
// color-relative piece types (own pawn through own king, then opponent) so the
// same half of the weight table serves both colors; Black also mirrors ranks.
// Both layouts flip squares for Black so the same weights serve both colors.
inline constexpr int kInputs = 64 * 12;
inline constexpr int kMaxHidden = 512;
inline constexpr std::uint32_t kFormatVersionV1 = 1;
inline constexpr std::uint32_t kFormatVersionV2 = 2;
inline constexpr std::uint32_t kFormatVersion = kFormatVersionV2;
inline constexpr std::size_t kMagicSize = 8;
inline constexpr const char* kMagic = "TROXNNUE";
inline constexpr const char* kEmbeddedNetwork = "<embedded>";

// Quantization constants shared with the trainer. Feature weights and output
// weights are stored as float * kWeightScale in int16. The hidden accumulator
// keeps that scale, so a shift by kActivationShift maps it to the activation
// scale. Activations are clamped to [0, kActivationLimit] and multiplied by
// int16 output weights; the final divide removes both scales.
inline constexpr int kWeightScale = 1024;
inline constexpr int kActivationShift = 5;
inline constexpr int kActivationLimit = 127;
inline constexpr int kActivationScale = kWeightScale >> kActivationShift;
inline constexpr int kOutputWeightShift = 10;
inline constexpr int kOutputShift = kActivationShift + kOutputWeightShift;

struct Network {
  int hidden = 0;
  // Version 1 uses absolute piece colors; version 2 uses color-relative
  // piece types. Manual constructions default to version 1.
  int format_version = static_cast<int>(kFormatVersionV1);
  // Row major [kInputs][hidden], so one feature is a contiguous weight row.
  std::vector<std::int16_t> feature_weights;
  std::vector<std::int16_t> feature_bias;
  std::vector<std::int16_t> output_weights;
  // Output bias already scaled by kActivationScale * kWeightScale.
  std::int32_t output_bias = 0;

  bool is_loaded() const noexcept {
    return hidden > 0 && hidden <= kMaxHidden &&
           (format_version == static_cast<int>(kFormatVersionV1) ||
            format_version == static_cast<int>(kFormatVersionV2)) &&
           feature_weights.size() ==
               static_cast<std::size_t>(kInputs) *
                   static_cast<std::size_t>(hidden) &&
           feature_bias.size() == static_cast<std::size_t>(hidden) &&
           output_weights.size() == static_cast<std::size_t>(hidden);
  }
};

struct Accumulator {
  std::array<std::int32_t, kMaxHidden> values{};
};

// Keeps both side-to-move perspective accumulators warm across evaluations.
// Callers bind the network once, then evaluate positions in any order; moved,
// captured, castled, en-passant and promoted pieces are updated incrementally
// from the previous board snapshot. Bind again when the network changes.
class IncrementalEvaluator {
 public:
  IncrementalEvaluator() noexcept = default;

  void bind(const Network& network) noexcept;
  void reset() noexcept;
  types::Score evaluate(const Network& network,
                        const position::Position& position) noexcept;

 private:
  const Network* network_ = nullptr;
  bool initialized_ = false;
  std::array<types::Piece, 64> board_{};
  Accumulator white_{};
  Accumulator black_{};
};

// Returns -1 for Piece::None or an invalid square. color_relative selects the
// version 2 piece-color layout instead of the version 1 absolute-color layout.
int feature_index(types::Piece piece, types::Square square,
                  types::Color perspective, bool color_relative = false) noexcept;

void reset_accumulator(Accumulator& accumulator,
                       const Network& network) noexcept;
void add_piece(Accumulator& accumulator, const Network& network,
               types::Piece piece, types::Square square,
               types::Color perspective) noexcept;
void remove_piece(Accumulator& accumulator, const Network& network,
                  types::Piece piece, types::Square square,
                  types::Color perspective) noexcept;

// Score in centipawns from the perspective used to build the accumulator.
types::Score evaluate(const Network& network,
                      const Accumulator& accumulator) noexcept;
types::Score evaluate(const Network& network,
                      const position::Position& position) noexcept;

std::vector<std::uint8_t> serialize(const Network& network);
std::optional<Network> deserialize(std::span<const std::uint8_t> bytes);
bool save(const Network& network, std::string_view path);
std::optional<Network> load(std::string_view path);

// Bytes of the network compiled into the binary by build.sh.
std::span<const std::uint8_t> embedded_bytes() noexcept;
std::optional<Network> load_embedded();

}  // namespace trioxide::nnue
