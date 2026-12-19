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
// types (white pawn through black king) times 64 squares. Black squares are
// flipped across the horizontal axis so the same weights serve both colors.
inline constexpr int kInputs = 64 * 12;
inline constexpr int kMaxHidden = 512;
inline constexpr std::uint32_t kFormatVersion = 1;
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
  // Row major [kInputs][hidden], so one feature is a contiguous weight row.
  std::vector<std::int16_t> feature_weights;
  std::vector<std::int16_t> feature_bias;
  std::vector<std::int16_t> output_weights;
  // Output bias already scaled by kActivationScale * kWeightScale.
  std::int32_t output_bias = 0;

  bool is_loaded() const noexcept {
    return hidden > 0 && hidden <= kMaxHidden &&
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

// Returns -1 for Piece::None or an invalid square.
int feature_index(types::Piece piece, types::Square square,
                  types::Color perspective) noexcept;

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
