#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <new>
#include <optional>
#include <span>
#include <string_view>
#include <vector>

#include "trioxide/position.hpp"
#include "trioxide/types.hpp"

namespace trioxide::nnue {

template <typename T, std::size_t Alignment>
class AlignedAllocator {
 public:
  using value_type = T;
  using is_always_equal = std::true_type;

  template <typename U>
  struct rebind {
    using other = AlignedAllocator<U, Alignment>;
  };

  AlignedAllocator() noexcept = default;

  template <typename U>
  AlignedAllocator(const AlignedAllocator<U, Alignment>&) noexcept {}

  T* allocate(std::size_t count) {
    if (count > static_cast<std::size_t>(-1) / sizeof(T)) {
      throw std::bad_alloc();
    }
    return static_cast<T*>(
        ::operator new(count * sizeof(T), std::align_val_t{Alignment}));
  }

  void deallocate(T* pointer, std::size_t) noexcept {
    ::operator delete(pointer, std::align_val_t{Alignment});
  }

  template <typename U>
  bool operator==(const AlignedAllocator<U, Alignment>&) const noexcept {
    return true;
  }

  template <typename U>
  bool operator!=(const AlignedAllocator<U, Alignment>&) const noexcept {
    return false;
  }
};

// Weight rows are read with aligned 32-byte loads, so keep every row on a
// cache-line boundary.
inline constexpr std::size_t kWeightAlignment = 64;
using AlignedInt16Vector =
    std::vector<std::int16_t, AlignedAllocator<std::int16_t, kWeightAlignment>>;

// Features are 768 binary inputs from the side-to-move perspective: 12 piece
// types times 64 squares. Version 1 uses absolute piece colors (white pawn
// through black king) and only mirrors squares for Black. Version 2 uses
// color-relative piece types (own pawn through own king, then opponent) so the
// same half of the weight table serves both colors; Black also mirrors ranks.
// Both layouts flip squares for Black so the same weights serve both colors.
inline constexpr int kInputs = 64 * 12;
inline constexpr int kMaxHidden = 1024;
inline constexpr int kMaxOutputBuckets = 8;
inline constexpr std::uint32_t kFormatVersionV1 = 1;
inline constexpr std::uint32_t kFormatVersionV2 = 2;
inline constexpr std::uint32_t kFormatVersionV4 = 4;
inline constexpr std::uint32_t kFormatVersionV5 = 5;
inline constexpr std::uint32_t kFormatVersion = kFormatVersionV2;
inline constexpr std::size_t kMagicSize = 8;
inline constexpr const char* kMagic = "TROXNNUE";
inline constexpr const char* kEmbeddedNetwork = "<embedded>";
// Version 5 maps the perspective-relative king square into the 32-square
// horizontally mirrored half (four files a-d, eight ranks) and divides that
// half into king buckets. Each bucket owns a full copy of the feature layer.
inline constexpr int kKingBucketLayoutSize = 32;
inline constexpr int kMaxKingBuckets = 16;

inline constexpr bool is_valid_king_bucket_layout(
    const std::array<std::uint8_t, kKingBucketLayoutSize>& layout,
    int king_buckets) noexcept {
  if (king_buckets < 1 || king_buckets > kMaxKingBuckets) {
    return false;
  }
  std::uint32_t seen = 0;
  for (const std::uint8_t bucket : layout) {
    if (bucket >= king_buckets) {
      return false;
    }
    seen |= std::uint32_t{1} << bucket;
  }
  return seen == (std::uint32_t{1} << king_buckets) - 1;
}

// Version 4 is the Bullet dual-perspective SCReLU layout. Each side keeps an
// accumulator over kInputs color-relative features, and the output layer reads
// both the side-to-move and opposite-side accumulators through kMaxOutputBuckets
// material buckets. Feature weights are quantized by kDualActivationLimit and
// output weights by kDualOutputWeightScale.
inline constexpr int kDualActivationLimit = 255;
inline constexpr int kDualOutputWeightScale = 64;
inline constexpr int kDualEvalScale = 400;
// Stored as a Q8 fixed point value so non-integer eval scales are exact to
// within 1/256 while the header stays fixed width.
inline constexpr int kDualEvalScaleQ8 = kDualEvalScale * 256;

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
  // Version 4 and 5 use dual-perspective SCReLU output buckets. Versions 1
  // and 2 have a single output row.
  int output_buckets = 1;
  // Version 4 and 5 eval scale in Q8 fixed point (scale * 256); versions 1
  // and 2 ignore it.
  int eval_scale = kDualEvalScaleQ8;
  // Version 5 mirrored king bucket count and layout over the 32-square
  // mirrored half in rank-major order (index = rank * 4 + mirrored_file).
  // Older versions keep king_buckets = 1 and an all-zero layout.
  int king_buckets = 1;
  std::array<std::uint8_t, kKingBucketLayoutSize> king_bucket_layout{};
  // Row major [king_buckets * kInputs][hidden], so one feature is a contiguous
  // weight row. Older versions use one bucket.
  AlignedInt16Vector feature_weights;
  AlignedInt16Vector feature_bias;
  // Versions 1 and 2: [hidden]. Versions 4 and 5:
  // [output_buckets][2 * hidden], with the side-to-move half first and the
  // opposite-side half second.
  AlignedInt16Vector output_weights;
  // Output bias already scaled by kActivationScale * kWeightScale.
  // Versions 1 and 2 use output_bias; versions 4 and 5 use output_biases.
  std::int32_t output_bias = 0;
  std::vector<std::int32_t> output_biases;
  // True when every output weight fits signed int8. Version 4 kernels then
  // use the Lizard SCReLU multiply form, where clamped activations multiply by
  // the weight before squaring without overflowing int16. Deserialize computes
  // it; manual constructions default to the wide fallback.
  bool output_weights_fit_int8 = false;
  // True when every hidden unit stays within signed int16 for any position
  // with at most 32 pieces: the bias plus the 32 largest positive feature
  // weights and the 32 most negative feature weights must both fit int16.
  // Deserialize computes it; manual constructions default to the 32-bit
  // fallback.
  bool accumulator_fits_int16 = false;

  bool is_loaded() const noexcept {
    const bool dual = format_version == static_cast<int>(kFormatVersionV4) ||
                      format_version == static_cast<int>(kFormatVersionV5);
    const bool kinged = format_version == static_cast<int>(kFormatVersionV5);
    const int buckets = output_buckets > 0 ? output_buckets : 1;
    const int feature_buckets = kinged ? king_buckets : 1;
    return hidden > 0 && hidden <= kMaxHidden &&
           (format_version == static_cast<int>(kFormatVersionV1) ||
            format_version == static_cast<int>(kFormatVersionV2) || dual) &&
           (dual ? buckets >= 1 && buckets <= kMaxOutputBuckets &&
                       eval_scale > 0 &&
                       output_biases.size() ==
                           static_cast<std::size_t>(buckets)
                 : buckets == 1) &&
           (!kinged ||
            (king_buckets >= 1 && king_buckets <= kMaxKingBuckets &&
             is_valid_king_bucket_layout(king_bucket_layout,
                                         king_buckets))) &&
           feature_weights.size() ==
               static_cast<std::size_t>(kInputs) *
                   static_cast<std::size_t>(feature_buckets) *
                   static_cast<std::size_t>(hidden) &&
           feature_bias.size() == static_cast<std::size_t>(hidden) &&
           output_weights.size() ==
               static_cast<std::size_t>(hidden) *
                   static_cast<std::size_t>(dual ? 2 * buckets : 1);
  }
};

struct Accumulator {
  std::array<std::int32_t, kMaxHidden> values{};
};

// Compact accumulator used when Network::accumulator_fits_int16 is set. The
// values are exact for every board with at most 32 pieces, so evaluation
// returns the same integer score as the 32-bit accumulator.
struct alignas(32) Accumulator16 {
  std::array<std::int16_t, kMaxHidden> values{};
};

// Feature transform context for one perspective: which king bucket selects
// the feature weight rows and whether files are horizontally mirrored
// (flip is 0 or 7, applied to the low file bits).
struct BucketContext {
  int bucket = 0;
  int flip = 0;

  bool operator==(const BucketContext&) const noexcept = default;
};

// One piece addition or removal applied to both perspective accumulators.
// Plain aggregate so callers can build change arrays without initializing
// unused entries.
struct FeatureChange {
  types::Piece piece;
  types::Square square;
  bool add;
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

  // Search-aligned path API. push_root builds a fresh accumulator state for
  // the root; push_child derives the next ply's state from the top of the stack
  // and the child position; pop discards it. While the stack is active,
  // evaluate() reads the top state directly and the position is used only for
  // the side to move and output bucket.
  void push_root(const Network& network,
                 const position::Position& position) noexcept;
  void push_child(const Network& network,
                  const position::Position& position) noexcept;
  void pop() noexcept;
  bool stack_active() const noexcept { return depth_ > 0; }

 private:
  struct NodeState {
    Accumulator white{};
    Accumulator black{};
    std::array<std::uint64_t, 8> board{};
    BucketContext white_bucket{};
    BucketContext black_bucket{};
  };

  struct NodeState16 {
    Accumulator16 white{};
    Accumulator16 black{};
    std::array<std::uint64_t, 8> board{};
    BucketContext white_bucket{};
    BucketContext black_bucket{};
    types::Square white_king = types::Square::None;
    types::Square black_king = types::Square::None;
    bool pending = false;
  };

  // Per-perspective Finny table: one cache entry for each (king bucket,
  // horizontal mirror side) pair. An entry keeps the accumulator for its last
  // recorded board so a bucket switch refreshes through the piece diff
  // instead of rebuilding every feature from scratch.
  struct FinnyEntry32 {
    Accumulator accumulator{};
    std::array<std::uint64_t, 8> board{};
    bool ready = false;
  };

  struct FinnyEntry16 {
    Accumulator16 accumulator{};
    std::array<std::uint64_t, 8> board{};
    bool ready = false;
  };

  static constexpr std::size_t kFinnyContexts =
      static_cast<std::size_t>(kMaxKingBuckets) * 2;

  void ensure_finny_ready() noexcept;
  void materialize16(std::size_t index, const Network& network) noexcept;
  void refresh_finny32(Accumulator& target, const Network& network,
                       types::Color perspective, types::Square king_square,
                       const std::array<std::uint64_t, 8>& words) noexcept;
  void refresh_finny16(Accumulator16& target, const Network& network,
                       types::Color perspective, types::Square king_square,
                       const std::array<std::uint64_t, 8>& words) noexcept;

  const Network* network_ = nullptr;
  bool initialized_ = false;
  bool finny_ready_ = false;
  std::array<std::uint64_t, 8> board_{};
  Accumulator white_{};
  Accumulator black_{};
  std::array<BucketContext, 2> contexts_{};
  std::vector<NodeState> stack_;
  std::vector<NodeState16> stack16_;
  std::array<std::array<FinnyEntry32, kFinnyContexts>, 2> finny32_{};
  std::array<std::array<FinnyEntry16, kFinnyContexts>, 2> finny16_{};
  std::size_t depth_ = 0;
  bool stack16_active_ = false;
};

// Returns -1 for Piece::None or an invalid square. color_relative selects the
// version 2 piece-color layout instead of the version 1 absolute-color layout.
int feature_index(types::Piece piece, types::Square square,
                  types::Color perspective, bool color_relative = false) noexcept;

// Version 5 king bucket helpers. relative_king_square is in the perspective's
// color-relative orientation (Black mirrors ranks). mirrored_king_index maps
// it into the 32-square horizontally mirrored half in rank-major order.
int mirrored_king_index(types::Square relative_king_square) noexcept;
std::array<std::uint8_t, kKingBucketLayoutSize>
make_uniform_king_bucket_layout(int king_buckets) noexcept;
BucketContext king_bucket_context(const Network& network,
                                  types::Color perspective,
                                  types::Square king_square) noexcept;

void reset_accumulator(Accumulator& accumulator,
                       const Network& network) noexcept;
void reset_accumulator(Accumulator16& accumulator,
                       const Network& network) noexcept;
// Single-perspective equivalents. Version 5 callers pass the position's king
// square for that perspective so the feature rows select the right bucket.
void add_piece(Accumulator& accumulator, const Network& network,
               types::Piece piece, types::Square square,
               types::Color perspective) noexcept;
void add_piece(Accumulator& accumulator, const Network& network,
               types::Piece piece, types::Square square,
               types::Color perspective,
               types::Square king_square) noexcept;
void remove_piece(Accumulator& accumulator, const Network& network,
                  types::Piece piece, types::Square square,
                  types::Color perspective) noexcept;
void remove_piece(Accumulator& accumulator, const Network& network,
                  types::Piece piece, types::Square square,
                  types::Color perspective,
                  types::Square king_square) noexcept;
// Applies changes to one perspective accumulator using a fixed king square.
// Version 5 Finny-table refreshes use this to update a cached bucket
// accumulator from a board diff.
void update_accumulator(Accumulator& accumulator, const Network& network,
                        types::Color perspective,
                        types::Square king_square,
                        const FeatureChange* changes, int count) noexcept;
void update_accumulator(Accumulator16& accumulator, const Network& network,
                        types::Color perspective,
                        types::Square king_square,
                        const FeatureChange* changes, int count) noexcept;

// Applies a batch of piece changes to both perspective accumulators in one
// pass over the hidden layer. Order of changes does not matter; entries with
// Piece::None are ignored. Callers batch per-move updates so each accumulator
// is loaded and stored once instead of once per changed feature.
void update_accumulators(Accumulator& white, Accumulator& black,
                         const Network& network,
                         const FeatureChange* changes, int count) noexcept;
void update_accumulators(Accumulator& white, Accumulator& black,
                         const Network& network,
                         const FeatureChange* changes, int count,
                         types::Square white_king,
                         types::Square black_king) noexcept;

// Writes dst_white/dst_black as src_white/src_black plus the batched feature
// changes. Source and destination may alias. This is the path search uses to
// keep one accumulator state per ply without copying unchanged hidden values.
void update_accumulators(Accumulator& dst_white, Accumulator& dst_black,
                         const Accumulator& src_white,
                         const Accumulator& src_black, const Network& network,
                         const FeatureChange* changes, int count) noexcept;
void update_accumulators(Accumulator& dst_white, Accumulator& dst_black,
                         const Accumulator& src_white,
                         const Accumulator& src_black, const Network& network,
                         const FeatureChange* changes, int count,
                         types::Square white_king,
                         types::Square black_king) noexcept;

// Sixteen-bit accumulator equivalents. Callers must only use these when
// network.accumulator_fits_int16 is set.
void update_accumulators(Accumulator16& white, Accumulator16& black,
                         const Network& network,
                         const FeatureChange* changes, int count) noexcept;
void update_accumulators(Accumulator16& white, Accumulator16& black,
                         const Network& network,
                         const FeatureChange* changes, int count,
                         types::Square white_king,
                         types::Square black_king) noexcept;
void update_accumulators(Accumulator16& dst_white, Accumulator16& dst_black,
                         const Accumulator16& src_white,
                         const Accumulator16& src_black,
                         const Network& network,
                         const FeatureChange* changes, int count) noexcept;
void update_accumulators(Accumulator16& dst_white, Accumulator16& dst_black,
                         const Accumulator16& src_white,
                         const Accumulator16& src_black,
                         const Network& network,
                         const FeatureChange* changes, int count,
                         types::Square white_king,
                         types::Square black_king) noexcept;

// Score in centipawns from the perspective used to build the accumulator.
types::Score evaluate(const Network& network,
                      const Accumulator& accumulator) noexcept;
types::Score evaluate(const Network& network,
                      const Accumulator16& accumulator) noexcept;
// Version 4 dual-perspective SCReLU output:
// both accumulators contribute through the selected output bucket.
types::Score evaluate_dual(const Network& network,
                           const Accumulator& stm,
                           const Accumulator& ntm,
                           int output_bucket) noexcept;
types::Score evaluate_dual(const Network& network,
                           const Accumulator16& stm,
                           const Accumulator16& ntm,
                           int output_bucket) noexcept;
types::Score evaluate(const Network& network,
                      const position::Position& position) noexcept;

std::vector<std::uint8_t> serialize(const Network& network);
std::optional<Network> deserialize(std::span<const std::uint8_t> bytes);
bool save(const Network& network, std::string_view path);
std::optional<Network> load(std::string_view path);

// Bytes of the network compiled into the binary by build.py.
std::span<const std::uint8_t> embedded_bytes() noexcept;
std::optional<Network> load_embedded();

}  // namespace trioxide::nnue
