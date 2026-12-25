#include "tact/eval.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "tact/features.hpp"
#include "tact/schema.hpp"
#include "trioxide/types.hpp"

namespace tact {

namespace {

std::int32_t activate_accumulator(std::int32_t value) noexcept {
  const std::int32_t clamped =
      std::clamp(value, 0, static_cast<std::int32_t>(schema::kQuantActivation));
  return clamped * clamped;
}

std::uint32_t fnv1a_feed(std::uint32_t hash, const void* data,
                         std::size_t size) noexcept {
  const auto* bytes = static_cast<const std::uint8_t*>(data);
  for (std::size_t index = 0; index < size; ++index) {
    hash ^= bytes[index];
    hash *= 16777619u;
  }
  return hash;
}

std::uint32_t binding_fingerprint(const Network& network) noexcept {
  std::uint32_t hash = 2166136261u;
  const auto feed_scalar = [&hash](auto value) {
    hash = fnv1a_feed(hash, &value, sizeof(value));
  };
  feed_scalar(network.format_version);
  feed_scalar(network.flags);
  feed_scalar(network.bucket_rule);
  feed_scalar(network.eval_scale_q8);
  feed_scalar(network.output_buckets);
  feed_scalar(network.hidden);
  feed_scalar(network.input_rows);
  const auto feed_size = [&feed_scalar](std::size_t size) {
    const std::uint64_t wide = static_cast<std::uint64_t>(size);
    feed_scalar(wide);
  };
  feed_size(network.feature_groups.size());
  feed_size(network.heads.size());
  feed_size(network.calibration.size());
  feed_size(network.feature_weights.size());
  feed_size(network.feature_bias.size());
  feed_size(network.output_weights.size());
  feed_size(network.output_bias.size());
  for (const FeatureGroup& group : network.feature_groups) {
    feed_scalar(group.extractor_id);
    feed_scalar(group.extractor_version);
    feed_scalar(group.row_offset);
    feed_scalar(group.row_count);
  }
  for (const Head& head : network.heads) {
    hash = fnv1a_feed(hash, head.name.data(), head.name.size());
    feed_scalar(head.flags);
    feed_scalar(head.reserved);
  }
  for (const CalibrationPoint& point : network.calibration) {
    feed_scalar(point.score_cp);
    feed_scalar(point.win_permille);
    feed_scalar(point.reserved);
  }
  if (!network.feature_weights.empty()) {
    hash = fnv1a_feed(hash, network.feature_weights.data(),
                      network.feature_weights.size() *
                          sizeof(network.feature_weights.front()));
  }
  if (!network.feature_bias.empty()) {
    hash = fnv1a_feed(hash, network.feature_bias.data(),
                      network.feature_bias.size() *
                          sizeof(network.feature_bias.front()));
  }
  if (!network.output_weights.empty()) {
    hash = fnv1a_feed(hash, network.output_weights.data(),
                      network.output_weights.size() *
                          sizeof(network.output_weights.front()));
  }
  if (!network.output_bias.empty()) {
    hash = fnv1a_feed(hash, network.output_bias.data(),
                      network.output_bias.size() *
                          sizeof(network.output_bias.front()));
  }
  return hash;
}

std::int32_t score_from_raw(std::int64_t raw_total,
                            std::uint32_t eval_scale_q8) noexcept {
  const std::int64_t denominator =
      static_cast<std::int64_t>(schema::kScoreDenominator);
  const std::int64_t quotient = raw_total / denominator;
  const std::int64_t remainder = raw_total % denominator;
  const std::int64_t scale = static_cast<std::int64_t>(eval_scale_q8);
  const std::int64_t scaled = quotient * scale + (remainder * scale) / denominator;
  const std::int64_t limit = schema::kMaxScoreCp;
  return static_cast<std::int32_t>(std::clamp(scaled, -limit, limit));
}

bool same_position(const trioxide::position::Position& left,
                   const trioxide::position::Position& right) noexcept {
  return left.side_to_move() == right.side_to_move() &&
         left.castling_rights() == right.castling_rights() &&
         left.ep_square() == right.ep_square() &&
         left.board() == right.board();
}

void add_row(std::int32_t* accumulator, const Network& network,
             std::uint32_t row, int sign) noexcept {
  const std::int16_t* weights =
      network.feature_weights.data() +
      static_cast<std::size_t>(row) * network.hidden;
  for (std::uint32_t unit = 0; unit < network.hidden; ++unit) {
    accumulator[unit] += sign * static_cast<std::int32_t>(weights[unit]);
  }
}

bool contains(const ActiveRows& rows, std::uint32_t row) noexcept {
  for (std::uint32_t index = 0; index < rows.count; ++index) {
    if (rows.rows[index] == row) {
      return true;
    }
  }
  return false;
}

bool compute_accumulator(const Network& network,
                         const trioxide::position::Position& position,
                         std::int32_t* accumulator) noexcept {
  ActiveRows white;
  ActiveRows black;
  if (!extract_active_rows(network, position, true, white) ||
      !extract_active_rows(network, position, false, black)) {
    return false;
  }
  const std::size_t hidden = network.hidden;
  for (std::size_t index = 0; index < 2 * hidden; ++index) {
    accumulator[index] =
        network.feature_bias[index % hidden];
  }
  for (std::uint32_t index = 0; index < white.count; ++index) {
    add_row(accumulator, network, white.rows[index], 1);
  }
  for (std::uint32_t index = 0; index < black.count; ++index) {
    add_row(accumulator + hidden, network, black.rows[index], 1);
  }
  return true;
}

void perspective_accumulators(
    const std::int32_t* accumulator, const Network& network,
    const trioxide::position::Position& position, const std::int32_t*& stm,
    const std::int32_t*& ntm) noexcept {
  const std::size_t hidden = network.hidden;
  const bool white_to_move =
      position.side_to_move() == trioxide::types::Color::White;
  stm = white_to_move ? accumulator : accumulator + hidden;
  ntm = white_to_move ? accumulator + hidden : accumulator;
}

std::int64_t raw_from_head(const Network& network, const std::int32_t* stm,
                           const std::int32_t* ntm, std::size_t head,
                           int bucket) noexcept {
  const std::size_t hidden = network.hidden;
  const std::size_t buckets = network.output_buckets;
  const std::int16_t* weights =
      network.output_weights.data() +
      (((head * buckets) + static_cast<std::size_t>(bucket)) * 2 * hidden);
  std::int64_t raw = network.output_bias[head * buckets +
                                         static_cast<std::size_t>(bucket)];
  for (std::size_t unit = 0; unit < hidden; ++unit) {
    raw += static_cast<std::int64_t>(activate_accumulator(stm[unit])) *
           weights[unit];
    raw += static_cast<std::int64_t>(activate_accumulator(ntm[unit])) *
           weights[hidden + unit];
  }
  return raw;
}

std::int64_t raw_from_folded(const std::vector<std::int32_t>& folded_weights,
                             const std::vector<std::int64_t>& folded_bias,
                             const Network& network, const std::int32_t* stm,
                             const std::int32_t* ntm, int bucket) noexcept {
  const std::size_t hidden = network.hidden;
  const std::int32_t* weights =
      folded_weights.data() +
      static_cast<std::size_t>(bucket) * 2 * hidden;
  std::int64_t raw = folded_bias[static_cast<std::size_t>(bucket)];
  for (std::size_t unit = 0; unit < hidden; ++unit) {
    raw += static_cast<std::int64_t>(activate_accumulator(stm[unit])) *
           weights[unit];
    raw += static_cast<std::int64_t>(activate_accumulator(ntm[unit])) *
           weights[hidden + unit];
  }
  return raw;
}

EvaluationTrace build_trace(const Network& network, const std::int32_t* stm,
                            const std::int32_t* ntm, int bucket) {
  EvaluationTrace trace;
  trace.bucket = bucket;
  trace.heads.reserve(network.heads.size());
  for (std::size_t head = 0; head < network.heads.size(); ++head) {
    HeadTrace entry;
    entry.name = std::string(network.heads[head].name_view());
    entry.raw = raw_from_head(network, stm, ntm, head, bucket);
    trace.raw_total += entry.raw;
    trace.heads.push_back(std::move(entry));
  }
  trace.score = score_from_raw(trace.raw_total, network.eval_scale_q8);
  return trace;
}

}  // namespace

int output_bucket(const Network& network,
                  const trioxide::position::Position& position) noexcept {
  const int pieces = std::popcount(position.occupancy());
  return schema::bucket_for_piece_count(pieces, network.output_buckets);
}

struct IncrementalEvaluator::Impl {
  const Network* network = nullptr;
  bool valid = false;
  bool has_fingerprint = false;
  std::uint32_t fingerprint = 0;
  std::string error;
  std::vector<std::int32_t> folded_weights;
  std::vector<std::int64_t> folded_bias;
  std::vector<std::int32_t> scratch_acc;

  struct Frame {
    trioxide::position::Position position;
    ActiveRows white_rows;
    ActiveRows black_rows;
    std::vector<std::int32_t> acc;
  };
  std::vector<Frame> stack;

  void bind(const Network& net) {
    network = &net;
    fingerprint = binding_fingerprint(net);
    has_fingerprint = true;
    stack.clear();
    folded_weights.clear();
    folded_bias.clear();
    scratch_acc.clear();
    const ValidationReport report = validate(net);
    if (!report.valid) {
      valid = false;
      error = report.error;
      return;
    }
    valid = true;
    error.clear();
    const std::size_t hidden = net.hidden;
    folded_weights.assign(
        static_cast<std::size_t>(net.output_buckets) * 2 * hidden, 0);
    folded_bias.assign(net.output_buckets, 0);
    for (std::size_t head = 0; head < net.heads.size(); ++head) {
      for (std::uint32_t bucket = 0; bucket < net.output_buckets; ++bucket) {
        folded_bias[bucket] += net.output_bias[head * net.output_buckets + bucket];
        const std::int16_t* source =
            net.output_weights.data() +
            (((head * net.output_buckets) + bucket) * 2 * hidden);
        std::int32_t* destination =
            folded_weights.data() +
            static_cast<std::size_t>(bucket) * 2 * hidden;
        for (std::size_t index = 0; index < 2 * hidden; ++index) {
          destination[index] += static_cast<std::int32_t>(source[index]);
        }
      }
    }
    scratch_acc.assign(2 * hidden, 0);
    stack.clear();
  }

  void ensure_bound(const Network& net) {
    const std::uint32_t current = binding_fingerprint(net);
    if (!has_fingerprint || network != &net || fingerprint != current) {
      bind(net);
    }
  }

  const std::int32_t* accumulator_for(
      const Network& net, const trioxide::position::Position& position) {
    ensure_bound(net);
    if (!valid) {
      return nullptr;
    }
    if (!stack.empty() && same_position(stack.back().position, position)) {
      error.clear();
      return stack.back().acc.data();
    }
    if (!compute_accumulator(net, position, scratch_acc.data())) {
      error = "active row extraction failed";
      return nullptr;
    }
    error.clear();
    return scratch_acc.data();
  }
};

IncrementalEvaluator::IncrementalEvaluator() : impl_(std::make_unique<Impl>()) {}
IncrementalEvaluator::~IncrementalEvaluator() = default;

void IncrementalEvaluator::bind(const Network& network) { impl_->bind(network); }

bool IncrementalEvaluator::valid() const noexcept { return impl_->valid; }

const std::string& IncrementalEvaluator::error() const noexcept {
  return impl_->error;
}

void IncrementalEvaluator::reset() { impl_->stack.clear(); }

void IncrementalEvaluator::push_root(
    const Network& network, const trioxide::position::Position& position) {
  impl_->ensure_bound(network);
  if (!impl_->valid) {
    return;
  }
  impl_->stack.clear();
  impl_->error.clear();
  Impl::Frame frame;
  frame.position = position;
  if (!extract_active_rows(network, position, true, frame.white_rows) ||
      !extract_active_rows(network, position, false, frame.black_rows)) {
    impl_->error = "active row extraction failed";
    return;
  }
  const std::size_t hidden = network.hidden;
  frame.acc.resize(2 * hidden);
  for (std::size_t index = 0; index < 2 * hidden; ++index) {
    frame.acc[index] = network.feature_bias[index % hidden];
  }
  for (std::uint32_t index = 0; index < frame.white_rows.count; ++index) {
    add_row(frame.acc.data(), network, frame.white_rows.rows[index], 1);
  }
  for (std::uint32_t index = 0; index < frame.black_rows.count; ++index) {
    add_row(frame.acc.data() + hidden, network, frame.black_rows.rows[index],
            1);
  }
  impl_->stack.push_back(std::move(frame));
}

void IncrementalEvaluator::push_child(
    const Network& network, const trioxide::position::Position& position) {
  impl_->ensure_bound(network);
  if (!impl_->valid) {
    return;
  }
  if (impl_->stack.empty()) {
    push_root(network, position);
    return;
  }
  const Impl::Frame& parent = impl_->stack.back();
  Impl::Frame frame;
  frame.position = position;
  if (!extract_active_rows(network, position, true, frame.white_rows) ||
      !extract_active_rows(network, position, false, frame.black_rows)) {
    impl_->error = "active row extraction failed";
    return;
  }
  impl_->error.clear();
  frame.acc = parent.acc;
  const std::size_t hidden = network.hidden;
  const std::array<const ActiveRows*, 2> old_rows = {&parent.white_rows,
                                                     &parent.black_rows};
  const std::array<const ActiveRows*, 2> new_rows = {&frame.white_rows,
                                                     &frame.black_rows};
  for (int perspective = 0; perspective < 2; ++perspective) {
    std::int32_t* acc = frame.acc.data() + perspective * hidden;
    for (std::uint32_t index = 0; index < old_rows[perspective]->count;
         ++index) {
      const std::uint32_t row = old_rows[perspective]->rows[index];
      if (!contains(*new_rows[perspective], row)) {
        add_row(acc, network, row, -1);
      }
    }
    for (std::uint32_t index = 0; index < new_rows[perspective]->count;
         ++index) {
      const std::uint32_t row = new_rows[perspective]->rows[index];
      if (!contains(*old_rows[perspective], row)) {
        add_row(acc, network, row, 1);
      }
    }
  }
  impl_->stack.push_back(std::move(frame));
}

void IncrementalEvaluator::pop() {
  if (!impl_->stack.empty()) {
    impl_->stack.pop_back();
  }
}

bool IncrementalEvaluator::stack_active() const noexcept {
  return !impl_->stack.empty();
}

int IncrementalEvaluator::depth() const noexcept {
  return static_cast<int>(impl_->stack.size());
}

std::int32_t IncrementalEvaluator::evaluate(
    const Network& network, const trioxide::position::Position& position) {
  impl_->ensure_bound(network);
  if (!impl_->valid) {
    return 0;
  }
  const std::int32_t* accumulator = impl_->accumulator_for(network, position);
  if (accumulator == nullptr) {
    return 0;
  }
  const std::int32_t* stm = nullptr;
  const std::int32_t* ntm = nullptr;
  perspective_accumulators(accumulator, network, position, stm, ntm);
  const int bucket = output_bucket(network, position);
  const std::int64_t raw =
      raw_from_folded(impl_->folded_weights, impl_->folded_bias, network, stm,
                      ntm, bucket);
  return score_from_raw(raw, network.eval_scale_q8);
}

EvaluationTrace IncrementalEvaluator::trace(
    const Network& network, const trioxide::position::Position& position) {
  impl_->ensure_bound(network);
  if (!impl_->valid) {
    return {};
  }
  const std::int32_t* accumulator = impl_->accumulator_for(network, position);
  if (accumulator == nullptr) {
    return {};
  }
  const std::int32_t* stm = nullptr;
  const std::int32_t* ntm = nullptr;
  perspective_accumulators(accumulator, network, position, stm, ntm);
  const int bucket = output_bucket(network, position);
  return build_trace(network, stm, ntm, bucket);
}

std::int32_t evaluate(const Network& network,
                      const trioxide::position::Position& position) {
  if (!validate(network).valid) {
    return 0;
  }
  std::vector<std::int32_t> accumulator(2 * network.hidden, 0);
  if (!compute_accumulator(network, position, accumulator.data())) {
    return 0;
  }
  const std::int32_t* stm = nullptr;
  const std::int32_t* ntm = nullptr;
  perspective_accumulators(accumulator.data(), network, position, stm, ntm);
  const int bucket = output_bucket(network, position);
  std::int64_t raw = 0;
  for (std::size_t head = 0; head < network.heads.size(); ++head) {
    raw += raw_from_head(network, stm, ntm, head, bucket);
  }
  return score_from_raw(raw, network.eval_scale_q8);
}

EvaluationTrace evaluate_trace(const Network& network,
                               const trioxide::position::Position& position) {
  if (!validate(network).valid) {
    return {};
  }
  std::vector<std::int32_t> accumulator(2 * network.hidden, 0);
  if (!compute_accumulator(network, position, accumulator.data())) {
    return {};
  }
  const std::int32_t* stm = nullptr;
  const std::int32_t* ntm = nullptr;
  perspective_accumulators(accumulator.data(), network, position, stm, ntm);
  const int bucket = output_bucket(network, position);
  return build_trace(network, stm, ntm, bucket);
}

std::string format_trace(const Network& network, const EvaluationTrace& trace) {
  std::ostringstream out;
  if (trace.heads.empty()) {
    return "TACT trace: unavailable\n";
  }
  out << "TACT trace: bucket=" << trace.bucket << '/'
      << network.output_buckets << " heads=" << trace.heads.size() << "\n";
  out << "head               raw\n";
  for (const HeadTrace& head : trace.heads) {
    char line[128];
    std::snprintf(line, sizeof(line), "%-16s %14lld\n", head.name.c_str(),
                  static_cast<long long>(head.raw));
    out << line;
  }
  out << "raw_total " << trace.raw_total << "\n";
  out << "score " << trace.score << "\n";
  return out.str();
}

std::optional<std::int32_t> calibrate(const Network& network,
                                      std::int32_t score_cp) {
  if (!validate(network).valid || network.calibration.empty()) {
    return std::nullopt;
  }
  const auto& points = network.calibration;
  if (score_cp <= points.front().score_cp) {
    return static_cast<std::int32_t>(points.front().win_permille);
  }
  if (score_cp >= points.back().score_cp) {
    return static_cast<std::int32_t>(points.back().win_permille);
  }
  const auto right = std::lower_bound(
      points.begin(), points.end(), score_cp,
      [](const CalibrationPoint& point, std::int32_t score) {
        return point.score_cp < score;
      });
  if (right == points.begin() || right == points.end()) {
    return static_cast<std::int32_t>(points.back().win_permille);
  }
  const CalibrationPoint& left = *(right - 1);
  const std::int64_t span =
      static_cast<std::int64_t>(right->score_cp) - left.score_cp;
  const std::int64_t offset =
      static_cast<std::int64_t>(score_cp) - left.score_cp;
  const std::int64_t delta =
      static_cast<std::int64_t>(right->win_permille) - left.win_permille;
  const std::int64_t interpolated =
      static_cast<std::int64_t>(left.win_permille) +
      (offset * delta + span / 2) / span;
  return static_cast<std::int32_t>(interpolated);
}

}  // namespace tact
