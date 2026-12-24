#pragma once

#include <string>
#include <string_view>

#include "trioxide/position.hpp"
#include "trioxide/types.hpp"

namespace arsenic::eval {

trioxide::types::Score evaluate(
    const trioxide::position::Position& position) noexcept;

trioxide::types::Score evaluate_skeleton(
    const trioxide::position::Position& position) noexcept;

// Search-aligned accumulator path hooks. push_node builds the root state when
// the stack is empty and otherwise derives the child ply from the current top;
// pop_node discards that child state. They are no-ops without an NNUE network.
void push_node(const trioxide::position::Position& position) noexcept;
void pop_node() noexcept;

// Loads a TROXNNUE or SCENT file for evaluate. An empty path or "<empty>"
// clears the active network. Call only while no search is running.
bool load_nnue(std::string_view path);
void clear_nnue() noexcept;
bool has_nnue() noexcept;

// Sets the EvalConceptMask option. Names disable SCENT concepts, separated by
// commas or spaces. "<empty>" or an empty value clears the mask. An unknown
// name keeps the previous mask and prints an error.
void set_concept_mask(std::string_view names);

// Returns the evaluation ledger for the current position. With a SCENT
// network loaded the text is the full SCENT trace; otherwise it lists the
// handcrafted concept anchors.
std::string eval_trace(const trioxide::position::Position& position);

}  // namespace arsenic::eval
