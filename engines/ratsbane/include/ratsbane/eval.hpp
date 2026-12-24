#pragma once

#include <string>
#include <string_view>

#include "trioxide/position.hpp"
#include "trioxide/types.hpp"

namespace ratsbane::eval {

trioxide::types::Score evaluate(
    const trioxide::position::Position& position) noexcept;

trioxide::types::Score evaluate_skeleton(
    const trioxide::position::Position& position) noexcept;

void set_experiment_option(std::string_view name, int value);
void reset_experiments() noexcept;

void push_node(const trioxide::position::Position& position) noexcept;
void pop_node() noexcept;

bool load_network(std::string_view path);
void clear_network() noexcept;
bool has_network() noexcept;

void set_concept_mask(std::string_view names);
std::string eval_trace(const trioxide::position::Position& position);

}  // namespace ratsbane::eval
