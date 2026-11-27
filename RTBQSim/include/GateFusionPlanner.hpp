#pragma once

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "GatePrimitive.hpp"
#include "operations/OpType.hpp"

namespace bqsim_rt {

// Planner profiling counters (filled by buildGateFusionPlan).
struct GateFusionPlanStats {
  double dag_ms = 0.0;      // gate-info analysis + dependency graph construction
  double search_ms = 0.0;   // per-block DFS search (plannerChooseNextBlock)
  double merge_ms = 0.0;    // final pass merging adjacent blocks
  std::uint64_t dfs_states = 0;        // DFS states expanded (unique)
  std::uint64_t dfs_revisits = 0;      // DFS states rejected by the visited set
  std::uint64_t candidate_trials = 0;  // plannerApplyGateToBlockState calls in DFS
  std::size_t blocks_before_merge = 0;
  std::uint64_t max_dfs_states_per_block = 0;
  // Per-block DFS state budget (BQSIM_RT_PLANNER_MAX_STATES, 0 = unlimited).
  // When a block's search reaches the budget, the best block found so far is used.
  std::uint64_t state_budget = 0;
  std::uint64_t block_states = 0;
  std::size_t budget_hit_blocks = 0;
};

inline GateFusionPlanStats& plannerStats() {
  static thread_local GateFusionPlanStats stats;
  return stats;
}

inline bool plannerBudgetExhausted() {
  const auto& st = plannerStats();
  return st.state_budget != 0 && st.block_states >= st.state_budget;
}

struct GateFusionPlan {
  std::vector<qc::GatePrimitive> ordered_primitives{};
  std::vector<std::size_t> block_sizes{};
  std::vector<std::size_t> ordered_indices{};  // original primitive index of each ordered gate
  GateFusionPlanStats stats{};
};

inline bool plannerIsZeroMatrixEntry(const bqsim_rt::MatrixElem& value) {
  return value.x == 0.0 && value.y == 0.0;
}

inline int plannerGateRowNNZUpperBound(const qc::GatePrimitive& gate) { // used for debug information
  if (gate.target_count <= 0 || gate.matrix_dim <= 0) {
    return 1;
  }
  int max_row = 0;
  for (int r = 0; r < gate.matrix_dim; ++r) {
    int nnz = 0;
    for (int c = 0; c < gate.matrix_dim; ++c) {
      if (!plannerIsZeroMatrixEntry(gate.matrix[r * gate.matrix_dim + c])) {
        ++nnz;
      }
    }
    max_row = std::max(max_row, nnz);
  }
  return std::max(1, max_row);
}

inline bool plannerIsDiagonalGate(const qc::GatePrimitive& gate) { // detect diagonal gate 
  const int dim = gate.matrix_dim;
  if (dim <= 0 || dim > 4) {
    return false;
  }
  for (int r = 0; r < dim; ++r) {
    for (int c = 0; c < dim; ++c) {
      if (r != c && !plannerIsZeroMatrixEntry(gate.matrix[r * dim + c])) {
        return false;
      }
    }
  }
  return true;
}

inline bool plannerGateHasOneRayPerRow(const qc::GatePrimitive& gate) { // for row nnz = 1
  if (gate.target_count != 1 || gate.matrix_dim != 2) {
    return false;
  }
  for (int r = 0; r < 2; ++r) {
    int row_nnz = 0;
    for (int c = 0; c < 2; ++c) {
      if (!plannerIsZeroMatrixEntry(gate.matrix[r * 2 + c])) {
        ++row_nnz;
      }
    }
    if (row_nnz != 1) {
      return false;
    }
  }
  return true;
}

inline bool plannerGateIsWidthPreserving(const qc::GatePrimitive& gate) { // for row nnz = 1 (including diagonal gate)
  return plannerIsDiagonalGate(gate) || plannerGateHasOneRayPerRow(gate);
}

inline std::vector<int> plannerTouchedQubits(const qc::GatePrimitive& gate) {
  std::vector<int> qubits;
  qubits.reserve(static_cast<std::size_t>(gate.control_count + gate.target_count));
  for (int i = 0; i < gate.control_count; ++i) {
    qubits.push_back(gate.controls[i]);
  }
  for (int i = 0; i < gate.target_count; ++i) {
    qubits.push_back(gate.targets[i]);
  }
  std::sort(qubits.begin(), qubits.end());
  qubits.erase(std::unique(qubits.begin(), qubits.end()), qubits.end());
  return qubits;
}

inline std::vector<int> plannerUnionQubits(const std::vector<int>& lhs,
                                           const std::vector<int>& rhs) {
  std::vector<int> merged;
  merged.reserve(lhs.size() + rhs.size());
  std::set_union(lhs.begin(), lhs.end(),
                 rhs.begin(), rhs.end(),
                 std::back_inserter(merged));
  return merged;
}

struct PlannerBlockState {
  std::vector<std::vector<int>> qubit_sets{};
};

struct PlannerGateInfo {
  std::vector<int> qubits{};
  bool is_diagonal = false;
  bool is_cnot = false;
  bool is_mcx = false;  // multi-controlled X (e.g. CCX): row_nnz = 1, same idea as CNOT
  int control = -1;
  int target = -1;
  std::vector<int> controls{};
};

inline PlannerGateInfo plannerBuildGateInfo(const qc::GatePrimitive& gate) {
  PlannerGateInfo info;
  info.qubits = plannerTouchedQubits(gate);
  info.is_diagonal = plannerIsDiagonalGate(gate);
  info.is_cnot = gate.control_count == 1 &&
                 gate.target_count == 1 &&
                 static_cast<qc::OpType>(gate.gate_type) == qc::X &&
                 plannerGateHasOneRayPerRow(gate);
  if (info.is_cnot) {
    info.control = gate.controls[0];
    info.target = gate.targets[0];
  }
  info.is_mcx = gate.control_count >= 2 &&
                gate.target_count == 1 &&
                static_cast<qc::OpType>(gate.gate_type) == qc::X &&
                plannerGateHasOneRayPerRow(gate);
  if (info.is_mcx) {
    info.controls.assign(gate.controls, gate.controls + gate.control_count);
    info.target = gate.targets[0];
  }
  return info;
}

inline bool plannerHasSingleton(const PlannerBlockState& state, int qubit) {
  return std::any_of(state.qubit_sets.begin(),
                     state.qubit_sets.end(),
                     [qubit](const std::vector<int>& qubit_set) {
                       return qubit_set.size() == 1 && qubit_set.front() == qubit;
                     });
}

inline bool plannerFindSaturatedSubsetOfSize(
    const PlannerBlockState& state,
    std::size_t target_size,
    std::size_t next_index,
    std::vector<std::size_t>& selected_indices,
    const std::vector<int>& selected_qubits,
    bool has_composite,
    std::vector<std::size_t>& result_indices,
    std::vector<int>& result_qubits) {
  if (selected_indices.size() == target_size) {
    if (has_composite && selected_qubits.size() <= target_size) {
      result_indices = selected_indices;
      result_qubits = selected_qubits;
      return true;
    }
    return false;
  }

  const std::size_t needed = target_size - selected_indices.size();
  const std::size_t set_count = state.qubit_sets.size();
  for (std::size_t index = next_index; index + needed <= set_count; ++index) {
    const auto merged_qubits = plannerUnionQubits(selected_qubits,
                                                  state.qubit_sets[index]);
    if (merged_qubits.size() > target_size) {
      continue;
    }
    selected_indices.push_back(index);
    if (plannerFindSaturatedSubsetOfSize(state,
                                         target_size,
                                         index + 1,
                                         selected_indices,
                                         merged_qubits,
                                         has_composite || state.qubit_sets[index].size() > 1,
                                         result_indices,
                                         result_qubits)) {
      return true;
    }
    selected_indices.pop_back();
  }
  return false;
}

inline bool plannerFindSaturatedSubset(const PlannerBlockState& state,
                                       std::vector<std::size_t>& result_indices,
                                       std::vector<int>& result_qubits) {
  for (std::size_t target_size = 2;
       target_size <= state.qubit_sets.size();
       ++target_size) {
    std::vector<std::size_t> selected_indices;
    selected_indices.reserve(target_size);
    if (plannerFindSaturatedSubsetOfSize(state,
                                         target_size,
                                         0,
                                         selected_indices,
                                         {},
                                         false,
                                         result_indices,
                                         result_qubits)) {
      return true;
    }
  }
  return false;
}

inline void plannerNormalizeSaturatedSets(PlannerBlockState& state) {
  std::vector<std::size_t> saturated_indices;
  std::vector<int> saturated_qubits;
  while (plannerFindSaturatedSubset(state, saturated_indices, saturated_qubits)) {
    std::vector<char> remove_set(state.qubit_sets.size(), 0);
    for (std::size_t index : saturated_indices) {
      remove_set[index] = 1;
    }

    std::vector<std::vector<int>> normalized_sets;
    normalized_sets.reserve(state.qubit_sets.size() - saturated_indices.size() +
                            saturated_qubits.size());
    for (std::size_t index = 0; index < state.qubit_sets.size(); ++index) {
      if (!remove_set[index]) {
        normalized_sets.push_back(state.qubit_sets[index]);
      }
    }
    state.qubit_sets = std::move(normalized_sets);
    for (int qubit : saturated_qubits) {
      if (!plannerHasSingleton(state, qubit)) {
        state.qubit_sets.push_back({qubit});
      }
    }
  }
}

struct PlannerSearchState {
  PlannerBlockState block_state{};
  std::vector<std::size_t> chosen{};
  std::vector<std::uint64_t> selected{};
  std::size_t first_gate = std::numeric_limits<std::size_t>::max();
  std::size_t last_gate = 0;
};

inline bool plannerGateSelected(const std::vector<std::uint64_t>& selected,
                                std::size_t gate) {
  return (selected[gate >> 6U] & (1ULL << (gate & 63U))) != 0;
}

inline void plannerSetGateSelected(std::vector<std::uint64_t>& selected,
                                   std::size_t gate) {
  selected[gate >> 6U] |= 1ULL << (gate & 63U);
}

inline void plannerClearGateSelected(std::vector<std::uint64_t>& selected,
                                     std::size_t gate) {
  selected[gate >> 6U] &= ~(1ULL << (gate & 63U));
}

inline std::size_t plannerBlockSpan(const PlannerSearchState& state) {
  if (state.chosen.empty()) {
    return 0;
  }
  return state.last_gate - state.first_gate + 1;
}

inline bool plannerSearchStateBetter(const PlannerSearchState& lhs,
                                     const PlannerSearchState& rhs) {
  if (lhs.chosen.size() != rhs.chosen.size()) {
    return lhs.chosen.size() > rhs.chosen.size();
  }
  if (lhs.block_state.qubit_sets.size() != rhs.block_state.qubit_sets.size()) {
    return lhs.block_state.qubit_sets.size() < rhs.block_state.qubit_sets.size();
  }
  const std::size_t lhs_span = plannerBlockSpan(lhs);
  const std::size_t rhs_span = plannerBlockSpan(rhs);
  if (lhs_span != rhs_span) {
    return lhs_span < rhs_span;
  }
  if (lhs.last_gate != rhs.last_gate) {
    return lhs.last_gate < rhs.last_gate;
  }
  return lhs.chosen < rhs.chosen;
}

inline void plannerInitializeReadyCandidates(
    const std::vector<std::vector<std::size_t>>& predecessors,
    const std::vector<char>& globally_scheduled,
    std::vector<std::size_t>& pending_predecessors,
    std::vector<std::size_t>& out_candidates) {
  pending_predecessors.assign(predecessors.size(), 0);
  out_candidates.clear();
  for (std::size_t idx = 0; idx < predecessors.size(); ++idx) {
    if (globally_scheduled[idx]) {
      continue;
    }
    for (std::size_t pred : predecessors[idx]) {
      if (!globally_scheduled[pred]) {
        ++pending_predecessors[idx];
      }
    }
    if (pending_predecessors[idx] == 0) {
      out_candidates.push_back(idx);
    }
  }
}

inline bool plannerApplyGateToBlockState(const PlannerGateInfo& gate_info,
                                         int max_qubit_sets,
                                         PlannerBlockState& state) {
  if (gate_info.is_diagonal) {
    return true;
  }

  if (gate_info.is_mcx) {
    // Same rules as the CNOT branch below, generalized to several controls.
    // An MCX is a permutation (row_nnz = 1), so it never needs a new qubit set.
    const auto& controls = gate_info.controls;
    const int target = gate_info.target;
    const bool all_singleton =
        plannerHasSingleton(state, target) &&
        std::all_of(controls.begin(), controls.end(),
                    [&](int c) { return plannerHasSingleton(state, c); });
    if (all_singleton) {
      return true;
    }

    auto set_has = [](const std::vector<int>& qubit_set, int qubit) {
      return std::binary_search(qubit_set.begin(), qubit_set.end(), qubit);
    };
    std::vector<int> varying_controls;
    for (int c : controls) {
      for (const auto& qubit_set : state.qubit_sets) {
        if (set_has(qubit_set, c)) {
          varying_controls.push_back(c);
          break;
        }
      }
    }
    if (varying_controls.empty()) {
      // No control varies inside this block: the gate only permutes rows.
      return true;
    }

    bool updated = false;
    if (varying_controls.size() == 1) {
      const int control = varying_controls.front();
      for (auto& qubit_set : state.qubit_sets) {
        if (qubit_set.size() == 1 && qubit_set.front() == control) {
          qubit_set = plannerUnionQubits(qubit_set, gate_info.qubits);
          updated = true;
          break;
        }
      }
    }
    if (!updated) {
      for (auto it = state.qubit_sets.rbegin(); it != state.qubit_sets.rend(); ++it) {
        if (std::all_of(varying_controls.begin(), varying_controls.end(),
                        [&](int c) { return set_has(*it, c); })) {
          *it = plannerUnionQubits(*it, gate_info.qubits);
          updated = true;
          break;
        }
      }
    }

    if (updated) {
      plannerNormalizeSaturatedSets(state);
      return true;
    }
    // Varying controls are spread over different sets: fall through to the
    // generic (conservative) handling below.
  }

  if (gate_info.is_cnot) {
    const int control = gate_info.control;
    const int target = gate_info.target;
    if (plannerHasSingleton(state, control) && plannerHasSingleton(state, target)) {
      return true;
    }

    bool updated = false;
    for (auto& qubit_set : state.qubit_sets) {
      if (qubit_set.size() == 1 && qubit_set.front() == control) {
        qubit_set = plannerUnionQubits(qubit_set, gate_info.qubits);
        updated = true;
        break;
      }
    }

    if (!updated) {
      for (auto it = state.qubit_sets.rbegin(); it != state.qubit_sets.rend(); ++it) {
        if (std::binary_search(it->begin(), it->end(), control)) {
          *it = plannerUnionQubits(*it, gate_info.qubits);
          updated = true;
          break;
        }
      }
    }

    if (!updated) {
      return true;
    }

    plannerNormalizeSaturatedSets(state);
    return true;
  }

  for (int qubit : gate_info.qubits) {
    if (!plannerHasSingleton(state, qubit)) {
      state.qubit_sets.push_back({qubit});
    }
  }
  plannerNormalizeSaturatedSets(state);

  if (static_cast<int>(state.qubit_sets.size()) > max_qubit_sets) {
    return false;
  }
  return true;
}

inline bool plannerApplyGateToBlockState(const qc::GatePrimitive& gate,
                                         const std::vector<int>& gate_qubits,
                                         int max_qubit_sets,
                                         PlannerBlockState& state) {
  PlannerGateInfo gate_info = plannerBuildGateInfo(gate);
  gate_info.qubits = gate_qubits;
  return plannerApplyGateToBlockState(gate_info, max_qubit_sets, state);
}

inline bool plannerAppendGateRangeToState(const std::vector<qc::GatePrimitive>& gates,
                                          std::size_t begin,
                                          std::size_t count,
                                          int max_qubit_sets,
                                          PlannerBlockState& state) {
  const std::size_t end = begin + count;
  for (std::size_t idx = begin; idx < end; ++idx) {
    const auto gate_qubits = plannerTouchedQubits(gates[idx]);
    if (!plannerApplyGateToBlockState(gates[idx],
                                      gate_qubits,
                                      max_qubit_sets,
                                      state)) {
      return false;
    }
  }
  return true;
}

struct PlannerSearchKey {
  std::vector<std::uint64_t> selected{};
  std::vector<std::vector<int>> qubit_sets{};

  bool operator==(const PlannerSearchKey& other) const {
    return selected == other.selected && qubit_sets == other.qubit_sets;
  }
};

struct PlannerSearchKeyHash {
  std::size_t operator()(const PlannerSearchKey& key) const {
    std::size_t hash = key.selected.size();
    const auto combine = [&hash](std::size_t value) {
      hash ^= value + 0x9e3779b9U + (hash << 6U) + (hash >> 2U);
    };

    for (std::uint64_t word : key.selected) {
      combine(std::hash<std::uint64_t>{}(word));
    }
    combine(key.qubit_sets.size());
    for (const auto& qubit_set : key.qubit_sets) {
      combine(qubit_set.size());
      for (int qubit : qubit_set) {
        combine(std::hash<int>{}(qubit));
      }
    }
    return hash;
  }
};

inline void plannerSearchMaximumBlock(
    const std::vector<PlannerGateInfo>& gate_infos,
    const std::vector<std::vector<std::size_t>>& successors,
    const std::vector<char>& globally_scheduled,
    int max_qubit_sets,
    PlannerSearchState& state,
    std::vector<std::size_t>& pending_predecessors,
    std::vector<std::size_t>& ready_candidates,
    std::unordered_set<PlannerSearchKey, PlannerSearchKeyHash>& visited,
    PlannerSearchState& best_state,
    bool& have_best_state) {
  PlannerSearchKey key{state.selected, state.block_state.qubit_sets};
  if (!visited.insert(std::move(key)).second) {
    ++plannerStats().dfs_revisits;
    return;
  }
  ++plannerStats().dfs_states;
  ++plannerStats().block_states;

  if (!state.chosen.empty() &&
      (!have_best_state || plannerSearchStateBetter(state, best_state))) {
    best_state = state;
    have_best_state = true;
  }

  for (std::size_t candidate_pos = 0;
       candidate_pos < ready_candidates.size();
       ++candidate_pos) {
    if (plannerBudgetExhausted()) {
      break;
    }
    const std::size_t idx = ready_candidates[candidate_pos];
    ++plannerStats().candidate_trials;
    PlannerBlockState next_block_state = state.block_state;
    if (!plannerApplyGateToBlockState(gate_infos[idx],
                                      max_qubit_sets,
                                      next_block_state)) {
      continue;
    }

    PlannerBlockState previous_block_state = std::move(state.block_state);
    state.block_state = std::move(next_block_state);
    plannerSetGateSelected(state.selected, idx);
    state.chosen.push_back(idx);
    const std::size_t previous_first_gate = state.first_gate;
    const std::size_t previous_last_gate = state.last_gate;
    state.first_gate = std::min(state.first_gate, idx);
    state.last_gate = std::max(state.last_gate, idx);

    ready_candidates.erase(ready_candidates.begin() + candidate_pos);
    std::vector<std::size_t> newly_ready;
    newly_ready.reserve(successors[idx].size());
    for (std::size_t successor : successors[idx]) {
      if (globally_scheduled[successor] || plannerGateSelected(state.selected, successor)) {
        continue;
      }
      --pending_predecessors[successor];
      if (pending_predecessors[successor] == 0) {
        const auto position = std::lower_bound(ready_candidates.begin(),
                                               ready_candidates.end(),
                                               successor);
        ready_candidates.insert(position, successor);
        newly_ready.push_back(successor);
      }
    }

    plannerSearchMaximumBlock(gate_infos,
                              successors,
                              globally_scheduled,
                              max_qubit_sets,
                              state,
                              pending_predecessors,
                              ready_candidates,
                              visited,
                              best_state,
                              have_best_state);

    for (std::size_t successor : successors[idx]) {
      if (globally_scheduled[successor] || plannerGateSelected(state.selected, successor)) {
        continue;
      }
      ++pending_predecessors[successor];
    }
    for (std::size_t successor : newly_ready) {
      const auto position = std::lower_bound(ready_candidates.begin(),
                                             ready_candidates.end(),
                                             successor);
      if (position != ready_candidates.end() && *position == successor) {
        ready_candidates.erase(position);
      }
    }
    ready_candidates.insert(ready_candidates.begin() + candidate_pos, idx);

    state.last_gate = previous_last_gate;
    state.first_gate = previous_first_gate;
    state.chosen.pop_back();
    plannerClearGateSelected(state.selected, idx);
    state.block_state = std::move(previous_block_state);
  }
}

inline bool plannerChooseNextBlock(const std::vector<PlannerGateInfo>& gate_infos,
                                   const std::vector<std::vector<std::size_t>>& predecessors,
                                   const std::vector<std::vector<std::size_t>>& successors,
                                   const std::vector<char>& globally_scheduled,
                                   int max_qubit_sets,
                                   std::vector<std::size_t>& chosen_block) {
  chosen_block.clear();

  PlannerSearchState initial;
  initial.selected.assign((gate_infos.size() + 63U) / 64U, 0);

  std::vector<std::size_t> pending_predecessors;
  std::vector<std::size_t> ready_candidates;
  plannerInitializeReadyCandidates(predecessors,
                                   globally_scheduled,
                                   pending_predecessors,
                                   ready_candidates);

  PlannerSearchState best_state;
  bool have_best_state = false;
  plannerStats().block_states = 0;
  std::unordered_set<PlannerSearchKey, PlannerSearchKeyHash> visited;
  plannerSearchMaximumBlock(gate_infos,
                            successors,
                            globally_scheduled,
                            max_qubit_sets,
                            initial,
                            pending_predecessors,
                            ready_candidates,
                            visited,
                            best_state,
                            have_best_state);

  if (plannerBudgetExhausted()) {
    ++plannerStats().budget_hit_blocks;
  }
  if (!have_best_state) {
    return false;
  }
  chosen_block = std::move(best_state.chosen);
  return !chosen_block.empty();
}

inline int plannerMaxQubitSetsFromRowNNZLimit(int row_nnz_limit) {
  if (row_nnz_limit <= 0) {
    return std::numeric_limits<int>::max();
  }
  int max_qubit_sets = 0;
  int capacity = 1;
  while (capacity < row_nnz_limit) {
    capacity <<= 1;
    ++max_qubit_sets;
  }
  if (capacity > row_nnz_limit && max_qubit_sets > 0) {
    --max_qubit_sets;
  }
  return std::max(0, max_qubit_sets);
}

// ---------------------------------------------------------------------------
// Fast DFS block search (bitmask qubit sets).
// Mirrors plannerApplyGateToBlockState / plannerNormalizeSaturatedSets /
// plannerSearchMaximumBlock exactly (same set order, same tie-breaking), so the
// resulting fusion plan is identical to the legacy path. Only the data layout
// changes: each qubit set is a uint64_t mask (qubits < 64), the block state is
// a small fixed array, and the visited key is (sorted chosen gates, masks)
// instead of a full selected bitset + vector<vector<int>>.
// ---------------------------------------------------------------------------
struct FastBlockState {
  static constexpr int kCap = 32;
  int n = 0;
  std::uint64_t sets[kCap];

  FastBlockState() = default;
  FastBlockState(const FastBlockState& o) : n(o.n) {
    std::copy(o.sets, o.sets + o.n, sets);
  }
  FastBlockState& operator=(const FastBlockState& o) {
    n = o.n;
    std::copy(o.sets, o.sets + o.n, sets);
    return *this;
  }
};

struct FastGateInfo {
  std::uint64_t mask = 0;          // all touched qubits
  std::uint64_t control_bit = 0;   // CNOT control
  std::uint64_t target_bit = 0;    // CNOT / MCX target
  std::uint64_t controls_mask = 0; // MCX controls
  bool is_diagonal = false;
  bool is_cnot = false;
  bool is_mcx = false;
};

inline int fastPopcount(std::uint64_t x) { return __builtin_popcountll(x); }

inline bool fastHasSingleton(const FastBlockState& st, std::uint64_t bit) {
  for (int i = 0; i < st.n; ++i) {
    if (st.sets[i] == bit) return true;
  }
  return false;
}

inline bool fastFindSaturatedSubsetOfSize(const FastBlockState& st,
                                          int target_size,
                                          int next_index,
                                          int* selected_indices,
                                          int selected_count,
                                          std::uint64_t selected_qubits,
                                          bool has_composite,
                                          int* result_indices,
                                          std::uint64_t& result_qubits) {
  if (selected_count == target_size) {
    if (has_composite && fastPopcount(selected_qubits) <= target_size) {
      std::copy(selected_indices, selected_indices + target_size, result_indices);
      result_qubits = selected_qubits;
      return true;
    }
    return false;
  }
  const int needed = target_size - selected_count;
  for (int index = next_index; index + needed <= st.n; ++index) {
    const std::uint64_t merged = selected_qubits | st.sets[index];
    if (fastPopcount(merged) > target_size) {
      continue;
    }
    selected_indices[selected_count] = index;
    if (fastFindSaturatedSubsetOfSize(st, target_size, index + 1, selected_indices,
                                      selected_count + 1, merged,
                                      has_composite || fastPopcount(st.sets[index]) > 1,
                                      result_indices, result_qubits)) {
      return true;
    }
  }
  return false;
}

inline void fastNormalizeSaturatedSets(FastBlockState& st) {
  int sel[FastBlockState::kCap];
  int res[FastBlockState::kCap];
  while (true) {
    bool found = false;
    int found_size = 0;
    std::uint64_t sat_qubits = 0;
    for (int target_size = 2; target_size <= st.n; ++target_size) {
      if (fastFindSaturatedSubsetOfSize(st, target_size, 0, sel, 0, 0, false, res, sat_qubits)) {
        found = true;
        found_size = target_size;
        break;
      }
    }
    if (!found) return;
    bool remove_flag[FastBlockState::kCap] = {false};
    for (int k = 0; k < found_size; ++k) remove_flag[res[k]] = true;
    int w = 0;
    for (int i = 0; i < st.n; ++i) {
      if (!remove_flag[i]) st.sets[w++] = st.sets[i];
    }
    st.n = w;
    for (std::uint64_t rest = sat_qubits; rest != 0; rest &= rest - 1) {
      const std::uint64_t bit = rest & (~rest + 1);
      if (!fastHasSingleton(st, bit)) st.sets[st.n++] = bit;
    }
  }
}

inline bool fastApplyGateToBlockState(const FastGateInfo& g, int max_qubit_sets, FastBlockState& st) {
  if (g.is_diagonal) {
    return true;
  }
  if (g.is_mcx) {
    bool all_singleton = fastHasSingleton(st, g.target_bit);
    for (std::uint64_t rest = g.controls_mask; all_singleton && rest != 0; rest &= rest - 1) {
      all_singleton = fastHasSingleton(st, rest & (~rest + 1));
    }
    if (all_singleton) return true;
    std::uint64_t varying = 0;
    for (std::uint64_t rest = g.controls_mask; rest != 0; rest &= rest - 1) {
      const std::uint64_t bit = rest & (~rest + 1);
      for (int i = 0; i < st.n; ++i) {
        if (st.sets[i] & bit) { varying |= bit; break; }
      }
    }
    if (varying == 0) return true;
    bool updated = false;
    if (fastPopcount(varying) == 1) {
      for (int i = 0; i < st.n; ++i) {
        if (st.sets[i] == varying) { st.sets[i] |= g.mask; updated = true; break; }
      }
    }
    if (!updated) {
      for (int i = st.n - 1; i >= 0; --i) {
        if ((st.sets[i] & varying) == varying) { st.sets[i] |= g.mask; updated = true; break; }
      }
    }
    if (updated) {
      fastNormalizeSaturatedSets(st);
      return true;
    }
    // fall through to generic handling
  }
  if (g.is_cnot) {
    if (fastHasSingleton(st, g.control_bit) && fastHasSingleton(st, g.target_bit)) return true;
    bool updated = false;
    for (int i = 0; i < st.n; ++i) {
      if (st.sets[i] == g.control_bit) { st.sets[i] |= g.mask; updated = true; break; }
    }
    if (!updated) {
      for (int i = st.n - 1; i >= 0; --i) {
        if (st.sets[i] & g.control_bit) { st.sets[i] |= g.mask; updated = true; break; }
      }
    }
    if (!updated) return true;
    fastNormalizeSaturatedSets(st);
    return true;
  }
  for (std::uint64_t rest = g.mask; rest != 0; rest &= rest - 1) {
    const std::uint64_t bit = rest & (~rest + 1);
    if (!fastHasSingleton(st, bit)) {
      if (st.n >= FastBlockState::kCap) return false;  // unreachable for supported limits
      st.sets[st.n++] = bit;
    }
  }
  fastNormalizeSaturatedSets(st);
  return st.n <= max_qubit_sets;
}

inline FastGateInfo fastBuildGateInfo(const PlannerGateInfo& info) {
  FastGateInfo g;
  for (int q : info.qubits) g.mask |= (1ULL << q);
  g.is_diagonal = info.is_diagonal;
  g.is_cnot = info.is_cnot;
  g.is_mcx = info.is_mcx;
  if (info.is_cnot) {
    g.control_bit = 1ULL << info.control;
    g.target_bit = 1ULL << info.target;
  }
  if (info.is_mcx) {
    g.target_bit = 1ULL << info.target;
    for (int c : info.controls) g.controls_mask |= (1ULL << c);
  }
  return g;
}

// Visited key: two independent 64-bit Zobrist hashes of the selected gate set
// (updated in O(1) per select/unselect) plus the ordered qubit-set masks.
struct FastVisitedKey {
  static constexpr int kMaxSets = 16;
  std::uint64_t z1 = 0;
  std::uint64_t z2 = 0;
  int n = 0;
  std::uint64_t sets[kMaxSets];
  bool operator==(const FastVisitedKey& o) const {
    if (z1 != o.z1 || z2 != o.z2 || n != o.n) return false;
    for (int i = 0; i < n; ++i) {
      if (sets[i] != o.sets[i]) return false;
    }
    return true;
  }
};

struct FastVisitedKeyHash {
  std::size_t operator()(const FastVisitedKey& key) const {
    std::uint64_t hash = key.z1 ^ (static_cast<std::uint64_t>(key.n) * 0x9e3779b97f4a7c15ULL);
    for (int i = 0; i < key.n; ++i) {
      hash ^= key.sets[i] + 0x9e3779b97f4a7c15ULL + (hash << 6U) + (hash >> 2U);
    }
    return static_cast<std::size_t>(hash);
  }
};

inline std::uint64_t fastSplitMix64(std::uint64_t& x) {
  std::uint64_t z = (x += 0x9e3779b97f4a7c15ULL);
  z = (z ^ (z >> 30U)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27U)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31U);
}

struct FastSearchContext {
  const std::vector<FastGateInfo>* gates = nullptr;
  const std::vector<std::vector<std::size_t>>* successors = nullptr;
  const std::vector<char>* globally_scheduled = nullptr;
  int max_qubit_sets = 0;
  // current DFS state; block states live on the heap, indexed by DFS depth
  // (= chosen.size()), so recursion frames stay small for very large blocks.
  std::vector<FastBlockState> block_stack;
  std::vector<std::uint64_t> selected;
  std::vector<std::size_t> chosen;         // DFS order (used for tie-breaking)
  const std::vector<std::uint64_t>* zobrist1 = nullptr;
  const std::vector<std::uint64_t>* zobrist2 = nullptr;
  std::uint64_t z1 = 0;
  std::uint64_t z2 = 0;
  std::size_t first_gate = std::numeric_limits<std::size_t>::max();
  std::size_t last_gate = 0;
  std::vector<std::size_t> pending_predecessors;
  std::vector<std::size_t> ready_candidates;
  std::unordered_set<FastVisitedKey, FastVisitedKeyHash> visited;
  // best state (only fields used by plannerSearchStateBetter)
  bool have_best = false;
  std::vector<std::size_t> best_chosen;
  int best_sets = 0;
  std::size_t best_first = 0;
  std::size_t best_last = 0;
};

inline bool fastStateBetterThanBest(const FastSearchContext& c) {
  if (c.chosen.size() != c.best_chosen.size()) return c.chosen.size() > c.best_chosen.size();
  const int cur_sets = c.block_stack[c.chosen.size()].n;
  if (cur_sets != c.best_sets) return cur_sets < c.best_sets;
  const std::size_t span = c.chosen.empty() ? 0 : c.last_gate - c.first_gate + 1;
  const std::size_t best_span = c.best_chosen.empty() ? 0 : c.best_last - c.best_first + 1;
  if (span != best_span) return span < best_span;
  if (c.last_gate != c.best_last) return c.last_gate < c.best_last;
  return c.chosen < c.best_chosen;
}

// Kept out of line so the key does not enlarge the recursive frame.
__attribute__((noinline)) inline bool fastVisitState(FastSearchContext& c) {
  const FastBlockState& cur = c.block_stack[c.chosen.size()];
  FastVisitedKey key;
  key.z1 = c.z1;
  key.z2 = c.z2;
  key.n = cur.n;
  std::copy(cur.sets, cur.sets + cur.n, key.sets);
  if (!c.visited.insert(key).second) {
    ++plannerStats().dfs_revisits;
    return false;
  }
  ++plannerStats().dfs_states;
  ++plannerStats().block_states;
  if (!c.chosen.empty() && (!c.have_best || fastStateBetterThanBest(c))) {
    c.have_best = true;
    c.best_chosen = c.chosen;
    c.best_sets = cur.n;
    c.best_first = c.first_gate;
    c.best_last = c.last_gate;
  }
  return true;
}

inline void fastSearchMaximumBlock(FastSearchContext& c) {
  if (!fastVisitState(c)) {
    return;
  }
  const std::size_t depth = c.chosen.size();
  if (c.block_stack.size() < depth + 2) {
    c.block_stack.resize(depth + 2);
  }

  const auto& gates = *c.gates;
  const auto& successors = *c.successors;
  const auto& globally_scheduled = *c.globally_scheduled;
  for (std::size_t candidate_pos = 0; candidate_pos < c.ready_candidates.size(); ++candidate_pos) {
    if (plannerBudgetExhausted()) {
      break;
    }
    const std::size_t idx = c.ready_candidates[candidate_pos];
    ++plannerStats().candidate_trials;
    c.block_stack[depth + 1] = c.block_stack[depth];
    if (!fastApplyGateToBlockState(gates[idx], c.max_qubit_sets, c.block_stack[depth + 1])) {
      continue;
    }

    plannerSetGateSelected(c.selected, idx);
    c.chosen.push_back(idx);
    c.z1 ^= (*c.zobrist1)[idx];
    c.z2 ^= (*c.zobrist2)[idx];
    const std::size_t previous_first_gate = c.first_gate;
    const std::size_t previous_last_gate = c.last_gate;
    c.first_gate = std::min(c.first_gate, idx);
    c.last_gate = std::max(c.last_gate, idx);

    c.ready_candidates.erase(c.ready_candidates.begin() + candidate_pos);
    std::vector<std::size_t> newly_ready;
    newly_ready.reserve(successors[idx].size());
    for (std::size_t successor : successors[idx]) {
      if (globally_scheduled[successor] || plannerGateSelected(c.selected, successor)) continue;
      --c.pending_predecessors[successor];
      if (c.pending_predecessors[successor] == 0) {
        c.ready_candidates.insert(
            std::lower_bound(c.ready_candidates.begin(), c.ready_candidates.end(), successor), successor);
        newly_ready.push_back(successor);
      }
    }

    fastSearchMaximumBlock(c);

    for (std::size_t successor : successors[idx]) {
      if (globally_scheduled[successor] || plannerGateSelected(c.selected, successor)) continue;
      ++c.pending_predecessors[successor];
    }
    for (std::size_t successor : newly_ready) {
      const auto position = std::lower_bound(c.ready_candidates.begin(), c.ready_candidates.end(), successor);
      if (position != c.ready_candidates.end() && *position == successor) c.ready_candidates.erase(position);
    }
    c.ready_candidates.insert(c.ready_candidates.begin() + candidate_pos, idx);

    c.last_gate = previous_last_gate;
    c.first_gate = previous_first_gate;
    c.chosen.pop_back();
    c.z1 ^= (*c.zobrist1)[idx];
    c.z2 ^= (*c.zobrist2)[idx];
    plannerClearGateSelected(c.selected, idx);
  }
}

inline bool fastChooseNextBlock(const std::vector<FastGateInfo>& gates,
                                const std::vector<std::vector<std::size_t>>& predecessors,
                                const std::vector<std::vector<std::size_t>>& successors,
                                const std::vector<char>& globally_scheduled,
                                const std::vector<std::uint64_t>& zobrist1,
                                const std::vector<std::uint64_t>& zobrist2,
                                int max_qubit_sets,
                                std::vector<std::size_t>& chosen_block) {
  chosen_block.clear();
  FastSearchContext c;
  c.gates = &gates;
  c.zobrist1 = &zobrist1;
  c.zobrist2 = &zobrist2;
  c.successors = &successors;
  c.globally_scheduled = &globally_scheduled;
  c.max_qubit_sets = max_qubit_sets;
  c.selected.assign((gates.size() + 63U) / 64U, 0);
  c.block_stack.resize(2);
  c.block_stack[0].n = 0;
  plannerInitializeReadyCandidates(predecessors, globally_scheduled, c.pending_predecessors,
                                   c.ready_candidates);
  plannerStats().block_states = 0;
  fastSearchMaximumBlock(c);
  if (plannerBudgetExhausted()) {
    ++plannerStats().budget_hit_blocks;
  }
  if (!c.have_best) return false;
  chosen_block = std::move(c.best_chosen);
  return !chosen_block.empty();
}

inline bool buildGateFusionPlan(const std::vector<qc::GatePrimitive>& primitives,
                                int row_nnz_limit,
                                GateFusionPlan& out) {
  out.ordered_primitives.clear();
  out.block_sizes.clear();
  out.ordered_indices.clear();
  plannerStats() = GateFusionPlanStats{};
  using planner_clock = std::chrono::high_resolution_clock;
  const auto ms_since = [](planner_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(planner_clock::now() - t0).count();
  };
  struct StatsSink {
    GateFusionPlan& out;
    ~StatsSink() { out.stats = plannerStats(); }
  } stats_sink{out};
  if (primitives.empty()) {
    return true;
  }
  const int max_qubit_sets = plannerMaxQubitSetsFromRowNNZLimit(row_nnz_limit);
  plannerStats().state_budget = 100000;
  if (const char* budget_env = std::getenv("BQSIM_RT_PLANNER_MAX_STATES")) {
    plannerStats().state_budget = std::strtoull(budget_env, nullptr, 10);
  }
  auto phase_start = planner_clock::now();

  const std::size_t n = primitives.size();
  std::vector<PlannerGateInfo> gate_infos(n);
  std::vector<std::vector<std::size_t>> predecessors(n);
  std::vector<std::vector<std::size_t>> successors(n);
  std::unordered_map<int, std::size_t> last_touch;
  last_touch.reserve(n * 2);

  for (std::size_t idx = 0; idx < n; ++idx) {
    gate_infos[idx] = plannerBuildGateInfo(primitives[idx]);
    const auto& qubits = gate_infos[idx].qubits;
    std::vector<std::size_t> preds;
    preds.reserve(qubits.size());
    for (int q : qubits) {
      const auto it = last_touch.find(q);
      if (it != last_touch.end()) {
        const std::size_t pred = it->second;
        if (std::find(preds.begin(), preds.end(), pred) == preds.end()) {
          preds.push_back(pred);
        }
      }
    }
    predecessors[idx] = std::move(preds);
    for (int q : qubits) {
      last_touch[q] = idx;
    }
  }
  for (std::size_t idx = 0; idx < n; ++idx) {
    for (std::size_t predecessor : predecessors[idx]) {
      successors[predecessor].push_back(idx);
    }
  }

  // Fast bitmask search is used when all qubits fit in 64 bits and the set count
  // fits the fixed-size state; RT_PLANNER_LEGACY=1 forces the original search.
  bool use_fast_search = max_qubit_sets + qc::MAX_TARGETS + qc::MAX_CONTROLS <= FastBlockState::kCap &&
                         max_qubit_sets <= FastVisitedKey::kMaxSets;
  if (const char* legacy = std::getenv("RT_PLANNER_LEGACY")) {
    if (legacy[0] == '1') use_fast_search = false;
  }
  std::vector<FastGateInfo> fast_gates;
  if (use_fast_search) {
    for (const auto& info : gate_infos) {
      for (int q : info.qubits) {
        if (q < 0 || q >= 64) use_fast_search = false;
      }
    }
  }
  std::vector<std::uint64_t> zobrist1;
  std::vector<std::uint64_t> zobrist2;
  if (use_fast_search) {
    fast_gates.reserve(n);
    for (const auto& info : gate_infos) fast_gates.push_back(fastBuildGateInfo(info));
    std::uint64_t seed = 0x5eed5eed2027ULL;  // fixed seed: deterministic hashing
    zobrist1.resize(n);
    zobrist2.resize(n);
    for (std::size_t i = 0; i < n; ++i) {
      zobrist1[i] = fastSplitMix64(seed);
      zobrist2[i] = fastSplitMix64(seed);
    }
  }
  plannerStats().dag_ms = ms_since(phase_start);
  phase_start = planner_clock::now();

  std::vector<char> globally_scheduled(n, 0);
  std::size_t scheduled_count = 0;

  out.ordered_primitives.reserve(n);
  out.block_sizes.reserve(n);
  out.ordered_indices.reserve(n);

  while (scheduled_count < n) {
    std::vector<std::size_t> chosen_block;
    const std::uint64_t states_before = plannerStats().dfs_states;
    const bool chose_ok =
        use_fast_search
            ? fastChooseNextBlock(fast_gates, predecessors, successors, globally_scheduled,
                                  zobrist1, zobrist2, max_qubit_sets, chosen_block)
            : plannerChooseNextBlock(gate_infos, predecessors, successors, globally_scheduled,
                                     max_qubit_sets, chosen_block);
    if (!chose_ok) {
      return false;
    }
    plannerStats().max_dfs_states_per_block =
        std::max(plannerStats().max_dfs_states_per_block, plannerStats().dfs_states - states_before);

    for (std::size_t idx : chosen_block) {
      if (globally_scheduled[idx]) {
        return false;
      }
      globally_scheduled[idx] = 1;
      ++scheduled_count;
      out.ordered_primitives.push_back(primitives[idx]);
      out.ordered_indices.push_back(idx);
    }
    out.block_sizes.push_back(chosen_block.size());
  }
  plannerStats().search_ms = ms_since(phase_start);
  plannerStats().blocks_before_merge = out.block_sizes.size();
  phase_start = planner_clock::now();
  struct MergeTimer {
    planner_clock::time_point t0;
    ~MergeTimer() {
      plannerStats().merge_ms =
          std::chrono::duration<double, std::milli>(planner_clock::now() - t0).count();
    }
  } merge_timer{phase_start};

  if (out.block_sizes.size() > 1) {
    std::vector<std::size_t> merged_block_sizes;
    merged_block_sizes.reserve(out.block_sizes.size());

    std::size_t gate_cursor = 0;
    std::size_t current_block_size = out.block_sizes[0];
    PlannerBlockState current_state;
    if (!plannerAppendGateRangeToState(out.ordered_primitives,
                                       gate_cursor,
                                       current_block_size,
                                       max_qubit_sets,
                                       current_state)) {
      return false;
    }

    gate_cursor += current_block_size;
    for (std::size_t block_idx = 1; block_idx < out.block_sizes.size(); ++block_idx) {
      const std::size_t next_block_size = out.block_sizes[block_idx];
      PlannerBlockState trial_state = current_state;
      if (plannerAppendGateRangeToState(out.ordered_primitives,
                                        gate_cursor,
                                        next_block_size,
                                        max_qubit_sets,
                                        trial_state)) {
        current_block_size += next_block_size;
        current_state = std::move(trial_state);
      } else {
        merged_block_sizes.push_back(current_block_size);
        current_block_size = next_block_size;
        current_state = PlannerBlockState{};
        if (!plannerAppendGateRangeToState(out.ordered_primitives,
                                           gate_cursor,
                                           current_block_size,
                                           max_qubit_sets,
                                           current_state)) {
          return false;
        }
      }
      gate_cursor += next_block_size;
    }
    merged_block_sizes.push_back(current_block_size);
    out.block_sizes = std::move(merged_block_sizes);
  }

  return out.ordered_primitives.size() == primitives.size();
}

inline bool buildSequentialGateFusionPlan(const std::vector<qc::GatePrimitive>& primitives,
                                          int row_nnz_limit,
                                          GateFusionPlan& out) {
  out.ordered_primitives.clear();
  out.block_sizes.clear();
  if (primitives.empty()) {
    return true;
  }

  const int max_qubit_sets = plannerMaxQubitSetsFromRowNNZLimit(row_nnz_limit);
  out.ordered_primitives.reserve(primitives.size());
  out.block_sizes.reserve(primitives.size());

  PlannerBlockState current_state;
  std::size_t current_block_size = 0;

  for (std::size_t idx = 0; idx < primitives.size(); ++idx) {
    const auto gate_qubits = plannerTouchedQubits(primitives[idx]);
    PlannerBlockState trial_state = current_state;
    if (plannerApplyGateToBlockState(primitives[idx],
                                     gate_qubits,
                                     max_qubit_sets,
                                     trial_state)) {
      current_state = std::move(trial_state);
      ++current_block_size;
      out.ordered_primitives.push_back(primitives[idx]);
      continue;
    }

    if (current_block_size == 0) {
      return false;
    }
    out.block_sizes.push_back(current_block_size);

    current_state = PlannerBlockState{};
    current_block_size = 0;
    if (!plannerApplyGateToBlockState(primitives[idx],
                                      gate_qubits,
                                      max_qubit_sets,
                                      current_state)) {
      return false;
    }
    current_block_size = 1;
    out.ordered_primitives.push_back(primitives[idx]);
  }

  if (current_block_size > 0) {
    out.block_sizes.push_back(current_block_size);
  }
  return out.ordered_primitives.size() == primitives.size();
}

}  // namespace bqsim_rt
