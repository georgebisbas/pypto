/*
 * Copyright (c) PyPTO Contributors.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * -----------------------------------------------------------------------------------------------------------
 */

#ifndef PYPTO_IR_TRANSFORMS_UTILS_LIFETIME_ANALYSIS_H_
#define PYPTO_IR_TRANSFORMS_UTILS_LIFETIME_ANALYSIS_H_

#include <cstddef>
#include <cstdint>
#include <map>
#include <set>
#include <utility>
#include <vector>

#include "pypto/ir/expr.h"
#include "pypto/ir/function.h"
#include "pypto/ir/memory_space.h"
#include "pypto/ir/stmt.h"

namespace pypto {
namespace ir {

/**
 * @brief Conservative lifetime of one physical allocation identity.
 *
 * Views and mandatory aliases that share one base MemRef are represented by a
 * single interval. Opportunistic reuse between different intervals remains a
 * placement decision.
 */
struct LifetimeInterval {
  VarPtr variable;
  int def_point;
  int last_use_point;
  MemorySpace memory_space;
  uint64_t size;
};

/// Members of each shared MemRef in definition order. The first member
/// represents the whole allocation. Singletons need no index entry.
class AllocationSharingGroups {
 public:
  AllocationSharingGroups() = default;
  /// Supply lists grouped by MemRef base. Each variable may belong to only one retained list.
  explicit AllocationSharingGroups(std::vector<std::vector<VarPtr>> groups);

  /// Borrow this owner's list, or nullptr for an unshared variable. Look up again after moving
  /// or replacing the owner. A temporary owner would destroy the list at the end of the expression.
  [[nodiscard]] const std::vector<VarPtr>* FindMembers(const VarPtr& var) const& {
    const auto it = group_ids_.find(var.get());
    return it == group_ids_.end() ? nullptr : &groups_[it->second];
  }

  const std::vector<VarPtr>* FindMembers(const VarPtr&) const&& = delete;

  /// Borrow the first member from the group or, for an unshared variable, from the caller's VarPtr.
  [[nodiscard]] const Var* RepresentativeOrSelf(const VarPtr& var) const& {
    const auto* members = FindMembers(var);
    return members ? members->front().get() : var.get();
  }
  const Var* RepresentativeOrSelf(const VarPtr&) const&& = delete;
  const Var* RepresentativeOrSelf(const VarPtr&&) const& = delete;

 private:
  // The lists own the variables. Numeric IDs keep copies and moves independent of vector addresses.
  std::vector<std::vector<VarPtr>> groups_;
  std::map<const Var*, size_t> group_ids_;
};

/**
 * @brief Shared result of allocation-lifetime analysis.
 */
struct LifetimeAnalysisResult {
  std::vector<LifetimeInterval> lifetimes;
  AllocationSharingGroups var_sharing_groups;
  std::map<const Var*, std::set<int>> phi_family_ids;
  std::map<const Var*, std::pair<int, int>> var_liveness;
  std::map<const Var*, std::vector<std::pair<int32_t, int32_t>>> pipeline_membership;
  std::set<const Var*> pipeline_load_tiles;
  // Sharing-group representatives with a dynamic-offset member that PTO cannot
  // reconstruct from the view op's operands. Any memory space containing one
  // must keep the legacy whole-buffer layout: subdividing other groups could
  // otherwise make an unsafe program reach codegen instead of overflowing.
  std::set<const Var*> subrange_unsafe_groups;
};

/**
 * @brief Analyze conservative allocation lifetimes and alias families.
 */
[[nodiscard]] LifetimeAnalysisResult AnalyzeAllocationLifetimes(const StmtPtr& func_body);

/**
 * @brief Analyze allocation lifetimes, including on-chip Tile parameters.
 *
 * Function parameters are live on entry and have no defining AssignStmt in the
 * body. Function-wide allocation planners must use this overload so those
 * allocation identities participate in placement and writeback.
 */
[[nodiscard]] LifetimeAnalysisResult AnalyzeAllocationLifetimes(const FunctionPtr& func);

}  // namespace ir
}  // namespace pypto

#endif  // PYPTO_IR_TRANSFORMS_UTILS_LIFETIME_ANALYSIS_H_
