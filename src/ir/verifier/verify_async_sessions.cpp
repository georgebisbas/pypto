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

#include <memory>
#include <string>
#include <unordered_set>
#include <vector>

#include "pypto/ir/expr.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/program.h"
#include "pypto/ir/stmt.h"
#include "pypto/ir/transforms/base/visitor.h"
#include "pypto/ir/verifier/verifier.h"

namespace pypto {
namespace ir {
namespace {

// Session-operand position for each op that consumes a pld.system.make_session result. The GET
// completion ops take the session as an optional second positional argument (args[1]), present
// only for an explicit-session tile transfer; see async_session.cpp's CheckCompletionOperands.
struct SessionConsumer {
  const char* op_name;
  size_t session_arg_index;
};

constexpr SessionConsumer kSessionConsumers[] = {
    {"pld.tile.put_async", 3},
    {"pld.tile.get_async", 3},
    {"pld.system.wait_event", 1},
    {"pld.system.defer_wait_event", 1},
};

/// Core (first-cut) check: every session-typed operand of a tile-level async transfer or event
/// completion op must resolve, by Var identity, to a `pld.system.make_session` result defined
/// earlier in the same function. Deeper checks — per-session event matching, lane-duplication
/// across ScopeStmt boundaries — are deferred (see materialize_async_sessions_pass.cpp's file
/// comment for the same staged-scope reasoning).
///
/// `known_sessions_` only grows as the function body is visited in textual order, so a session
/// built after a consumer that needs it is correctly rejected rather than silently accepted; it
/// does not attempt to prove dominance across branches (UseAfterDef already checks general
/// def-before-use independently of this property).
class AsyncSessionsChecker : public IRVisitor {
 public:
  AsyncSessionsChecker(std::vector<Diagnostic>& diagnostics, const std::string& func_name)
      : diagnostics_(diagnostics), func_name_(func_name) {}

  void VisitStmt_(const AssignStmtPtr& op) override {
    if (auto call = As<Call>(op->value_); call && IsOp(call, "pld.system.make_session") && op->var_) {
      known_sessions_.insert(op->var_.get());
    }
    IRVisitor::VisitStmt_(op);
  }

  void VisitExpr_(const CallPtr& op) override {
    for (const auto& consumer : kSessionConsumers) {
      if (!IsOp(op, consumer.op_name) || op->args_.size() <= consumer.session_arg_index) continue;
      const auto& session_arg = op->args_[consumer.session_arg_index];
      if (!session_arg) continue;  // optional session arg omitted (implicit tensor-level completion)
      auto var = AsVarLike(session_arg);
      if (!var || known_sessions_.count(var.get()) == 0) {
        diagnostics_.emplace_back(DiagnosticSeverity::Error, "AsyncSessionsMaterialized", 0,
                                  std::string("'") + consumer.op_name + "' in function '" + func_name_ +
                                      "' takes a session operand that does not resolve to a "
                                      "pld.system.make_session result defined earlier in this function",
                                  op->span_);
      }
    }
    IRVisitor::VisitExpr_(op);
  }

 private:
  std::vector<Diagnostic>& diagnostics_;
  const std::string& func_name_;
  std::unordered_set<const Var*> known_sessions_;
};

class AsyncSessionsMaterializedPropertyVerifier : public PropertyVerifier {
 public:
  [[nodiscard]] std::string GetName() const override { return "AsyncSessionsMaterialized"; }

  void Verify(const ProgramPtr& program, std::vector<Diagnostic>& diagnostics) override {
    if (!program) return;
    for (const auto& [gv, func] : program->functions_) {
      if (!func || !func->body_) continue;
      AsyncSessionsChecker checker(diagnostics, func->name_);
      checker.VisitStmt(func->body_);
    }
  }
};

}  // namespace

PropertyVerifierPtr CreateAsyncSessionsMaterializedPropertyVerifier() {
  return std::make_shared<AsyncSessionsMaterializedPropertyVerifier>();
}

}  // namespace ir
}  // namespace pypto
