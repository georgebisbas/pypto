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

/**
 * @file materialize_async_sessions_pass.cpp
 * @brief Collapse redundant ``pld.system.make_session`` calls so one physical
 *        URMA session serves every submission that reuses the same engine and
 *        communication context.
 *
 * A session is keyed by ``(engine, comm_ctx)`` only — peer, direction, address
 * and size are not part of it, since a session is peer-independent and reused
 * across every submission issued on it (D5). Two ``make_session`` calls with
 * equal keys are reuse candidates: this pass keeps the first (the "anchor")
 * and redirects every use of a later, dominated duplicate's result onto it,
 * dropping the duplicate call where it can (inside a ``SeqStmts``).
 *
 * ## Scope of this first cut
 *
 * This pass performs **redundant-call elimination only** — it never moves a
 * ``make_session`` call's textual position. In particular, a call written
 * inside a loop body is *not* hoisted above the loop even when its key is
 * loop-invariant (the RFC permits that hoist; implementing it safely needs a
 * separate, more involved proof — see the design doc's §3.3 and §8 for what a
 * follow-up pass would need to show). A duplicate is eliminated only when an
 * anchor is found in the *exact* same straight-line region, or in a strictly
 * enclosing straight-line/branch/loop position that executes unconditionally
 * before it. Declining to merge is always correct — a kept duplicate just
 * means "two sessions where one would do" (RFC: "two sessions is correct,
 * just less optimal") — so this pass only ever removes work, never changes
 * behavior.
 *
 * ## Where an anchor's visibility ends: the ScopeStmt boundary
 *
 * ``make_session`` is registered ``set_no_duplicate()``: the pass must never
 * *clone* a construction into another lane's code. A ``ScopeStmt`` (InCore,
 * Cluster, RegScope, Graph, Hierarchy, Spmd, SplitAiv, Runtime, CommDomain)
 * can represent a region dispatched on a different physical lane than its
 * surroundings — confirmed for ``SplitAivScopeStmt`` (task-parallel dual-AIV
 * dispatch; erased by ``ExpandMixedKernel`` before this pass runs, so in
 * practice never seen here, but the risk is real for whichever scopes *do*
 * survive this far). This pass does not maintain a closed list of which
 * ``ScopeStmt`` kinds still carry that risk at pass ordinal #53-ish — treating
 * every one as an opaque reset (no anchor crosses in or out) is the one choice
 * that cannot over-merge regardless of which kinds are actually still alive
 * here. A ``SimtLaunchStmt`` needs no such handling: it launches a *separate*
 * ``Function``, and this pass already never merges across functions.
 *
 * ## Call vs Submit
 *
 * These ops can never themselves be a ``Submit`` target (``pl.submit``'s first
 * argument must be ``self.<method>``, enforced in the parser before anything
 * else runs; these are module-level ``Op`` references, never ``self.<name>``),
 * and a completion event can never reach ``Submit::deps_`` (``AsyncEventType``
 * and ``Scalar[TASK_ID]`` are distinct, unrelated types). Call-only analysis
 * below is therefore not an assumption — see ``pass-submit-awareness.md`` and
 * the design doc's §8.7 for the full trace.
 */

#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "pypto/ir/expr.h"
#include "pypto/ir/function.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/program.h"
#include "pypto/ir/stmt.h"
#include "pypto/ir/transforms/base/mutator.h"
#include "pypto/ir/transforms/pass_properties.h"
#include "pypto/ir/transforms/passes.h"
#include "pypto/ir/transforms/utils/mutable_copy.h"
#include "pypto/ir/transforms/utils/transform_utils.h"

namespace pypto {
namespace ir {
namespace pass {

namespace {

// Identifies which (engine, comm-ctx) pair a `pld.system.make_session` call
// constructs. Two calls with equal keys construct semantically interchangeable
// sessions: the key omits peer, direction, address and size entirely, since a
// session is peer-independent and reused across every submission on it.
struct SessionKey {
  int engine;
  const Var* comm_ctx;  // identity of the resolved comm-ctx Var; see ResolveCommCtx

  bool operator==(const SessionKey& other) const {
    return engine == other.engine && comm_ctx == other.comm_ctx;
  }
};

struct SessionKeyHash {
  size_t operator()(const SessionKey& k) const {
    return std::hash<int>()(k.engine) ^ (std::hash<const void*>()(k.comm_ctx) << 1);
  }
};

// comm_ctx is make_session's sole positional argument. Keyed by Var identity,
// not full alias resolution: two syntactically distinct Vars that happen to
// carry the same domain are kept as separate keys. That is a safe under-merge
// (declining to merge is always correct, see the file comment), so no
// dataflow analysis is needed to resolve aliases here.
const Var* ResolveCommCtx(const ExprPtr& comm_ctx_arg) {
  auto var = AsVarLike(comm_ctx_arg);
  return var.get();
}

// The call-and-defined-Var pair for an AssignStmt binding the result of a
// `pld.system.make_session` call. An EvalStmt form (session discarded) is not
// an anchor candidate and not a mergeable duplicate: with no result Var,
// nothing downstream can reference it either way, so there is nothing to
// redirect and nothing it could be a redundant copy of.
struct SessionCall {
  VarPtr result;
  CallPtr call;
};

std::optional<SessionCall> AsSessionCall(const StmtPtr& stmt) {
  auto assign = As<AssignStmt>(stmt);
  if (!assign) return std::nullopt;
  auto call = As<Call>(assign->value_);
  if (!call || !IsOp(call, "pld.system.make_session")) return std::nullopt;
  return SessionCall{assign->var_, call};
}

std::optional<SessionKey> KeyOf(const SessionCall& sc) {
  if (sc.call->args_.empty()) return std::nullopt;
  const auto* comm_ctx = ResolveCommCtx(sc.call->args_[0]);
  if (!comm_ctx) return std::nullopt;
  return SessionKey{sc.call->GetKwarg<int>("engine", -1), comm_ctx};
}

/**
 * @brief Per-function rewrite: collapses each later same-key
 *        `make_session` call into its dominating anchor.
 *
 * `anchors_` maps a key to the anchor Var chosen for the region currently
 * being visited. Two helpers scope its lifetime around a nested visit:
 *   - `WithIsolatedAnchors`: the nested region (an `if`/`for`/`while` body)
 *     sees every anchor already available, but anything it constructs itself
 *     is discarded when the helper returns — a branch arm or a loop body is
 *     not proven to execute, so a session it builds must not be assumed to
 *     exist afterward or in the sibling arm. An insertion log rolls back only
 *     anchors added in the nested region, avoiding a full map copy per branch.
 *   - `WithResetAnchors`: a `ScopeStmt` body sees no anchors at all and
 *     contributes none back — see the file comment on lane boundaries.
 *
 * `subst_` collects the rename a dropped duplicate's result Var needs. It is
 * applied once, after the whole function body has been visited, via
 * `transform_utils::Substitute` — so a later statement's Var-use visitation
 * does not need the final decision to already be in place while the pass is
 * still walking earlier statements.
 */
class SessionMaterializer : public IRMutator {
 public:
  explicit SessionMaterializer(std::unordered_map<const Var*, VarPtr>* subst) : subst_(subst) {}

 protected:
  StmtPtr VisitStmt_(const SeqStmtsPtr& op) override {
    std::vector<StmtPtr> out;
    out.reserve(op->stmts_.size());
    bool changed = false;
    for (const auto& child : op->stmts_) {
      if (auto sc = AsSessionCall(child)) {
        if (auto key = KeyOf(*sc)) {
          auto it = anchors_.find(*key);
          if (it != anchors_.end()) {
            (*subst_)[sc->result.get()] = it->second;  // dominated duplicate: drop, redirect
            changed = true;
            continue;
          }
          if (anchors_.emplace(*key, sc->result).second) added_keys_.push_back(*key);
        }
        out.push_back(child);
        continue;
      }
      auto visited = VisitStmt(child);
      if (visited.get() != child.get()) changed = true;
      out.push_back(std::move(visited));
    }
    if (!changed) return op;
    return SeqStmts::Flatten(std::move(out), op->span_);
  }

  // A bare session call not wrapped in a SeqStmts (e.g. the sole statement of
  // an if/for/function body): still eligible to be registered as an anchor,
  // or to have a later duplicate's result redirected onto it, but — unlike
  // the SeqStmts case above — this visitor cannot remove its own statement
  // from its parent, so a dominated duplicate found here is left in place
  // (its result now unused once redirected, which is correct, just not
  // optimal; see the file comment).
  StmtPtr VisitStmt_(const AssignStmtPtr& op) override {
    if (auto sc = AsSessionCall(op)) {
      if (auto key = KeyOf(*sc)) {
        auto it = anchors_.find(*key);
        if (it != anchors_.end()) {
          (*subst_)[sc->result.get()] = it->second;
        } else {
          if (anchors_.emplace(*key, sc->result).second) added_keys_.push_back(*key);
        }
      }
      return op;
    }
    return IRMutator::VisitStmt_(op);
  }

  // then/else are visited with independent copies of the current anchors —
  // each arm may reuse what already exists before the `if`, but an anchor
  // either arm constructs is confined to it (see WithIsolatedAnchors).
  StmtPtr VisitStmt_(const IfStmtPtr& op) override {
    auto new_then = WithIsolatedAnchors([&] { return VisitStmt(op->then_body_); });
    std::optional<StmtPtr> new_else = op->else_body_;
    if (op->else_body_.has_value()) {
      new_else = WithIsolatedAnchors([&] { return VisitStmt(*op->else_body_); });
    }
    const bool then_changed = new_then.get() != op->then_body_.get();
    const bool else_changed = op->else_body_.has_value() && new_else->get() != op->else_body_->get();
    if (!then_changed && !else_changed) return op;
    auto result = MutableCopy(op);
    result->then_body_ = std::move(new_then);
    result->else_body_ = std::move(new_else);
    return result;
  }

  StmtPtr VisitStmt_(const ForStmtPtr& op) override {
    return WithIsolatedAnchors([&] { return IRMutator::VisitStmt_(op); });
  }
  StmtPtr VisitStmt_(const WhileStmtPtr& op) override {
    return WithIsolatedAnchors([&] { return IRMutator::VisitStmt_(op); });
  }

  // Every ScopeStmt kind resets to no visible anchors — see the file comment.
  StmtPtr VisitStmt_(const InCoreScopeStmtPtr& op) override {
    return WithResetAnchors([&] { return IRMutator::VisitStmt_(op); });
  }
  StmtPtr VisitStmt_(const ClusterScopeStmtPtr& op) override {
    return WithResetAnchors([&] { return IRMutator::VisitStmt_(op); });
  }
  StmtPtr VisitStmt_(const RegScopeStmtPtr& op) override {
    return WithResetAnchors([&] { return IRMutator::VisitStmt_(op); });
  }
  StmtPtr VisitStmt_(const GraphScopeStmtPtr& op) override {
    return WithResetAnchors([&] { return IRMutator::VisitStmt_(op); });
  }
  StmtPtr VisitStmt_(const HierarchyScopeStmtPtr& op) override {
    return WithResetAnchors([&] { return IRMutator::VisitStmt_(op); });
  }
  StmtPtr VisitStmt_(const SpmdScopeStmtPtr& op) override {
    return WithResetAnchors([&] { return IRMutator::VisitStmt_(op); });
  }
  StmtPtr VisitStmt_(const SplitAivScopeStmtPtr& op) override {
    return WithResetAnchors([&] { return IRMutator::VisitStmt_(op); });
  }
  StmtPtr VisitStmt_(const RuntimeScopeStmtPtr& op) override {
    return WithResetAnchors([&] { return IRMutator::VisitStmt_(op); });
  }
  StmtPtr VisitStmt_(const CommDomainScopeStmtPtr& op) override {
    return WithResetAnchors([&] { return IRMutator::VisitStmt_(op); });
  }
  StmtPtr VisitStmt_(const SimtScopeStmtPtr& op) override {
    return WithResetAnchors([&] { return IRMutator::VisitStmt_(op); });
  }

 private:
  template <typename Fn>
  StmtPtr WithIsolatedAnchors(Fn&& fn) {
    const auto mark = added_keys_.size();
    auto result = fn();
    while (added_keys_.size() > mark) {
      anchors_.erase(added_keys_.back());
      added_keys_.pop_back();
    }
    return result;
  }

  template <typename Fn>
  StmtPtr WithResetAnchors(Fn&& fn) {
    auto saved = std::move(anchors_);
    auto saved_added_keys = std::move(added_keys_);
    anchors_.clear();
    added_keys_.clear();
    auto result = fn();
    anchors_ = std::move(saved);
    added_keys_ = std::move(saved_added_keys);
    return result;
  }

  std::unordered_map<SessionKey, VarPtr, SessionKeyHash> anchors_;
  std::vector<SessionKey> added_keys_;
  std::unordered_map<const Var*, VarPtr>* subst_;
};

}  // namespace

Pass MaterializeAsyncSessions() {
  auto pass_func = [](const ProgramPtr& program) -> ProgramPtr {
    auto result = MutableCopy(program);
    for (auto& [gvar, func] : result->functions_) {
      if (!func || !func->body_) continue;
      std::unordered_map<const Var*, VarPtr> subst;
      SessionMaterializer materializer(&subst);
      auto body = materializer.VisitStmt(func->body_);
      const bool body_changed = body.get() != func->body_.get();
      if (!body_changed && subst.empty()) continue;
      if (!subst.empty()) body = transform_utils::Substitute(body, subst);
      auto updated = MutableCopy(func);
      updated->body_ = std::move(body);
      func = updated;
    }
    return result;
  };
  return CreateProgramPass(pass_func, "MaterializeAsyncSessions", kMaterializeAsyncSessionsProperties);
}

}  // namespace pass
}  // namespace ir
}  // namespace pypto
