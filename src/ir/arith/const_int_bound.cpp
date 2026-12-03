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

/*
 * The arithmetic simplification module takes reference from:
 * - Apache TVM (https://github.com/apache/tvm), Apache License 2.0
 * - MLC-Python (https://github.com/mlc-ai/mlc-python), Apache License 2.0
 */

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <unordered_map>
#include <utility>
#include <vector>

#include "pypto/core/dtype.h"
#include "pypto/core/logging.h"
#include "pypto/ir/arith/analyzer.h"
#include "pypto/ir/arith/const_fold.h"
#include "pypto/ir/arith/int_operator.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/memref.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/scalar_expr.h"
#include "pypto/ir/transforms/base/functor.h"
#include "pypto/ir/type.h"

namespace pypto {
namespace ir {
namespace arith {

using Bound = ConstIntBound;

// ============================================================================
// Overflow-safe arithmetic for bound propagation
// ============================================================================

// Note: InfAwareAdd(kPosInf, kNegInf) returns kPosInf. This is an indeterminate
// case (+inf + -inf), but in practice valid bounds always have min <= max, so
// this path is not hit in normal operation. This matches TVM's behavior.
static int64_t InfAwareAdd(int64_t a, int64_t b) {
  if (a == Bound::kPosInf || b == Bound::kPosInf) return Bound::kPosInf;
  if (a == Bound::kNegInf || b == Bound::kNegInf) return Bound::kNegInf;
  if (AddWouldOverflow(a, b)) {
    return (b > 0) ? Bound::kPosInf : Bound::kNegInf;
  }
  return a + b;
}

static int64_t InfAwareMul(int64_t a, int64_t b) {
  if (a == 0 || b == 0) return 0;
  bool pos_result = (a > 0) == (b > 0);
  if (a == Bound::kPosInf || a == Bound::kNegInf || b == Bound::kPosInf || b == Bound::kNegInf) {
    return pos_result ? Bound::kPosInf : Bound::kNegInf;
  }
  if (MulWouldOverflow(a, b)) {
    return pos_result ? Bound::kPosInf : Bound::kNegInf;
  }
  return a * b;
}

static int64_t InfAwareNeg(int64_t a) {
  if (a == Bound::kPosInf) return Bound::kNegInf;
  if (a == Bound::kNegInf) return Bound::kPosInf;
  if (NegWouldOverflow(a)) return Bound::kPosInf;  // -INT64_MIN overflows
  return -a;
}

/// Overflow-safe exponentiation by squaring — O(log e).
static int64_t InfAwarePow(int64_t base, int64_t exp) {
  if (exp == 0) return 1;
  if (base == 0) return 0;
  if (base == 1) return 1;
  int64_t result = 1;
  int64_t b = base;
  int64_t e = exp;
  while (e > 0) {
    if (e & 1) {
      result = InfAwareMul(result, b);
      if (result == Bound::kPosInf || result == Bound::kNegInf) return result;
    }
    e >>= 1;
    if (e > 0) {
      b = InfAwareMul(b, b);
      if (b == Bound::kPosInf || b == Bound::kNegInf) {
        // Base overflowed; remaining result depends on remaining exponent parity
        return (result > 0) == (base > 0 || (exp & 1) == 0) ? Bound::kPosInf : Bound::kNegInf;
      }
    }
  }
  return result;
}

// ============================================================================
// Compound bound helpers
// ============================================================================

/// Return the "everything is possible" bound.
static Bound Everything() { return {Bound::kNegInf, Bound::kPosInf, true, true, true}; }

/// Value domain of an integer dtype. `INDEX` is the signed 64-bit domain.
struct DTypeDomain {
  bool valid;
  bool is_unsigned;
  unsigned bits;
  __int128 lo;
  __int128 hi;
};

static DTypeDomain DomainOf(DataType dtype) {
  constexpr __int128 kI64Min = std::numeric_limits<int64_t>::min();
  constexpr __int128 kI64Max = std::numeric_limits<int64_t>::max();
  if (dtype == DataType::INDEX) return {true, false, 64, kI64Min, kI64Max};
  if (!dtype.IsInt()) return {false, false, 0, 0, 0};
  const size_t bits = dtype.GetBit();
  if (bits == 0 || bits > 64) return {false, false, 0, 0, 0};
  if (dtype.IsUnsignedInt()) {
    const __int128 hi = (bits >= 64) ? static_cast<__int128>(std::numeric_limits<uint64_t>::max())
                                     : ((static_cast<__int128>(1) << bits) - 1);
    return {true, true, static_cast<unsigned>(bits), 0, hi};
  }
  if (bits >= 64) return {true, false, 64, kI64Min, kI64Max};
  const __int128 hi = (static_cast<__int128>(1) << (bits - 1)) - 1;
  return {true, false, static_cast<unsigned>(bits), -hi - 1, hi};
}

/// Top of the dtype's value set. If the dtype cannot be represented in int64
/// endpoints (UINT64), fall back to the untyped top.
static Bound FullDtype(DataType dtype) {
  const auto d = DomainOf(dtype);
  if (!d.valid || d.lo < std::numeric_limits<int64_t>::min() || d.hi > std::numeric_limits<int64_t>::max()) {
    return Everything();
  }
  return {static_cast<int64_t>(d.lo), static_cast<int64_t>(d.hi), false, false, true};
}

/// Project an exact mathematical interval onto the dtype's wrapping domain.
/// If the exact interval leaves the domain, the runtime may wrap, so the sound
/// result is the dtype's full range.
static Bound FromExact(__int128 lo, __int128 hi, DataType dtype, bool operands_may_wrap) {
  const auto d = DomainOf(dtype);
  if (!d.valid || lo > hi) return Everything();
  if (lo < d.lo || hi > d.hi) return FullDtype(dtype);
  if (lo < std::numeric_limits<int64_t>::min() || hi > std::numeric_limits<int64_t>::max()) {
    return FullDtype(dtype);
  }
  return {static_cast<int64_t>(lo), static_cast<int64_t>(hi), false, false, operands_may_wrap};
}

static bool AnyUnbounded(const Bound& b) { return b.min_unbounded || b.max_unbounded; }

static bool FiniteEndpoint(__int128 value, DataType dtype, int64_t& out) {
  const auto d = DomainOf(dtype);
  if (!d.valid || value < d.lo || value > d.hi) return false;
  if (value < std::numeric_limits<int64_t>::min() || value > std::numeric_limits<int64_t>::max()) {
    return false;
  }
  out = static_cast<int64_t>(value);
  return true;
}

/// Multiply a one-sided interval by a constant, preserving the one-sided
/// unbounded endpoint instead of collapsing to the full dtype range.
static Bound MulByConst(const Bound& b, int64_t c, DataType dtype) {
  if (c == 0) return {0, 0, false, false, false};
  const bool b_nonneg = !b.min_unbounded && b.min_value >= 0;
  const bool b_nonpos = !b.max_unbounded && b.max_value <= 0;
  if (!b_nonneg && !b_nonpos) return FullDtype(dtype);

  Bound r;
  r.may_wrap = b.may_wrap || AnyUnbounded(b);
  auto set_min = [&](bool inf, __int128 value) -> bool {
    if (inf) {
      r.min_unbounded = true;
      r.min_value = Bound::kNegInf;
      return true;
    }
    return FiniteEndpoint(value, dtype, r.min_value);
  };
  auto set_max = [&](bool inf, __int128 value) -> bool {
    if (inf) {
      r.max_unbounded = true;
      r.max_value = Bound::kPosInf;
      return true;
    }
    return FiniteEndpoint(value, dtype, r.max_value);
  };

  if (b_nonneg) {
    if (c > 0) {
      if (!set_min(false, static_cast<__int128>(b.min_value) * c)) return FullDtype(dtype);
      if (!b.max_unbounded && !set_max(false, static_cast<__int128>(b.max_value) * c)) {
        return FullDtype(dtype);
      }
      if (b.max_unbounded) set_max(true, 0);
    } else {
      if (!set_max(false, static_cast<__int128>(b.min_value) * c)) return FullDtype(dtype);
      if (!b.max_unbounded && !set_min(false, static_cast<__int128>(b.max_value) * c)) {
        return FullDtype(dtype);
      }
      if (b.max_unbounded) set_min(true, 0);
    }
  } else {
    if (c > 0) {
      if (!set_max(false, static_cast<__int128>(b.max_value) * c)) return FullDtype(dtype);
      if (!b.min_unbounded && !set_min(false, static_cast<__int128>(b.min_value) * c)) {
        return FullDtype(dtype);
      }
      if (b.min_unbounded) set_min(true, 0);
    } else {
      if (!set_min(false, static_cast<__int128>(b.max_value) * c)) return FullDtype(dtype);
      if (!b.min_unbounded && !set_max(false, static_cast<__int128>(b.min_value) * c)) {
        return FullDtype(dtype);
      }
      if (b.min_unbounded) set_max(true, 0);
    }
  }
  return r;
}

/// A finite interval is usable only if lowering preserves both its endpoints.
/// Unknown intervals carry no sign/range facts to invalidate. Reject empty
/// intervals as well instead of deriving signs from inconsistent endpoints.
static bool BoundPreservesDtype(const Bound& bound, const ExprPtr& operand, DataType dtype) {
  if (bound.min_value > bound.max_value) return false;
  if (bound.is_everything()) return true;
  const DataType operand_dtype = GetScalarDtype(operand);
  return detail::ConstIntFitsDtype(bound.min_value, operand_dtype) &&
         detail::ConstIntFitsDtype(bound.max_value, operand_dtype) &&
         detail::ConstIntFitsDtype(bound.min_value, dtype) &&
         detail::ConstIntFitsDtype(bound.max_value, dtype);
}

/// Floor-division bounds (positive divisor).
static Bound BoundFloorDivPositiveRHS(const Bound& a, const Bound& b) {
  // b is guaranteed > 0
  // floordiv(a, b) is non-decreasing in a.
  // For a >= 0: non-increasing in b.  For a < 0: non-decreasing in b.
  int64_t min_val =
      (a.min_value >= 0) ? floordiv(a.min_value, b.max_value) : floordiv(a.min_value, b.min_value);
  int64_t max_val =
      (a.max_value >= 0) ? floordiv(a.max_value, b.min_value) : floordiv(a.max_value, b.max_value);
  return {min_val, max_val};
}

/// Floor-division bounds (general).
static Bound BoundFloorDiv(const Bound& a, const Bound& b) {
  if (b.min_value > 0) {
    return BoundFloorDivPositiveRHS(a, b);
  }
  if (b.max_value < 0) {
    // Negative divisor: floordiv(a, -|b|) = floordiv(-a, |b|)
    Bound neg_a = {InfAwareNeg(a.max_value), InfAwareNeg(a.min_value)};
    Bound pos_b = {InfAwareNeg(b.max_value), InfAwareNeg(b.min_value)};
    return BoundFloorDivPositiveRHS(neg_a, pos_b);
  }
  // Divisor range includes zero — cannot bound.
  return Everything();
}

/// Floor-mod bounds (positive divisor).
static Bound BoundFloorMod(const Bound& a, const Bound& b) {
  if (b.min_value > 0) {
    if (a.is_non_negative()) {
      // 0 <= a % b <= min(a_max, b_max - 1)
      return {0, std::min(a.max_value, b.max_value - 1)};
    }
    // General: result in [0, b_max - 1] for floor mod with positive divisor
    // when a could be negative.
    // floormod always returns value in [0, b) for b > 0.
    return {0, b.max_value - 1};
  }
  return Everything();
}

// ============================================================================
// Implementation class — extends ExprFunctor<ConstIntBound>
// ============================================================================

class ConstIntBoundAnalyzer::Impl : public ExprFunctor<Bound> {
 public:
  explicit Impl(Analyzer* parent) : parent_(parent) {}

  void Bind(const VarPtr& var, const Bound& bound) { var_map_[var.get()] = bound; }

  void Unbind(const VarPtr& var) { var_map_.erase(var.get()); }

  std::function<void()> EnterConstraint(const ExprPtr& constraint);

  Bound VisitExpr(const ExprPtr& expr) override { return ExprFunctor<Bound>::VisitExpr(expr); }

 protected:
  // --- Leaf nodes ---

  Bound VisitExpr_(const ConstIntPtr& op) override {
    // Stored literals need not fit their dtype. Their raw value must not leak
    // a false sign through enclosing arithmetic or a widening Cast.
    if (!detail::ConstIntFitsDtype(op->value_, op->dtype())) return Everything();
    return {op->value_, op->value_, false, false, false};
  }

  Bound VisitExpr_(const ConstFloatPtr& op) override {
    double v = op->value_;
    if (std::isnan(v) || std::isinf(v)) return Everything();
    // Guard against finite values outside int64_t range (cast would be UB)
    constexpr auto kMax = static_cast<double>(Bound::kPosInf);
    constexpr auto kMin = static_cast<double>(Bound::kNegInf);
    double lo = std::floor(v);
    double hi = std::ceil(v);
    int64_t lo_i = (lo < kMin) ? Bound::kNegInf : static_cast<int64_t>(lo);
    int64_t hi_i = (hi > kMax) ? Bound::kPosInf : static_cast<int64_t>(hi);
    return {lo_i, hi_i};
  }

  Bound VisitExpr_(const ConstBoolPtr& op) override {
    int64_t v = op->value_ ? 1 : 0;
    return {v, v};
  }

  Bound VisitExpr_(const VarPtr& op) override {
    auto it = var_map_.find(op.get());
    if (it != var_map_.end()) return it->second;
    return DefaultBound();
  }

  Bound VisitExpr_(const IterArgPtr& op) override {
    // IterArg is a Var subclass — look up in var_map_
    auto it = var_map_.find(op.get());
    if (it != var_map_.end()) return it->second;
    return DefaultBound();
  }

  Bound VisitExpr_(const MemRefPtr& /*op*/) override { return Everything(); }
  Bound VisitExpr_(const WindowBufferPtr& /*op*/) override { return Everything(); }
  Bound VisitExpr_(const CallPtr& op) override { return BoundFromOpSemantics(op->op_); }
  Bound VisitExpr_(const SubmitPtr& /*op*/) override { return Everything(); }
  Bound VisitExpr_(const MakeTuplePtr& /*op*/) override { return Everything(); }
  Bound VisitExpr_(const TupleGetItemExprPtr& /*op*/) override { return Everything(); }

  // --- Binary arithmetic ---

  Bound VisitExpr_(const AddPtr& op) override {
    auto a = VisitExpr(op->left_);
    auto b = VisitExpr(op->right_);
    const DataType dtype = GetScalarDtype(op);
    Bound r;
    r.may_wrap = a.may_wrap || b.may_wrap || AnyUnbounded(a) || AnyUnbounded(b);
    if (a.min_unbounded || b.min_unbounded) {
      r.min_unbounded = true;
      r.min_value = Bound::kNegInf;
    } else if (!FiniteEndpoint(static_cast<__int128>(a.min_value) + b.min_value, dtype, r.min_value)) {
      return FullDtype(dtype);
    }
    if (a.max_unbounded || b.max_unbounded) {
      r.max_unbounded = true;
      r.max_value = Bound::kPosInf;
    } else if (!FiniteEndpoint(static_cast<__int128>(a.max_value) + b.max_value, dtype, r.max_value)) {
      return FullDtype(dtype);
    }
    return r;
  }

  Bound VisitExpr_(const SubPtr& op) override {
    auto a = VisitExpr(op->left_);
    auto b = VisitExpr(op->right_);
    const DataType dtype = GetScalarDtype(op);
    Bound r;
    r.may_wrap = a.may_wrap || b.may_wrap || AnyUnbounded(a) || AnyUnbounded(b);
    if (a.min_unbounded || b.max_unbounded) {
      r.min_unbounded = true;
      r.min_value = Bound::kNegInf;
    } else if (!FiniteEndpoint(static_cast<__int128>(a.min_value) - b.max_value, dtype, r.min_value)) {
      return FullDtype(dtype);
    }
    if (a.max_unbounded || b.min_unbounded) {
      r.max_unbounded = true;
      r.max_value = Bound::kPosInf;
    } else if (!FiniteEndpoint(static_cast<__int128>(a.max_value) - b.min_value, dtype, r.max_value)) {
      return FullDtype(dtype);
    }
    return r;
  }

  Bound VisitExpr_(const MulPtr& op) override {
    auto a = VisitExpr(op->left_);
    auto b = VisitExpr(op->right_);
    const DataType dtype = GetScalarDtype(op);
    if (a.is_const(0) || b.is_const(0)) return {0, 0, false, false, false};
    if (a.is_const(1)) return b;
    if (b.is_const(1)) return a;
    if (AnyUnbounded(a) || AnyUnbounded(b)) {
      if (a.is_const()) return MulByConst(b, a.min_value, dtype);
      if (b.is_const()) return MulByConst(a, b.min_value, dtype);
      return FullDtype(dtype);
    }
    const __int128 p0 = static_cast<__int128>(a.min_value) * b.min_value;
    const __int128 p1 = static_cast<__int128>(a.min_value) * b.max_value;
    const __int128 p2 = static_cast<__int128>(a.max_value) * b.min_value;
    const __int128 p3 = static_cast<__int128>(a.max_value) * b.max_value;
    return FromExact(std::min({p0, p1, p2, p3}), std::max({p0, p1, p2, p3}), dtype, a.may_wrap || b.may_wrap);
  }

  Bound VisitExpr_(const FloorDivPtr& op) override {
    const DataType dtype = GetScalarDtype(op);
    if (!detail::FloorDivModOperandsFitDtype(op->left_, op->right_, dtype)) return Everything();
    auto a = VisitExpr(op->left_);
    auto b = VisitExpr(op->right_);
    if (AnyUnbounded(a) || AnyUnbounded(b)) {
      // A positive constant divisor preserves each finite endpoint of a
      // one-sided dividend: [16,+inf) // 16 = [1,+inf). This keeps the proof
      // that a guarded launch count is positive.
      if (b.is_const() && b.min_value > 0) {
        Bound r;
        r.may_wrap = a.may_wrap || b.may_wrap;
        if (a.min_unbounded) {
          r.min_unbounded = true;
          r.min_value = Bound::kNegInf;
        } else if (!FiniteEndpoint(static_cast<__int128>(floordiv(a.min_value, b.min_value)), dtype,
                                   r.min_value)) {
          return FullDtype(dtype);
        }
        if (a.max_unbounded) {
          r.max_unbounded = true;
          r.max_value = Bound::kPosInf;
        } else if (!FiniteEndpoint(static_cast<__int128>(floordiv(a.max_value, b.min_value)), dtype,
                                   r.max_value)) {
          return FullDtype(dtype);
        }
        return r;
      }
      return FullDtype(dtype);
    }
    // A wide operand can wrap even when it is not a literal. Bounds computed
    // before that conversion cannot establish the result's sign.
    if (!BoundPreservesDtype(a, op->left_, dtype) || !BoundPreservesDtype(b, op->right_, dtype)) {
      return Everything();
    }
    Bound result = BoundFloorDiv(a, b);
    result.may_wrap = a.may_wrap || b.may_wrap;
    return result;
  }

  Bound VisitExpr_(const FloorModPtr& op) override {
    const DataType dtype = GetScalarDtype(op);
    if (!detail::FloorDivModOperandsFitDtype(op->left_, op->right_, dtype)) return Everything();
    auto a = VisitExpr(op->left_);
    auto b = VisitExpr(op->right_);
    // Floor mod by a positive constant stays in [0, b_max - 1] even when the
    // dividend is unbounded; do not widen it to the full dtype range.
    // Enclosing min/max/comparison rewrites also consume these bounds, so the
    // conservative literal policy must apply beyond direct constant folding.
    if (!BoundPreservesDtype(a, op->left_, dtype) || !BoundPreservesDtype(b, op->right_, dtype)) {
      return Everything();
    }
    Bound result = BoundFloorMod(a, b);
    result.may_wrap = a.may_wrap || b.may_wrap;
    return result;
  }

  Bound VisitExpr_(const FloatDivPtr& /*op*/) override { return Everything(); }

  Bound VisitExpr_(const MinPtr& op) override {
    auto a = VisitExpr(op->left_);
    auto b = VisitExpr(op->right_);
    Bound r;
    r.may_wrap = a.may_wrap || b.may_wrap;
    if (a.min_unbounded || b.min_unbounded) {
      r.min_unbounded = true;
      r.min_value = Bound::kNegInf;
    } else {
      r.min_value = std::min(a.min_value, b.min_value);
    }
    if (a.max_unbounded && b.max_unbounded) {
      r.max_unbounded = true;
      r.max_value = Bound::kPosInf;
    } else if (a.max_unbounded) {
      r.max_value = b.max_value;
    } else if (b.max_unbounded) {
      r.max_value = a.max_value;
    } else {
      r.max_value = std::min(a.max_value, b.max_value);
    }
    return r;
  }

  Bound VisitExpr_(const MaxPtr& op) override {
    auto a = VisitExpr(op->left_);
    auto b = VisitExpr(op->right_);
    Bound r;
    r.may_wrap = a.may_wrap || b.may_wrap;
    if (a.max_unbounded || b.max_unbounded) {
      r.max_unbounded = true;
      r.max_value = Bound::kPosInf;
    } else {
      r.max_value = std::max(a.max_value, b.max_value);
    }
    if (a.min_unbounded && b.min_unbounded) {
      r.min_unbounded = true;
      r.min_value = Bound::kNegInf;
    } else if (a.min_unbounded) {
      r.min_value = b.min_value;
    } else if (b.min_unbounded) {
      r.min_value = a.min_value;
    } else {
      r.min_value = std::max(a.min_value, b.min_value);
    }
    return r;
  }

  Bound VisitExpr_(const PowPtr& op) override {
    auto base = VisitExpr(op->left_);
    auto exp = VisitExpr(op->right_);
    const DataType dtype = GetScalarDtype(op);
    if (AnyUnbounded(base) || AnyUnbounded(exp)) return FullDtype(dtype);
    // Only handle constant non-negative exponent
    if (!exp.is_const() || exp.min_value < 0) return Everything();
    int64_t e = exp.min_value;
    if (e == 0) return {1, 1};
    if (e == 1) return base;
    if (base.is_non_negative()) {
      // O(log e) exponentiation by squaring for bound propagation
      return {InfAwarePow(base.min_value, e), InfAwarePow(base.max_value, e), false, false, true};
    }
    return Everything();
  }

  // --- Comparisons (always boolean result) ---

  Bound VisitExpr_(const EqPtr& /*op*/) override { return {0, 1}; }
  Bound VisitExpr_(const NePtr& /*op*/) override { return {0, 1}; }
  Bound VisitExpr_(const LtPtr& /*op*/) override { return {0, 1}; }
  Bound VisitExpr_(const LePtr& /*op*/) override { return {0, 1}; }
  Bound VisitExpr_(const GtPtr& /*op*/) override { return {0, 1}; }
  Bound VisitExpr_(const GePtr& /*op*/) override { return {0, 1}; }

  // --- Logical (boolean result) ---

  Bound VisitExpr_(const AndPtr& /*op*/) override { return {0, 1}; }
  Bound VisitExpr_(const OrPtr& /*op*/) override { return {0, 1}; }
  Bound VisitExpr_(const XorPtr& /*op*/) override { return {0, 1}; }

  // --- Bitwise (conservative) ---

  Bound VisitExpr_(const BitAndPtr& op) override {
    auto a = VisitExpr(op->left_);
    auto b = VisitExpr(op->right_);
    if (AnyUnbounded(a) || AnyUnbounded(b)) return FullDtype(GetScalarDtype(op));
    // If both non-negative, result is in [0, min(a_max, b_max)]
    if (a.is_non_negative() && b.is_non_negative()) {
      return {0, std::min(a.max_value, b.max_value), false, false, a.may_wrap || b.may_wrap};
    }
    return Everything();
  }

  Bound VisitExpr_(const BitOrPtr& op) override {
    auto a = VisitExpr(op->left_);
    auto b = VisitExpr(op->right_);
    if (AnyUnbounded(a) || AnyUnbounded(b)) return FullDtype(GetScalarDtype(op));
    if (a.is_non_negative() && b.is_non_negative()) {
      // Upper bound: next power-of-2 above max of both, minus 1
      // Conservative: use sum as loose upper bound
      return {std::max(a.min_value, b.min_value), InfAwareAdd(a.max_value, b.max_value), false, false, true};
    }
    return Everything();
  }

  Bound VisitExpr_(const BitXorPtr& /*op*/) override { return Everything(); }

  Bound VisitExpr_(const BitShiftLeftPtr& op) override {
    auto a = VisitExpr(op->left_);
    auto b = VisitExpr(op->right_);
    if (AnyUnbounded(a) || AnyUnbounded(b)) return FullDtype(GetScalarDtype(op));
    if (a.is_non_negative() && b.is_non_negative() && b.max_value < 63) {
      return {InfAwareMul(a.min_value, static_cast<int64_t>(1) << b.min_value),
              InfAwareMul(a.max_value, static_cast<int64_t>(1) << b.max_value), false, false, true};
    }
    return Everything();
  }

  Bound VisitExpr_(const BitShiftRightPtr& op) override {
    auto a = VisitExpr(op->left_);
    auto b = VisitExpr(op->right_);
    if (AnyUnbounded(a) || AnyUnbounded(b)) return FullDtype(GetScalarDtype(op));
    if (a.is_non_negative() && b.is_non_negative() && b.max_value < 63) {
      return {a.min_value >> b.max_value, a.max_value >> b.min_value, false, false, a.may_wrap || b.may_wrap};
    }
    return Everything();
  }

  // --- Unary ---

  Bound VisitExpr_(const NegPtr& op) override {
    auto a = VisitExpr(op->operand_);
    const DataType dtype = GetScalarDtype(op);
    // An unbounded interval contains INT64_MIN, whose negation wraps to itself.
    if (AnyUnbounded(a) || a.min_value <= std::numeric_limits<int64_t>::min()) {
      return FullDtype(dtype);
    }
    return FromExact(-static_cast<__int128>(a.max_value), -static_cast<__int128>(a.min_value), dtype,
                     a.may_wrap);
  }

  Bound VisitExpr_(const AbsPtr& op) override {
    auto a = VisitExpr(op->operand_);
    const DataType dtype = GetScalarDtype(op);
    // abs(INT64_MIN) wraps; an unbounded interval can contain it.
    if (AnyUnbounded(a) || a.min_value <= std::numeric_limits<int64_t>::min()) {
      return FullDtype(dtype);
    }
    if (a.min_value >= 0) return a;
    if (a.max_value <= 0) {
      return FromExact(-static_cast<__int128>(a.max_value), -static_cast<__int128>(a.min_value), dtype,
                       a.may_wrap);
    }
    const __int128 hi = std::max(-static_cast<__int128>(a.min_value), static_cast<__int128>(a.max_value));
    return FromExact(0, hi, dtype, a.may_wrap);
  }

  Bound VisitExpr_(const NotPtr& /*op*/) override { return {0, 1}; }
  Bound VisitExpr_(const BitNotPtr& /*op*/) override { return Everything(); }

  Bound VisitExpr_(const CastPtr& op) override {
    auto a = VisitExpr(op->operand_);
    // Narrowing casts wrap instead of clipping. If any source value can fall
    // outside the target range, retain its entire range: intersecting a positive
    // interval with INT8's range would hide the negative values produced by wrap.
    auto scalar_type = std::dynamic_pointer_cast<const ScalarType>(op->GetType());
    if (!scalar_type || !scalar_type->dtype_.IsInt()) return Everything();
    if (AnyUnbounded(a)) return FullDtype(scalar_type->dtype_);
    size_t bits = scalar_type->dtype_.GetBit();
    if (bits == 0 || bits >= 64) return a;  // Unknown or >= 64 bits: pass through
    int64_t type_min, type_max;
    if (scalar_type->dtype_.IsUnsignedInt()) {
      type_min = 0;
      type_max = (static_cast<int64_t>(1) << bits) - 1;
    } else {
      type_min = -(static_cast<int64_t>(1) << (bits - 1));
      type_max = (static_cast<int64_t>(1) << (bits - 1)) - 1;
    }
    if (a.min_value < type_min || a.max_value > type_max || a.min_value > a.max_value) {
      return {type_min, type_max, false, false, true};
    }
    return a;
  }

 private:
  /// The range a builtin's own semantics establish for its result.
  ///
  /// These are the hardware identity queries: which block / subblock this
  /// instance is, and how many there are. A block index is never negative and a
  /// block count is never zero -- facts about what the op returns, not about
  /// `INDEX`, which is signed and proves nothing (issue #2500). Keeping them
  /// here ties each range to the op that guarantees it, instead of to a dtype
  /// default that would also cover unrelated user scalars.
  ///
  /// Without this, a shard extent such as `min(max(rows - aiv_id * 8, 0), 8)`
  /// no longer folds to `max(rows - aiv_id * 8, 0)`, because an unbounded
  /// `aiv_id` lets `rows - aiv_id * 8` exceed the tile.
  static Bound BoundFromOpSemantics(const OpPtr& op) {
    if (!op) return Everything();
    if (IsOp(op, "tile.get_block_idx") || IsOp(op, "tile.get_subblock_idx") ||
        IsOp(op, "tensor.get_block_idx") || IsOp(op, "tensor.get_subblock_idx")) {
      return {0, Bound::kPosInf, false, true, false};
    }
    if (IsOp(op, "tile.get_block_num") || IsOp(op, "tensor.get_block_num")) {
      return {1, Bound::kPosInf, false, true, false};
    }
    return Everything();
  }

  /// The bound a Var carries when nothing has bound it.
  ///
  /// Always unbounded. No dtype implies a sign: `INDEX` is signed, and a Var of
  /// it -- a derived scalar or a caller-supplied parameter alike -- can be
  /// negative at runtime (issue #2500). A caller that knows better binds the
  /// variable; nothing is assumed on its behalf here.
  static Bound DefaultBound() { return {Bound::kNegInf, Bound::kPosInf, true, true, false}; }

  Analyzer* parent_;
  std::unordered_map<const Expr*, Bound> var_map_;
};

// ============================================================================
// EnterConstraint — parse comparison expressions to tighten variable bounds
// ============================================================================

std::function<void()> ConstIntBoundAnalyzer::Impl::EnterConstraint(const ExprPtr& constraint) {
  std::vector<std::pair<const Expr*, Bound>> recovery;

  // A strict comparison is recorded as the equivalent closed bound. Only integers
  // have a predecessor, so `x > c` is `x >= c + 1` for them and merely `x >= c` for
  // everything else: applying the unit step to a float variable records `f >= 2`
  // for `f > 1.0`, which excludes the legal value 1.5 and lets CanProve() fold a
  // nested `f >= 2.0` to always-true. The relaxed bound stays sound — a float
  // variable keeps contributing bounds, just without the strictness.
  auto IsIntegerScalar = [](const VarPtr& var) {
    auto scalar_type = As<ScalarType>(var->GetType());
    return scalar_type && scalar_type->dtype_.IsInt();
  };
  auto StrictBound = [&](const VarPtr& var, int64_t bound, int64_t unit) {
    return IsIntegerScalar(var) ? InfAwareAdd(bound, unit) : bound;
  };

  // Helper: try to tighten bound for a variable.
  auto TryTighten = [&](const VarPtr& var, const Bound& new_bound) {
    const Expr* var_ptr = var.get();
    auto it = var_map_.find(var_ptr);
    Bound old = (it != var_map_.end()) ? it->second : DefaultBound();
    recovery.emplace_back(var_ptr, old);
    Bound tightened;
    tightened.min_unbounded = old.min_unbounded && new_bound.min_unbounded;
    tightened.max_unbounded = old.max_unbounded && new_bound.max_unbounded;
    tightened.min_value =
        tightened.min_unbounded ? Bound::kNegInf : std::max(old.min_value, new_bound.min_value);
    tightened.max_value =
        tightened.max_unbounded ? Bound::kPosInf : std::min(old.max_value, new_bound.max_value);
    if (tightened.min_value > tightened.max_value) return;
    var_map_[var_ptr] = tightened;
  };

  // Try to parse simple comparisons: var >= const, var < const, etc.
  // Must use std::function for recursive calls (And case).
  std::function<void(const ExprPtr&)> TryParseConstraint = [&](const ExprPtr& expr) {
    // Ge: left >= right
    if (auto ge = As<Ge>(expr)) {
      if (auto var = As<Var>(ge->left_)) {
        auto rb = VisitExpr(ge->right_);
        if (rb.is_const()) TryTighten(var, {rb.min_value, Bound::kPosInf, false, true});
      } else if (auto var = As<Var>(ge->right_)) {
        auto lb = VisitExpr(ge->left_);
        if (lb.is_const()) TryTighten(var, {Bound::kNegInf, lb.max_value, true, false});
      }
      return;
    }
    // Gt: left > right
    if (auto gt = As<Gt>(expr)) {
      if (auto var = As<Var>(gt->left_)) {
        auto rb = VisitExpr(gt->right_);
        if (rb.is_const()) {
          const auto lower = StrictBound(var, rb.min_value, 1);
          if (lower != Bound::kPosInf) TryTighten(var, {lower, Bound::kPosInf, false, true});
        }
      } else if (auto var = As<Var>(gt->right_)) {
        auto lb = VisitExpr(gt->left_);
        if (lb.is_const()) {
          const auto upper = StrictBound(var, lb.max_value, -1);
          if (upper != Bound::kNegInf) TryTighten(var, {Bound::kNegInf, upper, true, false});
        }
      }
      return;
    }
    // Le: left <= right
    if (auto le = As<Le>(expr)) {
      if (auto var_l = As<Var>(le->left_)) {
        auto rb = VisitExpr(le->right_);
        if (rb.is_const()) TryTighten(var_l, {Bound::kNegInf, rb.max_value, true, false});
      } else if (auto var_r = As<Var>(le->right_)) {
        auto lb = VisitExpr(le->left_);
        if (lb.is_const()) TryTighten(var_r, {lb.min_value, Bound::kPosInf, false, true});
      }
      return;
    }
    // Lt: left < right
    if (auto lt = As<Lt>(expr)) {
      if (auto var = As<Var>(lt->left_)) {
        auto rb = VisitExpr(lt->right_);
        if (rb.is_const()) {
          const auto upper = StrictBound(var, rb.max_value, -1);
          if (upper != Bound::kNegInf) TryTighten(var, {Bound::kNegInf, upper, true, false});
        }
      } else if (auto var = As<Var>(lt->right_)) {
        auto lb = VisitExpr(lt->left_);
        if (lb.is_const()) {
          const auto lower = StrictBound(var, lb.min_value, 1);
          if (lower != Bound::kPosInf) TryTighten(var, {lower, Bound::kPosInf, false, true});
        }
      }
      return;
    }
    // Eq: left == right
    if (auto eq = As<Eq>(expr)) {
      if (auto var = As<Var>(eq->left_)) {
        auto rb = VisitExpr(eq->right_);
        if (rb.is_const()) TryTighten(var, rb);
      } else if (auto var = As<Var>(eq->right_)) {
        auto lb = VisitExpr(eq->left_);
        if (lb.is_const()) TryTighten(var, lb);
      }
      return;
    }
    // And: both constraints hold
    if (auto and_op = As<And>(expr)) {
      TryParseConstraint(and_op->left_);
      TryParseConstraint(and_op->right_);
    }
    // Note: Not(comparison) is handled by ConstraintContext, which normalizes
    // constraints via rewrite_simplify before dispatching to sub-analyzers.
    // E.g., Not(Lt(a,b)) is rewritten to Ge(a,b) before reaching this code.
  };

  TryParseConstraint(constraint);

  // Return recovery function — iterate in reverse so that when the same variable
  // was tightened multiple times (e.g., And(x >= 0, x < 8)), we restore the
  // original pre-scope bound, not the intermediate one.
  return [this, recovery = std::move(recovery)]() {
    for (auto it = recovery.rbegin(); it != recovery.rend(); ++it) {
      const auto& [ptr, bound] = *it;
      if (bound.is_everything()) {
        var_map_.erase(ptr);
      } else {
        var_map_[ptr] = bound;
      }
    }
  };
}

// ============================================================================
// ConstIntBoundAnalyzer — public interface delegation to Impl
// ============================================================================

ConstIntBoundAnalyzer::ConstIntBoundAnalyzer() : impl_(std::make_unique<Impl>(nullptr)) {}

ConstIntBoundAnalyzer::ConstIntBoundAnalyzer(Analyzer* parent) : impl_(std::make_unique<Impl>(parent)) {}

ConstIntBoundAnalyzer::~ConstIntBoundAnalyzer() = default;

ConstIntBoundAnalyzer::ConstIntBoundAnalyzer(ConstIntBoundAnalyzer&&) noexcept = default;
ConstIntBoundAnalyzer& ConstIntBoundAnalyzer::operator=(ConstIntBoundAnalyzer&&) noexcept = default;

Bound ConstIntBoundAnalyzer::operator()(const ExprPtr& expr) const { return impl_->VisitExpr(expr); }

bool ConstIntBoundAnalyzer::MayWrap(const ExprPtr& expr) const {
  const Bound bound = impl_->VisitExpr(expr);
  if (!DomainOf(GetScalarDtype(expr)).valid) return true;
  return bound.may_wrap;
}

void ConstIntBoundAnalyzer::Bind(const VarPtr& var, int64_t min_val, int64_t max_val_exclusive) {
  CHECK(max_val_exclusive > min_val) << "Bind requires max_val_exclusive > min_val, got [" << min_val << ", "
                                     << max_val_exclusive << ")";
  impl_->Bind(var, {min_val, max_val_exclusive - 1});
}

void ConstIntBoundAnalyzer::Update(const VarPtr& var, const Bound& bound) {
  CHECK(bound.min_value <= bound.max_value)
      << "Update requires min_value <= max_value, got [" << bound.min_value << ", " << bound.max_value << "]";
  impl_->Bind(var, bound);
}

void ConstIntBoundAnalyzer::Unbind(const VarPtr& var) { impl_->Unbind(var); }

std::function<void()> ConstIntBoundAnalyzer::EnterConstraint(const ExprPtr& constraint) {
  return impl_->EnterConstraint(constraint);
}

}  // namespace arith
}  // namespace ir
}  // namespace pypto
