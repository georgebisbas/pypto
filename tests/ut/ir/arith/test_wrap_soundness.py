# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Wrapping-oracle checks for ConstIntBound (#3128).

The analyzer is a may-analysis: every runtime value of an expression must lie
inside its bound. These tests evaluate expressions under two's-complement wrap
and check that invariant, including the INT64 edges that the issue reports.
"""

import pytest
from pypto import DataType, ir
from pypto.arith import Analyzer, ConstIntBound, ConstIntBoundAnalyzer

S = ir.Span.unknown()
INT8 = DataType.INT8
INDEX = DataType.INDEX
I64_MIN = -(2**63)
I64_MAX = 2**63 - 1


def wrap(value: int, bits: int) -> int:
    mod = 1 << bits
    value &= mod - 1
    return value - mod if value >= (mod >> 1) else value


def var(name: str, dtype: DataType) -> ir.Var:
    return ir.Var(name, ir.ScalarType(dtype), S)


def ci(value: int, dtype: DataType) -> ir.ConstInt:
    return ir.ConstInt(value, dtype, S)


def int8_exprs(x: ir.Var):
    return {
        "add": (ir.Add(x, ci(1, INT8), INT8, S), lambda v: v + 1),
        "sub": (ir.Sub(x, ci(3, INT8), INT8, S), lambda v: v - 3),
        "mul": (ir.Mul(x, ci(127, INT8), INT8, S), lambda v: v * 127),
        "neg": (ir.Neg(x, INT8, S), lambda v: -v),
        "abs": (ir.Abs(x, INT8, S), lambda v: abs(v)),
    }


@pytest.mark.parametrize("name", ["add", "sub", "mul", "neg", "abs"])
def test_int8_bound_contains_wrapped_values(name: str):
    x = var("x", INT8)
    expr, eval_ = int8_exprs(x)[name]
    analyzer = ConstIntBoundAnalyzer()
    analyzer.bind(x, -128, 128)
    bound = analyzer(expr)
    for value in range(-128, 128):
        got = wrap(eval_(value), 8)
        assert bound.min_value <= got <= bound.max_value, (name, value, got, bound)


def test_index_edges_contain_wrapped_values():
    exprs = {
        "add1": (lambda x: ir.Add(x, ci(1, INDEX), INDEX, S), lambda v: v + 1),
        "neg": (lambda x: ir.Neg(x, INDEX, S), lambda v: -v),
        "mulc": (
            lambda x: ir.Mul(x, ci(4611686018427387903, INDEX), INDEX, S),
            lambda v: v * 4611686018427387903,
        ),
    }
    for name, (mk, eval_) in exprs.items():
        for lo, hi in ((I64_MIN, I64_MIN + 3), (I64_MAX - 3, I64_MAX)):
            x = var("x", INDEX)
            analyzer = ConstIntBoundAnalyzer()
            analyzer.update(x, ConstIntBound(lo, hi))
            bound = analyzer(mk(x))
            for value in range(lo, hi + 1):
                got = wrap(eval_(value), 64)
                assert bound.min_value <= got <= bound.max_value, (name, value, got, bound)


@pytest.mark.parametrize(
    "mk,eval_",
    [
        (
            lambda x: ir.Lt(ir.Neg(x, INT8, S), ci(0, INT8), DataType.BOOL, S),
            lambda v: wrap(-v, 8) < 0,
        ),
        (
            lambda x: ir.Lt(ci(0, INT8), ir.Mul(x, ci(127, INT8), INT8, S), DataType.BOOL, S),
            lambda v: 0 < wrap(v * 127, 8),
        ),
    ],
)
def test_proofs_are_sound_for_int8(mk, eval_):
    x = var("x", INT8)
    analyzer = Analyzer()
    analyzer.bind(x, -128, 128)
    proved = analyzer.can_prove(mk(x))
    truth = all(eval_(value) for value in range(-128, 128))
    if proved:
        assert truth
