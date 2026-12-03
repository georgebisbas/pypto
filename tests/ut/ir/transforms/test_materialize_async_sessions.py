# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# ruff: noqa: F722, F821

"""Tests for safe, same-region ``make_session`` reuse."""

import pypto.language as pl
import pypto.language.distributed as pld
import pytest
from pypto.pypto_core import ir, passes


def test_reuses_same_context_session_in_a_straight_line_region():
    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(self, window: pld.DistributedTensor[[16], pl.FP32]):
            ctx = pld.system.get_comm_ctx(window)
            _first = pld.system.make_session(ctx)
            _second = pld.system.make_session(ctx)

    @pl.program
    class Expected:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(self, window: pld.DistributedTensor[[16], pl.FP32]):
            ctx = pld.system.get_comm_ctx(window)
            _first = pld.system.make_session(ctx)

    after = passes.materialize_async_sessions()(passes.convert_to_ssa()(Before))
    ir.assert_structural_equal(after, Expected)
    # A second run is a no-op, including the pass's produced-property plumbing.
    ir.assert_structural_equal(passes.materialize_async_sessions()(after), after)


def test_does_not_merge_sessions_from_different_context_vars():
    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(
            self,
            left: pld.DistributedTensor[[16], pl.FP32],
            right: pld.DistributedTensor[[16], pl.FP32],
        ):
            left_ctx = pld.system.get_comm_ctx(left)
            right_ctx = pld.system.get_comm_ctx(right)
            _first = pld.system.make_session(left_ctx)
            _second = pld.system.make_session(right_ctx)

    after = passes.materialize_async_sessions()(passes.convert_to_ssa()(Before))
    # The two contexts are distinct SSA values, so both constructions remain.
    text = str(after)
    assert text.count("pld.system.make_session") == 2


def test_branch_local_session_does_not_escape_to_sibling_or_after_branch():
    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(self, window: pld.DistributedTensor[[16], pl.FP32], flag: pl.Scalar[pl.BOOL]):
            ctx = pld.system.get_comm_ctx(window)
            if flag:
                _first = pld.system.make_session(ctx)
            else:
                _second = pld.system.make_session(ctx)
            _third = pld.system.make_session(ctx)

    after = passes.materialize_async_sessions()(passes.convert_to_ssa()(Before))
    assert str(after).count("pld.system.make_session") == 3


def test_outer_session_is_reused_inside_branch_and_loop():
    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(
            self,
            window: pld.DistributedTensor[[16], pl.FP32],
            flag: pl.Scalar[pl.BOOL],
        ):
            ctx = pld.system.get_comm_ctx(window)
            _outer = pld.system.make_session(ctx)
            if flag:
                _branch_marker = flag
                _branch = pld.system.make_session(ctx)
            for _iteration in pl.range(2):
                _loop_marker = _iteration
                _loop = pld.system.make_session(ctx)

    after = passes.materialize_async_sessions()(passes.convert_to_ssa()(Before))
    assert str(after).count("pld.system.make_session") == 1


def test_sessions_are_not_reused_across_reg_scope_boundaries():
    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(self, window: pld.DistributedTensor[[16], pl.FP32]):
            ctx = pld.system.get_comm_ctx(window)
            _outer = pld.system.make_session(ctx)
            with pl.reg_scope():
                _inner_first = pld.system.make_session(ctx)
                _inner_second = pld.system.make_session(ctx)
            _after = pld.system.make_session(ctx)

    after = passes.materialize_async_sessions()(passes.convert_to_ssa()(Before))
    # The scope-local pair can share one anchor, but it cannot share the outer
    # session or export its own anchor to the following statement.
    assert str(after).count("pld.system.make_session") == 2


def test_bare_branch_duplicate_keeps_its_statement():
    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(
            self,
            window: pld.DistributedTensor[[16], pl.FP32],
            flag: pl.Scalar[pl.BOOL],
        ):
            ctx = pld.system.get_comm_ctx(window)
            _outer = pld.system.make_session(ctx)
            if flag:
                _branch = pld.system.make_session(ctx)

    after = passes.materialize_async_sessions()(passes.convert_to_ssa()(Before))
    # A bare AssignStmt has no SeqStmts parent from which the pass can remove it.
    assert str(after).count("pld.system.make_session") == 2


def test_unresolved_context_expression_is_not_merged():
    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(self, window: pld.DistributedTensor[[16], pl.FP32]):
            _first = pld.system.make_session(pld.system.get_comm_ctx(window))
            _second = pld.system.make_session(pld.system.get_comm_ctx(window))

    after = passes.materialize_async_sessions()(passes.convert_to_ssa()(Before))
    assert str(after).count("pld.system.make_session") == 2


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
