# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Tests for the AsyncSessionsMaterialized property verifier."""

import pypto.language as pl
import pypto.language.distributed as pld
import pytest
from pypto.pypto_core import passes


def _verify(program):
    properties = passes.IRPropertySet()
    properties.insert(passes.IRProperty.AsyncSessionsMaterialized)
    return passes.PropertyVerifierRegistry.verify(properties, passes.convert_to_ssa()(program))


def test_accepts_async_transfer_using_a_previously_defined_session():
    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(
            self,
            dst: pld.DistributedTensor[[16], pl.FP32],
            src: pl.Tensor[[16], pl.FP32],
        ):
            ctx = pld.system.get_comm_ctx(dst)
            session = pld.system.make_session(ctx)
            _after, _event = pld.tile.put_async(dst, 0, src, session)

    assert _verify(Before) == []


def test_rejects_async_transfer_using_a_session_parameter():
    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(
            self,
            dst: pld.DistributedTensor[[16], pl.FP32],
            src: pl.Tensor[[16], pl.FP32],
            session: pl.AsyncSession,
        ):
            _after, _event = pld.tile.put_async(dst, 0, src, session)

    diagnostics = _verify(Before)
    assert len(diagnostics) == 1
    assert diagnostics[0].rule_name == "AsyncSessionsMaterialized"
    assert "pld.tile.put_async" in diagnostics[0].message


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
