# MaterializeAsyncSessions Pass

`MaterializeAsyncSessions` 在通信域物化后删除冗余的 `pld.system.make_session` 构造。它按 `(engine, CommCtx SSA Var)` 为候选项建立 key，并将后续重复 session 的所有使用改为最早且支配该调用的 session。

## 契约与边界

- Session 与 peer 无关；peer、方向、端点和传输大小均不属于 key。
- Pass 按函数处理，不会跨函数合并 session。
- 在 `if` 分支或循环体内，可以复用该区域之前构造的 session。仅在某个分支或循环内构造的 session 不会传播到兄弟分支或后续代码。
- 不移动构造位置，尤其不会把循环体内的构造外提。
- 进入 scope 边界时会清除可见 anchor。该规则涵盖 `ScopeStmt` 子类和 SIMT scope，避免跨可能运行在不同 lane 的区域复用。
- 如果上下文未解析为 `Var`，则保留原调用；保守地少做合并，避免把无关表达式误认为相同上下文。

Pass 只删除调用，不会复制或新建 session，从而保留 `make_session` 的 `set_no_duplicate()` lane 语义。未绑定结果的 `EvalStmt` 没有可被后续操作引用的结果，不参与复用。

## 流水线位置

紧跟 [`MaterializeCommDomainScopes`](50-materialize_comm_domain_scopes.md)，并在 [`LowerHostTensorCollectives`](52-lower_host_tensor_collectives.md) 之前运行。此时通信域和 engine 已确定，而需要保留 session 身份的 host dispatch 结构尚未被降低。

Pass 产生的 `AsyncSessionsMaterialized` 属性会检查异步传输和事件完成操作中的显式 session 参数，确认其在同一函数中引用更早的 `make_session` 结果。这是第一阶段的结构检查；event 与 session 的匹配及更深入的路径敏感支配检查由 `AsyncHandleProvenance` 和后续 verifier 工作负责。

## 源码

- Pass：[src/ir/transforms/materialize_async_sessions_pass.cpp](../../../../src/ir/transforms/materialize_async_sessions_pass.cpp)
- Verifier：[src/ir/verifier/verify_async_sessions.cpp](../../../../src/ir/verifier/verify_async_sessions.cpp)
- 测试：[tests/ut/ir/transforms/test_materialize_async_sessions.py](../../../../tests/ut/ir/transforms/test_materialize_async_sessions.py)
