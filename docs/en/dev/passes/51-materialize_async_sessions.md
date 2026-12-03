# MaterializeAsyncSessions Pass

`MaterializeAsyncSessions` removes redundant `pld.system.make_session` constructions after communication domains have been materialized. It keys candidates by `(engine, CommCtx SSA Var)` and redirects uses of later duplicates to the earliest dominating session in the current straight-line region.

## Contract and limits

- The session is peer-independent; peer, direction, endpoint, and transfer size are not part of the key.
- The pass operates per function and never merges sessions across functions.
- An existing session can be reused inside an `if` arm or loop body when it was constructed before that region. A session created only inside a branch or loop is not exported to sibling or following code.
- Construction sites are never moved. In particular, a loop-local construction is not hoisted.
- Scope boundaries reset the available anchors. This includes `ScopeStmt` subclasses and SIMT scopes, preventing reuse across regions that may execute on distinct lanes.
- Calls whose context is not a resolved `Var` are left untouched; this conservative under-merge avoids treating unrelated expressions as one context.

The pass removes calls only. It does not clone or create a session, preserving `make_session`'s `set_no_duplicate()` lane semantics. An unbound `EvalStmt` has no result that later operations can reference and is not a reuse candidate.

## Pipeline position

Runs immediately after [`MaterializeCommDomainScopes`](50-materialize_comm_domain_scopes.md) and before [`LowerHostTensorCollectives`](52-lower_host_tensor_collectives.md). At this point the domain and engine are known, and the host dispatch structure that needs the session identity is still present.

The produced `AsyncSessionsMaterialized` property checks that explicit session operands on async transfers and event completions refer to an earlier `make_session` result in the same function. It is a first-cut structural check; event-to-session matching and deeper path-sensitive dominance remain covered by `AsyncHandleProvenance` and follow-up verifier work.

## Source

- Pass: [src/ir/transforms/materialize_async_sessions_pass.cpp](../../../../src/ir/transforms/materialize_async_sessions_pass.cpp)
- Verifier: [src/ir/verifier/verify_async_sessions.cpp](../../../../src/ir/verifier/verify_async_sessions.cpp)
- Tests: [tests/ut/ir/transforms/test_materialize_async_sessions.py](../../../../tests/ut/ir/transforms/test_materialize_async_sessions.py)
