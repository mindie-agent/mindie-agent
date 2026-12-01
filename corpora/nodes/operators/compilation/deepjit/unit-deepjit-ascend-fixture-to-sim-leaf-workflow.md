---
schema: mindie-graded-unit/1
revision: 1
id: unit-deepjit-ascend-fixture-to-sim-leaf-workflow
tier: L3
category: workflow
domain_path: compilation/deepjit
evidence_strength: software_contract
title: DeepJIT fixture-to-Sim leaf workflow
conditions:
  op_family:
  - jit
  - elementwise
  soc:
  - Ascend950
  dtype:
  - float32
  - uint8
  - int32
  - int64
inherits_from:
- unit-deepjit-ascend-simd-simt-ub-staging-sop
provenance:
  source_type: source_audit
  source_locator: https://github.com/deepseek-ai/DeepJIT/blob/HEAD/tests/test_ascend_proj/main.cpp
  source_digest: sha256:b583b1425a8445e357dafc578d2cfb4997caf9f106b6d7b638e29ebd918d1531
triggers:
  error_signatures:
  - Cold JIT or drained time is mistaken for host enqueue
  keywords:
  - DeepJIT
  - LeafExecutionProgram
  - P15
  - STARS
---

# DeepJIT fixture-to-Sim leaf workflow

1. Pin source/cache identity, compiled symbol, target, launch options, owner and host ABI. Lower the SIMD add to an `elementwise_generic` vector leaf. For the raw copy, SIMT sequence, no-op, dynamic-UB and AICPU cases, use a fixture `LeafExecutionProgram` DAG with exact source stages and declared scopes. Run A3 SIMT denial and UB overflow guards before resource scheduling. **[ARCH-ESCALATION]** Production admission for an unsupported fixture semantics needs an approved typed leaf and owner descriptor.
2. Bind P01 and P05 to aligned address runs, P04 to the single output store, P07/P09 to emitted SIMD operations and casts, P11 to SIMT warp instructions, and P12 to observed barriers. Preserve `PIPE_ALL` causality where an exact service cell is missing. P06, P02, P03 and peer traffic are zero. Use P17 and P20 only for actual AICPU and host exchange boundaries. Unsupported AICPU service yields structural work and applicable bounds.
3. Put P15 on each physical launch, with the work already represented by first issue handled via launch eligibility. The A5 9.3.0 P15 host-submit proxy is 7.17625 µs p50, with a distinct 0.807052 µs STARS issue interval. Measure cold compile/load, fresh-process disk-hit load, retained-handle host enqueue and drained batch time independently. The source no-op fixture warms 100 calls and times 10,000 one-block calls plus final sync. Keep that drained throughput measurement separate from enqueue-only time or ACLGraph replay.
4. Compute the bound from the placed owner cuts, same admitted directional bus work and mandatory serial edges. For the 64 KiB copy use the serial local DMA floor from the SOP. Require `l_star_us <= duration_us` at the same boundary. Match `aclnnAdd` at 512 B read/256 B write and `aclnnInplaceCopy` at 65,536 B in each direction. Record source/compiler cost separately from identical warmed binary execution.

## Source references

- [DeepJIT `tests/test_ascend_proj/main.cpp`](https://github.com/deepseek-ai/DeepJIT/blob/HEAD/tests/test_ascend_proj/main.cpp) · SHA-256 `b583b1425a8445e357dafc578d2cfb4997caf9f106b6d7b638e29ebd918d1531`
- [DeepJIT `tests/test_ascend_proj/kernels/simd_vector_add.hpp`](https://github.com/deepseek-ai/DeepJIT/blob/HEAD/tests/test_ascend_proj/kernels/simd_vector_add.hpp) · SHA-256 `91e0144e4e52706a7416774c38c478d3d859ed11633a6c2497bcab6ad2820f5d`
- [DeepJIT `tests/test_ascend_proj/kernels/static_ubuf_round_trip.hpp`](https://github.com/deepseek-ai/DeepJIT/blob/HEAD/tests/test_ascend_proj/kernels/static_ubuf_round_trip.hpp) · SHA-256 `3dc738e7f2352265643be91a814f45acd0bd5593d273f03d27a42b02d6aa5b93`
