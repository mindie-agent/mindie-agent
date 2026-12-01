---
schema: mindie-graded-unit/1
revision: 1
id: unit-deepjit-ascend-ub-slot-depth-and-jit-specialization-mutator
tier: L4
category: mutator
domain_path: compilation/deepjit
evidence_strength: hypothesis
title: DeepJIT UB slot depth and specialization mutator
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
- unit-deepjit-ascend-fixture-to-sim-leaf-workflow
provenance:
  source_type: ablation_design
  source_locator: https://github.com/deepseek-ai/DeepJIT/blob/HEAD/include/deep_jit/runtime/runtime.hpp
  source_digest: sha256:7529fadd56d1b6955c20d2be4c846c54b40ef9850116a48dca1273dc236eae71
  experiment_status: not_run_source_only
triggers:
  error_signatures:
  - A JIT speedup mixes different launch or drain boundaries
  keywords:
  - DeepJIT
  - UB slots
  - extra signature
  - warm enqueue
---

# DeepJIT UB slot depth and specialization mutator

For a multi-tile derivative of the add fixture, sweep `D=1,2,3` with identical tile width, owner assignment, arithmetic and output. At 64 FP32 elements, payload staging costs `768*D` B before overhead. Require `fixed_UB+D*aligned_slot_UB<=usable_UB` and enough hardware events. Gate each load with the matching slot's last reader, including the MTE3 store when it still reads that backing. Capture fill, steady overlap and drain. The one-tile fixture is a negative control for pipeline throughput gains. Reject any byte discrepancy, alias race, event leak, or flat/slower paired drained P50.

In a separate pair, promote an eligible compile-time constant to a runtime scalar with the same operation. Record change in cache key cardinality over the same call sequence, binary/packet layout, and emitted scalar/vector instructions. Preserving shape and tile geometry isolates specialization overhead. Test both INT32 and INT64 echo widths, include invalidated tracked dependencies, and keep pointer/stream semantics. Falsify compile savings if the number of artifacts or cold compile time fails to shrink in the paired sequence. Falsify parity if scalar argument packing or numerical outputs differ.

Report cold compile/load, disk-hit load, warm enqueue-only and drained P50/P95 under identical device, stream and preallocation. Require Law 1 on scheduled body events. Do not attribute a host enqueue improvement to device execution. The alternatives have source-only status.

## Source references

- [DeepJIT `include/deep_jit/runtime/runtime.hpp`](https://github.com/deepseek-ai/DeepJIT/blob/HEAD/include/deep_jit/runtime/runtime.hpp) · SHA-256 `7529fadd56d1b6955c20d2be4c846c54b40ef9850116a48dca1273dc236eae71`
- [DeepJIT `tests/test_ascend_proj/main.cpp`](https://github.com/deepseek-ai/DeepJIT/blob/HEAD/tests/test_ascend_proj/main.cpp) · SHA-256 `b583b1425a8445e357dafc578d2cfb4997caf9f106b6d7b638e29ebd918d1531`
- [DeepJIT `tests/test_ascend_proj/kernels/macro_selected_argument.hpp`](https://github.com/deepseek-ai/DeepJIT/blob/HEAD/tests/test_ascend_proj/kernels/macro_selected_argument.hpp) · SHA-256 `6e60fe9073e80d60d2b397b6b3388d07d6995f7fef863330cd939cfd880bb66e`
