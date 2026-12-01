---
schema: mindie-graded-unit/1
revision: 1
id: unit-deepjit-ascend-cache-key-and-launch-abi-contract
tier: L1
category: axiom
domain_path: compilation/deepjit
evidence_strength: software_contract
title: DeepJIT Ascend cache key and launch ABI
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
- unit-ascend-a5-950-ub-l1-cube-vector-architecture-axioms
- unit-ascend-operator-roofline-and-four-view-measurement
provenance:
  source_type: source_audit
  source_locator: https://github.com/deepseek-ai/DeepJIT/blob/HEAD/include/deep_jit/runtime/runtime.hpp
  source_digest: sha256:7529fadd56d1b6955c20d2be4c846c54b40ef9850116a48dca1273dc236eae71
triggers:
  error_signatures:
  - A stale specialization reuses a binary with different argument widths
  keywords:
  - DeepJIT
  - DeepJIT
  - cache key
  - HostArgs
  - ELF
---

# DeepJIT Ascend cache key and launch ABI

The Ascend backend uses BiSheng and `ld.lld`. Specialize on source, recursively tracked literal `<...>` headers, effective target/compiler/linker options, tool versions and `extra_signature` for external dependencies. Quoted or macro-computed includes can escape literal include discovery. Rebuild the runtime when a tracked digest was memoized and changes underneath it. Add a content-derived external signature when compiler-visible data lies outside the tracked graph. Per-call pointers, lengths and streams belong to the typed launch arguments when the binary supports them.

On a process-cache miss, look for the committed disk entry. On a disk miss, compile the generated `kernel.asc`, link its object and atomically publish the completed cache directory. Treat concurrent publication as a race between complete artifacts. Keep partial compilations outside the published lookup path. A bad artifact, compiler error and absent entry are distinct outcomes. Bind the same target and options on cold and disk-hit paths.

AICore load resolves one logical ELF entry. `_mix_aic` and `_mix_aiv` metadata belong to a paired logical entry. The two-entry fixture must fail admission. Retain the loaded handle and launch with `aclrtLaunchKernelWithHostArgs` on the selected or current stream. For field `T`, use alignment `max(4,alignof(T))`, then round the packet to 8 B with a minimum size of 8 B. Inspect offsets and widths against generated metadata before enqueue. The mixed-argument echo fixture is 64 B on the audited 64-bit host ABI including its output pointers. Its logical tensor writes total 21 B (`1+4+8+8`). The macro-selected INT32/INT64 fixture catches stale argument widths.

Cold compilation, disk-cache lookup/load and in-process warm enqueue use separate timing scopes. The source audit found 14 AICore fixture symbols, three AICPU fixture symbols and one internal AICPU loader. Those contract witnesses supply zero production Ascend operator ABI rows.

## Source references

- [DeepJIT `include/deep_jit/runtime/runtime.hpp`](https://github.com/deepseek-ai/DeepJIT/blob/HEAD/include/deep_jit/runtime/runtime.hpp) · SHA-256 `7529fadd56d1b6955c20d2be4c846c54b40ef9850116a48dca1273dc236eae71`
- [DeepJIT `include/deep_jit/cache/disk.hpp`](https://github.com/deepseek-ai/DeepJIT/blob/HEAD/include/deep_jit/cache/disk.hpp) · SHA-256 `0667f3038ee29074ea156653b6ca3f65ff1335d42363c3fde3a3ee68f9313b25`
- [DeepJIT `include/deep_jit/backend/ascend/kernel.hpp`](https://github.com/deepseek-ai/DeepJIT/blob/HEAD/include/deep_jit/backend/ascend/kernel.hpp) · SHA-256 `da0ac7b0adba9cbb8a8d097ce6246c062afbbd3277a5378341468532ef1086e8`
- [DeepJIT `include/deep_jit/backend/ascend/driver.hpp`](https://github.com/deepseek-ai/DeepJIT/blob/HEAD/include/deep_jit/backend/ascend/driver.hpp) · SHA-256 `b9f6b1d64dda8afc537c291e91eb1fa5554545afa731b24668988acdbfa5a395`
