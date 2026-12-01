---
category: axiom
conditions:
  framework: xllm
  hardware:
  - Ascend 910B (Atlas A2)
  - Ascend 910C (Atlas A3)
  - Ascend 950PR/DT
domain_path: xllm/concepts/architecture
evidence_strength: software_contract
id: unit-xllm-cpp-runtime-aclgraph-and-xtensor-vmm-axioms
inherits_from: []
provenance:
  repository: xLLM-AI/xllm
  revision: c77a313bfdd59c0f6e312558808c0de7d2a8d019
  evidence_refs:
  - xLLM-AI/xllm@c77a313bfdd59c0f6e312558808c0de7d2a8d019:xllm/core/runtime/acl_graph_executor_impl.cpp#L1-L120
  - xLLM-AI/xllm@c77a313bfdd59c0f6e312558808c0de7d2a8d019:xllm/core/runtime/decode_graph_bucket.cpp#L1-L65
  - xLLM-AI/xllm@c77a313bfdd59c0f6e312558808c0de7d2a8d019:xllm/core/platform/shared_vmm_allocator.cpp#L1-L120
  - xLLM-AI/xllm@c77a313bfdd59c0f6e312558808c0de7d2a8d019:xllm/core/platform/vmm_api.cpp#L1-L120
  source_digest: 3bbb84ff9dae11aa04f2483943d7fc67ca71625e353e0b0ff28e02d22889b466
  source_locator: xLLM-AI/xllm@c77a313bfdd59c0f6e312558808c0de7d2a8d019:xllm/core/runtime/acl_graph_executor_impl.cpp
  source_type: ecosystem_repo
  supersedes: []
revision: 3
schema: mindie-graded-unit/1
tier: L1
title: xLLM C++20 runtime, piecewise ACLGraph capture, Decode Bucket, and xTensor
  SharedVMMAllocator axioms
triggers:
  error_signatures:
  - aclmdlRICaptureBegin failed
  - PhyPage allocator out of physical pages
  - ACLGraph executor capture shape mismatch
  keywords:
  - AclGraphExecutor
  - XTensor
  - XTensorAllocator
  - PhyPagePool
  - PiecewiseGraphs
  - BatchScheduler
---
## Core Invariants

1. **Double-Buffered Graph Slots & Thread-Local ACLGraph Capture (`AclGraphExecutorImpl`)**:
   - `AclGraphExecutorImpl` (`REGISTER_EXECUTOR("npu", AclGraphExecutorImpl)` and `REGISTER_REC_EXECUTOR("npu", AclGraphExecutorImpl)`) maintains `std::array<GraphSlot, 2> graph_slots_` (`graph_slot_count_ = 2`) to support schedule overlap without overwriting persistent input tensors while the previous decode step is still replaying on NPU.
   - Each `GraphSlot` owns an independent `GraphPersistentParam`, a dedicated `c10_npu::MempoolId_t graph_pool`, and a non-default `c10_npu::NPUStream graph_capture_stream`. All bucket variants captured within the same slot share `graph_pool` to reuse temporary activation memory, while the two double-buffer slots remain strictly isolated.
   - Capture executes under `DeviceCaptureLock::get_instance().get_lock(device_idx)` with `ACL_MODEL_RI_CAPTURE_MODE_THREAD_LOCAL` on a non-default stream (switching away from `getDefaultNPUStream` if necessary) after `Device::empty_cache(device_idx)`.

2. **Decode Token Bucketing & Dynamic Task Group Updates (`get_decode_graph_token_bucket` / `AclGraphTaskUpdateContext`)**:
   - In `xllm/core/runtime/decode_graph_bucket.cpp`, `get_decode_graph_token_bucket(num_tokens, enable_no_padding)` maps decode token row counts to `{1, 2, 4, 8}` for `num_tokens <= 8` and rounds up to multiples of `kGraphTokenStep = 16` for `num_tokens > 8` (unless `enable_no_padding == true`, where each exact token count forms its own graph shape).
   - For hybrid linear-attention models (`is_hybrid_linear_attention() == true`, e.g., Qwen3-Next / Qwen3.5 GDN), capture first resets linear state indices to `kPaddingLinearStateId` (`reset_capture_linear_state_to_padding`) so padding dummy runs do not corrupt live recurrent/conv states, and then immediately replays the real inputs once after `capture_end()`.
   - Dynamic host-dependent operators inside captured graphs (`CausalConv1dGraphTask` and `FusedInferAttentionGraphTask`) are recorded into `AclGraphTaskUpdateContext` with monotonically increasing `capture_order` and updated before replay on `update_stream_` via `c10_npu::graph_task_update_begin(update_stream, task.handle)` / `graph_task_update_end(update_stream)`.

3. **xTensor Virtual Memory Management (`SharedVMMAllocator` & `vmm_api.cpp`)**:
   - On Ascend NPU (`USE_NPU`), `vmm::get_recommended_granularity(device_id)` queries `aclrtMemGetAllocationGranularity` with `ACL_MEM_ALLOCATION_TYPE_PINNED` and `ACL_HBM_MEM_HUGE` (`2 MB` huge-page granularity; `ACL_HBM_MEM_HUGE1G` is avoided for portability across A2/A3/A5).
   - `SharedVMMAllocator` decouples virtual address reservations (`aclrtReserveMemAddress`, defaulting to `total_mem + total_mem / 8` rounded up to `granularity_`) from physical HBM handles (`aclrtMallocPhysical`). `extend_mapping()` allocates `PhyMemHandle` pages on demand and maps them via `aclrtMapMem` into all registered `VirtualSpace` instances.
   - `SharedVMMAllocator::deallocate(void*)` is an intentional no-op; activation/workspace memory is multiplexed across forward passes or models via `reset_allocation_pointer()` and `switch_to_new_virtual_space()`, while `vmm::unmap` on NPU must iterate in `granularity_size` (`2 MB`) increments calling `aclrtUnmapMem(base + offset)` before `aclrtReleaseMemAddress`.

4. **VMM KV Page Allocator Lifecycle & Suspend/Resume (`VmmKVPageAllocatorImpl`)**:
   - `VmmKVPageAllocatorImpl` manages per-model, per-DP-rank virtual KV pages (`dp_group_pages`) backed by `phy_pages_per_virt_page` physical pages (defaulting to `2 * num_layers` for symmetric K/V caches).
   - Unmapped virtual page IDs are drawn in strict priority order: `retry_virt_page_list` (rolled-back failed mappings) $\to$ monotonically increasing `next_fresh_virt_page_id` $\to$ `recycled_virt_page_list`.
   - `begin_suspend` / `finish_suspend` and `begin_resume` / `finish_resume` transition `ModelState` through `SUSPENDING` / `RESUMING`, waiting on `pending_map_ops == 0` so physical KV pages can be unmapped and released during sleep/residency switching while preserving virtual page IDs.
