---
category: sop
conditions:
  framework: xllm
  hardware:
  - Ascend 910B (Atlas A2)
  - Ascend 910C (Atlas A3)
  - Ascend 950PR/DT
  repository: xLLM-AI/xllm
  revision: c77a313bfdd59c0f6e312558808c0de7d2a8d019
domain_path: xllm/runtime/graph-and-xtensor
evidence_strength: software_contract
id: unit-xllm-xtensor-shared-vmm-allocator-and-kv-page-reuse-sop
inherits_from:
- unit-xllm-cpp-runtime-aclgraph-and-xtensor-vmm-axioms
provenance:
  evidence_refs:
  - xLLM-AI/xllm@c77a313bfdd59c0f6e312558808c0de7d2a8d019:xllm/core/platform/shared_vmm_allocator.cpp#L1-L120
  - xLLM-AI/xllm@c77a313bfdd59c0f6e312558808c0de7d2a8d019:xllm/core/platform/vmm_api.cpp#L1-L120
  - xLLM-AI/xllm@c77a313bfdd59c0f6e312558808c0de7d2a8d019:xllm/core/kv_cache/storage/vmm_kv_page_allocator_impl.cpp#L1-L120
  source_digest: 96473249f66c1b5a8a6bf282e31217b13ea190bfa93906251a3f0252860557c0
  source_locator: xLLM-AI/xllm@c77a313bfdd59c0f6e312558808c0de7d2a8d019:xllm/core/platform/shared_vmm_allocator.cpp
  source_type: ecosystem_repo
  supersedes: []
revision: 2
schema: mindie-graded-unit/1
tier: L2
title: xLLM xTensor SharedVMMAllocator Virtual Space Switching and VmmKVPageAllocatorImpl
  Page Reuse SOP
triggers:
  error_signatures:
  - aclrtMapMem failed on virtual address range
  - PhyPagePool exhausted during KV cache allocation
  - WeightPagePreallocator shared weight page fault
  keywords:
  - XTensor
  - XTensorAllocator
  - PhyPage
  - PhyPagePool
  - aclrtReserveMemAddress
  - aclrtMapMem
---
## Applicability & Trigger Conditions

Apply this procedure when managing NPU physical HBM page sharing across models/executors via `SharedVMMAllocator`, or when operating dynamic KV cache virtual page allocation, background preallocation, trimming, and model suspend/resume via `VmmKVPageAllocatorImpl`.

## Standard Operating Procedure

1. **Physical-to-Virtual Space Multiplexing (`SharedVMMAllocator`)**:
   - Initialize `SharedVMMAllocator::init(device_id, reserve_size)` once per device: query `granularity_ = vmm::get_recommended_granularity(device_id)` (`2 MB` `ACL_HBM_MEM_HUGE` on NPU), align `reserved_size_` (`total_mem + total_mem / 8` when `reserve_size == 0`) up to `granularity_`, and reserve the initial `VirtualSpace` via `vmm::create_vir_ptr` (`aclrtReserveMemAddress`).
   - Within the same virtual space, call `reset_allocation_pointer()` (`current_offset_ = 0`) between non-overlapping phases to reuse already-mapped physical handles (`handles_`).
   - When switching to a new model or graph context that requires disjoint virtual addresses backed by the **same** physical HBM pages, call `switch_to_new_virtual_space()`:
     1. Reserve a new `VirtualSpace` of `reserved_size_` via `vmm::create_vir_ptr`.
     2. Map every existing `handles_[i]` at `base_ptr + i * granularity` via `vmm::map` (`aclrtMapMem`).
     3. Reset `current_offset_ = 0` so subsequent `allocate(size)` calls bump-allocate from the new virtual base and only call `extend_mapping()` when `current_offset_ + aligned_size > mapped_size_`.

2. **Per-Page vs Per-Chunk Unmapping Rules on Ascend NPU (`vmm_api.cpp`)**:
   - Because `aclrtUnmapMem` unmaps only the exact mapping created by a single `aclrtMapMem` call at its base address:
     - For virtual spaces mapped page-by-page (`2 MB` `granularity_size`), always call `vmm::unmap(vir_ptr, aligned_size, granularity_size)`, which loops `offset` from `0` to `aligned_size` in steps of `granularity_size` and calls `aclrtUnmapMem(base + offset)`.
     - Use `vmm::unmap_chunk(vir_ptr, size)` **only** when the entire `size` region was mapped by a single `aclrtMapMem` call (e.g., a contiguous `SleepableRegion` chunk).

3. **KV Page Allocation, Reservation Watermarks, and Rollback (`VmmKVPageAllocatorImpl`)**:
   - Register each model via `register_model(model_id, num_layers, physical_pages_per_virtual_page, max_virtual_pages)`:
     - Default `phy_pages_per_virt_page` is `symmetric_pages = 2 * num_layers` (one K and one V page per layer). When asymmetric or multi-page tensors are used, `min_reserved_pages` and `max_reserved_pages` are scaled by `symmetric_pages / phy_pages_per_virt_page` to preserve constant physical preallocation budget.
   - During `alloc_kv_cache_page(model_id, dp_rank)`:
     - Fast-path pop from `reserved_virt_page_list`; if `reserved_virt_page_list.size() < state.min_reserved_pages`, wake `prealloc_worker` (`prealloc_needed_ = true`).
     - Slow-path reserve `phy_pages_per_virt_page` from `backend_`, pop a virtual page ID via `take_free_virt_page` (`retry_virt_page_list` $\to$ `next_fresh_virt_page_id` $\to$ `recycled_virt_page_list`), and call `map_virtual_pages` outside `mtx_` while incrementing `pending_map_ops`.
     - If `map_virtual_pages` fails, push the page ID to the **front** of `retry_virt_page_list` (`restore_free_virt_pages`) and release physical pages on `backend_` only after all workers confirm rollback.
   - During `free_kv_cache_pages`, retain up to `state.max_reserved_pages` mapped pages in `reserved_virt_page_list` for zero-syscall reuse, and unmap + release only the overflow (`pages_to_unmap`). Call `trim_kv_cache` to unmap all `reserved_virt_page_list` pages under memory pressure.

## Verification & Anti-Patterns

- **Verification**: After `begin_suspend` $\to$ `unmap_pages` $\to$ `finish_suspend`, `is_suspended(model_id)` is `true` and `get_num_available_virt_pages` returns `0`; after `begin_resume` $\to$ `map_pages` $\to$ `finish_resume(model_id, true)`, `allocated_virt_page_list` and `reserved_virt_page_list` are remapped at identical virtual offsets.
- **Anti-Patterns**:
  - Never call `aclrtReleaseMemAddress` before unmapping every `2 MB` physical page segment via `vmm::unmap`, or `aclrtReleaseMemAddress` will fail with a non-zero ACL error and abort.
  - Never call `unregister_model` while `allocated_virt_page_list` is non-empty or `state.transition != ModelTransition::IDLE`.
