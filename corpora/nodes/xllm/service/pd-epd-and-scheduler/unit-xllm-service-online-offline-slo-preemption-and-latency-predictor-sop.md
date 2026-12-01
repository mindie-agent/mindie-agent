---
category: sop
conditions:
  framework: xllm
  hardware:
  - Ascend 910B (Atlas A2)
  - Ascend 910C (Atlas A3)
  - Ascend 950PR/DT
domain_path: xllm/service/pd-epd-and-scheduler
evidence_strength: software_contract
id: unit-xllm-service-online-offline-slo-preemption-and-latency-predictor-sop
inherits_from:
- unit-xllm-service-etcd-pd-epd-and-hybrid-slo-scheduling-axioms
provenance:
  repository: xLLM-AI/xllm
  revision: c77a313bfdd59c0f6e312558808c0de7d2a8d019
  evidence_refs:
  - xLLM-AI/xllm@c77a313bfdd59c0f6e312558808c0de7d2a8d019:xllm/core/scheduler/unified_policy.cpp#L1-L120
  - xLLM-AI/xllm@c77a313bfdd59c0f6e312558808c0de7d2a8d019:xllm/core/scheduler/scheduler_policy.h#L1-L120
  - xLLM-AI/xllm@c77a313bfdd59c0f6e312558808c0de7d2a8d019:xllm/core/scheduler/profile/time_predictor.h#L1-L63
  - xLLM-AI/xllm-service@a1251f453dd1c601bab17fba7badd523f843c518:xllm_service/common/time_predictor.cpp#L1-L95
  source_digest: d17fdfb0fd622289c494bdcc489e7eb817536afba784a7df9aab7745cb115108
  source_locator: xLLM-AI/xllm@c77a313bfdd59c0f6e312558808c0de7d2a8d019:xllm/core/scheduler/unified_policy.cpp
  source_type: ecosystem_repo
  supersedes: []
revision: 3
schema: mindie-graded-unit/1
tier: L2
title: xLLM online/offline multi-SLO preemption, Vandermonde QR TimePredictor, UnifiedPolicy,
  and H2D copy-budget SOP
triggers:
  error_signatures:
  - Select instances based on the SLO failed!
  - Find TimePredictor failed, instance name
  - MixScheduler currently only supports one sequence per request
  keywords:
  - UnifiedPolicy
  - DecodeFirstPolicy
  - PrefillFirstPolicy
  - multi_slo_and_prio
  - TimePredictor
  - colPivHouseholderQr
  - enable_latency_aware_schedule
  - select_host_cache_restore
  - get_max_copy_block_num
  - SloAwarePolicy
---
## Standard Operating Procedure

1. **Select the Engine Batch-Assembly Policy via `BatchMode` (`scheduler_policy.h`)**:
   - `create_batch_mode(options)` and `create_scheduler_policy(mode, options)` instantiate one of three `SchedulerPolicy` subclasses based on `enable_mix_batch` and `priority_strategy`:
     - **`PrefillFirstPolicy` (`!enable_mix_batch`)**: Exclusive batching where prefill and decode never share a step; decode runs only when `prefill_queue` and `chunk_queue` cannot assemble a prefill batch.
     - **`DecodeFirstPolicy` (`enable_mix_batch` + `fcfs`/`priority`/`deadline`)**: Sarathi-Serve decode-maximal batching; schedules `decode_queue` first and distributes remaining token/latency budget to chunked prefill via `redistribute_remaining_budget()`.
     - **`UnifiedPolicy` (`enable_mix_batch` + `multi_slo_and_prio`)**: Merges prefill and decode requests into a single `unified_queue` so high-priority online prefill/decode requests rank above low-priority offline requests regardless of stage.

2. **Fit Quadratic TTFT & Linear-Interaction TPOT Latency Models (`TimePredictor`)**:
   - Both `xllm::TimePredictor` (`xllm/core/scheduler/profile/time_predictor.h`) and `xllm_service::TimePredictor` (`xllm_service/common/time_predictor.cpp`) fit polynomial models via Eigen column-pivoting Householder QR (`matrix.colPivHouseholderQr().solve(target)`):
     - **TTFT Predictor (`kDegree = 2`)**: Constructs a Vandermonde matrix over prompt length $L$ ($[1, L, L^2]$) from startup `profile_ttft()` measurements (or $(L, P)$ with prefix length $P$ when `if_profile_prefix=true`) and solves for quadratic coefficients; `get_quadratic_root(prefix_length, budget)` inverts the polynomial to cap chunk size `get_max_chunk()` within the step's remaining `latency_budget`.
     - **TPOT Predictor**: Regresses decode step latency against $[1, B, B \cdot (\bar{L} - 1)]$ where $B$ is `batch_size` and $B \cdot (\bar{L} - 1)$ is `total_length`, predicting $\text{TPOT} = c_0 + c_1 B + c_2 \cdot \text{total\_length}$.

3. **Enforce Latency-Aware Chunking, H2D Copy Budgets & Tail Preemption (`UnifiedPolicy`)**:
   - At each step in `UnifiedPolicy::schedule()`, requeue running requests into `unified_queue`, pre-match shared prefix cache blocks via `allocate_shared_blocks_for()`, and compute the Tightest-SLO step `latency_budget` and queue order via `get_latency_budget_and_request_order()`.
   - **Host-to-Device (H2D) KV Restore Budgeting**: When `enable_latency_aware_schedule()` and `KVCacheStoreConfig::enable_control_h2d_block_num()` are enabled, cap per-step H2D block restores with `get_max_copy_block_num()`. If a sequence's `full_copy_units` exceeds `unallocated_copy_units`, truncate the restore boundary via `kv_cache_manager->select_host_cache_restore()` before computing `get_max_chunk()`.
   - **Minimum Viable Chunk Guard & Preemption**: Reject prefill chunks where `(assume_max_tokens - kv_cache_tokens_num) <= 50` as `budget_exhausted = true` to avoid tiny inefficient chunks. When KV blocks are exhausted for a high-priority head request, walk `preempt_iterator` backward from `std::prev(unified.end())` to evict lower-priority tail requests and re-run `allocate_shared_blocks_for()` before retrying allocation.
