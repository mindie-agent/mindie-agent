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
id: unit-xllm-piecewise-aclgraph-capture-and-decode-bucket-sop
inherits_from:
- unit-xllm-cpp-runtime-aclgraph-and-xtensor-vmm-axioms
provenance:
  evidence_refs:
  - xLLM-AI/xllm@c77a313bfdd59c0f6e312558808c0de7d2a8d019:xllm/core/runtime/acl_graph_executor_impl.cpp#L1-L120
  - xLLM-AI/xllm@c77a313bfdd59c0f6e312558808c0de7d2a8d019:xllm/core/runtime/acl_graph_bucket_policy.h#L1-L120
  - xLLM-AI/xllm@c77a313bfdd59c0f6e312558808c0de7d2a8d019:xllm/core/runtime/decode_graph_bucket.cpp#L1-L65
  - xLLM-AI/xllm@c77a313bfdd59c0f6e312558808c0de7d2a8d019:xllm/core/platform/npu/acl_graph_task_update_context.h#L1-L120
  source_digest: 3bbb84ff9dae11aa04f2483943d7fc67ca71625e353e0b0ff28e02d22889b466
  source_locator: xLLM-AI/xllm@c77a313bfdd59c0f6e312558808c0de7d2a8d019:xllm/core/runtime/acl_graph_executor_impl.cpp
  source_type: ecosystem_repo
  supersedes: []
revision: 2
schema: mindie-graded-unit/1
tier: L2
title: xLLM Piecewise ACLGraph Capture, Decode Bucket Planning, and Dynamic Task Update
  SOP
triggers:
  error_signatures:
  - aclmdlRICaptureEnd returned error
  - AclGraphExecutor bucket num_tokens mismatch
  - PiecewiseGraphs replay failed on NPU stream
  keywords:
  - AclGraphExecutorImpl
  - PiecewiseGraphs
  - GraphMemoryPool
  - aclmdlRICaptureBegin
  - num_tokens_to_padded_num_tokens
  - decode_bucket
---
## Applicability & Trigger Conditions

Apply this procedure when configuring, warming up, or troubleshooting `AclGraphExecutorImpl` decode/speculative-verify graph capture, DP-padded decode buckets, or hybrid linear-attention (`causal_conv1d` / `FusedInferAttention`) dynamic task updates on Ascend NPU.

## Standard Operating Procedure

1. **Decode Token Bucketing & Compatibility Batch Filtering (`decode_graph_bucket.cpp` & `acl_graph_bucket_policy.h`)**:
   - Compute padded token-row buckets via `runtime::get_decode_graph_token_bucket(num_tokens, enable_no_padding)`:
     - When `enable_no_padding == false`, map `num_tokens <= 8` to power-of-two buckets `{1, 2, 4, 8}` and `num_tokens > 8` to multiples of `kGraphTokenStep = 16`.
     - When `enable_no_padding == true`, each exact token row count is its own bucket, filtered by `is_acl_graph_compatibility_batch_size(batch_size, max_batch_size)` (powers of two up to `16`, multiples of `16` from `32` upward, plus `max_batch_size`).
   - Under Data Parallelism (`dp_size > 1`), `get_decode_graph_dp_token_counts` pads active DP shards (`token_count > 0`) to `graph_token_count` while retaining `1` fake row for empty shards; when `has_non_uniform_positive_dp_token_counts` holds on non-dense layouts, `specialize_dp_ep_graph_key` mixes `0x445045505f534841ull` and `raw_token_bucket` into `graph_key`.

2. **Hybrid Linear-Attention & Speculative Verify Graph Capture (`AclGraph::capture`)**:
   - For hybrid models (`Qwen3-Next` / `Qwen3.5` with mixed GDN and Full Attention layers), call `find_attention_plan_kv_cache(kv_cache)` to locate the first non-empty Full Attention `KVCache` rather than indexing layer `0` (which may be a GDN layer with empty `k_cache`/`v_cache`).
   - Before entering `graph_.capture_begin(graph_pool, ACL_MODEL_RI_CAPTURE_MODE_THREAD_LOCAL)`:
     - Call `reset_capture_linear_state_to_padding(graph_params.value())` to fill `linear_state_indices` and `linear_state_read_indices` with `kPaddingLinearStateId` and zero out `linear_state_validity_mask`, preventing dummy capture launches from mutating live GDN recurrent states.
     - If `can_use_explicit_spec_verify_replay_update` holds, clone `persistent_param_.tiling_data()` into graph-owned `graph_paged_attention_tiling_data_`, snapshot the 12 input tensor storage pointers via `spec_verify_input_addresses`, and run `update_spec_verify_attention_tiling` on the producer stream before `aclrtSynchronizeStream`.
   - Immediately after `graph_.capture_end()`, synchronize `graph_stream_` and execute one real `replay(...)` (`first_hybrid_replay_after_capture_ = model->is_hybrid_linear_attention()`) so the actual step's outputs and state updates are committed.

3. **Ordered Dynamic Graph Task Updates (`AclGraph::update_graph_tasks`)**:
   - During capture, `CausalConv1dGraphTask` and `FusedInferAttentionGraphTask` instances register their `c10_npu::NPUTaskGroupHandle` and `capture_order` into `AclGraphTaskUpdateContext`.
   - Before replay on `update_stream_`, merge-iterate `causal_conv1d_tasks` and `fused_infer_attention_tasks` in strictly ascending `capture_order`:
     - Wrap each task update in `c10_npu::graph_task_update_begin(update_stream, task.handle)` $\to$ `causal_conv1d_out` / `npu_fused_infer_attention_decode_out` $\to$ `c10_npu::graph_task_update_end(update_stream)`, then record `task.event` on `update_stream`.
     - For `StaticGraphTaskSignature` hits (`batch_size == 1` static MTP variants up to `kMaxStaticMtpGraphVariantsPerSlot = 16`), skip `causal_conv1d` task re-recording and signal `task.event` directly via `signal_static_causal_conv1d_tasks`.

## Verification & Anti-Patterns

- **Verification**: Check `AclGraphExecutorImpl::get_graph_count()` and verify that both double-buffered `graph_slots_[0..1]` share a single `graph_pool` per slot while replaying without `"Falling back to eager speculative verification"`.
- **Anti-Patterns**:
  - Never capture an ACL graph on `c10_npu::getDefaultNPUStream`; `AclGraph::capture` must switch to `capture_stream_` and synchronize via `replay_input_ready_event_` / `replay_done_event_`.
  - Never share a mutable `persistent_param_.tiling_data()` buffer across concurrent speculative-verify graph variants within the same slot; each `AclGraph` must own its cloned `graph_paged_attention_tiling_data_`.
