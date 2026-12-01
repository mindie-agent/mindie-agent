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
id: unit-xllm-async-speculative-mtp-eagle3-scheduler-sop
inherits_from:
- unit-xllm-cpp-runtime-aclgraph-and-xtensor-vmm-axioms
provenance:
  evidence_refs:
  - xLLM-AI/xllm@c77a313bfdd59c0f6e312558808c0de7d2a8d019:xllm/core/runtime/unified_mtp_worker_impl.cpp#L1-L120
  - xLLM-AI/xllm@c77a313bfdd59c0f6e312558808c0de7d2a8d019:xllm/core/runtime/speculative_worker_impl.cpp#L1-L120
  - xLLM-AI/xllm@c77a313bfdd59c0f6e312558808c0de7d2a8d019:xllm/core/runtime/eagle3_worker_impl.cpp#L1-L120
  - xLLM-AI/xllm@c77a313bfdd59c0f6e312558808c0de7d2a8d019:xllm/core/framework/speculative/mtp_async_input_builder.cpp#L1-L120
  source_digest: 1c1e0ad8835774f3379eba857d5f8ca9a8934b8c79b18beba544b15cc7594ba2
  source_locator: xLLM-AI/xllm@c77a313bfdd59c0f6e312558808c0de7d2a8d019:xllm/core/runtime/unified_mtp_worker_impl.cpp
  source_type: ecosystem_repo
  supersedes: []
revision: 2
schema: mindie-graded-unit/1
tier: L2
title: xLLM Asynchronous Speculative Decoding (MTP, Unified MTP Task Pipeline, and
  EAGLE-3) SOP
triggers:
  error_signatures:
  - SpeculativeWorkerImpl draft validation token mismatch
  - Eagle3Impl hidden state projection shape mismatch
  - RejectionSampler probability distribution invalid
  keywords:
  - SpeculativeWorkerImpl
  - AsyncSpeculativeScheduler
  - Eagle3Impl
  - DeepseekMtpImpl
  - RejectionSampler
  - num_speculative_tokens
---
## Applicability & Trigger Conditions

Apply this procedure when enabling or debugging Multi-Token Prediction (`MTPWorkerImpl` / `UnifiedMtpWorkerImpl`), EAGLE-3 speculative decoding (`Eagle3WorkerImpl`), DP-mixed speculative decode gating (`should_run_speculative_decode`), or asynchronous `TaskExecutionPipeline` overlap.

## Standard Operating Procedure

1. **DP-Aware Speculative Decode Gating & Token Count Scaling (`speculative_worker_impl.cpp`)**:
   - Evaluate `should_run_speculative_decode(params)` before dispatching `step_decode` vs `step_prefill`:
     - Require `params.meta.batch_forward_type.is_decode() == true`.
     - When `dp_is_decode` is populated across DP ranks, **ignore idle DP ranks** (`dp_token_nums[i] == 0`) so ranks without scheduled tokens under `enable_graph=False` (`dp_is_decode[i] == 0`) do not veto speculative decode for active ranks; require at least one active rank (`any_active == true`) and `dp_is_decode[i] == 1` on every active rank.
     - If an empty rank (`num_sequences == 0`) runs while `run_speculative_decode == false`, realign its copy's `batch_forward_type` to `BatchForwardType::EMPTY` before `step_empty` so all DP ranks agree on collective batch type.
   - Scale per-DP parallel token counts and EPLB masks by the speculative width (`multiplier = num_speculative_tokens + 1`) via `scale_speculative_parallel_token_counts(params, multiplier)`.
   - Under schedule overlap (`options.enable_schedule_overlap() == true`), `ContinuousSchedulerBase` reserves `min_speculative_tokens_required_ = num_speculative_tokens * 2` KV slots per step (instead of `1x`).

2. **Unified MTP Task Pipeline & Fallback Isolation (`unified_mtp_worker_impl.cpp`)**:
   - `supports_unified_mtp_request(input)` admits a batch into `step_unified` only when `json_object_states.empty()`, `multi_block_tables.empty()`, `sampling_mode() == SamplingMode::GREEDY`, `!use_beam_search()`, and `!has_sampling_fields()`.
   - When `create_task_pipeline` is enabled (`num_speculative_tokens > 0` and `!enable_adaptive_target_verify()`), `prepare_task_pipeline_input` prepares the next step on `*prepare_stream_` with `record_ready_event = true` and `wait_for_compute_stream = false`, allowing `prepare_stream_` to overlap with the in-flight graph on `compute_stream_`.
   - If a request falls back from `step_unified` to `MTPWorkerImpl::step_decode`, call `clear_unified_device_state()` and `unified_executor_.reset()` under `compute_stream_->set_stream_guard()` so legacy Python ACL graph captures never collide with Unified graph capture state.

3. **EAGLE-3 Auxiliary Hidden-State Capture & `d2t` Vocabulary Mapping (`eagle3_worker_impl.cpp`)**:
   - Enforce `parallel_args.cp_size() <= 1` (`"EAGLE-3 speculative decoding does not support context parallelism (cp_size > 1)"`).
   - Configure both target (`eagle3_main_options`) and draft (`eagle3_draft_options`) engines with `enable_graph_aux_hidden_states(true)` (`layers_to_capture` concatenating multi-layer target representations to `AuxHiddenCapture::aux_hidden_dim(model_args)`).
   - When `!uses_embedded_eagle3_draft()`, load the draft-to-target offset tensor `d2t` from the checkpoint state dict and materialize `hot_token_id_ = (d2t + torch::arange(d2t.size(0))).to(device_, torch::kLong)`. During `process_draft_sample_output`, scatter `draft_logits` across the full target `vocab_size` at `hot_token_id_` indices (filling unmapped positions with $-\infty$) and remap `sample_output.next_tokens = hot_token_id_.index_select(0, sample_output.next_tokens)`.

## Verification & Anti-Patterns

- **Verification**: Check `check_draft_input_embedding(embedding, phase)` invariants: prefill embeddings must match `expected_hidden_size = AuxHiddenCapture::aux_hidden_dim(model_args)`, while decode embeddings match either `expected_hidden_size` or `draft_hidden_size`.
- **Anti-Patterns**:
  - Never enable `enable_adaptive_target_verify()` together with `UnifiedMtpWorkerImpl::create_task_pipeline` (fails with `INVALID_ARGUMENT: "Unified MTP task pipeline requires fixed greedy MTP models."`).
  - Never allow `all-of-ones` checks on `dp_is_decode` to include `dp_token_nums[i] == 0` ranks, which silently disables speculative verification whenever `batch_size < dp_size`.
