---
category: workflow
conditions:
  framework: xllm
  hardware:
  - Ascend 910B (Atlas A2)
  - Ascend 910C (Atlas A3)
  - Ascend 950PR/DT
  repository: xLLM-AI/xllm
  revision: c77a313bfdd59c0f6e312558808c0de7d2a8d019
domain_path: xllm/models/llm-vlm-dit-onerec
evidence_strength: software_contract
id: unit-xllm-flux-dit-dynamic-batch-scheduler-and-xlite-workflow
inherits_from:
- unit-xllm-dual-track-atb-npu-torch-layers-and-onerec-model-axioms
provenance:
  evidence_refs:
  - xLLM-AI/xllm@c77a313bfdd59c0f6e312558808c0de7d2a8d019:xllm/core/scheduler/dit_scheduler.cpp#L1-L120
  - xLLM-AI/xllm@c77a313bfdd59c0f6e312558808c0de7d2a8d019:xllm/models/dit/pipelines/pipeline_flux.h#L1-L120
  - xLLM-AI/xllm@c77a313bfdd59c0f6e312558808c0de7d2a8d019:xllm/models/dit/pipelines/pipeline_flux2.h#L1-L120
  - xLLM-AI/xllm@c77a313bfdd59c0f6e312558808c0de7d2a8d019:cmake/xlite.cmake#L1-L92
  - xLLM-AI/xllm@c77a313bfdd59c0f6e312558808c0de7d2a8d019:xllm/models/llm/xlite/register_all.h#L1-L120
  source_digest: 38c0e2d1aaa535b4f17d4211391cffb562b889b1ffcb5f0ff96a917dcec1bc7b
  source_locator: xLLM-AI/xllm@c77a313bfdd59c0f6e312558808c0de7d2a8d019:xllm/core/scheduler/dit_scheduler.cpp
  source_type: ecosystem_repo
  supersedes: []
revision: 2
schema: mindie-graded-unit/1
tier: L3
title: xLLM Flux DiT Dynamic Batch Scheduler, True-CFG Caching & XLite Model Workflow
triggers:
  error_signatures:
  - is_compatible_dit_batch_request mismatch
  - DiTAsyncResponseProcessor client disconnected
  - third_party/xlite commit mismatch .xlite_git_head
  keywords:
  - DiTDynamicBatchScheduler
  - true_cfg_condition_type
  - FluxPipeline
  - fbcache
  - taylorseer
  - REGISTER_XLITE_MODEL
---
## Workflow Goal

Execute end-to-end **Flux / Flux.2 Diffusion Transformer (DiT)** dynamic batch scheduling with feature caching and sequence-parallel padding on Ascend NPU, or enable the **XLite** low-overhead LLM runtime path (`USE_XLITE=ON`) for latency-critical Qwen3, DeepSeek-V3, and GLM-5 deployments.

## Phase 1: Configure `DiTDynamicBatchScheduler` Batching Signatures

In `xllm/core/scheduler/dit_scheduler.cpp`, `DiTDynamicBatchScheduler::prepare_batch()` drains `deferred_requests_` before `request_queue_` and groups up to `options_.max_request_per_batch()` requests into a single `DiTBatch` if and only if `is_compatible_dit_batch_request(anchor_state, candidate_state)` returns `true`:

1. **Generation Parameter Equality**:
   - `anchor_state.generation_params() == candidate_state.generation_params()` (height, width, `num_inference_steps`, `guidance_scale`, seed/scheduler settings).
2. **True-CFG Condition Type Alignment (`true_cfg_condition_type`)**:
   - Both requests must map to the identical True-CFG branch (`0`: `true_cfg_scale <= 1.0f`, `1`: `negative_prompt` present, `2`: `negative_prompt_embeds` present, `3`: unconditional empty branch).
3. **Multimodal & Tensor Signature Matching**:
   - `media_sources.batch_signature_matches(...)` and `tensor_sources.batch_signature_matches(...)` must match, and `prompt_audio_allows_batching` requires either both requests to omit `prompt_audio` (`has_media_key(kMediaKeyPromptAudio) == false`) or both requests to have `num_inference_steps == 0`.
4. **Deferred Queue & Disconnected Client Fast-Skip**:
   - Incompatible requests are pushed into `deferred_requests_` for the next step without starving the queue.
   - `DiTAsyncResponseProcessor::process_completed_requests` checks `rpc_state()->is_disconnected()` before calling `request->generate_output()`, avoiding expensive image/video tensor serialization when the client has already timed out.

## Phase 2: Flux / Flux.2 Pipeline Caching & Sequence-Parallel Padding

In `xllm/models/dit/pipelines/pipeline_flux.h` and `pipeline_flux2.h`:

1. **DiT Feature Caching (`dit_cache.h`)**:
   - Enable `fbcache` (First-Block Cache), `taylorseer`, or `residual_cache` in `FluxTransformer2DModelImpl` to skip redundant transformer block evaluations across adjacent denoising timesteps when first-block hidden-state deltas fall below threshold.
2. **Sequence-Parallel Pad Management (`sequence_parallel_pad_manager.h`)**:
   - When running Flux across multi-NPU sequence-parallel groups, pad rotary embeddings (`pos_embed`) and latent token sequences to a multiple of the sequence-parallel world size before `FluxSingleTransformerBlockImpl` / `FluxTransformerBlockImpl` all-to-all or all-gather collectives, and unpad before `vae_image_processor` decoding.

## Phase 3: Building & Registering XLite Models (`USE_XLITE`)

When building xLLM with `-DUSE_XLITE=ON` (`cmake/xlite.cmake` and `xllm/models/llm/xlite/register_all.h`):

1. **Submodule Commit Pin Verification**:
   - `cmake/xlite.cmake` inspects `third_party/xlite` (`git rev-parse HEAD`) against `${XLITE_INSTALL_PREFIX}/.xlite_git_head` and automatically rebuilds `libxlite.so` if the commit SHA drifted or `third_party/xlite` has uncommitted changes (`git status --porcelain`).
2. **Registered XLite Model Types (`xllm/models/llm/xlite/register_all.h`)**:
   - Dispatches directly to XLite-optimized implementations via `REGISTER_XLITE_MODEL`:
     - `qwen3_xlite` (`Qwen3XliteForCausalLM`)
     - `qwen3_moe_xlite` (`Qwen3MoeXliteForCausalLM`)
     - `deepseek_v3_xlite` (`DeepseekV3XliteForCausalLM`)
     - `glm4_moe_xlite` (`Glm4MoeXliteForCausalLM`)
     - `glm_moe_dsa_xlite` (`Glm5XliteForCausalLM`)
