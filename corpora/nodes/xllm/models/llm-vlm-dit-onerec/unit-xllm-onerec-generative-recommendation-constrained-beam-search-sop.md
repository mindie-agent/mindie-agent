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
domain_path: xllm/models/llm-vlm-dit-onerec
evidence_strength: software_contract
id: unit-xllm-onerec-generative-recommendation-constrained-beam-search-sop
inherits_from:
- unit-xllm-dual-track-atb-npu-torch-layers-and-onerec-model-axioms
provenance:
  evidence_refs:
  - xLLM-AI/xllm@c77a313bfdd59c0f6e312558808c0de7d2a8d019:xllm/models/rec/npu/onerec_npu_impl.h#L1-L120
  - xLLM-AI/xllm@c77a313bfdd59c0f6e312558808c0de7d2a8d019:xllm/models/rec/onerec.h#L1-L120
  - xLLM-AI/xllm@c77a313bfdd59c0f6e312558808c0de7d2a8d019:xllm/core/kernels/npu/xllm_ops/rec_constrained_topk_fused.cpp#L1-L120
  - xLLM-AI/xllm@c77a313bfdd59c0f6e312558808c0de7d2a8d019:xllm/core/kernels/npu/xllm_ops/beam_search_rec.cpp#L1-L120
  - xLLM-AI/xllm@c77a313bfdd59c0f6e312558808c0de7d2a8d019:xllm/core/runtime/rec_worker_impl.cpp#L1-L120
  source_digest: 06f9ef31c4e8147b3b54130d502804bda11170706c8c455d42541ea020936219
  source_locator: xLLM-AI/xllm@c77a313bfdd59c0f6e312558808c0de7d2a8d019:xllm/models/rec/npu/onerec_npu_impl.h
  source_type: ecosystem_repo
  supersedes: []
revision: 2
schema: mindie-graded-unit/1
tier: L2
title: xLLM OneRec Generative Recommendation Encoder-Decoder & Fused Constrained Beam
  Search SOP
triggers:
  error_signatures:
  - fused_inputs_unsupported_reason
  - prefix1_pair_keys must be 1D int64 with numel > 0 for step 2
  - aclnnRecConstrainedTopK workspace error
  keywords:
  - OneRecModelImpl
  - OneRecStackImpl
  - aclnnRecConstrainedTopK
  - rec_constrained_topk_fused
  - beam_search_rec
  - decoder_context_embedding
---
## Trigger & Symptoms

Use this SOP when deploying, debugging, or profiling **OneRec** (`model_type: "onerec"`) generative recommendation workloads on Ascend NPU, especially when encountering:

- `aclnnRecConstrainedTopK` fallback warnings (`fused_inputs_unsupported_reason`) during constrained item-ID beam search (`current_step in [0, 2]`).
- Format or shape errors on `decoder_context_embedding` in hybrid mode (`is_hybrid_mode() == true`) when tensors arrive on `c10::DeviceType::PrivateUse1` without `ACL_FORMAT_ND` casting.
- Cross-attention KV cache or sequence length mismatches when encoder outputs are shorter than `FLAGS_max_seq_len_for_onerec` (`encoder_max_seq_len`).
- Selected token ID out-of-range faults (`< 0` or `>= vocab_size`) between NPU decode rounds.

## Step 1: Verify OneRec Encoder-Decoder Config & Hybrid Context Format

`REGISTER_DEFAULT_REC_MODEL_ARGS(onerec, ...)` (`xllm/models/rec/onerec.h`) sets T5-style encoder-decoder defaults (`n_encoder_layers = 12`, `n_layers = 4`, `d_model = 128`, `d_kv = 32`, `d_ff = 512`, `n_heads = 4`, `vocab_size = 8200`, `relative_attention_num_buckets = 32`, `relative_attention_max_distance = 128`, `use_moe = false`).

1. **Relative Position Bucket Cache (`compute_onerec_position_bias`)**:
   - In `OneRecBlockImpl` (`xllm/models/rec/npu/onerec_npu_impl.h`), only layer `0` (`has_relative_attention_bias = (layer_id == 0)`) computes the log-bucketed relative position table (`is_bidirectional = !is_decoder`, `num_buckets = 32`, `max_distance = 128`) and caches `cached_position_bias_` across steps whenever `(qlen, klen, device)` matches.
2. **Encoder Output Padding (`pad_encoder_output`)**:
   - Before cross-attention KV projection, `OneRecStackImpl::forward` pads each encoder sequence along dim `0` up to `encoder_max_seq_len = FLAGS_max_seq_len_for_onerec` (`torch::cat({item_output, pad_tensor}, 0)`), stacks across batch into `[batch_size, encoder_max_seq_len, hidden_size]`, and flattens to `[-1, hidden_size]`. Ensure `FLAGS_max_seq_len_for_onerec >= max(encoder_seq_lens)`.
3. **Hybrid Mode Context Embedding Format**:
   - In `OneRecModelImpl::forward` (`is_hybrid_mode == true`), prefill (`round == 0`) bypasses token `embed_tokens_` and consumes `input_params.mm_data.get<torch::Tensor>("decoder_context_embedding")` directly.
   - When `decoder_context_embedding` already resides on `c10::DeviceType::PrivateUse1`, `at_npu::native::npu_format_cast(embedding, ACL_FORMAT_ND)` is mandatory so downstream ATB linear layers receive a contiguous ND tensor.
   - For debug validation of decode inputs (`round > 0`), set `XLLM_DEBUG_ONEREC_SELECTED_TOKEN_CPU_CHECK=1` to copy `tokens` to CPU and assert every token ID is within `[0, vocab_size)` before `embed_tokens_`.

## Step 2: Satisfy `aclnnRecConstrainedTopK` Fused Prefix-Trie Preconditions

During multi-step item token generation (`beam_search_rec.cpp` and `rec_constrained_topk_fused.cpp`), `RecWorkerImpl` (`xllm/core/runtime/rec_worker_impl.cpp`) invokes `xllm::kernel::npu::rec_constrained_topk_fused` (`EXEC_NPU_CMD(aclnnRecConstrainedTopK, ...)`). To stay on the fused NPU kernel fast path (`supports_fused_inputs(...) == true`):

1. **Step and Width Bounds**:
   - `current_step` must be in `[0, 2]` (`0 <= current_step && current_step < 3`), `batch_size > 0`, `beam_size > 0`, `vocab_size > 0`, and `1 <= top_k <= 1024`.
2. **Logprobs & Sequence Tensors**:
   - `logits`: 3D floating-point NPU tensor `[batch_size, beam_size, vocab_size]` (`ScalarType::Float`, `Half`, or `BFloat16`).
   - `cum_log_probs`: 2D floating-point NPU tensor `[batch_size, beam_size]` with the exact same `scalar_type()` and device as `logits`.
   - When `current_step > 0`, `sequence_group` must be defined on the same NPU device with shape `[batch_size, beam_size, current_step]` and `ScalarType::Int` (`int32`).
3. **CSR Prefix Trie Constraint Tensors**:
   - **Step 0 (`current_step == 0`)**: `first_token_ids` must be 1D `int32` on NPU with `0 < numel() <= vocab_size`.
   - **Step 1 (`current_step == 1`)**: `prefix1_offsets` (`int32`, length `vocab_size + 1`) and `prefix1_values` (`int32`, `0 < numel() <= vocab_size * vocab_size`) must reside on NPU.
   - **Step 2 (`current_step == 2`)**: `prefix1_pair_keys` (`ScalarType::Long` / `int64`, sorted 1D keys `(t0 << 32) | t1`), `prefix2_value_offsets` (`int32`, length `prefix1_pair_keys.numel() + 1`), and `prefix2_values` (`int32`, `numel() > 0`) must reside on NPU.

## Step 3: Diagnose Beam Search Fallback & Workspace Issues

If `supports_fused_inputs` returns `false`, `fused_inputs_unsupported_reason(...)` emits the exact violating precondition (e.g., `"prefix1_pair_keys must be 1D int64 with numel > 0 for step 2"` or `"top_k out of range [1, 1024]"`):

1. Check `rec_worker_impl.cpp` prefix-trie initialization logs to confirm the item vocabulary trie was uploaded to the worker's NPU device with matching `int32` / `int64` dtypes.
2. Verify `beam_search_rec` (`xllm/core/kernels/npu/xllm_ops/beam_search_rec.cpp`) receives contiguous buffers (`logprobs.contiguous()`, `in_sequence_group.contiguous()`) so `aclnnBeamSearchRec` and `aclnnRecConstrainedTopK` do not fail workspace size calculation.
